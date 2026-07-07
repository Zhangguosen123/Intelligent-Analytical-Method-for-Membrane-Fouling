# -*- coding: utf-8 -*-
"""
SA Membrane Fouling Analysis: Whole-Section + Three-Stage Fitting
Core Features:
- Automatic column name compatibility: Time (时间s/时间/Time/t) | Flux (实际通量/通量/Flux/J)
- Multi-encoding support: utf-8 / utf-8-sig / gbk (auto-detection)
- Numerical stability: exp floor protection, log domain safety, R² calculation on finite values only
- Run logging: run_log.txt / run_log.csv (saved in SA data directory)
- Outputs: Per-group fitting curves (whole-section + three stages), terminal-printed average fouling proportions
- Robust fitting: Log-domain fitting, Huber loss, tail trimming
- Stage-wise refitting: L2 regularization, automatic parameter selection (refit vs whole-section)
"""

import os
import re
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import r2_score

# ================== Global Configuration (User-Defined) ==================
# Path to SA CSV data files (update before running)
folder_path = r""  # e.g., r"./data/SA/model_data" or r"C:\path\to\SA_model_data"

# Path to save summary CSV (leave empty to skip)
save_csv_path = r""  # e.g., r"./results/SA_eta_summary_v2.csv"

# Files to exclude (by filename substring, e.g., ('SA_data2.csv', 'invalid_'))
exclude_files = tuple()  # Default: no exclusion

# Three-stage split ratio (early:middle:late = split_ratio[0] : split_ratio[1]-split_ratio[0] : 1-split_ratio[1])
split_ratio = (0.25, 0.65)

# Use local initial flux (J0) for each stage (True) or global J0 (False)
use_local_J0_for_segments = True

# Generate fitting plots (True/False)
make_plots = True

# ——Robust Fitting Options——
USE_LOG_FIT = True          # Use log-domain fitting for stability
USE_HUBER = True            # Use Huber loss to reduce outlier impact
HUBER_DELTA = 0.002         # Threshold for Huber loss (quadratic → linear)
TRIM_TAIL_FRAC = 0.01       # Trim tail fraction of data (remove extreme values)

# ——Genetic Algorithm (GA) Hyperparameters——
GA_POPULATION = 80          # Number of individuals per generation
GA_GENERATIONS = 150         # Number of evolution generations
GA_MUTATION_RATE = 0.10     # Mutation rate (0-1)
GA_ELITE_COUNT = 2          # Number of elite individuals to retain
RANDOM_SEED = 42            # Random seed for reproducibility

# ——Regularization Strength for Stage-wise Refitting——
SEG_LAMBDA = 1e-3           # L2 regularization weight (prevents overfitting)

# ——Parameter Bounds (Ks, Kc, Kb, Ki, a, b)——
PARAM_BOUNDS = [(0, 1)] * 4 + [(0.05, 1)] * 2  # [Ks, Kc, Kb, Ki, a, b]
PARAM_SPAN = np.array([hi - lo for (lo, hi) in PARAM_BOUNDS], dtype=float)  # Parameter range for regularization

# ——Numerical Safety Threshold——
NUMERICAL_EPS = 1e-12       # Avoid division by zero/underflow/overflow

# ================== Run Log Container ==================
run_records = []  # Each element: dict(status, file, reason, raw_n, clean_n, notes, encoding, t_col, j_col)

def log_record(file_name, status, reason="", raw_n=np.nan, clean_n=np.nan, notes="", encoding="", t_col="", j_col=""):
    """Collect run record for a single file"""
    run_records.append({
        "file": file_name,
        "status": status,     # "processed" / "skipped" / "error"
        "reason": reason,     # Reason for skipping/error
        "raw_n": raw_n,       # Number of raw data points
        "clean_n": clean_n,   # Number of cleaned data points
        "encoding": encoding, # Actual encoding used for reading
        "time_col": t_col,    # Matched time column name
        "flux_col": j_col,    # Matched flux column name
        "notes": notes        # Additional notes (e.g., R² score)
    })

def dump_run_log(output_dir):
    """Save run log to TXT and CSV, and print summary to console"""
    if not run_records:
        print("\n[Run Log] No records to save.")
        return
    
    # Define log file paths
    log_txt_path = os.path.join(output_dir, "run_log.txt")
    log_csv_path = os.path.join(output_dir, "run_log.csv")
    
    # Print summary
    processed = [r for r in run_records if r["status"] == "processed"]
    skipped = [r for r in run_records if r["status"] == "skipped"]
    errored = [r for r in run_records if r["status"] == "error"]
    
    print("\n================ Run Summary ================")
    print(f"Successfully processed: {len(processed)} groups")
    print(f"Skipped: {len(skipped)} groups")
    if skipped:
        print("  — Skipped list (File | Raw Points | Cleaned Points | Reason):")
        for rec in skipped:
            print(f"    {rec['file']} | raw={int(rec['raw_n'])} | clean={int(rec['clean_n'])} | {rec['reason']}")
    print(f"Errored: {len(errored)} groups")
    if errored:
        print("  — Errored list (File | Raw Points | Cleaned Points | Reason):")
        for rec in errored:
            print(f"    {rec['file']} | raw={int(rec['raw_n'])} | clean={int(rec['clean_n'])} | {rec['reason']}")
    print("============================================\n")
    
    # Write TXT log
    with open(log_txt_path, "w", encoding="utf-8") as f:
        f.write("Status\tFile\tEncoding\tTime_Column\tFlux_Column\tRaw_Points\tCleaned_Points\tReason\tNotes\n")
        for rec in run_records:
            f.write(f"{rec['status']}\t{rec['file']}\t{rec['encoding']}\t{rec['time_col']}\t{rec['flux_col']}\t{rec['raw_n']}\t{rec['clean_n']}\t{rec['reason']}\t{rec['notes']}\n")
    
    # Write CSV log
    pd.DataFrame(run_records).to_csv(log_csv_path, index=False, encoding="utf-8-sig")
    print(f"[Run Log] Saved: {log_txt_path}")
    print(f"[Run Log] Saved: {log_csv_path}")

# ================== Utilities: CSV Reading & Column Matching ==================
# Candidate column names for time (supports Chinese/English)
TIME_COLUMN_CANDIDATES = ["时间s", "时间", "Time", "time", "t", "T"]
# Candidate column names for flux (supports Chinese/English)
FLUX_COLUMN_CANDIDATES = ["实际通量", "通量", "Flux", "flux", "J", "j"]

def try_read_csv(file_path):
    """
    Try reading CSV with multiple encodings (utf-8-sig → utf-8 → gbk)
    Args:
        file_path: Full path to CSV file
    Returns:
        (pd.DataFrame, str): DataFrame of loaded data + used encoding
    Raises:
        Exception: If all encodings fail
    """
    encodings = ["utf-8-sig", "utf-8", "gbk"]
    last_error = None
    for encoding in encodings:
        try:
            df = pd.read_csv(file_path, encoding=encoding)
            return df, encoding
        except Exception as e:
            last_error = e
    raise last_error

def pick_column(columns, candidates):
    """
    Match target column from candidates (case-insensitive, ignores leading/trailing spaces)
    Args:
        columns: List of existing column names in DataFrame
        candidates: List of candidate column names to match
    Returns:
        str or None: Matched column name (None if no match)
    """
    normalized_columns = {str(col).strip(): col for col in columns}
    # Add lowercase mapping for case-insensitive matching
    for col in list(normalized_columns.keys()):
        normalized_columns[col.lower()] = normalized_columns[col]
    
    for candidate in candidates:
        if candidate in normalized_columns:
            return normalized_columns[candidate]
        if candidate.lower() in normalized_columns:
            return normalized_columns[candidate.lower()]
    return None

# ================== 1) Model & Objective Functions ==================
def unified_fouling_model(params, time, J0, exp_floor=-50.0):
    """
    Corrected unified fouling model (Equation 8):
    J(t) = J0 * (1+c1*t)^(-2a) * exp(-b*c2*t) * (1+c3*t)^(-(1-b)) * (1+c4*t)^(-(1-a)/2)
    Where:
        c1 = 10*Ks*J0/2, c2 = 10*Kb, c3 = 10*Ki*J0, c4 = 20*Kc*J0²
        params = (Ks, Kc, Kb, Ki, a, b) → model coefficients
        J0 = initial flux at t=0
    Args:
        params: Tuple of model coefficients (Ks, Kc, Kb, Ki, a, b)
        time: Time array (seconds)
        J0: Initial flux value
        exp_floor: Minimum value for exponent (prevents exp underflow)
    Returns:
        np.ndarray: Predicted flux values
    """
    Ks, Kc, Kb, Ki, a, b = params
    
    # Intermediate coefficients (consistent with model derivation)
    c1 = 10.0 * Ks * J0 / 2.0
    c2 = 10.0 * Kb
    c3 = 10.0 * Ki * J0
    c4 = 20.0 * Kc * J0 ** 2
    
    # Calculate bases (avoid division by zero)
    base1 = np.maximum(1.0 + c1 * time, NUMERICAL_EPS)
    base3 = np.maximum(1.0 + c3 * time, NUMERICAL_EPS)
    base4 = np.maximum(1.0 + c4 * time, NUMERICAL_EPS)
    
    # Model terms
    term1 = base1 ** (-2.0 * a)
    exponent = -b * c2 * time
    exponent = np.maximum(exponent, exp_floor)  # Prevent exponential underflow
    term2 = np.exp(exponent)
    term3 = base3 ** (-(1.0 - b))
    term4 = base4 ** (-(1.0 - a) / 2.0)
    
    # Predicted flux (ensure non-negative)
    flux_pred = J0 * term1 * term2 * term3 * term4
    return np.maximum(flux_pred, NUMERICAL_EPS)

def huber_loss(residual, delta):
    """
    Huber loss for robust optimization (less sensitive to outliers than MSE)
    Args:
        residual: Prediction error (y_obs - y_pred)
        delta: Threshold between quadratic (small errors) and linear (large errors) loss
    Returns:
        np.ndarray: Huber loss values
    """
    abs_residual = np.abs(residual)
    quadratic_loss = 0.5 * (abs_residual ** 2)
    linear_loss = delta * (abs_residual - 0.5 * delta)
    return np.where(abs_residual <= delta, quadratic_loss, linear_loss)

def objective_function(params, time, flux_obs, J0):
    """
    Objective function for model optimization (minimize loss)
    Args:
        params: Tuple of model coefficients (Ks, Kc, Kb, Ki, a, b)
        time: Time array (seconds)
        flux_obs: Observed flux array
        J0: Initial flux value
    Returns:
        float: Mean loss (lower = better fit)
    """
    flux_pred = unified_fouling_model(params, time, J0)
    # Filter valid (finite) observations and predictions
    valid_mask = np.isfinite(flux_obs) & np.isfinite(flux_pred)
    flux_obs_valid = flux_obs[valid_mask]
    flux_pred_valid = flux_pred[valid_mask]
    
    if flux_obs_valid.size == 0:
        return 1e9  # Penalty for no valid data
    
    # Calculate residual (log-domain if enabled)
    if USE_LOG_FIT:
        residual = np.log(flux_obs_valid + NUMERICAL_EPS) - np.log(flux_pred_valid + NUMERICAL_EPS)
    else:
        residual = flux_obs_valid - flux_pred_valid
    
    # Calculate loss (Huber or MSE)
    if USE_HUBER:
        return np.mean(huber_loss(residual, HUBER_DELTA))
    else:
        return np.mean(residual ** 2)

def objective_with_regularization(params, time, flux_obs, J0, whole_params, lam=SEG_LAMBDA):
    """
    Objective function with L2 regularization (for stage-wise refitting)
    Prevents stage parameters from deviating too far from whole-section parameters
    Args:
        params: Stage-wise model coefficients
        time: Time array (seconds, relative to stage start)
        flux_obs: Observed flux array for the stage
        J0: Initial flux for the stage
        whole_params: Whole-section optimized parameters (regularization reference)
        lam: Regularization strength
    Returns:
        float: Combined data loss + regularization loss
    """
    # Data fitting loss
    data_loss = objective_function(params, time, flux_obs, J0)
    # L2 regularization loss (normalized by parameter range)
    param_diff = (np.array(params) - np.array(whole_params)) / (PARAM_SPAN + NUMERICAL_EPS)
    reg_loss = lam * np.sum(param_diff ** 2)
    return data_loss + reg_loss

# ================== 2) Real-Coded Genetic Algorithm ==================
def genetic_algorithm_optimization(objective_fn, bounds,
                                  pop_size=GA_POPULATION,
                                  generations=GA_GENERATIONS,
                                  mut_rate=GA_MUTATION_RATE,
                                  elite_size=GA_ELITE_COUNT,
                                  seed=RANDOM_SEED,
                                  obj_args=()):
    """
    Real-coded Genetic Algorithm for parameter optimization (minimizes objective function)
    Args:
        objective_fn: Function to minimize (takes params + obj_args as inputs)
        bounds: List of (low, high) tuples for each parameter
        pop_size: Number of individuals per generation
        generations: Number of evolution cycles
        mut_rate: Probability of mutation per parameter
        elite_size: Number of top-performing individuals to retain
        seed: Random seed for reproducibility
        obj_args: Additional arguments for objective_fn
    Returns:
        np.ndarray: Optimal parameters (minimizing objective_fn)
    """
    rng = np.random.default_rng(seed)
    dim = len(bounds)
    
    # Initialize population (uniform distribution within bounds)
    population = rng.random((pop_size, dim))
    for i in range(dim):
        low, high = bounds[i]
        population[:, i] = low + population[:, i] * (high - low)
    
    def calculate_fitness(individual):
        """Calculate fitness of a single individual (lower = better)"""
        try:
            return float(objective_fn(individual, *obj_args))
        except Exception:
            return 1e9  # Penalty for invalid calculations
    
    def tournament_selection(pop, k=3):
        """Tournament selection (select best individual from k random candidates)"""
        candidate_indices = rng.integers(0, len(pop), size=k)
        candidate_fitness = [calculate_fitness(pop[idx]) for idx in candidate_indices]
        return pop[candidate_indices[np.argmin(candidate_fitness)]].copy()
    
    def mutate_individual(individual):
        """Gaussian mutation (clipped to parameter bounds)"""
        for i in range(dim):
            if rng.random() < mut_rate:
                low, high = bounds[i]
                # Mutation step proportional to parameter range
                mutation_step = rng.normal(0, 0.1 * (high - low))
                individual[i] = np.clip(individual[i] + mutation_step, low, high)
        return individual
    
    # Evolution loop
    for _ in range(generations):
        # Evaluate fitness for all individuals
        fitness_scores = np.array([calculate_fitness(ind) for ind in population])
        
        # Retain elite individuals (top performers)
        elite_indices = np.argsort(fitness_scores)[:elite_size]
        new_population = population[elite_indices].copy()
        
        # Generate offspring via selection + crossover + mutation
        while len(new_population) < pop_size:
            # Tournament selection for parents
            parent1 = tournament_selection(population)
            parent2 = tournament_selection(population)
            
            # Single-point crossover
            crossover_point = rng.integers(1, dim)
            offspring = np.concatenate([parent1[:crossover_point], parent2[crossover_point:]])
            
            # Mutation
            offspring = mutate_individual(offspring)
            
            new_population = np.vstack([new_population, offspring])
        
        # Replace old population with new generation
        population = new_population
    
    # Get optimal parameters (minimum fitness)
    final_fitness = np.array([calculate_fitness(ind) for ind in population])
    optimal_params = population[np.argmin(final_fitness)]
    return optimal_params

def fit_unified_model(time, flux_obs, J0, seed=RANDOM_SEED):
    """
    Fit unified fouling model using GA optimization
    Args:
        time: Time array (seconds)
        flux_obs: Observed flux array
        J0: Initial flux value
        seed: Random seed for reproducibility
    Returns:
        np.ndarray: Optimized model coefficients (Ks, Kc, Kb, Ki, a, b)
    """
    if len(time) < 10:
        return np.array([0.1, 0.1, 0.1, 0.1, 0.5, 0.5])  # Default params for small datasets
    objective_args = (time, flux_obs, J0)
    return genetic_algorithm_optimization(
        objective_function,
        PARAM_BOUNDS,
        seed=seed,
        obj_args=objective_args
    )

def fit_stage_with_regularization(time_rel, flux_seg, J0_seg, whole_params, lam=SEG_LAMBDA, seed=RANDOM_SEED):
    """
    Fit stage-wise model with L2 regularization (reference: whole-section parameters)
    Args:
        time_rel: Relative time array (seconds, starting from 0 for the stage)
        flux_seg: Observed flux array for the stage
        J0_seg: Initial flux for the stage (local or global)
        whole_params: Whole-section optimized parameters (regularization reference)
        lam: Regularization strength
        seed: Random seed for reproducibility
    Returns:
        np.ndarray: Optimized stage-wise parameters
    """
    objective_args = (time_rel, flux_seg, J0_seg, whole_params, lam)
    return genetic_algorithm_optimization(
        objective_with_regularization,
        PARAM_BOUNDS,
        seed=seed,
        obj_args=objective_args
    )

# ================== 3) Fouling Mechanism Contribution Decomposition ==================
def calculate_mechanism_rates(params, time, J0):
    """
    Calculate instantaneous contribution rates of four fouling mechanisms:
    s1 (Standard Blocking): -2a*c1/(1+c1*t)
    s2 (Complete Blocking): -b*c2
    s3 (Intermediate Blocking): -(1-b)*c3/(1+c3*t)
    s4 (Cake Filtration): -(1-a)*c4/[2*(1+c4*t)]
    Where:
        c1=10*Ks*J0/2, c2=10*Kb, c3=10*Ki*J0, c4=20*Kc*J0²
    Args:
        params: Model coefficients (Ks, Kc, Kb, Ki, a, b)
        time: Time array (seconds)
        J0: Initial flux value
    Returns:
        tuple: (s1, s2, s3, s4) → instantaneous rates of each mechanism
    """
    Ks, Kc, Kb, Ki, a, b = params
    c1 = 10.0 * Ks * J0 / 2.0
    c2 = 10.0 * Kb
    c3 = 10.0 * Ki * J0
    c4 = 20.0 * Kc * J0 ** 2
    
    s1 = - (2.0 * a) * c1 / (1.0 + c1 * time + NUMERICAL_EPS)
    s2 = - b * c2 * np.ones_like(time)
    s3 = - (1.0 - b) * c3 / (1.0 + c3 * time + NUMERICAL_EPS)
    s4 = - (1.0 - a) * c4 / (2.0 * (1.0 + c4 * time + NUMERICAL_EPS))
    return s1, s2, s3, s4

def calculate_fouling_proportions(time, rate_tuple):
    """
    Calculate cumulative contribution proportions of each fouling mechanism:
    D_i = -∫s_i(t)dt ≥ 0 (cumulative contribution of mechanism i)
    η_i = D_i / ΣD_i (proportion of mechanism i, sum to 1)
    Args:
        time: Time array (seconds)
        rate_tuple: Tuple of instantaneous rates (s1, s2, s3, s4)
    Returns:
        np.ndarray: Proportions [η1, η2, η3, η4] (Standard/Complete/Intermediate/Cake)
    """
    cumulative_contributions = []
    for rate in rate_tuple:
        # Cumulative contribution (negative integral of rate)
        cumul = -np.trapz(rate, time)
        cumulative_contributions.append(max(cumul, 0.0))  # Ensure non-negative
    
    total_contribution = sum(cumulative_contributions) + NUMERICAL_EPS
    return np.array([contrib / total_contribution for contrib in cumulative_contributions])

# ================== 4) Utilities: Data Cleaning & Group ID Extraction ==================
def clean_data_series(time, flux, trim_tail_frac=TRIM_TAIL_FRAC):
    """
    Clean time and flux data: remove NaN/Infinite values + trim tail (optional)
    Args:
        time: Raw time array
        flux: Raw flux array
        trim_tail_frac: Fraction of tail data to trim (0 = no trimming)
    Returns:
        (np.ndarray, np.ndarray): Cleaned time and flux arrays
    """
    # Remove NaN/Infinite values
    valid_mask = np.isfinite(time) & np.isfinite(flux)
    time_clean = time[valid_mask]
    flux_clean = flux[valid_mask]
    
    if len(time_clean) == 0:
        return time_clean, flux_clean
    
    # Trim tail fraction (remove extreme values at the end)
    if trim_tail_frac > 0:
        trim_idx = int(round(len(time_clean) * (1.0 - trim_tail_frac)))
        trim_idx = max(trim_idx, 5)  # Keep at least 5 points
        time_clean = time_clean[:trim_idx]
        flux_clean = flux_clean[:trim_idx]
    
    return time_clean, flux_clean

def extract_group_id(file_name: str):
    """
    Extract group ID from filename (matches pattern: "数据{number}.csv")
    Args:
        file_name: Name of CSV file (e.g., "数据003.csv")
    Returns:
        int or None: Extracted group ID (None if no match)
    """
    match = re.search(r'数据(\d+)\.csv$', file_name, flags=re.IGNORECASE)
    return int(match.group(1)) if match else None

# ================== 5) Batch Processing Main Workflow ==================
def run_batch_analysis(data_dir,
                       exclude_files=exclude_files,
                       split_ratio=split_ratio,
                       use_local_J0=use_local_J0_for_segments,
                       generate_plots=make_plots,
                       output_csv_path=save_csv_path):
    """
    Batch process all SA membrane fouling data files:
    1. Read/clean data (multi-encoding support + column name compatibility)
    2. Whole-section fitting + mechanism proportion calculation
    3. Three-stage fitting (early/middle/late) with regularization + auto-parameter selection
    4. Generate fitting plots (whole-section + stages)
    5. Save results to CSV + run logs (TXT/CSV)
    6. Print average fouling proportions to console
    Args:
        data_dir: Path to directory containing SA CSV data files
        exclude_files: Tuple of filenames to exclude (by substring)
        split_ratio: Two-element tuple for stage split (early:middle:late)
        use_local_J0: Use local J0 for each stage (True) or global J0 (False)
        generate_plots: Generate and display fitting plots (True/False)
        output_csv_path: Path to save summary CSV (empty = skip)
    """
    # Validate input directory
    if not data_dir or not os.path.isdir(data_dir):
        print(f"[Fatal Error] Invalid data directory: {data_dir}")
        return
    
    # Get valid CSV files (sorted + exclude specified files)
    try:
        file_list = sorted([
            f for f in os.listdir(data_dir)
            if f.lower().endswith('.csv') and not any(excl in f for excl in exclude_files)
        ])
    except Exception as e:
        print(f"[Fatal Error] Failed to list files in directory: {data_dir} | Error: {e}")
        return
    
    file_paths = [os.path.join(data_dir, f) for f in file_list]
    if not file_list:
        print(f"[Error] No valid CSV files found in: {data_dir}")
        return
    
    # Initialize storage for results
    summary_rows = []
    whole_section_proportions = []
    stage_proportions = {"EARLY": [], "MIDDLE": [], "LATE": []}
    
    # Process each file
    for idx, file_path in enumerate(file_paths, 1):
        file_name = os.path.basename(file_path)
        group_id = extract_group_id(file_name) or idx
        
        # ============ Step 1: Read Data (Multi-Encoding Support) ============
        try:
            df, encoding = try_read_csv(file_path)
        except Exception as e:
            print(f"[Error] Failed to read file: {file_name} | Error: {e}")
            log_record(file_name, "error", reason=f"CSV read failed: {e}")
            continue
        
        # Match time and flux columns
        time_col = pick_column(df.columns, TIME_COLUMN_CANDIDATES)
        flux_col = pick_column(df.columns, FLUX_COLUMN_CANDIDATES)
        if time_col is None or flux_col is None:
            print(f"[Skipped] {file_name}: Missing required columns (time/flux)")
            log_record(
                file_name, "skipped", reason="Missing required columns (time/flux)",
                raw_n=len(df), encoding=encoding
            )
            continue
        
        # Convert columns to numeric (coerce errors to NaN)
        try:
            time_raw = pd.to_numeric(df[time_col], errors="coerce").values.astype(float)
            flux_raw = pd.to_numeric(df[flux_col], errors="coerce").values.astype(float)
        except Exception as e:
            print(f"[Skipped] {file_name}: Failed to convert columns to numeric | Error: {e}")
            log_record(
                file_name, "skipped", reason="Column conversion to numeric failed",
                raw_n=len(df), encoding=encoding, t_col=time_col, j_col=flux_col
            )
            continue
        
        raw_point_count = len(time_raw)
        
        # ============ Step 2: Clean Data ============
        time_clean, flux_clean = clean_data_series(time_raw, flux_raw, TRIM_TAIL_FRAC)
        cleaned_point_count = len(time_clean)
        
        if cleaned_point_count < 5:
            print(f"[Skipped] {file_name}: Insufficient cleaned data points (count={cleaned_point_count} < 5)")
            log_record(
                file_name, "skipped", reason="Insufficient cleaned data points (<5)",
                raw_n=raw_point_count, clean_n=cleaned_point_count,
                encoding=encoding, t_col=time_col, j_col=flux_col
            )
            continue
        
        print(f"[Processing] {file_name} | Encoding={encoding} | Raw Points={raw_point_count} | Cleaned Points={cleaned_point_count} | Trim Fraction={TRIM_TAIL_FRAC}")
        
        # Initial flux for whole section
        J0_whole = flux_clean[0]
        
        # ============ Step 3: Whole-Section Fitting ============
        try:
            # Fit unified model
            whole_params = fit_unified_model(time_clean, flux_clean, J0_whole, seed=RANDOM_SEED)
            flux_pred_whole = unified_fouling_model(whole_params, time_clean, J0_whole)
            
            # Calculate R² score (only on finite values)
            r2_valid_mask = np.isfinite(flux_clean) & np.isfinite(flux_pred_whole)
            if not np.any(r2_valid_mask):
                raise ValueError("All predictions/observations are non-finite for whole-section fitting")
            r2_whole = r2_score(flux_clean[r2_valid_mask], flux_pred_whole[r2_valid_mask])
        except Exception as e:
            print(f"[Error] Whole-section fitting failed: {file_name} | Error: {e}")
            log_record(
                file_name, "error", reason=f"Whole-section fitting failed: {e}",
                raw_n=raw_point_count, clean_n=cleaned_point_count,
                encoding=encoding, t_col=time_col, j_col=flux_col
            )
            continue
        
        # Calculate whole-section fouling proportions
        try:
            mechanism_rates_whole = calculate_mechanism_rates(whole_params, time_clean, J0_whole)
            fouling_props_whole = calculate_fouling_proportions(time_clean, mechanism_rates_whole)
            if not np.all(np.isfinite(fouling_props_whole)):
                raise ValueError("Non-finite values in whole-section fouling proportions")
            whole_section_proportions.append(fouling_props_whole)
        except Exception as e:
            print(f"[Error] Whole-section proportion calculation failed: {file_name} | Error: {e}")
            log_record(
                file_name, "error", reason=f"Whole-section proportion calculation failed: {e}",
                raw_n=raw_point_count, clean_n=cleaned_point_count,
                encoding=encoding, t_col=time_col, j_col=flux_col
            )
            continue
        
        # ============ Step 4: Three-Stage Fitting ============
        total_points = len(time_clean)
        early_end_idx = int(total_points * split_ratio[0])
        middle_end_idx = int(total_points * split_ratio[1])
        
        # Define stages (early/middle/late)
        stages = {
            "EARLY": (time_clean[:early_end_idx], flux_clean[:early_end_idx]),
            "MIDDLE": (time_clean[early_end_idx:middle_end_idx], flux_clean[early_end_idx:middle_end_idx]),
            "LATE": (time_clean[middle_end_idx:], flux_clean[middle_end_idx:])
        }
        
        # Initialize stage-wise metrics
        stage_metrics = {
            "EARLY": {"r2": np.nan, "adopted_refit": False, "params": [np.nan]*6, "props": np.array([np.nan]*4)},
            "MIDDLE": {"r2": np.nan, "adopted_refit": False, "params": [np.nan]*6, "props": np.array([np.nan]*4)},
            "LATE": {"r2": np.nan, "adopted_refit": False, "params": [np.nan]*6, "props": np.array([np.nan]*4)}
        }
        
        try:
            for stage_name, (time_stage_raw, flux_stage_raw) in stages.items():
                # Clean stage data (no tail trimming for stages)
                time_stage, flux_stage = clean_data_series(time_stage_raw, flux_stage_raw, trim_tail_frac=0.0)
                if len(time_stage) < 5:
                    print(f"  - {stage_name} stage: Insufficient data points (<5) → skipped")
                    continue
                
                # Relative time (start from 0 for the stage)
                time_rel = time_stage - time_stage[0]
                # Initial flux for the stage (local or global)
                J0_stage = flux_stage[0] if use_local_J0 else J0_whole
                
                # Baseline: Use whole-section parameters
                flux_pred_baseline = unified_fouling_model(whole_params, time_rel, J0_stage)
                baseline_valid_mask = np.isfinite(flux_stage) & np.isfinite(flux_pred_baseline)
                r2_baseline = r2_score(flux_stage[baseline_valid_mask], flux_pred_baseline[baseline_valid_mask]) if np.any(baseline_valid_mask) else np.nan
                
                # Stage-wise refitting with regularization
                stage_params = fit_stage_with_regularization(
                    time_rel, flux_stage, J0_stage, whole_params,
                    lam=SEG_LAMBDA, seed=RANDOM_SEED
                )
                flux_pred_refit = unified_fouling_model(stage_params, time_rel, J0_stage)
                refit_valid_mask = np.isfinite(flux_stage) & np.isfinite(flux_pred_refit)
                r2_refit = r2_score(flux_stage[refit_valid_mask], flux_pred_refit[refit_valid_mask]) if np.any(refit_valid_mask) else np.nan
                
                # Automatic parameter selection (refit vs baseline)
                if np.isnan(r2_baseline) and not np.isnan(r2_refit):
                    selected_params = stage_params
                    adopted_refit = True
                    selected_r2 = r2_refit
                elif np.isnan(r2_refit):
                    selected_params = whole_params
                    adopted_refit = False
                    selected_r2 = r2_baseline
                else:
                    if r2_refit > r2_baseline:
                        selected_params = stage_params
                        adopted_refit = True
                        selected_r2 = r2_refit
                    else:
                        selected_params = whole_params
                        adopted_refit = False
                        selected_r2 = r2_baseline
                
                # Calculate stage-wise fouling proportions
                stage_rates = calculate_mechanism_rates(selected_params, time_rel, J0_stage)
                stage_props = calculate_fouling_proportions(time_rel, stage_rates)
                
                # Update stage metrics
                stage_metrics[stage_name]["r2"] = selected_r2
                stage_metrics[stage_name]["adopted_refit"] = adopted_refit
                stage_metrics[stage_name]["params"] = list(selected_params)
                stage_metrics[stage_name]["props"] = stage_props
                
                # Save proportions for average calculation
                stage_proportions[stage_name].append(stage_props)
                
                # Generate stage-wise plot (if enabled)
                if generate_plots:
                    plot_valid_mask = np.isfinite(flux_stage) & np.isfinite(flux_pred_refit)
                    plt.figure(figsize=(6, 4))
                    plt.plot(time_stage[plot_valid_mask], flux_stage[plot_valid_mask], 'bo', markersize=3, label="Observed")
                    plt.plot(time_stage[plot_valid_mask], flux_pred_refit[plot_valid_mask], 'g--', linewidth=1.5,
                             label=f"Unified Model (R²={selected_r2:.3f})")
                    plot_title = f"Stage Fitting - Group {group_id} ({stage_name})"
                    plot_title += " [Stage Refit]" if adopted_refit else " [Whole Params]"
                    plt.title(plot_title)
                    plt.xlabel("Time (s)")
                    plt.ylabel("Flux")
                    plt.legend(frameon=False, fontsize=9)
                    plt.grid(True, alpha=0.3)
                    plt.tight_layout()
                    plt.show()
                    plt.close()
        
        except Exception as e:
            print(f"[Error] Stage-wise processing failed: {file_name} | Error: {e}")
            log_record(
                file_name, "error", reason=f"Stage-wise processing failed: {e}",
                raw_n=raw_point_count, clean_n=cleaned_point_count,
                encoding=encoding, t_col=time_col, j_col=flux_col
            )
            continue
        
        # ============ Step 5: Generate Whole-Section Plot (if enabled) ============
        if generate_plots:
            whole_plot_valid_mask = np.isfinite(flux_clean) & np.isfinite(flux_pred_whole)
            plt.figure(figsize=(6, 4))
            plt.plot(time_clean[whole_plot_valid_mask], flux_clean[whole_plot_valid_mask], 'bo', markersize=3, label="Observed")
            plt.plot(time_clean[whole_plot_valid_mask], flux_pred_whole[whole_plot_valid_mask], 'g--', linewidth=1.5,
                     label=f"Unified Model (R²={r2_whole:.3f})")
            plt.title(f"Whole-Section Fitting - Group {group_id}")
            plt.xlabel("Time (s)")
            plt.ylabel("Flux")
            plt.legend(frameon=False, fontsize=9)
            plt.grid(True, alpha=0.3)
            plt.tight_layout()
            plt.show()
            plt.close()
        
        # ============ Step 6: Compile Summary Row ============
        summary_row = {
            "group": file_name,
            "group_id": group_id,
            "encoding": encoding,
            "time_column": time_col,
            "flux_column": flux_col,
            "raw_data_points": raw_point_count,
            "cleaned_data_points": cleaned_point_count,
            "initial_flux_J0": J0_whole,
            # Whole-section results
            "R2_whole_section": r2_whole,
            "Ks_whole": whole_params[0], "Kc_whole": whole_params[1], "Kb_whole": whole_params[2],
            "Ki_whole": whole_params[3], "a_whole": whole_params[4], "b_whole": whole_params[5],
            "eta1_standard_whole": fouling_props_whole[0],
            "eta2_complete_whole": fouling_props_whole[1],
            "eta3_intermediate_whole": fouling_props_whole[2],
            "eta4_cake_whole": fouling_props_whole[3],
            # Early stage results
            "R2_early": stage_metrics["EARLY"]["r2"],
            "adopt_refit_early": stage_metrics["EARLY"]["adopted_refit"],
            "Ks_early": stage_metrics["EARLY"]["params"][0], "Kc_early": stage_metrics["EARLY"]["params"][1],
            "Kb_early": stage_metrics["EARLY"]["params"][2], "Ki_early": stage_metrics["EARLY"]["params"][3],
            "a_early": stage_metrics["EARLY"]["params"][4], "b_early": stage_metrics["EARLY"]["params"][5],
            "eta1_standard_early": stage_metrics["EARLY"]["props"][0],
            "eta2_complete_early": stage_metrics["EARLY"]["props"][1],
            "eta3_intermediate_early": stage_metrics["EARLY"]["props"][2],
            "eta4_cake_early": stage_metrics["EARLY"]["props"][3],
            # Middle stage results
            "R2_middle": stage_metrics["MIDDLE"]["r2"],
            "adopt_refit_middle": stage_metrics["MIDDLE"]["adopted_refit"],
            "Ks_middle": stage_metrics["MIDDLE"]["params"][0], "Kc_middle": stage_metrics["MIDDLE"]["params"][1],
            "Kb_middle": stage_metrics["MIDDLE"]["params"][2], "Ki_middle": stage_metrics["MIDDLE"]["params"][3],
            "a_middle": stage_metrics["MIDDLE"]["params"][4], "b_middle": stage_metrics["MIDDLE"]["params"][5],
            "eta1_standard_middle": stage_metrics["MIDDLE"]["props"][0],
            "eta2_complete_middle": stage_metrics["MIDDLE"]["props"][1],
            "eta3_intermediate_middle": stage_metrics["MIDDLE"]["props"][2],
            "eta4_cake_middle": stage_metrics["MIDDLE"]["props"][3],
            # Late stage results
            "R2_late": stage_metrics["LATE"]["r2"],
            "adopt_refit_late": stage_metrics["LATE"]["adopted_refit"],
            "Ks_late": stage_metrics["LATE"]["params"][0], "Kc_late": stage_metrics["LATE"]["params"][1],
            "Kb_late": stage_metrics["LATE"]["params"][2], "Ki_late": stage_metrics["LATE"]["params"][3],
            "a_late": stage_metrics["LATE"]["params"][4], "b_late": stage_metrics["LATE"]["params"][5],
            "eta1_standard_late": stage_metrics["LATE"]["props"][0],
            "eta2_complete_late": stage_metrics["LATE"]["props"][1],
            "eta3_intermediate_late": stage_metrics["LATE"]["props"][2],
            "eta4_cake_late": stage_metrics["LATE"]["props"][3],
            # Fitting configuration
            "use_log_fit": USE_LOG_FIT,
            "use_huber_loss": USE_HUBER,
            "huber_delta": HUBER_DELTA,
            "trim_tail_fraction": TRIM_TAIL_FRAC,
            "use_local_J0_for_stages": use_local_J0,
            "stage_regularization_lambda": SEG_LAMBDA
        }
        summary_rows.append(summary_row)
        
        # Log successful processing
        log_record(
            file_name, "processed", reason="",
            raw_n=raw_point_count, clean_n=cleaned_point_count,
            encoding=encoding, t_col=time_col, j_col=flux_col,
            notes=f"R2_whole={r2_whole:.3f}"
        )
    
    # ============ Step 7: Print Average Fouling Proportions ============
    print("\n=== Average Fouling Proportions (Whole-Section Analysis) ===")
    if len(whole_section_proportions) > 0:
        avg_whole = np.nanmean(np.vstack(whole_section_proportions), axis=0)
        print(f"Standard Blocking (η1): {avg_whole[0]:.4f}")
        print(f"Complete Blocking (η2): {avg_whole[1]:.4f}")
        print(f"Intermediate Blocking (η3): {avg_whole[2]:.4f}")
        print(f"Cake Filtration (η4): {avg_whole[3]:.4f}")
    else:
        print("No valid whole-section results for average calculation.")
    
    print("\n=== Average Fouling Proportions (Three-Stage Analysis, Selected Params) ===")
    for stage_name in ["EARLY", "MIDDLE", "LATE"]:
        props_list = stage_proportions[stage_name]
        if len(props_list) > 0:
            avg_stage = np.nanmean(np.vstack(props_list), axis=0)
            print(f"\n{stage_name} Stage:")
            print(f"  Standard Blocking (η1): {avg_stage[0]:.4f}")
            print(f"  Complete Blocking (η2): {avg_stage[1]:.4f}")
            print(f"  Intermediate Blocking (η3): {avg_stage[2]:.4f}")
            print(f"  Cake Filtration (η4): {avg_stage[3]:.4f}")
        else:
            print(f"\n{stage_name} Stage: No valid data for average calculation.")
    
    # ============ Step 8: Save Summary CSV ============
    if output_csv_path and summary_rows:
        summary_df = pd.DataFrame(summary_rows).sort_values("group_id")
        summary_df.to_csv(output_csv_path, index=False, encoding="utf-8-sig")
        print(f"\nSummary CSV saved to: {output_csv_path}")
    elif output_csv_path and not summary_rows:
        print("\n[Error] No valid results to save to CSV.")
    
    # ============ Step 9: Save Run Logs ============
    dump_run_log(data_dir)

# ================== Program Entry Point ==================
if __name__ == "__main__":
    np.random.seed(RANDOM_SEED)
    run_batch_analysis(
        data_dir=folder_path,
        exclude_files=exclude_files,
        split_ratio=split_ratio,
        use_local_J0=use_local_J0_for_segments,
        generate_plots=make_plots,
        output_csv_path=save_csv_path
    )