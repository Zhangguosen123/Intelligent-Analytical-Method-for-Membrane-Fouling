# -*- coding: utf-8 -*-
"""
Membrane Fouling Model v3 (Robust Reading + Column Normalization + Full Visualization Suite)
Core Features:
- Robust CSV reading with multi-encoding fallback (utf-8-sig/utf-8/gbk/latin1)
- Column name normalization: Remove BOM/whitespace/full-width brackets, lowercase, map synonyms to "time_s" and "flux"
- Explicit group exclusion: Permanently exclude {6,7,14,15}; Skip {2,20,33} (no processing/fitting)
- No enhanced QC for any groups
Post-run visualization outputs (saved to `out_dir`):
1) R² Quality Inventory: Whole-segment histogram/violin/boxplot; Segment-wise R² distribution/comparison;
   Segment refit adoption rate & ΔR² distribution (boxplot/histogram/pie chart)
2) Fouling Contribution (η) Inventory: Whole-segment η boxplot/violin; Segment-wise η (3×4) boxplot;
   Group-wise stacked bar chart (η1~η4)
3) Parameter Distribution & Correlation: 6-parameter histogram; Pairwise correlation heatmap;
   Parameter vs R² (scatter + fitting line)
4) Diagnostics: Observed vs Predicted (whole-segment) scatter; Residual vs Time; Top-N groups' S(t) & s_i(t)
5) GA Convergence Curves
"""

import os
import re
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import r2_score

# ================== Global Configuration (Set by User) ==================
# Data directory (relative/absolute path)
folder_path = r""  # e.g., r"./data/HA/model_data" or r"C:\path\to\HA_model_data"

# Excluded group IDs (permanent exclusion)
exclude_ids = {6, 7, 14, 15}
# Special skipped groups (no processing/fitting: 2, 20, 33)
special_skip_ids = {2, 20, 33}

# Segment split ratio (early:middle:late = split_ratio[0] : split_ratio[1]-split_ratio[0] : 1-split_ratio[1])
split_ratio = (0.25, 0.65)
# Use local initial flux (J0) for segment fitting (True/False)
use_local_J0_for_segments = True
# Show per-group fitting plots (interactive, not saved)
make_plots = True
# Path to save results CSV (leave empty to skip CSV export)
save_csv_path = r""  # e.g., r"./results/HA_model_fixed_formula.csv"

# Directory to save all visualization outputs (auto-created if not exists)
out_dir = r""  # e.g., r"./visualizations/HA_model_fixed_formula"
if out_dir:
    os.makedirs(out_dir, exist_ok=True)

# Robust Fitting Options
USE_LOG_FIT = True               # Use log-space fitting (reduces magnitude bias)
USE_HUBER = True                 # Use Huber loss (robust to outliers)
HUBER_DELTA = 0.002              # Delta parameter for Huber loss
TRIM_TAIL_FRAC = 0.01            # Fraction of tail data to trim (0=no trimming)

# Genetic Algorithm (GA) Hyperparameters
GA_POP = 80                      # Population size
GA_GEN = 150                     # Number of generations
GA_MUT = 0.10                    # Mutation rate (0-1)
GA_ELITE = 2                     # Number of elite individuals to retain
RANDOM_SEED = 42                 # Random seed for reproducibility

# Regularization strength for segment refitting
SEG_LAMBDA = 1e-3

# Parameter Bounds (Ks, Kc, Kb, Ki, a, b)
BOUNDS = [(0, 1)] * 4 + [(0.05, 1)] * 2
SPAN = np.array([hi - lo for (lo, hi) in BOUNDS], dtype=float)  # Parameter range span (for regularization)

# Numerical Safety Threshold (avoid division by zero/underflow)
EPS = 1e-12

# Number of Top-N groups to plot S(t) curves (0=disable)
TOPN_S_CURVES = 6

# ================== 0) Robust CSV Reading + Column Normalization ==================
def read_csv_robust(path):
    """
    Robust CSV reading with multi-encoding fallback.
    Attempts encodings in order: utf-8-sig → utf-8 → gbk → latin1
    Returns: (DataFrame, used_encoding)
    Raises RuntimeError if all encodings fail.
    """
    encodings = ("utf-8-sig", "utf-8", "gbk", "latin1")
    for enc in encodings:
        try:
            df = pd.read_csv(path, encoding=enc)
            return df, enc
        except Exception:
            continue
    raise RuntimeError(f"Failed to read file with all tested encodings: {path}")

def normalize_cols_to_standard(df):
    """
    Normalize diverse column names to standard labels: "time_s" (time) and "flux" (actual flux).
    Processing steps:
    1. Remove BOM, leading/trailing whitespace, full-width brackets
    2. Convert to lowercase and remove internal spaces
    3. Map synonyms to standard names:
       - Time synonyms: 时间s, 时间(s), times, time(s), time, t, 时间 → "time_s"
       - Flux synonyms: 实际通量, 通量, flux, j → "flux"
    """
    def normalize_key(column_name):
        """Helper to normalize column name for matching"""
        c = str(column_name).replace("\ufeff", "").strip()  # Remove BOM
        c = c.replace("（", "(").replace("）", ")")          # Replace full-width brackets
        c = c.replace(" ", "").lower()                      # Remove spaces + lowercase
        return c

    column_mapping = {}
    for col in df.columns:
        norm_col = normalize_key(col)
        # Map time-related columns
        if norm_col in {"时间s", "时间(s)", "times", "time(s)", "time", "t", "时间"}:
            column_mapping[col] = "time_s"
        # Map flux-related columns
        elif norm_col in {"实际通量", "通量", "flux", "j"}:
            column_mapping[col] = "flux"
    
    return df.rename(columns=column_mapping)

# ================== 1) Model & Objective Function (with Underflow Protection) ==================
def stage1_model(params, t, J0, exp_floor=-50.0):
    """
    Corrected unified four-mechanism fouling model (corresponds to derived equations (8)(10)):
    Formula:
        c1 = 10*Ks*J0/2, c2 = 10*Kb, c3 = 10*Ki*J0, c4 = 20*Kc*J0²
        J = J0 * (1+c1 t)^(-2a) * exp(-b c2 t) * (1+c3 t)^(-(1-b)) * (1+c4 t)^(-(1-a)/2)
    
    Parameters:
        params: Tuple (Ks, Kc, Kb, Ki, a, b)
        t: Time array (s)
        J0: Initial flux (t=0)
        exp_floor: Minimum value for exponential argument (prevents underflow)
    Returns:
        J_pred: Predicted flux array (non-negative)
    """
    Ks, Kc, Kb, Ki, a, b = params
    # Calculate intermediate coefficients
    c1 = 10.0 * Ks * J0 / 2.0
    c2 = 10.0 * Kb
    c3 = 10.0 * Ki * J0
    c4 = 20.0 * Kc * J0**2

    # Avoid division by zero/underflow
    base1 = np.maximum(1.0 + c1 * t, EPS)
    base3 = np.maximum(1.0 + c3 * t, EPS)
    base4 = np.maximum(1.0 + c4 * t, EPS)

    # Calculate model terms
    term1 = base1 ** (-2.0 * a)
    expo = -b * c2 * t
    expo = np.maximum(expo, exp_floor)  # Protect against exponential underflow
    term2 = np.exp(expo)
    term3 = base3 ** (-(1.0 - b))
    term4 = base4 ** (-(1.0 - a) / 2.0)

    # Predicted flux (ensure non-negative)
    J_pred = J0 * term1 * term2 * term3 * term4
    return np.maximum(J_pred, EPS)

def huber_loss(residual, delta):
    """Huber loss for robust optimization (less sensitive to outliers)"""
    abs_residual = np.abs(residual)
    quadratic_loss = 0.5 * (abs_residual ** 2)
    linear_loss = delta * (abs_residual - 0.5 * delta)
    return np.where(abs_residual <= delta, quadratic_loss, linear_loss)

def objective(params, t, J_obs, J0,
              use_log=USE_LOG_FIT,
              use_huber=USE_HUBER,
              delta=HUBER_DELTA,
              exp_floor=-50.0):
    """
    Objective function to minimize (for GA optimization):
    - Log-space fitting (optional) to reduce magnitude bias
    - Huber loss (optional) for outlier robustness
    """
    J_pred = stage1_model(params, t, J0, exp_floor=exp_floor)
    # Filter valid (finite) observations and predictions
    valid_mask = np.isfinite(J_obs) & np.isfinite(J_pred)
    if valid_mask.sum() < 5:  # Insufficient valid data → penalty
        return 1e9

    y_obs = J_obs[valid_mask]
    y_pred = J_pred[valid_mask]

    # Calculate residual (log-space or linear-space)
    if use_log:
        y_obs = np.maximum(y_obs, EPS)
        y_pred = np.maximum(y_pred, EPS)
        residual = np.log(y_obs) - np.log(y_pred)
    else:
        residual = y_obs - y_pred

    # Calculate loss
    return np.mean(huber_loss(residual, delta)) if use_huber else np.mean(residual ** 2)

def objective_with_reg(params, t, J_obs, J0, p_whole, lam=SEG_LAMBDA, exp_floor=-50.0):
    """
    Regularized objective function for segment refitting:
    - Combines data loss (from `objective`) and regularization loss (parameter proximity to whole-segment fit)
    """
    # Data loss (fit to segment data)
    data_loss = objective(
        params, t, J_obs, J0,
        use_log=USE_LOG_FIT, use_huber=USE_HUBER, delta=HUBER_DELTA,
        exp_floor=exp_floor
    )
    # Regularization loss (penalize deviation from whole-segment parameters)
    param_diff = (np.array(params) - np.array(p_whole)) / (SPAN + EPS)  # Normalized by parameter span
    reg_loss = lam * np.sum(param_diff ** 2)
    return data_loss + reg_loss

# ================== 2) Real-Coded GA (Returns Best Params + Convergence History) ==================
def genetic_algorithm(objective_fn, bounds,
                      pop_size=GA_POP, generations=GA_GEN,
                      mut_rate=GA_MUT, elite_size=GA_ELITE,
                      seed=RANDOM_SEED, obj_args=()):
    """
    Real-coded Genetic Algorithm for parameter optimization.
    Args:
        objective_fn: Objective function to minimize
        bounds: Parameter bounds [(lo1, hi1), (lo2, hi2), ...]
        pop_size: Number of individuals per generation
        generations: Number of evolution generations
        mut_rate: Mutation rate (0-1)
        elite_size: Number of elite individuals to retain per generation
        seed: Random seed for reproducibility
        obj_args: Additional arguments for objective function
    Returns:
        best_params: Optimal parameters (minimum objective value)
        conv_history: Convergence history (best fitness per generation)
    """
    rng = np.random.default_rng(seed)
    dim = len(bounds)

    # Initialize population (uniform distribution within bounds)
    population = rng.random((pop_size, dim))
    for i in range(dim):
        lo, hi = bounds[i]
        population[:, i] = lo + population[:, i] * (hi - lo)

    def calculate_fitness(individual):
        """Calculate fitness of an individual (lower = better)"""
        try:
            fitness_val = float(objective_fn(individual, *obj_args))
            return fitness_val if np.isfinite(fitness_val) else 1e9
        except Exception:
            return 1e9  # Penalty for invalid calculations

    # Track convergence history
    conv_history = []

    # Evolution loop
    for _ in range(generations):
        # Evaluate fitness for all individuals
        fitness_scores = np.array([calculate_fitness(ind) for ind in population])
        # Record best fitness of current generation
        conv_history.append(float(np.min(fitness_scores)))
        # Select elite individuals (top performers)
        elite_indices = np.argsort(fitness_scores)[:elite_size]
        new_population = population[elite_indices].copy()

        # Generate offspring until population size is restored
        while len(new_population) < pop_size:
            # Tournament selection (k=3)
            tourney_idx1 = rng.integers(0, len(population), size=3)
            parent1 = population[tourney_idx1[np.argmin(fitness_scores[tourney_idx1])]].copy()
            
            tourney_idx2 = rng.integers(0, len(population), size=3)
            parent2 = population[tourney_idx2[np.argmin(fitness_scores[tourney_idx2])]].copy()

            # Single-point crossover
            crossover_point = rng.integers(1, dim)
            offspring = np.concatenate([parent1[:crossover_point], parent2[crossover_point:]])

            # Gaussian mutation (clipped to bounds)
            for i in range(dim):
                if rng.random() < mut_rate:
                    lo, hi = bounds[i]
                    mutation_step = rng.normal(0, 0.1 * (hi - lo))  # Mutation step proportional to parameter range
                    offspring[i] = np.clip(offspring[i] + mutation_step, lo, hi)

            new_population = np.vstack([new_population, offspring])

        # Replace old population with new generation
        population = new_population

    # Final fitness evaluation
    final_fitness = np.array([calculate_fitness(ind) for ind in population])
    best_params = population[np.argmin(final_fitness)]
    conv_history.append(float(np.min(final_fitness)))  # Add final generation's best fitness

    return best_params, np.array(conv_history, dtype=float)

def fit_stage1_ga(t, J_obs, J0, seed=RANDOM_SEED, exp_floor=-50.0):
    """Fit stage1 model using Genetic Algorithm"""
    if len(t) < 10:  # Insufficient data → return default params + empty history
        return np.array([0.1, 0.1, 0.1, 0.1, 0.5, 0.5]), np.array([])
    # Objective function arguments
    obj_args = (t, J_obs, J0, USE_LOG_FIT, USE_HUBER, HUBER_DELTA, exp_floor)
    best_params, conv_history = genetic_algorithm(objective, BOUNDS, seed=seed, obj_args=obj_args)
    return best_params, conv_history

def fit_segment_ga_with_reg(t_rel, J_seg, J0_seg, p_whole, lam=SEG_LAMBDA, seed=RANDOM_SEED, exp_floor=-50.0):
    """Fit segment with regularization (proximity to whole-segment parameters)"""
    obj_args = (t_rel, J_seg, J0_seg, p_whole, lam, exp_floor)
    best_params, conv_history = genetic_algorithm(objective_with_reg, BOUNDS, seed=seed, obj_args=obj_args)
    return best_params, conv_history

# ================== 3) Mechanism Contribution Decomposition (Consistent with Eqs. (13)(14)) ==================
def mechanism_rates(params, t, J0):
    """
    Calculate instantaneous fouling rates (s1~s4, all ≤ 0) for each mechanism:
    s1 = - 2a c1 / (1 + c1 t)  → Standard blocking
    s2 = - b c2                → Complete blocking
    s3 = - (1-b) c3 / (1 + c3 t) → Intermediate blocking
    s4 = - (1-a) c4 / [2 (1 + c4 t)] → Cake filtration
    Returns: Tuple (s1, s2, s3, s4)
    """
    Ks, Kc, Kb, Ki, a, b = params
    # Intermediate coefficients (same as stage1_model)
    c1 = 10.0 * Ks * J0 / 2.0
    c2 = 10.0 * Kb
    c3 = 10.0 * Ki * J0
    c4 = 20.0 * Kc * J0**2

    # Calculate instantaneous rates
    s1 = - (2.0 * a) * c1 / (1.0 + c1 * t + EPS)
    s2 = - b * c2 * np.ones_like(t)
    s3 = - (1.0 - b) * c3 / (1.0 + c3 * t + EPS)
    s4 = - (1.0 - a) * c4 / (2.0 * (1.0 + c4 * t + EPS))

    return s1, s2, s3, s4

def shares_by_integral(t, s_tuple):
    """
    Calculate fouling contribution ratios (η1~η4) using integral of rates (Eqs. (14)–(18)):
    D_i = -∫ s_i(t) dt (cumulative fouling potential of mechanism i, non-negative)
    η_i = D_i / ΣD_j (contribution ratio of mechanism i, sum to 1)
    Returns: Array [η1, η2, η3, η4]
    """
    cumulative_potential = []
    for s_i in s_tuple:
        # Negative integral ensures non-negative cumulative potential
        D_i = -np.trapz(s_i, t)
        cumulative_potential.append(max(D_i, 0.0))  # Numerical stability (floor to 0)
    
    total_potential = sum(cumulative_potential) + EPS  # Avoid division by zero
    contribution_ratios = np.array([D_i / total_potential for D_i in cumulative_potential])
    return contribution_ratios

# ================== 4) Utility Functions ==================
def clean_series(t, J, trim_tail_frac=TRIM_TAIL_FRAC):
    """
    Clean time and flux data:
    1. Remove NaN/Inf values
    2. Trim tail data (optional, based on trim_tail_frac)
    Returns: (cleaned_t, cleaned_J)
    """
    # Filter finite values
    valid_mask = np.isfinite(t) & np.isfinite(J)
    t_clean = t[valid_mask]
    J_clean = J[valid_mask]

    if len(t_clean) == 0:
        return t_clean, J_clean

    # Trim tail data (keep first (1-trim_tail_frac) fraction of data)
    if trim_tail_frac > 0:
        keep_idx = int(round(len(t_clean) * (1.0 - trim_tail_frac)))
        keep_idx = max(keep_idx, 5)  # Keep at least 5 points
        t_clean = t_clean[:keep_idx]
        J_clean = J_clean[:keep_idx]

    return t_clean, J_clean

def get_group_id(filename: str):
    """Extract group ID from filename (matches pattern '数据{数字}.csv')"""
    match = re.search(r'数据(\d+)\.csv$', filename, flags=re.IGNORECASE)
    return int(match.group(1)) if match else None

# ================== 5) Main Workflow ==================
def run_batch_analysis(folder_path,
                       split_ratio=split_ratio,
                       use_local_J0=use_local_J0_for_segments,
                       make_plots=make_plots,
                       save_csv_path=save_csv_path):
    """
    Batch process all CSV files in the folder:
    1. Filter files (exclude specified groups)
    2. Read/normalize/clean data
    3. Fit whole-segment and segment-wise models
    4. Calculate fouling contributions (η1~η4)
    5. Generate full visualization suite
    6. Save results to CSV (optional)
    """
    # Step 1: Filter files (exclude permanent and special skipped groups)
    file_list = []
    for filename in os.listdir(folder_path):
        if not filename.lower().endswith('.csv'):
            continue
        group_id = get_group_id(filename)
        # Skip if group is in exclusion list or special skip list
        if group_id is not None:
            if group_id in exclude_ids or group_id in special_skip_ids:
                print(f"[Skipped] {filename}: Group ID {group_id} is in exclusion list")
                continue
        file_list.append(filename)
    
    file_list.sort()  # Process files in alphabetical order
    file_paths = [os.path.join(folder_path, fname) for fname in file_list]

    if not file_list:
        print("No valid files to process (all excluded or non-CSV)")
        return

    # Step 2: Initialize storage for results and visualization
    results_rows = []
    whole_segment_eta = []  # η1~η4 for whole-segment fits
    segment_eta = {"EARLY": [], "MIDDLE": [], "LATE": []}  # η1~η4 for segment-wise fits

    # Global caches for visualization
    global_obs = []  # All observed flux values (whole-segment)
    global_pred = []  # All predicted flux values (whole-segment)
    global_time = []  # All time values (whole-segment)
    global_residuals = []  # All residuals (whole-segment)
    ga_convergence_histories = []  # GA convergence curves
    ga_group_ids = []  # Group IDs corresponding to GA histories
    all_group_ids = []  # All valid group IDs
    all_whole_eta = []  # All whole-segment η1~η4
    all_whole_params = []  # All whole-segment parameters (Ks,Kc,Kb,Ki,a,b)
    segment_r2_data = []  # Segment-wise R² data (for adoption analysis)

    # Step 3: Process each file
    for idx, file_path in enumerate(file_paths, 1):
        filename = os.path.basename(file_path)
        group_id = get_group_id(filename)
        current_group_id = group_id if group_id is not None else idx

        # Read and normalize data
        try:
            df, used_encoding = read_csv_robust(file_path)
        except Exception as e:
            print(f"[Skipped] {filename}: Failed to read file - {str(e)}")
            continue

        # Normalize column names to standard labels
        df = normalize_cols_to_standard(df)

        # Check if required columns exist
        required_cols = {"time_s", "flux"}
        if not required_cols.issubset(df.columns):
            print(f"[Skipped] {filename}: Missing required columns (needs {required_cols}, has {set(df.columns)})")
            continue

        # Extract and convert data to float
        try:
            t_raw = df["time_s"].values.astype(float)
            flux_raw = df["flux"].values.astype(float)
        except Exception as e:
            print(f"[Skipped] {filename}: Failed to convert columns to float - {str(e)}")
            continue

        # Clean data (remove NaN/Inf, trim tail)
        t_whole, flux_whole = clean_series(t_raw, flux_raw, trim_tail_frac=TRIM_TAIL_FRAC)
        if len(t_whole) < 5:
            print(f"[Skipped] {filename}: Insufficient valid data points (has {len(t_whole)}, needs ≥5)")
            continue

        print(f"[Processing] {filename} | Group ID: {current_group_id} | Encoding: {used_encoding} | "
              f"Raw points: {len(t_raw)} | Cleaned points: {len(t_whole)} | Tail trim: {TRIM_TAIL_FRAC}")

        # Initial flux (J0 = flux at t=0)
        J0_whole = flux_whole[0]

        # Whole-segment fitting (no enhanced QC)
        whole_params, whole_ga_history = fit_stage1_ga(t_whole, flux_whole, J0_whole, seed=RANDOM_SEED, exp_floor=-50.0)

        # Whole-segment prediction and R²
        flux_pred_whole = stage1_model(whole_params, t_whole, J0_whole, exp_floor=-50.0)
        r2_valid_mask = np.isfinite(flux_whole) & np.isfinite(flux_pred_whole)
        r2_whole = r2_score(flux_whole[r2_valid_mask], flux_pred_whole[r2_valid_mask]) if np.any(r2_valid_mask) else np.nan

        # Whole-segment fouling contribution (η1~η4)
        whole_mechanism_rates = mechanism_rates(whole_params, t_whole, J0_whole)
        whole_eta = shares_by_integral(t_whole, whole_mechanism_rates)
        whole_segment_eta.append(whole_eta)

        # Update global caches
        all_group_ids.append(current_group_id)
        all_whole_eta.append(whole_eta)
        all_whole_params.append(whole_params)

        # Diagnostic caches (for visualization)
        global_obs.append(flux_whole)
        global_pred.append(flux_pred_whole)
        global_time.append(t_whole)
        # Calculate residuals (log-space or linear-space)
        if USE_LOG_FIT:
            residuals = np.log(np.maximum(flux_whole, EPS)) - np.log(np.maximum(flux_pred_whole, EPS))
        else:
            residuals = flux_whole - flux_pred_whole
        global_residuals.append(residuals)

        # GA convergence history cache
        if whole_ga_history.size > 0:
            ga_convergence_histories.append(whole_ga_history)
            ga_group_ids.append(current_group_id)

        # Step 4: Segment-wise fitting (EARLY/MIDDLE/LATE)
        n_total = len(t_whole)
        early_end_idx = int(n_total * split_ratio[0])
        middle_end_idx = int(n_total * split_ratio[1])
        segments = {
            "EARLY": (t_whole[:early_end_idx], flux_whole[:early_end_idx]),
            "MIDDLE": (t_whole[early_end_idx:middle_end_idx], flux_whole[early_end_idx:middle_end_idx]),
            "LATE": (t_whole[middle_end_idx:], flux_whole[middle_end_idx:])
        }

        segment_eta_current = {}  # η1~η4 for current group's segments
        r2_early = np.nan; r2_middle = np.nan; r2_late = np.nan
        adopted_early = False; adopted_middle = False; adopted_late = False
        params_early = [np.nan]*6; params_middle = [np.nan]*6; params_late = [np.nan]*6

        for seg_name, (t_seg_raw, flux_seg_raw) in segments.items():
            # Clean segment data (no tail trimming for segments)
            t_seg, flux_seg = clean_series(t_seg_raw, flux_seg_raw, trim_tail_frac=0.0)
            if len(t_seg) < 5:
                segment_eta_current[seg_name] = np.array([np.nan]*4)
                print(f"[Segment Skip] Group {current_group_id} ({seg_name}): <5 valid points")
                continue

            # Relative time (start from 0 for segment)
            t_seg_rel = t_seg - t_seg[0]
            # Initial flux for segment (local J0 or whole-segment J0)
            J0_seg = flux_seg[0] if use_local_J0 else J0_whole

            # Baseline R²: whole-segment parameters applied to segment
            flux_pred_whole_seg = stage1_model(whole_params, t_seg_rel, J0_seg, exp_floor=-50.0)
            seg_r2_valid_mask = np.isfinite(flux_seg) & np.isfinite(flux_pred_whole_seg)
            r2_whole_seg = r2_score(flux_seg[seg_r2_valid_mask], flux_pred_whole_seg[seg_r2_valid_mask]) if np.any(seg_r2_valid_mask) else np.nan

            # Segment refitting (with regularization)
            seg_params, _ = fit_segment_ga_with_reg(
                t_seg_rel, flux_seg, J0_seg, whole_params,
                lam=SEG_LAMBDA, seed=RANDOM_SEED, exp_floor=-50.0
            )

            # Predicted flux with segment parameters
            flux_pred_seg = stage1_model(seg_params, t_seg_rel, J0_seg, exp_floor=-50.0)
            seg_r2_refit_mask = np.isfinite(flux_seg) & np.isfinite(flux_pred_seg)
            r2_seg_refit = r2_score(flux_seg[seg_r2_refit_mask], flux_pred_seg[seg_r2_refit_mask]) if np.any(seg_r2_refit_mask) else np.nan

            # Refit adoption criteria: R² gain ≥ adopt_delta and refit R² ≥ adopt_min
            adopt_delta = 0.05
            adopt_min = -np.inf
            if np.isnan(r2_whole_seg) and not np.isnan(r2_seg_refit):
                use_params = seg_params
                refit_adopted = True
                r2_final = r2_seg_refit
            elif np.isnan(r2_seg_refit):
                use_params = whole_params
                refit_adopted = False
                r2_final = r2_whole_seg
            else:
                r2_gain = r2_seg_refit - r2_whole_seg
                if (r2_seg_refit >= adopt_min) and (r2_gain >= adopt_delta):
                    use_params = seg_params
                    refit_adopted = True
                    r2_final = r2_seg_refit
                else:
                    use_params = whole_params
                    refit_adopted = False
                    r2_final = r2_whole_seg

            # Calculate segment fouling contribution (η1~η4)
            seg_mechanism_rates = mechanism_rates(use_params, t_seg_rel, J0_seg)
            seg_eta = shares_by_integral(t_seg_rel, seg_mechanism_rates)
            segment_eta[seg_name].append(seg_eta)
            segment_eta_current[seg_name] = seg_eta

            # Record segment R² data (for adoption analysis)
            segment_r2_data.append({
                "group_id": current_group_id,
                "segment": seg_name,
                "r2_whole_segment": r2_whole_seg,
                "r2_refit_segment": r2_seg_refit,
                "refit_adopted": refit_adopted,
                "delta_r2": (r2_seg_refit - r2_whole_seg) if (np.isfinite(r2_seg_refit) and np.isfinite(r2_whole_seg)) else np.nan
            })

            # Assign to segment-specific variables
            if seg_name == "EARLY":
                r2_early = r2_final
                adopted_early = refit_adopted
                params_early = list(use_params)
            elif seg_name == "MIDDLE":
                r2_middle = r2_final
                adopted_middle = refit_adopted
                params_middle = list(use_params)
            elif seg_name == "LATE":
                r2_late = r2_final
                adopted_late = refit_adopted
                params_late = list(use_params)

            # Show interactive segment fitting plot (if enabled)
            if make_plots:
                flux_pred_plot = stage1_model(use_params, t_seg_rel, J0_seg, exp_floor=-50.0)
                plot_valid_mask = np.isfinite(flux_seg) & np.isfinite(flux_pred_plot)
                plt.figure(figsize=(6, 4))
                plt.plot(t_seg[plot_valid_mask], flux_seg[plot_valid_mask], 'bo', markersize=3, label="Observed")
                plot_label_suffix = " [Refit Adopted]" if refit_adopted else " [Whole Params]"
                plt.plot(t_seg[plot_valid_mask], flux_pred_plot[plot_valid_mask], 'g--',
                         label=f"Stage1 Fit (R²={r2_final:.3f}){plot_label_suffix}")
                plt.title(f"Segment Fitting - Group {current_group_id} ({seg_name})")
                plt.xlabel("Time (s)")
                plt.ylabel("Flux")
                plt.legend()
                plt.grid(True, alpha=0.3)
                plt.tight_layout()
                plt.show()
                plt.close()

        # Show interactive whole-segment fitting plot (if enabled)
        if make_plots:
            plt.figure(figsize=(6, 4))
            plt.plot(t_whole, flux_whole, 'bo', markersize=3, label="Observed")
            plt.plot(t_whole, flux_pred_whole, 'g--', label=f"Stage1 Fit (R²={r2_whole:.3f})")
            plt.title(f"Whole-Segment Fitting - Group {current_group_id}")
            plt.xlabel("Time (s)")
            plt.ylabel("Flux")
            plt.legend()
            plt.grid(True, alpha=0.3)
            plt.tight_layout()
            plt.show()
            plt.close()

        # Compile results for CSV
        result_row = {
            "filename": filename,
            "group_id": current_group_id,
            "r2_whole_segment": r2_whole,
            # Whole-segment parameters
            "Ks_whole": whole_params[0],
            "Kc_whole": whole_params[1],
            "Kb_whole": whole_params[2],
            "Ki_whole": whole_params[3],
            "a_whole": whole_params[4],
            "b_whole": whole_params[5],
            # Whole-segment fouling contributions
            "eta1_standard_blocking": whole_eta[0],
            "eta2_complete_blocking": whole_eta[1],
            "eta3_intermediate_blocking": whole_eta[2],
            "eta4_cake_filtration": whole_eta[3],
            # Segment-wise R² and adoption status
            "r2_early_segment": r2_early,
            "r2_middle_segment": r2_middle,
            "r2_late_segment": r2_late,
            "refit_adopted_early": adopted_early,
            "refit_adopted_middle": adopted_middle,
            "refit_adopted_late": adopted_late,
            # Segment-wise parameters (adopted or whole-segment)
            "Ks_early": params_early[0],
            "Kc_early": params_early[1],
            "Kb_early": params_early[2],
            "Ki_early": params_early[3],
            "a_early": params_early[4],
            "b_early": params_early[5],
            "Ks_middle": params_middle[0],
            "Kc_middle": params_middle[1],
            "Kb_middle": params_middle[2],
            "Ki_middle": params_middle[3],
            "a_middle": params_middle[4],
            "b_middle": params_middle[5],
            "Ks_late": params_late[0],
            "Kc_late": params_late[1],
            "Kb_late": params_late[2],
            "Ki_late": params_late[3],
            "a_late": params_late[4],
            "b_late": params_late[5],
            # Data metadata
            "encoding_used": used_encoding,
            "raw_data_points": len(t_raw),
            "cleaned_data_points": len(t_whole)
        }
        results_rows.append(result_row)

    # Step 5: Print summary statistics
    print("\n=== Summary Statistics ===")
    # Whole-segment average fouling contributions
    if len(whole_segment_eta) > 0:
        avg_whole_eta = np.nanmean(np.vstack(whole_segment_eta), axis=0)
        print("Whole-segment Average Fouling Contributions:")
        print(f"  Standard Blocking (η1): {avg_whole_eta[0]:.4f}")
        print(f"  Complete Blocking (η2): {avg_whole_eta[1]:.4f}")
        print(f"  Intermediate Blocking (η3): {avg_whole_eta[2]:.4f}")
        print(f"  Cake Filtration (η4): {avg_whole_eta[3]:.4f}")
    else:
        print("Whole-segment Analysis: No valid results")

    # Segment-wise average fouling contributions
    print("\nSegment-wise Average Fouling Contributions (After Refit Adoption):")
    for seg_name in ["EARLY", "MIDDLE", "LATE"]:
        seg_eta_arr = segment_eta[seg_name]
        if len(seg_eta_arr) > 0:
            avg_seg_eta = np.nanmean(np.vstack(seg_eta_arr), axis=0)
            print(f"{seg_name:>6} Segment:")
            print(f"  Standard Blocking (η1): {avg_seg_eta[0]:.4f}")
            print(f"  Complete Blocking (η2): {avg_seg_eta[1]:.4f}")
            print(f"  Intermediate Blocking (η3): {avg_seg_eta[2]:.4f}")
            print(f"  Cake Filtration (η4): {avg_seg_eta[3]:.4f}")
        else:
            print(f"{seg_name:>6} Segment: No valid data")

    # Step 6: Save results to CSV (if enabled)
    if save_csv_path and results_rows:
        results_df = pd.DataFrame(results_rows)
        results_df.to_csv(save_csv_path, index=False, encoding="utf-8-sig")
        print(f"\n✅ Results saved to CSV: {save_csv_path}")
    elif save_csv_path and not results_rows:
        print("\n❌ No valid results to save to CSV")

    # Step 7: Generate Full Visualization Suite (saved to out_dir)
    if not out_dir or len(results_rows) == 0:
        print("\n⚠️  Visualization skipped (no output directory or valid results)")
        return

    print(f"\n=== Generating Visualizations (saved to: {out_dir}) ===")
    results_df = pd.DataFrame(results_rows).sort_values("group_id")

    # -------------------------- Visualization 1: R² Quality Inventory --------------------------
    plt.rcParams.update({'font.size': 10})
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    fig.suptitle("R² Quality Inventory", fontsize=14, fontweight='bold')

    # 1a: Whole-segment R² distribution (histogram + violin + boxplot)
    whole_r2 = results_df["r2_whole_segment"].dropna()
    axes[0,0].hist(whole_r2, bins=15, alpha=0.7, color='#66b3ff', edgecolor='black')
    axes[0,0].set_title("Whole-segment R² Distribution (Histogram)")
    axes[0,0].set_xlabel("R² Value")
    axes[0,0].set_ylabel("Frequency")
    axes[0,0].grid(True, alpha=0.3)

    parts = axes[0,1].violinplot(whole_r2, positions=[0], showmeans=True, showmedians=True)
    for pc in parts['bodies']:
        pc.set_facecolor('#ff9999')
        pc.set_alpha(0.7)
    axes[0,1].set_title("Whole-segment R² Distribution (Violin Plot)")
    axes[0,1].set_ylabel("R² Value")
    axes[0,1].set_xticks([])
    axes[0,1].grid(True, alpha=0.3)

    axes[0,2].boxplot(whole_r2, patch_artist=True, boxprops=dict(facecolor='#99ff99', alpha=0.7))
    axes[0,2].set_title("Whole-segment R² Distribution (Boxplot)")
    axes[0,2].set_ylabel("R² Value")
    axes[0,2].set_xticks([])
    axes[0,2].grid(True, alpha=0.3)

    # 1b: Segment-wise R² comparison (boxplot)
    segment_r2_df = pd.DataFrame(segment_r2_data)
    seg_r2_data = [
        segment_r2_df[segment_r2_df["segment"]=="EARLY"]["r2_whole_segment"].dropna(),
        segment_r2_df[segment_r2_df["segment"]=="MIDDLE"]["r2_whole_segment"].dropna(),
        segment_r2_df[segment_r2_df["segment"]=="LATE"]["r2_whole_segment"].dropna(),
        segment_r2_df[segment_r2_df["segment"]=="EARLY"]["r2_refit_segment"].dropna(),
        segment_r2_df[segment_r2_df["segment"]=="MIDDLE"]["r2_refit_segment"].dropna(),
        segment_r2_df[segment_r2_df["segment"]=="LATE"]["r2_refit_segment"].dropna()
    ]
    bp = axes[1,0].boxplot(seg_r2_data, patch_artist=True,
                           labels=["Early (Whole)", "Middle (Whole)", "Late (Whole)",
                                   "Early (Refit)", "Middle (Refit)", "Late (Refit)"])
    colors = ['#66b3ff']*3 + ['#ff9999']*3
    for patch, color in zip(bp['boxes'], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.7)
    axes[1,0].set_title("Segment-wise R² Comparison (Whole vs Refit)")
    axes[1,0].set_ylabel("R² Value")
    axes[1,0].tick_params(axis='x', rotation=45)
    axes[1,0].grid(True, alpha=0.3)

    # 1c: ΔR² distribution (histogram)
    delta_r2 = segment_r2_df["delta_r2"].dropna()
    axes[1,1].hist(delta_r2, bins=15, alpha=0.7, color='#ffcc99', edgecolor='black')
    axes[1,1].set_title("ΔR² Distribution (Refit - Whole)")
    axes[1,1].set_xlabel("ΔR² Value")
    axes[1,1].set_ylabel("Frequency")
    axes[1,1].axvline(x=0.05, color='red', linestyle='--', label='Adoption Threshold (0.05)')
    axes[1,1].legend()
    axes[1,1].grid(True, alpha=0.3)

    # 1d: Refit adoption rate (pie chart)
    adoption_counts = segment_r2_df["refit_adopted"].value_counts()
    axes[1,2].pie(adoption_counts.values, labels=[f"Adopted ({adoption_counts[True]})" if True in adoption_counts else "",
                                                 f"Not Adopted ({adoption_counts[False]})" if False in adoption_counts else ""],
                  autopct='%1.1f%%', colors=['#99ff99', '#ff9999'], startangle=90)
    axes[1,2].set_title("Refit Adoption Rate")

    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "01_R2_Quality_Inventory.pdf"), dpi=300, bbox_inches='tight')
    plt.close()
    print("  - 01_R2_Quality_Inventory.pdf saved")

    # -------------------------- Visualization 2: Fouling Contribution (η) Inventory --------------------------
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    fig.suptitle("Fouling Contribution (η) Inventory", fontsize=14, fontweight='bold')

    # 2a: Whole-segment η distribution (violin plot)
    whole_eta_arr = np.vstack(all_whole_eta)
    eta_labels = ["Standard\nBlocking (η1)", "Complete\nBlocking (η2)", "Intermediate\nBlocking (η3)", "Cake\nFiltration (η4)"]
    parts = axes[0,0].violinplot(whole_eta_arr.T, showmeans=True, showmedians=True)
    for pc in parts['bodies']:
        pc.set_facecolor('#66b3ff')
        pc.set_alpha(0.7)
    axes[0,0].set_title("Whole-segment Fouling Contributions (Violin Plot)")
    axes[0,0].set_ylabel("Contribution Ratio (η)")
    axes[0,0].set_xticks(range(1, 5))
    axes[0,0].set_xticklabels(eta_labels)
    axes[0,0].grid(True, alpha=0.3)

    # 2b: Whole-segment η distribution (boxplot)
    bp = axes[0,1].boxplot(whole_eta_arr.T, patch_artist=True)
    colors = ['#66b3ff', '#ff9999', '#99ff99', '#ffcc99']
    for patch, color in zip(bp['boxes'], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.7)
    axes[0,1].set_title("Whole-segment Fouling Contributions (Boxplot)")
    axes[0,1].set_ylabel("Contribution Ratio (η)")
    axes[0,1].set_xticks(range(1, 5))
    axes[0,1].set_xticklabels(eta_labels)
    axes[0,1].grid(True, alpha=0.3)

    # 2c: Segment-wise η distribution (3×4 boxplot)
    seg_eta_data = []
    seg_eta_labels = []
    for seg_name in ["EARLY", "MIDDLE", "LATE"]:
        seg_eta_arr = np.vstack(segment_eta[seg_name])
        seg_eta_data.extend([seg_eta_arr[:,0], seg_eta_arr[:,1], seg_eta_arr[:,2], seg_eta_arr[:,3]])
        seg_eta_labels.extend([f"{seg_name}\nη1", f"{seg_name}\nη2", f"{seg_name}\nη3", f"{seg_name}\nη4"])
    bp = axes[1,0].boxplot(seg_eta_data, patch_artist=True)
    seg_colors = (['#66b3ff', '#ff9999', '#99ff99', '#ffcc99'])*3
    for patch, color in zip(bp['boxes'], seg_colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.7)
    axes[1,0].set_title("Segment-wise Fouling Contributions (Boxplot)")
    axes[1,0].set_ylabel("Contribution Ratio (η)")
    axes[1,0].set_xticks(range(1, len(seg_eta_labels)+1))
    axes[1,0].set_xticklabels(seg_eta_labels, fontsize=8)
    axes[1,0].grid(True, alpha=0.3)

    # 2d: Group-wise stacked bar chart (η1~η4)
    group_eta_data = whole_eta_arr[:30]  # Limit to first 30 groups for readability
    group_ids_short = all_group_ids[:30]
    axes[1,1].stackplot(group_ids_short, group_eta_data.T,
                        labels=eta_labels, colors=colors, alpha=0.7)
    axes[1,1].set_title("Group-wise Fouling Contributions (Stacked Bar)")
    axes[1,1].set_xlabel("Group ID")
    axes[1,1].set_ylabel("Contribution Ratio (η)")
    axes[1,1].legend(loc='upper right', fontsize=8)
    axes[1,1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "02_Fouling_Contribution_Inventory.pdf"), dpi=300, bbox_inches='tight')
    plt.close()
    print("  - 02_Fouling_Contribution_Inventory.pdf saved")

    # -------------------------- Visualization 3: Parameter Distribution & Correlation --------------------------
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    fig.suptitle("Parameter Distribution & Correlation", fontsize=14, fontweight='bold')

    # 3a: Parameter histograms (Ks, Kc, Kb, Ki, a, b)
    params_arr = np.vstack(all_whole_params)
    param_names = ["Ks", "Kc", "Kb", "Ki", "a", "b"]
    colors_hist = ['#66b3ff', '#ff9999', '#99ff99', '#ffcc99', '#c2c2f0', '#ffb3e6']
    for i, (param, name, color) in enumerate(zip(params_arr.T, param_names, colors_hist)):
        row, col = i // 3, i % 3
        axes[row, col].hist(param, bins=15, alpha=0.7, color=color, edgecolor='black')
        axes[row, col].set_title(f"Parameter Distribution: {name}")
        axes[row, col].set_xlabel(f"{name} Value")
        axes[row, col].set_ylabel("Frequency")
        axes[row, col].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "03a_Parameter_Distributions.pdf"), dpi=300, bbox_inches='tight')
    plt.close()
    print("  - 03a_Parameter_Distributions.pdf saved")

    # 3b: Parameter pairwise correlation heatmap
    params_df = pd.DataFrame(params_arr, columns=param_names)
    corr_matrix = params_df.corr()
    fig, ax = plt.subplots(1, 1, figsize=(10, 8))
    im = ax.imshow(corr_matrix.values, cmap='coolwarm', vmin=-1, vmax=1)
    ax.set_title("Parameter Pairwise Correlation Heatmap", fontsize=12, fontweight='bold')
    ax.set_xticks(range(len(param_names)))
    ax.set_yticks(range(len(param_names)))
    ax.set_xticklabels(param_names)
    ax.set_yticklabels(param_names)
    # Add correlation values as text
    for i in range(len(param_names)):
        for j in range(len(param_names)):
            text = ax.text(j, i, f"{corr_matrix.iloc[i,j]:.2f}",
                          ha="center", va="center", color="black" if abs(corr_matrix.iloc[i,j]) < 0.7 else "white")
    # Colorbar
    cbar = plt.colorbar(im, ax=ax)
    cbar.set_label("Correlation Coefficient", rotation=270, labelpad=20)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "03b_Parameter_Correlation_Heatmap.pdf"), dpi=300, bbox_inches='tight')
    plt.close()
    print("  - 03b_Parameter_Correlation_Heatmap.pdf saved")

    # 3c: Parameter vs R² (scatter + fitting line)
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    fig.suptitle("Parameter vs Whole-segment R²", fontsize=14, fontweight='bold')
    whole_r2_arr = results_df["r2_whole_segment"].values
    for i, (param, name, color) in enumerate(zip(params_arr.T, param_names, colors_hist)):
        row, col = i // 3, i % 3
        # Remove NaN R² values
        valid_mask = np.isfinite(whole_r2_arr)
        axes[row, col].scatter(param[valid_mask], whole_r2_arr[valid_mask], alpha=0.6, color=color, s=30)
        # Add linear fitting line
        from scipy import stats
        slope, intercept, r_value, p_value, std_err = stats.linregress(param[valid_mask], whole_r2_arr[valid_mask])
        x_line = np.linspace(param[valid_mask].min(), param[valid_mask].max(), 100)
        y_line = slope * x_line + intercept
        axes[row, col].plot(x_line, y_line, 'r--', label=f'Fit (r={r_value:.2f}, p={p_value:.3f})')
        axes[row, col].set_title(f"{name} vs R²")
        axes[row, col].set_xlabel(f"{name} Value")
        axes[row, col].set_ylabel("R² Value")
        axes[row, col].legend()
        axes[row, col].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "03c_Parameter_vs_R2.pdf"), dpi=300, bbox_inches='tight')
    plt.close()
    print("  - 03c_Parameter_vs_R2.pdf saved")

    # -------------------------- Visualization 4: Diagnostics --------------------------
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    fig.suptitle("Model Diagnostics", fontsize=14, fontweight='bold')

    # 4a: Observed vs Predicted (whole-segment)
    flat_obs = np.concatenate(global_obs)
    flat_pred = np.concatenate(global_pred)
    valid_mask = np.isfinite(flat_obs) & np.isfinite(flat_pred)
    axes[0,0].scatter(flat_obs[valid_mask], flat_pred[valid_mask], alpha=0.6, color='#66b3ff', s=10)
    # Add 1:1 line
    min_val = min(flat_obs[valid_mask].min(), flat_pred[valid_mask].min())
    max_val = max(flat_obs[valid_mask].max(), flat_pred[valid_mask].max())
    axes[0,0].plot([min_val, max_val], [min_val, max_val], 'r--', label='1:1 Line')
    axes[0,0].set_title("Observed vs Predicted Flux (Whole-segment)")
    axes[0,0].set_xlabel("Observed Flux")
    axes[0,0].set_ylabel("Predicted Flux")
    axes[0,0].legend()
    axes[0,0].grid(True, alpha=0.3)

    # 4b: Residual vs Time
    flat_resid = np.concatenate(global_residuals)
    flat_time = np.concatenate(global_time)
    valid_resid_mask = np.isfinite(flat_resid) & np.isfinite(flat_time)
    axes[0,1].scatter(flat_time[valid_resid_mask], flat_resid[valid_resid_mask], alpha=0.6, color='#ff9999', s=10)
    axes[0,1].axhline(y=0, color='black', linestyle='--', label='Zero Residual')
    axes[0,1].set_title("Residual vs Time (Whole-segment)")
    axes[0,1].set_xlabel("Time (s)")
    axes[0,1].set_ylabel("Residual (Log/Linear Space)")
    axes[0,1].legend()
    axes[0,1].grid(True, alpha=0.3)

    # 4c: Top-N groups' S(t) (total fouling rate)
    if TOPN_S_CURVES > 0 and len(all_group_ids) >= TOPN_S_CURVES:
        # Select Top-N groups with highest R²
        topn_indices = results_df.nlargest(TOPN_S_CURVES, "r2_whole_segment").index
        colors_topn = plt.cm.Set3(np.linspace(0, 1, TOPN_S_CURVES))
        for i, (idx_topn, color) in enumerate(zip(topn_indices, colors_topn)):
            group_id_topn = results_df.iloc[idx_topn]["group_id"]
            t_topn = global_time[idx_topn]
            params_topn = all_whole_params[idx_topn]
            J0_topn = global_obs[idx_topn][0]
            # Calculate s1~s4
            s1, s2, s3, s4 = mechanism_rates(params_topn, t_topn, J0_topn)
            S_t = s1 + s2 + s3 + s4  # Total fouling rate
            axes[1,0].plot(t_topn, S_t, color=color, label=f"Group {group_id_topn}", linewidth=2)
        axes[1,0].set_title(f"Top-{TOPN_S_CURVES} Groups: Total Fouling Rate S(t)")
        axes[1,0].set_xlabel("Time (s)")
        axes[1,0].set_ylabel("Total Fouling Rate S(t)")
        axes[1,0].legend(fontsize=8)
        axes[1,0].grid(True, alpha=0.3)
    else:
        axes[1,0].text(0.5, 0.5, "Top-N S(t) Plot Disabled\n(Insufficient Groups or TOPN_S_CURVES=0)",
                      ha='center', va='center', transform=axes[1,0].transAxes)
        axes[1,0].set_title(f"Top-{TOPN_S_CURVES} Groups: Total Fouling Rate S(t)")

    # 4d: Top-1 group's s_i(t) (individual mechanism rates)
    if len(all_group_ids) > 0:
        # Select group with highest R²
        best_idx = results_df["r2_whole_segment"].idxmax()
        best_group_id = results_df.iloc[best_idx]["group_id"]
        t_best = global_time[best_idx]
        params_best = all_whole_params[best_idx]
        J0_best = global_obs[best_idx][0]
        # Calculate s1~s4
        s1, s2, s3, s4 = mechanism_rates(params_best, t_best, J0_best)
        axes[1,1].plot(t_best, s1, 'b-', label="Standard Blocking (s1)", linewidth=2)
        axes[1,1].plot(t_best, s2, 'r-', label="Complete Blocking (s2)", linewidth=2)
        axes[1,1].plot(t_best, s3, 'g-', label="Intermediate Blocking (s3)", linewidth=2)
        axes[1,1].plot(t_best, s4, 'orange', label="Cake Filtration (s4)", linewidth=2)
        axes[1,1].set_title(f"Best R² Group ({best_group_id}): Individual Mechanism Rates s_i(t)")
        axes[1,1].set_xlabel("Time (s)")
        axes[1,1].set_ylabel("Instantaneous Rate s_i(t)")
        axes[1,1].legend(fontsize=8)
        axes[1,1].grid(True, alpha=0.3)
    else:
        axes[1,1].text(0.5, 0.5, "No Valid Groups for s_i(t) Plot",
                      ha='center', va='center', transform=axes[1,1].transAxes)
        axes[1,1].set_title("Best R² Group: Individual Mechanism Rates s_i(t)")

    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "04_Model_Diagnostics.pdf"), dpi=300, bbox_inches='tight')
    plt.close()
    print("  - 04_Model_Diagnostics.pdf saved")

    # -------------------------- Visualization 5: GA Convergence Curves --------------------------
    if len(ga_convergence_histories) > 0:
        fig, ax = plt.subplots(1, 1, figsize=(12, 6))
        # Plot first 10 GA histories (avoid overcrowding)
        n_plot_hist = min(10, len(ga_convergence_histories))
        colors_ga = plt.cm.Set2(np.linspace(0, 1, n_plot_hist))
        for i in range(n_plot_hist):
            hist = ga_convergence_histories[i]
            group_id = ga_group_ids[i]
            ax.plot(range(len(hist)), hist, color=colors_ga[i], label=f"Group {group_id}", alpha=0.7, linewidth=1.5)
        ax.set_title("GA Convergence Curves (Top 10 Groups)", fontsize=12, fontweight='bold')
        ax.set_xlabel("Generation")
        ax.set_ylabel("Objective Function Value (Lower = Better)")
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(os.path.join(out_dir, "05_GA_Convergence_Curves.pdf"), dpi=300, bbox_inches='tight')
        plt.close()
        print("  - 05_GA_Convergence_Curves.pdf saved")
    else:
        print("  - GA Convergence Curves: No valid histories to plot")

    print("\n✅ All visualizations saved to:", out_dir)

# ================== Program Entry ==================
if __name__ == "__main__":
    np.random.seed(RANDOM_SEED)
    # Validate data directory
    if not folder_path:
        print("[Fatal Error] Please set 'folder_path' in Global Configuration (path to your CSV data)")
    else:
        if not os.path.isdir(folder_path):
            print(f"[Fatal Error] Data directory does not exist: {folder_path}")
        else:
            run_batch_analysis(
                folder_path=folder_path,
                split_ratio=split_ratio,
                use_local_J0=use_local_J0_for_segments,
                make_plots=make_plots,
                save_csv_path=save_csv_path
            )