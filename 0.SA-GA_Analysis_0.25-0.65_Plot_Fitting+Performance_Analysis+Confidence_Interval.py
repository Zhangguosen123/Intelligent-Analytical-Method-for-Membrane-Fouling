# -*- coding: utf-8 -*-
"""
Membrane Fouling Model v4 (SA-Specific)
Core Features:
- Multi-metric evaluation: R², MSE, NRMSE, MAPE (with safety guards)
- 95% Prediction Intervals: Residual-based confidence bands (with legend integration)
- Per-group PDF plot export: Whole-section + three-stage fitting curves (NRMSE/MAPE + 95% CI annotated)
- Summary CSV export: All metrics + model parameters + fouling proportions
- Distribution visualization: Boxplots + Violin plots for NRMSE/MAPE (across segments)
- Robust data handling: Multi-encoding support (utf-8-sig/utf-8/gbk/latin1), column name normalization
- File filtering: Only process "SA数据*.csv" files (exclude specified files by substring)
- Stable fitting: Log-domain fitting, Huber loss, numerical safety guards
- Stage-wise refitting: L2 regularization, local/global initial flux (J0) option
"""

import os
import re
import numpy as np
import pandas as pd
import matplotlib as mpl
mpl.rcParams['pdf.fonttype'] = 42  # Editable font in Adobe Illustrator
import matplotlib.pyplot as plt
from sklearn.metrics import r2_score
from matplotlib.lines import Line2D
import matplotlib.patches as mpatches  # For prediction interval legend

# ================== Global Configuration (User-Defined) ==================
# Path to SA data files (update before running)
folder_path = r""  # e.g., r"./data/SA/model_data" or r"C:\path\to\SA_model_data"

# Output directory for PDF plots (auto-created if not exists)
fig_out_dir = r""  # e.g., r"./results/SA/plots/fitting_analysis"
os.makedirs(fig_out_dir, exist_ok=True)

# Output directory for summary CSV (auto-created if not exists)
csv_out_dir = r""  # e.g., r"./results/SA/csv"
os.makedirs(csv_out_dir, exist_ok=True)
metrics_csv_path = os.path.join(csv_out_dir, "SA_fitting_metrics.csv")

# Files to exclude (by filename substring, e.g., ("SA数据2.csv", "bad_data"))
exclude_files = tuple()  # Default: no exclusion

# Three-stage split ratio (early:middle:late = split_ratio[0] : split_ratio[1]-split_ratio[0] : 1-split_ratio[1])
split_ratio = (0.25, 0.65)

# Use local initial flux (J0) for each stage (True) or global J0 (False)
use_local_J0_for_segments = True

# Display plots during runtime (True/False; does not affect PDF export)
display_plots = True

# ——Robust Fitting Options——
USE_LOG_FIT = True          # Use log-domain fitting for stability
USE_HUBER = True            # Use Huber loss to reduce outlier impact
HUBER_DELTA = 0.002         # Threshold for Huber loss (quadratic → linear)
TRIM_TAIL_FRACTION = 0.01   # Trim tail fraction of data (remove extreme values)

# ——Genetic Algorithm (GA) Hyperparameters——
GA_POPULATION = 80          # Number of individuals per generation
GA_GENERATIONS = 150         # Number of evolution generations
GA_MUTATION_RATE = 0.10     # Mutation rate (0-1)
GA_ELITE_COUNT = 2          # Number of elite individuals to retain
RANDOM_SEED = 42            # Random seed for reproducibility

# ——Regularization Strength for Stage-wise Refitting——
STAGE_REG_LAMBDA = 1e-3     # L2 regularization weight (prevents overfitting)

# ——Parameter Bounds (Ks, Kc, Kb, Ki, a, b)——
PARAM_BOUNDS = [(0, 1)] * 4 + [(0.05, 1)] * 2  # [Ks, Kc, Kb, Ki, a, b]
PARAM_SPAN = np.array([hi - lo for (lo, hi) in PARAM_BOUNDS], dtype=float)  # For regularization

# ——Numerical Safety Threshold——
NUMERICAL_EPS = 1e-12       # Avoid division by zero/underflow/overflow

# ——Error Metric Safety Guards——
NRMSE_MODE = "range"        # 'range': RMSE / (max(y)-min(y)) (suitable for cross-group comparison)
MAPE_FLOOR_FRACTION = 0.05  # MAPE denominator safety floor = 0.05 * median(|y|)
MAPE_MIN_FLOOR = 1e-8       # Minimum floor value for MAPE denominator

# ——Prediction Interval Parameters (New)——
PRED_INT_ALPHA = 0.18       # Transparency of the interval shadow
PRED_Z_SCORE = 1.96         # Z-score for ~95% prediction interval
MIN_BAND_WIDTH_FRACTION = 1e-5  # Minimum bandwidth ratio (relative to predicted flux) for narrow intervals

# ================== 0) Robust CSV Reading + Column Normalization ==================
def read_csv_robust(file_path):
    """
    Robust CSV reading with multi-encoding support (utf-8-sig/utf-8/gbk/latin1)
    Args:
        file_path: Full path to CSV file
    Returns:
        (pd.DataFrame, str): DataFrame + used encoding
    Raises:
        RuntimeError: If all encodings fail
    """
    encodings = ["utf-8-sig", "utf-8", "gbk", "latin1"]
    for encoding in encodings:
        try:
            df = pd.read_csv(file_path, encoding=encoding)
            return df, encoding
        except Exception:
            continue
    raise RuntimeError(f"Failed to read file with common encodings: {file_path}")

def normalize_columns_to_standard(df):
    """
    Normalize time/flux column names to standard names: "Time (s)" / "Flux"
    Supports multiple language/format variations (Chinese/English, with/without spaces/brackets)
    Args:
        df: Input DataFrame
    Returns:
        pd.DataFrame: DataFrame with standardized column names
    """
    def normalize_column_key(col_name):
        """Normalize column name for matching"""
        col_name = str(col_name).replace("\ufeff", "").strip()
        col_name = col_name.replace("（", "(").replace("）", ")")
        col_name = col_name.replace(" ", "").lower()
        return col_name
    
    column_mapping = {}
    for col in df.columns:
        normalized_key = normalize_column_key(col)
        # Match time columns (Chinese/English variations)
        if normalized_key in {"时间s", "时间(s)", "times", "time(s)", "time", "t", "时间"}:
            column_mapping[col] = "Time (s)"
        # Match flux columns (Chinese/English variations)
        elif normalized_key in {"实际通量", "通量", "flux", "j"}:
            column_mapping[col] = "Flux"
    
    return df.rename(columns=column_mapping)

# ================== 1) Model & Objective Functions ==================
def unified_fouling_model(params, time, J0, exp_floor=-50.0):
    """
    Revised unified membrane fouling model (Equation 8):
    c1 = 10*Ks*J0/2, c2 = 10*Kb, c3 = 10*Ki*J0, c4 = 20*Kc*J0²
    J = J0 * (1+c1*t)^(-2a) * exp(-b*c2*t) * (1+c3*t)^(-(1-b)) * (1+c4*t)^(-(1-a)/2)
    
    Args:
        params: Model coefficients (Ks, Kc, Kb, Ki, a, b)
        time: Time array (seconds)
        J0: Initial flux at t=0
        exp_floor: Minimum value for exponent (prevents exp underflow)
    Returns:
        np.ndarray: Predicted flux values (non-negative)
    """
    Ks, Kc, Kb, Ki, a, b = params

    # Intermediate coefficients
    c1 = 10.0 * Ks * J0 / 2.0
    c2 = 10.0 * Kb
    c3 = 10.0 * Ki * J0
    c4 = 20.0 * Kc * J0 ** 2

    # Bases with numerical safety guards (avoid division by zero)
    base1 = np.maximum(1.0 + c1 * time, NUMERICAL_EPS)
    base3 = np.maximum(1.0 + c3 * time, NUMERICAL_EPS)
    base4 = np.maximum(1.0 + c4 * time, NUMERICAL_EPS)

    # Model terms
    term1 = base1 ** (-2.0 * a)
    exponent = -b * c2 * time
    exponent = np.maximum(exponent, exp_floor)  # Safety guard: prevent exp underflow
    term2 = np.exp(exponent)
    term3 = base3 ** (-(1.0 - b))
    term4 = base4 ** (-(1.0 - a) / 2.0)

    # Predicted flux (non-negative)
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

def objective_function(params, time, flux_obs, J0, exp_floor=-50.0):
    """
    Objective function for model optimization (minimize loss)
    Args:
        params: Model coefficients (Ks, Kc, Kb, Ki, a, b)
        time: Time array (seconds)
        flux_obs: Observed flux array
        J0: Initial flux at t=0
        exp_floor: Minimum value for exponent (prevents exp underflow)
    Returns:
        float: Mean loss (lower = better fit)
    """
    flux_pred = unified_fouling_model(params, time, J0, exp_floor=exp_floor)
    # Filter valid (finite) observations and predictions
    valid_mask = np.isfinite(flux_obs) & np.isfinite(flux_pred)
    if valid_mask.sum() < 5:
        return 1e9  # Penalty for insufficient valid data
    
    flux_obs_valid = flux_obs[valid_mask]
    flux_pred_valid = flux_pred[valid_mask]
    
    # Calculate residual (log-domain if enabled)
    if USE_LOG_FIT:
        flux_obs_valid = np.maximum(flux_obs_valid, NUMERICAL_EPS)
        flux_pred_valid = np.maximum(flux_pred_valid, NUMERICAL_EPS)
        residual = np.log(flux_obs_valid) - np.log(flux_pred_valid)
    else:
        residual = flux_obs_valid - flux_pred_valid
    
    # Calculate loss (Huber or MSE)
    if USE_HUBER:
        return np.mean(huber_loss(residual, HUBER_DELTA))
    else:
        return np.mean(residual ** 2)

def objective_with_regularization(params, time, flux_obs, J0, whole_params, lam=STAGE_REG_LAMBDA, exp_floor=-50.0):
    """
    Objective function with L2 regularization (for stage-wise refitting)
    Prevents stage parameters from deviating too far from whole-section parameters
    Args:
        params: Stage-wise model coefficients
        time: Time array (seconds)
        flux_obs: Observed flux array
        J0: Initial flux at t=0
        whole_params: Whole-section optimized parameters (regularization reference)
        lam: Regularization strength
        exp_floor: Minimum value for exponent (prevents exp underflow)
    Returns:
        float: Combined data loss + regularization loss
    """
    # Data fitting loss
    data_loss = objective_function(params, time, flux_obs, J0, exp_floor=exp_floor)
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
        (np.ndarray, float): Optimal parameters + minimum loss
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
            fitness_val = float(objective_fn(individual, *obj_args))
            return fitness_val if np.isfinite(fitness_val) else 1e9
        except Exception:
            return 1e9  # Penalty for invalid calculations
    
    # Evolution loop
    for _ in range(generations):
        # Evaluate fitness for all individuals
        fitness_scores = np.array([calculate_fitness(ind) for ind in population])
        
        # Retain elite individuals (top performers)
        elite_indices = np.argsort(fitness_scores)[:elite_size]
        new_population = population[elite_indices].copy()
        
        # Generate offspring via selection + crossover + mutation
        while len(new_population) < pop_size:
            # Tournament selection for parents (k=3)
            parent1_idx = rng.integers(0, len(population), size=3)
            parent1 = population[parent1_idx[np.argmin(fitness_scores[parent1_idx])]].copy()
            
            parent2_idx = rng.integers(0, len(population), size=3)
            parent2 = population[parent2_idx[np.argmin(fitness_scores[parent2_idx])]].copy()
            
            # Single-point crossover
            crossover_point = rng.integers(1, dim)
            offspring = np.concatenate([parent1[:crossover_point], parent2[crossover_point:]])
            
            # Gaussian mutation (clipped to bounds)
            for i in range(dim):
                if rng.random() < mut_rate:
                    low, high = bounds[i]
                    mutation_step = rng.normal(0, 0.1 * (high - low))
                    offspring[i] = np.clip(offspring[i] + mutation_step, low, high)
            
            new_population = np.vstack([new_population, offspring])
        
        # Replace old population with new generation
        population = new_population
    
    # Get optimal parameters (minimum fitness)
    final_fitness = np.array([calculate_fitness(ind) for ind in population])
    optimal_params = population[np.argmin(final_fitness)]
    return optimal_params, final_fitness.min()

def fit_unified_model(time, flux_obs, J0, seed=RANDOM_SEED, exp_floor=-50.0):
    """
    Fit unified fouling model using GA optimization (whole-section fitting)
    Args:
        time: Time array (seconds)
        flux_obs: Observed flux array
        J0: Initial flux at t=0
        seed: Random seed for reproducibility
        exp_floor: Minimum value for exponent (prevents exp underflow)
    Returns:
        (np.ndarray, float): Optimized parameters + minimum loss
    """
    if len(time) < 10:
        # Default parameters for small datasets
        return np.array([0.1, 0.1, 0.1, 0.1, 0.5, 0.5]), None
    
    objective_args = (time, flux_obs, J0, exp_floor)
    return genetic_algorithm_optimization(
        objective_function,
        PARAM_BOUNDS,
        seed=seed,
        obj_args=objective_args
    )

def fit_stage_with_regularization(time_rel, flux_seg, J0_seg, whole_params,
                                 lam=STAGE_REG_LAMBDA, seed=RANDOM_SEED, exp_floor=-50.0):
    """
    Fit stage-wise model with L2 regularization (reference: whole-section parameters)
    Args:
        time_rel: Relative time array (seconds, starting from 0 for the stage)
        flux_seg: Observed flux array for the stage
        J0_seg: Initial flux for the stage (local or global)
        whole_params: Whole-section optimized parameters (regularization reference)
        lam: Regularization strength
        seed: Random seed for reproducibility
        exp_floor: Minimum value for exponent (prevents exp underflow)
    Returns:
        (np.ndarray, float): Optimized stage-wise parameters + minimum loss
    """
    objective_args = (time_rel, flux_seg, J0_seg, whole_params, lam, exp_floor)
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
    s1 (Standard Blocking), s2 (Complete Blocking), s3 (Intermediate Blocking), s4 (Cake Filtration)
    
    Formula:
    s1 = - 2a*c1 / (1 + c1*t)
    s2 = - b*c2
    s3 = - (1-b)*c3 / (1 + c3*t)
    s4 = - (1-a)*c4 / [2*(1 + c4*t)]
    
    Where: c1=10KsJ0/2, c2=10Kb, c3=10KiJ0, c4=20KcJ0²
    
    Args:
        params: Model coefficients (Ks, Kc, Kb, Ki, a, b)
        time: Time array (seconds)
        J0: Initial flux at t=0
    Returns:
        tuple: (s1, s2, s3, s4) → instantaneous rates of each mechanism
    """
    Ks, Kc, Kb, Ki, a, b = params
    # Intermediate coefficients
    c1 = 10.0 * Ks * J0 / 2.0
    c2 = 10.0 * Kb
    c3 = 10.0 * Ki * J0
    c4 = 20.0 * Kc * J0 ** 2

    # Instantaneous rates (with numerical safety guards)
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
        # Integrate negative rate to get positive cumulative contribution
        contribution = -np.trapz(rate, time)
        cumulative_contributions.append(max(contribution, 0.0))  # Numerical stability
    
    total_contribution = sum(cumulative_contributions) + NUMERICAL_EPS
    return np.array([contrib / total_contribution for contrib in cumulative_contributions])

# ================== 4) Error Metrics (with Safety Guards) ==================
def calculate_mse(flux_obs, flux_pred):
    """Calculate Mean Squared Error (MSE) with valid data filtering"""
    valid_mask = np.isfinite(flux_obs) & np.isfinite(flux_pred)
    if valid_mask.sum() == 0:
        return np.nan
    return float(np.mean((flux_obs[valid_mask] - flux_pred[valid_mask]) ** 2))

def calculate_rmse(flux_obs, flux_pred):
    """Calculate Root Mean Squared Error (RMSE) with valid data filtering"""
    return float(np.sqrt(calculate_mse(flux_obs, flux_pred))) if np.isfinite(calculate_mse(flux_obs, flux_pred)) else np.nan

def calculate_nrmse(flux_obs, flux_pred, mode=NRMSE_MODE):
    """
    Calculate Normalized RMSE (NRMSE) with safety guards
    Args:
        flux_obs: Observed flux array
        flux_pred: Predicted flux array
        mode: Normalization mode ('range' = RMSE/(max-min) | 'mean' = RMSE/mean_abs)
    Returns:
        float: NRMSE value
    """
    rmse = calculate_rmse(flux_obs, flux_pred)
    if not np.isfinite(rmse):
        return np.nan
    
    valid_obs_mask = np.isfinite(flux_obs)
    if valid_obs_mask.sum() == 0:
        return np.nan
    
    # Calculate denominator based on mode
    if mode == "range":
        denominator = float(np.nanmax(flux_obs[valid_obs_mask]) - np.nanmin(flux_obs[valid_obs_mask]))
    else:  # mode == "mean"
        denominator = float(np.nanmean(np.abs(flux_obs[valid_obs_mask])))
    
    denominator = max(denominator, NUMERICAL_EPS)  # Safety guard: avoid division by zero
    return float(rmse / denominator)

def calculate_mape(flux_obs, flux_pred, floor_frac=MAPE_FLOOR_FRACTION, min_floor=MAPE_MIN_FLOOR):
    """
    Calculate Mean Absolute Percentage Error (MAPE) with safety guards
    Args:
        flux_obs: Observed flux array
        flux_pred: Predicted flux array
        floor_frac: Fraction of median absolute value for denominator floor
        min_floor: Minimum floor value (prevents extreme values for small observations)
    Returns:
        float: MAPE value
    """
    valid_mask = np.isfinite(flux_obs) & np.isfinite(flux_pred)
    if valid_mask.sum() == 0:
        return np.nan
    
    flux_obs_valid = flux_obs[valid_mask]
    flux_pred_valid = flux_pred[valid_mask]
    
    # Calculate safety floor for denominator
    median_abs_obs = float(np.nanmedian(np.abs(flux_obs_valid)))
    denominator_floor = max(min_floor, floor_frac * median_abs_obs)
    
    # Apply floor to denominator (avoid division by near-zero values)
    denominator = np.maximum(np.abs(flux_obs_valid), denominator_floor)
    return float(np.mean(np.abs(flux_obs_valid - flux_pred_valid) / denominator))

# ================== 4.5) Residual-Based 95% Prediction Intervals (New) ==================
def calculate_residuals(flux_obs, flux_pred, use_log):
    """
    Calculate residuals (observed - predicted) in original or log domain
    Args:
        flux_obs: Observed flux array
        flux_pred: Predicted flux array
        use_log: Whether to use log-domain residuals
    Returns:
        np.ndarray: Residuals (finite values only)
    """
    valid_mask = np.isfinite(flux_obs) & np.isfinite(flux_pred)
    if valid_mask.sum() < 2:
        return np.array([np.nan])
    
    flux_obs_valid = flux_obs[valid_mask]
    flux_pred_valid = flux_pred[valid_mask]
    
    if use_log:
        # Log-domain residuals (with safety guards)
        flux_obs_valid = np.maximum(flux_obs_valid, NUMERICAL_EPS)
        flux_pred_valid = np.maximum(flux_pred_valid, NUMERICAL_EPS)
        return np.log(flux_obs_valid) - np.log(flux_pred_valid)
    else:
        # Original-domain residuals
        return flux_obs_valid - flux_pred_valid

def calculate_residual_std(flux_obs, flux_pred, use_log):
    """
    Calculate unbiased standard deviation of residuals (fallback to RMSE if needed)
    Args:
        flux_obs: Observed flux array
        flux_pred: Predicted flux array
        use_log: Whether to use log-domain residuals
    Returns:
        float: Residual standard deviation
    """
    residuals = calculate_residuals(flux_obs, flux_pred, use_log)
    if np.all(~np.isfinite(residuals)):
        return np.nan
    
    # Unbiased standard deviation (ddof=1)
    residual_std = float(np.nanstd(residuals, ddof=1))
    
    if not np.isfinite(residual_std) or residual_std <= 0:
        # Fallback to RMSE if std is invalid
        if use_log:
            flux_obs_log = np.maximum(flux_obs, NUMERICAL_EPS)
            flux_pred_log = np.maximum(flux_pred, NUMERICAL_EPS)
            log_residuals = np.log(flux_obs_log) - np.log(flux_pred_log)
            log_residuals = log_residuals[np.isfinite(log_residuals)]
            residual_std = float(np.sqrt(np.mean(log_residuals ** 2))) if log_residuals.size > 0 else np.nan
        else:
            residual_std = calculate_rmse(flux_obs, flux_pred)
    
    return residual_std

def calculate_prediction_band(flux_pred, flux_obs, flux_pred_fit, use_log, z_score=PRED_Z_SCORE):
    """
    Calculate 95% prediction intervals based on residual standard deviation:
      - use_log=True: flux_pred * exp(±z_score*residual_std)
      - use_log=False: flux_pred ± z_score*residual_std
    
    Args:
        flux_pred: Predicted flux array (for interval calculation)
        flux_obs: Observed flux array (for residual calculation)
        flux_pred_fit: Predicted flux array from fitting (for residual calculation)
        use_log: Whether to use log-domain residuals
        z_score: Z-score for prediction interval (1.96 = ~95% CI)
    Returns:
        (np.ndarray, np.ndarray, float): Lower bound, upper bound, residual standard deviation
    """
    residual_std = calculate_residual_std(flux_obs, flux_pred_fit, use_log)
    if not np.isfinite(residual_std) or residual_std <= 0:
        residual_std = 0.0

    # Calculate interval bounds
    if use_log:
        lower_bound = flux_pred * np.exp(-z_score * residual_std)
        upper_bound = flux_pred * np.exp(+z_score * residual_std)
    else:
        lower_bound = flux_pred - z_score * residual_std
        upper_bound = flux_pred + z_score * residual_std

    # Safety guards: non-negative bounds + minimum bandwidth
    lower_bound = np.maximum(lower_bound, NUMERICAL_EPS)
    min_bandwidth = np.maximum(np.abs(flux_pred) * MIN_BAND_WIDTH_FRACTION, NUMERICAL_EPS)
    narrow_mask = (upper_bound - lower_bound) < min_bandwidth
    
    if np.any(narrow_mask):
        mid_points = flux_pred[narrow_mask]
        half_bandwidth = 0.5 * min_bandwidth[narrow_mask]
        lower_bound[narrow_mask] = np.maximum(mid_points - half_bandwidth, NUMERICAL_EPS)
        upper_bound[narrow_mask] = mid_points + half_bandwidth

    return lower_bound, upper_bound, residual_std

# ================== 5) Utility Functions ==================
def clean_data_series(time, flux, trim_tail_frac=TRIM_TAIL_FRACTION):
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
        trim_index = int(round(len(time_clean) * (1.0 - trim_tail_frac)))
        trim_index = max(trim_index, 5)  # Keep at least 5 points
        time_clean = time_clean[:trim_index]
        flux_clean = flux_clean[:trim_index]
    
    return time_clean, flux_clean

def extract_group_id(file_name: str):
    """
    Extract group ID from filename (matches pattern: "SA数据{number}.csv")
    Args:
        file_name: Name of CSV file (e.g., "SA数据003.csv")
    Returns:
        int or None: Extracted group ID (None if no match)
    """
    match = re.search(r'数据(\d+)\.csv$', file_name, flags=re.IGNORECASE)
    return int(match.group(1)) if match else None

def add_metrics_and_ci_to_legend(ax, obs_line, model_line, nrmse_val, mape_val, band_color=None, ci_label="95% CI"):
    """
    Add NRMSE/MAPE metrics + 95% CI to the top-right legend
    Args:
        ax: Matplotlib axes object
        obs_line: Line2D object for observed data
        model_line: Line2D object for model predictions
        nrmse_val: NRMSE value (formatted to 3 decimal places)
        mape_val: MAPE value (formatted to 3 decimal places)
        band_color: Color of the prediction interval (matches model line)
        ci_label: Label for prediction interval (default: "95% CI")
    Returns:
        matplotlib.legend.Legend: Legend object
    """
    # Metrics text (NRMSE + MAPE)
    metrics_text = f"NRMSE = {nrmse_val:.3f}\nMAPE  = {mape_val:.3f}"
    # Dummy line for metrics text (invisible)
    dummy_line = Line2D([0], [0], color='none')
    
    # Build legend handles and labels
    handles = [obs_line, model_line]
    labels = ["Observed", "Model"]
    
    # Add 95% CI patch if color is provided
    if band_color is not None:
        ci_patch = mpatches.Patch(
            facecolor=band_color, edgecolor='none', 
            alpha=PRED_INT_ALPHA, label=ci_label
        )
        handles.append(ci_patch)
        labels.append(ci_label)
    
    # Add metrics text
    handles.append(dummy_line)
    labels.append(metrics_text)
    
    # Create legend (no frame for cleaner look)
    legend = ax.legend(handles=handles, labels=labels, loc='upper right', frameon=False)
    return legend

# ================== 6) Main Batch Processing Workflow ==================
def run_batch_analysis(data_dir,
                       split_ratio=split_ratio,
                       use_local_J0=use_local_J0_for_segments,
                       display_plots=display_plots,
                       exclude_files=exclude_files):
    """
    Batch process SA membrane fouling data:
    1. Read/clean data (multi-encoding + column normalization)
    2. Whole-section fitting + metrics + 95% prediction interval
    3. Three-stage fitting (early/middle/late) + metrics + 95% CI
    4. Export per-group PDF plots (whole + three stages, with NRMSE/MAPE + 95% CI)
    5. Export summary CSV (metrics + parameters + fouling proportions)
    6. Generate NRMSE/MAPE boxplots + violin plots
    """
    # Validate input directory
    if not data_dir or not os.path.isdir(data_dir):
        print(f"[Fatal Error] Invalid data directory: {data_dir}")
        return
    
    # Filter files: only process "SA数据*.csv" and exclude specified files
    file_list = []
    for file_name in os.listdir(data_dir):
        # Check file format and prefix
        if not (file_name.lower().endswith('.csv') and file_name.startswith('SA数据')):
            continue
        # Exclude files with specified substrings
        if exclude_files and any(excl_substring in file_name for excl_substring in exclude_files):
            continue
        file_list.append(file_name)
    
    file_list.sort()
    file_paths = [os.path.join(data_dir, file_name) for file_name in file_list]
    
    if not file_list:
        print(f"[Error] No valid files found (pattern: 'SA数据*.csv') in: {data_dir}")
        return
    
    # Initialize storage for results
    summary_rows = []
    # Storage for distribution plots (NRMSE/MAPE across segments)
    nrmse_data = {"Whole": [], "Early": [], "Middle": [], "Late": []}
    mape_data = {"Whole": [], "Early": [], "Middle": [], "Late": []}
    
    # Process each file
    for idx, file_path in enumerate(file_paths, 1):
        file_name = os.path.basename(file_path)
        group_id = extract_group_id(file_name)
        
        # ============ Step 1: Read and Preprocess Data ============
        try:
            # Robust CSV reading with multi-encoding support
            df, used_encoding = read_csv_robust(file_path)
            # Normalize column names to "Time (s)" and "Flux"
            df = normalize_columns_to_standard(df)
            # Check required columns
            if not {"Time (s)", "Flux"}.issubset(df.columns):
                print(f"[Skipped] {file_name}: Missing required columns. Found columns: {list(df.columns)}")
                continue
            # Convert to numeric (coerce errors to NaN)
            time_raw = df["Time (s)"].values.astype(float)
            flux_raw = df["Flux"].values.astype(float)
        except Exception as e:
            print(f"[Skipped] {file_name}: Data preprocessing failed. Error: {str(e)}")
            continue
        
        # Clean data (remove NaN/Inf + trim tail)
        time_clean, flux_clean = clean_data_series(time_raw, flux_raw, TRIM_TAIL_FRACTION)
        
        if len(time_clean) < 5:
            print(f"[Skipped] {file_name}: Insufficient cleaned data points (count={len(time_clean)} < 5)")
            continue
        
        print(f"[Processing] {file_name} | Raw Points={len(time_raw)} | Cleaned Points={len(time_clean)} | Encoding={used_encoding}")
        
        # Initial flux for whole section
        J0_whole = flux_clean[0]
        
        # ============ Step 2: Whole-Section Fitting ============
        try:
            # Fit unified model
            whole_params, _ = fit_unified_model(time_clean, flux_clean, J0_whole, seed=RANDOM_SEED, exp_floor=-50.0)
            flux_pred_whole = unified_fouling_model(whole_params, time_clean, J0_whole, exp_floor=-50.0)
            
            # Calculate evaluation metrics
            mse_whole = calculate_mse(flux_clean, flux_pred_whole)
            rmse_whole = calculate_rmse(flux_clean, flux_pred_whole)
            nrmse_whole = calculate_nrmse(flux_clean, flux_pred_whole, mode=NRMSE_MODE)
            mape_whole = calculate_mape(flux_clean, flux_pred_whole)
            r2_whole = r2_score(flux_clean, flux_pred_whole)
            
            # Calculate fouling proportions
            mechanism_rates_whole = calculate_mechanism_rates(whole_params, time_clean, J0_whole)
            fouling_props_whole = calculate_fouling_proportions(time_clean, mechanism_rates_whole)
            
            # Calculate 95% prediction interval (new)
            pred_band_lower_whole, pred_band_upper_whole, residual_std_whole = calculate_prediction_band(
                flux_pred_whole, flux_clean, flux_pred_whole, USE_LOG_FIT, z_score=PRED_Z_SCORE
            )
            
            # Store data for distribution plots
            nrmse_data["Whole"].append(nrmse_whole)
            mape_data["Whole"].append(mape_whole)
        except Exception as e:
            print(f"[Skipped] {file_name}: Whole-section fitting failed. Error: {str(e)}")
            continue
        
        # ============ Step 3: Export Whole-Section Plot (with 95% CI) ============
        group_id_tag = group_id if group_id is not None else idx
        try:
            fig, ax = plt.subplots(figsize=(6.2, 4.2))
            # Plot observed data and model prediction
            obs_line = ax.plot(time_clean, flux_clean, 'o', markersize=2.8, label="Observed")[0]
            model_line = ax.plot(time_clean, flux_pred_whole, '-', linewidth=1.8, label="Model")[0]
            # Plot 95% prediction interval (shadow)
            band_color = model_line.get_color()
            ax.fill_between(
                time_clean, pred_band_lower_whole, pred_band_upper_whole,
                alpha=PRED_INT_ALPHA, facecolor=band_color, edgecolor='none'
            )
            # Add labels and title
            ax.set_xlabel("Time (s)")
            ax.set_ylabel("Flux")
            ax.set_title(f"SA - Whole-Section Fit - Group {group_id_tag:03d}")
            ax.grid(True, alpha=0.3)
            # Add NRMSE/MAPE + 95% CI to legend
            add_metrics_and_ci_to_legend(ax, obs_line, model_line, nrmse_whole, mape_whole, band_color=band_color)
            # Save plot (300 dpi)
            fig.tight_layout()
            plot_save_path = os.path.join(fig_out_dir, f"SA_group_{group_id_tag:03d}_whole.pdf")
            fig.savefig(plot_save_path, dpi=300)
            # Display plot if enabled
            if display_plots:
                plt.show()
            plt.close(fig)
        except Exception as e:
            print(f"[Warning] Failed to save whole-section plot for {file_name}. Error: {str(e)}")
        
        # ============ Step 4: Three-Stage Fitting ============
        total_points = len(time_clean)
        early_end_idx = int(total_points * split_ratio[0])
        middle_end_idx = int(total_points * split_ratio[1])
        
        # Define stages (early/middle/late)
        stages = {
            "Early": (time_clean[:early_end_idx], flux_clean[:early_end_idx]),
            "Middle": (time_clean[early_end_idx:middle_end_idx], flux_clean[early_end_idx:middle_end_idx]),
            "Late": (time_clean[middle_end_idx:], flux_clean[middle_end_idx:])
        }
        
        # Storage for stage-wise metrics
        stage_metrics = {"Early": {}, "Middle": {}, "Late": {}}
        
        for stage_name, (time_stage_raw, flux_stage_raw) in stages.items():
            # Clean stage data (no tail trimming for stages)
            time_stage, flux_stage = clean_data_series(time_stage_raw, flux_stage_raw, trim_tail_frac=0.0)
            
            if len(time_stage) < 5:
                print(f"  - {stage_name} stage: Insufficient data points (<5) → skipped")
                stage_metrics[stage_name] = {
                    "R2": np.nan, "MSE": np.nan, "RMSE": np.nan,
                    "NRMSE": np.nan, "MAPE": np.nan, "params": [np.nan]*6,
                    "residual_std": np.nan
                }
                # Append NaN to distribution data
                nrmse_data[stage_name].append(np.nan)
                mape_data[stage_name].append(np.nan)
                continue
            
            # Relative time (start from 0 for the stage)
            time_rel = time_stage - time_stage[0]
            # Initial flux for the stage (local or global)
            J0_stage = flux_stage[0] if use_local_J0 else J0_whole
            
            try:
                # Stage-wise refitting with regularization
                stage_params, _ = fit_stage_with_regularization(
                    time_rel, flux_stage, J0_stage, whole_params,
                    lam=STAGE_REG_LAMBDA, seed=RANDOM_SEED, exp_floor=-50.0
                )
                flux_pred_stage = unified_fouling_model(stage_params, time_rel, J0_stage, exp_floor=-50.0)
                
                # Calculate stage-wise metrics
                mse_stage = calculate_mse(flux_stage, flux_pred_stage)
                rmse_stage = calculate_rmse(flux_stage, flux_pred_stage)
                nrmse_stage = calculate_nrmse(flux_stage, flux_pred_stage, mode=NRMSE_MODE)
                mape_stage = calculate_mape(flux_stage, flux_pred_stage)
                r2_stage = r2_score(flux_stage, flux_pred_stage)
                residual_std_stage = calculate_residual_std(flux_stage, flux_pred_stage, USE_LOG_FIT)
                
                # Calculate stage-wise 95% prediction interval (new)
                pred_band_lower_stage, pred_band_upper_stage, _ = calculate_prediction_band(
                    flux_pred_stage, flux_stage, flux_pred_stage, USE_LOG_FIT, z_score=PRED_Z_SCORE
                )
                
                # Store stage-wise metrics
                stage_metrics[stage_name] = {
                    "R2": r2_stage, "MSE": mse_stage, "RMSE": rmse_stage,
                    "NRMSE": nrmse_stage, "MAPE": mape_stage, "params": list(stage_params),
                    "residual_std": residual_std_stage
                }
                
                # Store data for distribution plots
                nrmse_data[stage_name].append(nrmse_stage)
                mape_data[stage_name].append(mape_stage)
                
                # ============ Export Stage-Wise Plot (with 95% CI) ============
                fig, ax = plt.subplots(figsize=(6.2, 4.2))
                obs_line = ax.plot(time_stage, flux_stage, 'o', markersize=2.8, label="Observed")[0]
                model_line = ax.plot(time_stage, flux_pred_stage, '-', linewidth=1.8, label="Model")[0]
                # Plot 95% prediction interval
                band_color = model_line.get_color()
                ax.fill_between(
                    time_stage, pred_band_lower_stage, pred_band_upper_stage,
                    alpha=PRED_INT_ALPHA, facecolor=band_color, edgecolor='none'
                )
                # Add labels and title
                ax.set_xlabel("Time (s)")
                ax.set_ylabel("Flux")
                ax.set_title(f"SA - {stage_name} Stage Fit - Group {group_id_tag:03d}")
                ax.grid(True, alpha=0.3)
                # Add NRMSE/MAPE + 95% CI to legend
                add_metrics_and_ci_to_legend(ax, obs_line, model_line, nrmse_stage, mape_stage, band_color=band_color)
                # Save plot
                fig.tight_layout()
                plot_save_path = os.path.join(fig_out_dir, f"SA_group_{group_id_tag:03d}_{stage_name.lower()}.pdf")
                fig.savefig(plot_save_path, dpi=300)
                if display_plots:
                    plt.show()
                plt.close(fig)
                
            except Exception as e:
                print(f"  - {stage_name} stage: Fitting failed. Error: {str(e)}")
                stage_metrics[stage_name] = {
                    "R2": np.nan, "MSE": np.nan, "RMSE": np.nan,
                    "NRMSE": np.nan, "MAPE": np.nan, "params": [np.nan]*6,
                    "residual_std": np.nan
                }
                nrmse_data[stage_name].append(np.nan)
                mape_data[stage_name].append(np.nan)
        
        # ============ Step 5: Compile Summary Row ============
        summary_row = {
            "group_name": file_name,
            "group_id": group_id_tag,
            "encoding": used_encoding,
            "raw_data_points": len(time_raw),
            "cleaned_data_points": len(time_clean),
            "initial_flux_J0": J0_whole,
            # Whole-section parameters
            "Ks_whole": whole_params[0], "Kc_whole": whole_params[1], "Kb_whole": whole_params[2],
            "Ki_whole": whole_params[3], "a_whole": whole_params[4], "b_whole": whole_params[5],
            # Whole-section metrics + residual std (for 95% CI)
            "R2_whole": r2_whole, "MSE_whole": mse_whole, "RMSE_whole": rmse_whole,
            "NRMSE_whole": nrmse_whole, "MAPE_whole": mape_whole, "residual_std_whole": residual_std_whole,
            # Whole-section fouling proportions
            "eta1_standard_whole": fouling_props_whole[0],
            "eta2_complete_whole": fouling_props_whole[1],
            "eta3_intermediate_whole": fouling_props_whole[2],
            "eta4_cake_whole": fouling_props_whole[3],
            # Early stage metrics + parameters
            "R2_early": stage_metrics["Early"]["R2"], "MSE_early": stage_metrics["Early"]["MSE"],
            "RMSE_early": stage_metrics["Early"]["RMSE"], "NRMSE_early": stage_metrics["Early"]["NRMSE"],
            "MAPE_early": stage_metrics["Early"]["MAPE"], "residual_std_early": stage_metrics["Early"]["residual_std"],
            "Ks_early": stage_metrics["Early"]["params"][0], "Kc_early": stage_metrics["Early"]["params"][1],
            "Kb_early": stage_metrics["Early"]["params"][2], "Ki_early": stage_metrics["Early"]["params"][3],
            "a_early": stage_metrics["Early"]["params"][4], "b_early": stage_metrics["Early"]["params"][5],
            # Middle stage metrics + parameters
            "R2_middle": stage_metrics["Middle"]["R2"], "MSE_middle": stage_metrics["Middle"]["MSE"],
            "RMSE_middle": stage_metrics["Middle"]["RMSE"], "NRMSE_middle": stage_metrics["Middle"]["NRMSE"],
            "MAPE_middle": stage_metrics["Middle"]["MAPE"], "residual_std_middle": stage_metrics["Middle"]["residual_std"],
            "Ks_middle": stage_metrics["Middle"]["params"][0], "Kc_middle": stage_metrics["Middle"]["params"][1],
            "Kb_middle": stage_metrics["Middle"]["params"][2], "Ki_middle": stage_metrics["Middle"]["params"][3],
            "a_middle": stage_metrics["Middle"]["params"][4], "b_middle": stage_metrics["Middle"]["params"][5],
            # Late stage metrics + parameters
            "R2_late": stage_metrics["Late"]["R2"], "MSE_late": stage_metrics["Late"]["MSE"],
            "RMSE_late": stage_metrics["Late"]["RMSE"], "NRMSE_late": stage_metrics["Late"]["NRMSE"],
            "MAPE_late": stage_metrics["Late"]["MAPE"], "residual_std_late": stage_metrics["Late"]["residual_std"],
            "Ks_late": stage_metrics["Late"]["params"][0], "Kc_late": stage_metrics["Late"]["params"][1],
            "Kb_late": stage_metrics["Late"]["params"][2], "Ki_late": stage_metrics["Late"]["params"][3],
            "a_late": stage_metrics["Late"]["params"][4], "b_late": stage_metrics["Late"]["params"][5],
            # Fitting configuration
            "use_log_fit": USE_LOG_FIT, "use_huber_loss": USE_HUBER,
            "huber_delta": HUBER_DELTA, "trim_tail_fraction": TRIM_TAIL_FRACTION,
            "use_local_J0_for_stages": use_local_J0, "stage_regularization_lambda": STAGE_REG_LAMBDA,
            "pred_interval_z_score": PRED_Z_SCORE, "pred_interval_alpha": PRED_INT_ALPHA
        }
        summary_rows.append(summary_row)
    
    # ============ Step 6: Export Summary CSV ============
    if not summary_rows:
        print("[Error] No valid results to export.")
        return
    
    summary_df = pd.DataFrame(summary_rows).sort_values("group_id")
    summary_df.to_csv(metrics_csv_path, index=False, encoding="utf-8-sig")
    print(f"\n✅ Fitting metrics CSV exported to: {metrics_csv_path}")
    
    # ============ Step 7: Generate NRMSE/MAPE Distribution Plots ============
    # Prepare data for plotting (remove NaN/Inf)
    plot_labels = ["Whole", "Early", "Middle", "Late"]
    nrmse_plot_data = [
        pd.Series(nrmse_data[label]).replace([np.inf, -np.inf], np.nan).dropna() for label in plot_labels
    ]
    mape_plot_data = [
        pd.Series(mape_data[label]).replace([np.inf, -np.inf], np.nan).dropna() for label in plot_labels
    ]
    
    # Color theme (green/teal, matching original)
    light_color = "#A7DCC8"    # Light teal-green
    dark_color = "#2A9D8F"     # Dark teal-green
    median_color = "#0E5E55"   # Darker teal-green for medians
    y_axis_limits = (0.0, 0.25)  # Unified y-axis limits for consistency
    
    # ---- NRMSE Boxplot ----
    fig, ax = plt.subplots(figsize=(6, 4.5))
    box_plot = ax.boxplot(nrmse_plot_data, labels=plot_labels, notch=False, patch_artist=True)
    # Customize boxplot colors
    for box in box_plot['boxes']:
        box.set(facecolor=light_color, edgecolor=dark_color, alpha=0.75, linewidth=1.2)
    for median in box_plot['medians']:
        median.set(color=dark_color, linewidth=1.6)
    for whisker in box_plot['whiskers']:
        whisker.set(color=dark_color, linewidth=1.2)
    for cap in box_plot['caps']:
        cap.set(color=dark_color, linewidth=1.2)
    for flier in box_plot['fliers']:
        flier.set(marker='o', markersize=3, markerfacecolor=dark_color, markeredgecolor=dark_color, alpha=0.5)
    # Add labels and customize
    ax.set_ylabel("NRMSE")
    ax.set_title("NRMSE across Segments — SA")
    ax.set_ylim(y_axis_limits)
    ax.grid(True, axis="y", alpha=0.3)
    fig.tight_layout()
    boxplot_save_path = os.path.join(fig_out_dir, "SA_NRMSE_boxplot.pdf")
    fig.savefig(boxplot_save_path, dpi=300)
    plt.close(fig)
    
    # ---- NRMSE Violin Plot ----
    fig, ax = plt.subplots(figsize=(6, 4.5))
    violin_plot = ax.violinplot(nrmse_plot_data, showmeans=True, showmedians=True)
    # Customize violin plot colors
    for body in violin_plot['bodies']:
        body.set_facecolor(light_color)
        body.set_edgecolor(dark_color)
        body.set_alpha(0.75)
        body.set_linewidth(1.0)
    if 'cmeans' in violin_plot:
        violin_plot['cmeans'].set_color(dark_color)
        violin_plot['cmeans'].set_linewidth(1.2)
    if 'cmedians' in violin_plot:
        violin_plot['cmedians'].set_color(median_color)
        violin_plot['cmedians'].set_linewidth(1.2)
    # Add labels and customize
    ax.set_xticks([1, 2, 3, 4])
    ax.set_xticklabels(plot_labels)
    ax.set_ylabel("NRMSE")
    ax.set_title("NRMSE across Segments (Violin Plot) — SA")
    ax.set_ylim(y_axis_limits)
    ax.grid(True, axis="y", alpha=0.3)
    fig.tight_layout()
    violin_save_path = os.path.join(fig_out_dir, "SA_NRMSE_violinplot.pdf")
    fig.savefig(violin_save_path, dpi=300)
    plt.close(fig)
    
    # ---- MAPE Boxplot ----
    fig, ax = plt.subplots(figsize=(6, 4.5))
    box_plot = ax.boxplot(mape_plot_data, labels=plot_labels, notch=False, patch_artist=True)
    # Customize boxplot colors
    for box in box_plot['boxes']:
        box.set(facecolor=light_color, edgecolor=dark_color, alpha=0.75, linewidth=1.2)
    for median in box_plot['medians']:
        median.set(color=dark_color, linewidth=1.6)
    for whisker in box_plot['whiskers']:
        whisker.set(color=dark_color, linewidth=1.2)
    for cap in box_plot['caps']:
        cap.set(color=dark_color, linewidth=1.2)
    for flier in box_plot['fliers']:
        flier.set(marker='o', markersize=3, markerfacecolor=dark_color, markeredgecolor=dark_color, alpha=0.5)
    # Add labels and customize
    ax.set_ylabel("MAPE")
    ax.set_title("MAPE across Segments — SA")
    ax.set_ylim(y_axis_limits)
    ax.grid(True, axis="y", alpha=0.3)
    fig.tight_layout()
    boxplot_save_path = os.path.join(fig_out_dir, "SA_MAPE_boxplot.pdf")
    fig.savefig(boxplot_save_path, dpi=300)
    plt.close(fig)
    
    # ---- MAPE Violin Plot ----
    fig, ax = plt.subplots(figsize=(6, 4.5))
    violin_plot = ax.violinplot(mape_plot_data, showmeans=True, showmedians=True)
    # Customize violin plot colors
    for body in violin_plot['bodies']:
        body.set_facecolor(light_color)
        body.set_edgecolor(dark_color)
        body.set_alpha(0.75)
        body.set_linewidth(1.0)
    if 'cmeans' in violin_plot:
        violin_plot['cmeans'].set_color(dark_color)
        violin_plot['cmeans'].set_linewidth(1.2)
    if 'cmedians' in violin_plot:
        violin_plot['cmedians'].set_color(median_color)
        violin_plot['cmedians'].set_linewidth(1.2)
    # Add labels and customize
    ax.set_xticks([1, 2, 3, 4])
    ax.set_xticklabels(plot_labels)
    ax.set_ylabel("MAPE")
    ax.set_title("MAPE across Segments (Violin Plot) — SA")
    ax.set_ylim(y_axis_limits)
    ax.grid(True, axis="y", alpha=0.3)
    fig.tight_layout()
    violin_save_path = os.path.join(fig_out_dir, "SA_MAPE_violinplot.pdf")
    fig.savefig(violin_save_path, dpi=300)
    plt.close(fig)
    
    print(f"✅ Distribution plots (boxplots/violin plots) exported to: {fig_out_dir}")
    print("\nBatch processing completed successfully!")

# ================== Program Entry Point ==================
if __name__ == "__main__":
    np.random.seed(RANDOM_SEED)
    run_batch_analysis(
        data_dir=folder_path,
        split_ratio=split_ratio,
        use_local_J0=use_local_J0_for_segments,
        display_plots=display_plots,
        exclude_files=exclude_files
    )