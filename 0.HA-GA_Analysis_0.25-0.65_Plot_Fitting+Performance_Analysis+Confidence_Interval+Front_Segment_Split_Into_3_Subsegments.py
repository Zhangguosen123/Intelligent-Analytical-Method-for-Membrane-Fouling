# -*- coding: utf-8 -*-
"""
Membrane Fouling Model v5 (HA-Specific: 5-Segment Fitting + NRMSE/MAPE + 95% Prediction Bands)
Core Features:
- Robust CSV reading with multi-encoding fallback (utf-8-sig/utf-8/gbk/latin1)
- Column name normalization to "time_s" (time) and "flux" (actual flux)
- Per-group visualization: Whole-segment + 5-segment fitting curves 
  (EARLY1/EARLY2/EARLY3/MIDDLE/LATE; NRMSE/MAPE in top-right legend + 95% prediction bands)
- Multi-metric calculation & export: R², MSE, RMSE, NRMSE, MAPE (Whole/Early/Middle/Late) as CSV
  (Early = combined EARLY1+EARLY2+EARLY3; maintains backward compatibility)
- Statistical plots: NRMSE/MAPE boxplots & violin plots (Whole/Early/Middle/Late) saved as PDF
- Updated 5-segment split: First 25% split into 3 equal sub-segments + Middle 40% + Late 35%
- Residual-based 95% prediction bands (log-space or linear-space)
- Robust fitting with log-transform + Huber loss + regularization for segment refitting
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
import matplotlib.patches as mpatches  # For prediction band legend

# ================== Global Configuration (Set by User) ==================
# Data directory (path to HA CSV files)
folder_path = r""  # e.g., r"./data/HA/model_data1" or r"C:\path\to\HA_model_data1"

# Output directory for PDF plots (auto-created if not exists)
fig_out_dir = r""  # e.g., r"./plots/HA_model/5_segment_fitting"
if fig_out_dir:
    os.makedirs(fig_out_dir, exist_ok=True)

# Output directory for metrics CSV (auto-created if not exists)
csv_out_dir = r""  # e.g., r"./results/HA_model"
metrics_csv_filename = "HA_5segment_fitting_metrics_v5.csv"
metrics_csv_path = os.path.join(csv_out_dir, metrics_csv_filename) if (csv_out_dir and metrics_csv_filename) else ""
if csv_out_dir and not os.path.exists(csv_out_dir):
    os.makedirs(csv_out_dir, exist_ok=True)

# ——Excluded Group IDs (uncomment and modify if needed)——
exclude_ids = set()  # e.g., {6, 7, 14, 15, 2, 20, 33}

# Segment split ratio (base for 5-segment division)
# Total split: First 25% (split into 3 sub-segments) + Middle 40% + Late 35%
split_ratio = (0.25, 0.65)
# Use local initial flux (J0) for segment fitting (True/False)
use_local_J0_for_segments = True
# Show interactive plots (does not affect PDF saving)
show_interactive_plots = True

# ——Robust Fitting Options——
USE_LOG_FIT = True               # Use log-space fitting (reduces magnitude bias)
USE_HUBER = True                 # Use Huber loss (robust to outliers)
HUBER_DELTA = 0.002              # Delta parameter for Huber loss
TRIM_TAIL_FRAC = 0.01            # Fraction of tail data to trim (0=no trimming)

# ——Genetic Algorithm (GA) Hyperparameters——
GA_POP = 80                      # Population size
GA_GEN = 150                     # Number of generations
GA_MUT = 0.10                    # Mutation rate (0-1)
GA_ELITE = 2                     # Number of elite individuals to retain
RANDOM_SEED = 42                 # Random seed for reproducibility

# ——Regularization Strength for Segment Refitting——
SEG_LAMBDA = 1e-3

# ——Parameter Bounds (Ks, Kc, Kb, Ki, a, b)——
BOUNDS = [(0, 1)] * 4 + [(0.05, 1)] * 2
SPAN = np.array([hi - lo for (lo, hi) in BOUNDS], dtype=float)  # Parameter range span (for regularization)

# ——Numerical Safety Threshold——
EPS = 1e-12

# ——Error Metric Parameters (Safety Guards)——
NRMSE_MODE = "range"             # 'range': RMSE / (max(y) - min(y)) (suitable for cross-group comparison)
MAPE_FLOOR_FRAC = 0.05           # MAPE denominator floor = 0.05 * median(|y|)
MAPE_MIN_FLOOR = 1e-8            # Minimum floor to avoid division by zero

# ——Prediction Band Parameters——
PRED_INT_ALPHA = 0.18            # Transparency of prediction band shadow
PRED_Z = 1.96                    # Z-score for ~95% confidence/prediction interval
MIN_BAND_WIDTH_FRAC = 1e-5       # Minimum band width (relative to predicted flux) to avoid numerical issues

# ================== 0) Robust CSV Reading + Column Normalization ==================
def read_csv_robust(file_path):
    """
    Robust CSV reading with multi-encoding fallback: utf-8-sig → utf-8 → gbk → latin1
    Returns: (DataFrame, used_encoding)
    Raises RuntimeError if all encodings fail.
    """
    encodings = ("utf-8-sig", "utf-8", "gbk", "latin1")
    for enc in encodings:
        try:
            df = pd.read_csv(file_path, encoding=enc)
            return df, enc
        except Exception:
            continue
    raise RuntimeError(f"Failed to read file with all tested encodings: {file_path}")

def normalize_cols_to_standard(df):
    """
    Normalize diverse column names to standard labels: "time_s" (time) and "flux" (actual flux)
    Processing steps:
    1. Remove BOM, leading/trailing whitespace, full-width brackets
    2. Convert to lowercase and remove internal spaces
    3. Map synonyms:
       - Time: 时间s, 时间(s), times, time(s), time, t, 时间 → "time_s"
       - Flux: 实际通量, 通量, flux, j → "flux"
    """
    def normalize_key(column_name):
        """Helper to normalize column name for synonym matching"""
        c = str(column_name).replace("\ufeff", "").strip()
        c = c.replace("（", "(").replace("）", ")")
        c = c.replace(" ", "").lower()
        return c

    column_mapping = {}
    for col in df.columns:
        norm_col = normalize_key(col)
        # Map time-related columns to "time_s"
        if norm_col in {"时间s", "时间(s)", "times", "time(s)", "time", "t", "时间"}:
            column_mapping[col] = "time_s"
        # Map flux-related columns to "flux"
        elif norm_col in {"实际通量", "通量", "flux", "j"}:
            column_mapping[col] = "flux"
    
    return df.rename(columns=column_mapping)

# ================== 1) Model & Objective Function (Updated Formulation) ==================
def stage1_model(params, t, J0, exp_floor=-50.0):
    """
    Updated unified fouling model (corresponds to derived equations (8) and (10)):
    Parameters: (Ks, Kc, Kb, Ki, a, b)
    Intermediate coefficients:
        c1 = 10*Ks*J0/2, c2 = 10*Kb, c3 = 10*Ki*J0, c4 = 20*Kc*J0²
    Model formula:
        J = J0 * (1+c1*t)^(-2a) * exp(-b*c2*t) * (1+c3*t)^(-(1-b)) * (1+c4*t)^(-(1-a)/2)
    Returns: Predicted flux array (non-negative)
    """
    Ks, Kc, Kb, Ki, a, b = params
    # Intermediate coefficients
    c1 = 10.0 * Ks * J0 / 2.0
    c2 = 10.0 * Kb
    c3 = 10.0 * Ki * J0
    c4 = 20.0 * Kc * J0**2

    # Calculate bases (avoid division by zero/underflow)
    base1 = np.maximum(1.0 + c1 * t, EPS)  # (1 + c1*t)
    base3 = np.maximum(1.0 + c3 * t, EPS)  # (1 + c3*t)
    base4 = np.maximum(1.0 + c4 * t, EPS)  # (1 + c4*t)

    # Model terms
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

def objective(params, t, J_obs, J0, use_log=USE_LOG_FIT, use_huber=USE_HUBER, delta=HUBER_DELTA, exp_floor=-50.0):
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

# ================== 2) Real-Coded GA (Returns Optimal Parameters) ==================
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
        min_fitness: Minimum fitness value (objective function value)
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

    # Evolution loop
    for _ in range(generations):
        # Evaluate fitness for all individuals
        fitness_scores = np.array([calculate_fitness(ind) for ind in population])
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
    min_fitness = final_fitness.min()

    return best_params, min_fitness

def fit_stage1_ga(t, J_obs, J0, seed=RANDOM_SEED, exp_floor=-50.0):
    """Fit stage1 model using Genetic Algorithm"""
    if len(t) < 10:  # Insufficient data → return default params
        return np.array([0.1, 0.1, 0.1, 0.1, 0.5, 0.5]), None
    # Objective function arguments
    obj_args = (t, J_obs, J0, USE_LOG_FIT, USE_HUBER, HUBER_DELTA, exp_floor)
    best_params, min_fitness = genetic_algorithm(objective, BOUNDS, seed=seed, obj_args=obj_args)
    return best_params, min_fitness

def fit_segment_ga_with_reg(t_rel, J_seg, J0_seg, p_whole, lam=SEG_LAMBDA, seed=RANDOM_SEED, exp_floor=-50.0):
    """Fit segment with regularization (proximity to whole-segment parameters)"""
    obj_args = (t_rel, J_seg, J0_seg, p_whole, lam, exp_floor)
    best_params, min_fitness = genetic_algorithm(objective_with_reg, BOUNDS, seed=seed, obj_args=obj_args)
    return best_params, min_fitness

# ================== 3) Mechanism Contribution Decomposition ==================
def mechanism_rates(params, t, J0):
    """
    Calculate instantaneous contribution rates of the four fouling mechanisms:
    s1: Standard blocking rate
    s2: Complete blocking rate
    s3: Intermediate blocking rate
    s4: Cake filtration rate
    Formula:
        s1 = -2a*c1/(1+c1*t)
        s2 = -b*c2
        s3 = -(1-b)*c3/(1+c3*t)
        s4 = -(1-a)*c4/[2*(1+c4*t)]
    Where: c1=10KsJ0/2, c2=10Kb, c3=10KiJ0, c4=20KcJ0²
    Returns: Tuple (s1, s2, s3, s4)
    """
    Ks, Kc, Kb, Ki, a, b = params
    # Intermediate coefficients (consistent with stage1_model)
    c1 = 10.0 * Ks * J0 / 2.0
    c2 = 10.0 * Kb
    c3 = 10.0 * Ki * J0
    c4 = 20.0 * Kc * J0**2

    # Instantaneous rates (avoid division by zero)
    s1 = - (2.0 * a) * c1 / (1.0 + c1 * t + EPS)
    s2 = -b * c2 * np.ones_like(t)
    s3 = - (1.0 - b) * c3 / (1.0 + c3 * t + EPS)
    s4 = - (1.0 - a) * c4 / (2.0 * (1.0 + c4 * t + EPS))
    return s1, s2, s3, s4

def shares_by_integral(t, s_tuple):
    """
    Calculate contribution ratios (η1~η4) of the four mechanisms:
    D_i = -∫s_i(t)dt ≥ 0 (integrate negative rate for non-negative contribution)
    η_i = D_i / ΣD_i (sum of η1~η4 = 1)
    Returns: Array [η1, η2, η3, η4]
    """
    mechanism_contributions = []
    for s in s_tuple:
        # Integrate negative rate to get non-negative contribution
        contribution = -np.trapz(s, t)
        mechanism_contributions.append(max(contribution, 0.0))  # Ensure non-negative (numerical stability)
    
    total_contribution = sum(mechanism_contributions) + EPS  # Avoid division by zero
    contribution_ratios = np.array([c / total_contribution for c in mechanism_contributions])
    return contribution_ratios

# ================== 4) Error Metrics (with Safety Guards) ==================
def calculate_mse(y_obs, y_pred):
    """Mean Squared Error (MSE)"""
    valid_mask = np.isfinite(y_obs) & np.isfinite(y_pred)
    if valid_mask.sum() == 0:
        return np.nan
    return float(np.mean((y_obs[valid_mask] - y_pred[valid_mask]) ** 2))

def calculate_rmse(y_obs, y_pred):
    """Root Mean Squared Error (RMSE)"""
    return float(np.sqrt(calculate_mse(y_obs, y_pred))) if np.isfinite(calculate_mse(y_obs, y_pred)) else np.nan

def calculate_nrmse(y_obs, y_pred, mode=NRMSE_MODE):
    """Normalized RMSE (NRMSE): RMSE / (max(y)-min(y)) (range mode) or RMSE / mean(abs(y)) (mean mode)"""
    rmse = calculate_rmse(y_obs, y_pred)
    if not np.isfinite(rmse):
        return np.nan
    
    valid_obs_mask = np.isfinite(y_obs)
    if valid_obs_mask.sum() == 0:
        return np.nan
    
    # Calculate denominator based on mode
    if mode == "range":
        denom = float(np.nanmax(y_obs[valid_obs_mask]) - np.nanmin(y_obs[valid_obs_mask]))
    else:  # mean mode
        denom = float(np.nanmean(np.abs(y_obs[valid_obs_mask])))
    
    denom = max(denom, EPS)  # Avoid division by zero
    return float(rmse / denom)

def calculate_mape(y_obs, y_pred, floor_frac=MAPE_FLOOR_FRAC, min_floor=MAPE_MIN_FLOOR):
    """Mean Absolute Percentage Error (MAPE) with safety floor to avoid division by zero"""
    valid_mask = np.isfinite(y_obs) & np.isfinite(y_pred)
    if valid_mask.sum() == 0:
        return np.nan
    
    y_valid = y_obs[valid_mask]
    y_pred_valid = y_pred[valid_mask]
    
    # Calculate safety floor (prevents division by small values)
    median_abs_obs = float(np.nanmedian(np.abs(y_valid)))
    safety_floor = max(min_floor, floor_frac * median_abs_obs)
    
    # Calculate MAPE
    denom = np.maximum(np.abs(y_valid), safety_floor)
    return float(np.mean(np.abs(y_valid - y_pred_valid) / denom))

# ================== 4.5) Residual-Based 95% Prediction Bands ==================
def calculate_residuals(y_obs, y_pred, use_log):
    """Calculate residuals (log-space or linear-space)"""
    valid_mask = np.isfinite(y_obs) & np.isfinite(y_pred)
    if valid_mask.sum() < 2:
        return np.array([np.nan])
    
    y_valid = np.maximum(y_obs[valid_mask], EPS) if use_log else y_obs[valid_mask]
    y_pred_valid = np.maximum(y_pred[valid_mask], EPS) if use_log else y_pred[valid_mask]
    
    return (np.log(y_valid) - np.log(y_pred_valid)) if use_log else (y_valid - y_pred_valid)

def calculate_residual_std(y_obs, y_pred, use_log):
    """Calculate residual standard deviation (with fallback to RMSE for numerical stability)"""
    residuals = calculate_residuals(y_obs, y_pred, use_log)
    if np.all(~np.isfinite(residuals)):
        return np.nan
    
    # Unbiased standard deviation estimate
    residual_std = float(np.nanstd(residuals, ddof=1))
    
    # Fallback if residual_std is invalid (non-finite or non-positive)
    if not np.isfinite(residual_std) or residual_std <= 0:
        if use_log:
            # Use RMSE in log-space
            y_valid = np.maximum(y_obs, EPS)
            y_pred_valid = np.maximum(y_pred, EPS)
            log_residuals = np.log(y_valid) - np.log(y_pred_valid)
            log_residuals = log_residuals[np.isfinite(log_residuals)]
            residual_std = float(np.sqrt(np.mean(log_residuals ** 2))) if log_residuals.size > 0 else np.nan
        else:
            # Use linear-space RMSE
            residual_std = calculate_rmse(y_obs, y_pred)
    
    return residual_std

def get_prediction_bands(J_pred, y_obs, y_pred, use_log, z=PRED_Z):
    """
    Calculate 95% prediction bands based on residual standard deviation:
    - Log-space: J_pred * exp(±z*residual_std)
    - Linear-space: J_pred ± z*residual_std
    Returns: (lower_bound, upper_bound, residual_std)
    """
    residual_std = calculate_residual_std(y_obs, y_pred, use_log)
    if not np.isfinite(residual_std):
        residual_std = 0.0  # Fallback to zero std if invalid

    # Calculate bounds based on fitting space
    if use_log:
        lower_bound = J_pred * np.exp(-z * residual_std)
        upper_bound = J_pred * np.exp(+z * residual_std)
    else:
        lower_bound = J_pred - z * residual_std
        upper_bound = J_pred + z * residual_std

    # Safety guards: non-negative bounds + minimum band width
    lower_bound = np.maximum(lower_bound, EPS)
    min_band_width = np.maximum(np.abs(J_pred) * MIN_BAND_WIDTH_FRAC, EPS)
    band_width = upper_bound - lower_bound
    
    # Expand narrow bands to minimum width (centered at J_pred)
    if np.any(band_width < min_band_width):
        mask = band_width < min_band_width
        half_min_width = 0.5 * min_band_width[mask]
        lower_bound[mask] = np.maximum(J_pred[mask] - half_min_width, EPS)
        upper_bound[mask] = J_pred[mask] + half_min_width

    return lower_bound, upper_bound, residual_std

# ================== 5) Utility Functions ==================
def clean_data_series(t, J, trim_tail_frac=TRIM_TAIL_FRAC):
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

def extract_group_id(filename: str):
    """Extract group ID from filename (matches pattern '数据{数字}.csv')"""
    match = re.search(r'数据(\d+)\.csv$', filename, flags=re.IGNORECASE)
    return int(match.group(1)) if match else None

def add_metrics_legend(ax, observed_line, model_line, nrmse_val, mape_val, band_color=None, ci_label="95% CI"):
    """
    Add legend with NRMSE/MAPE metrics and prediction band indicator (top-right corner, no frame):
    - Observed data (scatter)
    - Model fit (line)
    - 95% CI (shaded band proxy)
    - NRMSE/MAPE values (text)
    """
    metrics_text = f"NRMSE = {nrmse_val:.3f}\nMAPE = {mape_val:.3f}"
    # Dummy line for metrics text (avoids legend alignment issues)
    dummy_text_line = Line2D([0], [0], color='none')

    handles = [observed_line, model_line]
    labels = ["Observed", "Model"]

    # Add prediction band proxy to legend if color is provided
    if band_color is not None:
        ci_patch = mpatches.Patch(
            facecolor=band_color, edgecolor='none', 
            alpha=0.35, label=ci_label
        )
        handles.append(ci_patch)
        labels.append(ci_label)

    # Add metrics text to legend
    handles.append(dummy_text_line)
    labels.append(metrics_text)

    legend = ax.legend(handles=handles, labels=labels, loc='upper right', frameon=False)
    return legend

# ================== 6) Main Workflow (5-Segment Fitting) ==================
def run_batch_analysis(folder_path,
                       split_ratio=split_ratio,
                       use_local_J0=use_local_J0_for_segments,
                       show_plots=show_interactive_plots):
    """
    Batch process all HA CSV files with 5-segment fitting (v5 enhanced):
    1. Filter files (exclude specified groups if enabled)
    2. Read/normalize/clean data
    3. Fit whole-segment and 5-segment models (EARLY1/EARLY2/EARLY3/MIDDLE/LATE)
    4. Calculate fitting metrics (R², MSE, RMSE, NRMSE, MAPE)
       - CSV export: Whole/Early (combined EARLY1-3)/Middle/Late (backward compatible)
       - Per-segment metrics for plots: All 5 segments
    5. Compute residual-based 95% prediction bands for each segment
    6. Save per-group fitting plots (whole + 5 segments) as PDF
    7. Export metrics to CSV (maintains original 4-category structure)
    8. Generate NRMSE/MAPE boxplots and violin plots (4 categories)
    """
    # Validate required paths
    if not folder_path or not os.path.isdir(folder_path):
        print(f"[Fatal Error] Invalid data directory: {folder_path}")
        return
    if not fig_out_dir:
        print("[Warning] fig_out_dir not set - per-group plots will not be saved")
    if not metrics_csv_path:
        print("[Warning] csv_out_dir or metrics_csv_filename not set - metrics CSV will not be saved")

    # Step 1: Filter files (exclude specified groups if enabled)
    file_list = []
    for filename in os.listdir(folder_path):
        if not filename.lower().endswith('.csv'):
            continue
        group_id = extract_group_id(filename)
        # Skip if group is in exclusion list
        if group_id is not None and group_id in exclude_ids:
            print(f"[Skipped] {filename}: Group ID {group_id} is in exclusion list")
            continue
        file_list.append(filename)
    
    file_list.sort()  # Process files in alphabetical order
    file_paths = [os.path.join(folder_path, fname) for fname in file_list]

    if not file_list:
        print("No valid files to process (all excluded or non-CSV)")
        return

    # Step 2: Initialize storage for results
    results_rows = []
    # Store metrics for statistical plots (Whole/Early/Middle/Late - 4 categories)
    nrmse_whole, nrmse_early, nrmse_middle, nrmse_late = [], [], [], []
    mape_whole, mape_early, mape_middle, mape_late = [], [], [], []

    # Step 3: Process each file
    for idx, file_path in enumerate(file_paths, 1):
        filename = os.path.basename(file_path)
        group_id = extract_group_id(filename)
        current_group_tag = group_id if group_id is not None else idx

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
        t_whole, flux_whole = clean_data_series(t_raw, flux_raw, trim_tail_frac=TRIM_TAIL_FRAC)
        if len(t_whole) < 5:
            print(f"[Skipped] {filename}: Insufficient valid data points (has {len(t_whole)}, needs ≥5)")
            continue

        print(f"[Processing] {filename} | Group: {current_group_tag} | Raw points: {len(t_raw)} | Cleaned points: {len(t_whole)}")
        J0_whole = flux_whole[0]  # Initial flux for whole-segment fitting

        # ——Whole-segment Fitting——
        whole_params, _ = fit_stage1_ga(t_whole, flux_whole, J0_whole, seed=RANDOM_SEED, exp_floor=-50.0)
        flux_pred_whole = stage1_model(whole_params, t_whole, J0_whole, exp_floor=-50.0)

        # ——Whole-segment Metrics (for CSV + plots)——
        mse_whole = calculate_mse(flux_whole, flux_pred_whole)
        rmse_whole = calculate_rmse(flux_whole, flux_pred_whole)
        nrmse_whole_val = calculate_nrmse(flux_whole, flux_pred_whole, mode=NRMSE_MODE)
        mape_whole_val = calculate_mape(flux_whole, flux_pred_whole)
        r2_whole = r2_score(flux_whole, flux_pred_whole)

        # Store metrics for statistical plots (4 categories)
        nrmse_whole.append(nrmse_whole_val)
        mape_whole.append(mape_whole_val)

        # ——Whole-segment Mechanism Contribution Ratios (η1~η4)——
        whole_mechanism_rates = mechanism_rates(whole_params, t_whole, J0_whole)
        whole_eta = shares_by_integral(t_whole, whole_mechanism_rates)

        # ——Whole-segment 95% Prediction Bands——
        band_lower_whole, band_upper_whole, residual_std_whole = get_prediction_bands(
            flux_pred_whole, flux_whole, flux_pred_whole, USE_LOG_FIT, z=PRED_Z
        )

        # ——Save Whole-segment Fitting Plot——
        if fig_out_dir:
            fig, ax = plt.subplots(figsize=(6.2, 4.2))
            # Plot observed data and model fit
            observed_line = ax.plot(t_whole, flux_whole, 'o', markersize=2.8, label="Observed")[0]
            model_line = ax.plot(t_whole, flux_pred_whole, '-', linewidth=1.8, label="Model")[0]
            # Plot prediction band (same color as model line)
            band_color = model_line.get_color()
            ax.fill_between(
                t_whole, band_lower_whole, band_upper_whole,
                alpha=PRED_INT_ALPHA, facecolor=band_color, edgecolor='none'
            )
            # Format plot
            ax.set_xlabel("Time (s)")
            ax.set_ylabel("Flux")
            ax.set_title(f"HA - Whole-segment Fit - Group {current_group_tag:03d}")
            ax.grid(True, alpha=0.3)
            # Add legend with NRMSE/MAPE and prediction band
            add_metrics_legend(ax, observed_line, model_line, nrmse_whole_val, mape_whole_val, band_color=band_color)
            fig.tight_layout()
            plot_save_path = os.path.join(fig_out_dir, f"HA_group_{current_group_tag:03d}_whole.pdf")
            fig.savefig(plot_save_path, dpi=300)
            if show_plots:
                plt.show()
            plt.close(fig)
            print(f"  - Whole-segment plot saved: {os.path.basename(plot_save_path)}")

        # ================== 5-Segment Division (Core Update) ==================
        n_total = len(t_whole)
        # Base split indices (first 25% and 65% of total data)
        first_25pct_idx = int(n_total * split_ratio[0])  # End of first 25% (to split into 3 sub-segments)
        first_65pct_idx = int(n_total * split_ratio[1])  # End of first 65% (end of middle segment)

        # Index robustness (avoid out-of-bounds and ensure valid segment lengths)
        first_25pct_idx = max(min(first_25pct_idx, n_total - 1), 3)  # At least 3 points for 3 sub-segments
        first_65pct_idx = max(min(first_65pct_idx, n_total - 1), first_25pct_idx + 5)  # Middle segment ≥5 points

        # Split first 25% into 3 equal sub-segments (EARLY1/EARLY2/EARLY3)
        early_segment_length = first_25pct_idx
        early1_end = max(1, int(round(early_segment_length / 3)))  # End of EARLY1
        early2_end = max(early1_end + 1, int(round(early_segment_length * 2 / 3)))  # End of EARLY2
        early3_end = first_25pct_idx  # End of EARLY3 (start of middle segment)

        # Define 5 segments
        segments = {
            "EARLY1": (t_whole[:early1_end],         flux_whole[:early1_end]),
            "EARLY2": (t_whole[early1_end:early2_end],   flux_whole[early1_end:early2_end]),
            "EARLY3": (t_whole[early2_end:early3_end],   flux_whole[early2_end:early3_end]),
            "MIDDLE": (t_whole[early3_end:first_65pct_idx], flux_whole[early3_end:first_65pct_idx]),
            "LATE":   (t_whole[first_65pct_idx:],     flux_whole[first_65pct_idx:])
        }

        # ——Calculate Metrics for 4-Category CSV/Statistical Plots (Backward Compatibility)——
        # 1. Early category: Combined EARLY1+EARLY2+EARLY3 (first 25%)
        early_combined_t = t_whole[:first_25pct_idx]
        early_combined_flux = flux_whole[:first_25pct_idx]
        if len(early_combined_t) >= 5:
            t_early_rel = early_combined_t - early_combined_t[0]
            J0_early = early_combined_flux[0] if use_local_J0 else J0_whole
            early_params, _ = fit_segment_ga_with_reg(
                t_early_rel, early_combined_flux, J0_early, whole_params,
                lam=SEG_LAMBDA, seed=RANDOM_SEED, exp_floor=-50.0
            )
            flux_pred_early = stage1_model(early_params, t_early_rel, J0_early, exp_floor=-50.0)
            r2_early = r2_score(early_combined_flux, flux_pred_early)
            mse_early = calculate_mse(early_combined_flux, flux_pred_early)
            nrmse_early_val = calculate_nrmse(early_combined_flux, flux_pred_early, mode=NRMSE_MODE)
            mape_early_val = calculate_mape(early_combined_flux, flux_pred_early)
        else:
            r2_early = mse_early = nrmse_early_val = mape_early_val = np.nan

        # 2. Middle category (25%-65%) and Late category (65%+)
        def calculate_segment_basic_metrics(t_seg_raw, flux_seg_raw):
            """Helper to calculate basic metrics for Middle/Late categories (4-category structure)"""
            t_seg, flux_seg = clean_data_series(t_seg_raw, flux_seg_raw, trim_tail_frac=0.0)
            if len(t_seg) < 5:
                return np.nan, np.nan, np.nan, np.nan
            t_rel = t_seg - t_seg[0]
            J0_seg = flux_seg[0] if use_local_J0 else J0_whole
            seg_params, _ = fit_segment_ga_with_reg(
                t_rel, flux_seg, J0_seg, whole_params,
                lam=SEG_LAMBDA, seed=RANDOM_SEED, exp_floor=-50.0
            )
            flux_pred_seg = stage1_model(seg_params, t_rel, J0_seg, exp_floor=-50.0)
            return (
                r2_score(flux_seg, flux_pred_seg),
                calculate_mse(flux_seg, flux_pred_seg),
                calculate_nrmse(flux_seg, flux_pred_seg, mode=NRMSE_MODE),
                calculate_mape(flux_seg, flux_pred_seg)
            )

        r2_middle, mse_middle, nrmse_middle_val, mape_middle_val = calculate_segment_basic_metrics(
            t_whole[first_25pct_idx:first_65pct_idx], flux_whole[first_25pct_idx:first_65pct_idx]
        )
        r2_late, mse_late, nrmse_late_val, mape_late_val = calculate_segment_basic_metrics(
            t_whole[first_65pct_idx:], flux_whole[first_65pct_idx:]
        )

        # Store metrics for statistical plots (4 categories)
        nrmse_early.append(nrmse_early_val)
        nrmse_middle.append(nrmse_middle_val)
        nrmse_late.append(nrmse_late_val)
        mape_early.append(mape_early_val)
        mape_middle.append(mape_middle_val)
        mape_late.append(mape_late_val)

        # ——Fit & Plot 5 Segments (Each with Independent Fitting + Prediction Bands)——
        # Title mapping for 5 segments (consistent with file naming)
        segment_title_map = {
            "EARLY1": "HA - Early-1 Segment",
            "EARLY2": "HA - Early-2 Segment",
            "EARLY3": "HA - Early-3 Segment",
            "MIDDLE": "HA - Middle Segment",
            "LATE": "HA - Late Segment"
        }

        for seg_name, (t_seg_raw, flux_seg_raw) in segments.items():
            # Clean segment data (no tail trimming for segments)
            t_seg, flux_seg = clean_data_series(t_seg_raw, flux_seg_raw, trim_tail_frac=0.0)
            if len(t_seg) < 5:
                print(f"[Warning] Group {current_group_tag} - {seg_name} segment: Insufficient points ({len(t_seg)}), skipping plot")
                continue

            # Relative time (start from 0 for segment)
            t_seg_rel = t_seg - t_seg[0]
            # Initial flux for segment (local J0 or whole-segment J0)
            J0_seg = flux_seg[0] if use_local_J0 else J0_whole

            # Segment refitting (with regularization)
            seg_params, _ = fit_segment_ga_with_reg(
                t_seg_rel, flux_seg, J0_seg, whole_params,
                lam=SEG_LAMBDA, seed=RANDOM_SEED, exp_floor=-50.0
            )
            flux_pred_seg = stage1_model(seg_params, t_seg_rel, J0_seg, exp_floor=-50.0)

            # Calculate segment-specific metrics (for plot legend)
            nrmse_seg = calculate_nrmse(flux_seg, flux_pred_seg, mode=NRMSE_MODE)
            mape_seg = calculate_mape(flux_seg, flux_pred_seg)

            # Segment-specific 95% prediction bands
            band_lower_seg, band_upper_seg, residual_std_seg = get_prediction_bands(
                flux_pred_seg, flux_seg, flux_pred_seg, USE_LOG_FIT, z=PRED_Z
            )

            # ——Save 5-Segment Fitting Plot——
            if fig_out_dir:
                fig, ax = plt.subplots(figsize=(6.2, 4.2))
                # Plot observed data and model fit
                observed_line = ax.plot(t_seg, flux_seg, 'o', markersize=2.8, label="Observed")[0]
                model_line = ax.plot(t_seg, flux_pred_seg, '-', linewidth=1.8, label="Model")[0]
                # Plot prediction band
                band_color = model_line.get_color()
                ax.fill_between(
                    t_seg, band_lower_seg, band_upper_seg,
                    alpha=PRED_INT_ALPHA, facecolor=band_color, edgecolor='none'
                )
                # Format plot
                ax.set_xlabel("Time (s)")
                ax.set_ylabel("Flux")
                ax.set_title(f"{segment_title_map[seg_name]} Fit - Group {current_group_tag:03d}")
                ax.grid(True, alpha=0.3)
                # Add legend with NRMSE/MAPE and prediction band
                add_metrics_legend(ax, observed_line, model_line, nrmse_seg, mape_seg, band_color=band_color)
                fig.tight_layout()
                plot_save_path = os.path.join(fig_out_dir, f"HA_group_{current_group_tag:03d}_{seg_name.lower()}.pdf")
                fig.savefig(plot_save_path, dpi=300)
                if show_plots:
                    plt.show()
                plt.close(fig)
                print(f"  - {seg_name} segment plot saved: {os.path.basename(plot_save_path)}")

        # ——Compile Results for CSV (Maintains 4-Category Structure)——
        result_row = {
            "filename": filename,
            "group_id": current_group_tag,
            # Whole-segment parameters
            "Ks_whole": whole_params[0],
            "Kc_whole": whole_params[1],
            "Kb_whole": whole_params[2],
            "Ki_whole": whole_params[3],
            "a_whole": whole_params[4],
            "b_whole": whole_params[5],
            # Whole-segment metrics
            "R2_whole": r2_whole,
            "MSE_whole": mse_whole,
            "RMSE_whole": rmse_whole,
            "NRMSE_whole": nrmse_whole_val,
            "MAPE_whole": mape_whole_val,
            "residual_std_whole": residual_std_whole,
            # 4-Category segment metrics (backward compatible)
            "R2_early": r2_early,          # Early = EARLY1+EARLY2+EARLY3
            "MSE_early": mse_early,
            "RMSE_early": calculate_rmse(early_combined_flux, flux_pred_early) if len(early_combined_t) >=5 else np.nan,
            "NRMSE_early": nrmse_early_val,
            "MAPE_early": mape_early_val,
            "R2_middle": r2_middle,        # Middle = 25%-65%
            "MSE_middle": mse_middle,
            "RMSE_middle": calculate_rmse(t_whole[first_25pct_idx:first_65pct_idx], 
                                         stage1_model(seg_params, t_seg_rel, J0_seg, exp_floor=-50.0)) if len(t_seg)>=5 else np.nan,
            "NRMSE_middle": nrmse_middle_val,
            "MAPE_middle": mape_middle_val,
            "R2_late": r2_late,            # Late = 65%+
            "MSE_late": mse_late,
            "RMSE_late": calculate_rmse(t_whole[first_65pct_idx:], 
                                       stage1_model(seg_params, t_seg_rel, J0_seg, exp_floor=-50.0)) if len(t_seg)>=5 else np.nan,
            "NRMSE_late": nrmse_late_val,
            "MAPE_late": mape_late_val,
            # Whole-segment mechanism contributions
            "eta1_standard_blocking": whole_eta[0],
            "eta2_complete_blocking": whole_eta[1],
            "eta3_intermediate_blocking": whole_eta[2],
            "eta4_cake_filtration": whole_eta[3],
            # Data metadata
            "encoding_used": used_encoding,
            "raw_data_points": len(t_raw),
            "cleaned_data_points": len(t_whole),
            "first_25pct_points": len(early_combined_t),
            "middle_points": len(t_whole[first_25pct_idx:first_65pct_idx]),
            "late_points": len(t_whole[first_65pct_idx:])
        }
        results_rows.append(result_row)

    # Step 4: Export Metrics to CSV (4-Category Structure)
    if metrics_csv_path and results_rows:
        results_df = pd.DataFrame(results_rows).sort_values("group_id")
        results_df.to_csv(metrics_csv_path, index=False, encoding="utf-8-sig")
        print(f"\n✅ Metrics CSV saved: {metrics_csv_path}")
    elif metrics_csv_path and not results_rows:
        print("\n❌ No valid results to save to CSV")

    # Step 5: Generate NRMSE/MAPE Boxplots & Violin Plots (4 Categories)
    if not fig_out_dir or len(results_rows) == 0:
        print("\n⚠️  Statistical plots skipped (no output directory or valid results)")
        return

    print(f"\n=== Generating Statistical Plots (4 Categories) ===")
    plot_labels = ["Whole", "Early", "Middle", "Late"]

    # ——NRMSE Boxplot——
    nrmse_data = [
        pd.Series(nrmse_whole, name="Whole").replace([np.inf, -np.inf], np.nan).dropna(),
        pd.Series(nrmse_early, name="Early").replace([np.inf, -np.inf], np.nan).dropna(),
        pd.Series(nrmse_middle, name="Middle").replace([np.inf, -np.inf], np.nan).dropna(),
        pd.Series(nrmse_late, name="Late").replace([np.inf, -np.inf], np.nan).dropna(),
    ]
    fig, ax = plt.subplots(figsize=(6, 4.5))
    ax.boxplot(nrmse_data, labels=plot_labels, notch=False)
    ax.set_ylabel("NRMSE")
    ax.set_title("NRMSE Distribution Across Segments — HA (4-Category)")
    ax.grid(True, axis="y", alpha=0.3)
    fig.tight_layout()
    boxplot_save_path = os.path.join(fig_out_dir, "HA_NRMSE_boxplot_4category.pdf")
    fig.savefig(boxplot_save_path, dpi=300)
    plt.close(fig)
    print(f"  - NRMSE boxplot saved: {os.path.basename(boxplot_save_path)}")

    # ——NRMSE Violin Plot——
    fig, ax = plt.subplots(figsize=(6, 4.5))
    ax.violinplot(nrmse_data, showmeans=True, showmedians=True)
    ax.set_xticks(range(1, 5))
    ax.set_xticklabels(plot_labels)
    ax.set_ylabel("NRMSE")
    ax.set_title("NRMSE Distribution Across Segments (Violin Plot) — HA (4-Category)")
    ax.grid(True, axis="y", alpha=0.3)
    fig.tight_layout()
    violin_save_path = os.path.join(fig_out_dir, "HA_NRMSE_violinplot_4category.pdf")
    fig.savefig(violin_save_path, dpi=300)
    plt.close(fig)
    print(f"  - NRMSE violin plot saved: {os.path.basename(violin_save_path)}")

    # ——MAPE Boxplot——
    mape_data = [
        pd.Series(mape_whole, name="Whole").replace([np.inf, -np.inf], np.nan).dropna(),
        pd.Series(mape_early, name="Early").replace([np.inf, -np.inf], np.nan).dropna(),
        pd.Series(mape_middle, name="Middle").replace([np.inf, -np.inf], np.nan).dropna(),
        pd.Series(mape_late, name="Late").replace([np.inf, -np.inf], np.nan).dropna(),
    ]
    fig, ax = plt.subplots(figsize=(6, 4.5))
    ax.boxplot(mape_data, labels=plot_labels, notch=False)
    ax.set_ylabel("MAPE")
    ax.set_title("MAPE Distribution Across Segments — HA (4-Category)")
    ax.grid(True, axis="y", alpha=0.3)
    fig.tight_layout()
    boxplot_save_path = os.path.join(fig_out_dir, "HA_MAPE_boxplot_4category.pdf")
    fig.savefig(boxplot_save_path, dpi=300)
    plt.close(fig)
    print(f"  - MAPE boxplot saved: {os.path.basename(boxplot_save_path)}")

    # ——MAPE Violin Plot——
    fig, ax = plt.subplots(figsize=(6, 4.5))
    ax.violinplot(mape_data, showmeans=True, showmedians=True)
    ax.set_xticks(range(1, 5))
    ax.set_xticklabels(plot_labels)
    ax.set_ylabel("MAPE")
    ax.set_title("MAPE Distribution Across Segments (Violin Plot) — HA (4-Category)")
    ax.grid(True, axis="y", alpha=0.3)
    fig.tight_layout()
    violin_save_path = os.path.join(fig_out_dir, "HA_MAPE_violinplot_4category.pdf")
    fig.savefig(violin_save_path, dpi=300)
    plt.close(fig)
    print(f"  - MAPE violin plot saved: {os.path.basename(violin_save_path)}")

    print(f"\n✅ All statistical plots saved to: {fig_out_dir}")
    print("\n=== Batch Processing Completed (5-Segment Fitting) ===")

# ================== Program Entry ==================
if __name__ == "__main__":
    np.random.seed(RANDOM_SEED)
    run_batch_analysis(
        folder_path=folder_path,
        split_ratio=split_ratio,
        use_local_J0=use_local_J0_for_segments,
        show_plots=show_interactive_plots
    )