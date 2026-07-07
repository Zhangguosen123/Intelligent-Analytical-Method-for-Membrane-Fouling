# -*- coding: utf-8 -*-
"""
Membrane Fouling Model v6.1 (HA vs Hermia Comparison; Robust Numeric Coercion)
- Fix ValueError caused by non-numeric values (e.g., '#VALUE!'): Use pd.to_numeric(errors="coerce") + data cleaning
- Robust data preprocessing: Sorting, NaN/Inf removal, t≥0 check, J0>0 validation
"""

import os
import re
import numpy as np
import pandas as pd
import matplotlib as mpl
mpl.rcParams['pdf.fonttype'] = 42  # Editable font in Illustrator
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit

# ================== Global Configuration (Set by User) ==================
# Data directory (relative/absolute path)
folder_path = r""  # e.g., r"./data/BSA/model_data1" or r"C:\path\to\BSA_data"

# Figure output directory (PDF, 300 dpi)
fig_out_dir = r""  # e.g., r"./figures/BSA_Hermia_comparison"
if fig_out_dir:
    os.makedirs(fig_out_dir, exist_ok=True)

# CSV metrics output directory
csv_out_dir = r""  # e.g., r"./results/BSA_model"
metrics_csv_path = os.path.join(csv_out_dir, "HA_Hermia_vs_Unified_metrics.csv") if csv_out_dir else r"HA_Hermia_vs_Unified_metrics.csv"
if csv_out_dir:
    os.makedirs(csv_out_dir, exist_ok=True)

# Group IDs to exclude (optional, leave empty if none)
exclude_ids = set()  # e.g., {3, 7} to exclude group 3 and 7

# Genetic Algorithm (GA) Hyperparameters
GA_POP = 80          # Population size
GA_GEN = 150         # Number of generations
GA_MUT = 0.10        # Mutation rate
GA_ELITE = 2         # Elite individuals retained per generation
RANDOM_SEED = 42     # Random seed for reproducibility

# Parameter Bounds for Unified Model (Ks, Kc, Kb, Ki, a, b)
BOUNDS = [(0, 1)] * 4 + [(0.05, 1)] * 2
EPS = 1e-12          # Numerical safety threshold (avoid division by zero/underflow)

# ================== Data Reading & Column Normalization ==================
def read_csv_robust(path):
    """
    Robust CSV reading with multiple encoding attempts.
    Attempts encodings: utf-8-sig, utf-8, gbk, latin1
    """
    encodings = ("utf-8-sig", "utf-8", "gbk", "latin1")
    for enc in encodings:
        try:
            df = pd.read_csv(path, encoding=enc)
            return df, enc
        except Exception:
            continue
    raise RuntimeError(f"Failed to read file (all encodings failed): {path}")

def normalize_cols_to_standard(df):
    """
    Normalize time/flux column names to standard labels ("time_s", "flux")
    Supports multiple common column name formats (Chinese/English, with/without spaces/brackets)
    """
    def normalize_key(column_name):
        """Normalize column name for matching"""
        c = str(column_name).replace("\ufeff", "").strip()  # Remove BOM
        c = c.replace("（", "(").replace("）", ")")          # Replace Chinese brackets
        c = c.replace(" ", "").lower()                      # Remove spaces + lowercase
        return c

    column_mapping = {}
    for col in df.columns:
        norm_col = normalize_key(col)
        # Match time columns
        if norm_col in {"时间s", "时间(s)", "times", "time(s)", "time", "t", "时间"}:
            column_mapping[col] = "time_s"
        # Match flux columns
        elif norm_col in {"实际通量", "通量", "flux", "j"}:
            column_mapping[col] = "flux"
    
    return df.rename(columns=column_mapping)

def get_group_id(filename: str):
    """Extract group ID from filename (matches pattern '数据{数字}.csv')"""
    match = re.search(r'数据(\d+)\.csv$', filename, flags=re.IGNORECASE)
    return int(match.group(1)) if match else None

# ================== Data Cleaning ==================
def coerce_and_clean(df):
    """
    Coerce time/flux to numeric type, clean data, and validate:
    1. Convert to numeric (force non-numeric values to NaN)
    2. Remove NaN/Inf values
    3. Keep only non-negative time points
    4. Sort by time in ascending order
    """
    # Check required columns
    required_cols = {"time_s", "flux"}
    if not required_cols.issubset(df.columns):
        return None, None

    # Coerce to numeric (non-numeric values → NaN)
    t = pd.to_numeric(df["time_s"], errors="coerce").to_numpy()
    flux = pd.to_numeric(df["flux"], errors="coerce").to_numpy()

    # Filter finite values
    valid_mask = np.isfinite(t) & np.isfinite(flux)
    t, flux = t[valid_mask], flux[valid_mask]
    if t.size < 2:  # Need at least 2 points for fitting
        return None, None

    # Keep only non-negative time
    non_neg_mask = t >= 0
    t, flux = t[non_neg_mask], flux[non_neg_mask]
    if t.size < 2:
        return None, None

    # Sort by time (ascending)
    sorted_idx = np.argsort(t)
    t, flux = t[sorted_idx], flux[sorted_idx]

    return t, flux

# ================== Unified Four-Mechanism Model ==================
def stage1_unified_model(params, t, J0):
    """
    Unified four-mechanism membrane fouling model (HA model):
    Formula:
        c1 = 10*Ks*J0/2, c2 = 10*Kb, c3 = 10*Ki*J0, c4 = 20*Kc*J0²
        J = J0 * (1+c1 t)^(-2a) * exp(-b c2 t) * (1+c3 t)^(-(1-b)) * (1+c4 t)^(-(1-a)/2)
    
    Parameters:
        params: Tuple (Ks, Kc, Kb, Ki, a, b)
        t: Time array (s)
        J0: Initial flux (t=0)
    Returns:
        J_pred: Predicted flux array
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
    term2 = np.exp(-b * c2 * t)
    term3 = base3 ** (-(1.0 - b))
    term4 = base4 ** (-(1.0 - a) / 2.0)

    # Predicted flux (ensure non-negative)
    J_pred = J0 * term1 * term2 * term3 * term4
    return np.maximum(J_pred, EPS)

def huber_loss(residual, delta=0.002):
    """Huber loss for robust optimization (less sensitive to outliers)"""
    abs_residual = np.abs(residual)
    # Quadratic loss for small residuals, linear loss for large residuals
    return np.where(abs_residual <= delta, 0.5 * (abs_residual ** 2), delta * (abs_residual - 0.5 * delta))

def objective_function(params, t, flux_obs, J0):
    """Objective function for GA optimization (minimize Huber loss in log space)"""
    flux_pred = stage1_unified_model(params, t, J0)
    # Filter valid (finite) predictions and observations
    valid_mask = np.isfinite(flux_obs) & np.isfinite(flux_pred)
    if valid_mask.sum() < 5:  # Need at least 5 valid points for stable fitting
        return 1e9  # Penalty for insufficient valid data

    # Log space residual (reduces impact of flux magnitude differences)
    flux_obs_valid = np.maximum(flux_obs[valid_mask], EPS)
    flux_pred_valid = np.maximum(flux_pred[valid_mask], EPS)
    residual = np.log(flux_obs_valid) - np.log(flux_pred_valid)

    return np.mean(huber_loss(residual))

def genetic_algorithm(objective_fn, bounds, pop_size=GA_POP, generations=GA_GEN,
                      mut_rate=GA_MUT, elite_size=GA_ELITE, seed=RANDOM_SEED, obj_args=()):
    """
    Real-coded Genetic Algorithm for parameter optimization
    Args:
        objective_fn: Objective function to minimize
        bounds: Parameter bounds [(lo1, hi1), (lo2, hi2), ...]
        pop_size: Number of individuals per generation
        generations: Number of evolution generations
        mut_rate: Mutation rate (0-1)
        elite_size: Number of elite individuals to retain
        seed: Random seed for reproducibility
        obj_args: Additional arguments for objective function
    Returns:
        best_params: Optimal parameters (minimum objective value)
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
            return float(objective_fn(individual, *obj_args))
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
                    mutation_step = rng.normal(0, 0.1 * (hi - lo))  # Mutation step size
                    offspring[i] = np.clip(offspring[i] + mutation_step, lo, hi)

            new_population = np.vstack([new_population, offspring])

        # Replace old population with new generation
        population = new_population

    # Return best individual (minimum fitness)
    final_fitness = np.array([calculate_fitness(ind) for ind in population])
    best_params = population[np.argmin(final_fitness)]
    return best_params

def fit_unified_model(t, flux_obs, J0):
    """Fit unified four-mechanism model using Genetic Algorithm"""
    return genetic_algorithm(objective_function, BOUNDS, obj_args=(t, flux_obs, J0))

# ================== Hermia Classic Models ==================
def hermia_complete_blocking(t, k, J0):
    """Hermia Complete Blocking Model: J = J0 * exp(-k*t)"""
    return J0 * np.exp(-k * t)

def hermia_standard_blocking(t, k, J0):
    """Hermia Standard Blocking Model: J = 1 / (1/J0 + k*t)"""
    return 1.0 / (1.0 / J0 + k * t)

def hermia_intermediate_blocking(t, k, J0):
    """Hermia Intermediate Blocking Model: J = 1 / ((1/sqrt(J0)) + k*t)^2"""
    return 1.0 / ((1.0 / np.sqrt(J0)) + k * t) ** 2

def hermia_cake_filtering(t, k, J0):
    """Hermia Cake Filtering Model: J = 1 / sqrt((1/J0²) + 2*k*t)"""
    return 1.0 / np.sqrt((1.0 / J0**2) + 2 * k * t)

def fit_hermia_models(t, flux_obs, J0):
    """
    Fit all four Hermia classic models and calculate metrics
    Returns:
        dict: Keys = model names, Values = {"NRMSE": float, "MAPE": float, "J_pred": array}
    """
    # Dictionary of Hermia models (name: function)
    hermia_models = {
        "CompleteBlocking": hermia_complete_blocking,
        "StandardBlocking": hermia_standard_blocking,
        "IntermediateBlocking": hermia_intermediate_blocking,
        "CakeFiltering": hermia_cake_filtering
    }
    results = {}

    for model_name, model_func in hermia_models.items():
        try:
            # Fit model (initial guess k=1e-4)
            popt, _ = curve_fit(
                f=lambda time, k: model_func(time, k, J0),
                xdata=t,
                ydata=flux_obs,
                p0=[1e-4],
                maxfev=10000  # Increase max function evaluations for stability
            )
            # Predict flux using fitted parameters
            flux_pred = model_func(t, popt[0], J0)
            # Calculate error metrics
            results[model_name] = {
                "NRMSE": normalized_rmse(flux_obs, flux_pred),
                "MAPE": mean_absolute_percentage_error(flux_obs, flux_pred),
                "J_pred": flux_pred
            }
        except Exception:
            # Handle fitting failures (return NaN metrics and all-NaN predictions)
            results[model_name] = {
                "NRMSE": np.nan,
                "MAPE": np.nan,
                "J_pred": np.full_like(t, np.nan)
            }
    
    return results

# ================== Error Metrics ==================
def root_mean_squared_error(y_true, y_pred):
    """Calculate Root Mean Squared Error (RMSE)"""
    valid_mask = np.isfinite(y_true) & np.isfinite(y_pred)
    if valid_mask.sum() == 0:
        return np.nan
    squared_error = (y_true[valid_mask] - y_pred[valid_mask]) ** 2
    return float(np.sqrt(np.mean(squared_error)))

def normalized_rmse(y_true, y_pred):
    """Calculate Normalized RMSE (NRMSE) using range normalization (suitable for cross-group comparison)"""
    rmse_val = root_mean_squared_error(y_true, y_pred)
    if not np.isfinite(rmse_val):
        return np.nan
    # Denominator: range of true values (max - min)
    valid_true = y_true[np.isfinite(y_true)]
    if valid_true.size == 0:
        return np.nan
    value_range = float(np.nanmax(valid_true) - np.nanmin(valid_true))
    value_range = max(value_range, 1e-12)  # Avoid division by zero
    return float(rmse_val / value_range)

def mean_absolute_percentage_error(y_true, y_pred):
    """Calculate Mean Absolute Percentage Error (MAPE) with floor protection (avoid division by small values)"""
    valid_mask = np.isfinite(y_true) & np.isfinite(y_pred)
    if valid_mask.sum() == 0:
        return np.nan
    y_true_valid = y_true[valid_mask]
    y_pred_valid = y_pred[valid_mask]
    
    # Floor for denominator (prevent division by near-zero values)
    median_abs_true = float(np.nanmedian(np.abs(y_true_valid)))
    floor = max(1e-8, 0.05 * median_abs_true)  # 5% of median absolute value or 1e-8 (whichever is larger)
    
    absolute_percentage_error = np.abs(y_true_valid - y_pred_valid) / np.maximum(np.abs(y_true_valid), floor)
    return float(np.mean(absolute_percentage_error))

# ================== Main Workflow ==================
def run_batch_analysis(folder_path):
    """
    Batch process all CSV files in the folder:
    1. Read and clean data
    2. Fit unified model and Hermia models
    3. Generate comparison plots
    4. Save metrics to CSV
    """
    metrics_rows = []

    # Get sorted list of CSV files
    try:
        file_list = [f for f in os.listdir(folder_path) if f.lower().endswith('.csv')]
        file_list.sort()  # Process files in alphabetical order
    except Exception as e:
        print(f"[Fatal Error] Failed to list files in directory: {folder_path}, Error: {e}")
        return

    for idx, filename in enumerate(file_list, 1):
        # Extract group ID and skip excluded groups
        group_id = get_group_id(filename)
        if group_id and group_id in exclude_ids:
            print(f"[Skipped] {filename}: Group ID {group_id} is in exclude list")
            continue

        # Full path to current file
        file_path = os.path.join(folder_path, filename)
        
        # Read and normalize columns
        try:
            df, encoding = read_csv_robust(file_path)
            df = normalize_cols_to_standard(df)
        except Exception as e:
            print(f"[Skipped] {filename}: Failed to read/normalize data, Error: {e}")
            continue

        # Check if required columns exist after normalization
        if not {"time_s", "flux"}.issubset(df.columns):
            print(f"[Skipped] {filename}: Missing required columns (time/flux) after normalization")
            continue

        # Clean data (coerce to numeric + filter invalid points)
        t, flux = coerce_and_clean(df)
        if t is None or t.size < 5:
            print(f"[Skipped] {filename}: Insufficient valid data points (required ≥5, got {t.size if t is not None else 0})")
            continue

        # Validate initial flux (J0 = flux at t=0)
        J0 = flux[0]
        if not np.isfinite(J0) or J0 <= 0:
            print(f"[Skipped] {filename}: Invalid initial flux J0 = {J0} (must be positive finite)")
            continue

        print(f"[Processing] {filename} | Group ID: {group_id if group_id else idx} | Valid points: {t.size} | J0: {J0:.3f}")

        # Fit unified four-mechanism model
        unified_params = fit_unified_model(t, flux, J0)
        flux_pred_unified = stage1_unified_model(unified_params, t, J0)
        unified_metrics = {
            "NRMSE": normalized_rmse(flux, flux_pred_unified),
            "MAPE": mean_absolute_percentage_error(flux, flux_pred_unified)
        }

        # Fit Hermia classic models
        hermia_results = fit_hermia_models(t, flux, J0)

        # -------------------------- Generate Comparison Plot --------------------------
        plot_group_id = group_id if group_id else idx
        plt.figure(figsize=(6.5, 4.5))

        # Plot observed data
        plt.scatter(t, flux, s=8, c="gray", alpha=0.7, label="Observed")

        # Plot unified model (solid line)
        plt.plot(
            t, flux_pred_unified,
            color="#E69F00", lw=2,
            label=f"Unified Model (NRMSE={unified_metrics['NRMSE']:.3f}, MAPE={unified_metrics['MAPE']:.3f})"
        )

        # Plot Hermia models (dashed lines with distinct colors)
        hermia_colors = {
            "CompleteBlocking": "#56B4E9",
            "StandardBlocking": "#009E73",
            "IntermediateBlocking": "#D55E00",
            "CakeFiltering": "#CC79A7"
        }
        for model_name, res in hermia_results.items():
            plt.plot(
                t, res["J_pred"],
                "--", color=hermia_colors[model_name], lw=1.5,
                label=f"{model_name} (NRMSE={res['NRMSE']:.3f}, MAPE={res['MAPE']:.3f})"
            )

        # Plot formatting
        plt.xlabel("Time (s)")
        plt.ylabel("Flux")
        plt.title(f"BSA - Group {plot_group_id} - Unified vs Hermia Models")
        plt.legend(fontsize=8, frameon=False)  # Smaller legend font for readability
        plt.grid(True, alpha=0.3)
        plt.tight_layout()

        # Save plot
        if fig_out_dir:
            plot_save_path = os.path.join(fig_out_dir, f"Hermia_vs_Unified_group_{plot_group_id:03d}.pdf")
            plt.savefig(plot_save_path, dpi=300)
            print(f"[Plot Saved] {os.path.basename(plot_save_path)}")
        plt.show()
        plt.close()

        # -------------------------- Compile Metrics for CSV --------------------------
        metrics_row = {
            "group_filename": filename,
            "group_id": plot_group_id,
            "valid_points": t.size,
            "J0": J0,
            "NRMSE_Unified": unified_metrics["NRMSE"],
            "MAPE_Unified": unified_metrics["MAPE"],
            # Unified model parameters
            "Ks": unified_params[0],
            "Kc": unified_params[1],
            "Kb": unified_params[2],
            "Ki": unified_params[3],
            "a": unified_params[4],
            "b": unified_params[5]
        }
        # Add Hermia model metrics
        for model_name, res in hermia_results.items():
            metrics_row[f"NRMSE_{model_name}"] = res["NRMSE"]
            metrics_row[f"MAPE_{model_name}"] = res["MAPE"]
        
        metrics_rows.append(metrics_row)

    # Save metrics CSV if there are valid results
    if metrics_rows:
        metrics_df = pd.DataFrame(metrics_rows)
        metrics_df.to_csv(metrics_csv_path, index=False, encoding="utf-8-sig")
        print(f"\n✅ Metrics CSV Saved to: {metrics_csv_path}")
    else:
        print("\n❌ No valid data processed. Metrics CSV not generated.")

# ================== Program Entry ==================
if __name__ == "__main__":
    np.random.seed(RANDOM_SEED)
    # Validate data directory
    if not folder_path:
        print("[Fatal Error] Please set 'folder_path' in Global Configuration first (path to your CSV data)")
    else:
        if not os.path.isdir(folder_path):
            print(f"[Fatal Error] Data directory does not exist: {folder_path}")
        else:
            run_batch_analysis(folder_path)