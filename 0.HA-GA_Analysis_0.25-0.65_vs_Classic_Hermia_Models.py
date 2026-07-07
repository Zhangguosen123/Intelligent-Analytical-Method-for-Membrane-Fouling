# -*- coding: utf-8 -*-
"""
Membrane Fouling Model v6 (HA-Specific: Unified Model vs Hermia Models Comparison)
Core Features:
- Side-by-side comparison of proposed Unified Fouling Model vs 4 Hermia classic models
  (Complete Blocking / Standard Blocking / Intermediate Blocking / Cake Filtration)
- Robust CSV reading with multi-encoding fallback (utf-8-sig/utf-8/gbk/latin1)
- Column name normalization to "time_s" (time) and "flux" (actual flux)
- Quantitative metrics: NRMSE (Normalized RMSE) and MAPE (Mean Absolute Percentage Error)
- Enhanced visualization: Custom color scheme + clear legend + grid + interactive plot display
- Metrics export to CSV (Unified + 4 Hermia models' NRMSE/MAPE for all groups)
- Reproducible results with fixed random seed
- GitHub/journey-friendly: Full English annotations, standardized file naming, flexible paths
"""

import os
import re
import numpy as np
import pandas as pd
import matplotlib as mpl
mpl.rcParams['pdf.fonttype'] = 42  # Editable font in Adobe Illustrator
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit

# ================== Global Configuration (User-Defined) ==================
# Path to HA CSV data files (update this before running)
folder_path = r""  # e.g., r"./data/HA/model_data1" or r"C:\path\to\HA_model_data1"

# Output directory for comparison plots (auto-created if not exists)
fig_out_dir = r""  # e.g., r"./plots/HA_Hermia_comparison"
if fig_out_dir:
    os.makedirs(fig_out_dir, exist_ok=True)

# Output directory for metrics CSV (auto-created if not exists)
csv_out_dir = r""  # e.g., r"./results/HA_model"
metrics_csv_filename = "HA_Unified_vs_Hermia_metrics_v6.csv"
metrics_csv_path = os.path.join(csv_out_dir, metrics_csv_filename) if (csv_out_dir and metrics_csv_filename) else ""
if csv_out_dir and not os.path.exists(csv_out_dir):
    os.makedirs(csv_out_dir, exist_ok=True)

# ——Excluded Group IDs (uncomment and modify if needed)——
exclude_ids = set()  # e.g., {6, 7, 14, 15}

# ——Genetic Algorithm (GA) Hyperparameters (for Unified Model)——
GA_POPULATION = 80        # Number of individuals per generation
GA_GENERATIONS = 150       # Number of evolution generations
GA_MUTATION_RATE = 0.10    # Mutation rate (0-1)
GA_ELITE_COUNT = 2         # Number of elite individuals to retain
RANDOM_SEED = 42           # Random seed for reproducibility

# ——Parameter Bounds for Unified Model (Ks, Kc, Kb, Ki, a, b)——
UNIFIED_MODEL_BOUNDS = [(0, 1)] * 4 + [(0.05, 1)] * 2
NUMERICAL_EPS = 1e-12      # Numerical safety threshold (avoid division by zero/underflow)

# ——Visualization Configuration——
PLOT_FIGSIZE = (6.5, 4.5)  # Fixed figure size for consistency
OBSERVED_MARKER_SIZE = 8   # Size of observed data scatter points
MODEL_LINE_WIDTH = 2.0     # Line width for Unified Model
HERMIA_LINE_WIDTH = 1.5    # Line width for Hermia models (dashed)
LEGEND_FONT_SIZE = 8       # Legend font size (fits all model labels)
GRID_ALPHA = 0.3           # Transparency of grid lines
OBSERVED_ALPHA = 0.7       # Transparency of observed data points

# ——Color Scheme (Preserved from Original v6 for Consistency)——
COLOR_OBSERVED = "gray"
COLOR_UNIFIED = "#E69F00"    # Orange
COLOR_HERMIA_COMPLETE = "#56B4E9"    # Light blue
COLOR_HERMIA_STANDARD = "#009E73"    # Green
COLOR_HERMIA_INTERMEDIATE = "#D55E00" # Orange-red
COLOR_HERMIA_CAKE = "#CC79A7"        # Pink-purple
HERMIA_COLOR_MAP = {
    "Complete": COLOR_HERMIA_COMPLETE,
    "Standard": COLOR_HERMIA_STANDARD,
    "Intermediate": COLOR_HERMIA_INTERMEDIATE,
    "Cake": COLOR_HERMIA_CAKE
}

# ================== Data Handling Utilities ==================
def read_csv_robust(file_path):
    """
    Robust CSV reading with multi-encoding fallback: utf-8-sig → utf-8 → gbk → latin1
    Args:
        file_path: Full path to CSV file
    Returns:
        (pd.DataFrame, str): DataFrame of loaded data + used encoding
    Raises:
        RuntimeError: If no encoding works for the file
    """
    encodings = ("utf-8-sig", "utf-8", "gbk", "latin1")
    for encoding in encodings:
        try:
            df = pd.read_csv(file_path, encoding=encoding)
            return df, encoding
        except Exception:
            continue
    raise RuntimeError(f"Failed to read file with all tested encodings: {file_path}")

def normalize_cols_to_standard(df):
    """
    Normalize diverse column names to standard labels:
    - Time-related columns → "time_s" (time in seconds)
    - Flux-related columns → "flux" (actual flux)
    Args:
        df: Raw DataFrame
    Returns:
        pd.DataFrame: DataFrame with standardized column names
    """
    def normalize_column_key(column_name):
        """Helper to normalize column name for synonym matching"""
        c = str(column_name).replace("\ufeff", "").strip()
        c = c.replace("（", "(").replace("）", ")")
        c = c.replace(" ", "").lower()
        return c

    column_mapping = {}
    for col in df.columns:
        normalized_key = normalize_column_key(col)
        # Map time-related columns to "time_s"
        if normalized_key in {"时间s", "时间(s)", "times", "time(s)", "time", "t", "时间"}:
            column_mapping[col] = "time_s"
        # Map flux-related columns to "flux"
        elif normalized_key in {"实际通量", "通量", "flux", "j"}:
            column_mapping[col] = "flux"
    
    return df.rename(columns=column_mapping)

def clean_data_series(time_series, flux_series):
    """
    Clean time and flux data by removing NaN/Infinite values
    Args:
        time_series: Raw time array (np.ndarray)
        flux_series: Raw flux array (np.ndarray)
    Returns:
        (np.ndarray, np.ndarray): Cleaned time and flux arrays
    """
    valid_mask = np.isfinite(time_series) & np.isfinite(flux_series)
    return time_series[valid_mask], flux_series[valid_mask]

def extract_group_id(filename: str):
    """
    Extract group ID from filename (matches pattern: "数据{数字}.csv")
    Args:
        filename: Name of CSV file (e.g., "数据001.csv")
    Returns:
        int or None: Extracted group ID (None if no match)
    """
    match = re.search(r'数据(\d+)\.csv$', filename, flags=re.IGNORECASE)
    return int(match.group(1)) if match else None

# ================== Proposed Unified Fouling Model ==================
def unified_fouling_model(params, time, J0):
    """
    Proposed unified fouling model (derived equations from original research):
    J(t) = J0 * (1+c1*t)^(-2a) * exp(-b*c2*t) * (1+c3*t)^(-(1-b)) * (1+c4*t)^(-(1-a)/2)
    Where:
        c1 = 10*Ks*J0/2, c2 = 10*Kb, c3 = 10*Ki*J0, c4 = 20*Kc*J0²
        params = (Ks, Kc, Kb, Ki, a, b) → model coefficients
        J0 = initial flux (t=0)
    Args:
        params: Tuple of model coefficients (Ks, Kc, Kb, Ki, a, b)
        time: Time array (s)
        J0: Initial flux value
    Returns:
        np.ndarray: Predicted flux values
    """
    Ks, Kc, Kb, Ki, a, b = params
    # Intermediate coefficients (consistent with original derivation)
    c1 = 10.0 * Ks * J0 / 2.0
    c2 = 10.0 * Kb
    c3 = 10.0 * Ki * J0
    c4 = 20.0 * Kc * J0 ** 2

    # Calculate bases (avoid numerical underflow/division by zero)
    base1 = np.maximum(1.0 + c1 * time, NUMERICAL_EPS)
    base3 = np.maximum(1.0 + c3 * time, NUMERICAL_EPS)
    base4 = np.maximum(1.0 + c4 * time, NUMERICAL_EPS)

    # Model terms
    term1 = base1 ** (-2.0 * a)
    term2 = np.exp(-b * c2 * time)
    term3 = base3 ** (-(1.0 - b))
    term4 = base4 ** (-(1.0 - a) / 2.0)

    # Predicted flux (ensure non-negative)
    return np.maximum(J0 * term1 * term2 * term3 * term4, NUMERICAL_EPS)

def huber_loss(residual, delta=0.002):
    """
    Huber loss for robust optimization (less sensitive to outliers than MSE)
    Args:
        residual: Prediction error (y_obs - y_pred)
        delta: Threshold between quadratic and linear loss regions
    Returns:
        np.ndarray: Huber loss values
    """
    abs_residual = np.abs(residual)
    quadratic_loss = 0.5 * (abs_residual ** 2)
    linear_loss = delta * (abs_residual - 0.5 * delta)
    return np.where(abs_residual <= delta, quadratic_loss, linear_loss)

def unified_model_objective(params, time, flux_obs, J0):
    """
    Objective function for GA optimization of the unified model (minimize Huber loss in log-space)
    Args:
        params: Tuple of model coefficients (Ks, Kc, Kb, Ki, a, b)
        time: Time array (s)
        flux_obs: Observed flux array
        J0: Initial flux value
    Returns:
        float: Mean Huber loss (lower = better fit)
    """
    flux_pred = unified_fouling_model(params, time, J0)
    # Filter valid (finite) observations and predictions
    valid_mask = np.isfinite(flux_obs) & np.isfinite(flux_pred)
    if valid_mask.sum() < 5:  # Insufficient valid data → penalty
        return 1e9

    # Log-space loss (reduces magnitude bias)
    flux_obs_valid = np.maximum(flux_obs[valid_mask], NUMERICAL_EPS)
    flux_pred_valid = np.maximum(flux_pred[valid_mask], NUMERICAL_EPS)
    residual = np.log(flux_obs_valid) - np.log(flux_pred_valid)
    
    return np.mean(huber_loss(residual))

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

    # Evolution loop
    for _ in range(generations):
        # Evaluate fitness for all individuals
        fitness_scores = np.array([calculate_fitness(ind) for ind in population])
        
        # Select elite individuals (top performers)
        elite_indices = np.argsort(fitness_scores)[:elite_size]
        new_population = population[elite_indices].copy()

        # Generate offspring via selection + crossover + mutation
        while len(new_population) < pop_size:
            # Tournament selection (k=3)
            tourney_idx1 = rng.integers(0, len(population), size=3)
            parent1 = population[tourney_idx1[np.argmin(fitness_scores[tourney_idx1])]].copy()
            
            tourney_idx2 = rng.integers(0, len(population), size=3)
            parent2 = population[tourney_idx2[np.argmin(fitness_scores[tourney_idx2])]].copy()

            # Single-point crossover
            crossover_point = rng.integers(1, dim)
            offspring = np.concatenate([parent1[:crossover_point], parent2[crossover_point:]])

            # Gaussian mutation (clipped to parameter bounds)
            for i in range(dim):
                if rng.random() < mut_rate:
                    low, high = bounds[i]
                    mutation_step = rng.normal(0, 0.1 * (high - low))  # Step proportional to parameter range
                    offspring[i] = np.clip(offspring[i] + mutation_step, low, high)

            new_population = np.vstack([new_population, offspring])

        # Replace old population with new generation
        population = new_population

    # Final fitness evaluation to get optimal parameters
    final_fitness = np.array([calculate_fitness(ind) for ind in population])
    return population[np.argmin(final_fitness)]

def fit_unified_model(time, flux_obs, J0):
    """
    Fit the unified fouling model to observed data using GA optimization
    Args:
        time: Time array (s)
        flux_obs: Observed flux array
        J0: Initial flux value
    Returns:
        np.ndarray: Optimal model parameters (Ks, Kc, Kb, Ki, a, b)
    """
    objective_args = (time, flux_obs, J0)
    return genetic_algorithm_optimization(
        unified_model_objective,
        UNIFIED_MODEL_BOUNDS,
        obj_args=objective_args
    )

# ================== Hermia Classic Fouling Models ==================
def hermia_complete_blocking(time, k, J0):
    """Hermia Complete Blocking Model: J(t) = J0 * exp(-k*t)"""
    return J0 * np.exp(-k * time)

def hermia_standard_blocking(time, k, J0):
    """Hermia Standard Blocking Model: J(t) = 1 / (1/J0 + k*t)"""
    return 1.0 / (1.0 / J0 + k * time)

def hermia_intermediate_blocking(time, k, J0):
    """Hermia Intermediate Blocking Model: J(t) = 1 / ((1/sqrt(J0)) + k*t)^2"""
    return 1.0 / ((1.0 / np.sqrt(J0)) + k * time) ** 2

def hermia_cake_filtration(time, k, J0):
    """Hermia Cake Filtration Model: J(t) = 1 / sqrt((1/J0²) + 2*k*t)"""
    return 1.0 / np.sqrt((1.0 / J0 ** 2) + 2 * k * time)

def fit_all_hermia_models(time, flux_obs, J0):
    """
    Fit all 4 Hermia classic models to observed data using curve_fit
    Args:
        time: Time array (s)
        flux_obs: Observed flux array
        J0: Initial flux value (fixed for Hermia models)
    Returns:
        dict: Key = model name, Value = dict with "NRMSE", "MAPE", "J_pred"
    """
    # Dictionary of Hermia models (name → function)
    hermia_models = {
        "Complete": hermia_complete_blocking,
        "Standard": hermia_standard_blocking,
        "Intermediate": hermia_intermediate_blocking,
        "Cake": hermia_cake_filtration
    }

    results = {}
    for model_name, model_func in hermia_models.items():
        try:
            # Fit model (fixed J0, optimize only rate constant k)
            popt, _ = curve_fit(
                f=lambda t, k: model_func(t, k, J0),
                xdata=time,
                ydata=flux_obs,
                p0=[1e-4],  # Initial guess for k
                maxfev=10000  # Increase max function evaluations for stability
            )
            # Predict flux using fitted k
            flux_pred = model_func(time, popt[0], J0)
            # Calculate metrics
            results[model_name] = {
                "NRMSE": calculate_nrmse(flux_obs, flux_pred),
                "MAPE": calculate_mape(flux_obs, flux_pred),
                "J_pred": flux_pred
            }
        except Exception:
            # Handle fitting failures (return NaN metrics and all-NaN predictions)
            results[model_name] = {
                "NRMSE": np.nan,
                "MAPE": np.nan,
                "J_pred": np.full_like(time, np.nan)
            }
    
    return results

# ================== Performance Metrics ==================
def calculate_rmse(flux_obs, flux_pred):
    """
    Calculate Root Mean Squared Error (RMSE)
    Args:
        flux_obs: Observed flux array
        flux_pred: Predicted flux array
    Returns:
        float: RMSE value (NaN if insufficient valid data)
    """
    valid_mask = np.isfinite(flux_obs) & np.isfinite(flux_pred)
    if valid_mask.sum() == 0:
        return np.nan
    return float(np.sqrt(np.mean((flux_obs[valid_mask] - flux_pred[valid_mask]) ** 2)))

def calculate_nrmse(flux_obs, flux_pred):
    """
    Calculate Normalized RMSE (NRMSE = RMSE / (max(flux_obs) - min(flux_obs)))
    Suitable for cross-group comparison (normalizes by data range)
    Args:
        flux_obs: Observed flux array
        flux_pred: Predicted flux array
    Returns:
        float: NRMSE value (NaN if insufficient valid data)
    """
    rmse_val = calculate_rmse(flux_obs, flux_pred)
    if not np.isfinite(rmse_val):
        return np.nan
    
    valid_obs_mask = np.isfinite(flux_obs)
    if valid_obs_mask.sum() == 0:
        return np.nan
    
    flux_range = np.nanmax(flux_obs[valid_obs_mask]) - np.nanmin(flux_obs[valid_obs_mask])
    return float(rmse_val / flux_range) if flux_range > NUMERICAL_EPS else np.nan

def calculate_mape(flux_obs, flux_pred):
    """
    Calculate Mean Absolute Percentage Error (MAPE) with safety floor
    Avoids division by zero using median-based floor
    Args:
        flux_obs: Observed flux array
        flux_pred: Predicted flux array
    Returns:
        float: MAPE value (NaN if insufficient valid data)
    """
    valid_mask = np.isfinite(flux_obs) & np.isfinite(flux_pred)
    if valid_mask.sum() == 0:
        return np.nan
    
    flux_obs_valid = flux_obs[valid_mask]
    flux_pred_valid = flux_pred[valid_mask]
    
    # Safety floor (prevents division by small values)
    median_abs_obs = float(np.nanmedian(np.abs(flux_obs_valid)))
    safety_floor = max(NUMERICAL_EPS, 0.05 * median_abs_obs)
    
    # Calculate MAPE
    absolute_percent_error = np.abs(flux_obs_valid - flux_pred_valid) / np.maximum(np.abs(flux_obs_valid), safety_floor)
    return float(np.mean(absolute_percent_error))

# ================== Main Workflow ==================
def run_batch_comparison(folder_path):
    """
    Batch process all HA CSV files to compare Unified Model vs Hermia Models:
    1. Load/clean/normalize data
    2. Fit Unified Model (GA optimization) and 4 Hermia Models (curve_fit)
    3. Calculate NRMSE/MAPE for all models
    4. Generate and save comparison plots (PDF + interactive display)
    5. Export metrics to CSV
    Args:
        folder_path: Path to directory containing HA CSV data files
    """
    # Validate input path
    if not folder_path or not os.path.isdir(folder_path):
        print(f"[Fatal Error] Invalid data directory: {folder_path}")
        return

    # Validate output paths
    if not fig_out_dir:
        print("[Warning] fig_out_dir not set - comparison plots will not be saved")
    if not metrics_csv_path:
        print("[Warning] metrics_csv_path not set - metrics will not be exported to CSV")

    # Step 1: Filter valid files (CSV + not excluded)
    file_list = []
    for filename in os.listdir(folder_path):
        if not filename.lower().endswith('.csv'):
            continue
        group_id = extract_group_id(filename)
        if group_id is not None and group_id in exclude_ids:
            print(f"[Skipped] {filename}: Group ID {group_id} is in exclusion list")
            continue
        file_list.append(filename)
    
    file_list.sort()  # Process files in alphabetical order
    file_paths = [os.path.join(folder_path, fname) for fname in file_list]

    if not file_list:
        print("[Error] No valid CSV files to process (all excluded or non-CSV)")
        return

    # Step 2: Initialize storage for metrics
    metrics_rows = []

    # Step 3: Process each file
    for idx, file_path in enumerate(file_paths, 1):
        filename = os.path.basename(file_path)
        group_id = extract_group_id(filename)
        current_group_tag = group_id if group_id is not None else idx

        # Load and preprocess data
        try:
            df, used_encoding = read_csv_robust(file_path)
        except Exception as e:
            print(f"[Skipped] {filename}: Failed to read file - {str(e)}")
            continue

        # Normalize column names
        df = normalize_cols_to_standard(df)

        # Check for required columns
        required_cols = {"time_s", "flux"}
        if not required_cols.issubset(df.columns):
            print(f"[Skipped] {filename}: Missing required columns (needs {required_cols}, has {set(df.columns)})")
            continue

        # Extract and clean data
        try:
            time_raw = df["time_s"].values.astype(float)
            flux_raw = df["flux"].values.astype(float)
        except Exception as e:
            print(f"[Skipped] {filename}: Failed to convert data to float - {str(e)}")
            continue

        time_clean, flux_clean = clean_data_series(time_raw, flux_raw)
        if len(time_clean) < 5:
            print(f"[Skipped] {filename}: Insufficient valid data points (has {len(time_clean)}, needs ≥5)")
            continue

        print(f"[Processing] {filename} | Group: {current_group_tag} | Raw points: {len(time_raw)} | Cleaned points: {len(time_clean)}")
        J0 = flux_clean[0]  # Initial flux (t=0)

        # Step 4: Fit models
        # Fit Unified Model
        unified_params = fit_unified_model(time_clean, flux_clean, J0)
        flux_pred_unified = unified_fouling_model(unified_params, time_clean, J0)
        # Calculate Unified Model metrics
        unified_metrics = {
            "NRMSE": calculate_nrmse(flux_clean, flux_pred_unified),
            "MAPE": calculate_mape(flux_clean, flux_pred_unified)
        }

        # Fit all 4 Hermia Models
        hermia_results = fit_all_hermia_models(time_clean, flux_clean, J0)

        # Step 5: Generate comparison plot
        plt.figure(figsize=PLOT_FIGSIZE)
        # Plot observed data
        plt.scatter(
            time_clean, flux_clean,
            s=OBSERVED_MARKER_SIZE, c=COLOR_OBSERVED, alpha=OBSERVED_ALPHA,
            label="Observed"
        )
        # Plot Unified Model
        plt.plot(
            time_clean, flux_pred_unified,
            color=COLOR_UNIFIED, linewidth=MODEL_LINE_WIDTH,
            label=f"Unified (NRMSE={unified_metrics['NRMSE']:.3f}, MAPE={unified_metrics['MAPE']:.3f})"
        )
        # Plot Hermia Models (dashed lines)
        for model_name, model_data in hermia_results.items():
            plt.plot(
                time_clean, model_data["J_pred"],
                color=HERMIA_COLOR_MAP[model_name], linewidth=HERMIA_LINE_WIDTH,
                linestyle="--",
                label=f"{model_name} (NRMSE={model_data['NRMSE']:.3f}, MAPE={model_data['MAPE']:.3f})"
            )
        # Format plot
        plt.xlabel("Time (s)")
        plt.ylabel("Flux")
        plt.title(f"HA - Group {current_group_tag:03d} - Unified vs Hermia Models")
        plt.legend(fontsize=LEGEND_FONT_SIZE, frameon=False)
        plt.grid(True, alpha=GRID_ALPHA)
        plt.tight_layout()

        # Save plot (if output directory is set)
        if fig_out_dir:
            plot_save_path = os.path.join(fig_out_dir, f"HA_Unified_vs_Hermia_Group_{current_group_tag:03d}.pdf")
            plt.savefig(plot_save_path, dpi=300)
            print(f"  - Plot saved: {os.path.basename(plot_save_path)}")

        # Display interactive plot
        plt.show()
        plt.close()

        # Step 6: Compile metrics for CSV
        metrics_row = {
            "filename": filename,
            "group_id": current_group_tag,
            # Unified Model metrics
            "unified_nrmse": unified_metrics["NRMSE"],
            "unified_mape": unified_metrics["MAPE"],
            # Hermia Models metrics
            "hermia_complete_nrmse": hermia_results["Complete"]["NRMSE"],
            "hermia_complete_mape": hermia_results["Complete"]["MAPE"],
            "hermia_standard_nrmse": hermia_results["Standard"]["NRMSE"],
            "hermia_standard_mape": hermia_results["Standard"]["MAPE"],
            "hermia_intermediate_nrmse": hermia_results["Intermediate"]["NRMSE"],
            "hermia_intermediate_mape": hermia_results["Intermediate"]["MAPE"],
            "hermia_cake_nrmse": hermia_results["Cake"]["NRMSE"],
            "hermia_cake_mape": hermia_results["Cake"]["MAPE"],
            # Data metadata
            "raw_data_points": len(time_raw),
            "cleaned_data_points": len(time_clean),
            "initial_flux_J0": J0
        }
        metrics_rows.append(metrics_row)

    # Step 7: Export metrics to CSV
    if metrics_csv_path and metrics_rows:
        metrics_df = pd.DataFrame(metrics_rows).sort_values("group_id")
        metrics_df.to_csv(metrics_csv_path, index=False, encoding="utf-8-sig")
        print(f"\n✅ Metrics CSV exported: {metrics_csv_path}")
    elif metrics_csv_path and not metrics_rows:
        print("\n[Error] No valid metrics to export to CSV")

    print("\n=== Batch Comparison Completed (Unified vs Hermia Models) ===")

# ================== Program Entry Point ==================
if __name__ == "__main__":
    np.random.seed(RANDOM_SEED)
    run_batch_comparison(folder_path=folder_path)