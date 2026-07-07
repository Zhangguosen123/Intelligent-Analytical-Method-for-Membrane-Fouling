# -*- coding: utf-8 -*-
"""
Membrane Fouling Model v6 (SA-Specific: Unified Model vs Hermia Models Comparison)
Core Features:
- Side-by-side comparison: Proposed Unified Model (GA-optimized) vs 4 Hermia classic models
- Multi-metric evaluation: NRMSE (Normalized RMSE) + MAPE (Mean Absolute Percentage Error)
- Robust data handling: Multi-encoding support (utf-8-sig/utf-8/gbk/latin1), column normalization
- File filtering: Auto-extract group ID from filename (supports "SA数据XX.csv" / "数据XX.csv")
- Customizable exclusion: Skip specific group IDs via configuration
- High-quality visualization: Publication-ready PDF plots (300 dpi) with consistent color scheme
- Summary CSV export: All metrics for quantitative comparison between models
- Real-time plot display: plt.show() retained for immediate inspection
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
# Path to SA data files (update before running)
folder_path = r""  # e.g., r"./data/SA/model_data" or r"C:\path\to\SA_model_data"

# Output directory for comparison plots (auto-created if not exists)
fig_out_dir = r""  # e.g., r"./results/SA/plots/hermia_comparison"
os.makedirs(fig_out_dir, exist_ok=True)

# Output directory for metrics CSV (auto-created if not exists)
csv_out_dir = r""  # e.g., r"./results/SA/csv"
os.makedirs(csv_out_dir, exist_ok=True)
metrics_csv_path = os.path.join(csv_out_dir, "SA_Unified_vs_Hermia_metrics.csv")

# Group IDs to exclude (e.g., {3, 7} to skip group 3 and 7; default: no exclusion)
exclude_group_ids = set()

# ——Genetic Algorithm (GA) Hyperparameters (for Unified Model)——
GA_POPULATION = 80          # Number of individuals per generation
GA_GENERATIONS = 150         # Number of evolution cycles
GA_MUTATION_RATE = 0.10     # Mutation rate (0-1)
GA_ELITE_COUNT = 2          # Number of elite individuals to retain
RANDOM_SEED = 42            # Random seed for reproducibility

# ——Unified Model Parameter Bounds (Ks, Kc, Kb, Ki, a, b)——
UNIFIED_PARAM_BOUNDS = [(0, 1)] * 4 + [(0.05, 1)] * 2  # [Ks, Kc, Kb, Ki, a, b]

# ——Numerical Safety Threshold——
NUMERICAL_EPS = 1e-12       # Avoid division by zero/underflow/overflow

# ——Plot Configuration——
PLOT_FIGSIZE = (6.5, 4.5)   # Figure size (width, height) in inches
PLOT_DPI = 300              # Resolution for PDF export
OBSERVED_MARKER_SIZE = 8    # Size of observed data points
OBSERVED_ALPHA = 0.7        # Transparency of observed data points
GRID_ALPHA = 0.3            # Transparency of grid lines
LEGEND_FONT_SIZE = 8        # Font size for plot legend
LINE_WIDTH_UNIFIED = 2.0    # Line width for Unified Model
LINE_WIDTH_HERMIA = 1.5     # Line width for Hermia Models (dashed)

# ——Color Scheme (Consistent with Original, Publication-Friendly)——
COLOR_OBSERVED = "gray"                  # Observed data
COLOR_UNIFIED = "#E69F00"                # Unified Model (orange)
COLOR_HERMIA = {
    "Complete": "#56B4E9",               # Hermia Complete Blocking (light blue)
    "Standard": "#009E73",               # Hermia Standard Blocking (green)
    "Intermediate": "#D55E00",           # Hermia Intermediate Blocking (red-orange)
    "Cake": "#CC79A7"                    # Hermia Cake Filtration (pink-purple)
}

# ================== Data Reading & Preprocessing ==================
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
    Normalize time/flux column names to standard names: "time_s" / "flux"
    Supports multiple language/format variations (Chinese/English, with/without spaces/brackets)
    Args:
        df: Input DataFrame
    Returns:
        pd.DataFrame: DataFrame with standardized column names
    """
    def normalize_column_key(col_name):
        """Normalize column name for pattern matching"""
        col_name = str(col_name).replace("\ufeff", "").strip()
        col_name = col_name.replace("（", "(").replace("）", ")")
        col_name = col_name.replace(" ", "").lower()
        return col_name
    
    column_mapping = {}
    for col in df.columns:
        normalized_key = normalize_column_key(col)
        # Match time columns (Chinese/English variations)
        if normalized_key in {"时间s", "时间(s)", "times", "time(s)", "time", "t", "时间"}:
            column_mapping[col] = "time_s"
        # Match flux columns (Chinese/English variations)
        elif normalized_key in {"实际通量", "通量", "flux", "j"}:
            column_mapping[col] = "flux"
    
    return df.rename(columns=column_mapping)

def clean_data_series(time, flux):
    """
    Clean time and flux data: remove NaN/Infinite values
    Args:
        time: Raw time array (seconds)
        flux: Raw flux array
    Returns:
        (np.ndarray, np.ndarray): Cleaned time and flux arrays
    """
    valid_mask = np.isfinite(time) & np.isfinite(flux)
    return time[valid_mask], flux[valid_mask]

def extract_group_id(file_name: str):
    """
    Extract group ID from filename (supports "SA数据XX.csv" / "数据XX.csv" patterns)
    Args:
        file_name: Name of CSV file (e.g., "SA数据005.csv", "数据12.csv")
    Returns:
        int or None: Extracted group ID (None if no match)
    """
    match = re.search(r'数据(\d+)\.csv$', file_name, flags=re.IGNORECASE)
    return int(match.group(1)) if match else None

# ================== Proposed Unified Fouling Model ==================
def unified_fouling_model(params, time, J0):
    """
    Proposed unified membrane fouling model (GA-optimized)
    Formula:
    c1 = 10*Ks*J0/2, c2 = 10*Kb, c3 = 10*Ki*J0, c4 = 20*Kc*J0²
    J = J0 * (1+c1*t)^(-2a) * exp(-b*c2*t) * (1+c3*t)^(-(1-b)) * (1+c4*t)^(-(1-a)/2)
    
    Args:
        params: Model coefficients (Ks, Kc, Kb, Ki, a, b)
        time: Time array (seconds)
        J0: Initial flux at t=0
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
    term2 = np.exp(-b * c2 * time)
    term3 = base3 ** (-(1.0 - b))
    term4 = base4 ** (-(1.0 - a) / 2.0)

    # Predicted flux (non-negative)
    return np.maximum(J0 * term1 * term2 * term3 * term4, NUMERICAL_EPS)

def huber_loss(residual, delta=0.002):
    """
    Huber loss for robust optimization (less sensitive to outliers than MSE)
    Args:
        residual: Prediction error (log(observed) - log(predicted))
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
    Objective function for GA optimization (minimize Huber loss in log domain)
    Args:
        params: Model coefficients (Ks, Kc, Kb, Ki, a, b)
        time: Time array (seconds)
        flux_obs: Observed flux array
        J0: Initial flux at t=0
    Returns:
        float: Mean Huber loss (lower = better fit)
    """
    flux_pred = unified_fouling_model(params, time, J0)
    # Filter valid (finite) observations and predictions
    valid_mask = np.isfinite(flux_obs) & np.isfinite(flux_pred)
    if valid_mask.sum() < 5:
        return 1e9  # Penalty for insufficient valid data
    
    # Log-domain residual (for stability)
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
        np.ndarray: Optimal parameters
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
    
    # Return optimal parameters (minimum fitness)
    final_fitness = np.array([calculate_fitness(ind) for ind in population])
    return population[np.argmin(final_fitness)]

def fit_unified_model(time, flux_obs, J0):
    """
    Fit the proposed unified model using GA optimization
    Args:
        time: Time array (seconds)
        flux_obs: Observed flux array
        J0: Initial flux at t=0
    Returns:
        np.ndarray: Optimized model coefficients (Ks, Kc, Kb, Ki, a, b)
    """
    return genetic_algorithm_optimization(
        objective_function,
        UNIFIED_PARAM_BOUNDS,
        obj_args=(time, flux_obs, J0)
    )

# ================== Hermia Classic Fouling Models ==================
def hermia_complete_blocking(time, k, J0):
    """
    Hermia Complete Blocking Model: J(t) = J0 * exp(-k*t)
    Args:
        time: Time array (seconds)
        k: Rate constant
        J0: Initial flux at t=0
    Returns:
        np.ndarray: Predicted flux values
    """
    return J0 * np.exp(-k * time)

def hermia_standard_blocking(time, k, J0):
    """
    Hermia Standard Blocking Model: J(t) = 1 / (1/J0 + k*t)
    Args:
        time: Time array (seconds)
        k: Rate constant
        J0: Initial flux at t=0
    Returns:
        np.ndarray: Predicted flux values
    """
    return 1.0 / (1.0 / J0 + k * time)

def hermia_intermediate_blocking(time, k, J0):
    """
    Hermia Intermediate Blocking Model: J(t) = 1 / [(1/sqrt(J0)) + k*t]^2
    Args:
        time: Time array (seconds)
        k: Rate constant
        J0: Initial flux at t=0
    Returns:
        np.ndarray: Predicted flux values
    """
    return 1.0 / ((1.0 / np.sqrt(J0)) + k * time) ** 2

def hermia_cake_filtration(time, k, J0):
    """
    Hermia Cake Filtration Model: J(t) = 1 / sqrt((1/J0²) + 2*k*t)
    Args:
        time: Time array (seconds)
        k: Rate constant
        J0: Initial flux at t=0
    Returns:
        np.ndarray: Predicted flux values
    """
    return 1.0 / np.sqrt((1.0 / J0 ** 2) + 2 * k * t)

def fit_hermia_models(time, flux_obs, J0):
    """
    Fit all 4 Hermia classic models using curve_fit
    Args:
        time: Time array (seconds)
        flux_obs: Observed flux array
        J0: Initial flux at t=0
    Returns:
        dict: Key = model name, Value = dict with "NRMSE", "MAPE", "J_pred"
    """
    # Dictionary of Hermia models (name: function)
    hermia_model_dict = {
        "Complete": hermia_complete_blocking,
        "Standard": hermia_standard_blocking,
        "Intermediate": hermia_intermediate_blocking,
        "Cake": hermia_cake_filtration
    }
    
    fit_results = {}
    for model_name, model_func in hermia_model_dict.items():
        try:
            # Fit model (fixed J0, optimize rate constant k)
            popt, _ = curve_fit(
                f=lambda t, k: model_func(t, k, J0),
                xdata=time,
                ydata=flux_obs,
                p0=[1e-4],  # Initial guess for k
                maxfev=10000  # Increase max function evaluations for stability
            )
            # Predict flux using fitted k
            flux_pred = model_func(time, popt[0], J0)
            # Calculate evaluation metrics
            fit_results[model_name] = {
                "NRMSE": calculate_nrmse(flux_obs, flux_pred),
                "MAPE": calculate_mape(flux_obs, flux_pred),
                "J_pred": flux_pred
            }
        except Exception:
            # Handle fitting failures (return NaN for metrics, NaN array for predictions)
            fit_results[model_name] = {
                "NRMSE": np.nan,
                "MAPE": np.nan,
                "J_pred": np.full_like(time, np.nan)
            }
    
    return fit_results

# ================== Evaluation Metrics (with Safety Guards) ==================
def calculate_rmse(flux_obs, flux_pred):
    """
    Calculate Root Mean Squared Error (RMSE) with valid data filtering
    Args:
        flux_obs: Observed flux array
        flux_pred: Predicted flux array
    Returns:
        float: RMSE value (NaN if no valid data)
    """
    valid_mask = np.isfinite(flux_obs) & np.isfinite(flux_pred)
    if valid_mask.sum() == 0:
        return np.nan
    return float(np.sqrt(np.mean((flux_obs[valid_mask] - flux_pred[valid_mask]) ** 2)))

def calculate_nrmse(flux_obs, flux_pred):
    """
    Calculate Normalized RMSE (NRMSE) = RMSE / (max(obs) - min(obs))
    Suitable for cross-group/model comparison
    Args:
        flux_obs: Observed flux array
        flux_pred: Predicted flux array
    Returns:
        float: NRMSE value (NaN if invalid)
    """
    rmse_val = calculate_rmse(flux_obs, flux_pred)
    if not np.isfinite(rmse_val):
        return np.nan
    
    valid_obs_mask = np.isfinite(flux_obs)
    if valid_obs_mask.sum() == 0:
        return np.nan
    
    flux_range = float(np.nanmax(flux_obs[valid_obs_mask]) - np.nanmin(flux_obs[valid_obs_mask]))
    flux_range = max(flux_range, NUMERICAL_EPS)  # Avoid division by zero
    return float(rmse_val / flux_range)

def calculate_mape(flux_obs, flux_pred):
    """
    Calculate Mean Absolute Percentage Error (MAPE) with safety guards
    Args:
        flux_obs: Observed flux array
        flux_pred: Predicted flux array
    Returns:
        float: MAPE value (NaN if invalid)
    """
    valid_mask = np.isfinite(flux_obs) & np.isfinite(flux_pred)
    if valid_mask.sum() == 0:
        return np.nan
    
    flux_obs_valid = flux_obs[valid_mask]
    flux_pred_valid = flux_pred[valid_mask]
    
    # Safety floor for denominator (avoid division by near-zero values)
    median_abs_obs = float(np.nanmedian(np.abs(flux_obs_valid)))
    denominator_floor = max(1e-8, 0.05 * median_abs_obs)
    
    # Calculate MAPE
    denominator = np.maximum(np.abs(flux_obs_valid), denominator_floor)
    return float(np.mean(np.abs(flux_obs_valid - flux_pred_valid) / denominator))

# ================== Main Batch Comparison Workflow ==================
def run_batch_comparison(data_dir):
    """
    Batch process SA data: fit Unified + Hermia models, generate comparison plots, export metrics CSV
    Args:
        data_dir: Directory containing SA CSV data files
    """
    # Validate input directory
    if not data_dir or not os.path.isdir(data_dir):
        print(f"[Fatal Error] Invalid data directory: {data_dir}")
        return
    
    # Get all CSV files in directory (sorted)
    csv_file_list = [f for f in os.listdir(data_dir) if f.lower().endswith('.csv')]
    csv_file_list.sort()
    
    if not csv_file_list:
        print(f"[Error] No CSV files found in directory: {data_dir}")
        return
    
    # Storage for metrics summary (export to CSV)
    metrics_summary = []
    
    # Process each CSV file
    for file_idx, file_name in enumerate(csv_file_list, 1):
        # Extract group ID and check exclusion
        group_id = extract_group_id(file_name)
        if group_id and group_id in exclude_group_ids:
            print(f"[Skipped] {file_name}: Group ID {group_id} is in exclusion list")
            continue
        
        # Full path to current file
        file_path = os.path.join(data_dir, file_name)
        
        # Step 1: Read and preprocess data
        try:
            df, used_encoding = read_csv_robust(file_path)
            df = normalize_columns_to_standard(df)
            
            # Check required columns
            if not {"time_s", "flux"}.issubset(df.columns):
                print(f"[Skipped] {file_name}: Missing required columns. Found: {list(df.columns)}")
                continue
            
            # Convert to numeric arrays
            time_raw = df["time_s"].values.astype(float)
            flux_raw = df["flux"].values.astype(float)
            
            # Clean data (remove NaN/Inf)
            time_clean, flux_clean = clean_data_series(time_raw, flux_raw)
            
            # Skip if insufficient data points
            if len(time_clean) < 5:
                print(f"[Skipped] {file_name}: Insufficient valid data points (count={len(time_clean)} < 5)")
                continue
            
            print(f"[Processing] {file_name} | Raw Points={len(time_raw)} | Cleaned Points={len(time_clean)} | Encoding={used_encoding}")
        
        except Exception as e:
            print(f"[Skipped] {file_name}: Data preprocessing failed. Error: {str(e)}")
            continue
        
        # Initial flux (J0 = first observed flux value)
        J0 = flux_clean[0]
        
        # Step 2: Fit models
        # Fit Unified Model (GA-optimized)
        unified_params = fit_unified_model(time_clean, flux_clean, J0)
        flux_pred_unified = unified_fouling_model(unified_params, time_clean, J0)
        # Calculate Unified Model metrics
        unified_metrics = {
            "NRMSE": calculate_nrmse(flux_clean, flux_pred_unified),
            "MAPE": calculate_mape(flux_clean, flux_pred_unified)
        }
        
        # Fit all 4 Hermia Models
        hermia_results = fit_hermia_models(time_clean, flux_clean, J0)
        
        # Step 3: Generate and save comparison plot
        group_tag = group_id if group_id is not None else file_idx
        try:
            plt.figure(figsize=PLOT_FIGSIZE)
            
            # Plot observed data
            plt.scatter(
                time_clean, flux_clean,
                s=OBSERVED_MARKER_SIZE,
                c=COLOR_OBSERVED,
                alpha=OBSERVED_ALPHA,
                label="Observed"
            )
            
            # Plot Unified Model
            plt.plot(
                time_clean, flux_pred_unified,
                color=COLOR_UNIFIED,
                linewidth=LINE_WIDTH_UNIFIED,
                label=f"Unified (NRMSE={unified_metrics['NRMSE']:.3f}, MAPE={unified_metrics['MAPE']:.3f})"
            )
            
            # Plot Hermia Models (dashed lines)
            for model_name, results in hermia_results.items():
                plt.plot(
                    time_clean, results["J_pred"],
                    color=COLOR_HERMIA[model_name],
                    linewidth=LINE_WIDTH_HERMIA,
                    linestyle="--",
                    label=f"{model_name} (NRMSE={results['NRMSE']:.3f}, MAPE={results['MAPE']:.3f})"
                )
            
            # Plot formatting
            plt.xlabel("Time (s)")
            plt.ylabel("Flux")
            plt.title(f"SA - Group {group_tag:03d}: Unified vs Hermia Models")
            plt.legend(fontsize=LEGEND_FONT_SIZE, frameon=False)
            plt.grid(True, alpha=GRID_ALPHA)
            plt.tight_layout()
            
            # Save plot to PDF
            plot_save_path = os.path.join(fig_out_dir, f"SA_Unified_vs_Hermia_Group_{group_tag:03d}.pdf")
            plt.savefig(plot_save_path, dpi=PLOT_DPI)
            
            # Display plot (retained as in original code)
            plt.show()
            plt.close()
            
        except Exception as e:
            print(f"[Warning] Failed to generate plot for {file_name}. Error: {str(e)}")
        
        # Step 4: Compile metrics for CSV
        metrics_row = {
            "group_name": file_name,
            "group_id": group_tag,
            "raw_data_points": len(time_raw),
            "cleaned_data_points": len(time_clean),
            "initial_flux_J0": J0,
            # Unified Model metrics
            "NRMSE_Unified": unified_metrics["NRMSE"],
            "MAPE_Unified": unified_metrics["MAPE"],
            # Hermia Models metrics
            "NRMSE_Hermia_Complete": hermia_results["Complete"]["NRMSE"],
            "MAPE_Hermia_Complete": hermia_results["Complete"]["MAPE"],
            "NRMSE_Hermia_Standard": hermia_results["Standard"]["NRMSE"],
            "MAPE_Hermia_Standard": hermia_results["Standard"]["MAPE"],
            "NRMSE_Hermia_Intermediate": hermia_results["Intermediate"]["NRMSE"],
            "MAPE_Hermia_Intermediate": hermia_results["Intermediate"]["MAPE"],
            "NRMSE_Hermia_Cake": hermia_results["Cake"]["NRMSE"],
            "MAPE_Hermia_Cake": hermia_results["Cake"]["MAPE"],
            # Fitting configuration
            "GA_population": GA_POPULATION,
            "GA_generations": GA_GENERATIONS,
            "GA_mutation_rate": GA_MUTATION_RATE,
            "unified_param_bounds": str(UNIFIED_PARAM_BOUNDS)
        }
        metrics_summary.append(metrics_row)
    
    # Step 5: Export metrics to CSV
    if metrics_summary:
        metrics_df = pd.DataFrame(metrics_summary).sort_values("group_id")
        metrics_df.to_csv(metrics_csv_path, index=False, encoding="utf-8-sig")
        print(f"\n✅ Metrics CSV exported to: {metrics_csv_path}")
    else:
        print("[Error] No valid results to export to CSV")
    
    print("\nBatch comparison completed successfully!")

# ================== Program Entry Point ==================
if __name__ == "__main__":
    np.random.seed(RANDOM_SEED)
    run_batch_comparison(data_dir=folder_path)