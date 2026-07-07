# -*- coding: utf-8 -*-
"""
BSA Membrane Fouling Model (v4 Plot Version + 95% Prediction Band)
- Per-group saving: Whole-segment + three-segment fitting curves (NRMSE/MAPE in legend + 95% CI legend)
- Metrics summary CSV: R², MSE, RMSE, NRMSE, MAPE for whole/early/middle/late segments
- Summary plots: Boxplots + Violin plots of NRMSE & MAPE (PDF, 300 dpi)
- Run logs retained (txt + csv)
"""

import os
import re
import numpy as np
import pandas as pd
import matplotlib as mpl
mpl.rcParams['pdf.fonttype'] = 42  # Editable font in Illustrator
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from sklearn.metrics import r2_score
import matplotlib.patches as mpatches  # For prediction band legend

# ================== Global Paths (Set by User) ==================
# Data directory (relative/absolute path)
folder_path = r""  # e.g., r"./data/BSA/model_data1" or r"C:\path\to\BSA_data"

# Figure output directory (PDF, 300 dpi)
fig_out_dir = r""  # e.g., r"./figures/BSA_fit_updated"
if fig_out_dir:
    os.makedirs(fig_out_dir, exist_ok=True)

# CSV metrics output directory
csv_out_dir = r""  # e.g., r"./results/BSA_model"
metrics_csv_path = os.path.join(csv_out_dir, "BSA_fit_metrics.csv") if csv_out_dir else r"BSA_fit_metrics.csv"
if csv_out_dir:
    os.makedirs(csv_out_dir, exist_ok=True)

# ================== Run & Model Configuration ==================
exclude_files = tuple()  # Files to exclude (by substring, leave empty if none)
SKIP_GROUP_IDS = {}  # Groups to skip (empty by default)

split_ratio = (0.25, 0.65)
use_local_J0_for_segments = True
make_plots = True  # Whether to display plots on screen (does not affect saving)

# Robust fitting
USE_LOG_FIT = True
USE_HUBER = True
HUBER_DELTA = 0.002
TRIM_TAIL_FRAC = 0.01

# Genetic Algorithm (GA) hyperparameters
GA_POP = 80
GA_GEN = 150
GA_MUT = 0.10
GA_ELITE = 2
RANDOM_SEED = 42

# Regularization strength for segment refitting
SEG_LAMBDA = 1e-3

# Parameter bounds (Ks, Kc, Kb, Ki, a, b)
BOUNDS = [(0, 1)] * 4 + [(0.05, 1)] * 2
SPAN = np.array([hi - lo for (lo, hi) in BOUNDS], dtype=float)

# Numerical safety threshold
EPS = 1e-12

# Error metric guards
NRMSE_MODE = "range"  # 'range' is more suitable for cross-group comparison
MAPE_FLOOR_FRAC = 0.05  # Denominator floor = 0.05 * median(|y|)
MAPE_MIN_FLOOR = 1e-8

# R² filter threshold (groups with R² < this are skipped)
R2_WHOLE_MIN = 0.0

# ——95% Prediction Band Parameters (consistent with HA version)——
PRED_INT_ALPHA = 0.18  # Transparency of shaded area
PRED_Z = 1.96  # ~95% confidence interval
MIN_BAND_WIDTH_FRAC = 1e-5  # Minimum band width ratio (relative to predictions) for narrow bands

# ================== Run Logs ==================
run_records = []

def log_record(file, status, reason="", raw_n=np.nan, clean_n=np.nan, notes="", encoding="", t_col="", j_col=""):
    """Record run information for single file"""
    run_records.append({
        "file": file, "status": status, "reason": reason, "raw_n": raw_n, "clean_n": clean_n,
        "encoding": encoding, "time_col": t_col, "flux_col": j_col, "notes": notes
    })

def dump_run_log(out_dir):
    """Save run logs to txt/csv and print summary"""
    if not run_records:
        print("\n[Run Log] No records.")
        return
    
    log_txt = os.path.join(out_dir, "run_log.txt")
    log_csv = os.path.join(out_dir, "run_log.csv")
    
    ok = [r for r in run_records if r["status"] == "processed"]
    sk = [r for r in run_records if r["status"] == "skipped"]
    er = [r for r in run_records if r["status"] == "error"]
    
    print("\n================ Run Summary ================")
    print(f"Successfully processed: {len(ok)} groups")
    print(f"Skipped: {len(sk)} groups")
    if sk:
        print("  — Skip List (File | Raw Points | Cleaned Points | Reason):")
        for r in sk:
            print(f"    {r['file']} | raw={r['raw_n']} | clean={r['clean_n']} | {r['reason']}")
    print(f"Terminated with error: {len(er)} groups")
    if er:
        print("  — Error List (File | Raw Points | Cleaned Points | Reason):")
        for r in er:
            print(f"    {r['file']} | raw={r['raw_n']} | clean={r['clean_n']} | {r['reason']}")
    print("=========================================\n")
    
    with open(log_txt, "w", encoding="utf-8") as f:
        f.write("Status\tFile\tEncoding\tTimeCol\tFluxCol\tRawPoints\tCleanedPoints\tReason\tNotes\n")
        for r in run_records:
            f.write(f"{r['status']}\t{r['file']}\t{r['encoding']}\t{r['time_col']}\t{r['flux_col']}\t{r['raw_n']}\t{r['clean_n']}\t{r['reason']}\t{r['notes']}\n")
    
    pd.DataFrame(run_records).to_csv(log_csv, index=False, encoding="utf-8-sig")
    print(f"[Run Log] Saved to: {log_txt}\n[Run Log] Saved to: {log_csv}")

# ================== Data Reading & Column Matching ==================
TIME_CANDIDATES = ["时间s", "时间", "Time", "time", "t", "T"]
FLUX_CANDIDATES = ["实际通量", "通量", "Flux", "flux", "J", "j"]

def try_read_csv(path):
    """Attempt to read CSV with multiple encodings"""
    for enc in ("utf-8-sig", "utf-8", "gbk"):
        try:
            return pd.read_csv(path, encoding=enc), enc
        except Exception:
            continue
    raise RuntimeError("Failed to read CSV (utf-8-sig/utf-8/gbk all failed)")

def pick_column(cols, candidates):
    """Match candidate column names (ignore leading/trailing spaces)"""
    norm = {str(c).strip(): c for c in cols}
    for k in list(norm.keys()):
        norm[k.lower()] = norm[k]
    for cand in candidates:
        if cand in norm:
            return norm[cand]
        if cand.lower() in norm:
            return norm[cand.lower()]
    return None

# ================== Model Definition ==================
def stage1_model(params, t, J0, exp_floor=-50.0):
    """
    Unified modified model (Equation 8):
    c1 = 10*Ks*J0/2, c2 = 10*Kb, c3 = 10*Ki*J0, c4 = 20*Kc*J0²
    J = J0 * (1+c1 t)^(-2a) * exp(-b c2 t) * (1+c3 t)^(-(1-b)) * (1+c4 t)^(-(1-a)/2)
    """
    Ks, Kc, Kb, Ki, a, b = params

    c1 = 10.0 * Ks * J0 / 2.0
    c2 = 10.0 * Kb
    c3 = 10.0 * Ki * J0
    c4 = 20.0 * Kc * J0**2

    base1 = np.maximum(1.0 + c1 * t, EPS)
    base3 = np.maximum(1.0 + c3 * t, EPS)
    base4 = np.maximum(1.0 + c4 * t, EPS)

    term1 = base1 ** (-2.0 * a)
    expo = -b * c2 * t
    expo = np.maximum(expo, exp_floor)  # Prevent exponential underflow
    term2 = np.exp(expo)
    term3 = base3 ** (-(1.0 - b))
    term4 = base4 ** (-(1.0 - a) / 2.0)

    J_pred = J0 * term1 * term2 * term3 * term4
    return np.maximum(J_pred, EPS)

def huber_loss(residual, delta):
    """Huber loss for robust optimization"""
    abs_r = np.abs(residual)
    quad = 0.5 * (abs_r ** 2)
    lin = delta * (abs_r - 0.5 * delta)
    return np.where(abs_r <= delta, quad, lin)

def objective(params, t, J_obs, J0, use_log=USE_LOG_FIT, use_huber=USE_HUBER, delta=HUBER_DELTA):
    """Objective function for optimization"""
    J_pred = stage1_model(params, t, J0)
    m = np.isfinite(J_obs) & np.isfinite(J_pred)
    y = J_obs[m]
    yhat = J_pred[m]
    if y.size == 0:
        return 1e9
    r = (np.log(y + EPS) - np.log(yhat + EPS)) if use_log else (y - yhat)
    return np.mean(huber_loss(r, delta)) if use_huber else np.mean(r**2)

def objective_with_reg(params, t, J_obs, J0, p_whole, lam=SEG_LAMBDA):
    """Objective function with regularization for segment refitting"""
    loss_data = objective(params, t, J_obs, J0, USE_LOG_FIT, USE_HUBER, HUBER_DELTA)
    diff = (np.array(params) - np.array(p_whole)) / (SPAN + 1e-12)
    return loss_data + lam * np.sum(diff**2)

# ================== GA Fitting ==================
def genetic_algorithm(objective_fn, bounds, pop_size=GA_POP, generations=GA_GEN,
                      mut_rate=GA_MUT, elite_size=GA_ELITE, seed=RANDOM_SEED, obj_args=()):
    """Real-coded Genetic Algorithm for parameter optimization"""
    rng = np.random.default_rng(seed)
    dim = len(bounds)
    pop = rng.random((pop_size, dim))
    for i, (lo, hi) in enumerate(bounds):
        pop[:, i] = lo + pop[:, i] * (hi - lo)

    def fitness(ind):
        """Fitness function (lower = better)"""
        try:
            return float(objective_fn(ind, *obj_args))
        except Exception:
            return 1e9

    def select_tournament(pop, k=3):
        """Tournament selection"""
        idx = rng.integers(0, len(pop), size=k)
        sc = np.array([fitness(pop[i]) for i in idx])
        return pop[idx[np.argmin(sc)]].copy()

    def mutate(ind):
        """Mutation operation"""
        for i, (lo, hi) in enumerate(bounds):
            if rng.random() < mut_rate:
                ind[i] += rng.normal(0, 0.1 * (hi - lo))
                ind[i] = np.clip(ind[i], lo, hi)
        return ind

    # Evolution loop
    for _ in range(generations):
        scores = np.array([fitness(ind) for ind in pop])
        elite_idx = np.argsort(scores)[:elite_size]
        new_pop = pop[elite_idx].copy()
        
        # Generate offspring until pop size is restored
        while len(new_pop) < pop_size:
            p1, p2 = select_tournament(pop), select_tournament(pop)
            cp = rng.integers(1, dim)  # Crossover point
            child = np.concatenate([p1[:cp], p2[cp:]])
            child = mutate(child)
            new_pop = np.vstack([new_pop, child])
        
        pop = new_pop

    # Return best individual
    best = pop[np.argmin([fitness(ind) for ind in pop])]
    return best

def fit_stage1_ga(t, J_obs, J0, seed=RANDOM_SEED):
    """Fit stage1 model using GA"""
    if len(t) < 10:
        return np.array([0.1, 0.1, 0.1, 0.1, 0.5, 0.5])  # Default params for small dataset
    return genetic_algorithm(objective, BOUNDS, seed=seed, obj_args=(t, J_obs, J0, USE_LOG_FIT, USE_HUBER, HUBER_DELTA))

def fit_segment_ga_with_reg(t_rel, J_seg, J0_seg, p_whole, lam=SEG_LAMBDA, seed=RANDOM_SEED):
    """Fit segment model with regularization"""
    return genetic_algorithm(objective_with_reg, BOUNDS, seed=seed, obj_args=(t_rel, J_seg, J0_seg, p_whole, lam))

# ================== Mechanism Decomposition ==================
def mechanism_rates(params, t, J0):
    """
    Calculate mechanism contribution rates (s1-s4):
    s1 = - 2a c1 / (1 + c1 t)
    s2 = - b c2
    s3 = - (1-b) c3 / (1 + c3 t)
    s4 = - (1-a) c4 / [2 (1 + c4 t)]
    Where: c1=10KsJ0/2, c2=10Kb, c3=10KiJ0, c4=20KcJ0²
    """
    Ks, Kc, Kb, Ki, a, b = params
    c1 = 10.0 * Ks * J0 / 2.0
    c2 = 10.0 * Kb
    c3 = 10.0 * Ki * J0
    c4 = 20.0 * Kc * J0**2

    s1 = - (2.0 * a) * c1 / (1.0 + c1 * t + 1e-12)
    s2 = -b * c2 * np.ones_like(t)
    s3 = - (1.0 - b) * c3 / (1.0 + c3 * t + 1e-12)
    s4 = - (1.0 - a) * c4 / (2.0 * (1.0 + c4 * t + 1e-12))
    return s1, s2, s3, s4

def shares_by_integral(t, s_tuple):
    """
    Calculate mechanism contribution ratios (η1-η4):
    D_i = -∫ s_i(t) dt ≥ 0,  η_i = D_i / ΣD_i
    """
    Di = []
    for si in s_tuple:
        val = -np.trapz(si, t)  # Key modification: integrate -s_i
        Di.append(max(val, 0.0))  # Numerical stability
    Dsum = sum(Di) + 1e-15
    return np.array([d / Dsum for d in Di])

# ================== Error Metrics ==================
def _rmse(y, yhat):
    """Calculate Root Mean Squared Error (RMSE)"""
    m = np.isfinite(y) & np.isfinite(yhat)
    if m.sum() == 0:
        return np.nan
    return float(np.sqrt(np.mean((y[m] - yhat[m])**2)))

def _mse(y, yhat):
    """Calculate Mean Squared Error (MSE)"""
    m = np.isfinite(y) & np.isfinite(yhat)
    if m.sum() == 0:
        return np.nan
    return float(np.mean((y[m] - yhat[m])**2))

def _nrmse(y, yhat, mode="range"):
    """Calculate Normalized RMSE (NRMSE)"""
    rmse = _rmse(y, yhat)
    if not np.isfinite(rmse):
        return np.nan
    m = np.isfinite(y)
    if m.sum() == 0:
        return np.nan
    denom = float(np.nanmax(y[m]) - np.nanmin(y[m])) if mode == "range" else float(np.nanmean(np.abs(y[m])))
    denom = max(denom, 1e-12)  # Avoid division by zero
    return float(rmse / denom)

def _mape(y, yhat, floor_frac=MAPE_FLOOR_FRAC, min_floor=MAPE_MIN_FLOOR):
    """Calculate Mean Absolute Percentage Error (MAPE) with floor protection"""
    m = np.isfinite(y) & np.isfinite(yhat)
    if m.sum() == 0:
        return np.nan
    yy = y[m]
    pp = yhat[m]
    med_abs = float(np.nanmedian(np.abs(yy)))
    floor = max(min_floor, floor_frac * med_abs)
    denom = np.maximum(np.abs(yy), floor)
    return float(np.mean(np.abs(yy - pp) / denom))

# ================== 95% Prediction Band (Residual-based) ==================
def _residuals(y, yhat, use_log):
    """Calculate residuals (original or log space)"""
    m = np.isfinite(y) & np.isfinite(yhat)
    if m.sum() < 2:
        return np.array([np.nan])
    yy = np.maximum(y[m], EPS) if use_log else y[m]
    pp = np.maximum(yhat[m], EPS) if use_log else yhat[m]
    return (np.log(yy) - np.log(pp)) if use_log else (yy - pp)

def _resid_std(y, yhat, use_log):
    """Calculate residual standard deviation (unbiased)"""
    r = _residuals(y, yhat, use_log)
    if np.all(~np.isfinite(r)):
        return np.nan
    sd = float(np.nanstd(r, ddof=1))  # Unbiased estimation
    if not np.isfinite(sd) or sd <= 0:
        # Fallback to RMSE (original/log space)
        if use_log:
            yy = np.maximum(y, EPS)
            pp = np.maximum(yhat, EPS)
            rr = np.log(yy) - np.log(pp)
            rr = rr[np.isfinite(rr)]
            if rr.size == 0:
                return np.nan
            sd = float(np.sqrt(np.mean(rr**2)))
        else:
            sd = _rmse(y, yhat)
    return sd

def pred_band_from_residuals(J_pred, y_obs, yhat, use_log, z=PRED_Z):
    """
    Construct 95% prediction band based on residual standard deviation:
      - use_log=True: J_pred * exp(±z*sd)
      - use_log=False: J_pred ± z*sd
    """
    sd = _resid_std(y_obs, yhat, use_log)
    if not np.isfinite(sd) or sd <= 0:
        sd = 0.0

    if use_log:
        lower = J_pred * np.exp(-z * sd)
        upper = J_pred * np.exp(+z * sd)
    else:
        lower = J_pred - z * sd
        upper = J_pred + z * sd

    # Guards: non-negative + narrow band handling
    lower = np.maximum(lower, EPS)
    min_band = np.maximum(np.abs(J_pred) * MIN_BAND_WIDTH_FRAC, EPS)
    too_narrow = (upper - lower) < min_band
    if np.any(too_narrow):
        mid = J_pred[too_narrow]
        half = 0.5 * min_band[too_narrow]
        lower[too_narrow] = np.maximum(mid - half, EPS)
        upper[too_narrow] = mid + half

    return lower, upper, sd

# ================== Utility Functions ==================
def clean_series(t, J, trim_tail_frac=TRIM_TAIL_FRAC):
    """Clean data (remove NaNs/Infs) and trim tail"""
    m = np.isfinite(t) & np.isfinite(J)
    t = t[m]
    J = J[m]
    if len(t) == 0:
        return t, J
    if trim_tail_frac > 0:
        k = max(int(round(len(t) * (1.0 - trim_tail_frac))), 5)
        t = t[:k]
        J = J[:k]
    return t, J

def get_id(fname):
    """Extract group ID from filename (matches pattern '数据{数字}.csv')"""
    m = re.search(r'数据(\d+)\.csv$', fname, flags=re.IGNORECASE)
    return int(m.group(1)) if m else None

def add_metrics_legend(ax, l_obs, l_model, nrmse_val, mape_val, band_color=None, ci_label="95% CI"):
    """
    Add legend with NRMSE, MAPE, and 95% CI:
      - Observed data
      - Model fit
      - 95% confidence interval (shaded area)
      - Error metrics (NRMSE/MAPE)
    """
    txt = f"NRMSE = {nrmse_val:.3f}\nMAPE  = {mape_val:.3f}"
    dummy = Line2D([0], [0], color='none')

    handles = [l_obs, l_model]
    labels = ["Observed", "Model"]

    if band_color is not None:
        ci_patch = mpatches.Patch(facecolor=band_color, edgecolor='none', alpha=0.35, label=ci_label)
        handles.append(ci_patch)
        labels.append(ci_label)

    handles.append(dummy)
    labels.append(txt)
    ax.legend(handles=handles, labels=labels, loc='upper right', frameon=False)

# ================== Main Workflow ==================
def run_batch(folder_path,
              exclude=exclude_files,
              split_ratio=split_ratio,
              use_local_J0=use_local_J0_for_segments,
              make_plots=make_plots):

    # Generate file list
    try:
        file_list = sorted([f for f in os.listdir(folder_path)
                            if f.lower().endswith('.csv') and not any(x in f for x in exclude)])
    except Exception as e:
        print(f"[Fatal Error] Failed to list directory: {folder_path}, Error: {e}")
        return
    file_paths = [os.path.join(folder_path, f) for f in file_list]

    rows = []
    # Data for summary plots
    nrmse_whole, nrmse_early, nrmse_middle, nrmse_late = [], [], [], []
    mape_whole, mape_early, mape_middle, mape_late = [], [], [], []

    for idx, path in enumerate(file_paths, 1):
        fname = os.path.basename(path)
        
        # Read CSV with multiple encodings
        try:
            df, enc = try_read_csv(path)
        except Exception as e:
            print(f"[Error] Failed to read: {fname} | {e}")
            log_record(fname, "error", reason=f"read_csv failed: {e}")
            continue

        # Match time/flux columns
        t_col = pick_column(df.columns, TIME_CANDIDATES)
        j_col = pick_column(df.columns, FLUX_CANDIDATES)
        if t_col is None or j_col is None:
            print(f"[Skipped] {fname}: Missing required columns (Time/Flux)")
            log_record(fname, "skipped", reason="Missing required columns", raw_n=len(df), encoding=enc)
            continue

        # Convert columns to numeric
        try:
            t_raw = pd.to_numeric(df[t_col], errors="coerce").values.astype(float)
            J_raw = pd.to_numeric(df[j_col], errors="coerce").values.astype(float)
        except Exception as e:
            print(f"[Skipped] {fname}: Failed to convert columns to numeric | {e}")
            log_record(fname, "skipped", reason="Column conversion failed", raw_n=len(df), encoding=enc, t_col=t_col, j_col=j_col)
            continue

        raw_n = len(t_raw)
        # Clean data
        t_all, J_all = clean_series(t_raw, J_raw, TRIM_TAIL_FRAC)
        clean_n = len(t_all)
        if clean_n < 5:
            print(f"[Skipped] {fname}: Cleaned points={clean_n} (<5)")
            log_record(fname, "skipped", reason="Insufficient cleaned points(<5)", raw_n=raw_n, clean_n=clean_n, encoding=enc, t_col=t_col, j_col=j_col)
            continue

        # Get group ID
        gid = get_id(fname) or idx
        if gid in SKIP_GROUP_IDS:
            print(f"[Skipped] {fname}: Group ID={gid} in skip list")
            log_record(fname, "skipped", reason="In skip list", raw_n=raw_n, clean_n=clean_n, encoding=enc, t_col=t_col, j_col=j_col, notes=f"GroupID={gid}")
            continue

        print(f"[Processing] {fname} | Encoding={enc} | Raw={raw_n} Cleaned={clean_n} Trim={TRIM_TAIL_FRAC}")
        J0_all = J_all[0]

        # ——Whole-segment fitting——
        try:
            params_whole = fit_stage1_ga(t_all, J_all, J0_all, seed=RANDOM_SEED)
            J_pred_all = stage1_model(params_whole, t_all, J0_all)
            m = np.isfinite(J_all) & np.isfinite(J_pred_all)
            if not np.any(m):
                raise ValueError("All predictions are non-finite")
            r2_all = r2_score(J_all[m], J_pred_all[m])
        except Exception as e:
            print(f"[Error] Whole-segment fitting failed: {fname} | {e}")
            log_record(fname, "error", reason=f"Whole-segment fit failed: {e}", raw_n=raw_n, clean_n=clean_n, encoding=enc, t_col=t_col, j_col=j_col)
            continue

        # R² filter
        if r2_all < R2_WHOLE_MIN:
            print(f"[Skipped] {fname}: R²_whole={r2_all:.3f} (< {R2_WHOLE_MIN})")
            log_record(fname, "skipped", reason="R²_whole below threshold", raw_n=raw_n, clean_n=clean_n, encoding=enc, t_col=t_col, j_col=j_col, notes=f"R²_whole={r2_all:.3f}")
            continue

        # ——Whole-segment metrics & contribution ratios——
        mse_all = _mse(J_all, J_pred_all)
        rmse_all = _rmse(J_all, J_pred_all)
        nrmse_all = _nrmse(J_all, J_pred_all, mode=NRMSE_MODE)
        mape_all = _mape(J_all, J_pred_all)
        nrmse_whole.append(nrmse_all)
        mape_whole.append(mape_all)

        s_tuple_all = mechanism_rates(params_whole, t_all, J0_all)
        eta_whole = shares_by_integral(t_all, s_tuple_all)

        # ——Whole-segment prediction band (residual-based)——
        band_low_all, band_up_all, sd_all = pred_band_from_residuals(J_pred_all, J_all, J_pred_all, USE_LOG_FIT, z=PRED_Z)

        # ——Whole-segment plot (with 95% CI legend)——
        gid_tag = gid if gid is not None else idx
        fig, ax = plt.subplots(figsize=(6.2, 4.2))
        l1 = ax.plot(t_all, J_all, 'o', ms=2.8, label="Observed")[0]
        l2 = ax.plot(t_all, J_pred_all, '-', lw=1.8, label="Model")[0]
        band_color = l2.get_color()
        ax.fill_between(t_all, band_low_all, band_up_all, alpha=PRED_INT_ALPHA, facecolor=band_color, edgecolor='none')

        ax.set_xlabel("Time (s)")
        ax.set_ylabel("Flux")
        ax.set_title(f"BSA - Whole Fit - Group {gid_tag}")
        ax.grid(True, alpha=0.3)
        add_metrics_legend(ax, l1, l2, nrmse_all, mape_all, band_color=band_color, ci_label="95% CI")
        fig.tight_layout()
        if fig_out_dir:
            fig.savefig(os.path.join(fig_out_dir, f"BSA_group_{gid_tag:03d}_whole.pdf"), dpi=300)
        if make_plots:
            plt.show()
        plt.close(fig)

        # ——Segment division——
        n = len(t_all)
        s1_idx = int(n * split_ratio[0])
        s2_idx = int(n * split_ratio[1])
        segments = {
            "EARLY": (t_all[:s1_idx], J_all[:s1_idx]),
            "MIDDLE": (t_all[s1_idx:s2_idx], J_all[s1_idx:s2_idx]),
            "LATE": (t_all[s2_idx:], J_all[s2_idx:])
        }
        seg_metrics = {"EARLY": {}, "MIDDLE": {}, "LATE": {}}

        for name, (t_seg_raw, J_seg_raw) in segments.items():
            t_seg, J_seg = clean_series(t_seg_raw, J_seg_raw, trim_tail_frac=0.0)
            if len(t_seg) < 5:
                seg_metrics[name] = {"R2": np.nan, "MSE": np.nan, "RMSE": np.nan, "NRMSE": np.nan, "MAPE": np.nan}
                continue
            
            t_rel = t_seg - t_seg[0]
            J0_seg = J_seg[0] if use_local_J0 else J0_all

            # Segment refitting
            params_seg = fit_segment_ga_with_reg(t_rel, J_seg, J0_seg, params_whole, lam=SEG_LAMBDA, seed=RANDOM_SEED)
            J_pred_seg = stage1_model(params_seg, t_rel, J0_seg)

            # Calculate segment metrics
            mse_seg = _mse(J_seg, J_pred_seg)
            rmse_seg = _rmse(J_seg, J_pred_seg)
            nrmse_seg = _nrmse(J_seg, J_pred_seg, mode=NRMSE_MODE)
            mape_seg = _mape(J_seg, J_pred_seg)
            r2_seg = r2_score(J_seg, J_pred_seg)

            seg_metrics[name] = {"R2": r2_seg, "MSE": mse_seg, "RMSE": rmse_seg, "NRMSE": nrmse_seg, "MAPE": mape_seg}

            # Update summary plot data
            if name == "EARLY":
                nrmse_early.append(nrmse_seg)
                mape_early.append(mape_seg)
            elif name == "MIDDLE":
                nrmse_middle.append(nrmse_seg)
                mape_middle.append(mape_seg)
            elif name == "LATE":
                nrmse_late.append(nrmse_seg)
                mape_late.append(mape_seg)

            # ——Segment prediction band (residual-based)——
            band_low_seg, band_up_seg, sd_seg = pred_band_from_residuals(J_pred_seg, J_seg, J_pred_seg, USE_LOG_FIT, z=PRED_Z)

            # ——Segment plot (with 95% CI legend)——
            fig, ax = plt.subplots(figsize=(6.2, 4.2))
            l1 = ax.plot(t_seg, J_seg, 'o', ms=2.8, label="Observed")[0]
            l2 = ax.plot(t_seg, J_pred_seg, '-', lw=1.8, label="Model")[0]
            band_color = l2.get_color()
            ax.fill_between(t_seg, band_low_seg, band_up_seg, alpha=PRED_INT_ALPHA, facecolor=band_color, edgecolor='none')

            ax.set_xlabel("Time (s)")
            ax.set_ylabel("Flux")
            ax.set_title(f"BSA - {name.title()} Fit - Group {gid_tag}")
            ax.grid(True, alpha=0.3)
            add_metrics_legend(ax, l1, l2, nrmse_seg, mape_seg, band_color=band_color, ci_label="95% CI")
            fig.tight_layout()
            if fig_out_dir:
                fig.savefig(os.path.join(fig_out_dir, f"BSA_group_{gid_tag:03d}_{name.lower()}.pdf"), dpi=300)
            if make_plots:
                plt.show()
            plt.close(fig)

        # ——Compile results to CSV row——
        rows.append({
            "group": fname, "group_id": gid, "encoding": enc, "time_col": t_col, "flux_col": j_col,
            # Whole-segment parameters
            "Ks": params_whole[0], "Kc": params_whole[1], "Kb": params_whole[2],
            "Ki": params_whole[3], "a": params_whole[4], "b": params_whole[5],
            # Whole-segment metrics
            "R2_whole": r2_all, "MSE_whole": mse_all, "RMSE_whole": rmse_all,
            "NRMSE_whole": nrmse_all, "MAPE_whole": mape_all,
            # Segment metrics
            "R2_early": seg_metrics["EARLY"]["R2"], "MSE_early": seg_metrics["EARLY"]["MSE"], "RMSE_early": seg_metrics["EARLY"]["RMSE"],
            "NRMSE_early": seg_metrics["EARLY"]["NRMSE"], "MAPE_early": seg_metrics["EARLY"]["MAPE"],
            "R2_middle": seg_metrics["MIDDLE"]["R2"], "MSE_middle": seg_metrics["MIDDLE"]["MSE"], "RMSE_middle": seg_metrics["MIDDLE"]["RMSE"],
            "NRMSE_middle": seg_metrics["MIDDLE"]["NRMSE"], "MAPE_middle": seg_metrics["MIDDLE"]["MAPE"],
            "R2_late": seg_metrics["LATE"]["R2"], "MSE_late": seg_metrics["LATE"]["MSE"], "RMSE_late": seg_metrics["LATE"]["RMSE"],
            "NRMSE_late": seg_metrics["LATE"]["NRMSE"], "MAPE_late": seg_metrics["LATE"]["MAPE"],
            # Whole-segment contribution ratios
            "eta1_whole": eta_whole[0], "eta2_whole": eta_whole[1], "eta3_whole": eta_whole[2], "eta4_whole": eta_whole[3],
            # Configuration records
            "use_log_fit": USE_LOG_FIT, "use_huber": USE_HUBER, "huber_delta": HUBER_DELTA,
            "trim_tail_frac": TRIM_TAIL_FRAC, "use_local_J0": use_local_J0, "seg_lambda": SEG_LAMBDA,
            "r2_whole_min": R2_WHOLE_MIN,
            # Prediction band parameters
            "pred_int_alpha": PRED_INT_ALPHA, "pred_z": PRED_Z, "min_band_width_frac": MIN_BAND_WIDTH_FRAC
        })

        log_record(fname, "processed", raw_n=raw_n, clean_n=clean_n, encoding=enc, t_col=t_col, j_col=j_col, notes=f"R²_whole={r2_all:.3f}")

    # ——Save metrics CSV——
    if len(rows) == 0:
        print("No valid groups processed. Exiting.")
        dump_run_log(folder_path)
        return

    res = pd.DataFrame(rows).sort_values("group_id")
    res.to_csv(metrics_csv_path, index=False, encoding="utf-8-sig")
    print(f"\n✅ Metrics CSV saved to: {metrics_csv_path}")

    # ================== Summary Plots (Boxplots/Violin Plots) ==================
    labels = ["Whole", "Early", "Middle", "Late"]

    def _safe_series_list(arr_list):
        """Handle empty arrays for plotting (replace with [np.nan])"""
        out = []
        for a in arr_list:
            if isinstance(a, list):
                a = np.array(a)
            if a.size == 0:
                out.append(np.array([np.nan]))
            else:
                out.append(a[np.isfinite(a)])  # Remove NaNs/Infs
        return out

    # ——NRMSE Plots——
    nrmse_data = _safe_series_list([nrmse_whole, nrmse_early, nrmse_middle, nrmse_late])

    # Boxplot
    plt.figure(figsize=(6, 4.5))
    plt.boxplot(nrmse_data, labels=labels, notch=False)
    plt.ylabel("NRMSE")
    plt.title("NRMSE across Segments (BSA)")
    plt.grid(True, axis="y", alpha=0.3)
    plt.tight_layout()
    if fig_out_dir:
        plt.savefig(os.path.join(fig_out_dir, "BSA_NRMSE_box.pdf"), dpi=300)
    plt.close()

    # Violin plot
    plt.figure(figsize=(6, 4.5))
    plt.violinplot(nrmse_data, showmeans=True, showmedians=True)
    plt.xticks([1, 2, 3, 4], labels)
    plt.ylabel("NRMSE")
    plt.title("NRMSE across Segments (Violin, BSA)")
    plt.grid(True, axis="y", alpha=0.3)
    plt.tight_layout()
    if fig_out_dir:
        plt.savefig(os.path.join(fig_out_dir, "BSA_NRMSE_violin.pdf"), dpi=300)
    plt.close()

    # ——MAPE Plots——
    mape_data = _safe_series_list([mape_whole, mape_early, mape_middle, mape_late])

    # Boxplot
    plt.figure(figsize=(6, 4.5))
    plt.boxplot(mape_data, labels=labels, notch=False)
    plt.ylabel("MAPE")
    plt.title("MAPE across Segments (BSA)")
    plt.grid(True, axis="y", alpha=0.3)
    plt.tight_layout()
    if fig_out_dir:
        plt.savefig(os.path.join(fig_out_dir, "BSA_MAPE_box.pdf"), dpi=300)
    plt.close()

    # Violin plot
    plt.figure(figsize=(6, 4.5))
    plt.violinplot(mape_data, showmeans=True, showmedians=True)
    plt.xticks([1, 2, 3, 4], labels)
    plt.ylabel("MAPE")
    plt.title("MAPE across Segments (Violin, BSA)")
    plt.grid(True, axis="y", alpha=0.3)
    plt.tight_layout()
    if fig_out_dir:
        plt.savefig(os.path.join(fig_out_dir, "BSA_MAPE_violin.pdf"), dpi=300)
    plt.close()

    if fig_out_dir:
        print(f"✅ Boxplots/Violin plots saved to: {fig_out_dir}")

    # Dump run logs
    dump_run_log(folder_path)

# ================== Program Entry ==================
if __name__ == "__main__":
    np.random.seed(RANDOM_SEED)
    if not folder_path:
        print("[Fatal Error] Please set 'folder_path' in Global Paths first.")
    else:
        run_batch(folder_path,
                  exclude=exclude_files,
                  split_ratio=split_ratio,
                  use_local_J0=use_local_J0_for_segments,
                  make_plots=make_plots)