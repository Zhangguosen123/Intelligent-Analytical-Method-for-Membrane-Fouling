import os
import re
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import r2_score

# ================== Global Configuration (Modify as Needed) ==================
# Set local paths (relative or absolute) before running
folder_path = r""  # e.g., r"./data/BSA" or r"C:\path\to\your\data"
save_csv = r""     # e.g., r"./results/BSA_eta_summary.csv" or r"C:\path\to\save\results.csv"

# Files to exclude (by filename substring), e.g.: ('BSA_data2.csv','BSA_data33.csv')
exclude_files = tuple()

# ——Group IDs to skip unconditionally——
SKIP_GROUP_IDS = {
    10, 101, 103, 104, 105, 106, 107, 108, 109, 11, 110, 117, 119, 120,
    121, 123, 124, 22, 52, 66
}

split_ratio = (0.25, 0.65)
use_local_J0_for_segments = True
make_plots = True

# ——Robust Fitting Options——
USE_LOG_FIT = True
USE_HUBER = True
HUBER_DELTA = 0.002
TRIM_TAIL_FRAC = 0.01

# ——GA Hyperparameters——
GA_POP = 80
GA_GEN = 150
GA_MUT = 0.10
GA_ELITE = 2
RANDOM_SEED = 42

# ——Regularization Strength for Segment Refitting——
SEG_LAMBDA = 1e-3

# ——Parameter Bounds and Scales——
BOUNDS = [(0, 1)] * 4 + [(0.05, 1)] * 2  # Ks,Kc,Kb,Ki,a,b
SPAN = np.array([hi - lo for (lo, hi) in BOUNDS], dtype=float)

# ——Numerical Safety Lower Bound——
EPS = 1e-12

# ——Whole-Segment R² Filter Threshold (Groups < this are skipped)——
R2_WHOLE_MIN = 0.0

# ================== Run Log Container ==================
run_records = []

def log_record(file, status, reason="", raw_n=np.nan, clean_n=np.nan, notes="", encoding="", t_col="", j_col=""):
    """Collect run records for single file"""
    run_records.append({
        "file": file,
        "status": status,     # "processed" / "skipped" / "error"
        "reason": reason,
        "raw_n": raw_n,
        "clean_n": clean_n,
        "encoding": encoding,
        "time_col": t_col,
        "flux_col": j_col,
        "notes": notes
    })

def dump_run_log(out_dir):
    """Save run log to txt/csv and print summary"""
    if not run_records:
        print("\n[Run Log] No records to write.")
        return
    
    log_txt = os.path.join(out_dir, "run_log.txt")
    log_csv = os.path.join(out_dir, "run_log.csv")
    
    # Print summary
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
    
    # Write txt
    with open(log_txt, "w", encoding="utf-8") as f:
        f.write("Status\tFile\tEncoding\tTimeCol\tFluxCol\tRawPoints\tCleanedPoints\tReason\tNotes\n")
        for r in run_records:
            f.write(f"{r['status']}\t{r['file']}\t{r['encoding']}\t{r['time_col']}\t{r['flux_col']}\t{r['raw_n']}\t{r['clean_n']}\t{r['reason']}\t{r['notes']}\n")
    
    # Write csv
    pd.DataFrame(run_records).to_csv(log_csv, index=False, encoding="utf-8-sig")
    print(f"[Run Log] Saved to: {log_txt}\n[Run Log] Saved to: {log_csv}")

# ================== Tools: Reading & Column Matching ==================
TIME_CANDIDATES = ["时间s", "时间", "Time", "time", "t", "T"]
FLUX_CANDIDATES = ["实际通量", "通量", "Flux", "flux", "J", "j"]

def try_read_csv(path):
    """Attempt to read csv with multiple encodings"""
    tried = ["utf-8-sig", "utf-8", "gbk"]
    last_e = None
    for enc in tried:
        try:
            df = pd.read_csv(path, encoding=enc)
            return df, enc
        except Exception as e:
            last_e = e
    raise last_e

def pick_column(cols, candidates):
    """Match candidate column names (ignore leading/trailing spaces)"""
    norm = {c.strip(): c for c in cols}
    for key in list(norm.keys()):
        norm[key.lower()] = norm[key]
    for cand in candidates:
        if cand in norm:
            return norm[cand]
        if cand.lower() in norm:
            return norm[cand.lower()]
    return None

# ================== 1) Model & Objective Function ==================
def stage1_model(params, t, J0, exp_floor=-50.0):
    """Unified model (Equation 8)"""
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
    expo = np.maximum(expo, exp_floor)
    term2 = np.exp(expo)
    term3 = base3 ** (-(1.0 - b))
    term4 = base4 ** (-(1.0 - a) / 2.0)

    J_pred = J0 * term1 * term2 * term3 * term4
    return np.maximum(J_pred, EPS)

def huber_loss(residual, delta):
    """Huber loss for robust fitting"""
    abs_r = np.abs(residual)
    quad = 0.5 * (abs_r ** 2)
    lin = delta * (abs_r - 0.5 * delta)
    return np.where(abs_r <= delta, quad, lin)

def objective(params, t, J_obs, J0):
    """Objective function for optimization"""
    J_pred = stage1_model(params, t, J0)
    mask = np.isfinite(J_obs) & np.isfinite(J_pred)
    y = J_obs[mask]
    yhat = J_pred[mask]
    
    if y.size == 0:
        return 1e9
    
    if USE_LOG_FIT:
        r = np.log(y + EPS) - np.log(yhat + EPS)
    else:
        r = y - yhat
    
    if USE_HUBER:
        return np.mean(huber_loss(r, HUBER_DELTA))
    else:
        return np.mean(r ** 2)

def objective_with_reg(params, t, J_obs, J0, p_whole, lam=SEG_LAMBDA):
    """Objective function with regularization for segment refitting"""
    loss_data = objective(params, t, J_obs, J0)
    diff = (np.array(params) - np.array(p_whole)) / (SPAN + 1e-12)
    loss_reg = lam * np.sum(diff ** 2)
    return loss_data + loss_reg

# ================== 2) Real-Coded Genetic Algorithm ==================
def genetic_algorithm(objective_fn, bounds, obj_args=()):
    """Genetic Algorithm for parameter optimization"""
    rng = np.random.default_rng(RANDOM_SEED)
    dim = len(bounds)
    pop = rng.random((GA_POP, dim))
    
    for i in range(dim):
        lo, hi = bounds[i]
        pop[:, i] = lo + pop[:, i] * (hi - lo)

    def fitness(ind):
        try:
            return float(objective_fn(ind, *obj_args))
        except Exception:
            return 1e9

    def select_tournament(pop, k=3):
        idx = rng.integers(0, len(pop), size=k)
        sc = np.array([fitness(pop[i]) for i in idx])
        return pop[idx[np.argmin(sc)]].copy()

    def mutate(ind):
        for i in range(dim):
            if rng.random() < GA_MUT:
                lo, hi = bounds[i]
                ind[i] += rng.normal(0, 0.1 * (hi - lo))
                ind[i] = np.clip(ind[i], lo, hi)
        return ind

    for _ in range(GA_GEN):
        scores = np.array([fitness(ind) for ind in pop])
        elite_idx = np.argsort(scores)[:GA_ELITE]
        new_pop = pop[elite_idx].copy()
        
        while len(new_pop) < GA_POP:
            p1, p2 = select_tournament(pop), select_tournament(pop)
            cut = rng.integers(1, len(bounds))
            child = np.concatenate([p1[:cut], p2[cut:]])
            child = mutate(child)
            new_pop = np.vstack([new_pop, child])
        
        pop = new_pop

    best = pop[np.argmin([fitness(ind) for ind in pop])]
    return best

def fit_stage1_ga(t, J_obs, J0):
    """Fit stage1 model using GA"""
    if len(t) < 10:
        return np.array([0.1, 0.1, 0.1, 0.1, 0.5, 0.5])
    obj_args = (t, J_obs, J0)
    return genetic_algorithm(objective, BOUNDS, obj_args=obj_args)

def fit_segment_ga_with_reg(t_rel, J_seg, J0_seg, p_whole, lam=SEG_LAMBDA):
    """Fit segment model with regularization"""
    obj_args = (t_rel, J_seg, J0_seg, p_whole, lam)
    return genetic_algorithm(objective_with_reg, BOUNDS, obj_args=obj_args)

# ================== 3) Mechanism Contribution Decomposition ==================
def mechanism_rates(params, t, J0):
    """Calculate mechanism rates (s1-s4)"""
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
    """Calculate mechanism contribution ratios (η1-η4) via integration"""
    Di = []
    for si in s_tuple:
        val = -np.trapz(si, t)
        Di.append(max(val, 0.0))
    Dsum = sum(Di) + 1e-15
    return np.array([d / Dsum for d in Di])

# ================== 4) Tools: Data Cleaning & Tail Trimming ==================
def clean_series(t, J, trim_tail_frac=TRIM_TAIL_FRAC):
    """Clean data (remove NaNs/Infs) and trim tail"""
    mask = np.isfinite(t) & np.isfinite(J)
    t = t[mask]
    J = J[mask]
    
    if len(t) == 0:
        return t, J
    
    if trim_tail_frac > 0:
        k = int(round(len(t) * (1.0 - trim_tail_frac)))
        k = max(k, 5)
        t = t[:k]
        J = J[:k]
    
    return t, J

def get_id(fname: str):
    """Extract group ID from filename"""
    m = re.search(r'数据(\d+)\.csv$', fname, flags=re.IGNORECASE)
    return int(m.group(1)) if m else None

# ================== 5) Batch Processing Main Workflow ==================
def run_batch():
    """Main function for batch processing"""
    if not folder_path:
        print("[Fatal Error] Please set 'folder_path' in Global Configuration first.")
        return

    # Generate file list
    try:
        file_list = sorted([f for f in os.listdir(folder_path)
                           if f.lower().endswith('.csv') and not any(x in f for x in exclude_files)])
    except Exception as e:
        print(f"[Fatal Error] Failed to list directory: {folder_path}, Error: {e}")
        return

    file_paths = [os.path.join(folder_path, f) for f in file_list]
    rows = []
    eta_whole_all = []
    eta_stage_all = {"EARLY": [], "MIDDLE": [], "LATE": []}

    for idx, path in enumerate(file_paths, 1):
        fname = os.path.basename(path)

        # ============ Reading Stage ============
        try:
            df, enc = try_read_csv(path)
        except Exception as e:
            print(f"[Error] Failed to read: {fname} | {e}")
            log_record(fname, "error", reason=f"read_csv failed: {e}")
            continue

        # Column matching
        t_col = pick_column(df.columns, TIME_CANDIDATES)
        j_col = pick_column(df.columns, FLUX_CANDIDATES)
        if t_col is None or j_col is None:
            print(f"[Skipped] {fname}: Missing required columns (Time/Flux)")
            log_record(fname, "skipped", reason="Missing columns", raw_n=len(df), encoding=enc)
            continue

        # Convert to numeric
        try:
            t_raw = pd.to_numeric(df[t_col], errors="coerce").values.astype(float)
            J_raw = pd.to_numeric(df[j_col], errors="coerce").values.astype(float)
        except Exception as e:
            print(f"[Skipped] {fname}: Failed to convert columns to numeric | {e}")
            log_record(fname, "skipped", reason="Column conversion failed", raw_n=len(df), encoding=enc, t_col=t_col, j_col=j_col)
            continue

        raw_n = len(t_raw)

        # ============ Data Cleaning ============
        t_all, J_all = clean_series(t_raw, J_raw, TRIM_TAIL_FRAC)
        clean_n = len(t_all)
        if clean_n < 5:
            print(f"[Skipped] {fname}: Cleaned points={clean_n} (<5)")
            log_record(fname, "skipped", reason="Insufficient cleaned points(<5)", raw_n=raw_n, clean_n=clean_n, encoding=enc, t_col=t_col, j_col=j_col)
            continue

        gid = get_id(fname) or idx
        print(f"[Processing] {fname} | Encoding={enc} | Raw={raw_n} Cleaned={clean_n} Trim={TRIM_TAIL_FRAC}")

        # ============ Skip List Check ============
        if gid in SKIP_GROUP_IDS:
            print(f"[Skipped] {fname}: Group ID={gid} in skip list")
            log_record(fname, "skipped", reason="In skip list", raw_n=raw_n, clean_n=clean_n,
                       encoding=enc, t_col=t_col, j_col=j_col, notes=f"GroupID={gid}")
            continue

        # Global J0
        J0_all = J_all[0]

        # ============ Whole-Segment Fitting ============
        try:
            params_whole = fit_stage1_ga(t_all, J_all, J0_all)
            J_pred_all = stage1_model(params_whole, t_all, J0_all)
            mask_r2_all = np.isfinite(J_all) & np.isfinite(J_pred_all)
            
            if not np.any(mask_r2_all):
                raise ValueError("All predictions are non-finite")
            
            r2_all = r2_score(J_all[mask_r2_all], J_pred_all[mask_r2_all])
        except Exception as e:
            print(f"[Error] Whole-segment fitting failed: {fname} | {e}")
            log_record(fname, "error", reason=f"Whole-segment fit failed: {e}", raw_n=raw_n, clean_n=clean_n, encoding=enc, t_col=t_col, j_col=j_col)
            continue

        # ============ R² Filter ============
        if r2_all < R2_WHOLE_MIN:
            print(f"[Skipped] {fname}: R²_whole={r2_all:.3f} (< {R2_WHOLE_MIN})")
            log_record(fname, "skipped", reason="R²_whole below threshold", raw_n=raw_n, clean_n=clean_n,
                       encoding=enc, t_col=t_col, j_col=j_col, notes=f"R²_whole={r2_all:.3f}")
            continue

        # Whole-segment contribution ratio
        try:
            s_tuple_all = mechanism_rates(params_whole, t_all, J0_all)
            eta_whole = shares_by_integral(t_all, s_tuple_all)
            
            if not np.all(np.isfinite(eta_whole)):
                raise ValueError("Non-finite contribution ratios")
            
            eta_whole_all.append(eta_whole)
        except Exception as e:
            print(f"[Error] Whole-segment ratio calculation failed: {fname} | {e}")
            log_record(fname, "error", reason=f"Whole-segment ratio failed: {e}", raw_n=raw_n, clean_n=clean_n, encoding=enc, t_col=t_col, j_col=j_col)
            continue

        # ============ Segment Division ============
        n = len(t_all)
        s1_idx = int(n * split_ratio[0])
        s2_idx = int(n * split_ratio[1])
        segments = {
            "EARLY": (t_all[:s1_idx], J_all[:s1_idx]),
            "MIDDLE": (t_all[s1_idx:s2_idx], J_all[s1_idx:s2_idx]),
            "LATE": (t_all[s2_idx:], J_all[s2_idx:])
        }

        eta_stage_this = {}
        r2_early = np.nan; r2_middle = np.nan; r2_late = np.nan
        adopted_early = False; adopted_middle = False; adopted_late = False
        p_early = [np.nan]*6; p_middle = [np.nan]*6; p_late = [np.nan]*6

        try:
            for name, (t_seg_raw, J_seg_raw) in segments.items():
                t_seg, J_seg = clean_series(t_seg_raw, J_seg_raw, trim_tail_frac=0.0)
                if len(t_seg) < 5:
                    eta_stage_this[name] = np.array([np.nan]*4)
                    continue

                t_rel = t_seg - t_seg[0]
                J0_seg = J_seg[0] if use_local_J0_for_segments else J0_all

                # Baseline R² (whole-segment parameters)
                J_pred_whole_seg = stage1_model(params_whole, t_rel, J0_seg)
                mask_r2 = np.isfinite(J_seg) & np.isfinite(J_pred_whole_seg)
                r2_whole_seg = r2_score(J_seg[mask_r2], J_pred_whole_seg[mask_r2]) if np.any(mask_r2) else np.nan

                # Segment refitting (with regularization)
                params_seg = fit_segment_ga_with_reg(t_rel, J_seg, J0_seg, params_whole)

                # Select optimal parameters
                J_pred_seg = stage1_model(params_seg, t_rel, J0_seg)
                mask_r2b = np.isfinite(J_seg) & np.isfinite(J_pred_seg)
                r2_seg = r2_score(J_seg[mask_r2b], J_pred_seg[mask_r2b]) if np.any(mask_r2b) else np.nan

                if np.isnan(r2_whole_seg) and not np.isnan(r2_seg):
                    use_params = params_seg; adopted = True; r2_use = r2_seg
                elif np.isnan(r2_seg):
                    use_params = params_whole; adopted = False; r2_use = r2_whole_seg
                else:
                    use_params = params_seg if r2_seg > r2_whole_seg else params_whole
                    adopted = r2_seg > r2_whole_seg
                    r2_use = r2_seg if r2_seg > r2_whole_seg else r2_whole_seg

                # Calculate segment contribution ratio
                s_tuple_seg = mechanism_rates(use_params, t_rel, J0_seg)
                eta_seg = shares_by_integral(t_rel, s_tuple_seg)
                eta_stage_all[name].append(eta_seg)
                eta_stage_this[name] = eta_seg

                # Record results
                if name == "EARLY":
                    r2_early = r2_use; adopted_early = adopted; p_early = list(use_params)
                elif name == "MIDDLE":
                    r2_middle = r2_use; adopted_middle = adopted; p_middle = list(use_params)
                elif name == "LATE":
                    r2_late = r2_use; adopted_late = adopted; p_late = list(use_params)

                # Plotting
                if make_plots:
                    J_pred_plot = stage1_model(use_params, t_rel, J0_seg)
                    mplot = np.isfinite(J_seg) & np.isfinite(J_pred_plot)
                    plt.figure(figsize=(6, 4))
                    plt.plot(t_seg[mplot], J_seg[mplot], 'bo', ms=3, label="Observed")
                    plt.plot(t_seg[mplot], J_pred_plot[mplot], 'g--', label=f"Fit (R²={r2_use:.3f})")
                    plt.title(f"Segment Fitting - Group {gid} ({name})" + (" [Refitted]" if adopted else " [Whole Params]"))
                    plt.xlabel("Time (s)"); plt.ylabel("Flux")
                    plt.legend(); plt.grid(True); plt.tight_layout()
                    plt.show(); plt.close()

        except Exception as e:
            print(f"[Error] Segment processing failed: {fname} | {e}")
            log_record(fname, "error", reason=f"Segment processing failed: {e}", raw_n=raw_n, clean_n=clean_n, encoding=enc, t_col=t_col, j_col=j_col)
            continue

        # Whole-segment plot
        if make_plots:
            plt.figure(figsize=(6, 4))
            plt.plot(t_all, J_all, 'bo', ms=3, label="Observed")
            plt.plot(t_all, J_pred_all, 'g--', label=f"Whole Fit (R²={r2_all:.3f})")
            plt.title(f"Whole-Segment Fitting - Group {gid}")
            plt.xlabel("Time (s)"); plt.ylabel("Flux")
            plt.legend(); plt.grid(True); plt.tight_layout()
            plt.show(); plt.close()

        # Compile result row
        row = {
            "group": fname,
            "group_id": gid,
            "encoding": enc,
            "time_col": t_col,
            "flux_col": j_col,
            "R2_whole": r2_all,
            "Ks": params_whole[0], "Kc": params_whole[1], "Kb": params_whole[2],
            "Ki": params_whole[3], "a": params_whole[4], "b": params_whole[5],
            "eta1_whole": eta_whole[0], "eta2_whole": eta_whole[1],
            "eta3_whole": eta_whole[2], "eta4_whole": eta_whole[3],
            "R2_early": r2_early, "R2_middle": r2_middle, "R2_late": r2_late,
            "adopt_refit_early": adopted_early,
            "adopt_refit_middle": adopted_middle,
            "adopt_refit_late": adopted_late,
            "Ks_early": p_early[0], "Kc_early": p_early[1], "Kb_early": p_early[2],
            "Ki_early": p_early[3], "a_early": p_early[4], "b_early": p_early[5],
            "Ks_middle": p_middle[0], "Kc_middle": p_middle[1], "Kb_middle": p_middle[2],
            "Ki_middle": p_middle[3], "a_middle": p_middle[4], "b_middle": p_middle[5],
            "Ks_late": p_late[0], "Kc_late": p_late[1], "Kb_late": p_late[2],
            "Ki_late": p_late[3], "a_late": p_late[4], "b_late": p_late[5],
            "use_log_fit": USE_LOG_FIT, "use_huber": USE_HUBER,
            "huber_delta": HUBER_DELTA, "trim_tail_frac": TRIM_TAIL_FRAC,
            "use_local_J0": use_local_J0_for_segments, "seg_lambda": SEG_LAMBDA,
            "r2_whole_min": R2_WHOLE_MIN
        }
        rows.append(row)

        # Log successful processing
        log_record(fname, "processed", raw_n=raw_n, clean_n=clean_n,
                   encoding=enc, t_col=t_col, j_col=j_col,
                   notes=f"R²_whole={r2_all:.3f}")

    # ——Print Average Contribution Ratios——
    if len(eta_whole_all) > 0:
        print("\n=== Average Contribution Ratios (Whole Segment) ===")
        eta_mean_whole = np.nanmean(np.vstack(eta_whole_all), axis=0)
        print(f"η1={eta_mean_whole[0]:.4f}, η2={eta_mean_whole[1]:.4f}, η3={eta_mean_whole[2]:.4f}, η4={eta_mean_whole[3]:.4f}")
    else:
        print("\nWhole-segment analysis: No valid results.")

    print("\n=== Average Contribution Ratios (Segments) ===")
    for name in ["EARLY", "MIDDLE", "LATE"]:
        arr = eta_stage_all[name]
        if len(arr) > 0:
            em = np.nanmean(np.vstack(arr), axis=0)
            print(f"{name}: η1={em[0]:.4f}, η2={em[1]:.4f}, η3={em[2]:.4f}, η4={em[3]:.4f}")
        else:
            print(f"{name}: No data")

    # ——Save Results CSV——
    if save_csv and rows:
        out_df = pd.DataFrame(rows)
        out_df.to_csv(save_csv, index=False, encoding="utf-8-sig")
        print(f"\nResults saved to: {save_csv}")

    # ——Dump Run Log——
    dump_run_log(folder_path)

# ================== Program Entry ==================
if __name__ == "__main__":
    np.random.seed(RANDOM_SEED)
    run_batch()