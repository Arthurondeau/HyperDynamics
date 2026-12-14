import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib as mpl
from matplotlib.ticker import MaxNLocator
from scipy import stats
import os, glob, pickle
from scipy.optimize import linear_sum_assignment
from scipy.cluster.hierarchy import linkage, leaves_list
from scipy.spatial.distance import cdist
from scipy.stats import ttest_1samp, sem

from pathlib import Path
import seaborn as sns
import json
# ---- LaTeX-style rendering ---------------------------------------------------
import matplotlib
matplotlib.use("pdf")
import matplotlib.ticker as ticker
import matplotlib.patches as patches
import matplotlib.ticker as mticker
from matplotlib.lines import Line2D
from matplotlib.path import Path as MplPath
from matplotlib.patches import Patch
from matplotlib.colors import to_rgb
from scipy.spatial.distance import jensenshannon
from scipy.optimize import linear_sum_assignment
from scipy.cluster.hierarchy import linkage, leaves_list


from src.utils.plots_utils import (
    print_combined_refinement_table,
    compute_within_K_redundancy_across_K
)


# Color palette — Okabe-Ito (colorblind-safe)
C_HMM   = "#0072B2"   # deep blue
C_SB    = "#737373"   # neutral dark grey
C_LAM   = "#D55E00"   # vermilion
C_SPINE = "#333333"   # softer than pure black
C_TRUE  = "#000000"   # annotation line


# Marker styling dictionary to pass into plot functions
MARKER_KW = {
    "markeredgecolor": "white",  
    "markeredgewidth": 1.5,      # Moved here to ensure it applies explicitly to your plot calls
    "zorder": 3                  
}

# Global typography and thickness settings for Nature Communications
plt.rcParams.update({
    # 1. Typography (Nature strict requirement: Arial or Helvetica)
    "font.family": "sans-serif",             
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"], 
    "mathtext.fontset": "stixsans",     # Forces math to use a sans-serif STIX variant
    
    # 2. Font Sizes (Massively inflated for 50% scale-down in a 2x2 grid)
    "font.size": 16,                    # Base font size
    "axes.labelsize": 18,               # X and Y axis labels (must be immediately legible)
    "axes.titlesize": 18,               # Subplot titles
    "axes.titleweight": "bold",         
    "xtick.labelsize": 15,              
    "ytick.labelsize": 15,              
    "legend.fontsize": 16,              # Inflated legend text
    "legend.title_fontsize": 16,        
    
    # 3. Line & Marker Thickness 
    "lines.linewidth": 3.0,             # Heavy data lines 
    "lines.markersize": 12,             # Massive markers to prevent them from disappearing
    
    # 4. Axes & Ticks (Thickened to match the heavy data lines)
    "axes.linewidth": 2.0,              # Heavy bounding box
    "xtick.major.width": 2.0,           
    "ytick.major.width": 2.0,           
    "xtick.major.size": 8,              # Longer ticks
    "ytick.major.size": 8,              
    
    # 5. Output Quality
    "figure.dpi": 500                   
})

def _load_S(pkl_path):
    try:
        import joblib
        res = joblib.load(pkl_path)
        return np.asarray(res["S"])
    except Exception:
        pass
    try:
        import torch
        res = torch.load(pkl_path, map_location="cpu", weights_only=False)
        S = res["S"]
        return S.detach().cpu().numpy() if hasattr(S, "detach") else np.asarray(S)
    except Exception:
        pass
    with open(pkl_path, "rb") as f:
        res = pickle.load(f)
    return np.asarray(res["S"])

def load_B_matrices_across_K(SEED_DIR, K_values, R=None, loader="aligned"):
    """
    Loads B, B_std, and k_folds for each K in K_values, ready to feed
    directly into compute_subset_fraction_across_K / plot_subset_fraction_across_K.

    loader="aligned" (default): uses aggregate_B_matrices_aligned(SEED_DIR, K, return_stack=True)
        -- matches what you're currently using for K=23.
    loader="folds": uses average_B_across_folds(SEED_DIR, K, R, return_stack=True)
        -- matches what you're currently using for K=15. Requires R.

    Returns
    -------
    B_list, B_std_list, k_folds_list, K_list
        All aligned 1:1, in the same order as K_values.
    """
    B_list, B_std_list, k_folds_list = [], [], []
    for K in K_values:
        if loader == "aligned":
            B, B_std, n_folds, _, _ = aggregate_B_matrices_aligned(SEED_DIR, K, return_stack=True)
        elif loader == "folds":
            if R is None:
                raise ValueError("R is required when loader='folds'")
            B, B_std, n_folds, _ = average_B_across_folds(SEED_DIR, K, R, return_stack=True)
        else:
            raise ValueError(f"Unknown loader: {loader!r}")

        # catch the K=23-only-had-15-rows bug immediately instead of silently
        assert B.shape[0] == K, (
            f"loaded B for K={K} has {B.shape[0]} rows -- shape mismatch, "
            f"check the loader/path for this K before proceeding"
        )
        B_list.append(B)
        B_std_list.append(B_std)
        k_folds_list.append(n_folds)
    return B_list, B_std_list, k_folds_list, list(K_values)

def _load_B(pkl_path):
    try:
        import joblib
        res = joblib.load(pkl_path)
        return np.asarray(res["B"])
    except Exception:
        pass
    try:
        import torch
        res = torch.load(pkl_path, map_location="cpu", weights_only=False)
        B = res["B"]
        return B.detach().cpu().numpy() if hasattr(B, "detach") else np.asarray(B)
    except Exception:
        pass
    with open(pkl_path, "rb") as f:
        res = pickle.load(f)
    return np.asarray(res["B"])

def _load_T(pkl_path):
    try:
        import joblib
        res = joblib.load(pkl_path)
        return np.asarray(res["T"])
    except Exception:
        pass
    try:
        import torch
        res = torch.load(pkl_path, map_location="cpu", weights_only=False)
        T = res["T"]
        return T.detach().cpu().numpy() if hasattr(T, "detach") else np.asarray(T)
    except Exception:
        pass
    with open(pkl_path, "rb") as f:
        res = pickle.load(f)
    return np.asarray(res["T"])


## Averaging for synthetic
def  _align_B_to_R(B, R):
    sim = B @ R.T
    b_idx, r_idx = linear_sum_assignment(-sim)
    perm = np.empty(R.shape[0], dtype=int)
    perm[r_idx] = b_idx
    return B[perm]


def _align_S_to_R(S, R, perm=None):
    """
    Aligns S (n_V, K) to a reference ordering R by permuting S's COLUMNS
    (states), mirroring _align_B_to_R's row-permutation of B. If perm is
    given (e.g. the permutation already computed for this fold's B via
    _align_B_to_R), it is reused directly -- this is the SAFER path, since
    S and B come from the same fold's fit and must share one consistent
    state permutation (see aggregate_S_and_B_matrices_aligned for why
    aligning S independently can produce a different permutation than B).
    If perm is not given, S is aligned independently against R using the
    same cost-matrix + Hungarian-assignment logic as _align_B_to_R.
    """
    if perm is not None:
        return S[:, perm]

    cost_matrix = cdist(R, S.T, metric='euclidean')  # R: (K, n_V)-shaped reference
    row_ind, col_ind = linear_sum_assignment(cost_matrix)
    return S[:, col_ind]

def average_S_across_folds(seed_dir, K, R, return_stack=False, perms=None):
    pattern = os.path.join(seed_dir, "*", f"K_{K}", "hmm_res.pkl")
    paths = sorted(glob.glob(pattern),
                   key=lambda p: int(os.path.basename(os.path.dirname(os.path.dirname(p)))))
    if not paths:
        raise FileNotFoundError(f"No folds matched {pattern}")
    aligned = []
    for i, p in enumerate(paths):
        S = _load_S(p)
        perm = perms[i] if perms is not None else None
        aligned.append(_align_S_to_R(S, R, perm=perm))
    stack = np.stack(aligned, axis=0)
    if return_stack:
        return stack.mean(axis=0), stack.std(axis=0, ddof=1), len(paths), stack
    return stack.mean(axis=0), stack.std(axis=0, ddof=1), len(paths)

def average_B_across_folds_old(seed_dir, K, R):
    pattern = os.path.join(seed_dir, "*", f"K_{K}", "hmm_res.pkl")
    paths = sorted(glob.glob(pattern),
                   key=lambda p: int(os.path.basename(os.path.dirname(os.path.dirname(p)))))
    if not paths:
        raise FileNotFoundError(f"No folds matched {pattern}")
    aligned = []
    for p in paths:
        B = _load_B(p)
        aligned.append(_align_B_to_R(B, R))
    stack = np.stack(aligned, axis=0)
    return stack.mean(axis=0), stack.std(axis=0, ddof=1), len(paths)


def _rowwise_cosine(A, C):
    num = (A * C).sum(axis=1)
    den = np.linalg.norm(A, axis=1) * np.linalg.norm(C, axis=1)
    return num / np.maximum(den, 1e-12)

def _cosine_across_folds(stack, gt):
    """stack: (n_folds, a, b) aligned with gt (a, b). Mean row-wise cosine per fold -> mean, std."""
    stack = np.asarray(stack, dtype=float)
    gt = np.asarray(gt, dtype=float)
    vals = np.array([_rowwise_cosine(M, gt).mean() for M in stack])
    return float(vals.mean()), float(vals.std(ddof=1))

def cosine_to_ground_truth(B_stack, S_stack, T_stack, B_gt, S_gt, T_gt):
    """
    Cosine similarity of each recovered matrix with its ground truth,
    mean and std across folds. All matrices are assumed already aligned.

    B_stack: (n_folds, E, V)   vs B_gt (n_gt, V)  = row-normalised R
    S_stack: (n_folds, V, E)   vs S_gt (V, n_gt)  = row-normalised W
    T_stack: (n_folds, E, E)   vs T_gt (n_gt, n_gt)

    If E > n_gt, only the first n_gt states are compared.
    """
    n_gt = B_gt.shape[0]
    B_stack = np.asarray(B_stack)[:, :n_gt, :]
    S_stack = np.asarray(S_stack)[:, :, :n_gt]
    T_stack = np.asarray(T_stack)[:, :n_gt, :n_gt]

    return {
        'B': _cosine_across_folds(B_stack, B_gt),
        'S': _cosine_across_folds(S_stack, S_gt),
        'T': _cosine_across_folds(T_stack, T_gt),
    }


def average_B_across_folds(seed_dir, K, R, return_stack=False):
    pattern = os.path.join(seed_dir, "*", f"K_{K}", "hmm_res.pkl")
    paths = sorted(glob.glob(pattern),
                   key=lambda p: int(os.path.basename(os.path.dirname(os.path.dirname(p)))))
    print('path',paths)
    if not paths:
        raise FileNotFoundError(f"No folds matched {pattern}")
    aligned = []
    for p in paths:
        B = _load_B(p)
        aligned.append(_align_B_to_R(B, R))
    stack = np.stack(aligned, axis=0)
    if return_stack:
        return stack.mean(axis=0), stack.std(axis=0, ddof=1), len(paths), stack
    return stack.mean(axis=0), stack.std(axis=0, ddof=1), len(paths)

def _align_T_to_T_g(T_fitted, T_g):
    """
    Align fitted T (E,E) to ground truth T_g (E,E) by finding the
    permutation of hyperedge indices that maximises overlap,
    then applying it to BOTH rows AND columns simultaneously.
    """
    sim = T_fitted @ T_g.T
    row_ind, col_ind = linear_sum_assignment(-sim)
    inv_perm = np.argsort(col_ind)
    return T_fitted[inv_perm][:, inv_perm]

def _load_hmm_res(pkl_path):
    """Tries joblib, torch, then pickle — same as _load_T but returns full dict."""
    try:
        import joblib
        return joblib.load(pkl_path)
    except Exception:
        pass
    try:
        import torch
        res = torch.load(pkl_path, map_location="cpu", weights_only=False)
        # Convert any tensors to numpy
        return {k: (v.detach().cpu().numpy() if hasattr(v, "detach") else v)
                for k, v in res.items()}
    except Exception:
        pass
    with open(pkl_path, "rb") as f:
        return pickle.load(f)



def aggregate_S_and_B_matrices_aligned(seed_dir, K, return_stack=False):
    """
    Loads S and B for each fold and aligns BOTH using a single permutation
    per fold (derived from B), so state indices stay consistent between
    the two matrices -- state e in the returned B_stack[:, e, :] and
    S_stack[:, :, e] refer to the SAME latent state.
    """
    pattern = os.path.join(seed_dir, "*", f"K_{K}", "hmm_res.pkl")
    paths = sorted(glob.glob(pattern),
                   key=lambda p: int(os.path.basename(os.path.dirname(os.path.dirname(p)))))

    if not paths:
        raise FileNotFoundError(f"No folds matched {pattern}")

    loaded_B = [_load_B(p) for p in paths]   # each (K, n_V)
    loaded_S = [_load_S(p) for p in paths]   # each (n_V, K)

    B_ref = loaded_B[0]
    S_ref = loaded_S[0]
    aligned_B = [B_ref]
    aligned_S = [S_ref]

    for i in range(1, len(loaded_B)):
        B_current = loaded_B[i]
        S_current = loaded_S[i]

        cost_matrix = cdist(B_ref, B_current, metric='euclidean')
        row_ind, col_ind = linear_sum_assignment(cost_matrix)  # ONE permutation

        aligned_B.append(B_current[col_ind, :])
        aligned_S.append(S_current[:, col_ind])  # same col_ind applied to S's columns

    B_stack = np.stack(aligned_B, axis=0)  # (n_folds, K, n_V)
    S_stack = np.stack(aligned_S, axis=0)  # (n_folds, n_V, K)

    B_mean, B_std = B_stack.mean(axis=0), B_stack.std(axis=0, ddof=1)
    S_mean, S_std = S_stack.mean(axis=0), S_stack.std(axis=0, ddof=1)

    if return_stack:
        return B_mean, B_std, S_mean, S_std, len(paths), B_stack, S_stack
    return B_mean, B_std, S_mean, S_std, len(paths)




def aggregate_S_matrices_aligned(seed_dir, K, return_stack=False, verbose=True,
                                  metric="euclidean"):
    """
    metric:
      "euclidean"      -> raw Euclidean distance between columns of S
                           (treats each state's V-length weight vector as
                           a point in R^V; no normalization needed).
      "jensenshannon"  -> Jensen-Shannon distance between columns of S,
                           AFTER renormalizing each column to sum to 1.
                           NOTE: unlike B, S's columns are NOT natively
                           probability distributions (S's ROWS sum to 1,
                           not its columns) -- renormalizing a column
                           changes what's being compared, from "this
                           state's raw per-vertex weight" to "this state's
                           relative emphasis across vertices, ignoring
                           overall scale". Decide if that's the comparison
                           you actually want before using this option.
    """
    if metric not in ("euclidean", "jensenshannon"):
        raise ValueError(f"metric must be 'euclidean' or 'jensenshannon', got {metric!r}")

    pattern = os.path.join(seed_dir, "*", f"K_{K}", "hmm_res.pkl")
    paths = sorted(glob.glob(pattern),
                   key=lambda p: int(os.path.basename(os.path.dirname(os.path.dirname(p)))))

    if not paths:
        raise FileNotFoundError(f"No folds matched {pattern}")

    loaded_S_matrices = [_load_S(p) for p in paths]

    # ── Defensive fix: impute degenerate (NaN/inf) rows to uniform 1/K ──
    for i, S in enumerate(loaded_S_matrices):
        bad_rows = np.where(np.isnan(S).any(axis=1) | np.isinf(S).any(axis=1))[0]
        if len(bad_rows) > 0:
            if verbose:
                print(f"WARNING: fold {i} ({paths[i]}) has {len(bad_rows)} "
                     f"degenerate S rows (indices {bad_rows.tolist()}); "
                     f"imputing to uniform 1/K.")
            K_local = S.shape[1]
            S[bad_rows, :] = 1.0 / K_local
        loaded_S_matrices[i] = S

    def _prep_for_metric(S):
        """Transposes to (K, V) for alignment; renormalizes columns if using JS."""
        St = S.T  # (K, V)
        if metric == "jensenshannon":
            St = np.clip(St, 0, None)
            col_sums = St.sum(axis=1, keepdims=True)
            if np.any(col_sums == 0):
                raise ValueError(
                    "One or more states have an all-zero weight vector across "
                    "vertices -- cannot renormalize for Jensen-Shannon distance."
                )
            St = St / col_sums
        return St

    S_ref = loaded_S_matrices[0]
    S_ref_metric = _prep_for_metric(S_ref)
    aligned_matrices = [S_ref]

    for i in range(1, len(loaded_S_matrices)):
        S_current = loaded_S_matrices[i]
        S_current_metric = _prep_for_metric(S_current)

        cost_matrix = cdist(S_ref_metric, S_current_metric, metric=metric)
        row_ind, col_ind = linear_sum_assignment(cost_matrix)
        S_aligned = S_current[:, col_ind]  # permute the ORIGINAL (unnormalized) S
        aligned_matrices.append(S_aligned)

    stack = np.stack(aligned_matrices, axis=0)  # (n_folds, n_V, K)

    if return_stack:
        return stack.mean(axis=0), stack.std(axis=0, ddof=1), len(paths), stack
    return stack.mean(axis=0), stack.std(axis=0, ddof=1), len(paths)



def aggregate_B_matrices_aligned(seed_dir, K, return_stack=True,
                                  n_refine_passes=3, ref_strategy="median_fold",
                                  metric="euclidean"):
    """
    Aligns per-fold B matrices under label-switching, using an iterative
    refinement scheme (Generalized-Procrustes-style) instead of a single
    fixed anchor.

    metric:
      "euclidean"      -> raw Euclidean distance between rows (treats B's
                           rows as points in R^V, ignores that they're
                           probability distributions)
      "jensenshannon"  -> Jensen-Shannon distance (sqrt of JS divergence),
                           a proper metric for comparing categorical
                           distributions. Rows are validated/renormalized
                           to sum to 1 before use, since JS is undefined
                           for arbitrary vectors.

    ref_strategy:
      "first_fold"   -> anchor = loaded_B_matrices[0]
      "median_fold"  -> anchor = the fold with the LOWEST total pairwise
                         distance to all other folds (more "central" than
                         an arbitrary first fold)
    """
    if metric not in ("euclidean", "jensenshannon"):
        raise ValueError(f"metric must be 'euclidean' or 'jensenshannon', got {metric!r}")

    pattern = os.path.join(seed_dir, "*", f"K_{K}", "hmm_res.pkl")
    paths = sorted(glob.glob(pattern),
                   key=lambda p: int(os.path.basename(os.path.dirname(os.path.dirname(p)))))
    if not paths:
        raise FileNotFoundError(f"No folds matched {pattern}")

    loaded_B_matrices = [_load_B(p) for p in paths]
    n_folds = len(loaded_B_matrices)

    if metric == "jensenshannon":
        loaded_B_matrices = [_validate_prob_rows(B) for B in loaded_B_matrices]

    def _align_all_to(ref, matrices):
        aligned = []
        costs = []
        for B in matrices:
            cost_matrix = cdist(ref, B, metric=metric)
            row_ind, col_ind = linear_sum_assignment(cost_matrix)
            aligned.append(B[col_ind, :])
            costs.append(cost_matrix[row_ind, col_ind].sum())
        return np.stack(aligned, axis=0), np.array(costs)

    # ── Choose initial reference ──
    if ref_strategy == "median_fold":
        pairwise_totals = np.zeros(n_folds)
        for i in range(n_folds):
            _, costs = _align_all_to(loaded_B_matrices[i], loaded_B_matrices)
            pairwise_totals[i] = costs.sum()
        ref_idx = int(np.argmin(pairwise_totals))
        B_ref = loaded_B_matrices[ref_idx]
        print(f"  Selected fold {ref_idx} as central reference "
              f"(lowest total pairwise {metric} alignment cost).")
    else:
        B_ref = loaded_B_matrices[0]

    # ── Iterative refinement: align to ref, update ref to the new mean, repeat ──
    stack, align_costs = _align_all_to(B_ref, loaded_B_matrices)
    for _ in range(n_refine_passes):
        B_ref = stack.mean(axis=0)
        if metric == "jensenshannon":
            B_ref = _validate_prob_rows(B_ref)  # renormalize after averaging
        stack, align_costs = _align_all_to(B_ref, loaded_B_matrices)

    print(f"  Final mean per-fold alignment cost ({metric}): "
          f"{align_costs.mean():.4f} (± {align_costs.std(ddof=1):.4f})")

    if return_stack:
        return stack.mean(axis=0), stack.std(axis=0, ddof=1), n_folds, stack, align_costs
    return stack.mean(axis=0), stack.std(axis=0, ddof=1), n_folds


def _validate_prob_rows(B, atol=1e-6):
    """
    Ensures each row of B is a valid probability distribution (non-negative,
    sums to 1) before using Jensen-Shannon distance -- cdist's 'jensenshannon'
    metric silently produces nonsense (NaNs or meaningless values) on rows
    that don't sum to 1 or contain negative entries.
    """
    B = np.asarray(B, dtype=float)
    if np.any(B < -atol):
        raise ValueError("B contains negative entries — not valid for Jensen-Shannon distance.")
    B = np.clip(B, 0, None)
    row_sums = B.sum(axis=1, keepdims=True)
    if np.any(np.abs(row_sums - 1.0) > 1e-3):
        # Renormalize rather than error, since averaging aligned matrices
        # across refinement passes can drift slightly off simplex.
        B = B / row_sums
    return B


def aggregate_T_matrices_aligned(seed_dir, K, return_stack=False,
                                  metric="euclidean"):
    """
    metric:
      "euclidean"      -> raw Euclidean distance between T's rows.
      "jensenshannon"  -> Jensen-Shannon distance between T's rows.
                           Valid directly here (no renormalization needed):
                           T's rows ARE proper probability distributions
                           by construction (each row = P(to-state | from-state),
                           sums to 1), unlike S's columns.

    IMPORTANT: unlike B (where only rows needed permuting) and S (where only
    columns needed permuting), T's rows AND columns both index the SAME K
    states -- so the recovered permutation must be applied to BOTH axes
    simultaneously (T[perm, :][:, perm]), not just one. Applying it to rows
    only (as in the original version) leaves the "to-state" axis in the
    wrong order relative to the newly-reordered "from-state" axis.
    """
    if metric not in ("euclidean", "jensenshannon"):
        raise ValueError(f"metric must be 'euclidean' or 'jensenshannon', got {metric!r}")

    pattern = os.path.join(seed_dir, "*", f"K_{K}", "hmm_res.pkl")
    paths = sorted(glob.glob(pattern),
                   key=lambda p: int(os.path.basename(os.path.dirname(os.path.dirname(p)))))

    if not paths:
        raise FileNotFoundError(f"No folds matched {pattern}")

    loaded_T_matrices = [_load_T(p) for p in paths]

    T_ref = loaded_T_matrices[0]
    aligned_matrices = [T_ref]

    for i in range(1, len(loaded_T_matrices)):
        T_current = loaded_T_matrices[i]

        cost_matrix = cdist(T_ref, T_current, metric=metric)
        row_ind, col_ind = linear_sum_assignment(cost_matrix)

        # Apply the SAME permutation to both rows and columns, since both
        # axes index the same K states.
        T_aligned = T_current[col_ind, :][:, col_ind]
        aligned_matrices.append(T_aligned)

    stack = np.stack(aligned_matrices, axis=0)

    if return_stack:
        return stack.mean(axis=0), stack.std(axis=0, ddof=1), len(paths), stack
    return stack.mean(axis=0), stack.std(axis=0, ddof=1), len(paths)

def nb_ci_old(mean, std, k, n_train, n_test, alpha=0.05):
    mean = np.asarray(mean, dtype=float)
    var = np.asarray(std, dtype=float) ** 2
    n_train = np.asarray(n_train, dtype=float)
    n_test = np.asarray(n_test, dtype=float)
    corrected_var = var * (1.0 / k + n_test / n_train)
    se = np.sqrt(corrected_var)
    tcrit = stats.t.ppf(1 - alpha / 2, df=k - 1)
    return mean - tcrit * se, mean + tcrit * se

def parse_fold_array(val):
    """Parse fold array from CSV — handles numpy array string format."""
    if isinstance(val, str):
        # Remove brackets and split
        val = val.strip().strip("[]")
        return np.array([float(x) for x in val.split()])
    return np.asarray(val)


def nb_ci_diff(mean_diff, std_diff, k, n_train, n_test, alpha=0.05):
    """Computes the Nadeau-Bengio corrected CI for the paired difference."""
    var = np.asarray(std_diff, dtype=float) ** 2
    corrected_var = var * (1.0 / k + n_test / n_train)
    se = np.sqrt(corrected_var)
    tcrit = stats.t.ppf(1 - alpha / 2, df=k - 1)
    return mean_diff - tcrit * se, mean_diff + tcrit * se

def _style_axes(ax1, ax2=None, c_lam=C_LAM, c_spine=C_SPINE):
    ax1.grid(False)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    
    for spine in ("bottom", "left"):
        ax1.spines[spine].set_color(c_spine)
    ax1.tick_params(axis="both", color=c_spine, labelcolor=c_spine)

    if ax2 is not None:
        ax2.grid(False)
        ax2.spines["top"].set_visible(False)
        ax1.spines["right"].set_visible(True) # Re-enable if twinx exists
        ax1.spines["right"].set_color(c_spine)
        
        ax2.spines["right"].set_color(c_lam)
        ax2.spines["bottom"].set_color(c_spine)
        ax2.spines["left"].set_color(c_spine)
        ax2.tick_params(axis="y", color=c_lam, labelcolor=c_lam)

def _annotate_true_k(ax, true_K, c=C_TRUE):
    ax.axvline(true_K, color=c, linestyle="--", linewidth=1.2, zorder=0, alpha=0.6)
    y_lo, y_hi = ax.get_ylim()
    y_pos = y_lo + 0.06 * (y_hi - y_lo)
    ax.text(
        true_K + 0.35, y_pos,
        f"$K = {true_K}$",
        color       = c,
        fontsize    = 12, # Harmonized annotation size
        rotation    = 90,
        va          = "bottom",
        ha          = "left",
        fontstyle   = "italic",
    )

def plot_report_empirical(df, true_K, title, out_path, n_folds=10, alpha=0.05,
                          include_markov_baselines=True):
    """
    include_markov_baselines=False → clean plot (HMM + SB)
    include_markov_baselines=True  → full plot with MC1 and MC2
    """
    df = df.sort_values("K").reset_index(drop=True)
    K  = df["K"].values

    if true_K == 45:
        bbox_to_anchor = (0.85, 0.03)
    else:
        bbox_to_anchor = (0.97, 0.03)

    # ── Dispersion bands ──
    hmm_lo = df["Mean_LL_HMM"] - df["Std_LL_HMM"]
    hmm_hi = df["Mean_LL_HMM"] + df["Std_LL_HMM"]

    fig, ax1 = plt.subplots(figsize=(7.5, 4.5), layout="constrained")

    # ── HMM ──
    ax1.plot(K, df["Mean_LL_HMM"], "o-", color=C_HMM,
             label="HMM", **MARKER_KW)
    ax1.fill_between(K, hmm_lo, hmm_hi, color=C_HMM, alpha=0.15, linewidth=0)

    # ── SB ──
    sb_lo = df["Mean_LL_SB"] - df["Std_LL_SB"]
    sb_hi = df["Mean_LL_SB"] + df["Std_LL_SB"]

    ax1.plot(K, df["Mean_LL_SB"], "s--", color=C_SB,
            label="Null Model (SB)", **MARKER_KW)
    ax1.fill_between(K, sb_lo, sb_hi, color=C_SB, alpha=0.15, linewidth=0)

    # ── MC1 & MC2 (optional) ──
    if include_markov_baselines:
        C_MC1 = "#2ca02c"
        C_MC2 = "#ff7f0e"
        mc1_lo = df["Mean_LL_MC1_a0_5"] - df["Std_LL_MC1_a0_5"]
        mc1_hi = df["Mean_LL_MC1_a0_5"] + df["Std_LL_MC1_a0_5"]
        mc2_lo = df["Mean_LL_MC2_a0_5"] - df["Std_LL_MC2_a0_5"]
        mc2_hi = df["Mean_LL_MC2_a0_5"] + df["Std_LL_MC2_a0_5"]

        ax1.plot(K, df["Mean_LL_MC1_a0_5"], "v-.", color=C_MC1,
                 label="MC1 (α=0.5)", **MARKER_KW)
        ax1.fill_between(K, mc1_lo, mc1_hi, color=C_MC1, alpha=0.12, linewidth=0)

        ax1.plot(K, df["Mean_LL_MC2_a0_5"], "D:", color=C_MC2,
                 label="MC2 (α=0.5)", **MARKER_KW)
        ax1.fill_between(K, mc2_lo, mc2_hi, color=C_MC2, alpha=0.12, linewidth=0)

    _style_axes(ax1)

    ax1.set_xlabel(r"Number of Hidden States ($K$)", labelpad=8)
    ax1.set_ylabel(r"Test Set Log-Likelihood ", labelpad=8)

    ax1.set_title(title, pad=14)
    ax1.set_xlim(K.min() - 0.5, K.max() + 0.5)
    ax1.set_xticks(K)

    h1, l1 = ax1.get_legend_handles_labels()
    ax1.legend(h1, l1,
               loc="lower right", bbox_to_anchor=bbox_to_anchor,
               ncol=1, frameon=True, framealpha=0.95,
               edgecolor=C_SPINE, fancybox=False,
               handlelength=2.0, handletextpad=0.6,
               borderpad=0.8, labelspacing=0.5)

    fig.canvas.draw()
    _annotate_true_k(ax1, true_K)

    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    print(f"saved → {out_path}")
    _save_alpha_csv(df, out_path)




def plot_bic_report_empirical(df, true_K, title, out_path=None, alpha=0.5,
                               include_markov_baselines=True,
                               fig=None, subplot_spec=None):
    """
    Updated for the new long-format BIC_statistics.csv:
        columns = model, K, alpha, n_params, n_obs, log_likelihood, BIC, delta_BIC
    Each model was fit ONCE on the full dataset (no k-fold), so there is no
    std anymore -- no fill_between bands. MC1/MC2 don't vary with K (single
    fit each), so they're drawn as horizontal reference lines rather than
    curves, both in the main axes and in the zoom insets.

    include_markov_baselines=False → clean 2-model BIC plot (HMM + SB only) + inset zoom
    include_markov_baselines=True  → full plot with MC1 (line) and MC2 (broken-axis top panel) + inset zoom

    Standalone mode: pass out_path, leave fig/subplot_spec=None.
    Panel mode: pass fig=<parent fig>, subplot_spec=<a SubplotSpec cell> (e.g. gs[0, 1]);
                nothing is saved, the built axis/axes are returned instead.
    """
    import matplotlib.ticker as ticker
    import matplotlib.gridspec as gridspec

    standalone = subplot_spec is None

    # ── Split the long-format df into per-model series ──
    hmm_df = df[df["model"] == "HMM"].sort_values("K")
    sb_df  = df[df["model"] == "SB"].sort_values("K")
    K = hmm_df["K"].values  # x-axis grid, driven by the K-swept models

    has_gt = "GT" in df["model"].unique()
    gt_df = df[df["model"] == "GT"].sort_values("K") if has_gt else None

    mc1_row = df[(df["model"] == "MC1") & (np.isclose(df["alpha"], alpha))]
    mc2_row = df[(df["model"] == "MC2") & (np.isclose(df["alpha"], alpha))]
    mc1_bic = float(mc1_row["BIC"].iloc[0]) if not mc1_row.empty else None
    mc2_bic = float(mc2_row["BIC"].iloc[0]) if not mc2_row.empty else None

    C_MC1 = "#2ca02c"
    C_MC2 = "#ff7f0e"

    # ── Compute y limits (no std to widen the band with anymore -- just the values) ──
    other_vals = np.concatenate([hmm_df["BIC"].values, sb_df["BIC"].values])
    if include_markov_baselines and mc1_bic is not None:
        other_vals = np.concatenate([other_vals, [mc1_bic]])
    if has_gt:
        other_vals = np.concatenate([other_vals, gt_df["BIC"].values])

    y_bot_min = other_vals.min() * 0.97
    y_bot_max = other_vals.max() * 1.03

    # ── Build figure/axes: standalone creates its own fig, panel mode nests into subplot_spec ──
    if include_markov_baselines and mc2_bic is not None:
        y_top_min = mc2_bic * 0.995
        y_top_max = mc2_bic * 1.005
        bot_range = y_bot_max - y_bot_min
        top_range = y_top_max - y_top_min
        ratio     = max(1, round(bot_range / top_range))

        if standalone:
            fig, (ax_top, ax_bot) = plt.subplots(
                2, 1, figsize=(7.5, 5.5), sharex=True,
                gridspec_kw={"height_ratios": [1, ratio], "hspace": 0.04},
                layout="constrained"
            )
        else:
            inner_gs = subplot_spec.subgridspec(2, 1, height_ratios=[1, ratio], hspace=0.04)
            ax_top = fig.add_subplot(inner_gs[0])
            ax_bot = fig.add_subplot(inner_gs[1], sharex=ax_top)

        axes_to_plot = [ax_top, ax_bot]
        ax_bot.set_xlim(K.min() - 0.5, K.max() + 0.5)
        ax_bot.set_xticks(K)

    else:
        if standalone:
            fig, ax_bot = plt.subplots(figsize=(7.5, 4.5), layout="constrained")
        else:
            ax_bot = fig.add_subplot(subplot_spec)
        ax_top = None
        axes_to_plot = [ax_bot]

        ax_ins = ax_bot.inset_axes([0.35, 0.68, 0.36, 0.36])
        ax_ins.set_clip_on(False)
        k_lo   = max(K.min(), true_K - 4)
        k_hi   = min(K.max(), true_K + 4)
        mask   = (K >= k_lo) & (K <= k_hi)
        K_zoom = K[mask]

        for bic_vals, color, marker, ls in [
            (hmm_df["BIC"].values[mask], C_HMM, "o", "-"),
            (sb_df["BIC"].values[mask],  C_SB,  "s", "--"),
        ]:
            ax_ins.plot(K_zoom, bic_vals, f"{marker}{ls}", color=color,
                        markersize=5, linewidth=2.0)

        ax_ins.axvline(true_K, color="red", linestyle="--",
                       linewidth=2.0, alpha=0.7)

        zoom_vals = np.concatenate([hmm_df["BIC"].values[mask], sb_df["BIC"].values[mask]])
        pad = (zoom_vals.max() - zoom_vals.min()) * 0.15 or zoom_vals.max() * 0.002
        ax_ins.set_ylim(zoom_vals.min() - pad, zoom_vals.max() + pad)
        ax_ins.set_xlim(k_lo - 0.5, k_hi + 0.5)
        ax_ins.set_xticks(K_zoom)
        ax_ins.yaxis.set_major_formatter(
            ticker.FuncFormatter(lambda x, _: f"{x/1e3:.1f}k"))
        ax_ins.yaxis.set_major_locator(
            ticker.MaxNLocator(nbins=3, prune="both"))
        ax_ins.tick_params(labelsize='x-small')
        ax_ins.set_title("Zoomed", fontsize='small', pad=3)
        ax_bot.indicate_inset_zoom(ax_ins, edgecolor="black", linewidth=1.5)

        ax_bot.set_xlim(K.min() - 0.5, K.max() + 0.5)
        ax_bot.set_xticks(_thin_ticks(K))
        _label_true_k(ax_bot, true_K)

    def _plot(ax, k_vals, bic_vals, color, marker, ls, label):
        ax.plot(k_vals, bic_vals, f"{marker}{ls}", color=color,
                label=label, **MARKER_KW)

    for ax in axes_to_plot:
        _plot(ax, hmm_df["K"].values, hmm_df["BIC"].values, C_HMM, "o", "-",  "HMM")
        _plot(ax, sb_df["K"].values,  sb_df["BIC"].values,  C_SB,  "s", "--", "Null Model (SB)")
        if include_markov_baselines:
            if mc1_bic is not None:
                ax.axhline(mc1_bic, color=C_MC1, linestyle="-.", linewidth=1.8,
                           label=f"MC1 (α={alpha})")
            if mc2_bic is not None:
                ax.axhline(mc2_bic, color=C_MC2, linestyle=":", linewidth=1.8,
                           label=f"MC2 (α={alpha})")
        if has_gt:
            _plot(ax, gt_df["K"].values, gt_df["BIC"].values, "black", "*", "-", "Ground Truth")

        ax.axvline(true_K, color="red", linestyle="--",
                   linewidth=2.5, alpha=0.7, label=f"Expected K={true_K}")

    # ── Y limits ──
    ax_bot.set_ylim(y_bot_min, y_bot_max)
    if include_markov_baselines and ax_top is not None:
        ax_top.set_ylim(y_top_min, y_top_max)
        ax_top.spines["bottom"].set_visible(False)
        ax_bot.spines["top"].set_visible(False)
        ax_top.tick_params(bottom=False)

        d = 0.015
        kw = dict(color="k", linewidth=2.0, clip_on=False)
        for ax, yside in [(ax_top, "bottom"), (ax_bot, "top")]:
            y = 0 if yside == "bottom" else 1
            for x in [0.0, 1.0]:
                ax.plot([x - d, x + d], [y - d, y + d],
                        transform=ax.transAxes, **kw)

        ax_top.yaxis.set_major_locator(ticker.FixedLocator([y_top_min, y_top_max]))
        ax_top.yaxis.set_major_formatter(
            ticker.FuncFormatter(lambda x, _: f"{x/1e3:.1f}k"))
        ax_top.tick_params(axis='y', pad=4)
        ax_top.set_title(title, pad=10)

        # ── Inset ──
        ax_ins = ax_bot.inset_axes([0.62, 0.68, 0.36, 0.36])
        ax_ins.set_clip_on(False)
        k_lo   = max(K.min(), true_K - 4)
        k_hi   = min(K.max(), true_K + 4)
        mask   = (K >= k_lo) & (K <= k_hi)
        K_zoom = K[mask]

        for bic_vals, color, marker, ls in [
            (hmm_df["BIC"].values[mask], C_HMM, "o", "-"),
            (sb_df["BIC"].values[mask],  C_SB,  "s", "--"),
        ]:
            ax_ins.plot(K_zoom, bic_vals, f"{marker}{ls}", color=color,
                        markersize=5, linewidth=2.0)
        if mc1_bic is not None:
            ax_ins.axhline(mc1_bic, color=C_MC1, linestyle="-.", linewidth=1.4)

        ax_ins.axvline(true_K, color="red", linestyle="--",
                       linewidth=2.0, alpha=0.7)

        zoom_vals = np.concatenate([hmm_df["BIC"].values[mask], sb_df["BIC"].values[mask]])
        if mc1_bic is not None:
            zoom_vals = np.concatenate([zoom_vals, [mc1_bic]])
        pad = (zoom_vals.max() - zoom_vals.min()) * 0.15 or zoom_vals.max() * 0.002
        ax_ins.set_ylim(zoom_vals.min() - pad, zoom_vals.max() + pad)
        ax_ins.set_xlim(k_lo - 0.5, k_hi + 0.5)
        ax_ins.set_xticks(K_zoom)
        ax_ins.yaxis.set_major_formatter(
            ticker.FuncFormatter(lambda x, _: f"{x/1e3:.1f}k"))
        ax_ins.yaxis.set_major_locator(ticker.MaxNLocator(nbins=3, prune="both"))
        ax_ins.tick_params(labelsize='x-small')
        ax_ins.set_title("Zoomed", fontsize='small', pad=2)
        ax_bot.indicate_inset_zoom(ax_ins, edgecolor="black", linewidth=1.5)

    else:
        ax_bot.set_title(title, pad=10)

    # ── Formatters ──
    fmt = ticker.FuncFormatter(lambda x, _: f"{x/1e3:.1f}k")
    ax_bot.yaxis.set_major_formatter(fmt)
    ax_bot.yaxis.set_major_locator(ticker.MaxNLocator(nbins=5, prune="both"))
    ax_bot.set_xlabel(r"Number of Hidden States ($K$)", labelpad=8)

    if standalone:
        fig.text(0.01, 0.5, r"BIC (lower is better)", va="center", rotation="vertical")
    else:
        ax_bot.set_ylabel(r"BIC (lower is better)", labelpad=8)

    # No per-axis legend in panel mode — the shared panel legend handles it
    if standalone:
        h, l = ax_bot.get_legend_handles_labels()
        ax_bot.legend(h, l, loc="upper right", frameon=True, framealpha=0.95,
                      edgecolor=C_SPINE, fancybox=False,
                      handlelength=2.0, handletextpad=0.6,
                      borderpad=0.8, labelspacing=0.4)

    _style_axes(ax_bot)
    if ax_top is not None:
        _style_axes(ax_top)

    if standalone:
        fig.savefig(out_path, bbox_inches="tight")
        plt.close(fig)
        print(f"saved → {out_path}")

    return (ax_top, ax_bot) if include_markov_baselines else ax_bot

def plot_bic_report_empirical_k_folds(df, true_K, title, out_path=None, n_folds=10,
                               include_markov_baselines=True,
                               fig=None, subplot_spec=None):
    """
    include_markov_baselines=False → clean 2-model BIC plot (HMM + SB only) + inset zoom
    include_markov_baselines=True  → full plot with MC1 and MC2, broken y-axis + inset zoom

    Standalone mode: pass out_path, leave fig/subplot_spec=None.
    Panel mode: pass fig=<parent fig>, subplot_spec=<a SubplotSpec cell> (e.g. gs[0, 1]);
                nothing is saved, the built axis/axes are returned instead.
    """
    import matplotlib.ticker as ticker
    import matplotlib.gridspec as gridspec

    standalone = subplot_spec is None

    df  = df.sort_values("K").reset_index(drop=True)
    K   = df["K"].values
    C_MC1 = "#2ca02c"
    C_MC2 = "#ff7f0e"

    # ── Compute y limits ──
    other_cols = ["Mean_BIC_HMM", "Mean_BIC_SB"]
    std_cols   = ["Std_BIC_HMM",  "Std_BIC_SB"]
    if include_markov_baselines:
        other_cols += ["Mean_BIC_MC1_a0_5"]
        std_cols   += ["Std_BIC_MC1_a0_5"]
    if "Mean_BIC_GT" in df.columns:
        other_cols.append("Mean_BIC_GT")

    other_vals = np.concatenate([df[c].values for c in other_cols])
    other_stds = np.concatenate([df[c].values for c in std_cols])

    y_bot_min = (other_vals - other_stds).min() * 0.97
    y_bot_max = (other_vals + other_stds).max() * 1.03

    # ── Build figure/axes: standalone creates its own fig, panel mode nests into subplot_spec ──
    if include_markov_baselines:
        mc2_vals  = df["Mean_BIC_MC2_a0_5"].values
        y_top_min = mc2_vals.min() * 0.995
        y_top_max = mc2_vals.max() * 1.005
        bot_range = y_bot_max - y_bot_min
        top_range = y_top_max - y_top_min
        ratio     = max(1, round(bot_range / top_range))

        if standalone:
            fig, (ax_top, ax_bot) = plt.subplots(
                2, 1, figsize=(7.5, 5.5), sharex=True,
                gridspec_kw={"height_ratios": [1, ratio], "hspace": 0.04},
                layout="constrained"
            )
        else:
            inner_gs = subplot_spec.subgridspec(2, 1, height_ratios=[1, ratio], hspace=0.04)
            ax_top = fig.add_subplot(inner_gs[0])
            ax_bot = fig.add_subplot(inner_gs[1], sharex=ax_top)

        axes_to_plot = [ax_top, ax_bot]
        ax_bot.set_xlim(K.min() - 0.5, K.max() + 0.5)
        ax_bot.set_xticks(K)

    else:
        if standalone:
            fig, ax_bot = plt.subplots(figsize=(7.5, 4.5), layout="constrained")
        else:
            ax_bot = fig.add_subplot(subplot_spec)
        ax_top = None
        axes_to_plot = [ax_bot]

        ax_ins = ax_bot.inset_axes([0.35, 0.68, 0.36, 0.36])
        ax_ins.set_clip_on(False)
        k_lo   = max(K.min(), true_K - 4)
        k_hi   = min(K.max(), true_K + 4)
        mask   = (K >= k_lo) & (K <= k_hi)
        K_zoom = K[mask]

        for mean_col, std_col, color, marker, ls in [
            ("Mean_BIC_HMM", "Std_BIC_HMM", C_HMM, "o", "-"),
            ("Mean_BIC_SB",  "Std_BIC_SB",  C_SB,  "s", "--"),
        ]:
            vals = df[mean_col].values[mask]
            stds = df[std_col].values[mask]
            ax_ins.plot(K_zoom, vals, f"{marker}{ls}", color=color,
                        markersize=5, linewidth=2.0)
            ax_ins.fill_between(K_zoom, vals - stds, vals + stds,
                                color=color, alpha=0.12, linewidth=0)

        ax_ins.axvline(true_K, color="red", linestyle="--",
                       linewidth=2.0, alpha=0.7)

        zoom_vals = np.concatenate([
            df["Mean_BIC_HMM"].values[mask],
            df["Mean_BIC_SB"].values[mask],
        ])
        zoom_stds = np.concatenate([
            df["Std_BIC_HMM"].values[mask],
            df["Std_BIC_SB"].values[mask],
        ])
        ax_ins.set_ylim((zoom_vals - zoom_stds).min() * 0.998,
                        (zoom_vals + zoom_stds).max() * 1.002)
        ax_ins.set_xlim(k_lo - 0.5, k_hi + 0.5)
        ax_ins.set_xticks(K_zoom)
        ax_ins.yaxis.set_major_formatter(
            ticker.FuncFormatter(lambda x, _: f"{x/1e3:.1f}k"))
        ax_ins.yaxis.set_major_locator(
            ticker.MaxNLocator(nbins=3, prune="both"))
        ax_ins.tick_params(labelsize='x-small')
        ax_ins.set_title("Zoomed", fontsize='small', pad=3)
        ax_bot.indicate_inset_zoom(ax_ins, edgecolor="black", linewidth=1.5)

        ax_bot.set_xlim(K.min() - 0.5, K.max() + 0.5)
        ax_bot.set_xticks(_thin_ticks(K))
        _label_true_k(ax_bot, true_K)

    def _plot(ax, mean_col, std_col, color, marker, ls, label):
        lo = df[mean_col] - df[std_col]
        hi = df[mean_col] + df[std_col]
        ax.plot(K, df[mean_col], f"{marker}{ls}", color=color,
                label=label, **MARKER_KW)
        ax.fill_between(K, lo, hi, color=color, alpha=0.12, linewidth=0)

    for ax in axes_to_plot:
        _plot(ax, "Mean_BIC_HMM", "Std_BIC_HMM", C_HMM, "o", "-",  "HMM")
        _plot(ax, "Mean_BIC_SB",  "Std_BIC_SB",  C_SB,  "s", "--", "Null Model (SB)")
        if include_markov_baselines:
            _plot(ax, "Mean_BIC_MC1_a0_5", "Std_BIC_MC1_a0_5", C_MC1, "v", "-.", "MC1 (α=0.5)")
            _plot(ax, "Mean_BIC_MC2_a0_5", "Std_BIC_MC2_a0_5", C_MC2, "D", ":",  "MC2 (α=0.5)")
        if "Mean_BIC_GT" in df.columns:
            _plot(ax, "Mean_BIC_GT", "Std_BIC_GT", "black", "*", "-", "Ground Truth")

        ax.axvline(true_K, color="red", linestyle="--",
                   linewidth=2.5, alpha=0.7, label=f"Expected K={true_K}")

    # ── Y limits ──
    ax_bot.set_ylim(y_bot_min, y_bot_max)
    if include_markov_baselines and ax_top is not None:
        ax_top.set_ylim(y_top_min, y_top_max)
        ax_top.spines["bottom"].set_visible(False)
        ax_bot.spines["top"].set_visible(False)
        ax_top.tick_params(bottom=False)

        d = 0.015
        kw = dict(color="k", linewidth=2.0, clip_on=False)
        for ax, yside in [(ax_top, "bottom"), (ax_bot, "top")]:
            y = 0 if yside == "bottom" else 1
            for x in [0.0, 1.0]:
                ax.plot([x - d, x + d], [y - d, y + d],
                        transform=ax.transAxes, **kw)

        ax_top.yaxis.set_major_locator(ticker.FixedLocator(
            [mc2_vals.min(), mc2_vals.max()]))
        ax_top.yaxis.set_major_formatter(
            ticker.FuncFormatter(lambda x, _: f"{x/1e3:.1f}k"))
        ax_top.tick_params(axis='y', pad=4)
        ax_top.set_title(title, pad=10)

        # ── Inset ──
        ax_ins = ax_bot.inset_axes([0.62, 0.68, 0.36, 0.36])
        ax_ins.set_clip_on(False)
        k_lo   = max(K.min(), true_K - 4)
        k_hi   = min(K.max(), true_K + 4)
        mask   = (K >= k_lo) & (K <= k_hi)
        K_zoom = K[mask]

        for mean_col, std_col, color, marker, ls in [
            ("Mean_BIC_HMM",      "Std_BIC_HMM",      C_HMM, "o", "-"),
            ("Mean_BIC_SB",       "Std_BIC_SB",       C_SB,  "s", "--"),
            ("Mean_BIC_MC1_a0_5", "Std_BIC_MC1_a0_5", C_MC1, "v", "-."),
        ]:
            vals = df[mean_col].values[mask]
            stds = df[std_col].values[mask]
            ax_ins.plot(K_zoom, vals, f"{marker}{ls}", color=color,
                        markersize=5, linewidth=2.0)
            ax_ins.fill_between(K_zoom, vals - stds, vals + stds,
                                color=color, alpha=0.12, linewidth=0)

        ax_ins.axvline(true_K, color="red", linestyle="--",
                       linewidth=2.0, alpha=0.7)
        zoom_vals = np.concatenate([df[c].values[mask] for c in
                                    ["Mean_BIC_HMM", "Mean_BIC_SB", "Mean_BIC_MC1_a0_5"]])
        zoom_stds = np.concatenate([df[c].values[mask] for c in
                                    ["Std_BIC_HMM", "Std_BIC_SB", "Std_BIC_MC1_a0_5"]])
        ax_ins.set_ylim((zoom_vals - zoom_stds).min() * 0.998,
                        (zoom_vals + zoom_stds).max() * 1.002)
        ax_ins.set_xlim(k_lo - 0.5, k_hi + 0.5)
        ax_ins.set_xticks(K_zoom)
        ax_ins.yaxis.set_major_formatter(
            ticker.FuncFormatter(lambda x, _: f"{x/1e3:.1f}k"))
        ax_ins.yaxis.set_major_locator(ticker.MaxNLocator(nbins=3, prune="both"))
        ax_ins.tick_params(labelsize='x-small')
        ax_ins.set_title("Zoomed", fontsize='small', pad=2)
        ax_bot.indicate_inset_zoom(ax_ins, edgecolor="black", linewidth=1.5)

    else:
        ax_bot.set_title(title, pad=10)

    # ── Formatters ──
    fmt = ticker.FuncFormatter(lambda x, _: f"{x/1e3:.1f}k")
    ax_bot.yaxis.set_major_formatter(fmt)
    ax_bot.yaxis.set_major_locator(ticker.MaxNLocator(nbins=5, prune="both"))
    ax_bot.set_xlabel(r"Number of Hidden States ($K$)", labelpad=8)

    if standalone:
        fig.text(0.01, 0.5, r"BIC (lower is better)", va="center", rotation="vertical")
    else:
        ax_bot.set_ylabel(r"BIC (lower is better)", labelpad=8)

    # No per-axis legend in panel mode — the shared panel legend handles it
    if standalone:
        h, l = ax_bot.get_legend_handles_labels()
        ax_bot.legend(h, l, loc="upper right", frameon=True, framealpha=0.95,
                      edgecolor=C_SPINE, fancybox=False,
                      handlelength=2.0, handletextpad=0.6,
                      borderpad=0.8, labelspacing=0.4)

    _style_axes(ax_bot)
    if ax_top is not None:
        _style_axes(ax_top)

    if standalone:
        fig.savefig(out_path, bbox_inches="tight")
        plt.close(fig)
        print(f"saved → {out_path}")

    return (ax_top, ax_bot) if include_markov_baselines else ax_bot
def _build_legend_handles_empirical(include_gt=True, include_true_k=True,
                          include_markov_baselines=True,
                          include_membership_legend=True):
    C_MC1, C_MC2 = "#2ca02c", "#ff7f0e"
    C_PRIMARY = "#D55E00"  # vermillion, was 'red'
    C_MEMBER   = "#009E73"  # bluish-green (Okabe-Ito), was '#2ca02c' pure green
    edge_kw = dict(markeredgecolor=MARKER_KW["markeredgecolor"],
                   markeredgewidth=MARKER_KW["markeredgewidth"])

    handles = [
        Line2D([0], [0], color=C_HMM, lw=3.0, marker='o', markersize=10,
               markerfacecolor=C_HMM, label='HMM', **edge_kw),
        Line2D([0], [0], color=C_SB, lw=3.0, marker='s', markersize=10,
               markerfacecolor=C_SB, linestyle='--', label='Null Model (SB)', **edge_kw),
    ]
    if include_gt:
        handles.append(Line2D([0], [0], color=C_TRUE, lw=3.0, marker='x',
                              markersize=1, linestyle='--', label='Ground Truth'))
    if include_true_k:
        handles.append(Line2D([0], [0], color='red', lw=2.5, linestyle='--',
                              alpha=0.7, label='Ceiling K'))

    if include_markov_baselines:
        handles += [
            Line2D([0], [0], color=C_MC1, lw=3.0, marker='v', markersize=6,
                   markerfacecolor=C_MC1, linestyle='-.', label='MC1 (α=0.5)', **edge_kw),
            Line2D([0], [0], color=C_MC2, lw=3.0, marker='D', markersize=6,
                   markerfacecolor=C_MC2, linestyle=':', label='MC2 (α=0.5)', **edge_kw),
        ]

    if include_membership_legend:
        handles += [
            Patch(facecolor='none', edgecolor=C_PRIMARY, linewidth=2.5,
                 label='Primary group'),
            Patch(facecolor='none', edgecolor=C_MEMBER, linewidth=1.5,
                 label='Group membership'),
            Patch(facecolor='none', edgecolor='black', linewidth=2, linestyle='--',
                 label='Fail Assignment'),
        ]
    return handles

def _build_legend_handles(include_gt=True, include_true_k=True,
                          include_markov_baselines=True, include_gt_boxes=False):
    C_MC1, C_MC2 = "#2ca02c", "#ff7f0e"
    C_GT_BOX = "#D55E00"  # vermillion, matches the ground-truth overlay boxes in panel c
    edge_kw = dict(markeredgecolor=MARKER_KW["markeredgecolor"],
                   markeredgewidth=MARKER_KW["markeredgewidth"])

    handles = [
        Line2D([0], [0], color=C_HMM, lw=3.0, marker='o', markersize=10,
               markerfacecolor=C_HMM, label='HMM', **edge_kw),
        Line2D([0], [0], color=C_SB, lw=3.0, marker='s', markersize=10,
               markerfacecolor=C_SB, linestyle='--', label='Null Model (SB)', **edge_kw),
    ]
    if include_gt:
        handles.append(Line2D([0], [0], color=C_TRUE, lw=3.0, marker='x',
                              markersize=1, linestyle='--', label='Ground Truth'))
    if include_true_k:
        handles.append(Line2D([0], [0], color='red', lw=2.5, linestyle='--',
                              alpha=0.7, label='True K'))
    if include_markov_baselines:
        handles += [
            Line2D([0], [0], color=C_MC1, lw=3.0, marker='v', markersize=6,
                   markerfacecolor=C_MC1, linestyle='-.', label='MC1 (α=0.5)', **edge_kw),
            Line2D([0], [0], color=C_MC2, lw=3.0, marker='D', markersize=6,
                   markerfacecolor=C_MC2, linestyle=':', label='MC2 (α=0.5)', **edge_kw),
        ]
    if include_gt_boxes:
        handles.append(Patch(facecolor='none', edgecolor=C_GT_BOX, linewidth=2.0,
                             label='True Hyperedge Membership'))
    return handles


def generate_standalone_horizontal_legend(out_path="horizontal_legend.png",
                                          include_markov_baselines=True,
                                          include_gt=True, include_true_k=True):
    handles = _build_legend_handles(include_gt, include_true_k, include_markov_baselines)
    ncol    = len(handles)
    figsize = (max(8, ncol * 2.5), 1.2)

    fig, ax = plt.subplots(figsize=figsize)
    ax.axis('off')
    ax.legend(handles=handles, loc='center', ncol=ncol, frameon=False,
              fontsize=plt.rcParams["legend.fontsize"],
              handlelength=2.5, columnspacing=1.5)
    fig.savefig(out_path, dpi=plt.rcParams["figure.dpi"], bbox_inches='tight', pad_inches=0.05)
    print(f"Legend saved to {out_path}")
    plt.close(fig)


def _label_true_k(ax, true_K):
    ax.text(true_K, 1.06, f"K={true_K}",
            transform=ax.get_xaxis_transform(),
            color="red", fontsize=8, ha="center", va="top")
    
def _thin_ticks(K, max_ticks=10):
    """Uniform integer ticks anchored at K=1, so spacing is visually even."""
    K = np.asarray(K)
    k_min, k_max = int(K.min()), int(K.max())

    # Determine a "nice" step using the locator, then re-anchor the grid at k_min
    locator = mticker.MaxNLocator(nbins=max_ticks, integer=True)
    raw_ticks = locator.tick_values(k_min, k_max)
    if len(raw_ticks) >= 2:
        step = int(round(np.median(np.diff(raw_ticks))))
    else:
        step = 1
    step = max(1, step)

    ticks = np.arange(k_min, k_max + 1, step)
    if ticks[-1] != k_max:
        ticks = np.append(ticks, k_max)
    return ticks

PANEL_RC = {
    "font.size": 11,
    "axes.labelsize": 12,
    "axes.titlesize": 12,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "legend.fontsize": 10.5,
    "lines.linewidth": 2.0,
    "lines.markersize": 6.5,
    "axes.linewidth": 1.2,
    "xtick.major.width": 1.2,
    "ytick.major.width": 1.2,
    "xtick.major.size": 4.0,
    "ytick.major.size": 4.0,
}

def plot_full_panel(df, bic_df, true_K, B_mean, R, out_path,
                    title_b=r"",
                    include_markov_baselines=True, include_gt=True):
    mm = 1 / 25.4
    with plt.rc_context(PANEL_RC):
        fig = plt.figure(figsize=(210 * mm, 210 * mm), layout="constrained")
        fig.get_layout_engine().set(w_pad=0.04, h_pad=0.03, wspace=0.04, hspace=0.03)

        # Row 0: panels a and b | Row 1: legend (middle) | Row 2: panel c
        gs = fig.add_gridspec(nrows=3, ncols=2, height_ratios=[0.95, 0.12, 2.15])
        ax_ll1 = fig.add_subplot(gs[0, 0])
        ax_bic = fig.add_subplot(gs[0, 1])
        ax_leg = fig.add_subplot(gs[1, :])
        ax_b   = fig.add_subplot(gs[2, :])
        ax_leg.axis('off')

        ax_ll1 = plot_report(df, true_K, title="", ax1=ax_ll1,
                             include_markov_baselines=include_markov_baselines)
        ax_bic = plot_bic_report(bic_df, true_K, title="", ax=ax_bic,
                                 include_markov_baselines=include_markov_baselines)
        ax_b = plot_avg_B_with_ground_truth(B_mean, R, ax=ax_b, title=title_b)
        ax_b.set_box_aspect(None)
        ax_b.set_aspect('auto')

        K_TICKS = [1, 5, 9, 13, 17, 21, 25]
        #K_TICKS = [1, 5, 9, 13, 17, 21, 25, 29, 33, 37, 41, 45, 49]
        for ax in (ax_ll1, ax_bic):
            ax.set_xticks(K_TICKS)
            ax.set_xticklabels([str(k) for k in K_TICKS])

        ax_ll1.set_title('a', loc='left', fontsize=13, fontweight='bold')
        ax_bic.set_title('b', loc='left', fontsize=13, fontweight='bold')
        ax_b.set_title('c',   loc='left', fontsize=13, fontweight='bold')

        handles = _build_legend_handles(include_gt=include_gt, include_true_k=True,
                                        include_markov_baselines=include_markov_baselines,
                                        include_gt_boxes=True)
        ax_leg.legend(handles=handles, loc='lower center', bbox_to_anchor=(0.5, -0.1),
                    ncol=len(handles), frameon=False,
                    handlelength=1.6, columnspacing=0.9, handletextpad=0.4,
                    fontsize=9.5)

        fig.savefig(out_path, bbox_inches="tight", dpi=600)
        plt.close(fig)
        print(f"saved → {out_path}")


def _thin_to_actual_points(K_arr, max_ticks=4):
    """Pick a subset of the ACTUAL K values present (not arbitrary round
    numbers), always including first and last, evenly spaced by index."""
    K_arr = np.asarray(sorted(set(K_arr)))
    if len(K_arr) <= max_ticks:
        return K_arr
    idx = np.linspace(0, len(K_arr) - 1, max_ticks).round().astype(int)
    idx = sorted(set(idx))
    return K_arr[idx]


def _add_flat_zoom_inset(ax, K, series, zoom_k_min, zoom_k_max,
                         anchor=(0.42, 0.12, 1.2, 0.42), yscale=None,
                         pad_frac=0.15, sci_notation=False,
                         sci_exponent=3, sci_decimals=0):
    ax_ins = ax.inset_axes(list(anchor))
    mask = (K >= zoom_k_min) & (K <= zoom_k_max)
    K_zoom = K[mask]

    all_lo, all_hi = [], []
    for s in series:
        vals = s["mean"].values[mask]
        stds = s["std"].values[mask]
        ax_ins.plot(K_zoom, vals, f"{s['marker']}{s['ls']}", color=s["color"],
                   markersize=4, linewidth=1.4)
        ax_ins.fill_between(K_zoom, vals - stds, vals + stds,
                           color=s["color"], alpha=0.15, linewidth=0)
        all_lo.append((vals - stds).min())
        all_hi.append((vals + stds).max())

    y_lo, y_hi = min(all_lo), max(all_hi)
    pad = (y_hi - y_lo) * pad_frac if y_hi > y_lo else abs(y_hi) * pad_frac + 1e-6
    ax_ins.set_ylim(y_lo - pad, y_hi + pad)

    # ── Scale (actual axis transform) vs. formatting (label style) are now
    # independent: a real log-scaled axis (yscale="log") only makes sense
    # when the data spans multiple orders of magnitude -- LogLocator finds
    # NO ticks at all in a narrow band like your BIC zoom (~3.6e5-3.8e5),
    # which is why the axis went blank. For that case, keep the scale
    # linear (default MaxNLocator finds sensible even-spaced ticks) and use
    # sci_notation=True just to reformat those ticks' labels. ──
    if yscale:
        ax_ins.set_yscale(yscale)
        ax_ins.yaxis.set_major_locator(ticker.LogLocator(base=10, numticks=3))
        ax_ins.yaxis.set_minor_locator(ticker.NullLocator())
    else:
        ax_ins.yaxis.set_major_locator(ticker.MaxNLocator(nbins=3))

    if sci_notation:
        def _sci_fmt(v, _, exponent=sci_exponent, decimals=sci_decimals):
            if v == 0:
                return "0"
            mantissa = v / (10 ** exponent)
            return rf"${mantissa:.{decimals}f}\times10^{{{exponent}}}$"

        ax_ins.yaxis.set_major_formatter(ticker.FuncFormatter(_sci_fmt))

    ax_ins.set_xlim(zoom_k_min - 0.5, zoom_k_max + 0.5)
    ax_ins.set_xticks(_thin_to_actual_points(K_zoom, max_ticks=7))
    ax_ins.tick_params(labelsize='x-small')
    for spine in ax_ins.spines.values():
        spine.set_linewidth(1.0)

    ax.indicate_inset_zoom(ax_ins, edgecolor="black", linewidth=1.2)
    return ax_ins


def plot_report(df, true_K, title, ax1=None, n_folds=10, alpha=0.05,
                include_markov_baselines=True, out_path=None,
                zoom=False, zoom_k_min=None, zoom_anchor=(0.42, 0.12, 0.52, 0.42)):
    """
    If ax1 is None → standalone figure, saved to out_path.
    If ax1 is given → draws into it (panel mode), returns ax1, no save.

    zoom=True adds an inset zooming into the flat/converged region
    [zoom_k_min, K.max()], comparing ONLY HMM vs. Ground Truth (default
    zoom_k_min = true_K - 2, clipped to K.min()).
    """
    standalone = ax1 is None
    df = df.sort_values("K").reset_index(drop=True)
    K  = df["K"].values
    print('K values',K)
    hmm_lo = df["Mean_LL_HMM"] - df["Std_LL_HMM"]
    hmm_hi = df["Mean_LL_HMM"] + df["Std_LL_HMM"]
    sb_lo  = df["Mean_LL_SB"]  - df["Std_LL_SB"]
    sb_hi  = df["Mean_LL_SB"]  + df["Std_LL_SB"]

    if standalone:
        fig, ax1 = plt.subplots(figsize=(7.5, 4.5), layout="constrained")
    else:
        fig = ax1.figure

    ax1.plot(K, df["Mean_LL_HMM"], "o-", color=C_HMM, label="HMM", **MARKER_KW)
    ax1.fill_between(K, hmm_lo, hmm_hi, color=C_HMM, alpha=0.15, linewidth=0)

    ax1.plot(K, df["Mean_LL_SB"], "s--", color=C_SB, label="Null Model (SB)", **MARKER_KW)
    ax1.fill_between(K, sb_lo, sb_hi, color=C_SB, alpha=0.15, linewidth=0)

    # Zoom focuses ONLY on HMM vs. Ground Truth -- not the other baselines,
    # which are far off and would otherwise dominate the inset's y-scale.
    zoom_series = [
        {"mean": df["Mean_LL_HMM"], "std": df["Std_LL_HMM"], "color": C_HMM, "marker": "o", "ls": "-"},
    ]

    if "Mean_LL_GT" in df.columns:
        gt_lo = df["Mean_LL_GT"] - df["Std_LL_GT"]
        gt_hi = df["Mean_LL_GT"] + df["Std_LL_GT"]
        ax1.plot(K, df["Mean_LL_GT"], color="black", linestyle="-", linewidth=1.8,
                 label="Ground Truth")
        ax1.fill_between(K, gt_lo, gt_hi, color="black", alpha=0.10, linewidth=0)
        zoom_series.append({"mean": df["Mean_LL_GT"], "std": df["Std_LL_GT"],
                            "color": "black", "marker": "x", "ls": "-"})
    if include_markov_baselines:
        C_MC1, C_MC2 = "#2ca02c", "#ff7f0e"
        mc1_lo = df["Mean_LL_MC1_a0_5"] - df["Std_LL_MC1_a0_5"]
        mc1_hi = df["Mean_LL_MC1_a0_5"] + df["Std_LL_MC1_a0_5"]
        mc2_lo = df["Mean_LL_MC2_a0_5"] - df["Std_LL_MC2_a0_5"]
        mc2_hi = df["Mean_LL_MC2_a0_5"] + df["Std_LL_MC2_a0_5"]

        ax1.plot(K, df["Mean_LL_MC1_a0_5"], "v-.", color=C_MC1, label="MC1 (α=0.5)", **MARKER_KW)
        ax1.fill_between(K, mc1_lo, mc1_hi, color=C_MC1, alpha=0.12, linewidth=0)

        ax1.plot(K, df["Mean_LL_MC2_a0_5"], "D:", color=C_MC2, label="MC2 (α=0.5)", **MARKER_KW)
        ax1.fill_between(K, mc2_lo, mc2_hi, color=C_MC2, alpha=0.12, linewidth=0)
        # NOTE: MC1/MC2 intentionally NOT added to zoom_series -- the inset
        # is restricted to HMM vs. Ground Truth only.

    ax1.axvline(true_K, color="red", linestyle="--", linewidth=2.5, alpha=0.7,
                label=f"True K={true_K}")

    _style_axes(ax1)
    ax1.set_xlabel(r"Number of Hidden States ($K$)", labelpad=8)
    ax1.set_ylabel(r"Test Set Log-Likelihood", labelpad=8)
    ax1.set_title(title, pad=14)
    ax1.set_xlim(K.min() - 0.5, K.max() + 0.5)
    ax1.set_xticks(_thin_ticks(K))
    _label_true_k(ax1, true_K)

    if zoom:
        zk_min = zoom_k_min if zoom_k_min is not None else max(K.min(), true_K - 2)
        if zk_min < K.max():  # only draw if there's a real region to zoom into
            _add_flat_zoom_inset(ax1, K, zoom_series, zk_min, K.max(), anchor=(0.42, 0.12, 0.42, 0.32))

    if standalone:
        fig.canvas.draw()
        fig.savefig(out_path, bbox_inches="tight")
        plt.close(fig)
        print(f"saved → {out_path}")
        _save_alpha_csv(df, out_path)

    return ax1

def plot_bic_report(df, true_K, title, ax=None, alpha=0.5,
                    include_markov_baselines=True, out_path=None,
                    zoom=True, zoom_k_min=None):
    """
    Updated for the new long-format BIC_statistics.csv:
        columns = model, K, alpha, n_params, n_obs, log_likelihood, BIC, delta_BIC
    Each model was fit ONCE on the full dataset (no k-fold), so there is no
    std/fill_between anymore -- just a point/line per K for HMM and SB.

    GT is fit ONCE (fixed params, not swept over K) and is now drawn as a
    flat horizontal reference line across the whole K range, same as
    MC1/MC2 -- not a single point at true_K. This avoids needing to
    reindex/NaN-pad a 1-point series to match HMM's full K-length zoom
    series.
    """
    standalone = ax is None
    C_MC1, C_MC2 = "#2ca02c", "#ff7f0e"

    if standalone:
        fig, ax = plt.subplots(figsize=(7.5, 4.5), layout="constrained")
    else:
        fig = ax.figure

    # ── Split the long-format df into per-model series ──
    hmm_df = df[df["model"] == "HMM"].sort_values("K")
    sb_df  = df[df["model"] == "SB"].sort_values("K")
    K = hmm_df["K"].values  # x-axis grid, driven by the K-swept models

    zoom_series = []  # HMM (and Ground Truth, if present) only

    def _plot_bic_line(k_vals, bic_vals, color, marker, ls, label, include_in_zoom=False):
        ax.plot(k_vals, bic_vals, f"{marker}{ls}", color=color, label=label, **MARKER_KW)
        if include_in_zoom:
            zoom_series.append({
                "mean": pd.Series(bic_vals, index=k_vals),
                "std": pd.Series(np.zeros(len(bic_vals)), index=k_vals),
                "color": color, "marker": marker, "ls": ls,
            })

    _plot_bic_line(hmm_df["K"].values, hmm_df["BIC"].values, C_HMM, "o", "-", "HMM", include_in_zoom=True)
    _plot_bic_line(sb_df["K"].values,  sb_df["BIC"].values,  C_SB,  "s", "--", "Null Model (SB)")

    gt_bic = None
    if "GT" in df["model"].unique():
        gt_row = df[df["model"] == "GT"]
        gt_bic = float(gt_row["BIC"].iloc[0])
        ax.axhline(gt_bic, color=C_TRUE, linestyle="-", linewidth=1.8,
                   label="Ground Truth")
        # Extend GT across the FULL K grid so it aligns positionally with
        # HMM's zoom series -- no reindex/NaN needed, it's just constant.
        zoom_series.append({
            "mean": pd.Series(np.full(len(K), gt_bic), index=K),
            "std": pd.Series(np.zeros(len(K)), index=K),
            "color": C_TRUE, "marker": "*", "ls": "-",
        })

    if include_markov_baselines:
        mc1_row = df[(df["model"] == "MC1") & (np.isclose(df["alpha"], alpha))]
        mc2_row = df[(df["model"] == "MC2") & (np.isclose(df["alpha"], alpha))]

        if not mc1_row.empty:
            mc1_bic = float(mc1_row["BIC"].iloc[0])
            ax.axhline(mc1_bic, color=C_MC1, linestyle="-.", linewidth=1.8,
                       label=f"MC1 (α={alpha})")
        if not mc2_row.empty:
            mc2_bic = float(mc2_row["BIC"].iloc[0])
            ax.axhline(mc2_bic, color=C_MC2, linestyle=":", linewidth=1.8,
                       label=f"MC2 (α={alpha})")

    ax.set_yscale("log")
    ax.axvline(true_K, color="red", linestyle="--", linewidth=2.5, alpha=0.7,
               label=f"True K={true_K}")

    ax.set_xlabel(r"Number of Hidden States ($K$)", labelpad=8)
    ax.set_ylabel(r"BIC — log scale", labelpad=8)
    ax.set_title(title, pad=14)
    ax.set_xlim(K.min() - 0.5, K.max() + 0.5)
    ax.set_xticks(_thin_ticks(K))
    _label_true_k(ax, true_K)

    if zoom:
        zk_min = zoom_k_min if zoom_k_min is not None else max(K.min(), true_K - 2)
        if zk_min < K.max():
            _add_flat_zoom_inset(ax, K, zoom_series, 15, K.max(),
                                anchor=(0.95, 0.65, 0.42, 0.32),sci_notation=True, sci_exponent=3, sci_decimals=0)

    _style_axes(ax)

    if standalone:
        fig.savefig(out_path, bbox_inches="tight")
        plt.close(fig)
        print(f"saved → {out_path}")

    return ax


def plot_bic_report_k_folds(df, true_K, title, ax=None, n_folds=10,
                    include_markov_baselines=True, out_path=None,
                    zoom=True, zoom_k_min=None, zoom_anchor=(0.42, 0.45, 0.52, 0.42)):
    standalone = ax is None
    df  = df.sort_values("K").reset_index(drop=True)
    K   = df["K"].values
    C_MC1, C_MC2 = "#2ca02c", "#ff7f0e"

    if standalone:
        fig, ax = plt.subplots(figsize=(7.5, 4.5), layout="constrained")
    else:
        fig = ax.figure

    # Zoom focuses ONLY on HMM vs. Ground Truth -- built separately from the
    # main plotting loop so SB/MC1/MC2 never enter the inset's y-scale.
    zoom_series = []

    def _plot_bic_line(mean_col, std_col, color, marker, ls, label, include_in_zoom=False):
        lo = df[mean_col] - df[std_col]
        hi = df[mean_col] + df[std_col]
        ax.plot(K, df[mean_col], f"{marker}{ls}", color=color, label=label, **MARKER_KW)
        ax.fill_between(K, lo, hi, color=color, alpha=0.15, linewidth=0)
        if include_in_zoom:
            zoom_series.append({"mean": df[mean_col], "std": df[std_col],
                                "color": color, "marker": marker, "ls": ls})

    _plot_bic_line("Mean_BIC_HMM", "Std_BIC_HMM", C_HMM, "o", "-",  "HMM", include_in_zoom=True)
    _plot_bic_line("Mean_BIC_SB",  "Std_BIC_SB",  C_SB,  "s", "--", "Null Model (SB)")

    if "Mean_BIC_GT" in df.columns:
        _plot_bic_line("Mean_BIC_GT", "Std_BIC_GT", C_TRUE, "*", "-", "Ground Truth", include_in_zoom=True)

    if include_markov_baselines:
        _plot_bic_line("Mean_BIC_MC1_a0_5", "Std_BIC_MC1_a0_5", C_MC1, "v", "-.", "MC1 (α=0.5)")
        _plot_bic_line("Mean_BIC_MC2_a0_5", "Std_BIC_MC2_a0_5", C_MC2, "D", ":",  "MC2 (α=0.5)")

    ax.set_yscale("log")
    ax.axvline(true_K, color="red", linestyle="--", linewidth=2.5, alpha=0.7,
               label=f"True K={true_K}")

    ax.set_xlabel(r"Number of Hidden States ($K$)", labelpad=8)
    ax.set_ylabel(r"BIC — log scale", labelpad=8)
    ax.set_title(title, pad=14)
    ax.set_xlim(K.min() - 0.5, K.max() + 0.5)
    ax.set_xticks(_thin_ticks(K))
    _label_true_k(ax, true_K)

    if zoom:
        zk_min = zoom_k_min if zoom_k_min is not None else max(K.min(), true_K - 2)
        if zk_min < K.max():
            _add_flat_zoom_inset(ax, K, zoom_series, zk_min, K.max(),
                                anchor=(0.32, 0.72, 0.42, 0.42))

    _style_axes(ax)

    if standalone:
        fig.savefig(out_path, bbox_inches="tight")
        plt.close(fig)
        print(f"saved → {out_path}")

    return ax

def plot_avg_B_with_ground_truth_old(B_mean, R, ax=None, title=r"",
                                 max_xticks=40, max_yticks=40, out_path=None):
    standalone = ax is None
    row_linkage = linkage(R, method='ward')
    row_perm = leaves_list(row_linkage)
    col_linkage = linkage(R.T, method='ward')
    col_perm = leaves_list(col_linkage)

    B_plot = B_mean[row_perm][:, col_perm]
    R_plot = R[row_perm][:, col_perm]
    n_E, n_V = B_plot.shape

    if standalone:
        fig, ax = plt.subplots(figsize=(max(8, n_V * 0.18), max(4, n_E * 0.28)))
    else:
        fig = ax.figure

    im = ax.imshow(B_plot, aspect="auto", cmap="Blues", interpolation="nearest",
                   vmin=0.0, vmax=max(B_plot.max(), 1e-12))
    im.set_rasterized(True)   # keep vector text/lines, rasterize only the heatmap fill

    rs, cs = np.nonzero(R_plot > 0)
    for i, j in zip(rs, cs):
        ax.add_patch(plt.Rectangle((j - 0.5, i - 0.5), 1, 1,
                                fill=False, edgecolor="#D55E00", linewidth=1.5)) 

    cbar = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.02)
    cbar.set_label(r"$\bar{B}_{e,v}$", fontsize=plt.rcParams["axes.labelsize"])
    cbar.ax.tick_params(labelsize=plt.rcParams["ytick.labelsize"])

    ax.set_xlabel(r"Vertex $v$", labelpad=8)
    ax.set_ylabel(r"Hyperedge $e$", labelpad=8)
    ax.set_title(title, fontweight="bold", pad=14)

    # Thin tick labels instead of crushing font size when there are many rows/cols
    xstep = max(1, n_V // max_xticks)
    ystep = max(1, n_E // max_yticks)
    ax.set_xticks(np.arange(0, n_V, xstep))
    ax.set_xticklabels(col_perm[::xstep], rotation=90)
    ax.set_yticks(np.arange(0, n_E, ystep))
    ax.set_yticklabels(row_perm[::ystep])

    if standalone:
        fig.tight_layout()
        fig.savefig(out_path)
        plt.close(fig)
        print(f"saved → {out_path}")

    return ax

def plot_avg_B_with_ground_truth(B_mean, R, ax=None, title=r"",
                                 max_xticks=40, max_yticks=40, out_path=None):
    standalone = ax is None

    # Natural order: no clustering, rows and columns stay as 1, 2, ..., N
    B_plot = B_mean
    R_plot = R
    n_E, n_V = B_plot.shape

    if standalone:
        fig, ax = plt.subplots(figsize=(max(8, n_V * 0.18), max(4, n_E * 0.28)))
    else:
        fig = ax.figure

    im = ax.imshow(B_plot, aspect="auto", cmap="Blues", interpolation="nearest",
                   vmin=0.0, vmax=max(B_plot.max(), 1e-12))
    im.set_rasterized(True)   # keep vector text/lines, rasterize only the heatmap fill

    rs, cs = np.nonzero(R_plot > 0)
    for i, j in zip(rs, cs):
        ax.add_patch(plt.Rectangle((j - 0.5, i - 0.5), 1, 1,
                                   fill=False, edgecolor="#D55E00", linewidth=1.5))

    cbar = fig.colorbar(im, ax=ax, fraction=0.025, pad=-0.09)
    cbar.set_label(r"$\bar{B}_{e,v}$", fontsize=plt.rcParams["axes.labelsize"])
    cbar.ax.tick_params(labelsize=plt.rcParams["ytick.labelsize"])

    ax.set_xlabel(r"Vertex $v$", labelpad=8)
    ax.set_ylabel(r"Hyperedge $e$", labelpad=8)
    ax.set_title(title, fontweight="bold", pad=14)

    # Thin tick labels when there are many rows/cols; labels are 1-indexed
    xstep = max(1, n_V // max_xticks)
    ystep = max(1, n_E // max_yticks)
    xticks = np.arange(0, n_V, xstep)
    yticks = np.arange(0, n_E, ystep)
    ax.set_xticks(xticks)
    ax.set_xticklabels(xticks + 1, rotation=90)
    ax.set_yticks(yticks)
    ax.set_yticklabels(yticks + 1)

    if standalone:
        fig.tight_layout()
        if out_path:
            fig.savefig(out_path)
            print(f"saved → {out_path}")
        plt.close(fig)

    return ax

def _save_alpha_csv(df, out_path):
    """
    Saves a clean CSV comparing MC1 and MC2 performance across all alpha values.
    """
    alphas    = ["1_0", "0_5", "0_01", "0_001"]
    alpha_labels = ["1.0", "0.5", "0.01", "0.001"]

    rows = []
    for _, row in df.iterrows():
        K = int(row["K"])
        for a_key, a_label in zip(alphas, alpha_labels):
            rows.append({
                "K":          K,
                "alpha":      a_label,
                "MC1_mean_LL": row[f"Mean_LL_MC1_a{a_key}"],
                "MC1_std_LL":  row[f"Std_LL_MC1_a{a_key}"],
                "MC2_mean_LL": row[f"Mean_LL_MC2_a{a_key}"],
                "MC2_std_LL":  row[f"Std_LL_MC2_a{a_key}"],
                "HMM_mean_LL": row["Mean_LL_HMM"],
                "HMM_std_LL":  row["Std_LL_HMM"],
                "diff_HMM_MC1": row["Mean_LL_HMM"] - row[f"Mean_LL_MC1_a{a_key}"],
                "diff_HMM_MC2": row["Mean_LL_HMM"] - row[f"Mean_LL_MC2_a{a_key}"],
            })

    df_alpha = pd.DataFrame(rows)
    csv_path = out_path.replace(".pdf", "_alpha_comparison.csv").replace(".png", "_alpha_comparison.csv")
    df_alpha.to_csv(csv_path, index=False, float_format="%.6f")
    print(f"saved → {csv_path}")

def plot_report_old(df, true_K, title, out_path, n_folds=10, alpha=0.05):
    df = df.sort_values("K").reset_index(drop=True)
    K  = df["K"].values
    
    if true_K == 45:
        bbox_to_anchor = (0.85, 0.03)
    else:
        bbox_to_anchor = (0.97, 0.03)

    # ABSOLUTE DISPERSION: Standard Deviation.
    hmm_lo = df["Mean_LL_HMM"] - df["Std_LL_HMM"]
    hmm_hi = df["Mean_LL_HMM"] + df["Std_LL_HMM"]
    
    sb_lo  = df["Mean_LL_SB"] - df["Std_LL_SB"]
    sb_hi  = df["Mean_LL_SB"] + df["Std_LL_SB"]

    print('df colums',df.columns)
    # Nadeau-Bengio CI exclusively for the paired difference.
    lam_lo, lam_hi = nb_ci_diff(df["Mean_Diff_HMM_SB"], df["Std_LL_HMM"] + df["Std_LL_SB"], n_folds, df["n_train_mean"], df["n_test_mean"], alpha)

    fig, ax1 = plt.subplots(figsize=(7.5, 4.5))
    ax2 = ax1.twinx()

    # --- Left Axis: Context (Absolute Performance & Variance) ---
    ax1.plot(K, df["Mean_LL_HMM"], "o-", color=C_HMM, label=r"HMM", **MARKER_KW)
    ax1.fill_between(K, hmm_lo, hmm_hi, color=C_HMM, alpha=0.15, linewidth=0)

    ax1.plot(K, df["Mean_LL_SB"], "s-", color=C_SB, label=r"Null Model", **MARKER_KW)
    ax1.fill_between(K, sb_lo, sb_hi, color=C_SB, alpha=0.15, linewidth=0)

    # --- Right Axis: Inference (Paired Gap & NB Confidence Interval) ---
    ax2.plot(K, df["Mean_Diff_HMM_SB"], "^-", color=C_LAM, label=r"Gap ($\Lambda$)", **MARKER_KW)
    ax2.fill_between(K, lam_lo, lam_hi, color=C_LAM, alpha=0.15, linewidth=0)
    
    # It is highly recommended to add a zero-line on ax2 so the reader can evaluate significance
    ax2.axhline(0, color='gray', linestyle=':', alpha=0.8, zorder=0)

    _style_axes(ax1, ax2)

    ax1.set_xlabel(r"Number of Hidden States ($K$)", labelpad=8)
    ax1.set_ylabel(r"Test Set Log-Likelihood (per step)", labelpad=8)
    ax2.set_ylabel(r"Information Gain (Nats)", color=C_LAM, labelpad=12)

    ax1.set_title(title, fontweight="bold", pad=14)

    fig.tight_layout()
    fig.canvas.draw()
    _annotate_true_k(ax1, true_K)

    """
    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    leg = ax1.legend(
        h1 + h2, l1 + l2,
        loc            = "lower right",
        bbox_to_anchor = bbox_to_anchor,
        ncol           = 1,
        frameon        = True,
        framealpha     = 0.95,
        edgecolor      = C_SPINE,
        fancybox       = False,
        handlelength   = 2.0,
        handletextpad  = 0.6,
        borderpad      = 0.8,
        labelspacing   = 0.5,
    )

    leg.get_frame().set_linewidth(0.8)
    """
    fig.savefig(out_path)
    plt.close(fig)
    print(f"saved → {out_path}")

def plot_lambda_vs(df, x_col, xlabel, title, out_path):
    df = df.sort_values(x_col).reset_index(drop=True)
    x = df[x_col].values
    y = df["Mean_Diff"].values
    lo = df["ci_low"].values
    hi = df["ci_high"].values

    fig, ax = plt.subplots(figsize=(7.5, 4.5))

    # Applied harmonious styling and color
    ax.errorbar(x, y, yerr=[y - lo, hi - y],
                fmt="^-", color=C_LAM, ecolor=C_LAM, capsize=4, 
                label=r"Gap ($\Lambda$)", **MARKER_KW)
    ax.fill_between(x, lo, hi, color=C_LAM, alpha=0.15, linewidth=0)

    ax.axhline(0.0, color=C_SB, linestyle="--", linewidth=1.2, alpha=0.8,
               label=r"Null ($\Lambda=0$)")

    _style_axes(ax)

    ax.set_xlabel(xlabel, labelpad=8)
    ax.set_ylabel(r"Information Gain (Nats)", labelpad=8, color=C_LAM)
    ax.set_title(title, fontweight="bold", pad=14)
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    
    leg = ax.legend(loc="best", frameon=True, framealpha=0.95, edgecolor=C_SPINE, fancybox=False)
    leg.get_frame().set_linewidth(0.8)

    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)
    print(f"saved → {out_path}")


def average_T_across_folds(seed_dir, K, T_g, R_gt):
    pattern = os.path.join(seed_dir, "*", f"K_{K}", "hmm_res.pkl")
    paths = sorted(glob.glob(pattern),
                   key=lambda p: int(os.path.basename(
                       os.path.dirname(os.path.dirname(p)))))
    if not paths:
        raise FileNotFoundError(f"No folds matched {pattern}")

    T_aligned_list = []
    for p in paths:
        try:
            hmm_res = _load_hmm_res(p)
        except Exception as e:
            print(f"  SKIP {p} — failed to load: {e}")
            continue

        if "T" not in hmm_res or "B" not in hmm_res:
            print(f"  SKIP {p} — missing keys, got: {list(hmm_res.keys())}")
            continue

        T_fitted = np.asarray(hmm_res["T"])
        B_fitted = np.asarray(hmm_res["B"])

        sim = B_fitted @ R_gt.T
        row_ind, col_ind = linear_sum_assignment(-sim)
        inv_perm = np.argsort(col_ind)

        T_aligned_list.append(T_fitted[inv_perm][:, inv_perm])

    if not T_aligned_list:
        raise RuntimeError("No valid folds found — all files skipped.")

    stack = np.stack(T_aligned_list, axis=0)
    return stack, stack.mean(axis=0), stack.std(axis=0, ddof=1), len(T_aligned_list)

def plot_T_recovery_summary_bars(T_list, T_g, out_path):
    """
    Plots a summary bar chart comparing the mean of recovered diagonal 
    and off-diagonal entries against their respective ground truth values.
    Includes 95% Confidence Intervals and significance annotations.
    """
    E = T_g.shape[0]
    
    # Calculate the mean matrix across all folds
    T_mean = np.mean(T_list, axis=0)
    
    # Isolate entries
    diag_mask = np.eye(E, dtype=bool)
    offdiag_mask = ~diag_mask
    
    recovered_diag = T_mean[diag_mask]
    recovered_offdiag = T_mean[offdiag_mask]
    
    # Ground truth scalars (assuming homogeneous matrix)
    gt_diag = T_g[diag_mask][0]
    gt_offdiag = T_g[offdiag_mask][0]
    
    # Calculate means and 95% Confidence Intervals (CI = 1.96 * Standard Error)
    mean_rec_diag = np.mean(recovered_diag)
    ci_rec_diag = 1.96 * sem(recovered_diag)
    
    mean_rec_offdiag = np.mean(recovered_offdiag)
    ci_rec_offdiag = 1.96 * sem(recovered_offdiag)
    
    # Statistical Significance: One-sample t-test against Ground Truth
    _, p_diag = ttest_1samp(recovered_diag, gt_diag)
    _, p_offdiag = ttest_1samp(recovered_offdiag, gt_offdiag)
    
    def get_asterisks(p):
        if p < 0.001: return "***"
        elif p < 0.01: return "**"
        elif p < 0.05: return "*"
        else: return "ns"

    sig_diag = get_asterisks(p_diag)
    sig_offdiag = get_asterisks(p_offdiag)

    # Plotting setup
    labels = ['Diagonal\n(Self-persistence)', 'Off-diagonal\n(Transitions)']
    rec_means = [mean_rec_diag, mean_rec_offdiag]
    rec_cis = [ci_rec_diag, ci_rec_offdiag]
    gt_means = [gt_diag, gt_offdiag]

    x = np.arange(len(labels))
    width = 0.35

    fig, ax = plt.subplots(figsize=(7, 5))
    
    # Plot Bars
    rects1 = ax.bar(x - width/2, gt_means, width, label='Ground Truth T', color='#7f8c8d')
    rects2 = ax.bar(x + width/2, rec_means, width, yerr=rec_cis, label='Learned T', 
                    color=['#e74c3c', '#e74c3c'], capsize=5, edgecolor='black')

    # Add Significance Annotations
    for i in range(len(labels)):
        # Find the max height between GT and Recovered for annotation placement
        max_height = max(gt_means[i], rec_means[i] + rec_cis[i])
        y_pos = max_height + 0.05
        
        # Draw significance bar and text
        ax.plot([x[i] - width/2, x[i] + width/2], [y_pos, y_pos], color='black')
        ax.text(x[i], y_pos, [sig_diag, sig_offdiag][i], ha='center', va='bottom', fontweight='bold')

    ax.set_ylabel(r"Transition Probability $\bar{T}_{e,e'}$")
    ax.set_title("", fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    
    # Adjust y-limit to fit annotations
    ax.set_ylim(0, max(max(gt_means), max(rec_means) + max(rec_cis)) + 0.15)
    
    ax.legend(loc='upper right')

    plt.tight_layout()
    plt.savefig(out_path, bbox_inches="tight")
    plt.close()
    
    # Print statistics to console for the manuscript
    print(f"--- Statistical Summary ---")
    print(f"Diagonal GT: {gt_diag:.4f} | Recovered: {mean_rec_diag:.4f} ± {ci_rec_diag:.4f} (p={p_diag:.2e} -> {sig_diag})")
    print(f"Off-diag GT: {gt_offdiag:.4f} | Recovered: {mean_rec_offdiag:.4f} ± {ci_rec_offdiag:.4f} (p={p_offdiag:.2e} -> {sig_offdiag})")
    print(f"saved summary bar plot → {out_path}")


def generate_T_recovery_sentence(T_list, T_g):
    """
    Computes the exact same statistics as plot_T_recovery_summary_bars
    (mean, 95% CI, one-sample t-test of the E diagonal/off-diagonal entries
    against their respective ground-truth scalar) and returns a ready-to-use
    LaTeX sentence summarizing the result -- so the text always matches the
    figure's numbers exactly, rather than being independently estimated or
    eyeballed from the plot.

    Parameters
    ----------
    T_list : list of (E, E) arrays, one learned T per fold
    T_g    : (E, E) ground-truth transition matrix (assumed homogeneous,
             i.e. constant scalar on the diagonal and constant scalar
             off-diagonal)

    Returns
    -------
    sentence : str, LaTeX-ready
    stats    : dict of the underlying numbers, for reuse/logging
    """
    E = T_g.shape[0]
    T_mean = np.mean(T_list, axis=0)

    diag_mask = np.eye(E, dtype=bool)
    offdiag_mask = ~diag_mask

    recovered_diag = T_mean[diag_mask]
    recovered_offdiag = T_mean[offdiag_mask]

    gt_diag = T_g[diag_mask][0]
    gt_offdiag = T_g[offdiag_mask][0]

    mean_rec_diag = np.mean(recovered_diag)
    ci_rec_diag = 1.96 * sem(recovered_diag)

    mean_rec_offdiag = np.mean(recovered_offdiag)
    ci_rec_offdiag = 1.96 * sem(recovered_offdiag)

    _, p_diag = ttest_1samp(recovered_diag, gt_diag)
    _, p_offdiag = ttest_1samp(recovered_offdiag, gt_offdiag)

    def fmt_p(p):
        if p < 0.001:
            return "p<0.001"
        return f"p={p:.2f}"

    def sig_word(p):
        return "a significant deviation" if p < 0.05 else "no significant deviation"

    sentence = (
        f"The recovered transition matrix $\\hat{{T}}_{{e,e'}}$ closely "
        f"matched ground truth: mean self-persistence (diagonal) "
        f"probability was ${mean_rec_diag:.3f} \\pm {ci_rec_diag:.3f}$ for "
        f"the learned model versus ${gt_diag:.3f}$ for ground truth "
        f"(one-sample $t$-test across $E={E}$ hyperedges, {fmt_p(p_diag)}, "
        f"{sig_word(p_diag)}), and mean transition (off-diagonal) "
        f"probability was ${mean_rec_offdiag:.3f} \\pm {ci_rec_offdiag:.3f}$ "
        f"versus ${gt_offdiag:.3f}$ (one-sample $t$-test across "
        f"$E(E-1)={E*(E-1)}$ entries, {fmt_p(p_offdiag)}, "
        f"{sig_word(p_offdiag)})."
    )

    stats = {
        "E": E,
        "gt_diag": gt_diag, "mean_rec_diag": mean_rec_diag, "ci_rec_diag": ci_rec_diag, "p_diag": p_diag,
        "gt_offdiag": gt_offdiag, "mean_rec_offdiag": mean_rec_offdiag, "ci_rec_offdiag": ci_rec_offdiag, "p_offdiag": p_offdiag,
    }

    print("----- LATEX SENTENCE -----\n")
    print(sentence)
    print("\n----- UNDERLYING VALUES -----")
    for k, v in stats.items():
        print(f"{k}: {v}")

    return sentence, stats
def plot_robust_transition_clusters(T_mean, T_std, k_folds, out_path="robust_transitions.png", t_critical=2.26):
    """
    Reorganizes transition matrix columns (Destination States) based on their maximum 
    transition probabilities from Source States, gating assignments using a 
    Logit Delta-Method threshold against the uniform transition baseline (1/K).
    Displays high-visibility transition probability values inside each cell to 3 decimal places.
    """
    K = T_mean.shape[0]

    # 1. Delta-Method Logit Thresholding
    epsilon = 1e-5
    p = np.clip(T_mean, epsilon, 1 - epsilon)
    
    chance_baseline = 1.0 / K
    logit_p         = np.log(p / (1 - p))
    logit_baseline  = np.log(chance_baseline / (1 - chance_baseline))
    
    std_logit = T_std / (p * (1 - p))
    se_logit  = (std_logit / np.sqrt(k_folds)) + 1e-9
    t_matrix  = (logit_p - logit_baseline) / se_logit
    
    raw_assigned_states = np.argmax(T_mean, axis=0)
    max_probs           = np.max(T_mean, axis=0)
    
    assigned_states = np.zeros(K, dtype=int)
    for v in range(K):
        t_value = t_matrix[raw_assigned_states[v], v]
        if t_value >= t_critical:
            assigned_states[v] = raw_assigned_states[v]
        else:
            assigned_states[v] = K  # Unassigned / Noise

    # 2. Sort and Structure Columns
    sort_data = [(v, assigned_states[v], max_probs[v]) for v in range(K)]
    sort_data.sort(key=lambda x: (x[1], -x[2]))

    perm     = [item[0] for item in sort_data]
    x_labels = [f"State {v} (Fail)" if s == K else f"State {v}"
                for v, s, _ in sort_data]
    T_plot   = T_mean[:, perm].copy()

    # 3. Plotting - Implemented constrained layout
    fig, ax = plt.subplots(
        figsize=(max(18, K * 1.5), max(12, K * 1.3)),
        layout="constrained", 
        facecolor='white'
    )

    heatmap = sns.heatmap(
        T_plot, ax=ax, cmap="Blues",
        vmin=0.0, vmax=max(T_plot.max(), 0.20),
        linewidths=0.5, linecolor='lightgrey',
        annot=True, fmt=".3f",
        # Bold is acceptable ONLY here to separate numbers from the heatmap background
        annot_kws={'fontsize': 25, 'fontweight': 'bold'},  
        cbar_kws={'pad': 0.02}
    )

    cbar = ax.collections[0].colorbar
    cbar.ax.tick_params(labelsize=16)
    
    # Bold removed
    cbar.set_label(
        r'Mean Transition Probability ($\bar{T}_{i,j}$)',
        size=25, labelpad=15
    )

    ax.set_xticks(np.arange(K) + 0.5)
    ax.set_yticks(np.arange(K) + 0.5)

    # Bold removed
    ax.set_xticklabels(x_labels, rotation=45, ha="right", fontsize=20)
    ax.set_yticklabels([f"State {i}" for i in range(K)], rotation=0, fontsize=20)

    # Bold removed
    ax.set_xlabel(r"Destination States ($e_{t+1}$)", fontsize=25, labelpad=20)
    ax.set_ylabel(r"Source States ($e_t$)", fontsize=25, labelpad=20)

    # 4. Draw Fail bounding boxes only (dominant/red boxes removed)
    current_state = sort_data[0][1]
    start_idx     = 0

    for i in range(1, K + 1):
        if i == K or sort_data[i][1] != current_state:
            width = i - start_idx
            if current_state == K:
                rect = patches.Rectangle(
                    (start_idx, 0), width, K,
                    linewidth=2, edgecolor='black',
                    linestyle='--', facecolor='none', zorder=10
                )
                ax.add_patch(rect)
            start_idx = i
            if i < K:
                current_state = sort_data[i][1]

    # Removed tight_layout and hardcoded DPI
    fig.savefig(out_path, bbox_inches='tight')
    plt.close(fig)


def plot_robust_data_driven_clusters_S(S_mean, S_std, node_map, k_folds, ax=None,
                                       out_path="robust_clusters_S.png", t_critical=2.26,
                                       show_significant_membership=True,
                                       exclude_argmax_from_green=False,
                                       S_stack=None):
    """
    Same corrected logic as plot_robust_data_driven_clusters (B version),
    but for S -- now plotted HORIZONTALLY (states on rows/y-axis, vertices
    on columns/x-axis), matching the B heatmap's orientation.

    FAIL is defined ONLY by the chance test (1/K); VERMILLION requires
    chance significance AND dominance over the runner-up, drawn as merged
    adjacent blocks along consecutive vertex columns within the same
    state row.

    Colors updated to a colorblind-safe, non-red/green pair (Okabe-Ito):
    vermillion #D55E00 (dominant / "Primary group") and blue #0072B2
    (chance-significant "Group affiliation"), matching
    plot_robust_data_driven_clusters (B version) and
    _build_legend_handles_empirical.
    """
    C_DOMINANT = "#D55E00"  # vermillion, was 'red'
    C_MEMBER   = "#009E73"  # blue, was '#2ca02c'

    standalone = ax is None
    idx_to_role = {v: k for k, v in node_map.items()}
    n_V, n_E = S_mean.shape
    epsilon = 1e-5

    # 1. Chance test vs. 1/K -- drives BLUE boxes AND the Fail bucket
    p = np.clip(S_mean, epsilon, 1 - epsilon)
    chance_baseline = 1.0 / n_E
    logit_p = np.log(p / (1 - p))
    logit_baseline = np.log(chance_baseline / (1 - chance_baseline))
    std_logit = S_std / (p * (1 - p))
    se_logit = (std_logit / np.sqrt(k_folds)) + 1e-9
    t_matrix = (logit_p - logit_baseline) / se_logit  # (n_V, n_E)

    raw_assigned_states = np.argmax(S_mean, axis=1)
    max_probs = np.max(S_mean, axis=1)

    # assigned_states: Fail ONLY if top state fails the chance test
    assigned_states = np.zeros(n_V, dtype=int)
    for v in range(n_V):
        e1 = raw_assigned_states[v]
        if t_matrix[v, e1] >= t_critical:
            assigned_states[v] = e1
        else:
            assigned_states[v] = n_E  # Fail: not significant vs. chance

    # 2. Dominance test (separate, does NOT affect Fail bucket)
    order = np.argsort(-S_mean, axis=1)
    top1_state = order[:, 0]
    top2_state = order[:, 1] if n_E > 1 else order[:, 0]

    dominance_stat = np.zeros(n_V)

    if S_stack is not None:
        p_stack = np.clip(S_stack, epsilon, 1 - epsilon)
        logit_stack = np.log(p_stack / (1 - p_stack))
        n_folds_actual = S_stack.shape[0]

        for v in range(n_V):
            e1, e2 = top1_state[v], top2_state[v]
            if e1 == e2:
                dominance_stat[v] = np.inf
                continue
            d = logit_stack[:, v, e1] - logit_stack[:, v, e2]
            mean_d = d.mean()
            sd_d = d.std(ddof=1) + 1e-9
            se_d = sd_d / np.sqrt(n_folds_actual)
            dominance_stat[v] = mean_d / se_d
        dominance_note = f"paired test, n={S_stack.shape[0]} folds"
    else:
        for v in range(n_V):
            e1, e2 = top1_state[v], top2_state[v]
            if e1 == e2:
                dominance_stat[v] = np.inf
                continue
            diff = logit_p[v, e1] - logit_p[v, e2]
            se_diff = np.sqrt(se_logit[v, e1] ** 2 + se_logit[v, e2] ** 2)
            dominance_stat[v] = diff / se_diff
        dominance_note = "unpaired Welch approximation (S_stack not provided)"

    # is_dominant: only meaningful for non-Fail vertices
    is_dominant = np.zeros(n_V, dtype=bool)
    for v in range(n_V):
        if assigned_states[v] != n_E and dominance_stat[v] >= t_critical:
            is_dominant[v] = True

    # 3. Sort and structure -- vertices are now COLUMNS (x-axis), sorted
    # by state group then by descending probability within that group,
    # same convention as the B heatmap.
    sort_data = [(v, assigned_states[v], max_probs[v]) for v in range(n_V)]
    sort_data.sort(key=lambda x: (x[1], -x[2]))

    perm = [item[0] for item in sort_data]
    x_labels = [f"{idx_to_role.get(v, f'Node {v}')} (Fail)" if s == n_E else idx_to_role.get(v, f'Node {v}')
               for v, s, _ in sort_data]

    # Transpose so states are rows, vertices are columns (matches B's layout)
    S_plot = S_mean[perm, :].T.copy()   # (n_E, n_V)
    t_plot = t_matrix[perm, :].T.copy()  # (n_E, n_V)

    if standalone:
        fig, ax = plt.subplots(
            figsize=(max(16, n_V * 0.5), max(8, n_E * 1.0)),
            layout="constrained", facecolor='white'
        )
    else:
        fig = ax.figure

    heatmap = sns.heatmap(S_plot, ax=ax, cmap="Blues",
                vmin=0.0, vmax=max(S_plot.max(), 0.20),
                linewidths=0.5, linecolor='lightgrey',
                cbar_kws={'pad': 0.02})

    cbar = ax.collections[0].colorbar
    cbar.set_label(r'Mean Assignment Probability ($\bar{S}_{v,e}$)', labelpad=10)

    ax.set_xticks(np.arange(n_V) + 0.5)
    ax.set_yticks(np.arange(n_E) + 0.5)
    ax.set_xticklabels(x_labels, rotation=45, ha="right")
    ax.set_yticklabels([f"State {i}" for i in range(n_E)], rotation=0)

    # 4. BLUE boxes (was GREEN): every (e, v) cell significantly above chance
    if show_significant_membership:
        for e in range(n_E):
            for v_col, v in enumerate(perm):
                if t_matrix[v, e] >= t_critical:
                    if exclude_argmax_from_green and e == raw_assigned_states[v]:
                        continue
                    rect = patches.Rectangle(
                        (v_col, e), 1, 1,
                        linewidth=1.5, edgecolor=C_MEMBER,
                        facecolor='none', zorder=9)
                    ax.add_patch(rect)

    # 5. FAIL block (black dashed) -- based on assigned_states == n_E only,
    # merged horizontally across consecutive Fail columns.
    current_state = sort_data[0][1]
    start_idx = 0

    for i in range(1, n_V + 1):
        if i == n_V or sort_data[i][1] != current_state:
            width = i - start_idx
            if current_state == n_E:
                rect = patches.Rectangle((start_idx, 0), width, n_E,
                                         linewidth=2, edgecolor='black', linestyle='--', facecolor='none', zorder=10)
                ax.add_patch(rect)
            start_idx = i
            if i < n_V:
                current_state = sort_data[i][1]

    # 6. VERMILLION boxes (was RED): merge adjacent dominant vertices (same
    # state row, consecutive columns) into a single outlined block.
    start_idx = None
    current_state_row = None

    for col_idx in range(n_V + 1):
        if col_idx < n_V:
            v = perm[col_idx]
            dom = is_dominant[v]
            state_row = assigned_states[v] if dom else None
        else:
            dom = False
            state_row = None

        if dom and start_idx is None:
            start_idx = col_idx
            current_state_row = state_row
        elif dom and state_row != current_state_row:
            width = col_idx - start_idx
            rect = patches.Rectangle((start_idx, current_state_row), width, 1,
                                     linewidth=1.5, edgecolor=C_DOMINANT, facecolor='none', zorder=11)
            ax.add_patch(rect)
            start_idx = col_idx
            current_state_row = state_row
        elif not dom and start_idx is not None:
            width = col_idx - start_idx
            rect = patches.Rectangle((start_idx, current_state_row), width, 1,
                                     linewidth=1.5, edgecolor=C_DOMINANT, facecolor='none', zorder=11)
            ax.add_patch(rect)
            start_idx = None
            current_state_row = None

    ax.set_ylabel("Discovered Tactical States", labelpad=15)

    if show_significant_membership and standalone:
        legend_handles = [
            patches.Patch(facecolor='none', edgecolor=C_DOMINANT, linewidth=2, label='Primary group'),
            patches.Patch(facecolor='none', edgecolor=C_MEMBER, linewidth=1.5, label=r'Group affiliation'),
            patches.Patch(facecolor='none', edgecolor='black', linewidth=2, linestyle='--', label='Failed assignment'),
        ]
        ax.legend(handles=legend_handles, loc='upper right',
                bbox_to_anchor=(1.0, 1.15), ncol=3, frameon=False)

    if standalone:
        print(f"Dominance test method: {dominance_note}")
        fig.savefig(out_path, bbox_inches='tight')
        plt.close(fig)
        print(f"saved → {out_path}")

    return ax

def plot_robust_data_driven_clusters(B_mean, B_std, node_map, k_folds, ax=None,
                                     out_path="robust_clusters.png", t_critical=2.26,
                                     show_significant_membership=True,
                                     exclude_argmax_from_green=False,
                                     B_stack=None):
    """
    VERMILLION boxes (was RED): drawn as an INDIVIDUAL per-vertex marker
    (not a merged block) on top of a vertex's argmax state, but ONLY for
    vertices that (a) are not Fail (already cleared chance), AND (b) have
    a top state significantly ahead of their runner-up state (paired
    across folds via B_stack when available). A vertex that clears chance
    but doesn't dominate its runner-up stays grouped under its argmax
    state (keeps its blue box) but does NOT get a vermillion outline -- it
    is not moved to Fail.

    BLUE boxes (was GREEN): is B_{e,v} significantly above chance (1/V)?
    Any state.

    FAIL (black dashed) bucket: a vertex is Fail ONLY if its top state does
    NOT clear the chance-baseline test -- i.e. we cannot even say it's
    non-randomly tied to any state. This determines column grouping/order.

    Colors updated to a colorblind-safe, non-red/green pair (Okabe-Ito):
    vermillion #D55E00 (dominant) and blue #0072B2 (chance-significant
    membership), since the original red/#2ca02c green pair is one of the
    most common colorblindness confusions.
    """
    C_DOMINANT = "#D55E00"  # vermillion, was 'red'
    C_MEMBER   = "#009E73"  # blue, was '#2ca02c'

    standalone = ax is None
    idx_to_role = {v: k for k, v in node_map.items()}
    n_E, n_V = B_mean.shape
    epsilon = 1e-5

    # ── 1. GREEN + FAIL-bucket test: vs. chance baseline 1/V ──
    p = np.clip(B_mean, epsilon, 1 - epsilon)
    chance_baseline = 1.0 / n_V
    logit_p = np.log(p / (1 - p))
    logit_baseline = np.log(chance_baseline / (1 - chance_baseline))
    std_logit = B_std / (p * (1 - p))
    se_logit = (std_logit / np.sqrt(k_folds)) + 1e-9
    t_matrix = (logit_p - logit_baseline) / se_logit  # (n_E, n_V)

    raw_assigned_states = np.argmax(B_mean, axis=0)
    max_probs = np.max(B_mean, axis=0)

    # assigned_states: Fail ONLY if top state fails the chance test.
    assigned_states = np.zeros(n_V, dtype=int)
    for v in range(n_V):
        e1 = raw_assigned_states[v]
        if t_matrix[e1, v] >= t_critical:
            assigned_states[v] = e1
        else:
            assigned_states[v] = n_E  # Fail: not even significant vs. chance

    # ── 2. Dominance test (separate, per-vertex, does NOT affect Fail bucket) ──
    order = np.argsort(-B_mean, axis=0)
    top1_state = order[0]
    top2_state = order[1] if n_E > 1 else order[0]

    dominance_stat = np.zeros(n_V)

    if B_stack is not None:
        b_stack = np.clip(B_stack, epsilon, 1 - epsilon)  # (n_folds, n_E, n_V)
        logit_stack = np.log(b_stack / (1 - b_stack))
        n_folds_actual = B_stack.shape[0]

        for v in range(n_V):
            e1, e2 = top1_state[v], top2_state[v]
            if e1 == e2:
                dominance_stat[v] = np.inf
                continue
            d = logit_stack[:, e1, v] - logit_stack[:, e2, v]
            mean_d = d.mean()
            sd_d = d.std(ddof=1) + 1e-9
            se_d = sd_d / np.sqrt(n_folds_actual)
            dominance_stat[v] = mean_d / se_d
        dominance_note = f"paired test on raw B, n={B_stack.shape[0]} folds"
    else:
        for v in range(n_V):
            e1, e2 = top1_state[v], top2_state[v]
            if e1 == e2:
                dominance_stat[v] = np.inf
                continue
            diff = logit_p[e1, v] - logit_p[e2, v]
            se_diff = np.sqrt(se_logit[e1, v] ** 2 + se_logit[e2, v] ** 2)
            dominance_stat[v] = diff / se_diff
        dominance_note = "unpaired Welch approximation (B_stack not provided)"

    # is_dominant: only meaningful (and only drawn) for non-Fail vertices
    is_dominant = np.zeros(n_V, dtype=bool)
    for v in range(n_V):
        if assigned_states[v] != n_E and dominance_stat[v] >= t_critical:
            is_dominant[v] = True

    # ── 3. Sort and Structure Data (grouping by chance-only assigned_states) ──
    sort_data = [(v, assigned_states[v], max_probs[v]) for v in range(n_V)]
    sort_data.sort(key=lambda x: (x[1], -x[2]))

    perm = [item[0] for item in sort_data]
    x_labels = [f"{idx_to_role.get(v, f'Node {v}')} (Fail)" if s == n_E else idx_to_role.get(v, f'Node {v}')
               for v, s, _ in sort_data]

    B_plot = B_mean[:, perm].copy()
    t_plot = t_matrix[:, perm].copy()

    if standalone:
        fig, ax = plt.subplots(
            figsize=(max(16, n_V * 0.5), max(8, n_E * 1.0)),
            layout="constrained", facecolor='white'
        )
    else:
        fig = ax.figure

    heatmap = sns.heatmap(B_plot, ax=ax, cmap="Blues",
                vmin=0.0, vmax=max(B_plot.max(), 0.20),
                linewidths=0.5, linecolor='lightgrey',
                cbar_kws={'pad': 0.02})

    cbar = ax.collections[0].colorbar
    cbar.set_label(r'Mean Emission Probability ($\bar{B}_{e,v}$)', labelpad=10)

    ax.set_xticks(np.arange(n_V) + 0.5)
    ax.set_yticks(np.arange(n_E) + 0.5)
    ax.set_xticklabels(x_labels, rotation=45, ha="right")
    ax.set_yticklabels([f"State {i}" for i in range(n_E)], rotation=0)

    # 4. BLUE boxes (was GREEN): every (e, v) cell significantly above chance, any state
    if show_significant_membership:
        for e in range(n_E):
            for v in range(n_V):
                if t_plot[e, v] >= t_critical:
                    if exclude_argmax_from_green and e == raw_assigned_states[perm[v]]:
                        continue
                    rect = patches.Rectangle(
                        (v, e), 1, 1,
                        linewidth=1.5, edgecolor=C_MEMBER,
                        facecolor='none', zorder=9)
                    ax.add_patch(rect)

    # 5. FAIL block (black dashed) -- based on assigned_states == n_E only
    current_state = sort_data[0][1]
    start_idx = 0

    for i in range(1, n_V + 1):
        if i == n_V or sort_data[i][1] != current_state:
            width = i - start_idx
            if current_state == n_E:
                rect = patches.Rectangle((start_idx, 0), width, n_E,
                                         linewidth=2, edgecolor='black', linestyle='--', facecolor='none', zorder=10)
                ax.add_patch(rect)
            start_idx = i
            if i < n_V:
                current_state = sort_data[i][1]

    # 6. VERMILLION boxes (was RED): merge adjacent dominant vertices (same
    # state row, consecutive columns) into a single outlined block, instead
    # of drawing one square per cell.
    start_idx = None
    current_state_row = None

    for col_idx in range(n_V + 1):
        if col_idx < n_V:
            v = perm[col_idx]
            dom = is_dominant[v]
            state_row = assigned_states[v] if dom else None
        else:
            dom = False
            state_row = None

        if dom and start_idx is None:
            start_idx = col_idx
            current_state_row = state_row
        elif dom and state_row != current_state_row:
            width = col_idx - start_idx
            rect = patches.Rectangle((start_idx, current_state_row), width, 1,
                                     linewidth=2, edgecolor=C_DOMINANT, facecolor='none', zorder=11)
            ax.add_patch(rect)
            start_idx = col_idx
            current_state_row = state_row
        elif not dom and start_idx is not None:
            width = col_idx - start_idx
            rect = patches.Rectangle((start_idx, current_state_row), width, 1,
                                     linewidth=2, edgecolor=C_DOMINANT, facecolor='none', zorder=11)
            ax.add_patch(rect)
            start_idx = None
            current_state_row = None

    ax.set_ylabel("Discovered Tactical States", labelpad=15)

    if show_significant_membership and standalone:
        legend_handles = [
            patches.Patch(facecolor='none', edgecolor=C_DOMINANT, linewidth=3, label='Dominant (top state significantly > runner-up)'),
            patches.Patch(facecolor='none', edgecolor=C_MEMBER, linewidth=1.5, label=r'Significantly $>1/V$ (any state)'),
            patches.Patch(facecolor='none', edgecolor='black', linewidth=2, linestyle='--', label='Fail (not significant vs. chance)'),
        ]
        ax.legend(handles=legend_handles, loc='upper right',
                 bbox_to_anchor=(1.0, 1.15), ncol=3, frameon=False)

    if standalone:
        print(f"Dominance test method: {dominance_note}")
        fig.savefig(out_path, bbox_inches='tight')
        plt.close(fig)
        print(f"saved → {out_path}")

    return ax


    
def plot_robust_data_driven_clusters_max(B_mean, B_std, node_map, k_folds, ax=None,
                                     out_path="robust_clusters.png", t_critical=2.26):
    standalone = ax is None
    idx_to_role = {v: k for k, v in node_map.items()}
    n_E, n_V = B_mean.shape

    # 1. Delta-Method Logit Thresholding
    epsilon = 1e-5
    p = np.clip(B_mean, epsilon, 1 - epsilon)

    chance_baseline = 1.0 / n_V
    logit_p = np.log(p / (1 - p))
    logit_baseline = np.log(chance_baseline / (1 - chance_baseline))

    std_logit = B_std / (p * (1 - p))
    se_logit = (std_logit / np.sqrt(k_folds)) + 1e-9
    t_matrix = (logit_p - logit_baseline) / se_logit

    raw_assigned_states = np.argmax(B_mean, axis=0)
    max_probs = np.max(B_mean, axis=0)

    assigned_states = np.zeros(n_V, dtype=int)
    for v in range(n_V):
        t_value = t_matrix[raw_assigned_states[v], v]
        if t_value >= t_critical:
            assigned_states[v] = raw_assigned_states[v]
        else:
            assigned_states[v] = n_E

    # 2. Sort and Structure Data
    sort_data = [(v, assigned_states[v], max_probs[v]) for v in range(n_V)]
    sort_data.sort(key=lambda x: (x[1], -x[2]))

    perm = [item[0] for item in sort_data]
    x_labels = [f"{idx_to_role.get(v, f'Node {v}')} (Fail)" if s == n_E else idx_to_role.get(v, f'Node {v}')
               for v, s, _ in sort_data]

    B_plot = B_mean[:, perm].copy()

    if standalone:
        fig, ax = plt.subplots(
            figsize=(max(16, n_V * 0.5), max(8, n_E * 1.0)),
            layout="constrained", facecolor='white'
        )
    else:
        fig = ax.figure

    heatmap = sns.heatmap(B_plot, ax=ax, cmap="Blues",
                vmin=0.0, vmax=max(B_plot.max(), 0.20),
                linewidths=0.5, linecolor='lightgrey',
                cbar_kws={'pad': 0.02})

    cbar = ax.collections[0].colorbar
    cbar.set_label(r'Mean Emission Probability ($\bar{B}_{e,v}$)', labelpad=10)

    ax.set_xticks(np.arange(n_V) + 0.5)
    ax.set_yticks(np.arange(n_E) + 0.5)
    ax.set_xticklabels(x_labels, rotation=45, ha="right")
    ax.set_yticklabels([f"State {i}" for i in range(n_E)], rotation=0)

    # 4. Draw Tactical Bounding Boxes
    current_state = sort_data[0][1]
    start_idx = 0

    for i in range(1, n_V + 1):
        if i == n_V or sort_data[i][1] != current_state:
            width = i - start_idx
            if current_state != n_E:
                rect = patches.Rectangle((start_idx, current_state), width, 1,
                                         linewidth=3, edgecolor='red', facecolor='none', zorder=10)
            else:
                rect = patches.Rectangle((start_idx, 0), width, n_E,
                                         linewidth=2, edgecolor='black', linestyle='--', facecolor='none', zorder=10)
            ax.add_patch(rect)
            start_idx = i
            if i < n_V:
                current_state = sort_data[i][1]

    ax.set_ylabel("Discovered Tactical States", labelpad=15)

    if standalone:
        fig.savefig(out_path, bbox_inches='tight')
        plt.close(fig)
        print(f"saved → {out_path}")

    return ax



def build_manual_labels(data_by_k, t_critical=2.26, top_n=3):
    """
    Auto-generate short labels per state: names of its DOMINANT vertices
    (single label per vertex, matching plot_cluster_evolution's boxes),
    with the true integer vertex count -- no more fractional/soft-overlap
    counting.
    """
    labels = {}
    for K, entry in data_by_k.items():
        if len(entry) == 5:
            B_mean, B_std, nm, k_folds, B_stack = entry
        else:
            B_mean, B_std, nm, k_folds = entry
            B_stack = None

        assignments = compute_dominant_state_assignments(
            B_mean, B_std, nm, k_folds, t_critical=t_critical, B_stack=B_stack)
        n_E = B_mean.shape[0]
        labels[K] = {}

        for e in range(n_E):
            members = [role for role, label in assignments.items() if label == e]
            count = len(members)
            names = ", ".join(members[:top_n])
            if count > top_n:
                names += f" +{count - top_n}"
            labels[K][e] = f"{names}\n({count})"



    return labels


manual_colors = {
    5: {
        # whichever integer state ID corresponds to "Left & Right Wing / Center Forward"
        1: "#A67C71",   # or any distinct hex you want to signal "new, ex-Fail origin"
    },
}

manual_labels = {
    3: {
        0: "Left & Right Center Midfield \n(2)",       # Center Attacking Midfield, Center Back, Center Defensive Midfield +6
        1: "Left & Right Center Forward \n Left Back \n (3)",                   # Left Defensive Midfield, Right Back, Right Center Back +1
        2: "Left & Right Midfield\n Left Center Back\n(3)",              # Left Center Midfield, Right Center Midfield                  # Left Back, Left Center Forward, Right Center Forward
    },
    5: {
        0: "Left Center Forward \n Left Back \n Right Back\n(3)",         # Center Attacking Midfield, Center Back, Center Defensive Midfield +3
        1: "Left & Right Wing\n Center Forward\n(3)",                    # Right Center Forward
        2: "Left & Right Center Midfield \n(2)",                    # Center Forward, Left Wing, Right Wing
        3: "Left & Right Midfield \nRight Defensive Midfield \n Right Center Back \n(4)",               # Left Center Midfield, Right Center Midfield
        4: "Left Back \n Left Defensive Midfield",             # Left Midfield, Right Center Back, Right Defensive Midfield                 # Left Back, Left Defensive Midfield
    },
    7: { 
        0: "Right Midfield\n(1)",          
        1: "Left Defensive Midfield \n Right Center Forward\n(2)",                       # Right Center Back, Right Defensive Midfield
        2: "Left Midfield\n(1)",                # Left Center Midfield, Right Center Midfield
        3: "Right Back \n Left Center Forward \n(2)",
        4: "Left Back \n(2)",
        5: "Left Center Back \n(1)",
        6: "Left & Right Center Midfield\n(2)",                    # Left Center Forward, Right Back
    },
}

# Expected to already be defined/imported from your main script's color
# palette (Okabe-Ito). Included here as a safe fallback if this file is
# ever run standalone.
try:
    C_SPINE
except NameError:
    C_SPINE = "#333333"



def compute_state_assignments(B_mean, B_std, node_map, k_folds, t_critical=2.26):
    """
    Vertex -> set of significant discovered-state memberships, using the
    SAME full delta-method logit thresholding (vs. uniform baseline,
    Nadeau-Bengio corrected) as the "significant > 1/V" green boxes in
    plot_robust_data_driven_clusters. A vertex can now belong to MULTIPLE
    states simultaneously (soft/overlapping membership), not just its
    single argmax state.

    Returns dict {vertex_name: frozenset(state_indices)}. An empty
    frozenset means "Fail" -- no state clears the significance threshold
    for that vertex.
    """
    idx_to_role = {v: k for k, v in node_map.items()}
    n_E, n_V = B_mean.shape

    epsilon = 1e-5
    p = np.clip(B_mean, epsilon, 1 - epsilon)
    chance_baseline = 1.0 / n_V
    logit_p = np.log(p / (1 - p))
    logit_baseline = np.log(chance_baseline / (1 - chance_baseline))
    std_logit = B_std / (p * (1 - p))
    se_logit = (std_logit / np.sqrt(k_folds)) + 1e-9
    t_matrix = (logit_p - logit_baseline) / se_logit  # (n_E, n_V), every cell

    assignments = {}
    for v in range(n_V):
        vertex_name = idx_to_role.get(v, f"Node {v}")
        significant_states = frozenset(
            e for e in range(n_E) if t_matrix[e, v] >= t_critical
        )
        assignments[vertex_name] = significant_states  # empty frozenset = Fail

    return assignments

def compute_state_assignments_max(B_mean, B_std, node_map, k_folds, t_critical=2.26):
    """
    Vertex -> discovered-state assignment, using the same confidence-
    thresholding logic as plot_robust_data_driven_clusters (delta-method
    logit thresholding against chance baseline, Nadeau-Bengio corrected).

    Returns dict {vertex_name: state_label}, where state_label is either
    an int (the assigned state index) or "Fail".
    """
    idx_to_role = {v: k for k, v in node_map.items()}
    n_E, n_V = B_mean.shape

    epsilon = 1e-5
    p = np.clip(B_mean, epsilon, 1 - epsilon)
    chance_baseline = 1.0 / n_V
    logit_p = np.log(p / (1 - p))
    logit_baseline = np.log(chance_baseline / (1 - chance_baseline))
    std_logit = B_std / (p * (1 - p))
    se_logit = (std_logit / np.sqrt(k_folds)) + 1e-9
    t_matrix = (logit_p - logit_baseline) / se_logit

    raw_assigned_states = np.argmax(B_mean, axis=0)

    assignments = {}
    for v in range(n_V):
        vertex_name = idx_to_role.get(v, f"Node {v}")
        t_value = t_matrix[raw_assigned_states[v], v]
        if t_value >= t_critical:
            assignments[vertex_name] = int(raw_assigned_states[v])
        else:
            assignments[vertex_name] = "Fail"

    return assignments


def _lighten(rgb, amount):
    """amount in [0,1]: 0 = original color, 1 = white."""
    r, g, b = rgb
    return (r + (1 - r) * amount, g + (1 - g) * amount, b + (1 - b) * amount)


def plot_cluster_evolution_max(data_by_k, out_path, t_critical=2.26,
                           title="", figsize=(13, 12),
                           column_gap=1.2, box_width=0.54,
                           min_ribbon_alpha=0.15, max_ribbon_alpha=0.75,
                           manual_labels=None, fail_height_scale=0.3,
                           n_barycenter_passes=4):
    manual_labels = manual_labels or {}
    k_values = list(data_by_k.keys())
    n_cols = len(k_values)

    # 1. Compute assignments for every K
    assignments_by_k = {}
    for K in k_values:
        B_mean, B_std, node_map, k_folds = data_by_k[K]
        assignments_by_k[K] = compute_state_assignments(
            B_mean, B_std, node_map, k_folds, t_critical=t_critical)

    def raw_states(assignments):
        return sorted({s for s in assignments.values() if s != "Fail"})

    col_states_raw = {K: raw_states(assignments_by_k[K]) for K in k_values}

    def flow_between(K0, K1, s0, s1):
        a0, a1 = assignments_by_k[K0], assignments_by_k[K1]
        shared = set(a0.keys()) & set(a1.keys())
        return sum(1 for v in shared if a0[v] == s0 and a1[v] == s1)

    # ------------------------------------------------------------------
    # 2. Ordering: barycenter heuristic to reduce ribbon crossings.
    #    Order K=0 by size (descending). Then, for each subsequent column,
    #    order states by the mean position of the K-1 states they draw
    #    the most flow from (their "parents"), iterated a few passes for
    #    stability. Fail is always placed last (top of stack).
    # ------------------------------------------------------------------
    order = {}
    order[k_values[0]] = sorted(
        col_states_raw[k_values[0]],
        key=lambda s: -sum(1 for v in assignments_by_k[k_values[0]].values() if v == s)
    )

    for i in range(1, n_cols):
        K0, K1 = k_values[i - 1], k_values[i]
        pos0 = {s: idx for idx, s in enumerate(order[K0])}
        states1 = col_states_raw[K1]

        def barycenter(s1):
            weights = [(flow_between(K0, K1, s0, s1), pos0[s0]) for s0 in order[K0]]
            total = sum(w for w, _ in weights)
            if total == 0:
                return len(order[K0]) / 2  # no parent signal -> middle
            return sum(w * p for w, p in weights) / total

        order[K1] = sorted(states1, key=barycenter)

    # A couple of extra smoothing passes (barycenter both directions)
    for _ in range(n_barycenter_passes):
        for i in range(1, n_cols):
            K0, K1 = k_values[i - 1], k_values[i]
            pos0 = {s: idx for idx, s in enumerate(order[K0])}

            def barycenter(s1):
                weights = [(flow_between(K0, K1, s0, s1), pos0[s0]) for s0 in order[K0]]
                total = sum(w for w, _ in weights)
                if total == 0:
                    return order[K1].index(s1)
                return sum(w * p for w, p in weights) / total

            order[K1] = sorted(order[K1], key=barycenter)

    for K in k_values:
        if "Fail" in assignments_by_k[K].values():
            order[K] = order[K] + ["Fail"]

    col_states = order  # final display order per column

    # ------------------------------------------------------------------
    # 3. Lineage-based coloring: base hue assigned at column 0 by size
    #    rank; each subsequent state inherits the color of whichever
    #    K-1 state contributes the MOST vertices to it, lightened a
    #    notch so parent and child are visually related but distinct.
    # ------------------------------------------------------------------
    BASE_PALETTE = ["#1f77b4", "#2ca02c", "#ff7f0e", "#9467bd", "#8c564b",
                    "#e377c2", "#17becf", "#bcbd22", "#7f7f7f", "#d62728"]
    FAIL_COLOR = "#999999"

    color_of = {}
    for idx, s in enumerate(col_states[k_values[0]]):
        color_of[(k_values[0], s)] = to_rgb(BASE_PALETTE[idx % len(BASE_PALETTE)])

    for i in range(1, n_cols):
        K0, K1 = k_values[i - 1], k_values[i]
        for s1 in col_states[K1]:
            if s1 == "Fail":
                color_of[(K1, s1)] = to_rgb(FAIL_COLOR)
                continue
            flows = [(flow_between(K0, K1, s0, s1), s0) for s0 in col_states[K0] if s0 != "Fail"]
            flows.sort(reverse=True)
            if flows and flows[0][0] > 0:
                parent = flows[0][1]
                parent_color = color_of[(K0, parent)]
                # lighten a bit per generation so repeated inheritance
                # doesn't collapse everything to white, but stays related
                color_of[(K1, s1)] = _lighten(parent_color, 0.18)
            else:
                # no meaningful parent -> assign a fresh, unused base color
                used = {tuple(np.round(c, 3)) for (kk, ss), c in color_of.items() if kk == K1}
                for cand in BASE_PALETTE:
                    rgb = to_rgb(cand)
                    if tuple(np.round(rgb, 3)) not in used:
                        color_of[(K1, s1)] = rgb
                        break

    # ------------------------------------------------------------------
    # 4. Layout + drawing
    # ------------------------------------------------------------------
    fig, ax = plt.subplots(figsize=figsize)
    x_positions = {K: i * column_gap for i, K in enumerate(k_values)}

    def _h_mult(s):
        return fail_height_scale if s == "Fail" else 1.0

    node_boxes = {}
    for K in k_values:
        states = col_states[K]
        counts = [sum(1 for v in assignments_by_k[K].values() if v == s) for s in states]
        total = sum(c * _h_mult(s) for s, c in zip(states, counts))
        gap = 0.03 * total   
        y = 0.0
        for s, c in zip(states, counts):
            h = c * _h_mult(s)
            color = color_of[(K, s)]
            x = x_positions[K]
            rect = patches.FancyBboxPatch(
                (x - box_width / 2, y), box_width, h,
                boxstyle="round,pad=0.01", linewidth=plt.rcParams["axes.linewidth"],
                edgecolor=C_SPINE, facecolor=color, zorder=3)
            ax.add_patch(rect)
            label = manual_labels.get(K, {}).get(s, "Fail" if s == "Fail" else f"S{s}")
            ax.text(x, y + h / 2, label, ha="center", va="center",
                   fontsize=plt.rcParams["legend.fontsize"], fontweight="normal",
                   zorder=4, color="black")
            node_boxes[(K, s)] = (x, y, y + h)
            y += h + gap

    max_top = max(top for (_, _, top) in node_boxes.values())
    ax.set_xlim(-column_gap * 0.3, x_positions[k_values[-1]] + column_gap * 0.3)
    ax.set_ylim(-max_top * 0.02, max_top * 1.05)

    def bezier_ribbon(x0, y0_lo, y0_hi, x1, y1_lo, y1_hi, color, alpha):
        cx = (x0 + x1) / 2
        verts = [
            (x0, y0_lo), (cx, y0_lo), (cx, y1_lo), (x1, y1_lo),
            (x1, y1_hi), (cx, y1_hi), (cx, y0_hi), (x0, y0_hi),
            (x0, y0_lo),
        ]
        codes = [MplPath.MOVETO, MplPath.CURVE4, MplPath.CURVE4, MplPath.CURVE4,
                MplPath.LINETO, MplPath.CURVE4, MplPath.CURVE4, MplPath.CURVE4,
                MplPath.CLOSEPOLY]
        path = MplPath(verts, codes)
        ax.add_patch(patches.PathPatch(path, facecolor=color, edgecolor="none",
                                       alpha=alpha, zorder=1))

    all_flows = []
    for i in range(n_cols - 1):
        K0, K1 = k_values[i], k_values[i + 1]
        for s0 in col_states[K0]:
            for s1 in col_states[K1]:
                f = flow_between(K0, K1, s0, s1)
                if f > 0:
                    all_flows.append(f)
    max_flow = max(all_flows) if all_flows else 1

    for i in range(n_cols - 1):
        K0, K1 = k_values[i], k_values[i + 1]
        cursor0 = {s: node_boxes[(K0, s)][1] for s in col_states[K0]}
        cursor1 = {s: node_boxes[(K1, s)][1] for s in col_states[K1]}

        for s0 in col_states[K0]:
            for s1 in col_states[K1]:
                flow = flow_between(K0, K1, s0, s1)
                if flow == 0:
                    continue
                x0, _, _ = node_boxes[(K0, s0)]
                x1, _, _ = node_boxes[(K1, s1)]

                flow0 = flow * _h_mult(s0)
                flow1 = flow * _h_mult(s1)

                y0_lo = cursor0[s0]; y0_hi = y0_lo + flow0; cursor0[s0] = y0_hi
                y1_lo = cursor1[s1]; y1_hi = y1_lo + flow1; cursor1[s1] = y1_hi

                color = color_of[(K0, s0)]
                alpha = min_ribbon_alpha + (max_ribbon_alpha - min_ribbon_alpha) * (flow / max_flow)
                bezier_ribbon(x0 + box_width / 2, y0_lo, y0_hi,
                             x1 - box_width / 2, y1_lo, y1_hi, color, alpha)

    ax.set_xticks(list(x_positions.values()))
    ax.set_xticklabels([f"$K={K}$" for K in k_values],fontsize=24)
    ax.set_yticks([])
    for spine in ["top", "right", "left"]:
        ax.spines[spine].set_visible(False)
    ax.spines["bottom"].set_linewidth(plt.rcParams["axes.linewidth"])
    ax.spines["bottom"].set_color(C_SPINE)
    if title:
        ax.set_title(title, pad=14)

    ax.text(0.5, -0.10, "Note: Fail category height compressed "
           f"(\u00d7{fail_height_scale:.1f}) relative to true count for legibility.",
           transform=ax.transAxes, ha="center", fontsize=plt.rcParams["xtick.labelsize"],
           style="italic", clip_on=False)

    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight", dpi=300)
    plt.close(fig)
    print(f"saved -> {out_path}")


def compute_dominant_state_assignments(B_mean, B_std, node_map, k_folds,
                                        t_critical=2.26, B_stack=None):
    """
    Per-vertex assignment using the SAME dominance logic as
    plot_robust_data_driven_clusters: each vertex gets exactly ONE label,
    not a set of chance-significant states.

    Returns dict: node_role -> label, where label is one of:
      - an int state index e, if the vertex clears the chance test (1/V)
        AND its top state significantly beats its runner-up (dominance test)
      - "Ambiguous", if it clears chance but does NOT dominate its runner-up
      - "Fail", if it does not even clear the chance test
    """
    idx_to_role = {v: k for k, v in node_map.items()}
    n_E, n_V = B_mean.shape
    epsilon = 1e-5

    # ── Chance test vs. 1/V ──
    p = np.clip(B_mean, epsilon, 1 - epsilon)
    chance_baseline = 1.0 / n_V
    logit_p = np.log(p / (1 - p))
    logit_baseline = np.log(chance_baseline / (1 - chance_baseline))
    std_logit = B_std / (p * (1 - p))
    se_logit = (std_logit / np.sqrt(k_folds)) + 1e-9
    t_matrix = (logit_p - logit_baseline) / se_logit  # (n_E, n_V)

    raw_assigned_states = np.argmax(B_mean, axis=0)

    clears_chance = np.zeros(n_V, dtype=bool)
    for v in range(n_V):
        e1 = raw_assigned_states[v]
        clears_chance[v] = t_matrix[e1, v] >= t_critical

    # ── Dominance test (top1 vs top2), same as B-heatmap version ──
    order = np.argsort(-B_mean, axis=0)
    top1_state = order[0]
    top2_state = order[1] if n_E > 1 else order[0]

    dominance_stat = np.zeros(n_V)
    if B_stack is not None:
        b_stack = np.clip(B_stack, epsilon, 1 - epsilon)
        logit_stack = np.log(b_stack / (1 - b_stack))
        n_folds_actual = B_stack.shape[0]
        for v in range(n_V):
            e1, e2 = top1_state[v], top2_state[v]
            if e1 == e2:
                dominance_stat[v] = np.inf
                continue
            d = logit_stack[:, e1, v] - logit_stack[:, e2, v]
            mean_d, sd_d = d.mean(), d.std(ddof=1) + 1e-9
            dominance_stat[v] = mean_d / (sd_d / np.sqrt(n_folds_actual))
    else:
        for v in range(n_V):
            e1, e2 = top1_state[v], top2_state[v]
            if e1 == e2:
                dominance_stat[v] = np.inf
                continue
            diff = logit_p[e1, v] - logit_p[e2, v]
            se_diff = np.sqrt(se_logit[e1, v] ** 2 + se_logit[e2, v] ** 2)
            dominance_stat[v] = diff / se_diff

    # ── Final single-label assignment ──
    assignments = {}
    for v in range(n_V):
        role = idx_to_role.get(v, f"Node {v}")
        if not clears_chance[v]:
            assignments[role] = "Fail"
        elif dominance_stat[v] >= t_critical:
            assignments[role] = int(raw_assigned_states[v])
        else:
            assignments[role] = "Ambiguous"
    return assignments


### CHECK SUBSETS 


def _significance_mask(B_mean, B_std, k_folds, alpha=0.05):
    """
    Same chance-baseline delta-method logit test used throughout this
    pipeline (plot_robust_data_driven_clusters step 1): a vertex is
    "significant" for a given state if its emission probability is
    statistically distinguishable from the uniform chance baseline 1/V,
    using ordinary fold-to-fold SEM (not NB-corrected -- consistent with
    the earlier decision to keep this specific test as standard,
    uncorrected descriptive statistics, reserving NB correction for the
    paired model-comparison tables elsewhere in the paper).
    """
    n_E, n_V = B_mean.shape
    epsilon = 1e-5
    t_critical = 2.26
 
    p = np.clip(B_mean, epsilon, 1 - epsilon)
    chance_baseline = 1.0 / n_V
    logit_p = np.log(p / (1 - p))
    logit_baseline = np.log(chance_baseline / (1 - chance_baseline))
    std_logit = B_std / (p * (1 - p))
    se_logit = (std_logit / np.sqrt(k_folds)) + 1e-9
    t_matrix = (logit_p - logit_baseline) / se_logit
 
    return t_matrix >= t_critical  # (n_E, n_V) boolean
 
def compute_subset_fraction_across_K(B_list, B_std_list, K_list, k_folds,
                                      alpha=0.05, tolerance=0, verbose=False):
    """
    Given B matrices fit at a sequence of increasing K values, computes,
    for each consecutive pair (K_list[i-1] -> K_list[i]), the fraction of
    K_list[i]'s hyperedges that are a subset of at least one hyperedge at
    K_list[i-1] -- i.e. each matrix is tested as a refinement of ONLY the
    matrix immediately before it in the sequence, not of every smaller K.

    Parameters
    ----------
    B_list, B_std_list : list of ndarray
        B_list[i], B_std_list[i] are the mean/std emission matrices for
        K_list[i]. Must be given in the same increasing-K order as K_list.
    K_list : list of int
        Sorted ascending, 1:1 with B_list/B_std_list. Values don't need
        to be consecutive integers (e.g. [15, 23, 31] is fine).
    k_folds : int or list of int
        Folds used to fit each B. A single int is broadcast to all K's;
        a list must match len(K_list) (needed since different K's may
        have been fit with different k_folds, as in your K=15 vs K=23 case).
    alpha, tolerance : passed through to the significance mask / subset test.
    verbose : bool
        Print per-K subset details as each pair is processed.

    Returns
    -------
    dict with:
      'K_pairs': list of (K_small, K_large) tuples, one per consecutive step
      'fractions': list of float, subset fraction per step
      'n_subset', 'n_total_nonempty': lists of int, per step
      'results': list of the full per-step dict from
                 compute_hyperedge_subset_fraction_from_masks
    """
    n = len(B_list)
    assert len(B_std_list) == n and len(K_list) == n, \
        "B_list, B_std_list, K_list must all be the same length"
    assert list(K_list) == sorted(K_list), "K_list must be sorted ascending"

    if isinstance(k_folds, (int, np.integer)):
        k_folds_list = [k_folds] * n
    else:
        k_folds_list = list(k_folds)
        assert len(k_folds_list) == n, "k_folds list must match len(K_list)"

    # Compute each significance mask once (not once per pair)
    masks = [_significance_mask(B_list[i], B_std_list[i], k_folds_list[i], alpha=alpha)
             for i in range(n)]

    K_pairs, fractions, n_subset_list, n_total_list, results = [], [], [], [], []

    for i in range(1, n):
        K_small, K_large = K_list[i - 1], K_list[i]
        if verbose:
            print(f"\n=== K={K_small} -> K={K_large} ===")
        res = _subset_fraction_from_masks(masks[i - 1], masks[i],
                                          tolerance=tolerance, verbose=verbose)
        K_pairs.append((K_small, K_large))
        fractions.append(res['fraction'])
        n_subset_list.append(res['n_subset'])
        n_total_list.append(res['n_total_nonempty'])
        results.append(res)

    return {
        'K_pairs': K_pairs,
        'fractions': fractions,
        'n_subset': n_subset_list,
        'n_total_nonempty': n_total_list,
        'results': results,
    }
def print_subset_fraction_latex_table(result, caption="Consistency of hyperedge refinement across K.",
                                      label="tab:subset_fraction_across_K"):
    K_pairs = result['K_pairs']
    rows = result['results']  # full per-step dicts, includes the new fields

    lines = []
    lines.append(r"\begin{table}[h]")
    lines.append(r"\centering")
    lines.append(r"\begin{tabular}{c c c c c c}")
    lines.append(r"\toprule")
    lines.append(r"$K_{\mathrm{small}} \to K_{\mathrm{large}}$ & Subset & Unique parent & "
                r"Orphaned & Jaccard & Support ($e \to e'$) \\")
    lines.append(r"\midrule")

    for (K_small, K_large), r in zip(K_pairs, rows):
        frac_str = f"{r['fraction']*100:.1f}\\%" if not np.isnan(r['fraction']) else "--"
        uniq_str = f"{r['unique_fraction']*100:.1f}\\%" if not np.isnan(r['unique_fraction']) else "--"
        orph_str = f"{r['orphan_fraction']*100:.1f}\\%" if not np.isnan(r['orphan_fraction']) else "--"
        jacc_str = f"{r['avg_jaccard']:.3f}" if not np.isnan(r['avg_jaccard']) else "--"
        support_str = f"{r['avg_support_small']:.1f} $\\to$ {r['avg_support_large']:.1f}"
        lines.append(f"${K_small} \\to {K_large}$ & {frac_str} & {uniq_str} & {orph_str} & "
                     f"{jacc_str} & {support_str} \\\\")

    lines.append(r"\bottomrule")
    lines.append(r"\end{tabular}")
    lines.append(rf"\caption{{{caption}}}")
    lines.append(rf"\label{{{label}}}")
    lines.append(r"\end{table}")

    table_str = "\n".join(lines)
    print(table_str)
    return table_str

def plot_subset_fraction_across_K(B_list, B_std_list, K_list, k_folds,
                                  alpha=0.05, tolerance=0, ax=None,
                                  title="Refinement consistency across K",
                                  out_path=None, verbose=False):
    """
    Computes (via compute_subset_fraction_across_K) and plots the fraction
    of hyperedges at each K that are a subset of at least one hyperedge at
    the immediately preceding (smaller) K in the sequence.

    x-axis: K_large for each consecutive step
    y-axis: subset fraction, annotated with n_subset/n_total_nonempty

    Returns
    -------
    ax, result  (result is the dict from compute_subset_fraction_across_K)
    """
    result = compute_subset_fraction_across_K(B_list, B_std_list, K_list, k_folds,
                                              alpha=alpha, tolerance=tolerance,
                                              verbose=verbose)

    standalone = ax is None
    if standalone:
        fig, ax = plt.subplots(figsize=(6, 4), layout="constrained")
    else:
        fig = ax.figure

    x = [K_large for (_, K_large) in result['K_pairs']]
    y = result['fractions']

    ax.plot(x, y, marker='o', color='#0072B2', linewidth=1.5)
    ax.set_ylim(-0.05, 1.05)
    ax.set_xticks(x)
    ax.set_xlabel(r"$K_{\mathrm{large}}$ (each step vs. its immediate predecessor)", labelpad=8)
    ax.set_ylabel("Fraction of subset hyperedges", labelpad=8)
    ax.set_title(title, fontweight="bold", pad=14)

    for xi, yi, ns, nt in zip(x, y, result['n_subset'], result['n_total_nonempty']):
        ax.annotate(f"{ns}/{nt}", (xi, yi), textcoords="offset points",
                   xytext=(0, 8), ha='center',
                   fontsize=plt.rcParams["xtick.labelsize"] * 0.8)

    if standalone and out_path:
        fig.savefig(out_path, bbox_inches='tight')
        plt.close(fig)
        print(f"saved → {out_path}")

    return ax, result
 
 
def compute_hyperedge_subset_fraction_from_masks(mask_small, mask_large,
                                                  tolerance=0, verbose=True):
    """
    Same as compute_hyperedge_subset_fraction, but takes precomputed
    boolean significance masks directly -- use this if B_small and
    B_large were fit with different k_folds (and therefore need separate
    _significance_mask calls with their own correct k_folds before
    calling this function).
    """
    return _subset_fraction_from_masks(mask_small, mask_large, tolerance=tolerance,
                                       verbose=verbose)
 
def _subset_fraction_from_masks(mask_small, mask_large, tolerance=0, verbose=True):
    n_small = mask_small.shape[0]
    n_large = mask_large.shape[0]

    n_subset = 0
    n_total_nonempty = 0
    n_unique_match = 0
    n_ambiguous_match = 0
    matches = {}
    jaccard_best = []  # best-match Jaccard overlap per non-empty K_large state
    small_used = set()  # which K_small states were matched by >=1 K_large state

    for j in range(n_large):
        large_support = mask_large[j]
        support_size = large_support.sum()
        if support_size == 0:
            continue
        n_total_nonempty += 1

        matching_small_states = []
        best_jaccard = 0.0
        for i in range(n_small):
            small_support = mask_small[i]
            n_extra = (large_support & ~small_support).sum()
            union = (large_support | small_support).sum()
            inter = (large_support & small_support).sum()
            jaccard = inter / union if union > 0 else 0.0
            best_jaccard = max(best_jaccard, jaccard)
            if n_extra <= tolerance:
                matching_small_states.append(i)

        jaccard_best.append(best_jaccard)

        if matching_small_states:
            n_subset += 1
            matches[j] = matching_small_states
            small_used.update(matching_small_states)
            if len(matching_small_states) == 1:
                n_unique_match += 1
            else:
                n_ambiguous_match += 1

        if verbose:
            status = f"subset of {matching_small_states}" if matching_small_states else "NOT a subset of any K_small state"
            print(f"  K_large state {j} (support size {support_size}): {status}")

    fraction = n_subset / n_total_nonempty if n_total_nonempty > 0 else float('nan')
    unique_fraction = n_unique_match / n_subset if n_subset > 0 else float('nan')

    n_small_nonempty = int((mask_small.sum(axis=1) > 0).sum())
    n_small_orphaned = n_small_nonempty - len(small_used & set(np.where(mask_small.sum(axis=1) > 0)[0]))
    orphan_fraction = n_small_orphaned / n_small_nonempty if n_small_nonempty > 0 else float('nan')

    avg_support_small = mask_small.sum(axis=1).mean()
    avg_support_large = mask_large.sum(axis=1).mean()
    avg_jaccard = float(np.mean(jaccard_best)) if jaccard_best else float('nan')

    if verbose:
        print(f"\n{n_subset}/{n_total_nonempty} non-empty K_large hyperedges "
             f"are subsets of at least one K_small hyperedge "
             f"(tolerance={tolerance}): {fraction:.1%}")
        print(f"  of which unique-parent: {n_unique_match} ({unique_fraction:.1%}), "
             f"ambiguous (>1 parent): {n_ambiguous_match}")
        print(f"  orphaned K_small states (never matched): {n_small_orphaned}/{n_small_nonempty} "
             f"({orphan_fraction:.1%})")
        print(f"  avg support size: small={avg_support_small:.2f}, large={avg_support_large:.2f}")
        print(f"  avg best-match Jaccard overlap: {avg_jaccard:.3f}")

    return {
        'fraction': fraction,
        'n_subset': n_subset,
        'n_total_nonempty': n_total_nonempty,
        'matches': matches,
        'n_unique_match': n_unique_match,
        'n_ambiguous_match': n_ambiguous_match,
        'unique_fraction': unique_fraction,
        'orphan_fraction': orphan_fraction,
        'n_small_orphaned': n_small_orphaned,
        'n_small_nonempty': n_small_nonempty,
        'avg_support_small': avg_support_small,
        'avg_support_large': avg_support_large,
        'avg_jaccard': avg_jaccard,
    }


def plot_B_coherence_across_K(B_K_small, B_K_large, K_small, K_large, ax=None,
                              title=r"", out_path=None, highlight_top_n=2):
    """
    Visualizes whether B learned at a larger K (B_K_large) is a coherent
    REFINEMENT of B learned at a smaller K (B_K_small) -- i.e. whether each
    state at K_small maps onto a small, well-defined cluster of states at
    K_large, rather than scattering incoherently.

    How the similarity matrix is constructed: B_K_small and B_K_large
    generally have different numbers of rows (states), and there is no
    external reference to align either against -- unlike
    plot_avg_B_with_ground_truth, where a known ground-truth incidence
    matrix R provides a 1-to-1 target for Hungarian matching. Forcing a
    square/1-to-1 assignment here would silently discard states whenever
    K_small != K_large (the same failure mode as applying Hungarian
    matching to a non-square cost matrix). Instead, every state's B row
    (a probability distribution over the shared vertex set V) is compared
    to every state's B row in the other matrix, using 1 minus the
    Jensen-Shannon distance -- the standard, symmetric, bounded [0,1]
    similarity measure between two categorical distributions over the
    same support. The result is a full (n_K_small x n_K_large) similarity
    matrix, with no assumption that the mapping between the two sets of
    states is one-to-one.

    States are shown in their natural index order (0, 1, 2, ...) on both
    axes -- NOT reordered by clustering -- so that a coherent refinement
    shows up as a visible near-diagonal pattern only if the underlying
    state indices themselves are already aligned; if K_large's states are
    not indexed to correspond to K_small's, the diagonal will not appear
    even under perfect refinement.

    highlight_top_n: for each K_small state, outline its top-N most
    similar K_large states (analogous to the ground-truth boxes in
    plot_avg_B_with_ground_truth, but based on similarity rank rather
    than an external reference).
    """
    standalone = ax is None
    n_small, n_V_a = B_K_small.shape
    n_large, n_V_b = B_K_large.shape
    print('n msall',n_small)
    print(' n large',n_large)
    assert n_V_a == n_V_b, "B_K_small and B_K_large must be over the same vertex set V"

    # Pairwise Jensen-Shannon similarity: 1 - JS distance (bounded [0,1],
    # 1 = identical distributions, 0 = maximally different)
    sim = np.zeros((n_small, n_large))
    for i in range(n_small):
        for j in range(n_large):
            jsd = jensenshannon(B_K_small[i], B_K_large[j], base=2)
            sim[i, j] = 1.0 - jsd if not np.isnan(jsd) else 0.0

    # Natural index order on both axes -- no clustering/reordering.
    sim_plot = sim

    if standalone:
        fig, ax = plt.subplots(figsize=(max(8, n_large * 0.35), max(4, n_small * 0.4)),
                               layout="constrained")
    else:
        fig = ax.figure

    im = ax.imshow(sim_plot, aspect="auto", cmap="Blues", interpolation="nearest",
                   vmin=0.0, vmax=1.0)
    im.set_rasterized(True)

    # Highlight, for each K_small row, its top-N most similar K_large columns
    for i in range(n_small):
        row_sim = sim_plot[i]
        top_cols = np.argsort(-row_sim)[:highlight_top_n]
        for j in top_cols:
            ax.add_patch(plt.Rectangle((j - 0.5, i - 0.5), 1, 1,
                                       fill=False, edgecolor="#D55E00", linewidth=1.5))

    cbar = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.02)
    cbar.set_label(r"$1 - \mathrm{JS}(\bar{B}^{(K_{\mathrm{small}})}_{e}, \bar{B}^{(K_{\mathrm{large}})}_{e'})$",
                   fontsize=plt.rcParams["axes.labelsize"])
    cbar.ax.tick_params(labelsize=plt.rcParams["ytick.labelsize"])

    ax.set_xlabel(rf"State $e'$ (K={K_large})", labelpad=8)
    ax.set_ylabel(rf"State $e$ (K={K_small})", labelpad=8)
    ax.set_title(title, fontweight="bold", pad=14)

    ax.set_xticks(np.arange(n_large))
    ax.set_xticklabels(np.arange(n_large), rotation=90)
    ax.set_yticks(np.arange(n_small))
    ax.set_yticklabels(np.arange(n_small))

    if standalone:
        fig.savefig(out_path, bbox_inches='tight')
        plt.close(fig)
        print(f"saved → {out_path}")

    return ax, sim


def plot_cluster_evolution(data_by_k, out_path, t_critical=2.26,
                           title="", figsize=(15, 12),
                           column_gap=1.2, outer_gap_mult=1.1, box_width=0.78,
                           min_ribbon_alpha=0.28, max_ribbon_alpha=0.88,
                           manual_labels=None, manual_colors=None,
                           fail_height_scale=0.3,
                           ambiguous_height_scale=0.5,
                           n_barycenter_passes=4):
    """
    manual_colors: optional dict {K: {state_id: "#hexcolor"}}, same shape
    as manual_labels. Overrides the automatic lineage-based color for
    that specific (K, state) box -- useful for states that are mostly
    "new" (populated by former Fail/Ambiguous vertices) and shouldn't
    inherit an arbitrary leftover base-palette color.
    """
    manual_labels = manual_labels or {}
    manual_colors = manual_colors or {}
    k_values = list(data_by_k.keys())
    n_cols = len(k_values)

    # 1. Compute DOMINANT assignments for every K
    assignments_by_k = {}
    for K in k_values:
        entry = data_by_k[K]
        if len(entry) == 5:
            B_mean, B_std, node_map, k_folds, B_stack = entry
        else:
            B_mean, B_std, node_map, k_folds = entry
            B_stack = None
        assignments_by_k[K] = compute_dominant_state_assignments(
            B_mean, B_std, node_map, k_folds, t_critical=t_critical, B_stack=B_stack)

    def _count_for_state(assignments_dict, s):
        return sum(1 for label in assignments_dict.values() if label == s)

    def raw_states(assignments):
        all_states = set()
        for label in assignments.values():
            if isinstance(label, int):
                all_states.add(label)
        return sorted(all_states)
    col_states_raw = {K: raw_states(assignments_by_k[K]) for K in k_values}

    def flow_between(K0, K1, s0, s1):
        a0, a1 = assignments_by_k[K0], assignments_by_k[K1]
        shared = set(a0.keys()) & set(a1.keys())
        return sum(1 for v in shared if a0[v] == s0 and a1[v] == s1)

    def total_outflow(K0, K1, s0):
        """All flow leaving s0 (K0) into ANY state at K1, incl. Fail/Ambiguous."""
        return sum(flow_between(K0, K1, s0, s1) for s1 in col_states_raw.get(K1, []) + ["Fail", "Ambiguous"])

    # ------------------------------------------------------------------
    # 2. Ordering: barycenter heuristic to reduce ribbon crossings.
    # ------------------------------------------------------------------
    order = {}
    order[k_values[0]] = sorted(
        col_states_raw[k_values[0]],
        key=lambda s: -sum(1 for v in assignments_by_k[k_values[0]].values() if v == s)
    )

    for i in range(1, n_cols):
        K0, K1 = k_values[i - 1], k_values[i]
        pos0 = {s: idx for idx, s in enumerate(order[K0])}
        states1 = col_states_raw[K1]

        def barycenter(s1):
            weights = [(flow_between(K0, K1, s0, s1), pos0[s0]) for s0 in order[K0]]
            total = sum(w for w, _ in weights)
            if total == 0:
                return len(order[K0]) / 2
            return sum(w * p for w, p in weights) / total

        order[K1] = sorted(states1, key=barycenter)

    for _ in range(n_barycenter_passes):
        for i in range(1, n_cols):
            K0, K1 = k_values[i - 1], k_values[i]
            pos0 = {s: idx for idx, s in enumerate(order[K0])}

            def barycenter(s1):
                weights = [(flow_between(K0, K1, s0, s1), pos0[s0]) for s0 in order[K0]]
                total = sum(w for w, _ in weights)
                if total == 0:
                    return order[K1].index(s1)
                return sum(w * p for w, p in weights) / total

            order[K1] = sorted(order[K1], key=barycenter)

    for K in k_values:
        labels = set(assignments_by_k[K].values())
        if "Ambiguous" in labels:
            order[K] = order[K] + ["Ambiguous"]
        if "Fail" in labels:
            order[K] = order[K] + ["Fail"]

    col_states = order

    # ------------------------------------------------------------------
    # 3. Lineage-based coloring with pure-carryover detection + blending.
    # ------------------------------------------------------------------
    BASE_PALETTE = ["#1f77b4", "#009E73", "#ff7f0e", "#9467bd", "#8c564b",
                    "#e377c2", "#17becf", "#bcbd22", "#7f7f7f", "#D55E00"]
    FAIL_COLOR = "#999999"
    AMBIGUOUS_COLOR = "#CC79A7"  # soft pink

    def _blend(colors_weights):
        """Weighted average of RGB colors. colors_weights: list of (rgb, weight)."""
        total = sum(w for _, w in colors_weights)
        r = sum(c[0] * w for c, w in colors_weights) / total
        g = sum(c[1] * w for c, w in colors_weights) / total
        b = sum(c[2] * w for c, w in colors_weights) / total
        return (r, g, b)

    color_of = {}
    for idx, s in enumerate(col_states[k_values[0]]):
        if s in ("Fail", "Ambiguous"):
            continue
        color_of[(k_values[0], s)] = to_rgb(BASE_PALETTE[idx % len(BASE_PALETTE)])
    if "Ambiguous" in col_states[k_values[0]]:
        color_of[(k_values[0], "Ambiguous")] = to_rgb(AMBIGUOUS_COLOR)
    if "Fail" in col_states[k_values[0]]:
        color_of[(k_values[0], "Fail")] = to_rgb(FAIL_COLOR)

    # ── SINGLE automatic coloring pass (duplicate second pass removed) ──
    for i in range(1, n_cols):
        K0, K1 = k_values[i - 1], k_values[i]
        for s1 in col_states[K1]:
            if s1 == "Fail":
                color_of[(K1, s1)] = to_rgb(FAIL_COLOR)
                continue
            if s1 == "Ambiguous":
                color_of[(K1, s1)] = to_rgb(AMBIGUOUS_COLOR)
                continue

            flows = [(flow_between(K0, K1, s0, s1), s0) for s0 in col_states[K0]
                     if s0 not in ("Fail", "Ambiguous")]
            flows = [(f, s0) for f, s0 in flows if f > 0]
            flows.sort(reverse=True)

            if not flows:
                used = {tuple(np.round(c, 3)) for (kk, ss), c in color_of.items() if kk == K1}
                for cand in BASE_PALETTE:
                    rgb = to_rgb(cand)
                    if tuple(np.round(rgb, 3)) not in used:
                        color_of[(K1, s1)] = rgb
                        break

            elif len(flows) == 1:
                f, parent = flows[0]
                child_count = _count_for_state(assignments_by_k[K1], s1)
                parent_count = _count_for_state(assignments_by_k[K0], parent)
                parent_total_out = total_outflow(K0, K1, parent)
                if f == child_count == parent_count == parent_total_out:
                    color_of[(K1, s1)] = color_of[(K0, parent)]
                else:
                    color_of[(K1, s1)] = _lighten(color_of[(K0, parent)], 0.18)

            else:
                weighted = [(color_of[(K0, p)], f) for f, p in flows]
                blended = _blend(weighted)
                color_of[(K1, s1)] = _lighten(blended, 0.10)

    # ── Apply manual color overrides LAST, so nothing overwrites them ──
    for K, state_colors in manual_colors.items():
        for s, hexcolor in state_colors.items():
            color_of[(K, s)] = to_rgb(hexcolor)
            print(f"Override applied: K={K}, state={s} -> {hexcolor}")

    # ------------------------------------------------------------------
    # 4. Layout + drawing
    # ------------------------------------------------------------------
    fig, ax = plt.subplots(figsize=figsize)
    x_positions = {}
    cursor = 0.0
    for i, K in enumerate(k_values):
        x_positions[K] = cursor
        if i < n_cols - 1:
            is_outer_gap = (i == 0) or (i == n_cols - 2)
            gap = column_gap * outer_gap_mult if is_outer_gap else column_gap
            cursor += gap

    def _h_mult(s):
        if s == "Fail":
            return fail_height_scale
        if s == "Ambiguous":
            return ambiguous_height_scale
        return 1.0

    node_boxes = {}
    for K in k_values:
        states = col_states[K]
        counts = [_count_for_state(assignments_by_k[K], s) for s in states]
        total = sum(c * _h_mult(s) for s, c in zip(states, counts))
        gap = 0.03 * total
        y = 0.0
        for s, c in zip(states, counts):
            h = c * _h_mult(s)
            color = color_of[(K, s)]
            x = x_positions[K]
            rect = patches.FancyBboxPatch(
                (x - box_width / 2, y), box_width, h,
                boxstyle="round,pad=0.01", linewidth=plt.rcParams["axes.linewidth"],
                edgecolor=C_SPINE, facecolor=color, zorder=3,
                clip_on=False)
            ax.add_patch(rect)
            default_label = "Fail" if s == "Fail" else ("Ambiguous" if s == "Ambiguous" else f"S{s}")
            label = manual_labels.get(K, {}).get(s, default_label)
            ax.text(x, y + h / 2, label, ha="center", va="center",
                   fontsize=plt.rcParams["legend.fontsize"], fontweight="normal",
                   zorder=4, color="black")
            node_boxes[(K, s)] = (x, y, y + h)
            y += h + gap

    max_top = max(top for (_, _, top) in node_boxes.values())
    ax.set_xlim(-box_width / 2 - 0.05, x_positions[k_values[-1]] + box_width / 2 + 0.05)
    ax.set_ylim(-max_top * 0.02, max_top * 1.05)

    def _darken(rgb, factor=0.35):
        r, g, b = rgb
        return (r * (1 - factor), g * (1 - factor), b * (1 - factor))

    def bezier_ribbon(x0, y0_lo, y0_hi, x1, y1_lo, y1_hi, color, alpha):
        cx = (x0 + x1) / 2
        verts = [
            (x0, y0_lo), (cx, y0_lo), (cx, y1_lo), (x1, y1_lo),
            (x1, y1_hi), (cx, y1_hi), (cx, y0_hi), (x0, y0_hi),
            (x0, y0_lo),
        ]
        codes = [MplPath.MOVETO, MplPath.CURVE4, MplPath.CURVE4, MplPath.CURVE4,
                MplPath.LINETO, MplPath.CURVE4, MplPath.CURVE4, MplPath.CURVE4,
                MplPath.CLOSEPOLY]
        path = MplPath(verts, codes)
        edge_color = _darken(color, 0.35)
        ax.add_patch(patches.PathPatch(path, facecolor=color, edgecolor=edge_color,
                                       linewidth=0.4, alpha=alpha, zorder=1,
                                       clip_on=False))

    all_flows = []
    for i in range(n_cols - 1):
        K0, K1 = k_values[i], k_values[i + 1]
        for s0 in col_states[K0]:
            for s1 in col_states[K1]:
                f = flow_between(K0, K1, s0, s1)
                if f > 0:
                    all_flows.append(f)
    max_flow = max(all_flows) if all_flows else 1

    for i in range(n_cols - 1):
        K0, K1 = k_values[i], k_values[i + 1]
        cursor0 = {s: node_boxes[(K0, s)][1] for s in col_states[K0]}
        cursor1 = {s: node_boxes[(K1, s)][1] for s in col_states[K1]}

        for s0 in col_states[K0]:
            for s1 in col_states[K1]:
                flow = flow_between(K0, K1, s0, s1)
                if flow == 0:
                    continue
                x0, _, _ = node_boxes[(K0, s0)]
                x1, _, _ = node_boxes[(K1, s1)]

                flow0 = flow * _h_mult(s0)
                flow1 = flow * _h_mult(s1)

                y0_lo = cursor0[s0]; y0_hi = y0_lo + flow0; cursor0[s0] = y0_hi
                y1_lo = cursor1[s1]; y1_hi = y1_lo + flow1; cursor1[s1] = y1_hi

                color = color_of[(K0, s0)]
                alpha = min_ribbon_alpha + (max_ribbon_alpha - min_ribbon_alpha) * (flow / max_flow)
                bezier_ribbon(x0 + box_width / 2, y0_lo, y0_hi,
                             x1 - box_width / 2, y1_lo, y1_hi, color, alpha)

    ax.set_xticks(list(x_positions.values()))
    ax.set_xticklabels([f"$K={K}$" for K in k_values], fontsize=24)
    ax.set_yticks([])
    for spine in ["top", "right", "left"]:
        ax.spines[spine].set_visible(False)
    ax.spines["bottom"].set_linewidth(plt.rcParams["axes.linewidth"])
    ax.spines["bottom"].set_color(C_SPINE)
    if title:
        ax.set_title(title, pad=14)

    legend_handles = [
        patches.Patch(facecolor=to_rgb(AMBIGUOUS_COLOR), edgecolor=C_SPINE,
                     label="Ambiguous: role with group membership but no primary group"),
        patches.Patch(facecolor=to_rgb(FAIL_COLOR), edgecolor=C_SPINE,
                     label="Fail : no group membership"),
    ]
    ax.legend(handles=legend_handles, loc="upper center",
             bbox_to_anchor=(0.5, -0.08), bbox_transform=ax.transAxes,
             ncol=2, frameon=False,
             fontsize=plt.rcParams["xtick.labelsize"],
             handlelength=1.4, handletextpad=0.6, columnspacing=1.5)

    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight", dpi=300)
    plt.close(fig)
    print(f"saved -> {out_path}")

def compare_S_B_topology_synth(B_mean, B_std, S_mean, S_std, k_folds, node_map=None, t_critical=2.26):
    """
    Compares the SUPPORT (significance mask) of B and S, not their
    magnitudes -- the theoretically justified consistency check implied by
    EDVW, where R (~B) and W (~S) share incidence structure but not
    weighting profiles. Requires only the already-fitted B_mean/B_std/
    S_mean/S_std -- no retraining.

    node_map: optional dict {name: index}, for empirical data where
    vertices have human-readable labels. If None (e.g. synthetic data,
    where vertices are already just integer indices), the raw index is
    used as the label directly.
    """
    idx_to_role = {v: k for k, v in node_map.items()} if node_map is not None else {}
    n_E, n_V = B_mean.shape
    epsilon = 1e-5

    def label(v):
        return idx_to_role.get(v, str(v))

    # B significance mask (n_E, n_V)
    p_B = np.clip(B_mean, epsilon, 1 - epsilon)
    base_B = 1.0 / n_V
    t_B = (np.log(p_B/(1-p_B)) - np.log(base_B/(1-base_B))) / \
         ((B_std/(p_B*(1-p_B)))/np.sqrt(k_folds) + 1e-9)
    sig_B = t_B >= t_critical  # (n_E, n_V)

    # S significance mask (n_V, n_E) -> transpose to (n_E, n_V) for direct comparison
    p_S = np.clip(S_mean, epsilon, 1 - epsilon)
    base_S = 1.0 / n_E
    t_S = (np.log(p_S/(1-p_S)) - np.log(base_S/(1-base_S))) / \
         ((S_std/(p_S*(1-p_S)))/np.sqrt(k_folds) + 1e-9)
    sig_S = (t_S >= t_critical).T  # (n_E, n_V)

    # Topology agreement metrics
    both = sig_B & sig_S
    either = sig_B | sig_S
    jaccard = both.sum() / max(either.sum(), 1)

    only_B = sig_B & ~sig_S
    only_S = sig_S & ~sig_B

    print(f"Jaccard similarity (shared support): {jaccard:.3f}")
    print(f"Pairs significant in BOTH: {both.sum()}")
    print(f"Pairs significant ONLY in B: {only_B.sum()}")
    print(f"Pairs significant ONLY in S: {only_S.sum()}")

    print("\nVertex-state pairs where B and S DISAGREE on significance:")
    for e in range(n_E):
        for v in range(n_V):
            if only_B[e, v] or only_S[e, v]:
                which = "B only" if only_B[e, v] else "S only"
                print(f"  State {e}, {label(v)}: {which}")

    return sig_B, sig_S, jaccard


def plot_avg_B_and_S_with_ground_truth(B_mean, S_mean, R, R_S=None,
                                       fig=None, subplot_spec=None,
                                       title_b=r"", title_s=r"",
                                       max_xticks=40, max_yticks=40,
                                       out_path=None, hspace=0.35):
    """
    Stacks B (top) and S^T (bottom) heatmaps, sharing the SAME row
    (hyperedge) and column (vertex) ordering. Rows and columns keep their
    natural order, labelled 1, 2, ..., N (no clustering).

    All styling (title weight/size, tick sizes, colorbar fonts, box edge
    width, DPI) is pulled from plt.rcParams / the global config set at the
    top of the script, so it tracks the script-wide Nature Communications
    settings.

    R_S: optional separate ground-truth incidence matrix for the S panel's
    overlay. If None, defaults to R.

    Standalone mode: pass out_path, leave fig/subplot_spec=None.
    Panel mode: pass fig=<parent fig>, subplot_spec=<a SubplotSpec cell>;
    nothing is saved, the built axes are returned instead.
    """
    standalone = subplot_spec is None
    R_S = R if R_S is None else R_S

    # Natural order for both panels (no reordering)
    B_plot = B_mean
    R_B_plot = R

    S_plot = S_mean.T  # (n_E, n_V), matching B's orientation
    R_S_plot = R_S

    n_E, n_V = B_plot.shape

    if standalone:
        fig = plt.figure(figsize=(max(8, n_V * 0.18), max(8, n_E * 0.56)),
                         layout="constrained")
        gs = fig.add_gridspec(nrows=2, ncols=1, hspace=hspace)
    else:
        gs = subplot_spec.subgridspec(2, 1, hspace=hspace)

    ax_b = fig.add_subplot(gs[0])
    ax_s = fig.add_subplot(gs[1], sharex=ax_b)

    ystep = max(1, n_E // max_yticks)
    yticks = np.arange(0, n_E, ystep)

    def _draw_panel(ax, data, R_overlay, title, cbar_label):
        im = ax.imshow(data, aspect="auto", cmap="Blues", interpolation="nearest",
                       vmin=0.0, vmax=max(data.max(), 1e-12))
        im.set_rasterized(True)   # keep vector text/lines, rasterize only the heatmap fill

        overlay_lw = plt.rcParams["axes.linewidth"] * 0.75
        rs, cs = np.nonzero(R_overlay > 0)
        for i, j in zip(rs, cs):
            ax.add_patch(plt.Rectangle((j - 0.5, i - 0.5), 1, 1,
                                       fill=False, edgecolor="#D55E00",
                                       linewidth=overlay_lw))

        cbar = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.02)
        cbar.set_label(cbar_label, fontsize=plt.rcParams["axes.labelsize"])
        cbar.ax.tick_params(labelsize=plt.rcParams["ytick.labelsize"],
                            width=plt.rcParams["ytick.major.width"])

        ax.set_ylabel(r"Hyperedge $e$", labelpad=8, fontsize=plt.rcParams["axes.labelsize"])
        ax.set_title(title, fontweight=plt.rcParams["axes.titleweight"],
                     fontsize=plt.rcParams["axes.titlesize"], pad=14)

        ax.tick_params(axis="both", which="major",
                       labelsize=plt.rcParams["ytick.labelsize"],
                       width=plt.rcParams["ytick.major.width"],
                       length=plt.rcParams["ytick.major.size"])

        ax.set_yticks(yticks)
        ax.set_yticklabels(yticks + 1)   # 1-indexed labels
        return im

    _draw_panel(ax_b, B_plot, R_B_plot, title_b, r"$\bar{B}_{e,v}$")
    _draw_panel(ax_s, S_plot, R_S_plot, title_s, r"$\bar{S}^\top_{e,v}$")

    xstep = max(1, n_V // max_xticks)
    xticks = np.arange(0, n_V, xstep)
    ax_b.tick_params(labelbottom=False)  # shared x-axis: only bottom panel shows vertex labels
    ax_s.set_xticks(xticks)
    ax_s.set_xticklabels(xticks + 1, rotation=90,
                         fontsize=plt.rcParams["xtick.labelsize"])
    ax_s.set_xlabel(r"Vertex $v$", labelpad=8, fontsize=plt.rcParams["axes.labelsize"])

    if standalone:
        if out_path:
            fig.savefig(out_path, bbox_inches="tight", dpi=plt.rcParams["figure.dpi"])
            print(f"saved → {out_path}")
        plt.close(fig)

    return ax_b, ax_s

def plot_avg_B_and_S_with_ground_truth_old(B_mean, S_mean, R, R_S=None,
                                       fig=None, subplot_spec=None,
                                       title_b=r"", title_s=r"",
                                       max_xticks=40, max_yticks=40,
                                       out_path=None, hspace=0.35):
    """
    Stacks B (top) and S^T (bottom) heatmaps, sharing the SAME row
    (hyperedge) and column (vertex) ordering -- both derived once from R's
    hierarchical clustering -- so the two panels are directly visually
    comparable.

    All styling (title weight/size, tick sizes, colorbar fonts, box edge
    width, DPI) is pulled from plt.rcParams / the global config set at the
    top of the script -- nothing here is hardcoded independently, so it
    automatically tracks the script-wide Nature Communications settings.

    R_S: optional separate ground-truth incidence matrix for the S panel's
    overlay. If None, defaults to R.

    Standalone mode: pass out_path, leave fig/subplot_spec=None.
    Panel mode: pass fig=<parent fig>, subplot_spec=<a SubplotSpec cell>;
    nothing is saved, the built axes are returned instead.
    """
    standalone = subplot_spec is None
    R_S = R if R_S is None else R_S

    # ── Shared ordering, derived ONCE from R, applied to both B and S.T ──
    row_linkage = linkage(R, method='ward')
    row_perm = leaves_list(row_linkage)
    col_linkage = linkage(R.T, method='ward')
    col_perm = leaves_list(col_linkage)

    B_plot = B_mean[row_perm][:, col_perm]
    R_B_plot = R[row_perm][:, col_perm]

    S_T = S_mean.T  # (n_E, n_V), matching B's orientation
    S_plot = S_T[row_perm][:, col_perm]
    R_S_plot = R_S[row_perm][:, col_perm]

    n_E, n_V = B_plot.shape

    if standalone:
        fig = plt.figure(figsize=(max(8, n_V * 0.18), max(8, n_E * 0.56)),
                         layout="constrained")
        gs = fig.add_gridspec(nrows=2, ncols=1, hspace=hspace)
    else:
        gs = subplot_spec.subgridspec(2, 1, hspace=hspace)

    ax_b = fig.add_subplot(gs[0])
    ax_s = fig.add_subplot(gs[1], sharex=ax_b)

    def _draw_panel(ax, data, R_overlay, title, cbar_label):
        im = ax.imshow(data, aspect="auto", cmap="Blues", interpolation="nearest",
                       vmin=0.0, vmax=max(data.max(), 1e-12))
        im.set_rasterized(True)   # keep vector text/lines, rasterize only the heatmap fill

        # Overlay box linewidth tied to the global axes linewidth (proportional,
        # not hardcoded), so it scales consistently with axes.linewidth changes.
        overlay_lw = plt.rcParams["axes.linewidth"] * 0.75
        rs, cs = np.nonzero(R_overlay > 0)
        for i, j in zip(rs, cs):
            ax.add_patch(plt.Rectangle((j - 0.5, i - 0.5), 1, 1,
                                       fill=False, edgecolor="#D55E00",
                                       linewidth=overlay_lw))

        cbar = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.02)
        cbar.set_label(cbar_label, fontsize=plt.rcParams["axes.labelsize"])
        cbar.ax.tick_params(labelsize=plt.rcParams["ytick.labelsize"],
                            width=plt.rcParams["ytick.major.width"])

        ax.set_ylabel(r"Hyperedge $e$", labelpad=8, fontsize=plt.rcParams["axes.labelsize"])
        ax.set_title(title, fontweight=plt.rcParams["axes.titleweight"],
                    fontsize=plt.rcParams["axes.titlesize"], pad=14)

        ax.tick_params(axis="both", which="major",
                       labelsize=plt.rcParams["ytick.labelsize"],
                       width=plt.rcParams["ytick.major.width"],
                       length=plt.rcParams["ytick.major.size"])

        ystep = max(1, n_E // max_yticks)
        ax.set_yticks(np.arange(0, n_E, ystep))
        ax.set_yticklabels(row_perm[::ystep])
        return im

    _draw_panel(ax_b, B_plot, R_B_plot, title_b, r"$\bar{B}_{e,v}$")
    _draw_panel(ax_s, S_plot, R_S_plot, title_s, r"$\bar{S}^\top_{e,v}$")

    xstep = max(1, n_V // max_xticks)
    ax_b.tick_params(labelbottom=False)  # shared x-axis: only bottom panel shows vertex labels
    ax_s.set_xticks(np.arange(0, n_V, xstep))
    ax_s.set_xticklabels(col_perm[::xstep], rotation=90,
                         fontsize=plt.rcParams["xtick.labelsize"])
    ax_s.set_xlabel(r"Vertex $v$", labelpad=8, fontsize=plt.rcParams["axes.labelsize"])

    if standalone:
        fig.savefig(out_path, bbox_inches="tight", dpi=plt.rcParams["figure.dpi"])
        plt.close(fig)
        print(f"saved → {out_path}")

    return ax_b, ax_s


def compare_S_B_topology(B_mean, B_std, S_mean, S_std, node_map, k_folds, t_critical=2.26):
    """
    Compares the SUPPORT (significance mask) of B and S, not their
    magnitudes -- the theoretically justified consistency check implied by
    EDVW, where R (~B) and W (~S) share incidence structure but not
    weighting profiles. Requires only the already-fitted B_mean/B_std/
    S_mean/S_std -- no retraining.
    """
    idx_to_role = {v: k for k, v in node_map.items()}
    n_E, n_V = B_mean.shape
    epsilon = 1e-5

    # B significance mask (n_E, n_V)
    p_B = np.clip(B_mean, epsilon, 1 - epsilon)
    base_B = 1.0 / n_V
    t_B = (np.log(p_B/(1-p_B)) - np.log(base_B/(1-base_B))) / \
         ((B_std/(p_B*(1-p_B)))/np.sqrt(k_folds) + 1e-9)
    sig_B = t_B >= t_critical  # (n_E, n_V)

    # S significance mask (n_V, n_E) -> transpose to (n_E, n_V) for direct comparison
    p_S = np.clip(S_mean, epsilon, 1 - epsilon)
    base_S = 1.0 / n_E
    t_S = (np.log(p_S/(1-p_S)) - np.log(base_S/(1-base_S))) / \
         ((S_std/(p_S*(1-p_S)))/np.sqrt(k_folds) + 1e-9)
    sig_S = (t_S >= t_critical).T  # (n_E, n_V)

    # Topology agreement metrics
    both = sig_B & sig_S
    either = sig_B | sig_S
    jaccard = both.sum() / max(either.sum(), 1)

    only_B = sig_B & ~sig_S
    only_S = sig_S & ~sig_B

    print(f"Jaccard similarity (shared support): {jaccard:.3f}")
    print(f"Pairs significant in BOTH: {both.sum()}")
    print(f"Pairs significant ONLY in B: {only_B.sum()}")
    print(f"Pairs significant ONLY in S: {only_S.sum()}")

    print("\nVertex-state pairs where B and S DISAGREE on significance:")
    for e in range(n_E):
        for v in range(n_V):
            if only_B[e, v] or only_S[e, v]:
                name = idx_to_role.get(v, f"Node {v}")
                which = "B only" if only_B[e, v] else "S only"
                print(f"  State {e}, {name}: {which}")

    return sig_B, sig_S, jaccard


def print_significance_table(B_mean, B_std, node_map, k_folds, t_critical=2.26):
    """
    Prints, for every vertex, its argmax (dominant/red) state and the full
    set of states where it's significantly > 1/V (green boxes) -- ground
    truth for exactly what the heatmap is showing, no visual reading
    involved.
    """
    idx_to_role = {v: k for k, v in node_map.items()}
    n_E, n_V = B_mean.shape

    epsilon = 1e-5
    p = np.clip(B_mean, epsilon, 1 - epsilon)
    chance_baseline = 1.0 / n_V
    logit_p = np.log(p / (1 - p))
    logit_baseline = np.log(chance_baseline / (1 - chance_baseline))
    std_logit = B_std / (p * (1 - p))
    se_logit = (std_logit / np.sqrt(k_folds)) + 1e-9
    t_matrix = (logit_p - logit_baseline) / se_logit

    raw_assigned_states = np.argmax(B_mean, axis=0)

    print(f"{'Vertex':30s} {'Argmax':>7s}  {'Significant states (green)':30s} {'# states':>9s}")
    print("-" * 82)
    for v in range(n_V):
        name = idx_to_role.get(v, f"Node {v}")
        argmax_state = int(raw_assigned_states[v])
        sig_states = [e for e in range(n_E) if t_matrix[e, v] >= t_critical]
        sig_str = ", ".join(f"S{e}" for e in sig_states) if sig_states else "(Fail)"
        print(f"{name:30s} {argmax_state:7d}  {sig_str:30s} {len(sig_states):9d}")

    print()
    print("Vertices significant in EXACTLY ONE state (exclusive/clean):")
    for v in range(n_V):
        sig_states = [e for e in range(n_E) if t_matrix[e, v] >= t_critical]
        if len(sig_states) == 1:
            print(f"  {idx_to_role.get(v, f'Node {v}')}  ->  S{sig_states[0]}")

    print()
    print("Vertices significant in MULTIPLE states (overlapping):")
    for v in range(n_V):
        sig_states = [e for e in range(n_E) if t_matrix[e, v] >= t_critical]
        if len(sig_states) > 1:
            print(f"  {idx_to_role.get(v, f'Node {v}')}  ->  {[f'S{e}' for e in sig_states]}")
            

def plot_full_panel_empirical(df, bic_df, true_K, B_mean, B_std, B_stack, node_map, k_folds, out_path,
                    t_critical=2.26,
                    include_markov_baselines=True, include_gt=True,
                    include_membership_legend=True,
                    S_mean=None, S_std=None, S_stack=None):
    mm = 1 / 25.4
    include_S = S_mean is not None

    with plt.rc_context(PANEL_RC):
        # Extra row for S only if it's provided; panel letters shift accordingly.
        if include_S:
            fig = plt.figure(figsize=(210 * mm, 270 * mm), layout="constrained")
            gs = fig.add_gridspec(nrows=4, ncols=2,
                                  height_ratios=[1.05, 1.55, 1.55, 0.34])
        else:
            fig = plt.figure(figsize=(210 * mm, 195 * mm), layout="constrained")
            gs = fig.add_gridspec(nrows=3, ncols=2, height_ratios=[1.05, 1.55, 0.34])

        fig.get_layout_engine().set(w_pad=0.04, h_pad=0.03, wspace=0.02, hspace=0.03)

        ax_ll1 = fig.add_subplot(gs[0, 0])
        ax_b   = fig.add_subplot(gs[1, :])
        if include_S:
            ax_s   = fig.add_subplot(gs[2, :])
            ax_leg = fig.add_subplot(gs[3, :])
        else:
            ax_leg = fig.add_subplot(gs[2, :])
        ax_leg.axis('off')

        ax_ll1 = plot_report(df, true_K, title="", ax1=ax_ll1,
                            include_markov_baselines=include_markov_baselines)

        bic_axes = plot_bic_report_empirical(
            bic_df, true_K, title="",
            include_markov_baselines=include_markov_baselines,
            fig=fig, subplot_spec=gs[0, 1]
        )
        ax_bic_label = bic_axes[0] if include_markov_baselines else bic_axes

        ax_b = plot_robust_data_driven_clusters(B_mean, B_std, node_map, k_folds,
                                                ax=ax_b, t_critical=t_critical, B_stack=B_stack)

        if include_S:
            ax_s = plot_robust_data_driven_clusters_S(S_mean, S_std, node_map, k_folds,
                                                      ax=ax_s, t_critical=t_critical, S_stack=S_stack)

        ax_ll1.set_xticks(_thin_ticks(ax_ll1.get_xticks()))
        _label_true_k(ax_ll1, true_K)

        ax_ll1.set_title('a', loc='left', fontsize=13, fontweight='bold')
        ax_bic_label.set_title('b', loc='left', fontsize=13, fontweight='bold')
        ax_b.set_title('c', loc='left', fontsize=13, fontweight='bold')
        if include_S:
            ax_s.set_title('d', loc='left', fontsize=13, fontweight='bold')

        handles = _build_legend_handles_empirical(
            include_gt=include_gt, include_true_k=True,
            include_markov_baselines=include_markov_baselines,
            include_membership_legend=include_membership_legend,
        )
        ax_leg.legend(handles=handles, loc='center', ncol=4, frameon=False,
                    handlelength=1.6, columnspacing=0.9, handletextpad=0.4,
                    fontsize=9.5)
        fig.savefig(out_path, bbox_inches="tight", dpi=600)
        plt.close(fig)
        print(f"saved → {out_path}")

def match_states_to_ground_truth(B, R_gt):
    """
    Computes a similarity matrix between recovered states (B) and
    ground-truth groups (R_gt), then finds the best one-to-one assignment
    of ground-truth groups to recovered states via the Hungarian algorithm
    (maximizing total similarity, not just per-row argmax, so no two
    ground-truth groups are matched to the same recovered state).

    Parameters
    ----------
    B    : (n_E, n_V) recovered matrix, e.g. 23x15
    R_gt : (n_gt, n_V) ground-truth incidence/probability matrix, e.g. 15x15

    Returns
    -------
    perm       : list of length n_E, the row order to apply to B so that
                 position g (for g < n_gt) holds the recovered state best
                 matching ground-truth group g, and the remaining n_E-n_gt
                 states (unmatched) follow, sorted by their best similarity
                 to any ground-truth group (descending).
    matched_to : dict {recovered_state_idx: ground_truth_idx} for matched
                 states only (for labeling).
    sim        : (n_E, n_gt) similarity matrix (1 - Jensen-Shannon distance)
    """
    n_E, n_V = B.shape
    n_gt = R_gt.shape[0]
    assert n_V == R_gt.shape[1], "B and R_gt must share the same node columns"

    # similarity[i, g] = 1 - JS distance between recovered state i and
    # ground-truth group g (both treated as distributions over nodes)
    sim = np.zeros((n_E, n_gt))
    for i in range(n_E):
        for g in range(n_gt):
            jsd = jensenshannon(B[i], R_gt[g], base=2)
            sim[i, g] = 1.0 - jsd if not np.isnan(jsd) else 0.0

    # Hungarian assignment on the cost = -similarity, rectangular case:
    # linear_sum_assignment matches min(n_E, n_gt) = n_gt pairs, each
    # ground-truth group getting a distinct recovered state, maximizing
    # total similarity (not just each row's individual best match).
    row_ind, col_ind = linear_sum_assignment(-sim)  # row_ind: states, col_ind: gt groups

    matched_to = {int(r): int(c) for r, c in zip(row_ind, col_ind)}

    # Build the permutation: position g (0..n_gt-1) <- matched recovered state
    gt_to_state = {g: r for r, g in matched_to.items()}
    perm = [gt_to_state[g] for g in range(n_gt)]

    # Leftover states: not matched to any ground-truth group, sorted by
    # their best similarity to ANY ground-truth group (descending), so
    # the "closest almost-matches" appear first among the leftovers
    leftover = [i for i in range(n_E) if i not in matched_to]
    leftover.sort(key=lambda i: -sim[i].max())
    perm += leftover

    return perm, matched_to, sim

def plot_B_with_ground_truth_boxes(B, R_gt, node_map, out_path=None):
    """
    Single heatmap of the reordered recovered matrix B (rows matched to
    ground truth for the first n_gt rows, leftovers after), with red box
    outlines marking, for each matched row, which columns are true members
    of that row's ground-truth group (R_gt > 0). Leftover rows (no
    ground-truth counterpart) get no boxes.
    """
    n_E, n_V = B.shape
    n_gt = R_gt.shape[0]
    idx_to_role = {v: k for k, v in node_map.items()}
    x_labels = [idx_to_role.get(v, f"Node {v}") for v in range(n_V)]

    perm, matched_to, sim = match_states_to_ground_truth(B, R_gt)
    B_reordered = B[perm, :]

    y_labels = [str(i) for i in range(n_E)]

    fig, ax = plt.subplots(figsize=(max(10, n_V * 0.5), max(8, n_E * 0.5)))

    sns.heatmap(B_reordered, ax=ax, cmap="Blues", cbar_kws={'pad': 0.02},
                linewidths=0.5, linecolor='lightgrey', vmin=0.0)

    ax.set_yticks(np.arange(n_E) + 0.5)
    ax.set_yticklabels(y_labels, rotation=0, fontsize=9)
    ax.set_xticks(np.arange(n_V) + 0.5)
    ax.set_xticklabels(x_labels, rotation=45, ha='right')
    ax.set_ylabel("Recovered hyperedges")

    # mark the boundary between matched (0..n_gt-1) and leftover states
    ax.axhline(n_gt, color='black', linewidth=1.5, linestyle='--')

    # outline true ground-truth members for each matched row
    for g in range(n_gt):
        members = np.where(R_gt[g] > 0)[0]
        for v in members:
            rect = patches.Rectangle((v, g), 1, 1, linewidth=2,
                                      edgecolor='red', facecolor='none', zorder=10)
            ax.add_patch(rect)

    fig.tight_layout()
    if out_path:
        fig.savefig(out_path, bbox_inches='tight')
    return fig, perm, matched_to

def plot_heatmap_only(B_mean, B_std, node_map, k_folds, out_path,
                      true_K=None, t_critical=2.26, title="",
                      B_stack=None):
    n_V = B_mean.shape[1]  # number of vertices/nodes
    fig_width = max(10, n_V * 0.55)
    fig_height = max(6, B_mean.shape[0] * 0.9)

    with plt.rc_context(PANEL_RC):
        fig, ax_b = plt.subplots(figsize=(fig_width, fig_height), layout="constrained")

        ax_b = plot_robust_data_driven_clusters(B_mean, B_std, node_map, k_folds,
                                                ax=ax_b, t_critical=t_critical,
                                                B_stack=B_stack)

        if title:
            ax_b.set_title(title, loc='left', fontsize=13, fontweight='bold')

        fig.savefig(out_path, bbox_inches="tight", dpi=600)
        plt.close(fig)
        print(f"saved → {out_path}")

if __name__ == "__main__":

    OUT = "/home/rondeaua/PhD_AR/STAGE_1/HyperDynamics/experiments/HMM/plots/synth/homogeneous_R_normal/p_0.35/55"
    # create directory
    Path(OUT).mkdir(parents=True, exist_ok=True)

    type = 'synthetic'
    if type == 'synthetic':
        homo   = pd.read_csv("/home/rondeaua/PhD_AR/STAGE_1/HyperDynamics/experiments/HMM/synthetic_heterogeneous_watts_strogatz_hypergraph_homogeneous_R_normal/Synth/Final_Results/NMC/p_0.35/BIC/55/report_statistics.csv")
        bic_df = pd.read_csv("/home/rondeaua/PhD_AR/STAGE_1/HyperDynamics/experiments/HMM/synthetic_heterogeneous_watts_strogatz_hypergraph_homogeneous_R_normal/Synth/Final_Results/NMC/p_0.35/BIC/55/BIC_statistics.csv")
        hetero = pd.read_csv("/home/rondeaua/PhD_AR/STAGE_1/HyperDynamics/experiments/HMM/synthetic_heterogeneous_watts_strogatz_hypergraph_heterogeneous/Synth/Final_Results/NMC/p_0.5/63/report_statistics.csv")
        hes    = pd.read_csv("/home/rondeaua/PhD_AR/STAGE_1/HyperDynamics/experiments/HMM/plots/overlap_sweep/lambda_vs_Hyperedge Size.csv")
        ov     = pd.read_csv("/home/rondeaua/PhD_AR/STAGE_1/HyperDynamics/experiments/HMM/plots/overlap_sweep/lambda_vs_Overlap.csv")

        true_K = 15

        # ── Matrix data (needed for the panel's bottom row) ──
        R_PATH   = "/home/rondeaua/PhD_AR/STAGE_1/HyperDynamics/experiments/HMM/synthetic_heterogeneous_watts_strogatz_hypergraph_homogeneous_R_normal/Synth/Final_Results/NMC/p_0.35/BIC/55/B.npy"
        T_PATH   = "/home/rondeaua/PhD_AR/STAGE_1/HyperDynamics/experiments/HMM/synthetic_heterogeneous_watts_strogatz_hypergraph_homogeneous_R_normal/Synth/Final_Results/NMC/p_0.35/BIC/55/T.npy"
        SEED_DIR = "/home/rondeaua/PhD_AR/STAGE_1/HyperDynamics/experiments/HMM/synthetic_heterogeneous_watts_strogatz_hypergraph_homogeneous_R_normal/Synth/Final_Results/NMC/p_0.35/BIC/55/"
        K        = 15

        R = np.load(R_PATH).astype(float)
        T = np.load(T_PATH).astype(float)

        B_mean, B_std, n_folds_B, B_stack = average_B_across_folds(SEED_DIR, K, R, return_stack=True)
        S_mean, S_std, n_folds_S, S_stack = average_S_across_folds(SEED_DIR, K, R, return_stack=True)
        T_stack, T_mean, T_std, n_folds_T = average_T_across_folds(SEED_DIR, K=K, T_g=T, R_gt=R)


        """
        plot_T_recovery_summary_bars(
            T_list=list(T_stack),
            T_g=T,
            out_path=f"{OUT}/Homo_T_avg_with_ground_truth_rows_clustered.pdf"
        )
        sentence, stats = generate_T_recovery_sentence(T_stack, T)
        print('sentence',sentence)


        compare_S_B_topology_synth(B_mean, B_std, S_mean, S_std, k_folds=10, t_critical=2.26)


        print(f"averaged over {n_folds_B} folds → B shape {B_mean.shape}")
        """
    
        # ── Combined panel (a) LL report, (b) BIC report, (c) B heatmap — clean ──
        plot_full_panel(homo,bic_df, true_K=15, B_mean=B_mean, R=R,
                        out_path=f"{OUT}/panel_homo_clean.pdf",
                        include_markov_baselines=False, include_gt=True)

        plot_full_panel(homo,bic_df, true_K=15, B_mean=B_mean, R=R,
                        out_path=f"{OUT}/panel_hetero_full.pdf",
                        include_markov_baselines=True, include_gt=True)


        plot_avg_B_and_S_with_ground_truth(
            B_mean, S_mean, R,
            title_b=None, title_s=None,
            out_path=f"{OUT}/B_and_S_stacked.pdf",
        )

        res = cosine_to_ground_truth(B_stack, S_stack, T_stack, R, R.T, T)
        for name, (m, s) in res.items():
            print(f"{name}: {m:.3f} ± {s:.3f}")

        # One to many 
        B_K15, B_std_15, n_folds_B_15, B_stack_15 = average_B_across_folds(SEED_DIR, 15, R, return_stack=True)
       # B_K23, B_std_23, n_folds_B_23, B_stack_23 = average_B_across_folds(SEED_DIR, 23, R, return_stack=True)
        B_K23, B_std_23, n_folds_B_23, B_stack_23, B_align_costs = aggregate_B_matrices_aligned(SEED_DIR, 17, return_stack=True)


        ax, sim = plot_B_coherence_across_K(
            B_K15, B_K23, K_small=15, K_large=17,
            out_path=f"{OUT}/B_coherence_K15_vs_K17.pdf",
            title="Coherence of learned structure: K=15 → K=23"
        )

        K_values = list(range(15, 24, 2))  # 15, 17, 19, 21, 23

        B_list, B_std_list, k_folds_list, K_list = load_B_matrices_across_K(
            SEED_DIR, K_values, loader="aligned"
        )

        # cross-K: does each K refine its immediate predecessor in K_list?
        subset_result = compute_subset_fraction_across_K(B_list, B_std_list, K_list, k_folds_list)

        # within-K: is each K internally redundant / duplicating?
        redundancy_result = compute_within_K_redundancy_across_K(
            B_list, B_std_list, K_list, k_folds_list, jaccard_threshold=0.8
        )

        # one merged LaTeX table with both stories
        print_combined_refinement_table(subset_result, redundancy_result, jaccard_dup_threshold=0.8)

        synth_node_map = {n:n for n in range(15)}
        plot_B_with_ground_truth_boxes(
            B=B_K23,
            R_gt=R,
            node_map=synth_node_map,
            out_path= OUT+ "synth_heatmap_B_17.pdf",
        )

        # ── Standalone versions (kept for supplementary / individual reuse) ──
        plot_report(homo, true_K=true_K, title=r"",
                    out_path=f"{OUT}/report_homo_clean.pdf",
                    include_markov_baselines=False)
        plot_bic_report(homo, true_K=true_K, title=r"",
                        out_path=f"{OUT}/BIC_homogeneous_clean.pdf",
                        n_folds=10, include_markov_baselines=False)

        plot_report(homo, true_K=true_K, title=r"",
                    out_path=f"{OUT}/report_homo_full.pdf",
                    include_markov_baselines=True)
        plot_bic_report(homo, true_K=true_K, title=r"",
                        out_path=f"{OUT}/BIC_report_homo_full.pdf",
                        n_folds=10, include_markov_baselines=True)

        plot_avg_B_with_ground_truth(
            B_mean, R,
            out_path=f"{OUT}/Homo_B_avg_with_ground_truth_rows_clustered.pdf"
        )



        # ── Standalone legends (kept in case individual plots above are used alone) ──
        generate_standalone_horizontal_legend(
            out_path=f"{OUT}/legend_clean.png",
            include_markov_baselines=False)
        generate_standalone_horizontal_legend(
            out_path=f"{OUT}/legend_full.png",
            include_markov_baselines=True)

        #plot_report(hetero, true_K=45, title=r"", out_path=f"{OUT}/report_heterogeneous.pdf")
        #plot_lambda_vs(hes, x_col="Hyperedge Size", xlabel=r"Hyperedge Size", title=r"", out_path=f"{OUT}/lambda_vs_hyperedge_size.pdf")
        #plot_lambda_vs(ov, x_col="Overlap", xlabel=r"Overlap", title=r"", out_path=f"{OUT}/lambda_vs_overlap.pdf")

        print("\nAll done.")
        
    else : 
        match = pd.read_csv("/home/rondeaua/PhD_AR/STAGE_1/HyperDynamics/experiments/HMM/Emp/Final_Results/Multiple_Seeding/Atletico_Madrid/formation_size_442/96/report_statistics.csv")
        bic_df = pd.read_csv("/home/rondeaua/PhD_AR/STAGE_1/HyperDynamics/experiments/HMM/Emp/Final_Results/Multiple_Seeding/Atletico_Madrid/formation_size_442/BIC/96/BIC_statistics.csv")
        with open("/home/rondeaua/PhD_AR/STAGE_1/HyperDynamics/experiments/HMM/Emp/Final_Results/Multiple_Seeding/Atletico_Madrid/formation_size_442/96node_map.json", "r") as f:
            my_node_map = json.load(f)


        # Matrix Plot Execution
        SEED_DIR  = ("/home/rondeaua/PhD_AR/STAGE_1/HyperDynamics/experiments/HMM/Emp/Final_Results/Multiple_Seeding/Atletico_Madrid/formation_size_442/96")
        K         = 11
        OUT_PDF   = OUT +"Atlético_Madrid.pdf"


        T_mean, T_std, n_folds = aggregate_T_matrices_aligned(SEED_DIR, K)

        B_mean, B_std, n_folds, B_stack, B_align_costs = aggregate_B_matrices_aligned(SEED_DIR, K, return_stack=True)
        S_mean, S_std, n_folds, S_stack = aggregate_S_matrices_aligned(
            SEED_DIR, K, return_stack=True
        )
        print('Aligned cost for B',B_align_costs)

        """
        plot_report_empirical(match, 5, "",
                            out_path=f"{OUT}/report_clean.pdf",
                            include_markov_baselines=False)
        plot_bic_report_empirical(match,5, "",
                                out_path=f"{OUT}/report_bic_clean.pdf",
                                include_markov_baselines=False)

        # Full version with MC1/MC2 (supplementary)
        plot_report_empirical(match, 5, "",
                            out_path=f"{OUT}/report_full.pdf",
                            include_markov_baselines=True)
        plot_bic_report_empirical(match, 5, "",
                                out_path=f"{OUT}/report_bic_full.pdf",
                                include_markov_baselines=True)
        """
        plot_full_panel_empirical(match, bic_df, true_K=11, B_mean=B_mean,B_std=B_std,B_stack=B_stack,
                                  S_mean=S_mean, S_std=S_std,S_stack=S_stack,
                                  node_map=my_node_map,  # Passing the dictionary object here
                        k_folds=10, out_path= OUT+ "panel_clean_ceiling.pdf",
                        include_markov_baselines=False, include_gt=False)
        print_significance_table(B_mean, B_std, my_node_map, k_folds=10, t_critical=2.26)


        plot_robust_data_driven_clusters_S(
            S_mean, S_std, my_node_map, k_folds=10,
            out_path=OUT + "Bayern_Munich_tactical_heatmap_S.pdf",
            S_stack=S_stack,
        )

        compare_S_B_topology(B_mean, B_std, S_mean, S_std, my_node_map, k_folds=10, t_critical=2.26)

        # ── Cluster evolution across K=3, 5, 7 ──
        EVOLUTION_KS = [3, 5, 7]
        data_by_k = {}
        for k_val in EVOLUTION_KS:
            B_mean_k, B_std_k, n_folds_k, B_stack_k, B_align_costs_k = aggregate_B_matrices_aligned(
                SEED_DIR, k_val, return_stack=True
            )
            data_by_k[k_val] = (B_mean_k, B_std_k, my_node_map, n_folds_k, B_stack_k)  # <- 5-tuple now

        plot_cluster_evolution(
            data_by_k,
            out_path=OUT + "Bayern_Munich_cluster_evolution.pdf",
            manual_labels=manual_labels,
            manual_colors=manual_colors,
        )

        plot_heatmap_only(
            B_mean=B_mean,
            B_std=B_std,
            B_stack=B_stack,
            node_map=my_node_map,  # Passing the dictionary object here
            k_folds=10,
            out_path= OUT+ "Bayern_Munich_tactical_heatmap_B.pdf",
        )
        plot_robust_transition_clusters(
            T_mean=T_mean,
            T_std=T_std,
            k_folds=10,
            out_path= OUT+ "Bayern_Munich_tactical_heatmap_T.pdf",
        )

        generate_standalone_horizontal_legend(
            out_path= OUT+ "legend_clean.png",
            include_markov_baselines=False
        )

        # Full version (supplementary legend)
        generate_standalone_horizontal_legend(
            out_path= OUT+ "legend_full.png",
            include_markov_baselines=True
        )

