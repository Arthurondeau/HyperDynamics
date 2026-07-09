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
import matplotlib.patches as patches
import matplotlib.colors as mcolors
from matplotlib.lines import Line2D
# Color palette — Okabe-Ito (colorblind-safe)
C_HMM   = "#0072B2"   # deep blue
C_SB    = "#737373"   # neutral dark grey
C_LAM   = "#D55E00"   # vermilion
C_SPINE = "#333333"   # softer than pure black
C_TRUE  = "#000000"   # annotation line

# Shared marker style
MARKER_KW = dict(
    markersize      = 7,
    markeredgecolor = "white",
    markeredgewidth = 1.2,
    linewidth       = 1.8,
)

# Unified Global Typography & Styling
plt.rcParams.update({
    "text.usetex"       : False,
    "font.family"       : "serif",
    "font.serif"        : ["STIXGeneral", "DejaVu Serif", "Times New Roman"],
    "mathtext.fontset"  : "stix",
    "pdf.fonttype"      : 42,
    "ps.fonttype"       : 42,
    "axes.linewidth"    : 1.2,
    "xtick.direction"   : "out",
    "ytick.direction"   : "out",
    "xtick.major.width" : 1.2,
    "ytick.major.width" : 1.2,
    "xtick.major.size"  : 5,
    "ytick.major.size"  : 5,
    "xtick.labelsize"   : 14,  # Harmonized across all plots
    "ytick.labelsize"   : 14,
    "axes.labelsize"    : 16,
    "axes.titlesize"    : 18,
    "legend.fontsize"   : 14,
    "figure.dpi"        : 150,
    "savefig.bbox"      : "tight",
    "savefig.format"    : "pdf",
})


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
def _align_B_to_R(B, R):
    sim = B @ R.T
    b_idx, r_idx = linear_sum_assignment(-sim)
    perm = np.empty(R.shape[0], dtype=int)
    perm[r_idx] = b_idx
    return B[perm]

def average_B_across_folds(seed_dir, K, R):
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


## Averaring for empirical 
def aggregate_B_matrices_aligned(seed_dir, K):
    pattern = os.path.join(seed_dir, "*", f"K_{K}", "hmm_res.pkl")
    paths = sorted(glob.glob(pattern),
                   key=lambda p: int(os.path.basename(os.path.dirname(os.path.dirname(p)))))
    
    if not paths:
        raise FileNotFoundError(f"No folds matched {pattern}")

    # Load all matrices first
    loaded_B_matrices = [_load_B(p) for p in paths]
    
    # 1. Establish the first fold as the structural reference
    B_ref = loaded_B_matrices[0]
    aligned_matrices = [B_ref]

    # 2. Align every other fold to the reference
    for i in range(1, len(loaded_B_matrices)):
        B_current = loaded_B_matrices[i]
        
        # Calculate pairwise distances between rows of B_current and B_ref.
        # Euclidean is used here, but 'cosine' or 'jensenshannon' might be 
        # more mathematically appropriate if B contains pure probabilities.
        cost_matrix = cdist(B_ref, B_current, metric='euclidean')
        
        # Find the optimal permutation
        # row_ind will be [0, 1, ..., K-1]
        # col_ind will be the corresponding row indices in B_current
        row_ind, col_ind = linear_sum_assignment(cost_matrix)
        
        # Reorder the rows of B_current to match B_ref
        B_aligned = B_current[col_ind, :]
        aligned_matrices.append(B_aligned)

    # 3. Stack and aggregate the now-aligned matrices
    stack = np.stack(aligned_matrices, axis=0)
    
    return stack.mean(axis=0), stack.std(axis=0, ddof=1), len(paths)

def aggregate_T_matrices_aligned(seed_dir, K):
    pattern = os.path.join(seed_dir, "*", f"K_{K}", "hmm_res.pkl")
    paths = sorted(glob.glob(pattern),
                   key=lambda p: int(os.path.basename(os.path.dirname(os.path.dirname(p)))))
    
    if not paths:
        raise FileNotFoundError(f"No folds matched {pattern}")

    # Load all matrices first
    loaded_T_matrices = [_load_T(p) for p in paths]
    
    # 1. Establish the first fold as the structural reference
    T_ref = loaded_T_matrices[0]
    aligned_matrices = [T_ref]

    # 2. Align every other fold to the reference
    for i in range(1, len(loaded_T_matrices)):
        T_current = loaded_T_matrices[i]
        
        # Calculate pairwise distances between rows of B_current and B_ref.
        # Euclidean is used here, but 'cosine' or 'jensenshannon' might be 
        # more mathematically appropriate if B contains pure probabilities.
        cost_matrix = cdist(T_ref, T_current, metric='euclidean')
        
        # Find the optimal permutation
        # row_ind will be [0, 1, ..., K-1]
        # col_ind will be the corresponding row indices in B_current
        row_ind, col_ind = linear_sum_assignment(cost_matrix)
        
        # Reorder the rows of B_current to match B_ref
        T_aligned = T_current[col_ind, :]
        aligned_matrices.append(T_aligned)

    # 3. Stack and aggregate the now-aligned matrices
    stack = np.stack(aligned_matrices, axis=0)
    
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
    include_markov_baselines=False → clean 2-model plot (HMM + SB + Gap)
    include_markov_baselines=True  → full plot with MC1 and MC2
    """
    df = df.sort_values("K").reset_index(drop=True)
    K  = df["K"].values

    if true_K == 45:
        bbox_to_anchor = (0.85, 0.03)
    else:
        bbox_to_anchor = (0.97, 0.03)

    # ── Dispersion bands ──
    hmm_lo = df["Mean_LL_HMM"]      - df["Std_LL_HMM"]
    hmm_hi = df["Mean_LL_HMM"]      + df["Std_LL_HMM"]

    # ── NB CI for paired gap ──
    paired_std = df.apply(
        lambda row: np.std(
            parse_fold_array(row["CV_Test_LL_Joint"]) -
            parse_fold_array(row["CV_Test_LL_Baseline"]),
            ddof=1
        ), axis=1
    )
    lam_lo, lam_hi = nb_ci_diff(
        df["Mean_Diff_HMM_SB"], paired_std,
        n_folds, df["n_train_mean"], df["n_test_mean"], alpha
    )

    fig, ax1 = plt.subplots(figsize=(7.5, 4.5))
    ax2 = ax1.twinx()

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

    # ── Gap ──
    ax2.plot(K, df["Mean_Diff_HMM_SB"], "^-", color=C_LAM,
             label=r"Gap ($\Lambda$)", **MARKER_KW)
    ax2.fill_between(K, lam_lo, lam_hi, color=C_LAM, alpha=0.15, linewidth=0)
    ax2.axhline(0, color="gray", linestyle=":", alpha=0.8, zorder=0)

    _style_axes(ax1, ax2)

    ax1.set_xlabel(r"Number of Hidden States ($K$)", labelpad=8)
    ax1.set_ylabel(r"Test Set Log-Likelihood (per step)", labelpad=8)
    ax2.set_ylabel(r"Information Gain (Nats)", color=C_LAM, labelpad=12)
    ax1.set_title(title, fontweight="bold", pad=14)
    ax1.set_xlim(K.min() - 0.5, K.max() + 0.5)
    ax1.set_xticks(K)
    ax1.set_xticklabels([str(k) for k in K], fontsize=8)

    fig.tight_layout()
    fig.canvas.draw()
    _annotate_true_k(ax1, true_K)

    fig.savefig(out_path)
    plt.close(fig)
    print(f"saved → {out_path}")
    _save_alpha_csv(df, out_path)


def plot_bic_report_empirical(df, true_K, title, out_path, n_folds=10,
                               include_markov_baselines=True):
    """
    include_markov_baselines=False → clean 2-model BIC plot (HMM + SB only)
    include_markov_baselines=True  → full plot with MC1 and MC2
    """
    import matplotlib.ticker as ticker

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

    if include_markov_baselines:
        mc2_vals  = df["Mean_BIC_MC2_a0_5"].values
        y_top_min = mc2_vals.min() * 0.995
        y_top_max = mc2_vals.max() * 1.005
        bot_range = y_bot_max - y_bot_min
        top_range = y_top_max - y_top_min
        ratio     = max(1, round(bot_range / top_range))

        fig, (ax_top, ax_bot) = plt.subplots(
            2, 1, figsize=(7.5, 5.5), sharex=True,
            gridspec_kw={"height_ratios": [1, ratio], "hspace": 0.04}
        )
        axes_to_plot = [ax_top, ax_bot]
        ax_bot.set_xlim(K.min() - 0.5, K.max() + 0.5)
        ax_bot.set_xticks(K)
        ax_bot.set_xticklabels([str(k) for k in K], fontsize=12)

    else:
        fig, ax_bot = plt.subplots(figsize=(7.5, 4.5))
        ax_top = None
        axes_to_plot = [ax_bot]

        ax_ins = ax_bot.inset_axes([0.25, 0.45, 0.35, 0.50])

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
                        markersize=3, linewidth=1.0)
            ax_ins.fill_between(K_zoom, vals - stds, vals + stds,
                                color=color, alpha=0.12, linewidth=0)

        ax_ins.axvline(true_K, color="red", linestyle="--",
                       linewidth=0.8, alpha=0.7)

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
        ax_ins.set_xticklabels([str(k) for k in K_zoom], fontsize=7)
        ax_ins.yaxis.set_major_formatter(
            ticker.FuncFormatter(lambda x, _: f"{x/1e3:.1f}k"))
        ax_ins.yaxis.set_major_locator(
            ticker.MaxNLocator(nbins=3, prune="both"))
        ax_ins.tick_params(labelsize=7)
        ax_ins.set_title("Zoomed", fontsize=8, pad=2)
        ax_bot.indicate_inset_zoom(ax_ins, edgecolor="black", linewidth=0.8)

        ax_bot.set_xlim(K.min() - 0.5, K.max() + 0.5)
        ax_bot.set_xticks(K)
        ax_bot.set_xticklabels([str(k) for k in K], fontsize=12)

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
                   linewidth=1.2, alpha=0.7, label=f"Expected K={true_K}")

    # ── Y limits ──
    ax_bot.set_ylim(y_bot_min, y_bot_max)
    if include_markov_baselines and ax_top is not None:
        ax_top.set_ylim(y_top_min, y_top_max)
        ax_top.spines["bottom"].set_visible(False)
        ax_bot.spines["top"].set_visible(False)
        ax_top.tick_params(bottom=False)

        d = 0.015
        kw = dict(color="k", linewidth=1.2, clip_on=False)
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
        ax_top.set_title(title, fontweight="bold", pad=10)

        # ── Inset ──
        ax_ins = ax_bot.inset_axes([0.02, 0.45, 0.35, 0.50])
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
                        markersize=3, linewidth=1.0)
            ax_ins.fill_between(K_zoom, vals - stds, vals + stds,
                                color=color, alpha=0.12, linewidth=0)

        ax_ins.axvline(true_K, color="red", linestyle="--",
                       linewidth=0.8, alpha=0.7)
        zoom_vals = np.concatenate([df[c].values[mask] for c in
                                    ["Mean_BIC_HMM", "Mean_BIC_SB", "Mean_BIC_MC1_a0_5"]])
        zoom_stds = np.concatenate([df[c].values[mask] for c in
                                    ["Std_BIC_HMM", "Std_BIC_SB", "Std_BIC_MC1_a0_5"]])
        ax_ins.set_ylim((zoom_vals - zoom_stds).min() * 0.998,
                        (zoom_vals + zoom_stds).max() * 1.002)
        ax_ins.set_xlim(k_lo - 0.5, k_hi + 0.5)
        ax_ins.set_xticks(K_zoom)
        ax_ins.set_xticklabels([str(k) for k in K_zoom], fontsize=7)
        ax_ins.yaxis.set_major_formatter(
            ticker.FuncFormatter(lambda x, _: f"{x/1e3:.1f}k"))
        ax_ins.yaxis.set_major_locator(ticker.MaxNLocator(nbins=3, prune="both"))
        ax_ins.tick_params(labelsize=7)
        ax_ins.set_title("Zoomed", fontsize=8, pad=2)
        ax_bot.indicate_inset_zoom(ax_ins, edgecolor="black", linewidth=0.8)

    else:
        ax_bot.set_title(title, fontweight="bold", pad=10)

    # ── Formatters ──
    fmt = ticker.FuncFormatter(lambda x, _: f"{x/1e3:.1f}k")
    ax_bot.yaxis.set_major_formatter(fmt)
    ax_bot.yaxis.set_major_locator(ticker.MaxNLocator(nbins=5, prune="both"))
    ax_bot.set_xlabel(r"Number of Hidden States ($K$)", labelpad=8)
    fig.text(0.01, 0.5, r"BIC (lower is better)",
             va="center", rotation="vertical", fontsize=11)

    h, l = ax_bot.get_legend_handles_labels()
    ax_bot.legend(h, l, loc="upper right", frameon=True, framealpha=0.95,
                  edgecolor=C_SPINE, fancybox=False,
                  handlelength=2.0, handletextpad=0.6,
                  borderpad=0.8, labelspacing=0.4, fontsize=8)

    _style_axes(ax_bot)
    if ax_top is not None:
        _style_axes(ax_top)

    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    print(f"saved → {out_path}")


def generate_standalone_horizontal_legend(out_path="horizontal_legend.png",
                                          include_markov_baselines=True,
                                          include_gt=True):
    C_MC1 = "#2ca02c"
    C_MC2 = "#ff7f0e"

    handles_base = [
        Line2D([0], [0], color=C_HMM, lw=2.0, marker='o', markersize=7,
               markerfacecolor=C_HMM, markeredgecolor='white',
               markeredgewidth=1.5, label='HMM'),
        Line2D([0], [0], color=C_SB, lw=2.0, marker='s', markersize=7,
               markerfacecolor=C_SB, markeredgecolor='white',
               markeredgewidth=1.5, linestyle='--', label='Null Model (SB)'),
        Line2D([0], [0], color=C_LAM, lw=2.0, marker='^', markersize=7,
               markerfacecolor=C_LAM, markeredgecolor='white',
               markeredgewidth=1.5, label=r'Gap ($\Lambda$)'),
    ]

    handles_gt = [
        Line2D([0], [0], color='black', lw=2.0, marker='x', markersize=7,
               linestyle='--', label='Ground Truth'),
    ]

    handles_markov = [
        Line2D([0], [0], color=C_MC1, lw=2.0, marker='v', markersize=7,
               markerfacecolor=C_MC1, markeredgecolor='white',
               markeredgewidth=1.5, linestyle='-.', label='MC1 (α=0.5)'),
        Line2D([0], [0], color=C_MC2, lw=2.0, marker='D', markersize=7,
               markerfacecolor=C_MC2, markeredgecolor='white',
               markeredgewidth=1.5, linestyle=':', label='MC2 (α=0.5)'),
    ]

    handles = handles_base
    if include_gt:
        handles = handles + handles_gt
    if include_markov_baselines:
        handles = handles + handles_markov

    ncol    = len(handles)
    figsize = (max(8, ncol * 2.5), 1.2)

    fig, ax = plt.subplots(figsize=figsize)
    ax.axis('off')
    ax.legend(handles=handles, loc='center', ncol=ncol,
              frameon=True, edgecolor='black', framealpha=1.0,
              fancybox=False, fontsize=12,
              handlelength=2.5, columnspacing=1.5)

    fig.savefig(out_path, dpi=300, bbox_inches='tight', pad_inches=0.05)
    print(f"Legend saved to {out_path}")
    plt.close(fig)


def plot_report(df, true_K, title, out_path, n_folds=10, alpha=0.05,
                include_markov_baselines=True):
    """
    include_markov_baselines=False → clean plot: HMM, SB, GT, Gap
    include_markov_baselines=True  → full plot: + MC1, MC2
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
    sb_lo  = df["Mean_LL_SB"]  - df["Std_LL_SB"]
    sb_hi  = df["Mean_LL_SB"]  + df["Std_LL_SB"]

    # ── NB CI for paired gap ──
    paired_std = df.apply(
        lambda row: np.std(
            parse_fold_array(row["CV_Test_LL_Joint"]) -
            parse_fold_array(row["CV_Test_LL_Baseline"]),
            ddof=1
        ), axis=1
    )
    lam_lo, lam_hi = nb_ci_diff(
        df["Mean_Diff_HMM_SB"], paired_std,
        n_folds, df["n_train_mean"], df["n_test_mean"], alpha
    )

    fig, ax1 = plt.subplots(figsize=(7.5, 4.5))
    ax2 = ax1.twinx()

    # ── HMM ──
    ax1.plot(K, df["Mean_LL_HMM"], "o-", color=C_HMM,
             label="HMM", **MARKER_KW)
    ax1.fill_between(K, hmm_lo, hmm_hi, color=C_HMM, alpha=0.15, linewidth=0)

    # ── SB ──
    ax1.plot(K, df["Mean_LL_SB"], "s--", color=C_SB,
             label="Null Model (SB)", **MARKER_KW)
    ax1.fill_between(K, sb_lo, sb_hi, color=C_SB, alpha=0.15, linewidth=0)

    # ── Ground Truth (always shown) ──
    if "Mean_LL_GT" in df.columns:
        gt_lo = df["Mean_LL_GT"] - df["Std_LL_GT"]
        gt_hi = df["Mean_LL_GT"] + df["Std_LL_GT"]
        ax1.plot(K, df["Mean_LL_GT"], "x--", color="black",
                 label="Ground Truth", **MARKER_KW)
        ax1.fill_between(K, gt_lo, gt_hi, color="black", alpha=0.10, linewidth=0)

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

    # ── Gap ──
    ax2.plot(K, df["Mean_Diff_HMM_SB"], "^-", color=C_LAM,
             label=r"Gap ($\Lambda$)", **MARKER_KW)
    ax2.fill_between(K, lam_lo, lam_hi, color=C_LAM, alpha=0.15, linewidth=0)
    ax2.axhline(0, color="gray", linestyle=":", alpha=0.8, zorder=0)

    _style_axes(ax1, ax2)

    ax1.set_xlabel(r"Number of Hidden States ($K$)", labelpad=8)
    ax1.set_ylabel(r"Test Set Log-Likelihood (per step)", labelpad=8)
    ax2.set_ylabel(r"Information Gain (Nats)", color=C_LAM, labelpad=12)
    ax1.set_title(title, fontweight="bold", pad=14)
    ax1.xaxis.set_major_locator(MaxNLocator(integer=True))

    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2,
               loc="lower right", bbox_to_anchor=bbox_to_anchor,
               ncol=1, frameon=True, framealpha=0.95,
               edgecolor=C_SPINE, fancybox=False,
               handlelength=2.0, handletextpad=0.6,
               borderpad=0.8, labelspacing=0.5)

    ax1.set_xlim(K.min() - 0.5, K.max() + 0.5)
    ax1.set_xticks(K)
    ax1.set_xticklabels([str(k) for k in K], fontsize=8)

    fig.tight_layout()
    fig.canvas.draw()
    _annotate_true_k(ax1, true_K)

    fig.savefig(out_path)
    plt.close(fig)
    print(f"saved → {out_path}")
    _save_alpha_csv(df, out_path)


def plot_bic_report(df, true_K, title, out_path, n_folds=10,
                    include_markov_baselines=True):
    """
    include_markov_baselines=False → clean plot: HMM, SB, GT (log scale)
    include_markov_baselines=True  → full plot: + MC1, MC2 (log scale)
    """
    import matplotlib.ticker as ticker

    df  = df.sort_values("K").reset_index(drop=True)
    K   = df["K"].values
    C_MC1 = "#2ca02c"
    C_MC2 = "#ff7f0e"

    fig, ax = plt.subplots(figsize=(7.5, 4.5))

    def _plot_bic_line(mean_col, std_col, color, marker, ls, label):
        lo = df[mean_col] - df[std_col]
        hi = df[mean_col] + df[std_col]
        ax.plot(K, df[mean_col], f"{marker}{ls}", color=color,
                label=label, **MARKER_KW)
        ax.fill_between(K, lo, hi, color=color, alpha=0.15, linewidth=0)

    # ── Always shown ──
    _plot_bic_line("Mean_BIC_HMM", "Std_BIC_HMM", C_HMM, "o", "-",  "HMM")
    _plot_bic_line("Mean_BIC_SB",  "Std_BIC_SB",  C_SB,  "s", "--", "Null Model (SB)")

    if "Mean_BIC_GT" in df.columns:
        _plot_bic_line("Mean_BIC_GT", "Std_BIC_GT", "black", "*", "-", "Ground Truth")

    # ── Optional ──
    if include_markov_baselines:
        _plot_bic_line("Mean_BIC_MC1_a0_5", "Std_BIC_MC1_a0_5", C_MC1, "v", "-.", "MC1 (α=0.5)")
        _plot_bic_line("Mean_BIC_MC2_a0_5", "Std_BIC_MC2_a0_5", C_MC2, "D", ":",  "MC2 (α=0.5)")

    ax.set_yscale("log")

    ax.axvline(true_K, color="red", linestyle="--",
               linewidth=1.2, alpha=0.7, label=f"True K={true_K}")

    ax.set_xlabel(r"Number of Hidden States ($K$)", labelpad=8)
    ax.set_ylabel(r"BIC — log scale (lower is better)", labelpad=8)
    ax.set_title(title, fontweight="bold", pad=14)
    ax.set_xlim(K.min() - 0.5, K.max() + 0.5)
    ax.set_xticks(K)
    ax.set_xticklabels([str(k) for k in K], fontsize=8)
    ax.legend(loc="upper left", frameon=True, framealpha=0.95,
              edgecolor=C_SPINE, fancybox=False,
              handlelength=2.0, handletextpad=0.6,
              borderpad=0.8, labelspacing=0.5)

    _style_axes(ax)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    print(f"saved → {out_path}")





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

def plot_avg_B_with_ground_truth(B_mean, R, out_path, title=r""):
    row_linkage = linkage(R, method='ward')
    row_perm = leaves_list(row_linkage)
    col_linkage = linkage(R.T, method='ward')
    col_perm = leaves_list(col_linkage)
    
    # CRITICAL FIX: The rows MUST be permuted if you are permuting the y-axis labels.
    B_plot = B_mean[row_perm][:, col_perm]
    R_plot = R[row_perm][:, col_perm]
    
    n_E, n_V = B_plot.shape
    fig, ax = plt.subplots(figsize=(max(8, n_V * 0.18), max(4, n_E * 0.28)))

    im = ax.imshow(B_plot, aspect="auto", cmap="Blues", interpolation="nearest",
                   vmin=0.0, vmax=max(B_plot.max(), 1e-12))

    rs, cs = np.nonzero(R_plot > 0)
    for i, j in zip(rs, cs):
        ax.add_patch(plt.Rectangle((j - 0.5, i - 0.5), 1, 1,
                                   fill=False, edgecolor="#c0322b", linewidth=1.4))

    cbar = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.02)
    cbar.set_label(r"$\bar{B}_{e,v}$")
    ax.set_xlabel(r"Vertex $v$", labelpad=8)
    ax.set_ylabel(r"Hyperedge $e$", labelpad=8)
    ax.set_title(title, fontweight="bold", pad=14)
    
    ax.set_xticks(np.arange(n_V))
    ax.set_xticklabels(col_perm)
    ax.set_yticks(np.arange(n_E))
    ax.set_yticklabels(row_perm)
    
    # Tick size harmonized. 
    # If overlap occurs, increase figure width rather than crushing the font size.
    ax.tick_params(axis="x", rotation=90) 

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
        ax.plot([x[i] - width/2, x[i] + width/2], [y_pos, y_pos], color='black', lw=1.2)
        ax.text(x[i], y_pos, [sig_diag, sig_offdiag][i], ha='center', va='bottom', fontsize=12, fontweight='bold')

    ax.set_ylabel(r"Transition Probability $\bar{T}_{e,e'}$", fontsize=16)
    ax.set_title("", fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=11)
    
    # Adjust y-limit to fit annotations
    ax.set_ylim(0, max(max(gt_means), max(rec_means) + max(rec_cis)) + 0.15)
    
    ax.legend(loc='upper right')

    plt.tight_layout()
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()
    
    # Print statistics to console for the manuscript
    print(f"--- Statistical Summary ---")
    print(f"Diagonal GT: {gt_diag:.4f} | Recovered: {mean_rec_diag:.4f} ± {ci_rec_diag:.4f} (p={p_diag:.2e} -> {sig_diag})")
    print(f"Off-diag GT: {gt_offdiag:.4f} | Recovered: {mean_rec_offdiag:.4f} ± {ci_rec_offdiag:.4f} (p={p_offdiag:.2e} -> {sig_offdiag})")
    print(f"saved summary bar plot → {out_path}")
def generate_standalone_horizontal_legend(out_path="horizontal_legend.png",
                                          include_markov_baselines=True):
    """
    Generates a standalone horizontal legend matching the figure styling.
    include_markov_baselines=False → only HMM, SB, Gap
    include_markov_baselines=True  → all 5 models
    """
    C_MC1 = "#2ca02c"
    C_MC2 = "#ff7f0e"

    handles_base = [
        Line2D([0], [0], color=C_HMM, lw=2.0, marker='o', markersize=7,
               markerfacecolor=C_HMM, markeredgecolor='white', markeredgewidth=1.5,
               label='HMM'),
        Line2D([0], [0], color=C_SB, lw=2.0, marker='s', markersize=7,
               markerfacecolor=C_SB, markeredgecolor='white', markeredgewidth=1.5,
               linestyle='--', label='Null Model (SB)'),
        Line2D([0], [0], color=C_LAM, lw=2.0, marker='^', markersize=7,
               markerfacecolor=C_LAM, markeredgecolor='white', markeredgewidth=1.5,
               label=r'Gap ($\Lambda$)'),
    ]

    handles_markov = [
        Line2D([0], [0], color=C_MC1, lw=2.0, marker='v', markersize=7,
               markerfacecolor=C_MC1, markeredgecolor='white', markeredgewidth=1.5,
               linestyle='-.', label='MC1 (α=0.5)'),
        Line2D([0], [0], color=C_MC2, lw=2.0, marker='D', markersize=7,
               markerfacecolor=C_MC2, markeredgecolor='white', markeredgewidth=1.5,
               linestyle=':', label='MC2 (α=0.5)'),
    ]

    if include_markov_baselines:
        handles = handles_base + handles_markov
        ncol    = 5
        figsize = (14, 1.2)
    else:
        handles = handles_base
        ncol    = 3
        figsize = (8, 1.2)

    fig, ax = plt.subplots(figsize=figsize)
    ax.axis('off')

    ax.legend(
        handles=handles, loc='center', ncol=ncol,
        frameon=True, edgecolor='black', framealpha=1.0,
        fancybox=False, fontsize=12,
        handlelength=2.5, columnspacing=1.5
    )

    fig.savefig(out_path, dpi=300, bbox_inches='tight', pad_inches=0.05)
    print(f"Legend saved to {out_path}")
    plt.close(fig)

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

    # 3. Plotting
    fig, ax = plt.subplots(
        figsize=(max(18, K * 1.5), max(12, K * 1.3)),
        facecolor='white'
    )

    heatmap = sns.heatmap(
        T_plot, ax=ax, cmap="Blues",
        vmin=0.0, vmax=max(T_plot.max(), 0.20),
        linewidths=0.5, linecolor='lightgrey',
        annot=True, fmt=".3f",
        annot_kws={'fontsize': 25, 'fontweight': 'bold'},  # ← bigger cell values
        cbar_kws={'pad': 0.02}
    )

    cbar = ax.collections[0].colorbar
    cbar.ax.tick_params(labelsize=16)
    cbar.set_label(
        r'Mean Transition Probability ($\bar{T}_{i,j}$)',
        size=18, weight='bold', labelpad=10
    )

    ax.set_xticks(np.arange(K) + 0.5)
    ax.set_yticks(np.arange(K) + 0.5)

    ax.set_xticklabels(x_labels, rotation=45, ha="right",
                       fontsize=20, fontweight='bold')       # ← bigger x labels
    ax.set_yticklabels([f"State {i}" for i in range(K)],
                       rotation=0,
                       fontsize=20, fontweight='bold')       # ← bigger y labels

    ax.set_xlabel(r"Destination States ($e_{t+1}$)",
                  fontweight="bold", fontsize=20, labelpad=15)
    ax.set_ylabel(r"Source States ($e_t$)",
                  fontweight="bold", fontsize=20, labelpad=15)

    # 4. Draw Transition Bounding Boxes
    current_state = sort_data[0][1]
    start_idx     = 0

    for i in range(1, K + 1):
        if i == K or sort_data[i][1] != current_state:
            width = i - start_idx
            if current_state != K:
                rect = patches.Rectangle(
                    (start_idx, current_state), width, 1,
                    linewidth=3, edgecolor='red',
                    facecolor='none', zorder=10
                )
            else:
                rect = patches.Rectangle(
                    (start_idx, 0), width, K,
                    linewidth=2, edgecolor='black',
                    linestyle='--', facecolor='none', zorder=10
                )
            ax.add_patch(rect)
            start_idx = i
            if i < K:
                current_state = sort_data[i][1]

    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches='tight')
    plt.close(fig)


def plot_robust_data_driven_clusters(B_mean, B_std, node_map, k_folds, out_path="robust_clusters.png", t_critical=2.26):
    idx_to_role = {v: k for k, v in node_map.items()}
    n_E, n_V = B_mean.shape

    # 1. Delta-Method Logit Thresholding
    epsilon = 1e-5
    p = np.clip(B_mean, epsilon, 1 - epsilon)
    
    chance_baseline = 1.0 / n_V
    logit_p = np.log(p / (1 - p))
    logit_baseline = np.log(chance_baseline / (1 - chance_baseline))
    
    std_logit = B_std / (p * (1 - p))
    
    # FIX: Add a tiny numerical safety floor to prevent division by zero when B_std == 0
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
    x_labels = [f"{idx_to_role.get(v, f'Node {v}')} (Fail)" if s == n_E else idx_to_role.get(v, f'Node {v}') for v, s, _ in sort_data]

    B_plot = B_mean[:, perm].copy()

    # 3. Enhanced Plotting Architecture
    fig, ax = plt.subplots(figsize=(max(16, n_V * 0.5), max(8, n_E * 1.0)), facecolor='white')
    
    heatmap = sns.heatmap(B_plot, ax=ax, cmap="Blues", 
                vmin=0.0, vmax=max(B_plot.max(), 0.20),
                linewidths=0.5, linecolor='lightgrey',
                cbar_kws={'pad': 0.02})

    cbar = ax.collections[0].colorbar
    cbar.ax.tick_params(labelsize=18) 
    cbar.set_label(r'Mean Emission Probability ($\bar{B}_{e,v}$)', size=18, weight='bold', labelpad=10)

    ax.set_xticks(np.arange(n_V) + 0.5)
    ax.set_yticks(np.arange(n_E) + 0.5)
    
    ax.set_xticklabels(x_labels, rotation=45, ha="right", fontsize=18, fontweight='bold')
    ax.set_yticklabels([f"State {i}" for i in range(n_E)], rotation=0, fontsize=16, fontweight='bold')
    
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

    ax.set_ylabel("Discovered Tactical States", fontweight="bold", fontsize=18, labelpad=15)

    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches='tight')
    plt.close(fig)

if __name__ == "__main__":

    OUT = "/home/rondeaua/PhD_AR/STAGE_1/HyperDynamics/experiments/HMM/plots/Emp/Atlético_Madrid/formation_size_442/82"
    # create directory 
    Path(OUT).mkdir(parents=True, exist_ok=True)

    type = 'emp'
    if type == 'synthetic':
        homo = pd.read_csv("/home/rondeaua/PhD_AR/STAGE_1/HyperDynamics/experiments/HMM/synthetic_heterogeneous_watts_strogatz_hypergraph_homogeneous/Synth/Final_Results/NMC/p_0.8/fixed_mc2/53/report_statistics.csv")
        hetero = pd.read_csv("/home/rondeaua/PhD_AR/STAGE_1/HyperDynamics/experiments/HMM/synthetic_heterogeneous_watts_strogatz_hypergraph_config39_test_HMM_K_sweep_heterogeneous/NMC/66/report_statistics_heterogeneous.csv")
        hes = pd.read_csv("/home/rondeaua/PhD_AR/STAGE_1/HyperDynamics/experiments/HMM/plots/overlap_sweep/lambda_vs_Hyperedge Size.csv")
        ov = pd.read_csv("/home/rondeaua/PhD_AR/STAGE_1/HyperDynamics/experiments/HMM/plots/overlap_sweep/lambda_vs_Overlap.csv")

        # ── Clean versions (HMM + SB + GT + Gap only) ──
        plot_report(homo, true_K=15, title=r"",
                    out_path=f"{OUT}/report_homo_clean.pdf",
                    include_markov_baselines=False)
        plot_bic_report(homo, true_K=15, title=r"",
                        out_path=f"{OUT}/BIC_homogeneous_clean.pdf",
                        n_folds=10, include_markov_baselines=False)

        # ── Full versions (+ MC1, MC2) ──
        plot_report(homo, true_K=15, title=r"",
                    out_path=f"{OUT}/report_homo_full.pdf",
                    include_markov_baselines=True)
        plot_bic_report(homo, true_K=15, title=r"",
                        out_path=f"{OUT}/BIC_report_homo_full.pdf",
                        n_folds=10, include_markov_baselines=True)

        # ── Legends ──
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

        # Matrix Plot Execution
        R_PATH    = "/home/rondeaua/PhD_AR/STAGE_1/HyperDynamics/experiments/HMM/synthetic_heterogeneous_watts_strogatz_hypergraph_heterogeneous/Synth/Final_Results/NMC/p_0.5/63/B.npy"
        T_PATH    = "/home/rondeaua/PhD_AR/STAGE_1/HyperDynamics/experiments/HMM/synthetic_heterogeneous_watts_strogatz_hypergraph_heterogeneous/Synth/Final_Results/NMC/p_0.5/63/T.npy"        
        
        SEED_DIR  = ("/home/rondeaua/PhD_AR/STAGE_1/HyperDynamics/experiments/HMM/synthetic_heterogeneous_watts_strogatz_hypergraph_heterogeneous/Synth/Final_Results/NMC/p_0.5/63")
        K         = 45
        OUT_B_PDF   = OUT +"/Homo_B_avg_with_ground_truth_rows_clustered.pdf"
        OUT_T_PDF   = OUT +"/Homo_T_avg_with_ground_truth_rows_clustered.pdf"

        R = np.load(R_PATH).astype(float)
        T = np.load(T_PATH).astype(float)
        T_stack, T_mean, T_std, n_folds = average_T_across_folds(
            SEED_DIR, K=K, T_g=T, R_gt=R
        )

        plot_T_recovery_summary_bars(
            T_list=list(T_stack),   # list of (E,E) arrays, one per fold
            T_g=T,
            out_path=OUT_T_PDF
        )
        

        B_mean, B_std, n_folds = average_B_across_folds(SEED_DIR, K=K, R=R)
        print(f"averaged over {n_folds} folds → B shape {B_mean.shape}")

        plot_avg_B_with_ground_truth(B_mean, R, OUT_B_PDF)
        
    else : 
        match = pd.read_csv("/home/rondeaua/PhD_AR/STAGE_1/HyperDynamics/experiments/HMM/Emp/Final_Results/Multiple_Seeding/Atletico_Madrid/formation_size_442/82/report_statistics.csv")
        with open("/home/rondeaua/PhD_AR/STAGE_1/HyperDynamics/experiments/HMM/Emp/Final_Results/Multiple_Seeding/Atletico_Madrid/formation_size_442/82node_map.json", "r") as f:
            my_node_map = json.load(f)


        # Matrix Plot Execution
        SEED_DIR  = ("/home/rondeaua/PhD_AR/STAGE_1/HyperDynamics/experiments/HMM/Emp/Final_Results/Multiple_Seeding/Atletico_Madrid/formation_size_442/82")
        K         = 3
        OUT_PDF   = OUT +"Atletico_Madrid.pdf"


        T_mean, T_std, n_folds = aggregate_T_matrices_aligned(SEED_DIR, K)

        B_mean, B_std, n_folds = aggregate_B_matrices_aligned(SEED_DIR, K)



        plot_report_empirical(match, 3, "",
                            out_path=f"{OUT}/report_clean.pdf",
                            include_markov_baselines=False)
        plot_bic_report_empirical(match, 3, "",
                                out_path=f"{OUT}/report_bic_clean.pdf",
                                include_markov_baselines=False)

        # Full version with MC1/MC2 (supplementary)
        plot_report_empirical(match, 3, "",
                            out_path=f"{OUT}/report_full.pdf",
                            include_markov_baselines=True)
        plot_bic_report_empirical(match, 3, "",
                                out_path=f"{OUT}/report_bic_full.pdf",
                                include_markov_baselines=True)



        plot_robust_data_driven_clusters(
            B_mean=B_mean,
            B_std=B_std,
            node_map=my_node_map,  # Passing the dictionary object here
            k_folds=10,
            out_path= OUT+ "Atletico_Madrid_tactical_heatmap_B.pdf",
        )
        plot_robust_transition_clusters(
            T_mean=T_mean,
            T_std=T_std,
            k_folds=10,
            out_path= OUT+ "Atletico_Madrid_tactical_heatmap_T.pdf",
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

