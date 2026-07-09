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
from pathlib import Path
import seaborn as sns
import json
# ---- LaTeX-style rendering ---------------------------------------------------
import matplotlib
matplotlib.use("pdf")
import matplotlib.patches as patches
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

def average_T_across_folds(seed_dir, K, T_g):
    pattern = os.path.join(seed_dir, "*", f"K_{K}", "hmm_res.pkl")
    paths = sorted(glob.glob(pattern),
                   key=lambda p: int(os.path.basename(os.path.dirname(os.path.dirname(p)))))
    if not paths:
        raise FileNotFoundError(f"No folds matched {pattern}")
    aligned = []
    for p in paths:
        T = _load_T(p)
        aligned.append(_align_B_to_R(T, T_g))
    stack = np.stack(aligned, axis=0)
    return stack.mean(axis=0), stack.std(axis=0, ddof=1), len(paths)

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

# Consolidated Plotting Function (Replaces homo/hetero duplicates)
def plot_report(df, true_K, title, out_path, n_folds=10, alpha=0.05):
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

    # Nadeau-Bengio CI exclusively for the paired difference.
    lam_lo, lam_hi = nb_ci_diff(df["Mean_Diff"], df["Std_Diff"], n_folds, df["n_train_mean"], df["n_test_mean"], alpha)

    fig, ax1 = plt.subplots(figsize=(7.5, 4.5))
    ax2 = ax1.twinx()

    # --- Left Axis: Context (Absolute Performance & Variance) ---
    ax1.plot(K, df["Mean_LL_HMM"], "o-", color=C_HMM, label=r"HMM", **MARKER_KW)
    ax1.fill_between(K, hmm_lo, hmm_hi, color=C_HMM, alpha=0.15, linewidth=0)

    ax1.plot(K, df["Mean_LL_SB"], "s-", color=C_SB, label=r"Null Model", **MARKER_KW)
    ax1.fill_between(K, sb_lo, sb_hi, color=C_SB, alpha=0.15, linewidth=0)

    # --- Right Axis: Inference (Paired Gap & NB Confidence Interval) ---
    ax2.plot(K, df["Mean_Diff"], "^-", color=C_LAM, label=r"Gap ($\Lambda$)", **MARKER_KW)
    ax2.fill_between(K, lam_lo, lam_hi, color=C_LAM, alpha=0.15, linewidth=0)
    
    # It is highly recommended to add a zero-line on ax2 so the reader can evaluate significance
    ax2.axhline(0, color='gray', linestyle=':', alpha=0.8, zorder=0)

    _style_axes(ax1, ax2)

    ax1.set_xlabel(r"Number of Hidden States ($K$)", labelpad=8)
    ax1.set_ylabel(r"Test Set Log-Likelihood (per step)", labelpad=8)
    ax2.set_ylabel(r"Information Gain (Nats)", color=C_LAM, labelpad=12)

    ax1.set_title(title, fontweight="bold", pad=14)
    ax1.xaxis.set_major_locator(MaxNLocator(integer=True))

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


def plot_avg_T_with_ground_truth(T_mean, T_g, out_path, title=r""):
    row_linkage = linkage(T, method='ward')
    row_perm = leaves_list(row_linkage)
    col_linkage = linkage(T.T, method='ward')
    col_perm = leaves_list(col_linkage)
    
    # CRITICAL FIX: The rows MUST be permuted if you are permuting the y-axis labels.
    T_plot = T_mean[row_perm][:, col_perm]
    T_g_plot = T_g[row_perm][:, col_perm]
    
    n_E, n_V = T_plot.shape
    fig, ax = plt.subplots(figsize=(max(8, n_V * 0.18), max(4, n_E * 0.28)))

    im = ax.imshow(T_plot, aspect="auto", cmap="Blues", interpolation="nearest",
                   vmin=0.0, vmax=max(T_plot.max(), 1e-12))

    rs, cs = np.nonzero(T_plot > 0)
    for i, j in zip(rs, cs):
        ax.add_patch(plt.Rectangle((j - 0.5, i - 0.5), 1, 1,
                                   fill=False, edgecolor="#c0322b", linewidth=1.4))

    cbar = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.02)
    cbar.set_label(r"$\bar{T}_{e,e}$")
    ax.set_xlabel(r"Hyperedge $e$", labelpad=8)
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


def generate_standalone_horizontal_legend(out_path="horizontal_legend.png"):
    """
    Generates a standalone, horizontal legend matching the provided figure's styling.
    Saves directly to disk to avoid manual screenshot degradation.
    """
    # 1. Define proxy artists matching the exact styling of the original plot
    handles = [
        Line2D([0], [0], color='#0072B2', lw=2.0, marker='o', markersize=7,
               markerfacecolor='#0072B2', markeredgecolor='white', markeredgewidth=1.5, 
               label='HMM'),
        Line2D([0], [0], color='#7F7F7F', lw=2.0, marker='s', markersize=7,
               markerfacecolor='#7F7F7F', markeredgecolor='white', markeredgewidth=1.5, 
               label='Null Model'),
        Line2D([0], [0], color='#D55E00', lw=2.0, marker='^', markersize=7,
               markerfacecolor='#D55E00', markeredgecolor='white', markeredgewidth=1.5, 
               label=r'Gap ($\Lambda$)')
    ]

    # 2. Initialize a figure with an arbitrary size (bbox_inches will crop it later)
    fig, ax = plt.subplots(figsize=(8, 2))
    
    # 3. Disable all axis elements to leave a blank canvas
    ax.axis('off')

    # 4. Generate the legend
    # ncol=3 aligns items horizontally
    # fancybox=False and edgecolor='black' recreate the square, sharp border
    legend = ax.legend(handles=handles, loc='center', ncol=3, frameon=True,
                       edgecolor='black', framealpha=1.0, fancybox=False,
                       fontsize=14, handlelength=2.5, columnspacing=1.5)
    
    # 5. Save the figure with a tight bounding box around the legend only
    # This replaces the need for a manual screenshot.
    fig.savefig(out_path, dpi=300, bbox_inches='tight', pad_inches=0.05)
    print(f"High-resolution horizontal legend saved to {out_path}")
    
    # Display the plot temporarily if running in an interactive environment
    plt.show()
    plt.close(fig)


def plot_robust_transition_clusters(T_mean, T_std, k_folds, out_path="robust_transitions.png", t_critical=2.26):
    """
    Reorganizes transition matrix columns (Destination States) based on their maximum 
    transition probabilities from Source States, gating assignments using a 
    Logit Delta-Method threshold against the uniform transition baseline (1/K).
    Displays high-visibility transition probability values inside each cell to 3 decimal places.
    """
    # Matrix is square (K, K) representing transitions between K states
    K = T_mean.shape[0]

    # 1. Delta-Method Logit Thresholding for Transition Probabilities
    epsilon = 1e-5
    p = np.clip(T_mean, epsilon, 1 - epsilon)
    
    chance_baseline = 1.0 / K
    logit_p = np.log(p / (1 - p))
    logit_baseline = np.log(chance_baseline / (1 - chance_baseline))
    
    std_logit = T_std / (p * (1 - p))
    # Safety floor added to prevent division by zero on deterministic fold pathways
    se_logit = (std_logit / np.sqrt(k_folds)) + 1e-9
    
    t_matrix = (logit_p - logit_baseline) / se_logit
    
    raw_assigned_states = np.argmax(T_mean, axis=0)
    max_probs = np.max(T_mean, axis=0)
    
    assigned_states = np.zeros(K, dtype=int)
    for v in range(K):
        t_value = t_matrix[raw_assigned_states[v], v]
        if t_value >= t_critical:
            assigned_states[v] = raw_assigned_states[v]
        else:
            assigned_states[v] = K  # Categorize as 'Unassigned / Noise'
            
    # 2. Sort and Structure Columns (Destination States)
    sort_data = [(v, assigned_states[v], max_probs[v]) for v in range(K)]
    sort_data.sort(key=lambda x: (x[1], -x[2]))

    perm = [item[0] for item in sort_data]
    x_labels = [f"State {v} (Fail)" if s == K else f"State {v}" for v, s, _ in sort_data]

    T_plot = T_mean[:, perm].copy()

    # 3. Enhanced Plotting Architecture
    # Adjusted scaling slightly to accommodate the larger cell labels gracefully
    fig, ax = plt.subplots(figsize=(max(15, K * 1.3), max(9, K * 1.1)), facecolor='white')
    
    # MODIFICATION: Increased 'fontsize' to 16 inside annot_kws for significantly larger numbers
    heatmap = sns.heatmap(T_plot, ax=ax, cmap="Blues", 
                vmin=0.0, vmax=max(T_plot.max(), 0.20),
                linewidths=0.5, linecolor='lightgrey',
                annot=True, fmt=".3f",
                annot_kws={'fontsize': 16, 'fontweight': 'bold'},
                cbar_kws={'pad': 0.02})

    cbar = ax.collections[0].colorbar
    cbar.ax.tick_params(labelsize=14) 
    cbar.set_label(r'Mean Transition Probability ($\bar{T}_{i,j}$)', size=18, weight='bold', labelpad=10)

    ax.set_xticks(np.arange(K) + 0.5)
    ax.set_yticks(np.arange(K) + 0.5)
    
    # Axis typography configurations
    ax.set_xticklabels(x_labels, rotation=45, ha="right", fontsize=14, fontweight='bold')
    ax.set_yticklabels([f"State {i}" for i in range(K)], rotation=0, fontsize=16, fontweight='bold')
    
    # 4. Draw Transition Bounding Boxes
    current_state = sort_data[0][1]
    start_idx = 0
    
    for i in range(1, K + 1):
        if i == K or sort_data[i][1] != current_state:
            width = i - start_idx
            if current_state != K:
                rect = patches.Rectangle((start_idx, current_state), width, 1, 
                                         linewidth=3, edgecolor='red', facecolor='none', zorder=10)
            else:
                rect = patches.Rectangle((start_idx, 0), width, K, 
                                         linewidth=2, edgecolor='black', linestyle='--', facecolor='none', zorder=10)
            ax.add_patch(rect)
            start_idx = i
            if i < K:
                current_state = sort_data[i][1]

    ax.set_ylabel("Source States ($S_t$)", fontweight="bold", fontsize=18, labelpad=15)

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

    OUT = "/home/rondeaua/PhD_AR/STAGE_1/HyperDynamics/experiments/HMM/plots/Emp/Bayern_Munich_config5/formation_size_4/66/"
    # create directory 
    Path(OUT).mkdir(parents=True, exist_ok=True)

    type = 'empirical'
    if type == 'synthetic':
        homo = pd.read_csv("/home/rondeaua/PhD_AR/STAGE_1/HyperDynamics/experiments/HMM/synthetic_heterogeneous_watts_strogatz_hypergraph_config39_test_HMM_K_sweep_homogeneous/NMC/66/report_statistics.csv")
        hetero = pd.read_csv("/home/rondeaua/PhD_AR/STAGE_1/HyperDynamics/experiments/HMM/synthetic_heterogeneous_watts_strogatz_hypergraph_config39_test_HMM_K_sweep_heterogeneous/NMC/66/report_statistics_heterogeneous.csv")
        hes = pd.read_csv("/home/rondeaua/PhD_AR/STAGE_1/HyperDynamics/experiments/HMM/plots/overlap_sweep/lambda_vs_Hyperedge Size.csv")
        ov = pd.read_csv("/home/rondeaua/PhD_AR/STAGE_1/HyperDynamics/experiments/HMM/plots/overlap_sweep/lambda_vs_Overlap.csv")

        plot_report(homo, true_K=15, title=r"", out_path=f"{OUT}/report_homogeneous.pdf")
        plot_report(hetero, true_K=45, title=r"", out_path=f"{OUT}/report_heterogeneous.pdf")
        plot_lambda_vs(hes, x_col="Hyperedge Size", xlabel=r"Hyperedge Size", title=r"", out_path=f"{OUT}/lambda_vs_hyperedge_size.pdf")
        plot_lambda_vs(ov, x_col="Overlap", xlabel=r"Overlap", title=r"", out_path=f"{OUT}/lambda_vs_overlap.pdf")

        print("\nAll done.")

        # Matrix Plot Execution
        R_PATH    = "/home/rondeaua/PhD_AR/STAGE_1/HyperDynamics/experiments/HMM/synthetic_heterogeneous_watts_strogatz_hypergraph_config39_test_HMM_K_sweep_heterogeneous/NMC/66/R.npy"
        T_PATH    = "/home/rondeaua/PhD_AR/STAGE_1/HyperDynamics/experiments/HMM/synthetic_heterogeneous_watts_strogatz_hypergraph_config39_test_HMM_K_sweep_heterogeneous/NMC/66/T.npy"        
        
        SEED_DIR  = ("/home/rondeaua/PhD_AR/STAGE_1/HyperDynamics/experiments/HMM/synthetic_heterogeneous_watts_strogatz_hypergraph_config39_test_HMM_K_sweep_heterogeneous/NMC/66")
        K         = 45
        OUT_PDF   = OUT +"/Heterog_B_avg_with_ground_truth_rows_clustered.pdf"

        R = np.load(R_PATH).astype(float)
        T = np.load(T_PATH).astype(float)

        T_mean, T_std, n_folds = average_T_across_folds(SEED_DIR, K=K, T=T)

        B_mean, B_std, n_folds = average_B_across_folds(SEED_DIR, K=K, R=R)
        print(f"averaged over {n_folds} folds → B shape {B_mean.shape}")

        plot_avg_B_with_ground_truth(B_mean, R, OUT_PDF)
    else : 
        match = pd.read_csv("/home/rondeaua/PhD_AR/STAGE_1/HyperDynamics/experiments/HMM/Emp/Bayern_Munich_config5/formation_size_4/66/report_statistics.csv")
        with open("/home/rondeaua/PhD_AR/STAGE_1/HyperDynamics/experiments/HMM/Emp/Bayern_Munich_config5/formation_size_4/66node_map.json", "r") as f:
            my_node_map = json.load(f)


        # Matrix Plot Execution
        SEED_DIR  = ("/home/rondeaua/PhD_AR/STAGE_1/HyperDynamics/experiments/HMM/Emp/Bayern_Munich_config5/formation_size_4/66")
        K         = 4
        OUT_PDF   = OUT +"Bayern_Munich_config5_66.pdf"


        T_mean, T_std, n_folds = aggregate_T_matrices_aligned(SEED_DIR, K)

        B_mean, B_std, n_folds = aggregate_B_matrices_aligned(SEED_DIR, K)


        plot_report(match, true_K=4, title=r"", out_path=f"{OUT}/report.pdf")

        plot_robust_data_driven_clusters(
            B_mean=B_mean,
            B_std=B_std,
            node_map=my_node_map,  # Passing the dictionary object here
            k_folds=10,
            out_path= OUT+ "Bayern_Munich_config5_66_tactical_heatmap_B.pdf",
        )
        plot_robust_transition_clusters(
            T_mean=T_mean,
            T_std=T_std,
            k_folds=10,
            out_path= OUT+ "Bayern_Munich_config5_66_tactical_heatmap_T.pdf",
        )

        generate_standalone_horizontal_legend(out_path= OUT+ "legend.pdf")