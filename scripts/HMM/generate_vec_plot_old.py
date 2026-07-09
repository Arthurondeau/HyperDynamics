"""
Generate four publication-ready plots (LaTeX-rendered) from the uploaded CSVs:
  1. report_homogeneous.pdf   - HMM vs Null + Tactical Gap, true K=15
  2. report_heterogeneous.pdf - HMM vs Null + Tactical Gap, true K=45
  3. lambda_vs_hyperedge_size.pdf
  4. lambda_vs_overlap.pdf

CIs use the Nadeau-Bengio (2003) corrected variance:
    Var_corr = Var * (1/k + n_test/n_train)
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import matplotlib as mpl
from matplotlib.ticker import MaxNLocator
from scipy import stats
import os, glob, pickle
from scipy.optimize import linear_sum_assignment
from scipy.cluster.hierarchy import linkage, leaves_list
from matplotlib.ticker import MaxNLocator

# ---- LaTeX-style rendering ---------------------------------------------------
# Force matplotlib to use the PDF backend so nothing falls back to raster.
import matplotlib
matplotlib.use("pdf")

plt.rcParams.update({
    # --- text rendering ---
    "text.usetex": False,           # flip to True if you have a full TeX install
    "mathtext.fontset": "cm",       # Computer Modern math
    "font.family": "serif",
    "font.serif": ["DejaVu Serif"],

    # --- VECTOR PDF SETTINGS ---
    "pdf.fonttype": 42,             # TrueType (Type 42): text stays selectable/editable
    "ps.fonttype": 42,              # same for PS/EPS exports
    "pdf.compression": 6,           # lossless zlib compression of streams
    "pdf.use14corefonts": False,    # embed fonts instead of using PDF's 14 base fonts
    "svg.fonttype": "none",         # in case you also export SVG

    # --- sizing & style ---
    "axes.labelsize": 16,
    "font.size": 11,
    "legend.fontsize": 14,
    "xtick.labelsize": 14,
    "ytick.labelsize": 14,
    "axes.titlesize": 13,
    "axes.linewidth": 1.0,
    "lines.linewidth": 1.6,
    "figure.dpi": 150,              # only affects raster previews, not PDF resolution
    "savefig.dpi": "figure",
    "savefig.format": "pdf",
    "savefig.bbox": "tight",
    "savefig.transparent": False,
    "path.simplify": True,          # simplify long paths (still vector)
    "path.simplify_threshold": 0.0, # 0.0 = no precision loss
    "agg.path.chunksize": 0,        # don't split paths
})

OUT = "/home/rondeaua/PhD_AR/STAGE_1/HyperDynamics/experiments/HMM/plots/"


def _load_B(pkl_path):
    """Try the loaders that produce files starting with non-standard magic bytes."""
    # 1. joblib (handles its own compression: gzip, lz4, zstd, etc.)
    try:
        import joblib
        res = joblib.load(pkl_path)
        return np.asarray(res["B"])
    except Exception:
        pass

    # 2. torch (saved with torch.save)
    try:
        import torch
        res = torch.load(pkl_path, map_location="cpu", weights_only=False)
        B = res["B"]
        return B.detach().cpu().numpy() if hasattr(B, "detach") else np.asarray(B)
    except Exception:
        pass

    # 3. plain pickle (fallback)
    with open(pkl_path, "rb") as f:
        res = pickle.load(f)
    return np.asarray(res["B"])


def _align_B_to_R(B, R):
    """
    Permute rows of B so row i corresponds to ground-truth hyperedge i in R.
    Uses Hungarian on similarity B @ R.T. Requires B.shape[0] >= R.shape[0].
    Returns the aligned (|E_R| x |V|) sub-matrix of B.
    """
    sim = B @ R.T                                 # (K_B, K_R)
    b_idx, r_idx = linear_sum_assignment(-sim)    # maximise total similarity
    perm = np.empty(R.shape[0], dtype=int)
    perm[r_idx] = b_idx                           # for each R row, the matching B row
    return B[perm]


def average_B_across_folds(seed_dir, K, R):
    """
    seed_dir : .../NMC/<seed>   (contains fold subdirs 0, 1, 2, ...)
    K        : the K_<K> sub-folder to use
    R        : ground-truth (|E| x |V|) used to align fold-wise B's before averaging
    """
    pattern = os.path.join(seed_dir, "*", f"K_{K}", "hmm_res.pkl")
    paths = sorted(glob.glob(pattern),
                   key=lambda p: int(os.path.basename(os.path.dirname(os.path.dirname(p)))))
    if not paths:
        raise FileNotFoundError(f"No folds matched {pattern}")

    aligned = []
    for p in paths:
        B = _load_B(p)
        aligned.append(_align_B_to_R(B, R))
    stack = np.stack(aligned, axis=0)             # (n_folds, |E|, |V|)
    return stack.mean(axis=0), stack.std(axis=0), len(paths)



# ---- Nadeau-Bengio CI --------------------------------------------------------
def nb_ci(mean, std, k, n_train, n_test, alpha=0.05):
    """Nadeau-Bengio corrected CI on the mean of per-fold scores."""
    mean = np.asarray(mean, dtype=float)
    var = np.asarray(std, dtype=float) ** 2
    n_train = np.asarray(n_train, dtype=float)
    n_test = np.asarray(n_test, dtype=float)
    corrected_var = var * (1.0 / k + n_test / n_train)
    se = np.sqrt(corrected_var)
    tcrit = stats.t.ppf(1 - alpha / 2, df=k - 1)
    return mean - tcrit * se, mean + tcrit * se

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
 
 
def _apply_rc():
    """Return a dict of rcParams for publication-quality rendering."""
    return {
        "font.family"       : "serif",
        "font.serif"        : ["STIXGeneral", "DejaVu Serif", "Times New Roman"],
        "mathtext.fontset"  : "stix",        # best math/text harmony
        "axes.linewidth"    : 1.2,
        "xtick.direction"   : "out",
        "ytick.direction"   : "out",
        "xtick.major.width" : 1.2,
        "ytick.major.width" : 1.2,
        "xtick.major.size"  : 5,
        "ytick.major.size"  : 5,
        "xtick.labelsize"   : 16,
        "ytick.labelsize"   : 16,
        "axes.labelsize"    : 18,
        "axes.titlesize"    : 20,
        "legend.fontsize"   : 16,
        "figure.dpi"        : 150,
    }
 
 
def _style_axes(ax1, ax2, c_lam=C_LAM, c_spine=C_SPINE):
    """Remove top spines, colour all remaining spines and ticks uniformly."""
    for ax in (ax1, ax2):
        ax.grid(False)
        ax.spines["top"].set_visible(False)
 
    # ax1: left + bottom + right (shared with ax2) kept
    for spine in ("bottom", "left", "right"):
        ax1.spines[spine].set_color(c_spine)
 
    # ax2 right spine coloured to match secondary axis
    ax2.spines["right"].set_color(c_lam)
    ax2.spines["bottom"].set_color(c_spine)   # required to avoid artefacts
    ax2.spines["left"].set_color(c_spine)
 
    ax1.tick_params(axis="both", color=c_spine, labelcolor=c_spine)
    ax2.tick_params(axis="y",    color=c_lam,   labelcolor=c_lam)
 
 
def _annotate_true_k(ax, true_K, c=C_TRUE):
    """Draw a dashed vertical line + rotated label for the known true K."""
    ax.axvline(true_K, color=c, linestyle="--", linewidth=1.2, zorder=0, alpha=0.6)
 
    # Compute position AFTER limits have been set by tight_layout pre-draw
    y_lo, y_hi = ax.get_ylim()
    y_pos = y_lo + 0.06 * (y_hi - y_lo)
    ax.text(
        true_K + 0.35, y_pos,
        f"$K = {true_K}$",
        color       = c,
        fontsize    = 10,
        rotation    = 90,
        va          = "bottom",
        ha          = "left",
        fontstyle   = "italic",
    )
 
 
def plot_report_hetero(df, true_K, title, out_path, n_folds=10, alpha=0.05):
    """
    Render a publication-grade dual-axis performance figure.
 
    Left axis  : HMM and null-model log-likelihoods with CIs.
    Right axis : Tactical gap (Λ) with CI, coloured vermilion.
    """
    with mpl.rc_context(_apply_rc()):   # ← scoped: never pollutes global state
 
        df = df.sort_values("K").reset_index(drop=True)
        K  = df["K"].values
 
        # --- Confidence intervals ---
        hmm_lo, hmm_hi = nb_ci(df["Mean_LL_HMM"], df["Std_LL_HMM"], n_folds, df["n_train_mean"], df["n_test_mean"], alpha)
        sb_lo,  sb_hi  = nb_ci(df["Mean_LL_SB"],  df["Std_LL_SB"],  n_folds, df["n_train_mean"], df["n_test_mean"], alpha)
        lam_lo, lam_hi = nb_ci(df["Mean_Diff"],   df["Std_Diff"],   n_folds, df["n_train_mean"], df["n_test_mean"], alpha)
 
        # --- Layout ---
        fig, ax1 = plt.subplots(figsize=(7.5, 4.5))
        ax2 = ax1.twinx()
 
        # --- Primary axis: HMM & null model ---
        ax1.plot(K, df["Mean_LL_HMM"], "o-", color=C_HMM, label=r"HMM", **MARKER_KW)
        ax1.fill_between(K, hmm_lo, hmm_hi, color=C_HMM, alpha=0.15, linewidth=0)
 
        ax1.plot(K, df["Mean_LL_SB"], "s-", color=C_SB, label=r"Null Model", **MARKER_KW)
        ax1.fill_between(K, sb_lo, sb_hi, color=C_SB, alpha=0.15, linewidth=0)
 
        # --- Secondary axis: Tactical gap ---
        ax2.plot(K, df["Mean_Diff"], "^-", color=C_LAM, label=r"Gap ($\Lambda$)", **MARKER_KW)
        ax2.fill_between(K, lam_lo, lam_hi, color=C_LAM, alpha=0.15, linewidth=0)
 
        # --- Spine & tick styling ---
        _style_axes(ax1, ax2)
 
        # --- Labels ---
        ax1.set_xlabel(r"Number of Hidden States ($K$)", labelpad=8)
        ax1.set_ylabel(r"Test Set Log-Likelihood (per step)",      labelpad=8)
        ax2.set_ylabel(r"Information Gain (Nats)",
                       color=C_LAM, labelpad=12)
 
        ax1.set_title(title, fontweight="bold", pad=14)
        ax1.xaxis.set_major_locator(MaxNLocator(integer=True))
 
        # --- True-K annotation (must come after draw so limits are stable) ---
        fig.tight_layout()
        fig.canvas.draw()
        _annotate_true_k(ax1, true_K)
 
        # --- Legend: inside the plot, bottom-left clear of the K annotation ---
        h1, l1 = ax1.get_legend_handles_labels()
        h2, l2 = ax2.get_legend_handles_labels()
        leg = ax1.legend(
            h1 + h2, l1 + l2,
            loc            = "lower right",
            bbox_to_anchor = (0.78, 0.03),   # nudged away from right spine
            ncol           = 1,
            frameon        = True,
            framealpha     = 0.95,
            edgecolor      = C_SPINE,
            fancybox       = False,           # square corners — cleaner for print
            handlelength   = 2.0,
            handletextpad  = 0.6,
            borderpad      = 0.8,
            labelspacing   = 0.5,
        )
        leg.get_frame().set_linewidth(0.8)
 
        # --- Export ---
        fig.savefig(out_path, format="pdf", bbox_inches="tight", dpi=300)
        plt.close(fig)
        print(f"saved → {out_path}")


def plot_report_homo(df, true_K, title, out_path, n_folds=10, alpha=0.05):
    """
    Render a publication-grade dual-axis performance figure.
 
    Left axis  : HMM and null-model log-likelihoods with CIs.
    Right axis : Tactical gap (Λ) with CI, coloured vermilion.
    """
    with mpl.rc_context(_apply_rc()):   # ← scoped: never pollutes global state
 
        df = df.sort_values("K").reset_index(drop=True)
        K  = df["K"].values
 
        # --- Confidence intervals ---
        hmm_lo, hmm_hi = nb_ci(df["Mean_LL_HMM"], df["Std_LL_HMM"], n_folds, df["n_train_mean"], df["n_test_mean"], alpha)
        sb_lo,  sb_hi  = nb_ci(df["Mean_LL_SB"],  df["Std_LL_SB"],  n_folds, df["n_train_mean"], df["n_test_mean"], alpha)
        lam_lo, lam_hi = nb_ci(df["Mean_Diff"],   df["Std_Diff"],   n_folds, df["n_train_mean"], df["n_test_mean"], alpha)
 
        # --- Layout ---
        fig, ax1 = plt.subplots(figsize=(7.5, 4.5))
        ax2 = ax1.twinx()
 
        # --- Primary axis: HMM & null model ---
        ax1.plot(K, df["Mean_LL_HMM"], "o-", color=C_HMM, label=r"HMM", **MARKER_KW)
        ax1.fill_between(K, hmm_lo, hmm_hi, color=C_HMM, alpha=0.15, linewidth=0)
 
        ax1.plot(K, df["Mean_LL_SB"], "s-", color=C_SB, label=r"Null Model", **MARKER_KW)
        ax1.fill_between(K, sb_lo, sb_hi, color=C_SB, alpha=0.15, linewidth=0)
 
        # --- Secondary axis: Tactical gap ---
        ax2.plot(K, df["Mean_Diff"], "^-", color=C_LAM, label=r"Gap ($\Lambda$)", **MARKER_KW)
        ax2.fill_between(K, lam_lo, lam_hi, color=C_LAM, alpha=0.15, linewidth=0)
 
        # --- Spine & tick styling ---
        _style_axes(ax1, ax2)
 
        # --- Labels ---
        ax1.set_xlabel(r"Number of Hidden States ($K$)", labelpad=8)
        ax1.set_ylabel(r"Test Set Log-Likelihood (per step)",      labelpad=8)
        ax2.set_ylabel(r"Information Gain (Nats)",
                       color=C_LAM, labelpad=12)
 
        ax1.set_title(title, fontweight="bold", pad=14)
        ax1.xaxis.set_major_locator(MaxNLocator(integer=True))
 
        # --- True-K annotation (must come after draw so limits are stable) ---
        fig.tight_layout()
        fig.canvas.draw()
        _annotate_true_k(ax1, true_K)
 
        # --- Legend: inside the plot, bottom-left clear of the K annotation ---
        h1, l1 = ax1.get_legend_handles_labels()
        h2, l2 = ax2.get_legend_handles_labels()
        leg = ax1.legend(
            h1 + h2, l1 + l2,
            loc            = "lower right",
            bbox_to_anchor = (0.95, 0.03),   # nudged away from right spine
            ncol           = 1,
            frameon        = True,
            framealpha     = 0.95,
            edgecolor      = C_SPINE,
            fancybox       = False,           # square corners — cleaner for print
            handlelength   = 2.0,
            handletextpad  = 0.6,
            borderpad      = 0.8,
            labelspacing   = 0.5,
        )
        leg.get_frame().set_linewidth(0.8)
 
        # --- Export ---
        fig.savefig(out_path, format="pdf", bbox_inches="tight", dpi=300)
        plt.close(fig)
        print(f"saved → {out_path}")




# ---- Simple Lambda-vs-X plot (CIs already in the CSV) ------------------------
def plot_lambda_vs(df, x_col, xlabel, title, out_path):
    df = df.sort_values(x_col).reset_index(drop=True)
    x = df[x_col].values
    y = df["Mean_Diff"].values
    lo = df["ci_low"].values
    hi = df["ci_high"].values

    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    c = "#2a7a2a"

    ax.errorbar(x, y, yerr=[y - lo, hi - y],
                fmt="o-", color=c, ecolor=c, capsize=4, markersize=6,
                linewidth=1.6, label=r"Gap ($\Lambda$)")
    ax.fill_between(x, lo, hi, color=c, alpha=0.18, linewidth=0)

    ax.axhline(0.0, color="black", linestyle="--", linewidth=0.8, alpha=0.6,
               label=r"Null ($\Lambda=0$)")

    ax.set_xlabel(xlabel)
    ax.set_ylabel(r"Tactical Information Gain $\Lambda$ (Nats)")
    ax.set_title(title)
    ax.grid(True, alpha=0.3)
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.legend(loc="best", frameon=True, framealpha=0.95, edgecolor="0.7")

    fig.tight_layout()
    fig.savefig(out_path, format="pdf", bbox_inches="tight",
                metadata={"Creator": "matplotlib", "Producer": "matplotlib-pdf"})
    plt.close(fig)
    print(f"saved → {out_path}")

def plot_avg_B_with_ground_truth(B_mean, R, out_path,
                                 title=r""):
    # Methodological correction: Permute rows and columns using hierarchical 
    # clustering to reveal the latent block structure.
    
    # 1. Cluster hyperedges (rows) based on ground truth
    row_linkage = linkage(R, method='ward')
    print('row_linkage',row_linkage)
    print('shape row linkage',np.shape(row_linkage))
    row_perm = leaves_list(row_linkage)
    print('row perm',row_perm)
    # 2. Cluster vertices (columns) based on ground truth
    col_linkage = linkage(R.T, method='ward')
    col_perm = leaves_list(col_linkage)
    
    # 3. Apply the permutations to both the learned matrix and ground truth
    #B_plot = B_mean[row_perm][:, col_perm]
    B_plot = B_mean[:,col_perm]
    R_plot = R[:,col_perm]
    #R_plot = R[row_perm][:, col_perm]
    
    n_E, n_V = B_plot.shape
    fig, ax = plt.subplots(figsize=(max(8, n_V * 0.18), max(4, n_E * 0.28)))

    im = ax.imshow(B_plot, aspect="auto", cmap="Blues", interpolation="nearest",
                   vmin=0.0, vmax=max(B_plot.max(), 1e-12))

    # Overlay red rectangles where R_plot[i, j] > 0
    rs, cs = np.nonzero(R_plot > 0)
    for i, j in zip(rs, cs):
        ax.add_patch(plt.Rectangle((j - 0.5, i - 0.5), 1, 1,
                                   fill=False, edgecolor="#c0322b", linewidth=1.4))

    cbar = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.02)
    cbar.set_label(r"$\bar{B}_{e,v}$")
    ax.set_xlabel(r"Vertex $v$")
    ax.set_ylabel(r"Hyperedge $e$")
    ax.set_title(title)
    
    # Display the original IDs on the axes to maintain traceability
    ax.set_xticks(np.arange(n_V))
    ax.set_xticklabels(col_perm)
    ax.set_yticks(np.arange(n_E))
    ax.set_yticklabels(row_perm)
    
    # Rotate x-axis labels to prevent overlap if n_V is large
    ax.tick_params(axis="x", labelsize=8, rotation=90)
    ax.tick_params(axis="y", labelsize=8)

    fig.tight_layout()
    fig.savefig(out_path, format="pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"saved → {out_path}")

# ---- Run all five ------------------------------------------------------------
if __name__ == "__main__":
    homo = pd.read_csv("/home/rondeaua/PhD_AR/STAGE_1/HyperDynamics/experiments/HMM/synthetic_heterogeneous_watts_strogatz_hypergraph_config39_test_HMM_K_sweep_homogeneous/NMC/66/report_statistics.csv")
    hetero = pd.read_csv("/home/rondeaua/PhD_AR/STAGE_1/HyperDynamics/experiments/HMM/synthetic_heterogeneous_watts_strogatz_hypergraph_config39_test_HMM_K_sweep_heterogeneous/NMC/66/report_statistics_heterogeneous.csv")
    hes = pd.read_csv("/home/rondeaua/PhD_AR/STAGE_1/HyperDynamics/experiments/HMM/plots/overlap_sweep/lambda_vs_Hyperedge Size.csv")
    ov = pd.read_csv("/home/rondeaua/PhD_AR/STAGE_1/HyperDynamics/experiments/HMM/plots/overlap_sweep/lambda_vs_Overlap.csv")

    plot_report_homo(
        homo, true_K=15,
        title=r"",
        out_path=f"{OUT}/report_homogeneous.pdf",
    )

    plot_report_hetero(
        hetero, true_K=45,
        title=r"",
        out_path=f"{OUT}/report_heterogeneous.pdf",
    )

    plot_lambda_vs(
        hes, x_col="Hyperedge Size",
        xlabel=r"Hyperedge Size",
        title=r"",
        out_path=f"{OUT}/lambda_vs_hyperedge_size.pdf",
    )

    plot_lambda_vs(
        ov, x_col="Overlap",
        xlabel=r"Overlap",
        title=r"",
        out_path=f"{OUT}/lambda_vs_overlap.pdf",
    )

    print("\nAll done.")


R_PATH    = "/home/rondeaua/PhD_AR/STAGE_1/HyperDynamics/experiments/HMM/synthetic_heterogeneous_watts_strogatz_hypergraph_config39_test_HMM_K_sweep_homogeneous/NMC/66/R.npy"        # |E| x |V| ground-truth incidence matrix
SEED_DIR  = ("/home/rondeaua/PhD_AR/STAGE_1/HyperDynamics/experiments/HMM/synthetic_heterogeneous_watts_strogatz_hypergraph_config39_test_HMM_K_sweep_homogeneous/NMC/66")
K         = 15
OUT_PDF   = OUT +"/Homog_B_avg_with_ground_truth_rows_clustered.pdf"

R = np.load(R_PATH).astype(float)   # change loader if R is stored differently
B_mean, B_std, n_folds = average_B_across_folds(SEED_DIR, K=K, R=R)
print(f"averaged over {n_folds} folds → B shape {B_mean.shape}")

plot_avg_B_with_ground_truth(B_mean, R, OUT_PDF)




