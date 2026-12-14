"""
Generate a Nature Communications–style LaTeX table: Model | Test LL | BIC | Delta.

Delta is ALWAYS the paired, Nadeau-Bengio corrected gap relative to the
SAME reference (the single strongest baseline, auto-identified by highest
mean test log-likelihood) -- for every row, including HMM at both K's.

Test LL (mean +/- SD, k-fold CV) comes from report_statistics.csv, and its
significance test remains the NB-corrected paired t-test.

BIC now comes from a SEPARATE full-dataset fit (BIC_statistics.csv), one
row per model/K/alpha, produced by fitting each model ONCE on 100% of the
data (no folding). BIC is reported as a plain point estimate (no CI/stars):
it is computed on a single fit and has no classical sampling distribution.
The "best K" (dagger row) is chosen as the LARGEST K at which the
full-dataset HMM BIC is <= every baseline's full-dataset BIC -- a
descriptive/corroborating comparison (Kass-Raftery evidence-strength
sense), NOT a significance claim, since BIC is not fold-resampled here.

MC3 (third-order Markov chain) is included as an extra baseline row ONLY
when it is present in BOTH csv files (CV_Test_LL_MC3_alpha_* in
report_statistics.csv and model == "MC3" in BIC_statistics.csv). If either
file lacks it, the script behaves exactly as before (SB, MC1, MC2).

Test LL's mean +/- SD per row is DESCRIPTIVE ONLY (each model's own
fold-to-fold spread) and should not be used to assess significance by
eye -- since models share the same folds, the valid significance test is
the paired NB test on fold-wise differences, which is what the Delta
column reports directly.
"""

import re
import csv
from io import StringIO

import numpy as np
import pandas as pd
from scipy import stats

# ---------------------------------------------------------------------
# 1. Configuration
# ---------------------------------------------------------------------
TARGET_K   = 4
FILE_PATH  = "/home/rondeaua/PhD_AR/STAGE_1/HyperDynamics/experiments/HMM/Emp/Final_Results/mc3/Bayern_Munich/formation_size_3421_3511/69/report_statistics.csv"
BIC_PATH   = "/home/rondeaua/PhD_AR/STAGE_1/HyperDynamics/experiments/HMM/Emp/Final_Results/mc3/Bayern_Munich/formation_size_3421_3511/69/BIC_statistics.csv"
IS_SYNTHETIC = False          # True -> include Ground Truth row if present
K_LABEL    = "true $K$" if IS_SYNTHETIC else "expected $K$"
ALPHA      = 0.5             # which MC1/MC2/MC3 alpha variant to report

# ---------------------------------------------------------------------
# 2. Robust CSV parsing (handles numpy-array cells spanning multiple lines)
# ---------------------------------------------------------------------
def load_report_csv(path):
    with open(path, "r") as f:
        text = f.read()
    lines = text.split("\n")
    headers = [h.strip() for h in lines[0].split(",")]
    rows_data, current_row = [], ""
    for line in lines[1:]:
        if re.match(r"^\s*\d+,", line):
            if current_row:
                rows_data.append(current_row)
            current_row = line
        else:
            current_row += " " + line.strip()
    if current_row:
        rows_data.append(current_row)
    reader = csv.reader(StringIO("\n".join(rows_data)))
    df = pd.DataFrame(list(reader), columns=headers)
    df["K"] = pd.to_numeric(df["K"], errors="coerce")
    return df.dropna(subset=["K"])


def parse_fold_array(cell):
    """Parse a stringified numpy array like '[-2.70 -2.71 ...]' into a 1D array."""
    if pd.isna(cell):
        return None
    s = str(cell).strip().strip("[]")
    vals = re.split(r"[\s,]+", s.strip())
    return np.array([float(v) for v in vals if v not in ("", "nan")])


# ---------------------------------------------------------------------
# 3. One-sided Nadeau–Bengio corrected paired t-test (Test LL only)
# ---------------------------------------------------------------------
def nb_test_one_sided(a_folds, b_folds, n_train, n_test):
    """
    Test H1: mean(a - b) > 0, i.e. model a outperforms model b,
    using the Nadeau–Bengio correction for the dependence between CV folds.
    Returns (mean_diff, t_stat, p_one_sided).
    """
    d = a_folds - b_folds
    k = len(d)
    mean_d = d.mean()
    var_d = d.var(ddof=1)
    denom = (1.0 / k + n_test / n_train) * var_d
    if denom <= 0 or np.isnan(denom):
        return mean_d, np.nan, np.nan
    t = mean_d / np.sqrt(denom)
    p = stats.t.sf(t, df=k - 1)  # one-sided upper-tail; survival fn for numerical stability
    return mean_d, t, p


def sig_stars(p):
    if pd.isna(p):
        return ""
    if p < 0.001:
        return "***"
    if p < 0.01:
        return "**"
    if p < 0.05:
        return "*"
    return ""


# ---------------------------------------------------------------------
# 3b. Full-dataset BIC lookup helpers (new long-format BIC_statistics.csv)
# ---------------------------------------------------------------------
def load_bic_csv(path):
    df = pd.read_csv(path)
    df["K"] = pd.to_numeric(df["K"], errors="coerce")
    df["alpha"] = pd.to_numeric(df["alpha"], errors="coerce")
    df["BIC"] = pd.to_numeric(df["BIC"], errors="coerce")
    return df


def get_bic(bic_df, model, K=None, alpha=None):
    """Look up a single BIC value from the long-format BIC dataframe."""
    sub = bic_df[bic_df["model"] == model]
    if K is not None:
        sub = sub[sub["K"] == K]
    if alpha is not None:
        sub = sub[np.isclose(sub["alpha"], alpha)]
    if sub.empty:
        raise ValueError(f"No BIC row found for model={model}, K={K}, alpha={alpha}")
    return float(sub["BIC"].iloc[0])


def _has_folds(cell):
    """True if a report cell holds a non-empty array of fold values."""
    try:
        arr = parse_fold_array(cell)
    except (ValueError, TypeError):
        return False
    return arr is not None and len(arr) > 0 and not np.isnan(arr).all()


def has_bic_model(bic_df, model):
    """True if the long-format BIC table has at least one finite BIC for `model`."""
    sub = bic_df[bic_df["model"] == model]
    return (not sub.empty) and bool(sub["BIC"].notna().any())


def select_K_by_bic_dominance(bic_df, K_values, alpha, include_mc3=False):
    """
    Largest K at which the full-dataset HMM BIC is <= every baseline's
    full-dataset BIC (SB best-K, MC1(alpha), MC2(alpha), and MC3(alpha) when
    include_mc3 is True, i.e. MC3 is present in both csvs). This is a
    DESCRIPTIVE comparison of point estimates (Kass-Raftery evidence-
    strength sense) -- NOT a significance test, since BIC here comes from
    a single fit on the full dataset with no fold-level resampling.
    """
    sb_best_bic = bic_df[bic_df["model"] == "SB"]["BIC"].min()
    mc1_bic = get_bic(bic_df, "MC1", alpha=alpha)
    mc2_bic = get_bic(bic_df, "MC2", alpha=alpha)
    mc3_bic = get_bic(bic_df, "MC3", alpha=alpha) if include_mc3 else None

    baseline_bics = [sb_best_bic, mc1_bic, mc2_bic] + ([mc3_bic] if mc3_bic is not None else [])

    qualifying_Ks = []
    for K in sorted(K_values):
        hmm_bic = get_bic(bic_df, "HMM", K=K)
        if all(hmm_bic <= b for b in baseline_bics):
            qualifying_Ks.append(K)

    if not qualifying_Ks:
        print("No K achieves full-dataset BIC dominance over every baseline.")
        return None

    K_star = max(qualifying_Ks)
    print(f"K* (largest K with full-dataset BIC <= every baseline): {K_star}")
    print(f"  BIC(HMM,K*)={get_bic(bic_df, 'HMM', K=K_star):.1f} | "
          f"BIC(SB,best)={sb_best_bic:.1f} | "
          f"BIC(MC1,a={alpha})={mc1_bic:.1f} | BIC(MC2,a={alpha})={mc2_bic:.1f}"
          + (f" | BIC(MC3,a={alpha})={mc3_bic:.1f}" if mc3_bic is not None else ""))
    return K_star


# ---------------------------------------------------------------------
# 4. Load data and select target row
# ---------------------------------------------------------------------
df = load_report_csv(FILE_PATH)
if TARGET_K not in df["K"].values:
    raise ValueError(f"K={TARGET_K} not found in {FILE_PATH}. Available K: {sorted(df['K'].unique())}")

row = df[df["K"] == TARGET_K].iloc[0]
n_train = float(row["n_train_mean"])
n_test  = float(row["n_test_mean"])

joint_folds = parse_fold_array(row["CV_Test_LL_Joint"])
n_folds = len(joint_folds)

a_tag = str(ALPHA).replace(".", "_").rstrip("0").rstrip("_") if ALPHA != int(ALPHA) else str(int(ALPHA))
alpha_col_suffix = f"alpha_{a_tag}"          # for CV_Test_LL_* fold columns (report_statistics.csv)

bic_df = load_bic_csv(BIC_PATH)
K_values_available = sorted(df["K"].unique())

# ── Optional MC3 baseline: used only if present in BOTH the report and BIC csvs ──
mc3_ll_col = f"CV_Test_LL_MC3_{alpha_col_suffix}"
mc3_in_report = mc3_ll_col in df.columns and _has_folds(row[mc3_ll_col])
mc3_in_bic = has_bic_model(bic_df, "MC3")
use_mc3 = mc3_in_report and mc3_in_bic
if use_mc3:
    print("MC3 found in both csv files -> added as an extra baseline row.")
elif mc3_in_report or mc3_in_bic:
    missing = "BIC_statistics.csv" if mc3_in_report else "report_statistics.csv"
    print(f"MC3 found in only one csv (missing in {missing}) -> MC3 skipped everywhere.")

# ── Identify best-K: the LARGEST K where the FULL-DATASET HMM BIC is <= every baseline ──
best_K = select_K_by_bic_dominance(bic_df, K_values_available, ALPHA, include_mc3=use_mc3)
if best_K is None:
    best_K = TARGET_K
    print(f"Falling back to K={TARGET_K}.")
best_row = df[df["K"] == best_K].iloc[0]

best_folds = parse_fold_array(best_row["CV_Test_LL_Joint"])
best_n_train = float(best_row["n_train_mean"])
best_n_test  = float(best_row["n_test_mean"])

baseline_specs = [
    ("Null Model (SB)",          "CV_Test_LL_Baseline",                "SB"),
    (f"MC1 ($\\alpha={ALPHA}$)", f"CV_Test_LL_MC1_{alpha_col_suffix}", "MC1"),
    (f"MC2 ($\\alpha={ALPHA}$)", f"CV_Test_LL_MC2_{alpha_col_suffix}", "MC2"),
]
if use_mc3:
    baseline_specs.append((f"MC3 ($\\alpha={ALPHA}$)", mc3_ll_col, "MC3"))

# ---------------------------------------------------------------------
# 5. Build the row set: baselines, HMM(target K), HMM(best K), [Ground Truth]
#    BIC values now sourced from bic_df (full-dataset fit), not report_statistics.csv
# ---------------------------------------------------------------------
rows_data = []
for label, ll_col, bic_model in baseline_specs:
    folds = parse_fold_array(row[ll_col])
    if bic_model == "SB":
        bic_val = float(bic_df[bic_df["model"] == "SB"]["BIC"].min())  # best SB K, full dataset
    else:
        bic_val = get_bic(bic_df, bic_model, alpha=ALPHA)
    rows_data.append({
        "label": label, "mean_ll": folds.mean(), "sd_ll": folds.std(ddof=1),
        "bic": bic_val, "folds": folds, "n_train": n_train, "n_test": n_test,
        "role": "baseline",
    })

rows_data.append({
    "label": f"HMM ($K={TARGET_K}$)", "mean_ll": joint_folds.mean(),
    "sd_ll": joint_folds.std(ddof=1), "bic": get_bic(bic_df, "HMM", K=TARGET_K),
    "folds": joint_folds, "n_train": n_train, "n_test": n_test, "role": "hmm_target",
})

rows_data.append({
    "label": f"HMM ($K={best_K}$)$^\\dagger$", "mean_ll": best_folds.mean(),
    "sd_ll": best_folds.std(ddof=1), "bic": get_bic(bic_df, "HMM", K=best_K),
    "folds": best_folds, "n_train": best_n_train, "n_test": best_n_test, "role": "hmm_best",
})

has_gt = IS_SYNTHETIC and "GT" in bic_df["model"].unique() and "Mean_LL_GT" in df.columns and pd.notna(row.get("Mean_LL_GT"))
if has_gt:
    gt_mean = float(row["Mean_LL_GT"])
    gt_std  = float(row["Std_LL_GT"])
    rows_data.append({
        "label": "\\textit{Ground Truth}", "mean_ll": gt_mean, "sd_ll": gt_std,
        "bic": get_bic(bic_df, "GT"), "folds": None, "role": "gt",
    })

# ---------------------------------------------------------------------
# 6. Identify the strongest baseline; compute Delta vs. it for EVERY row
#    (unchanged -- still test-LL, still NB-corrected paired test)
# ---------------------------------------------------------------------
baseline_rows = [r for r in rows_data if r["role"] == "baseline"]
strongest = max(baseline_rows, key=lambda r: r["mean_ll"])

for r in rows_data:
    if r["role"] == "gt":
        r["delta"], r["delta_p"] = np.nan, np.nan
        continue
    if r["label"] == strongest["label"]:
        r["delta"], r["delta_p"] = 0.0, np.nan  # reference row
        continue
    md, _, p = nb_test_one_sided(r["folds"], strongest["folds"], r["n_train"], r["n_test"])
    r["delta"], r["delta_p"] = md, p

# ---------------------------------------------------------------------
# 7. Determine best (bolded) values, excluding Ground Truth
# ---------------------------------------------------------------------
competing = [r for r in rows_data if r["role"] != "gt"]
best_ll_label = max(competing, key=lambda r: r["mean_ll"])["label"]
best_bic_label = min(competing, key=lambda r: r["bic"])["label"]

# ---------------------------------------------------------------------
# 8. Build LaTeX
# ---------------------------------------------------------------------
def ll_cell(r):
    if r["label"] == best_ll_label:
        return f"$\\mathbf{{{r['mean_ll']:.3f} \\pm {r['sd_ll']:.3f}}}$"
    return f"${r['mean_ll']:.3f} \\pm {r['sd_ll']:.3f}$"

def bic_cell(r):
    txt = f"{r['bic']:.0f}"
    if r["label"] == best_bic_label:
        return f"\\textbf{{\\num{{{txt}}}}}"
    return f"\\num{{{txt}}}"

def delta_cell(r):
    if r["role"] == "gt":
        return "--"
    if r["label"] == strongest["label"]:
        return "ref."
    sign = "+" if r["delta"] >= 0 else ""
    return f"{sign}{r['delta']:.3f}{sig_stars(r['delta_p'])}"

rows_sorted = (sorted([r for r in rows_data if r["role"] == "baseline"], key=lambda r: r["mean_ll"])
              + [r for r in rows_data if r["role"] == "hmm_target"]
              + [r for r in rows_data if r["role"] == "hmm_best"]
              + [r for r in rows_data if r["role"] == "gt"])

body_rows = []
prev_role = None
for r in rows_sorted:
    if prev_role in ("hmm_target", "hmm_best") and r["role"] == "gt":
        body_rows.append("\\midrule")
    label = f"\\textbf{{{r['label']}}}" if r["role"] == "hmm_target" else r["label"]
    body_rows.append(f"{label} & {ll_cell(r)} & {bic_cell(r)} & {delta_cell(r)} \\\\")
    prev_role = r["role"]
body = "\n".join(body_rows)

any_sig = any(sig_stars(r.get("delta_p", np.nan)) for r in rows_data)
footnote_lines = [
    f"\\item[$\\dagger$] $K={best_K}$ is the largest $K$ at which the HMM's "
    f"BIC (computed on a single fit to the full dataset) is lower than or "
    f"equal to every baseline's full-dataset BIC. This is a descriptive "
    f"comparison of point estimates, not a significance claim.",
]
if any_sig:
    footnote_lines.append(
        "\\item[*/**/***] $p<0.05/0.01/0.001$ (one-sided Nadeau--Bengio "
        f"corrected paired $t$-test on test log-likelihood; $n={n_folds}$ folds)."
    )
footnote_lines.append(
    f"\\item[$\\Delta$] Difference in mean test log-likelihood relative to "
    f"{strongest['label']}, the strongest baseline (positive favors the "
    f"row's model). This is the only valid basis for a significance claim, "
    f"since it is computed on paired, fold-matched differences; the "
    f"mean $\\pm$ 1 s.d. reported per row describes each model's own "
    f"fold-to-fold variability and should not be compared for overlap. "
    f"BIC values are point estimates from a single full-dataset fit and "
    f"are not subject to this test."
)
if has_gt:
    footnote_lines.append(
        "\\item[] Ground truth is shown as an oracle reference (upper bound on "
        "achievable performance) and is not subject to a significance test."
    )
footnotes = "\n".join(footnote_lines)

latex_code = f"""\\begin{{table}}[htbp]
\\centering
\\begin{{threeparttable}}
\\caption{{Model comparison at {K_LABEL} ($K={TARGET_K}$) and at its largest
full-dataset BIC-dominant $K={best_K}$. Test-set log-likelihood (mean $\\pm$ 1 s.d.
across $n={n_folds}$ cross-validation folds), full-dataset BIC, and the difference in
test log-likelihood relative to {strongest['label']}, the strongest
baseline.}}
\\label{{tab:model_comparison_k{TARGET_K}}}
\\setlength{{\\tabcolsep}}{{5pt}}
\\begin{{tabular}}{{l c c c}}
\\toprule
\\textbf{{Model}} & \\textbf{{Test LL (nats)}} & \\textbf{{BIC}} & {{$\\Delta$}} \\\\
\\midrule
{body}
\\bottomrule
\\end{{tabular}}
\\begin{{tablenotes}}\\footnotesize
{footnotes}
\\end{{tablenotes}}
\\end{{threeparttable}}
\\end{{table}}
"""

print(f"Extracted metrics for K={TARGET_K} ({n_folds} folds); best full-dataset BIC K={best_K}; "
     f"strongest baseline: {strongest['label']}\n")
print("----- COPY THE LATEX CODE BELOW -----\n")
print(latex_code)