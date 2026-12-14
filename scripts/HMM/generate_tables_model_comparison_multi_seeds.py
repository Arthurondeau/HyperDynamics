"""
Multi-seed model comparison table: HMM at its per-seed BIC-dominant K vs.
the strongest baseline, aggregated across all seeds where BOTH
report_statistics.csv (test LL, k-fold) AND bic_statistics.csv
(full-dataset BIC, one fit per model) are available.

BIC now comes from a SEPARATE full-dataset fit per seed (bic_statistics.csv,
long format: model, K, alpha, n_params, n_obs, log_likelihood, BIC,
delta_BIC) -- NOT from Mean_BIC_* columns in report_statistics.csv, which
no longer carry per-fold BIC. BIC is a plain point estimate per seed (one
fit on that seed's full dataset); the mean +/- SD reported across seeds is
descriptive only, not a within-seed sampling distribution.

Test LL comes from report_statistics.csv as before (mean per seed across
k-folds), and its significance test (paired across seed-level means) is
unchanged.

- A seed is used ONLY IF BOTH its report_statistics.csv AND
  bic_statistics.csv exist and are readable, and report_statistics.csv has
  a row for TARGET_K. Seeds failing either condition are fully excluded
  and reported explicitly -- no partial/silent inclusion.
- Any seed where the HMM never dominates all baselines' full-dataset BIC
  at any K is skipped for the HMM(K_best) row specifically (reported
  explicitly), same as before.
- The exact number of seeds actually used is printed and included in the
  LaTeX caption/footnotes -- never assumed equal to the number of folders
  found.
"""

import re
import csv
import glob
import os
from io import StringIO

import numpy as np
import pandas as pd
from scipy import stats

# ---------------------------------------------------------------------
# 1. Configuration
# ---------------------------------------------------------------------
TARGET_K   = 4
REPORT_GLOB = "/home/rondeaua/PhD_AR/STAGE_1/HyperDynamics/experiments/HMM/Emp/Final_Results/Multiple_Seeding/Bayern_Munich/formation_size_3421_3511/*/report_statistics.csv"
BIC_GLOB    = "/home/rondeaua/PhD_AR/STAGE_1/HyperDynamics/experiments/HMM/Emp/Final_Results/Multiple_Seeding/Bayern_Munich/formation_size_3421_3511/BIC/*/BIC_statistics.csv"
ALPHA      = 0.5
TEAM_LABEL = "Atletico Madrid (4-4-2)"
SIG_TEST   = "wilcoxon"   # "wilcoxon" (recommended for small n) or "ttest"

# ---------------------------------------------------------------------
# 2. Robust CSV parsing (report_statistics.csv, unchanged)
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
    if pd.isna(cell):
        return None
    s = str(cell).strip().strip("[]")
    vals = re.split(r"[\s,]+", s.strip())
    return np.array([float(v) for v in vals if v not in ("", "nan")])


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


def paired_test(a_vals, b_vals, method="wilcoxon"):
    """One-sided: H1 mean(a - b) > 0."""
    diffs = np.asarray(a_vals) - np.asarray(b_vals)
    if np.all(diffs == 0):
        return np.nan
    if method == "wilcoxon":
        try:
            _, p = stats.wilcoxon(diffs, alternative="greater")
        except ValueError:
            p = np.nan
    else:
        t, p_two = stats.ttest_rel(a_vals, b_vals)
        p = (p_two / 2) if t > 0 else (1 - p_two / 2)
    return p


# ---------------------------------------------------------------------
# 2b. BIC CSV loading + lookup helpers (new long-format bic_statistics.csv)
# ---------------------------------------------------------------------
def load_bic_csv(path):
    df = pd.read_csv(path)
    df["K"] = pd.to_numeric(df["K"], errors="coerce")
    df["alpha"] = pd.to_numeric(df["alpha"], errors="coerce")
    df["BIC"] = pd.to_numeric(df["BIC"], errors="coerce")
    return df


def get_bic(bic_df, model, K=None, alpha=None):
    sub = bic_df[bic_df["model"] == model]
    if K is not None:
        sub = sub[sub["K"] == K]
    if alpha is not None:
        sub = sub[np.isclose(sub["alpha"], alpha)]
    if sub.empty:
        return None
    return float(sub["BIC"].iloc[0])


a_tag = str(ALPHA).replace(".", "_").rstrip("0").rstrip("_") if ALPHA != int(ALPHA) else str(int(ALPHA))
alpha_col_suffix = f"alpha_{a_tag}"  # for CV_Test_LL_* fold columns in report_statistics.csv

baseline_specs = [
    ("Null Model (SB)",          "CV_Test_LL_Baseline",                "SB"),
    (f"MC1 ($\\alpha={ALPHA}$)", f"CV_Test_LL_MC1_{alpha_col_suffix}", "MC1"),
    (f"MC2 ($\\alpha={ALPHA}$)", f"CV_Test_LL_MC2_{alpha_col_suffix}", "MC2"),
]

# ---------------------------------------------------------------------
# 3. Match seeds between REPORT_GLOB and BIC_GLOB; use only the intersection
# ---------------------------------------------------------------------
report_paths = sorted(glob.glob(REPORT_GLOB))
bic_paths = sorted(glob.glob(BIC_GLOB))

if len(report_paths) == 0:
    raise ValueError(f"No report CSVs found matching: {REPORT_GLOB}")
if len(bic_paths) == 0:
    raise ValueError(f"No BIC CSVs found matching: {BIC_GLOB}")

report_by_seed = {p.split(os.sep)[-2]: p for p in report_paths}
bic_by_seed = {p.split(os.sep)[-2]: p for p in bic_paths}

report_only = sorted(set(report_by_seed) - set(bic_by_seed))
bic_only = sorted(set(bic_by_seed) - set(report_by_seed))
candidate_seeds = sorted(set(report_by_seed) & set(bic_by_seed))

n_total_candidates = len(candidate_seeds)

# ---------------------------------------------------------------------
# 4. Per-seed extraction — skip any seed missing/unreadable in EITHER file
# ---------------------------------------------------------------------
records = []
skipped_missing = []
skipped_no_domination = []

for seed_id in candidate_seeds:
    report_path = report_by_seed[seed_id]
    bic_path = bic_by_seed[seed_id]

    try:
        df = load_report_csv(report_path)
    except Exception as e:
        print(f"Could not read report CSV for seed {seed_id} ({e}); skipping seed entirely.")
        skipped_missing.append(seed_id)
        continue

    try:
        bic_df = load_bic_csv(bic_path)
    except Exception as e:
        print(f"Could not read BIC CSV for seed {seed_id} ({e}); skipping seed entirely.")
        skipped_missing.append(seed_id)
        continue

    if TARGET_K not in df["K"].values:
        print(f"K={TARGET_K} not found in report for seed {seed_id}; skipping seed entirely.")
        skipped_missing.append(seed_id)
        continue
    row = df[df["K"] == TARGET_K].iloc[0]

    # ── Full-dataset BIC lookups for this seed ──
    sb_best_bic = bic_df[bic_df["model"] == "SB"]["BIC"].min()
    mc1_bic = get_bic(bic_df, "MC1", alpha=ALPHA)
    mc2_bic = get_bic(bic_df, "MC2", alpha=ALPHA)
    hmm_target_bic = get_bic(bic_df, "HMM", K=TARGET_K)

    if any(v is None or pd.isna(v) for v in [sb_best_bic, mc1_bic, mc2_bic, hmm_target_bic]):
        print(f"Incomplete BIC rows (SB/MC1/MC2/HMM@K={TARGET_K}) for seed {seed_id}; skipping seed entirely.")
        skipped_missing.append(seed_id)
        continue

    bic_lookup = {"Null Model (SB)": sb_best_bic,
                 f"MC1 ($\\alpha={ALPHA}$)": mc1_bic,
                 f"MC2 ($\\alpha={ALPHA}$)": mc2_bic}

    for label, ll_col, _ in baseline_specs:
        folds = parse_fold_array(row[ll_col])
        records.append({"seed": seed_id, "model": label, "role": "baseline",
                        "ll": folds.mean(), "bic": bic_lookup[label]})

    joint_folds = parse_fold_array(row["CV_Test_LL_Joint"])
    records.append({"seed": seed_id, "model": f"HMM ($K={TARGET_K}$)", "role": "hmm_target",
                    "ll": joint_folds.mean(), "bic": hmm_target_bic})

    # ── Per-seed BIC-dominant K: largest K where full-dataset HMM BIC <= every baseline ──
    hmm_by_k = bic_df[bic_df["model"] == "HMM"].dropna(subset=["K", "BIC"])
    dominant_Ks = [
        int(k_row["K"]) for _, k_row in hmm_by_k.iterrows()
        if k_row["BIC"] <= sb_best_bic and k_row["BIC"] <= mc1_bic and k_row["BIC"] <= mc2_bic
    ]

    if len(dominant_Ks) == 0:
        skipped_no_domination.append(seed_id)
        continue  # this seed contributes baselines/hmm_target but NOT hmm_best

    best_K = max(dominant_Ks)
    best_bic = get_bic(bic_df, "HMM", K=best_K)

    if best_K not in df["K"].values:
        print(f"Seed {seed_id}: BIC-best K={best_K} has no matching row in "
              f"report_statistics.csv (no test-LL available); skipping HMM(K_best) for this seed.")
        skipped_no_domination.append(seed_id)
        continue

    best_row = df[df["K"] == best_K].iloc[0]
    best_folds = parse_fold_array(best_row["CV_Test_LL_Joint"])
    records.append({"seed": seed_id, "model": "HMM ($K_{\\mathrm{best}}$)", "role": "hmm_best",
                    "K": best_K, "ll": best_folds.mean(), "bic": best_bic})

per_seed_df = pd.DataFrame(records)
n_used_baselines = per_seed_df[per_seed_df["role"] == "baseline"]["seed"].nunique()
n_used_best = per_seed_df[per_seed_df["role"] == "hmm_best"]["seed"].nunique()

print(f"\n{len(report_paths)} report CSVs found, {len(bic_paths)} BIC CSVs found.")
if report_only:
    print(f"Seeds with report_statistics.csv but NO bic_statistics.csv (excluded): {report_only}")
if bic_only:
    print(f"Seeds with bic_statistics.csv but NO report_statistics.csv (excluded): {bic_only}")
print(f"{n_total_candidates} seeds had BOTH files present.")
if skipped_missing:
    print(f"Further skipped (unreadable / missing K={TARGET_K} / incomplete BIC rows): {skipped_missing}")
if skipped_no_domination:
    print(f"Skipped for HMM(K_best) only (no K dominates all baselines, or best K missing from report): {skipped_no_domination}")
print(f"Baselines / HMM(K={TARGET_K}) aggregated over n={n_used_baselines} seeds.")
print(f"HMM(K_best) aggregated over n={n_used_best} seeds.\n")

if n_used_baselines == 0:
    raise ValueError("No usable seeds remained after filtering — check REPORT_GLOB/BIC_GLOB paths and file integrity.")

# ---------------------------------------------------------------------
# 5. Aggregate: mean +/- SD across seeds
# ---------------------------------------------------------------------
agg = (per_seed_df.groupby(["model", "role"])
      .agg(mean_ll=("ll", "mean"), sd_ll=("ll", "std"),
           mean_bic=("bic", "mean"), sd_bic=("bic", "std"))
      .reset_index())

k_best_vals = per_seed_df.loc[per_seed_df["role"] == "hmm_best", "K"]
k_note = (f"$K={int(k_best_vals.iloc[0])}$" if k_best_vals.nunique() == 1
         else f"$K \\in [{int(k_best_vals.min())}, {int(k_best_vals.max())}]$")

# ---------------------------------------------------------------------
# 6. Identify the strongest baseline (highest mean LL across seeds); compute
#    Delta vs. it for EVERY row (same reference throughout)
# ---------------------------------------------------------------------
baseline_means = {label: per_seed_df[(per_seed_df["role"] == "baseline") & (per_seed_df["model"] == label)]["ll"].mean()
                  for label, _, _ in baseline_specs}
strongest_label = max(baseline_means, key=baseline_means.get)
strongest_by_seed = per_seed_df[(per_seed_df["role"] == "baseline") &
                                (per_seed_df["model"] == strongest_label)].set_index("seed")

def compute_delta_vs_strongest(model_label, role):
    if model_label == strongest_label:
        return 0.0, np.nan, np.nan
    row_by_seed = per_seed_df[(per_seed_df["role"] == role) & (per_seed_df["model"] == model_label)].set_index("seed")
    common = row_by_seed.index.intersection(strongest_by_seed.index)
    a_vals = row_by_seed.loc[common, "ll"].values
    b_vals = strongest_by_seed.loc[common, "ll"].values
    diffs = a_vals - b_vals
    p = paired_test(a_vals, b_vals, method=SIG_TEST)
    return diffs.mean(), p, len(common)

delta_info = {}
for label, _, _ in baseline_specs:
    d, p, n = compute_delta_vs_strongest(label, "baseline")
    delta_info[label] = (d, p, n)
d, p, n = compute_delta_vs_strongest(f"HMM ($K={TARGET_K}$)", "hmm_target")
delta_info[f"HMM ($K={TARGET_K}$)"] = (d, p, n)
d, p, n = compute_delta_vs_strongest("HMM ($K_{\\mathrm{best}}$)", "hmm_best")
delta_info["HMM ($K_{\\mathrm{best}}$)"] = (d, p, n)

# ---------------------------------------------------------------------
# 7. Determine best (bolded) values
# ---------------------------------------------------------------------
best_ll_row = agg.loc[agg["mean_ll"].idxmax()]
best_bic_row = agg.loc[agg["mean_bic"].idxmin()]
best_ll_model, best_ll_role = best_ll_row["model"], best_ll_row["role"]
best_bic_model, best_bic_role = best_bic_row["model"], best_bic_row["role"]

# ---------------------------------------------------------------------
# 8. Build LaTeX
# ---------------------------------------------------------------------
def ll_cell(r):
    is_best = (r["model"] == best_ll_model and r["role"] == best_ll_role)
    txt = f"{r['mean_ll']:.3f} \\pm {r['sd_ll']:.3f}"
    return f"$\\mathbf{{{txt}}}$" if is_best else f"${txt}$"

def bic_cell(r):
    is_best = (r["model"] == best_bic_model and r["role"] == best_bic_role)
    txt = f"{r['mean_bic']:.0f}"
    return f"\\textbf{{\\num{{{txt}}}}}" if is_best else f"\\num{{{txt}}}"

def delta_cell(label):
    if label == strongest_label:
        return "ref."
    mean_d, p, n = delta_info[label]
    sign = "+" if mean_d >= 0 else ""
    return f"{sign}{mean_d:.3f}{sig_stars(p)}"

agg_baselines = agg[agg["role"] == "baseline"].sort_values("mean_ll")
hmm_target_row = agg[agg["role"] == "hmm_target"].iloc[0]
hmm_best_row = agg[agg["role"] == "hmm_best"].iloc[0] if n_used_best > 0 else None

body_rows = []
for _, r in agg_baselines.iterrows():
    body_rows.append(f"{r['model']} & {ll_cell(r)} & {bic_cell(r)} & {delta_cell(r['model'])} \\\\")
body_rows.append(
    f"\\textbf{{HMM}} ($K={TARGET_K}$) & {ll_cell(hmm_target_row)} & {bic_cell(hmm_target_row)} & "
    f"{delta_cell(hmm_target_row['model'])} \\\\"
)
if hmm_best_row is not None:
    body_rows.append(
        f"HMM ({k_note})$^\\dagger$ & {ll_cell(hmm_best_row)} & {bic_cell(hmm_best_row)} & "
        f"{delta_cell(hmm_best_row['model'])} \\\\"
    )
body = "\n".join(body_rows)

any_sig = any(sig_stars(p) for _, p, _ in delta_info.values())

footnote_lines = [
    f"\\item[$\\dagger$] Per seed, computed from a single full-dataset fit "
    f"per model (no k-fold), the largest $K$ at which the HMM's BIC is "
    f"simultaneously lower than or equal to every baseline's BIC "
    f"({n_used_best}/{n_used_baselines} seeds satisfied this; the "
    f"remaining seed(s) are excluded from this row).",
]
if any_sig:
    footnote_lines.append(
        f"\\item[*/**/***] $p<0.05/0.01/0.001$, paired one-sided {SIG_TEST} "
        f"test across seed-level means ($H_1$: the row's model outperforms "
        f"{strongest_label})."
    )
footnote_lines.append(
    f"\\item[$\\Delta$] Difference in mean seed-level test log-likelihood "
    f"relative to {strongest_label}, the strongest baseline (positive "
    f"favors the row's model). Test LL mean $\\pm$ 1 s.d. per row describes "
    f"each model's own seed-to-seed variability and is not a basis for "
    f"significance by itself; $\\Delta$, computed on seed-matched paired "
    f"differences, is. BIC is a point estimate from a single full-dataset "
    f"fit per seed (mean $\\pm$ 1 s.d. across seeds shown descriptively) "
    f"and is not subject to this significance test."
)
footnotes = "\n".join(footnote_lines)

latex_code = f"""\\begin{{table}}[htbp]
\\centering
\\begin{{threeparttable}}
\\caption{{Model comparison for {TEAM_LABEL} at expected $K$ ($K={TARGET_K}$),
and at each seed's largest full-dataset-BIC-dominant $K$ ({k_note}),
aggregated across seeds with both cross-validation and full-dataset BIC
results available ($n={n_used_baselines}$). For each model, test-set
log-likelihood is averaged within a seed across cross-validation folds and
BIC is computed from a single fit to that seed's full dataset; the mean
$\\pm$ 1 s.d. across seeds of these per-seed values is reported, alongside
the significance of the log-likelihood gap relative to {strongest_label},
the strongest baseline.}}
\\label{{tab:model_comparison_multiseed_k{TARGET_K}}}
\\setlength{{\\tabcolsep}}{{5pt}}
\\begin{{tabular}}{{l c c c}}
\\toprule
\\textbf{{Model}} & \\textbf{{Test LL}} & \\textbf{{BIC}} & {{$\\Delta$}} \\\\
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

print("----- COPY THE LATEX CODE BELOW -----\n")
print(latex_code)