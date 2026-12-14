"""
Build a Nature Communications-style LaTeX table comparing the HMM against
the SB (null model) baseline at a FIXED K=15, across multiple hyperparameter
configs (e.g. overlap values), collapsed into a single table -- one row per
hyperparameter value.

Delta is the one-sided Nadeau-Bengio corrected paired gap between HMM and
SB, computed directly from the per-fold arrays (CV_Test_LL_*) for each
config -- same methodology used in the earlier single-config tables, just
looped across configs instead of looped across seeds.

Reuses collect_config_results() to gather each config's report_statistics.csv
and label it with its hyperparameter value.
"""

import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

# ---------------------------------------------------------------------
# 1. Configuration
# ---------------------------------------------------------------------
EXPERIMENTS_ROOT = "/home/rondeaua/PhD_AR/STAGE_1/HyperDynamics/experiments/HMM"
CONFIG_IDS       = [36, 38, 39, 40, 41, 42]
PARAM_NAME       = "Hyperedge Overlap"
PARAM_VALUES     = [1, 0, 2, 5, 4, 3]
SEED             = 66
TARGET_K         = 15
DIR_TEMPLATE     = ("synthetic_heterogeneous_watts_strogatz_hypergraph_"
                    "config{cfg}_test_HMM")

# ---------------------------------------------------------------------
# 2. Reuse collect_config_results (as already defined in your codebase)
# ---------------------------------------------------------------------
def collect_config_results(
    experiments_root, config_ids, param_name, param_values, seed,
    dir_template=DIR_TEMPLATE,
):
    if len(config_ids) != len(param_values):
        raise ValueError(
            f"config_ids ({len(config_ids)}) and param_values "
            f"({len(param_values)}) must have the same length"
        )
    root = Path(experiments_root)
    rows = []
    for cfg, val in zip(config_ids, param_values):
        csv_path = (root / dir_template.format(cfg=cfg)
                    / "NMC" / str(seed) / "report_statistics.csv")
        if not csv_path.exists():
            print(f"  [skip] missing: {csv_path}")
            continue
        df = pd.read_csv(csv_path)
        df["config_id"] = cfg
        df[param_name]  = val
        df["_path"]     = str(csv_path)
        rows.append(df)
    if not rows:
        raise FileNotFoundError(f"None of the requested configs were found under {root}")
    out = pd.concat(rows, ignore_index=True)
    return out.sort_values([param_name, "K"]).reset_index(drop=True)


# ---------------------------------------------------------------------
# 3. Fold-array parsing + one-sided Nadeau-Bengio paired t-test
# ---------------------------------------------------------------------
def parse_fold_array(cell):
    if pd.isna(cell):
        return None
    s = str(cell).strip().strip("[]")
    vals = re.split(r"[\s,]+", s.strip())
    return np.array([float(v) for v in vals if v not in ("", "nan")])


def nb_test_one_sided(a_folds, b_folds, n_train, n_test):
    """H1: mean(a - b) > 0."""
    d = a_folds - b_folds
    k = len(d)
    mean_d = d.mean()
    var_d = d.var(ddof=1)
    denom = (1.0 / k + n_test / n_train) * var_d
    if denom <= 0 or np.isnan(denom):
        return mean_d, np.nan, np.nan
    t = mean_d / np.sqrt(denom)
    p = stats.t.sf(t, df=k - 1)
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
# 4. Load and collapse to K=15 rows across all configs
# ---------------------------------------------------------------------
df_all = collect_config_results(
    experiments_root=EXPERIMENTS_ROOT, config_ids=CONFIG_IDS,
    param_name=PARAM_NAME, param_values=PARAM_VALUES, seed=SEED,
)

df_k = df_all[df_all["K"] == TARGET_K].sort_values(PARAM_NAME).reset_index(drop=True)
if df_k.empty:
    raise ValueError(f"No rows found at K={TARGET_K} across the requested configs.")

# ---------------------------------------------------------------------
# 5. Per-config: HMM vs. SB (fixed baseline, same across all rows)
# ---------------------------------------------------------------------
records = []
for _, row in df_k.iterrows():
    print('row',row)
    n_train = float(row["n_train_mean"])
    n_test  = float(row["n_test_mean"])
    joint_folds = parse_fold_array(row["CV_Test_LL_Joint"])
    n_folds = len(joint_folds)

    sb_folds = parse_fold_array(row["CV_Test_LL_Baseline"])
    sb_ll, sb_sd = sb_folds.mean(), sb_folds.std(ddof=1)
    sb_bic = float(row["Mean_BIC_SB"])

    delta, _, p = nb_test_one_sided(joint_folds, sb_folds, n_train, n_test)

    records.append({
        "param_val": row[PARAM_NAME],
        "hmm_ll": joint_folds.mean(), "hmm_sd": joint_folds.std(ddof=1),
        "hmm_bic": float(row["Mean_BIC_HMM"]),
        "sb_ll": sb_ll, "sb_sd": sb_sd, "sb_bic": sb_bic,
        "delta": delta, "p": p, "n_folds": n_folds,
    })

# ---------------------------------------------------------------------
# 6. Build LaTeX
# ---------------------------------------------------------------------
def fmt_ll(mean_ll, sd_ll, is_best=False):
    txt = f"{mean_ll:.3f} \\pm {sd_ll:.3f}"
    return f"$\\mathbf{{{txt}}}$" if is_best else f"${txt}$"

def fmt_bic(bic, is_best=False):
    txt = f"{bic:.0f}"
    return f"\\textbf{{\\num{{{txt}}}}}" if is_best else f"\\num{{{txt}}}"

body_rows = []
for r in records:
    hmm_best_ll = r["hmm_ll"] > r["sb_ll"]
    hmm_best_bic = r["hmm_bic"] < r["sb_bic"]
    delta_str = f"{'+' if r['delta'] >= 0 else ''}{r['delta']:.3f}{sig_stars(r['p'])}"
    body_rows.append(
        f"{r['param_val']:g} & "
        f"{fmt_ll(r['hmm_ll'], r['hmm_sd'], is_best=hmm_best_ll)} & "
        f"{fmt_bic(r['hmm_bic'], is_best=hmm_best_bic)} & "
        f"{fmt_ll(r['sb_ll'], r['sb_sd'], is_best=not hmm_best_ll)} & "
        f"{fmt_bic(r['sb_bic'], is_best=not hmm_best_bic)} & "
        f"{delta_str} \\\\"
    )
body = "\n".join(body_rows)

any_sig = any(sig_stars(r["p"]) for r in records)
n_folds = records[0]["n_folds"]

footnote_lines = []
if any_sig:
    footnote_lines.append(
        "\\item[*/**/***] $p<0.05/0.01/0.001$ (one-sided Nadeau--Bengio "
        f"corrected paired $t$-test; $n={n_folds}$ folds)."
    )
footnote_lines.append(
    "\\item[$\\Delta$] Difference in mean test log-likelihood, HMM $-$ "
    "Null Model (SB) (positive favors the HMM). Bold indicates the better "
    "value in each LL/BIC pair per row."
)
footnotes = "\n".join(footnote_lines)

latex_code = f"""\\begin{{table}}[htbp]
\\centering
\\begin{{threeparttable}}
\\caption{{Model comparison at $K={TARGET_K}$ across {PARAM_NAME.lower()}
values. For each configuration, the HMM's test log-likelihood (mean
$\\pm$ 1 s.d. across $n={n_folds}$ cross-validation folds) and BIC are
compared against the Null Model (SB) baseline.}}
\\label{{tab:model_comparison_{PARAM_NAME.lower().replace(' ', '_')}_k{TARGET_K}}}
\\setlength{{\\tabcolsep}}{{6pt}}
\\begin{{tabular}}{{c c c c c c}}
\\toprule
\\textbf{{{PARAM_NAME}}} & \\textbf{{HMM LL}} & \\textbf{{HMM BIC}} &
\\textbf{{SB LL}} & \\textbf{{SB BIC}} & {{$\\Delta$}} \\\\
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

print(f"Built table across {len(records)} configs at K={TARGET_K}\n")
print("----- COPY THE LATEX CODE BELOW -----\n")
print(latex_code)