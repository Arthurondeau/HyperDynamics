import pandas as pd
import numpy as np
from pathlib import Path

csv_path = Path("/Users/arthurrondeau/Documents/Academic/Workspace/PhD Research/Hyper-Dynamics/results/TASK_2_Hyperedge_Prediction/US_Cables_Clean_City/edge_prediction_summary_4.csv")
save_dir = csv_path.resolve().parent
stem = csv_path.stem

tex_out = save_dir / f"{stem}_overall_ratio_by_sizebin_table_folds.tex"
agg_out = save_dir / f"{stem}_overall_ratio_by_sizebin_stats_folds.csv"

df = pd.read_csv(csv_path)


df.columns = df.columns.str.strip()

# After df.columns = df.columns.str.strip()
[c for c in df.columns if c.lower().startswith("size_bin")]
for c in [c for c in df.columns if c.lower().startswith("size_bin")]:
    print(c, df[c].astype(str).str.strip().unique()[:10])

for col in ["model", "method", "size_bin"]:
    if col in df.columns: df[col] = df[col].astype(str).str.strip()

# Ensure needed numeric cols
for col in ["overall_correct", "overall_theoretical_max"]:
    df[col] = pd.to_numeric(df[col], errors="coerce")
assert "fold" in df.columns, "CSV must include a 'fold' column."

# Keep bins from your figure and relabel for display
valid_bins = ["3–6", "7–10", "11–∞"]
print('df["size_bin"]',df["size_bin"])
df = df[df["size_bin"].isin(valid_bins)].copy()
print('df after filter',df)
df["size_bin_label"] = df["size_bin"].replace({"11–∞": "11–71"})

# 1) Per-fold aggregation -> fold_ratio
fold_level = (
    df.groupby(["size_bin","model","fold"], as_index=False)[["overall_correct","overall_theoretical_max"]]
      .sum(min_count=1)
)
print('fold_level',fold_level)
fold_level["fold_ratio"] = np.where(
    fold_level["overall_theoretical_max"] > 0,
    fold_level["overall_correct"] / fold_level["overall_theoretical_max"],
    np.nan
)

# 2) Across-fold stats: mean ± std of fold_ratio
agg = (
    fold_level.groupby(["size_bin","model"])["fold_ratio"]
      .agg(mean="mean", std="std", count="count")
      .reset_index()
)

# Order and format
bin_order   = [b for b in ["3–6","7–10","11–∞"] if b in agg["size_bin"].unique()]
model_order = ["EDVW_clique","EDVW_hyper","hyperwalk","random"]
agg["size_bin"] = pd.Categorical(agg["size_bin"], categories=bin_order, ordered=True)
agg["model"] = pd.Categorical(agg["model"], categories=model_order, ordered=True)
agg = agg.sort_values(["size_bin","model"])
agg.to_csv(agg_out, index=False, float_format="%.6f")

def fmt(mu, sd, dec=4):
    if pd.isna(mu): return "--"
    if pd.isna(sd): return f"{mu:.{dec}f}"
    return f"{mu:.{dec}f} $\\pm$ {sd:.{dec}f}"

pm = agg.pivot(index="size_bin", columns="model", values="mean")
ps = agg.pivot(index="size_bin", columns="model", values="std").reindex_like(pm)
formatted = pm.copy()
for r in pm.index:
    for c in pm.columns:
        formatted.loc[r, c] = fmt(pm.loc[r, c], ps.loc[r, c])
formatted = formatted.reindex(columns=model_order, fill_value="--")

caption = "Email–EU dataset performances by size bin for novel hyperedges (mean $\\pm$ std of per-fold ratios)."
label   = "tab:TASK2-email-eu-novel-ratio"

lines = [
"\\begin{table}[!ht]",
"    \\centering",
f"    \\caption{{{caption}}}",
f"    \\label{{{label}}}",
"    \\begin{tabular}{lcccc}",
"        \\toprule",
"        Size bin & EDVW\\_clique & EDVW\\_hyper & hyperwalk & random \\\\",
"        \\midrule",
]
for b in bin_order:
    line = "        " + b + " & " + " & ".join(formatted.loc[b, col] for col in model_order) + " \\\\"
    lines.append(line)
lines += ["        \\bottomrule","    \\end{tabular}","\\end{table}"]
Path(tex_out).write_text("\n".join(lines), encoding="utf-8")
print("Saved:", tex_out, "|", agg_out)
