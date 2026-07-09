import pandas as pd
from pathlib import Path

def _latex_escape(text: str) -> str:
    # Minimal escaping for method names like EDVW_clique -> EDVW\_clique
    return text.replace("_", r"\_")

def best_auc_table_exact_format(
    csv_path,
    *,
    # Set these to None to skip filtering, or keep them to filter
    neg_method="k_replace_method",        # e.g., "k_replace_method" or None
    neg_param=2,                            # e.g., 2 (for K=2) or None
    auc_col="AUC_mean",
    size_bin_order=("3–6", "7–10", "11–∞"),
    model_order=("EDVW_clique", "EDVW_hyper", "hyperwalk"),
    # Display mapping for LaTeX (to render infinity nicely)
    bin_display_map=None,
    # Exact caption/label format as requested
    table_caption=(
        r"Best AUC per method and size bin, reported as mean $\pm$ std of the per-fold maxima. "
        r"The AUC is the mean over folds of the per-fold max AUC. "
        r"For all size bins and folds, the number of AUC samples is $n=1000$."
    ),
    table_label="tab:best-AUC-senate-bills-TASK1",
    out_tex_filename=None,  # if None -> <csvstem>_best_auc_TASK1.tex in same dir as CSV
):
    csv_path = Path(csv_path)
    df = pd.read_csv(csv_path)

    # Safety check
    required = {"size_bin", "fold", "model", auc_col}
    # Optional columns used when filtering:
    if neg_method is not None or neg_param is not None:
        required |= {"negative_sampling_method", "params_negative_sampling"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"CSV missing required columns: {missing}")

    # Optional filtering
    sub = df
    if neg_method is not None:
        sub = sub[sub["negative_sampling_method"] == neg_method]
    if neg_param is not None:
        sub = sub[sub["params_negative_sampling"] == neg_param]
    if sub.empty:
        raise ValueError("No rows match the provided filters. Adjust neg_method/neg_param or disable filtering.")

    # For each (size_bin, model, fold), pick the row with the maximum AUC
    idx = sub.groupby(["size_bin", "model", "fold"])[auc_col].idxmax()
    best_per_fold = sub.loc[idx].copy()
    # Aggregate across folds: mean and std of per-fold maxima
    agg = (
        best_per_fold.groupby(["size_bin", "model"], as_index=False)[auc_col]
        .agg(["mean", "std"])
        .reset_index()
    )

    # Order bins and methods
    agg["size_bin"] = pd.Categorical(agg["size_bin"], categories=list(size_bin_order), ordered=True)
    agg["model"] = pd.Categorical(agg["model"], categories=list(model_order), ordered=True)
    agg = agg.sort_values(["size_bin", "model"]).reset_index(drop=True)

    # Flag the best (highest mean) per size bin
    agg["is_best"] = agg.groupby("size_bin")["mean"].transform(lambda s: s == s.max())

    # Pretty display mapping for infinity
    if bin_display_map is None:
        bin_display_map = {"11–∞": r"11–\(\infty\)", "3–6": "3–6", "7–10": "7–10"}

    # Build LaTeX in the exact structure
    def fmt(x): return f"{x:.4f}"
    lines = []
    lines.append(r"\begin{table}[!ht]")
    lines.append(r"    \centering")
    lines.append(f"    \\caption{{{table_caption}}}")
    lines.append(f"    \\label{{{table_label}}}")
    lines.append(r"    \begin{tabular}{l l c}")
    lines.append(r"      \toprule")
    lines.append(r"      Hyperedge & Method & Mean $\pm$ Std \\")
    lines.append(r"      \midrule")

    for i, sb in enumerate(size_bin_order):
        block = agg[agg["size_bin"] == sb]
        if block.empty:
            continue
        for _, row in block.iterrows():
            display_bin = bin_display_map.get(sb, sb)
            method_text = _latex_escape(str(row["model"]))
            if row["is_best"]:
                method_text = rf"\textbf{{{method_text}}}"
                mean_std_str = rf"\textbf{{{fmt(row['mean'])}}} $\pm$ \textbf{{{fmt(row['std'])}}}"
            else:
                mean_std_str = rf"{fmt(row['mean'])} $\pm$ {fmt(row['std'])}"
            lines.append(f"      {display_bin} & {method_text} & {mean_std_str} \\\\")
        if i < len(size_bin_order) - 1:
            lines.append(r"      \midrule")
            lines.append(r"      \addlinespace[0.5ex]")

    lines.append(r"      \bottomrule")
    lines.append(r"    \end{tabular}")
    lines.append(r"  \end{table}")

    latex_table = "\n".join(lines)

    # Save next to the CSV
    if out_tex_filename is None:
        out_tex_filename = f"{csv_path.stem}_best_auc_TASK1.tex"
    out_path = csv_path.parent / out_tex_filename
    out_path.write_text(latex_table, encoding="utf-8")

    return agg[["size_bin","model","mean","std","is_best"]].copy(), latex_table, out_path

# ==== Example usage ====
# 1) With the K-Replace (K=2) filter (like your previous runs):
summary_df, latex_code, tex_path = best_auc_table_exact_format(
    "/Users/arthurrondeau/Documents/Academic/Workspace/PhD Research/Hyper-Dynamics/results/TASK_1_Fake_Detection/US_Cables_Clean_Country/degree/edge_prediction_summary_d2.csv",
    neg_method="degree_method",
    neg_param=2,
    table_label="tab:best-AUC-email-enron-TASK1-degree-d2",  # customize if you like
)

# 2) If you want NO filtering, set both to None:
# summary_df, latex_code, tex_path = best_auc_table_exact_format(
#     "/path/to/edge_prediction_summary.csv",
#     neg_method=None,
#     neg_param=None,
# )
# print(tex_path)
# print(latex_code)
