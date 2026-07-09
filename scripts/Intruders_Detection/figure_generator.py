#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Generate a LaTeX PGFPlots figure of a ~ k linear regressions with 95% CI bands,
for each size_bin and overlaying models (clique, hyper, hyperwalk).

Features:
- Reads files: regression_summary_no_sum_k#(.csv) in a given folder
- x-axis starts at 0, integer ticks
- For size bin "3–6", only show k <= 6
- OLS fit via statsmodels; CI bands are mean-prediction intervals
- Produces a single .tex figure with three minipage subplots (no groupplot)

Preamble needed:
    \usepackage{tikz}
    \usepackage{pgfplots}
    \pgfplotsset{compat=1.18}
    \usepgfplotslibrary{fillbetween}
"""

import os
import re
import glob
import argparse
import numpy as np
import pandas as pd
import statsmodels.api as sm


def extract_k(path: str) -> int | None:
    """
    Accepts ..._k10 or ..._k10.csv (case-insensitive), returns int 10 or None.
    """
    m = re.search(r"_k(\d+)(?:\s*\.(?i:csv))?\s*$", os.path.basename(path))
    return int(m.group(1)) if m else None


def load_stacked(folder: str) -> pd.DataFrame:
    """
    Load all k-files into a tidy DataFrame with columns: [k, size_bin, model, a].
    """
    paths = sorted(glob.glob(os.path.join(folder, "regression_summary_no_sum_k*")))
    paths_k = [p for p in paths if extract_k(p) is not None]
    paths_k = sorted(paths_k, key=lambda p: extract_k(p))

    rows = []
    for p in paths_k:
        k = extract_k(p)
        df = pd.read_csv(p)
        # Require these columns
        if not {"size_bin", "model", "a"}.issubset(df.columns):
            continue
        for _, r in df.iterrows():
            rows.append(
                {
                    "k": float(k),
                    "size_bin": str(r["size_bin"]),
                    "model": str(r["model"]),
                    "a": float(r["a"]),
                }
            )

    if not rows:
        raise RuntimeError(f"No compatible k-files found in: {folder}")

    d = pd.DataFrame(rows).sort_values(["size_bin", "model", "k"]).reset_index(drop=True)
    return d


def texify_size_bin(s: str) -> str:
    """
    LaTeX-safe size bin label.
    """
    return str(s).replace("–", "--").replace("∞", r"$\infty$")


def fit_line_with_mean_ci(subdf: pd.DataFrame, n_points: int = 200, ci_level: float = 0.95):
    """
    Fit y = b0 + b1*k and compute mean-prediction CI over a dense grid.
    Returns grid, yhat, lo, hi, fitted model.
    """
    X = sm.add_constant(subdf["k"].values.astype(float))
    y = subdf["a"].values.astype(float)
    model = sm.OLS(y, X).fit()

    kmin = float(subdf["k"].min())
    kmax = float(subdf["k"].max())
    # ensure the grid starts at 0 (explicit user request)
    grid = np.linspace(max(0.0, kmin), kmax, n_points)
    Xg = sm.add_constant(grid)
    pred = model.get_prediction(Xg)
    ci = pred.conf_int(alpha=1 - ci_level)  # mean-prediction CI
    yhat = pred.predicted_mean
    lo = ci[:, 0]
    hi = ci[:, 1]
    return grid, yhat, lo, hi, model


def build_tex(adata: pd.DataFrame, out_path: str):
    """
    Write the LaTeX figure to out_path.
    """
    models_order = ["clique", "hyper", "hyperwalk"]
    colors = {"clique": "blue!70", "hyper": "orange!90", "hyperwalk": "green!70"}
    size_bins = list(adata["size_bin"].unique())

    lines: list[str] = []
    lines.append(r"%% PGFPlots lines with CI: a vs k (xmin=0; cap 3--6 at k<=6)")
    lines.append(r"\begin{figure}[h!]")
    lines.append(r"  \centering")

    for sb in size_bins:
        sub_sb = adata[adata["size_bin"] == sb].copy()
        # Cap k at 6 for 3–6 bin (exact unicode en-dash retained)
        if sb == "3–6":
            sub_sb = sub_sb[sub_sb["k"] <= 6]
        if sub_sb.empty:
            continue

        xmin = 0.0
        xmax = int(max(sub_sb["k"].max(), 1.0))
        xticks = ",".join(str(i) for i in range(int(xmin), int(xmax) + 1))

        lines.append(r"  \begin{minipage}{0.32\textwidth}")
        lines.append(r"    \centering")
        lines.append(r"    \begin{tikzpicture}")
        lines.append(
            r"    \begin{axis}[width=\linewidth, height=0.8\linewidth, xmin=%g, xmax=%g," % (xmin, xmax)
        )
        lines.append(
            r"        xtick={%s}, xlabel={$k$}, ylabel={$a$}, title={%s},"
            % (xticks, texify_size_bin(sb))
        )
        lines.append(
            r"        ymajorgrids=true, grid style={dashed}, legend style={font=\small, at={(0.5,1.02)}, anchor=south}]"
        )

        for m in models_order:
            sub_m = sub_sb[sub_sb["model"] == m]
            if sub_m.empty:
                continue

            if len(sub_m) < 2:
                # If not enough points to regress, draw points only
                lines.append(
                    r"      \addplot+[only marks, mark=*, mark size=1.2pt, draw=%s, fill=%s] table[row sep=\\] {"
                    % (colors[m], colors[m])
                )
                for _, row in sub_m.iterrows():
                    lines.append(f"        {row['k']:.6f} {row['a']:.8g} \\\\")
                lines.append(r"      };")
                lines.append(r"      \addlegendentry{%s}" % m)
                continue

            grid, yhat, lo, hi, _ = fit_line_with_mean_ci(sub_m, n_points=200, ci_level=0.95)
            name_up = f"path{m}up"
            name_lo = f"path{m}lo"
            # Mean line
            lines.append(
                r"      \addplot[name path=%s, draw=%s, thick] table[row sep=\\] {"
                % (name_up, colors[m])
            )
            for x, y in zip(grid, yhat):
                lines.append(f"        {x:.6f} {y:.8g} \\\\")
            lines.append(r"      };")
            # Lower CI path
            lines.append(r"      \addplot[name path=%s, draw=none] table[row sep=\\] {" % (name_lo))
            for x, y in zip(grid, lo):
                lines.append(f"        {x:.6f} {y:.8g} \\\\")
            lines.append(r"      };")
            # Fill between (mean vs lower CI)
            lines.append(
                r"      \addplot[fill=%s, fill opacity=0.18] fill between[of=%s and %s];"
                % (colors[m], name_up, name_lo)
            )
            # Observed points
            lines.append(
                r"      \addplot+[only marks, mark=*, mark size=1.2pt, draw=%s, fill=%s] table[row sep=\\] {"
                % (colors[m], colors[m])
            )
            for _, row in sub_m.iterrows():
                lines.append(f"        {row['k']:.6f} {row['a']:.8g} \\\\")
            lines.append(r"      };")
            lines.append(r"      \addlegendentry{%s}" % m)

        lines.append(r"    \end{axis}")
        lines.append(r"    \end{tikzpicture}")
        lines.append(r"  \end{minipage}")

    lines.append(
        r"  \caption{Linear regression of coefficient $a$ on $k$ with 95\% confidence bands. $x$-axis starts at 0; for size bin 3--6, only $k\le 6$ is shown.}"
    )
    lines.append(r"\end{figure}")

    with open(out_path, "w") as f:
        f.write("\n".join(lines))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--folder", type=str, default=".", help="Folder with regression_summary_no_sum_k#(.csv) files")
    ap.add_argument("--output", type=str, default="a_vs_k_regression_with_ci_x0_cap6_k10safe.tex",
                    help="Output .tex filename")
    args = ap.parse_args()

    adata = load_stacked(args.folder)
    out_path = os.path.join(args.folder, args.output)
    build_tex(adata, out_path)
    print(f"Wrote LaTeX figure to: {out_path}")


if __name__ == "__main__":
    main()
