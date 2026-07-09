

import os
import re
import glob
from typing import Dict, List, Tuple

import hydra
from omegaconf import DictConfig, OmegaConf
import pandas as pd
import numpy as np
import statsmodels.api as sm
from scipy.stats import linregress


def _extract_k_from_filename(path: str) -> int:
    """
    Extracts the integer K from filenames like 'regression_summary_no_sum_k10.csv'.
    """
    m = re.search(r"_k(\d+)\.csv$", os.path.basename(path))
    if not m:
        raise ValueError(f"Could not parse k from filename: {path}")
    return int(m.group(1))


def _load_all_k_files(folder: str, pattern: str = "regression_summary_no_sum_k*.csv") -> pd.DataFrame:
    """
    Load all regression summary CSVs matching the pattern and return a tidy dataframe
    with columns: ['size_bin','model','a','c','k'].
    """
    paths = sorted(glob.glob(os.path.join(folder, pattern)), key=_extract_k_from_filename)
    if not paths:
        raise FileNotFoundError(f"No files found in '{folder}' matching '{pattern}'.")

    frames: List[pd.DataFrame] = []
    for p in paths:
        k = _extract_k_from_filename(p)
        df = pd.read_csv(p)
        # Minimal required columns
        for col in ["size_bin", "model", "a", "c"]:
            if col not in df.columns:
                raise ValueError(f"'{os.path.basename(p)}' missing required column '{col}'.")
        sub = df[["size_bin", "model", "a", "c"]].copy()
        sub["k"] = k
        frames.append(sub)

    all_df = pd.concat(frames, ignore_index=True)
    all_df.sort_values(["size_bin", "model", "k"], inplace=True)
    return all_df

def _linear_regress_by_group(df: pd.DataFrame, coef_col: str, ci_level: float = 0.95) -> pd.DataFrame:
    """
    For each (size_bin, model) group, fit y = beta0 + beta1 * k using statsmodels OLS.
    Returns slope/intercept, R2, p-values, stderr, n_points, k_min/k_max, and
    confidence intervals for both slope and intercept at the given confidence level.
    """
    rows = []
    alpha = 1.0 - ci_level

    for (size_bin, model), g in df.groupby(["size_bin", "model"], dropna=False):
        g = g.dropna(subset=[coef_col, "k"]).copy()
        if len(g) < 2:
            rows.append({
                "size_bin": size_bin,
                "model": model,
                "n_points": int(len(g)),
                "slope": np.nan,
                "intercept": np.nan,
                "R2": np.nan,
                "p_value_slope": np.nan,
                "p_value_intercept": np.nan,
                "stderr_slope": np.nan,
                "stderr_intercept": np.nan,
                "slope_CI_lower": np.nan,
                "slope_CI_upper": np.nan,
                "intercept_CI_lower": np.nan,
                "intercept_CI_upper": np.nan,
                "k_min": g["k"].min() if len(g) else np.nan,
                "k_max": g["k"].max() if len(g) else np.nan,
            })
            continue

        X = sm.add_constant(g["k"].astype(float).values)   # column order: const, k
        y = g[coef_col].astype(float).values
        model_sm = sm.OLS(y, X).fit()

        # params: [intercept, slope]
        intercept = float(model_sm.params[0])
        slope     = float(model_sm.params[1])
        R2        = float(model_sm.rsquared)

        p_intercept = float(model_sm.pvalues[0])
        p_slope     = float(model_sm.pvalues[1])

        se_intercept = float(model_sm.bse[0])
        se_slope     = float(model_sm.bse[1])

        # confidence intervals at ci_level
        # conf_int returns a 2-column array [[low0, high0], [low1, high1]]
        ci = model_sm.conf_int(alpha=alpha)
        int_lo, int_hi = float(ci[0, 0]), float(ci[0, 1])
        slo_lo, slo_hi = float(ci[1, 0]), float(ci[1, 1])

        rows.append({
            "size_bin": size_bin,
            "model": model,
            "n_points": int(len(g)),
            "slope": slope,
            "intercept": intercept,
            "R2": R2,
            "p_value_slope": p_slope,
            "p_value_intercept": p_intercept,
            "stderr_slope": se_slope,
            "stderr_intercept": se_intercept,
            "slope_CI_lower": slo_lo,
            "slope_CI_upper": slo_hi,
            "intercept_CI_lower": int_lo,
            "intercept_CI_upper": int_hi,
            "k_min": int(np.min(g["k"])),
            "k_max": int(np.max(g["k"])),
        })

    out = pd.DataFrame(rows).sort_values(["size_bin", "model"]).reset_index(drop=True)
    return out


@hydra.main(config_path="../../conf", config_name="defaults", version_base="1.1")
def main(cfg: DictConfig):
    """
    Linear trend analysis of coefficients a and c vs K across files
    ...
    """

    experiment_type = cfg.experiments.experiment_type
    if experiment_type not in cfg.experiments:
        raise ValueError(f"Experiment type '{experiment_type}' not found under cfg.experiments.")

    exp_conf   = cfg.experiments[experiment_type]
    output_dir = exp_conf.output_dir

    pattern    = exp_conf.get("summary_pattern", "regression_summary_no_sum_k*.csv")
    prefix     = exp_conf.get("trend_prefix", "trend_")
    ci_level   = float(exp_conf.get("ci_level", 0.95))   # <--- NEW

    all_df = _load_all_k_files(output_dir, pattern=pattern)

    # Run regressions for a and c (now with CIs)
    results_a = _linear_regress_by_group(all_df, "a", ci_level=ci_level)
    results_c = _linear_regress_by_group(all_df, "c", ci_level=ci_level)

    out_a = os.path.join(output_dir, f"{prefix}coefficient_a_vs_k.csv")
    out_c = os.path.join(output_dir, f"{prefix}coefficient_c_vs_k.csv")
    results_a.to_csv(out_a, index=False)
    results_c.to_csv(out_c, index=False)

    print("\n=== Config ===")
    print(OmegaConf.to_yaml(cfg))
    print(f"\nConfidence level: {ci_level:.2%}")
    print("\n=== Linear trend: a vs K ===")
    print(results_a.head(20).to_string(index=False))
    print("\n=== Linear trend: c vs K ===")
    print(results_c.head(20).to_string(index=False))
    print(f"\nSaved:\n - {out_a}\n - {out_c}")



if __name__ == "__main__":
    main()
