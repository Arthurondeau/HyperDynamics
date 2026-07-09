import hydra
from omegaconf import DictConfig
from src.hypergraph_generation import generate_hypergraph
import xgi
from scripts.Intruders_Detection.Intruders_Detection_Pipeline import Run_Intruders_Detection
import pandas as pd
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import statsmodels.api as sm
from statsmodels.sandbox.regression.predstd import wls_prediction_std
from scipy.optimize import curve_fit
from scipy.stats import t

@hydra.main(config_path="../../conf", config_name="defaults", version_base="1.1")
def main(cfg: DictConfig):
    """Performs the linear regression analysis of gap scores in intruder detection experiments.

    Args:
        cfg (DictConfig): Config Dictionary containing all parameters.

    Raises:
        ValueError: _description_
    """

    # 2. Run random walk hyperedge prediction evaluation
        # Sets parameters
    experiment_type = cfg.experiments.experiment_type
    dataset_name = cfg.networks.dataset_name
    if experiment_type == 'Intruders_Detection':
        
        # Import the score gap data
        output_dir = cfg.experiments[experiment_type].output_dir
        scores_gap_path = f"{output_dir}scores_gaps_summary_no_sum_k10.csv"
        scores_gap = pd.read_csv(scores_gap_path)

        # Prepare the data for regression
        # Filter the data for gap scores higher than 10^-16
        scores_gap = scores_gap[scores_gap['Gap'] > 1e-16]

        # Apply natural logarithm to the gap scores (if still useful for diagnostics)
        scores_gap['Ln(Gap)'] = np.log(scores_gap['Gap'])

        # Perform exponential regression for each size_bin and model
        results = {}
        regression_summary = []

        def exponential_model(x, a, b, c):
            return a * np.exp(b * x) + c

        for (size_bin, model), group in scores_gap.groupby(['size_bin', 'model']):
            x_data = group['step'].values
            y_data = group['Gap'].values  # Fit directly on Gap (not log)

            # Fit exponential model
            try:
                popt, pcov = curve_fit(exponential_model, x_data, y_data, p0=(1, -0.1, 0))
            except RuntimeError:
                print(f"Fit failed for size_bin={size_bin}, model={model}")
                continue

            # Extract fitted parameters and standard errors
            perr = np.sqrt(np.diag(pcov))

            # Degrees of freedom
            dof = max(0, len(x_data) - len(popt))

            # t-value for 95% CI
            tval = t.ppf(1.0 - 0.025, dof)

            # Confidence intervals
            ci = []
            for param, se in zip(popt, perr):
                ci.append((param - tval * se, param + tval * se))

            print(f"\nExponential Regression for size_bin={size_bin}, model={model}")
            for name, param, bounds in zip(["a", "b", "c"], popt, ci):
                print(f"{name} = {param:.4f}, 95% CI = ({bounds[0]:.4f}, {bounds[1]:.4f})")

            # Store results
            results[(size_bin, model)] = {
                'params': dict(zip(["a", "b", "c"], popt)),
                'CI_lower': dict(zip(["a", "b", "c"], [ci[i][0] for i in range(len(ci))])),
                'CI_upper': dict(zip(["a", "b", "c"], [ci[i][1] for i in range(len(ci))])),
                'stderr': dict(zip(["a", "b", "c"], perr)),
                'nobs': len(x_data),
                'dof': dof
            }
            regression_summary.append({
                'size_bin': size_bin,
                'model': model,
                'a': popt[0], 'a_CI_lower': ci[0][0], 'a_CI_upper': ci[0][1],
                'b': popt[1], 'b_CI_lower': ci[1][0], 'b_CI_upper': ci[1][1],
                'c': popt[2], 'c_CI_lower': ci[2][0], 'c_CI_upper': ci[2][1],
                'nobs': len(x_data), 'dof': dof
            })

        # Save regression summary to CSV
        regression_summary_df = pd.DataFrame(regression_summary)
        regression_summary_path = f"{output_dir}/regression_summary_no_sum.csv"
        regression_summary_df.to_csv(regression_summary_path, index=False)
        print(f"\nRegression summary saved to {regression_summary_path}")

    else:
        raise ValueError(f"Experiment type '{experiment_type}' is not recognized or not implemented.")
    """
    if experiment_type == 'Intruders_Detection':
    
        # Import the score gap data
        output_dir = cfg.experiments[experiment_type].output_dir
        scores_gap_path = f"{output_dir}/scores_gaps_summary_1.csv"
        scores_gap = pd.read_csv(scores_gap_path)

        # Prepare the data for regression
        # Filter the data for gap scores higher than 10^-16
        scores_gap = scores_gap[scores_gap['Gap'] > 1e-16]

        # Apply natural logarithm to the gap scores
        scores_gap['Ln(Gap)'] = np.log(scores_gap['Gap'])

        # Perform linear regression for each size_bin and model
        results = {}
        for (size_bin, model), group in scores_gap.groupby(['size_bin', 'model']):
            X = sm.add_constant(group['step'])  # Add a constant for the intercept
            Y = group['Ln(Gap)']
            
            reg_model = sm.OLS(y, X).fit()
            results[(size_bin, model)] = reg_model

            # Print summary for each size_bin and model
            print(f"Linear Regression for size_bin={size_bin}, model={model}")
            print(reg_model.summary())
            # Confidence intervals for the model parameters
            
            # Model
            def exponential_model(x, a, b, c):
                return a * np.exp(b * x) + c

            # Fake data
            np.random.seed(42)
            x_data = np.linspace(0, 4, 50)
            y_data = 2.5 * np.exp(1.3 * x_data) + 0.5 + np.random.normal(scale=5, size=len(x_data))

            # Fit
            popt, pcov = curve_fit(exponential_model, X, Y, p0=(2, -1, 0))

            # Extract standard errors of parameters
            perr = np.sqrt(np.diag(pcov))

            # Degrees of freedom
            dof = max(0, len(x_data) - len(popt))

            # t-value for 95% CI
            tval = t.ppf(1.0 - 0.025, dof)

            # Confidence intervals
            ci = []
            for param, se in zip(popt, perr):
                ci.append((param - tval*se, param + tval*se))

            print("Fitted parameters and 95% CI:")
            for name, param, bounds in zip(["a", "b", "c"], popt, ci):
                print(f"{name} = {param:.4f}, 95% CI = ({bounds[0]:.4f}, {bounds[1]:.4f})")
        # Save the regression results to a csv file
        regression_summary = []
        for (size_bin, model), reg_model in results.items():
            summary_dict = {
                'size_bin': size_bin,
                'model': model,
                'params': reg_model.params.to_dict(),
                'CI_lower': reg_model.conf_int().loc[:, 0].to_dict(),
                'CI_upper': reg_model.conf_int().loc[:, 1].to_dict(),
                'pvalues': reg_model.pvalues.to_dict(),
                'rsquared': reg_model.rsquared,
                'rsquared_adj': reg_model.rsquared_adj,
                'nobs': int(reg_model.nobs)
            }
            regression_summary.append(summary_dict)
        regression_summary_df = pd.DataFrame(regression_summary)
        regression_summary_path = f"{output_dir}/regression_summary_2.csv"
        regression_summary_df.to_csv(regression_summary_path, index=False)
        print(f"Regression summary saved to {regression_summary_path}")
    else:
        raise ValueError(f"Experiment type '{experiment_type}' is not recognized or not implemented.")
    """


if __name__ == "__main__":
    main()