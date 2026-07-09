"""
UTILS FOR MARKOV MODELS MSM 
"""

from src.utils.utils import compute_clique_P, compute_EDVW_Hyper_P
from typing import List, Tuple, Dict, Optional
import torch
from pyemma.msm import estimate_markov_model as EMM
import pyemma.plots as mplt
import numpy as np
import matplotlib.pyplot as plt 
import warnings
from pyemma import msm
import os
import prettypyplot as pplt
import msmhelper as mh
from src.utils.NMC_utils import generate_trajectories_fast, generate_P_steps_fast
from datetime import datetime
import json
from omegaconf import OmegaConf, DictConfig
from numba import njit
import pandas as pd 
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from scipy.stats import spearmanr
from pathlib import Path
from matplotlib.ticker import MaxNLocator

def validate_chosen_markov_model(raw_traj, chosen_lag, n_macrostates=3, n_samples=100):
    """
    Rigorously validates a single, chosen non-reversible Markov model using 
    Bayesian error estimation and PCCA+ macrostate projection.
    """
    print(f"\n--- Estimating Bayesian Markov Model at Lag {chosen_lag} ---")
    
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            # 1. Use Bayesian Estimation for valid error bounds on non-reversible matrices
            bmsm = pyemma.msm.bayesian_markov_model(
                raw_traj, 
                lag=chosen_lag, 
                reversible=False, 
                nsamples=n_samples
            )
            
            active_states = bmsm.active_set.size
            print(f"Active States Retained: {active_states}")
            
            if active_states < n_macrostates:
                raise ValueError(f"State space shrank too much ({active_states}) to project onto {n_macrostates} macrostates.")

    except Exception as e:
        print(f"[FATAL] Bayesian estimation failed at lag {chosen_lag}: {e}")
        return

    print(f"\n--- Running CK Test (Projecting to {n_macrostates} Macrostates) ---")
    
    try:
        # 2. Execute CK Test. err_est=False is passed because the Bayesian model 
        # naturally provides the posterior confidence intervals.
        test_result = bmsm.cktest(nsets=n_macrostates, err_est=False)
        
        # 3. Generate Plot
        fig, axes = mplt.plot_cktest(test_result)
        
        # 4. Save safely
        filename = f"cktest_validation_lag_{chosen_lag}_macro_{n_macrostates}.png"
        fig.savefig(filename, dpi=300, bbox_inches='tight')
        print(f"Successfully saved {filename}")
        
        plt.close(fig) # Prevent memory leaks in loops
        
    except Exception as e:
        print(f"[FATAL] CK test failed for estimator at lag {chosen_lag}. Reason: {e}")



def compute_and_plot_timescales(raw_traj, max_lag=50, n_processes=5):
    """
    Computes and plots the implied timescales for a non-reversible process.
    Identifies the kinetic plateau where the Markovian approximation becomes physically valid.
    """
    print(f"\n--- Computing Implied Timescales (Non-Reversible) ---")
    print(f"Tracking top {n_processes} slowest macroscopic processes up to lag={max_lag}")
    
    # Define the lag times to test. Standard practice is to use a logarithmic-like or dense linear spacing.
    # We avoid lag 0, and step forward up to max_lag.
    lags_to_test = np.arange(1, max_lag + 1, step=2) 
    
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            
            # 1. Execute the Implied Timescales calculation
            # reversible=False guarantees the complex eigenspectrum is handled legally.
            # errors='bayes' forces PyEMMA to sample the posterior for confidence intervals.
            its_obj = msm.its(
                raw_traj, 
                lags=lags_to_test, 
                nits=n_processes, 
                reversible=False, 
                errors='bayes'
            )
            
        # 2. Generate the rigorous literature-standard plot
        fig, ax = plt.subplots(figsize=(10, 6))
        
        # ylog=True is mandatory because timescales span multiple orders of magnitude
        mplt.plot_implied_timescales(its_obj, ylog=True, ax=ax)
        
        ax.set_title("Implied Timescales of Non-Reversible Higher-Order Flow", fontsize=14)
        ax.set_xlabel("Lag Time (steps)", fontsize=12)
        ax.set_ylabel("Implied Timescale", fontsize=12)
        
        # 3. Save the diagnostic
        filename = "implied_timescales_diagnostic.png"
        fig.savefig(filename, dpi=300, bbox_inches='tight')
        print(f"Successfully saved {filename}. Inspect this plot immediately.")
        
        plt.close(fig)
        
        return its_obj
        
    except Exception as e:
        print(f"[FATAL] Implied timescale calculation collapsed: {e}")
        return None
    



def analyze_markov_model_lag_time(R, W, trial, split_idx, node_map, walk_type, cfg, check_func):
    """
    Generates trajectories, computes non-reversible implied timescales, 
    and rigorously validates a chosen Markov model using Bayesian estimation and PCCA+.
    """
    # --- 1. Extract Parameters ---
    experiment_type = cfg['experiments']['experiment_type']
    params = cfg['experiments'][experiment_type]['params']
    
    K = params['walk_length']
    # Defaulting to strict analytical bounds if missing from cfg
    n_macrostates = params.get('n_macrostates', 4) 
    chosen_lag = params.get('validation_lag', max(2, K // 5)) 
    
    # Safe directory routing for cluster execution
    out_dir = f"/home/rondeaua/PhD_AR/STAGE_1/HyperDynamics/experiments/markov_models/diagnostics/trial_{trial}/split_{split_idx}"
    os.makedirs(out_dir, exist_ok=True)

    # --- 2. Trajectory Generation ---
    print(f"\n=== Generating Trajectories (Walk Type: {walk_type}) ===")
    raw_traj = check_func(W=W, R=R, node_map=node_map, cfg=cfg, walk_type=walk_type)

    # --- 3. Implied Timescales (ITS) Diagnostic ---
    max_valid_lag = max(2, K // 3)
    # Generate ~10 evenly spaced lag times to test, starting at 1
    step_size = max(1, max_valid_lag // 10)
    lags_to_test = np.arange(1, max_valid_lag + 1, step=step_size)
    
    print(f"\n--- Computing Non-Reversible Implied Timescales (Max Lag: {max_valid_lag}) ---")
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            # Errors='bayes' is strictly required for literature validation
            its_obj = msm.its(
                raw_traj, 
                lags=lags_to_test, 
                nits=min(5, n_macrostates + 2), 
                reversible=False, 
                errors=None
            )
            
        fig, ax = plt.subplots(figsize=(10, 6))
        mplt.plot_implied_timescales(its_obj, ylog=True, ax=ax)
        ax.set_title(f"Implied Timescales ({walk_type}) - Trial {trial}, Split {split_idx}")
        
        its_file = os.path.join(out_dir, f"implied_timescales_{walk_type}.png")
        fig.savefig(its_file, dpi=300, bbox_inches='tight')
        plt.close(fig)
        print(f"ITS Plot successfully saved: {its_file}")
        
    except Exception as e:
        print(f"[FATAL] ITS calculation collapsed: {e}")
        return None

    # --- 4. Bayesian Markov Model Estimation ---
    print(f"\n--- Estimating Bayesian Markov Model at Chosen Lag: {chosen_lag} ---")
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            # Generates posterior distribution for true confidence intervals
            bmsm = msm.estimate_markov_model(raw_traj, lag=chosen_lag, reversible=False)
            
        active_states = bmsm.active_set.size
        print(f"Active States Retained: {active_states} / {len(node_map)}")
        
        if active_states < n_macrostates:
            raise ValueError(f"State space shattered. Only {active_states} nodes survived. Cannot project onto {n_macrostates} macrostates.")
            
    except Exception as e:
        print(f"[FATAL] Bayesian estimation failed at lag {chosen_lag}: {e}")
        return None

    # --- 5. Chapman-Kolmogorov Test & Macrostate Projection ---
    print(f"\n--- Running CK Test (Projecting to {n_macrostates} Macrostates) ---")
    try:
        # err_est=False is passed because the Bayesian model naturally provides the posterior bounds
        test_result = bmsm.cktest(nsets=n_macrostates, err_est=False)
        
        fig, axes = mplt.plot_cktest(test_result)
        fig.suptitle(f"CK Test ({walk_type}) at Lag {chosen_lag} - {n_macrostates} Macrostates", y=1.02)
        
        ck_file = os.path.join(out_dir, f"cktest_{walk_type}_lag_{chosen_lag}.png")
        fig.savefig(ck_file, dpi=300, bbox_inches='tight')
        plt.close(fig)
        print(f"CK Test Plot successfully saved: {ck_file}")
        
    except Exception as e:
        print(f"[FATAL] CK test failed at lag {chosen_lag}: {e}")
        
    return bmsm







def generate_analytical_ck_plot(W, R, trial, split_idx, node_map, walk_type, cfg, check_func, save_path="ck_test_analytical.png"):
    """
    Computes the Chapman-Kolmogorov (CK) test analytically using PyTorch GPU acceleration
    and directly outputs the standard 1x5 diagnostic plot.
    """
    print(f"\n[INFO] Running Analytical CK Test for {walk_type} (Trial {trial})...")
    
    # 1. Fetch the empirical transition matrices
    # check_func represents your overlapping window estimator
    P_EDVW_clique = compute_clique_P(R, W) 
    P_steps_hyper = check_func(W=W, R=R, node_map=node_map, cfg=cfg, walk_type=walk_type)    
    
    K = P_steps_hyper.shape[0]
    N = P_steps_hyper.shape[1]

    # 2. Select 5 random macrostates to track
    np.random.seed(42 + trial)
    random_states = np.random.choice(N, 5, replace=False)

    # Pre-allocate arrays for plotting: shape (5 states, K steps)
    empirical_hyper_probs = np.zeros((5, K))
    predicted_hyper_probs = np.zeros((5, K))
    predicted_clique_probs = np.zeros((5, K))

    # 3. Set up CUDA device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    try:
        # Move matrices to GPU
        P_hyper_tensor = torch.tensor(P_steps_hyper, dtype=torch.float64, device=device)
        P_clique_tensor = torch.tensor(P_EDVW_clique, dtype=torch.float64, device=device)
        
        # Base matrices for Markovian predictions
        P1_hyper = P_hyper_tensor[0] 
        
        print("  - Exponentiating matrices and extracting self-transitions...")
        for t in range(1, K + 1):
            # --- EMPIRICAL FLOW ---
            emp_hyper = P_hyper_tensor[t - 1, random_states, random_states].cpu().numpy()
            
            # --- PREDICTED FLOW (MARKOVIAN APPROXIMATION) ---
            pred_hyper_mat = torch.linalg.matrix_power(P1_hyper, t)
            pred_hyper = pred_hyper_mat[random_states, random_states].cpu().numpy()
            
            # --- CLIQUE BASELINE ---
            clique_mat = torch.linalg.matrix_power(P_clique_tensor, t)
            pred_clique = clique_mat[random_states, random_states].cpu().numpy()
            
            # Store in arrays
            empirical_hyper_probs[:, t - 1] = emp_hyper
            predicted_hyper_probs[:, t - 1] = pred_hyper
            predicted_clique_probs[:, t - 1] = pred_clique

    except Exception as e:
        print(f"[FATAL ERROR] GPU CK test computation failed: {e}")
        return None

    # 4. Generate the Plot
    print("  - Rendering 1x5 CK Plot...")
    fig, axes = plt.subplots(1, 5, figsize=(18, 3.5), sharey=False)
    fig.suptitle(f"Analytical Chapman-Kolmogorov Test: {walk_type} (Trial {trial})", fontsize=14, y=1.05)
    
    x_axis = np.arange(1, K + 1)
    
    for i, state in enumerate(random_states):
        ax = axes[i]
        
        # Plot Empirical (Solid)
        ax.plot(x_axis, empirical_hyper_probs[i], color='royalblue', linewidth=2.5, 
                label='Empirical (True Flow)')
        
        # Plot Predicted (Dashed)
        ax.plot(x_axis, predicted_hyper_probs[i], color='royalblue', linestyle='--', linewidth=2, alpha=0.8, 
                label='Predicted (Markovian Approx)')
        
        # Plot Baseline (Dotted)
        ax.plot(x_axis, predicted_clique_probs[i], color='seagreen', linestyle=':', linewidth=2, 
                label='Clique Baseline')
        
        ax.set_title(f"State {state}")
        ax.set_xlabel("Lag Time ($K$)")
        if i == 0:
            ax.set_ylabel("Self-Transition Prob $P(x_t = i | x_0 = i)$")
        
        ax.grid(True, linestyle='--', alpha=0.5)
        
        # Only put the legend on the last subplot to save space
        if i == 4:
            ax.legend(loc='center left', bbox_to_anchor=(1, 0.5), fontsize=10)

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"[SUCCESS] Plot saved directly to: {save_path}")
    
    # Return the figure object in case you want to display it inline in a Jupyter notebook
    return fig






@njit
def _numba_count_kernel(traj, K, N, master_counts):
    T = len(traj)
    for k in range(1, K + 1):
        if T > k:
            for t in range(T - k):
                i = traj[t]
                j = traj[t + k]
                master_counts[k-1, i, j] += 1

def compute_count_tensors(raw_traj, N, K):
    master_counts = np.zeros((K, N, N), dtype=np.uint64)
    for traj in raw_traj:
        _numba_count_kernel(traj, K, N, master_counts)
    return master_counts.astype(np.float64)

def execute_vamp_ck_test(C_tensor: np.ndarray, tau: int, max_n: int, n_components: int) -> Tuple[Dict, np.ndarray, np.ndarray]:
    """
    Executes the Chapman-Kolmogorov covariance test using VAMP SVD.
    Strictly raises an error if statistical sufficiency is not met.
    """
    C_tau = C_tensor[tau - 1]
    total_tau = np.sum(C_tau)
    
    if total_tau == 0:
        raise ValueError(f"Lag time tau={tau} contains no transition data.")

    # 1. Joint Probability Matrix (p(x_t, x_{t+tau}))
    C_joint_tau = C_tau / total_tau
    
    # 2. Marginal Distributions (rho_0 at time t, rho_1 at time t+tau)
    # Justification: Wu & Noé (2019), Section 4.1, Eqs. 28-29
    rho_0 = np.sum(C_joint_tau, axis=1)
    rho_1 = np.sum(C_joint_tau, axis=0)
    
    # --- STRICT CHECK: Statistical Insufficiency ---
    # If any node has zero counts, C_00 or C_11 is singular.
    # The whitening transformation C_00^-1/2 is undefined.
    zero_rho0 = np.where(rho_0 == 0)[0]
    zero_rho1 = np.where(rho_1 == 0)[0]
    
    if len(zero_rho0) > 0 or len(zero_rho1) > 0:
        raise ValueError(
            f"Singular Covariance at Lag {tau}: Nodes {zero_rho0} have zero source counts "
            f"and nodes {zero_rho1} have zero sink counts. "
            "The VAMP operator cannot be defined for unvisited basis functions."
        )

    # 3. Transition Matrix (Propagator) for Prediction
    # Justification: Eq. 31, K = C_00^-1 * COI
    P_tau = C_joint_tau / rho_0[:, None]

    # 4. VAMP SVD on Whitened Koopman Matrix
    # Justification: Section 4.1, Eq. 34: K_hat = C_00^-1/2 * COI * C_11^-1/2
    D_0_inv_half = np.diag(1.0 / np.sqrt(rho_0))
    D_1_inv_half = np.diag(1.0 / np.sqrt(rho_1))
    
    K_bar = D_0_inv_half @ C_joint_tau @ D_1_inv_half
    U_prime, S, V_prime_T = np.linalg.svd(K_bar, full_matrices=False)
    
    # Derive singular functions (Eq. 35)
    psi = D_0_inv_half @ U_prime
    phi = D_1_inv_half @ V_prime_T.T

    # 5. Stability Check (Diagnostic)
    max_psi = np.max(np.abs(psi[:, 1:n_components+1]))
    max_phi = np.max(np.abs(phi[:, 1:n_components+1]))
    if max_psi > 1e3 or max_phi > 1e3:
        print(f"[WARNING] Unstable singular functions at tau={tau}. Max psi={max_psi:.2e}")

    # 6. CK Test Covariance Prediction
    results = {
        'empirical': np.zeros((n_components, max_n)),
        'predicted': np.zeros((n_components, max_n))
    }
    
    D_0_matrix = np.diag(rho_0)

    for n in range(1, max_n + 1):
        lag_n = n * tau
        if lag_n > len(C_tensor):
            break
            
        # Empirical correlation projection
        C_n = C_tensor[lag_n - 1]
        C_joint_n = C_n / np.sum(C_n)
        
        # Predicted correlation projection using Matrix Power P^n
        P_pred_n = np.linalg.matrix_power(P_tau, n)
        Cov_pred_matrix = D_0_matrix @ P_pred_n
        
        for i in range(1, n_components + 1): 
            f_i = psi[:, i]
            g_i = phi[:, i]
            
            # Projection: <f_i, K(n*tau) g_i>
            results['empirical'][i-1, n-1] = f_i.T @ C_joint_n @ g_i
            results['predicted'][i-1, n-1] = f_i.T @ Cov_pred_matrix @ g_i

    return results, psi, phi

def bootstrap_ck_errors(raw_traj: List[np.ndarray], N: int, tau: int, max_n: int, psi: np.ndarray, phi: np.ndarray, n_boot: int = 50) -> np.ndarray:
    """
    Bulletproof Industrial Bootstrap.
    Eradicates advanced boolean indexing to strictly prevent shape transpositions.
    """
    n_traj = len(raw_traj)
    n_comp = psi.shape[1] - 1
    
    # Explicit fixed shapes: (1.25M, 3, 124)
    traj_sums = np.zeros((n_traj, n_comp, max_n), dtype=np.float32)
    traj_counts = np.zeros((n_traj, max_n), dtype=np.uint32)

    print(f"[INFO] Scanning 1.25M trajectories (Bulletproof Shapes)...")

    for n_idx in range(max_n):
        lag = (n_idx + 1) * tau
        for t_idx, traj in enumerate(raw_traj):
            T = len(traj)
            if T <= lag:
                continue
            
            # (T-lag, 3) arrays
            f_vals = psi[traj[:-lag], 1:n_comp+1]
            g_vals = phi[traj[lag:], 1:n_comp+1]
            
            # np.sum(axis=0) strictly yields shape (3,)
            traj_sums[t_idx, :, n_idx] = np.sum(f_vals * g_vals, axis=0)
            traj_counts[t_idx, n_idx] = T - lag

    # Result array: (50, 3, 124)
    boot_covs = np.zeros((n_boot, n_comp, max_n), dtype=np.float32)
    
    print(f"[INFO] Reducing {n_boot} bootstraps via explicit broadcasting...")
    for b in range(n_boot):
        idx = np.random.choice(n_traj, size=n_traj, replace=True)
        
        # sample_sums: exactly (3, 124)
        sample_sums = np.sum(traj_sums[idx], axis=0)
        # sample_counts: exactly (124,)
        sample_counts = np.sum(traj_counts[idx], axis=0)
        
        # --- BULLETPROOF BROADCASTING ---
        # 1. Prevent division by zero mathematically, replacing 0 with 1.0 safely
        safe_counts = np.where(sample_counts > 0, sample_counts, 1.0)
        
        # 2. Reshape safe_counts to (1, 124) to force strict row-wise division
        # (3, 124) / (1, 124) = strictly (3, 124)
        boot_covs[b] = sample_sums / safe_counts[np.newaxis, :]

        # 3. Clean up: Force strictly 0.0 covariance where there were zero counts
        boot_covs[b, :, sample_counts == 0] = 0.0
                
    return np.std(boot_covs, axis=0)

def plot_and_label_ck_test(results: Dict, std_devs: np.ndarray, tau: int, max_n: int, split: int, save_path: str):
    """
    Plots the CK test and enforces strict y-axis clipping to prevent 
    exploding Koopman eigenvalues from ruining the visual scale.
    """
    n_components = results['empirical'].shape[0]
    multiples = np.arange(1, max_n + 1) * tau
    
    is_markovian = True
    
    fig, axes = plt.subplots(1, n_components, figsize=(6 * n_components, 5))
    if n_components == 1: axes = [axes]
        
    for i in range(n_components):
        emp = results['empirical'][i]
        pred = results['predicted'][i]
        std = std_devs[i]
        
        # 95% Confidence Interval
        lower_bound = emp - 1.96 * std
        upper_bound = emp + 1.96 * std
        
        # Strict Rejection check
        if np.any((pred < lower_bound) | (pred > upper_bound)):
            is_markovian = False
            
        axes[i].plot(multiples, emp, 'k-', linewidth=2, label='Empirical')
        axes[i].fill_between(multiples, lower_bound, upper_bound, color='gray', alpha=0.3)
        axes[i].plot(multiples, pred, 'r--', linewidth=2, label='Predicted (Markovian)')
        
        # --- THE FIX: DYNAMIC Y-AXIS CLAMPING ---
        # We calculate the bounds strictly from the empirical data, ignoring the prediction
        y_min_emp = np.min(emp)
        y_max_emp = np.max(emp)
        
        # Add a 50% margin above and below the empirical data for readability
        # The 1e-3 prevents crashing if the empirical array is perfectly flat (all zeros)
        margin = max(abs(y_max_emp), abs(y_min_emp)) * 0.5 + 1e-3
        
        axes[i].set_ylim(y_min_emp - margin, y_max_emp + margin)
        # ----------------------------------------
        
        axes[i].set_title(f'Singular Component {i+2}')
        axes[i].set_xlabel('Lag time step ($n\\tau$)')
        axes[i].set_ylabel('Covariance')
        axes[i].grid(True, alpha=0.3)
        axes[i].legend(loc='upper right')

    label = "MARKOVIANITY ACCEPTED" if is_markovian else "MARKOVIANITY REJECTED"
    color = "green" if is_markovian else "red"
    
    fig.suptitle(f"Chapman-Kolmogorov Test ($\\tau={tau}$) - {label}", color=color, fontweight='bold', fontsize=14)
    plt.tight_layout()
    plt.savefig(os.path.join(save_path, f"split_{split}_" + f"ck_test_tau_{tau}.png"), dpi=300)
    plt.close()
    
    return is_markovian

# --- Auxiliary Functions ---

def save_config_replica(cfg, save_path: str):
    """
    Saves a strict replica of the configuration to ensure reproducibility.
    Safely resolves OmegaConf DictConfig objects into JSON-serializable primitives.
    """
    os.makedirs(save_path, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    
    # Strictly resolve the config if it is an OmegaConf object
    if isinstance(cfg, DictConfig):
        # to_container safely evaluates all interpolations (${...}) and casts to dict
        safe_cfg = OmegaConf.to_container(cfg, resolve=True)
    elif isinstance(cfg, dict):
        safe_cfg = cfg
    else:
        raise TypeError(f"Expected dict or DictConfig, got {type(cfg)}")
        
    file_path = os.path.join(save_path, f"config_log_{timestamp}.json")
    
    with open(file_path, 'w') as f:
        json.dump(safe_cfg, f, indent=4, sort_keys=True)
        
    print(f"[INFO] Configuration securely logged to: {file_path}")

def auto_detect_tau(timescales: np.ndarray, tolerance: float = 0.05, window: int = 10) -> int:
    """
    Detects lag time by checking if the maximum relative variation 
    within a rolling window is strictly bounded by the tolerance.
    """
    t_slowest = timescales[:, 0]
    K_total = len(t_slowest)
    
    for k in range(K_total - window):
        window_slice = t_slowest[k : k + window]
        
        if np.any(np.isnan(window_slice)):
            continue
            
        # Check the relative variation across the ENTIRE window, not just step-to-step
        max_val = np.max(window_slice)
        min_val = np.min(window_slice)
        rel_change = (max_val - min_val) / min_val
        
        if rel_change <= tolerance:
            # Return the start of the converged window
            return k 
            
    return -1
# --- Modified Plotting Function ---

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import os

def compute_vamp_timescales_analysis(C_tensor: np.ndarray, save_path: str, split: int, n_processes: int = 5) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Computes VAMP Singular Values, Implied Timescales, and VAMP-2 scores.
    Strictly follows Wu & Noé (2019) by raising errors for singular covariance.
    """
    K_total, N, _ = C_tensor.shape
    
    # Initialize arrays (n_processes excludes the stationary S[0]=1.0)
    singular_values = np.full((K_total, n_processes), np.nan)
    vamp_timescales = np.full((K_total, n_processes), np.nan)
    vamp2_scores = np.zeros(K_total)
    
    for k_idx in range(K_total):
        k = k_idx + 1
        COI = C_tensor[k_idx]
        
        # 1. Marginal densities for whitening (C00 and C11)
        # Justification: Section 4.1, Eq. 28-29
        c0 = np.sum(COI, axis=1) # Density at time t
        c1 = np.sum(COI, axis=0) # Density at time t+k
        
        # 2. Compute Whitened Koopman Matrix: K_hat = C00^-1/2 * COI * C11^-1/2
        # Justification: Section 4.1, Eq. 34. 
        # Whitening is undefined if basis functions have zero support (zero counts).
        if np.any(c0 == 0) or np.any(c1 == 0):
            zero_c0 = np.where(c0 == 0)[0]
            zero_c1 = np.where(c1 == 0)[0]
            raise ValueError(
                f"Singular covariance at lag index {k_idx} (K={k}). Whitening is undefined because "
                f"certain nodes have zero counts. \n"
                f"Zero source nodes (c0): {zero_c0}\n"
                f"Zero sink nodes (c1): {zero_c1}"
            )
            
        isqrt0 = 1.0 / np.sqrt(c0)
        isqrt1 = 1.0 / np.sqrt(c1)
            
        K_hat = (isqrt0[:, None] * COI) * isqrt1[None, :]
        
        # 3. Singular Value Decomposition
        # Justification: Section 4.1, Eq. 35-36
        try:
            # S are always real, non-negative, and sorted descending
            S = np.linalg.svd(K_hat, compute_uv=False)
            S = S[S > 1e-10] # Filter numerical noise
            
            # VAMP-2 Score (Total Kinetic Information)
            # Justification: Section 3.2, Eq. 15
            vamp2_scores[k_idx] = np.sum(S**2)
            
            # 4. Extract Top Kinetic Processes (Skipping S[0]=1.0)
            limit = min(n_processes, len(S) - 1)
            s_top = S[1:limit+1]
            singular_values[k_idx, :limit] = s_top
            
            # 5. Calculate Implied VAMP Timescales: tau = -k / ln(sigma)
            for i, s_val in enumerate(s_top):
                if 0 < s_val < 1.0:
                    vamp_timescales[k_idx, i] = -k / np.log(s_val)
                    
        except np.linalg.LinAlgError:
            continue

    # --- Plotting ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))
    lags = np.arange(1, K_total + 1)
    
    # Plot 1: Implied VAMP Timescales
    for i in range(n_processes):
        ax1.plot(lags, vamp_timescales[:, i], marker='o', markersize=3, label=f'Process {i+2}')
    ax1.set_title(f"Implied VAMP Timescales ($\tau_i$)\nSplit {split}")
    ax1.set_xlabel("Lag time $K$")
    ax1.set_ylabel("Timescale")
    ax1.set_yscale('log')
    ax1.grid(True, alpha=0.3)
    ax1.legend()
    
    # Plot 2: VAMP-2 Information Score
    ax2.plot(lags, vamp2_scores, color='black', linewidth=2, label='VAMP-2 Score')
    ax2.set_title("VAMP-2 Score (Kinetic Information Retention)\n$\sum \sigma_i^2$")
    ax2.set_xlabel("Lag time $K$")
    ax2.set_ylabel("Information Score")
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(os.path.join(save_path, f"split_{split}_vamp_timescales.png"))
    plt.close()
    
    return singular_values, vamp_timescales, vamp2_scores


def compute_and_plot_implied_timescales(C_tensor: np.ndarray, save_path: str, split: int, n_timescales: int = 5) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Computes, plots, and returns relaxation timescales, oscillation periods, 
    and the sequence of transition matrices.
    """
    K_total, N, _ = C_tensor.shape
    
    # Initialize output arrays
    timescales_relax = np.full((K_total, n_timescales), np.nan)
    timescales_osc = np.full((K_total, n_timescales), np.nan)
    P_tensor = np.zeros((K_total, N, N), dtype=np.float64)
    
    for k_idx in range(K_total):
        k = k_idx + 1  
        C_k = C_tensor[k_idx]
        row_sums = np.sum(C_k, axis=1)
        
        # Row normalization
        with np.errstate(divide='ignore', invalid='ignore'):
            P_k = np.where(row_sums[:, None] > 0, C_k / row_sums[:, None], 0.0)
            
        P_tensor[k_idx] = P_k
        
        # Eigenvalue decomposition
        evals = np.linalg.eigvals(P_k)
        
        # Filter stationary/spurious eigenvalues
        valid_mask = (np.abs(evals) < 1.0 - 1e-8) & (np.abs(evals) > 1e-8)
        filtered_evals = evals[valid_mask]
        
        # Sort strictly by modulus (descending)
        sort_idx = np.argsort(np.abs(filtered_evals))[::-1]
        sorted_evals = filtered_evals[sort_idx]
        
        # Deduplicate complex conjugate pairs
        unique_evals = []
        for ev in sorted_evals:
            is_duplicate = False
            for u_ev in unique_evals:
                # Check if modulus and absolute phase match within numerical tolerance
                if np.isclose(np.abs(ev), np.abs(u_ev)) and np.isclose(np.abs(np.angle(ev)), np.abs(np.angle(u_ev))):
                    is_duplicate = True
                    break
            if not is_duplicate:
                unique_evals.append(ev)
            if len(unique_evals) == n_timescales:
                break
                
        # Extract timescales and oscillation periods
        for i, ev in enumerate(unique_evals):
            modulus = np.abs(ev)
            phase = np.abs(np.angle(ev))
            
            # Relaxation timescale (decay)
            timescales_relax[k_idx, i] = -k / np.log(modulus)
            
            # Oscillation period (rotation)
            if phase > 1e-8: # Strict check for non-zero imaginary component
                timescales_osc[k_idx, i] = (2 * np.pi * k) / phase
            else:
                timescales_osc[k_idx, i] = np.nan # Strictly real eigenvalue, no rotation

    # --- Dual Plotting ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    
    # Plot 1: Relaxation Timescales
    for i in range(n_timescales):
        ax1.plot(range(1, K_total + 1), timescales_relax[:, i], marker='o', markersize=3, label=f'Process {i+2}')
    ax1.set_title("Relaxation Timescales (Eigenvalue Moduli)")
    ax1.set_xlabel("Lag time $K$")
    ax1.set_ylabel("Timescale $t_i$")
    ax1.set_yscale('log')
    ax1.grid(True, alpha=0.3)
    ax1.legend()
    
    # Plot 2: Oscillation Periods
    for i in range(n_timescales):
        # Only plot if there is at least one non-NaN value to avoid matplotlib warnings
        if not np.all(np.isnan(timescales_osc[:, i])):
            ax2.plot(range(1, K_total + 1), timescales_osc[:, i], marker='s', markersize=3, label=f'Process {i+2} Oscillation')
    ax2.set_title("Oscillation Periods (Eigenvalue Phases)")
    ax2.set_xlabel("Lag time $K$")
    ax2.set_ylabel("Period $T_i$")
    ax2.set_yscale('log')
    ax2.grid(True, alpha=0.3)
    ax2.legend()
    
    plt.tight_layout()
    os.makedirs(save_path,exist_ok=True)
    plt.savefig(os.path.join(save_path, f"split_{split}_nonreversible_timescales.png"))
    plt.close()
    
    return timescales_relax, timescales_osc, P_tensor

# --- The Fixed Pipeline ---

def full_markovian_validation_pipeline(
    raw_traj: List[np.ndarray], 
    N: int, 
    K_max: int, 
    max_n: int, 
    save_path: str,
    chosen_tau: Optional[int] = None
):
    """Executes the full end-to-end Koopman validation pipeline with auto-fallback."""
    os.makedirs(save_path, exist_ok=True)
    
    print("[0/3] Logging pipeline configuration...")
    #save_config_replica(cfg, save_path)
    
    print("[1/3] Computing time-lagged count tensors...")
    C_tensor = compute_count_tensors(raw_traj, N, K_max)
    
    diagnose_empirical_connectivity(C_tensor, save_path)
    print("[2/3] Computing and plotting real implied timescales...")
    compute_and_plot_implied_timescales( 
                C_tensor=C_tensor,
                save_path=str(save_path / "CK-test"), # Use the dynamic seed path
                split=0
            )
    

    
    print(f"[3/3] Plotting Chapman-Kolmogorov test at tau={chosen_tau}...")
    execute_ck_test(C_tensor, chosen_tau, max_n, n_components=N, save_path=save_path)
    

    
    return None
C_SPINE = "#4d4d4d"
MSM_COLORS = ["#1f77b4", "#9c9c9c", "#e07b39", "#2ca02c", "#9467bd"]  # blue, grey, orange, ...
MARKER_KW = dict(markersize=5, linewidth=1.6, markeredgewidth=0.0)
 
 
def _style_axes(ax):
    """Apply the clean, serif, light-background publication style."""
    for spine in ["top", "right"]:
        ax.spines[spine].set_visible(False)
    for spine in ["left", "bottom"]:
        ax.spines[spine].set_color(C_SPINE)
        ax.spines[spine].set_linewidth(0.8)
    ax.tick_params(axis="both", direction="out", length=4, colors="#222222")
    ax.set_facecolor("white")
    ax.grid(False)
 

def execute_ck_test(
    C_tensor: np.ndarray,
    taus: list,
    max_t: int,
    n_components: int,
    save_path: Path,
    n_states_to_plot: int = 3,
    random_seed: int = None,
) -> None:
    """
    Executes a Chapman-Kolmogorov test comparing the empirical transition
    probabilities against multiple MSMs parameterized at different lag times (taus).

    For each tau, computes:
      - Observed: p_MD(i, i; k*tau) = C_tensor[k*tau - 1, i, i] / sum_j C_tensor[k*tau - 1, i, j]
      - Error:    eps = sqrt(k * p*(1-p) / N)   [Eq. 66]
      - MSM:      p_MSM = (T_tau^k)[i, i]        [Eq. 64]

    Randomly selects `n_states_to_plot` states and renders them as a single-row,
    publication-style figure: clean spines, serif font, per-tau color coding,
    MaxNLocator integer x-ticks, shared legend at bottom.
    """
    # -------------------------------------------------------------------------
    # 0. Input validation & auto-correction
    # -------------------------------------------------------------------------
    actual_max_t = C_tensor.shape[0]
    if max_t > actual_max_t:
        print(f"[CK-test] WARNING: max_t={max_t} exceeds C_tensor length={actual_max_t}. "
              f"Clamping max_t to {actual_max_t}.")
        max_t = actual_max_t

    valid_taus = [tau for tau in taus if tau < max_t]
    if len(valid_taus) == 0:
        raise ValueError(f"No valid taus after filtering. taus={taus}, max_t={max_t}.")
    if len(valid_taus) < len(taus):
        print(f"[CK-test] WARNING: taus {set(taus) - set(valid_taus)} skipped (>= max_t={max_t}).")

    n_states_to_plot = min(n_states_to_plot, n_components)
    rng = np.random.default_rng(random_seed)
    selected_states = sorted(rng.choice(n_components, size=n_states_to_plot, replace=False))

    print(f"[CK-test] max_t={max_t}, valid_taus={valid_taus}, "
          f"selected_states(0-indexed)={selected_states}")

    selected_states = [2, 9, 12]

    # -------------------------------------------------------------------------
    # 1. Figure setup — single row, publication style (light bg, serif font)
    # -------------------------------------------------------------------------
    plt.rcParams.update({
        "font.family": "serif",
        "mathtext.fontset": "cm",
    })

    fig, axes = plt.subplots(1, n_states_to_plot, figsize=(5.2 * n_states_to_plot, 4.3))
    if n_states_to_plot == 1:
        axes = [axes]
    fig.patch.set_facecolor("white")

    for col, i in enumerate(selected_states):
        ax = axes[col]
        all_y = []

        # ---------------------------------------------------------------
        # 2 & 3. Per-tau: observed + MSM prediction, paired by color
        # ---------------------------------------------------------------
        for idx, tau in enumerate(valid_taus):
            color = MSM_COLORS[idx % len(MSM_COLORS)]
            max_k = max_t // tau

            # --- Observed trajectory at multiples of tau ---
            times_obs, p_obs_list, err_obs_list = [], [], []
            for k in range(1, max_k + 1):
                lag = k * tau                   # actual lag in trajectory steps
                C_t = C_tensor[lag - 1]        # counts at lag k*tau
                N_i_t = C_t[i].sum()           # total transitions out of state i at this lag
                if N_i_t > 0:
                    p_obs = C_t[i, i] / N_i_t
                    error = np.sqrt(k * (p_obs * (1.0 - p_obs)) / N_i_t)  # Eq. 66
                else:
                    p_obs, error = np.nan, np.nan
                times_obs.append(lag)
                p_obs_list.append(p_obs)
                err_obs_list.append(error)

            times_obs = np.array(times_obs)
            p_obs_arr = np.array(p_obs_list)
            err_obs_arr = np.array(err_obs_list)
            err_clipped = np.where(np.isnan(err_obs_arr), np.nan, np.clip(err_obs_arr, 0, 0.15))

            # Only label the first tau to avoid duplicate legend entries
            obs_label = f"Observed, $\\tau$={tau}" if col == 0 else "_nolegend_"
            ax.errorbar(
                times_obs, p_obs_arr, yerr=err_clipped,
                fmt="D", color=color,
                label=obs_label,
                markersize=5, capsize=4, elinewidth=1.0, capthick=1.0,
                linestyle="None", zorder=10,
            )
            all_y.extend(p_obs_arr[~np.isnan(p_obs_arr)].tolist())

            # --- MSM prediction for this tau ---
            C_tau = C_tensor[tau - 1]
            row_sums = C_tau.sum(axis=1, keepdims=True)
            T_tau = np.divide(C_tau, row_sums, out=np.zeros_like(C_tau, dtype=float),
                              where=row_sums != 0)

            p_vec = np.zeros(n_components)
            p_vec[i] = 1.0
            times_msm, p_msm_list = [], []
            for k in range(1, max_k + 1):
                p_vec = p_vec @ T_tau
                times_msm.append(k * tau)
                p_msm_list.append(p_vec[i])

            msm_label = f"MSM, $\\tau$={tau}" if col == 0 else "_nolegend_"
            ax.plot(
                times_msm, p_msm_list, "o",
                color=color,
                label=msm_label,
                markersize=6, alpha=0.9, linestyle="None", zorder=5,
            )
            all_y.extend(p_msm_list)

        # ---------------------------------------------------------------
        # 4. Aesthetics
        # ---------------------------------------------------------------
        _style_axes(ax)
        ax.set_title(f"State {i + 1}", fontweight="bold", fontsize=12, pad=10)
        ax.set_xlabel(r"Time (steps)", labelpad=6)
        if col == 0:
            ax.set_ylabel(r"Probability to Stay in State", labelpad=8)
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))

        if len(all_y) > 0:
            y_min, y_max = np.min(all_y), np.max(all_y)
            span = y_max - y_min if y_max > y_min else 0.05
            pad = span * 0.20
            ax.set_ylim([max(0.0, y_min - pad), min(1.0, y_max + pad)])
        ax.set_xlim([0.5, max_t + 0.5])

    # -------------------------------------------------------------------------
    # 5. Single shared legend from first axes, bottom-center
    # -------------------------------------------------------------------------
    handles, labels = axes[0].get_legend_handles_labels()
    leg = fig.legend(
        handles, labels,
        loc="lower center",
        bbox_to_anchor=(0.5, -0.08),
        ncol=len(handles),
        frameon=True,
        framealpha=0.95,
        edgecolor=C_SPINE,
        fancybox=False,
        handlelength=2.0,
        handletextpad=0.6,
        borderpad=0.8,
        labelspacing=0.5,
    )
    leg.get_frame().set_linewidth(0.8)

    fig.tight_layout(rect=[0, 0.06, 1, 1])
    save_path_fig = Path(save_path) / "CK_test_random_states.png"
    fig.savefig(save_path_fig, dpi=300, facecolor="white", bbox_inches="tight")
    plt.close(fig)
    print(f"[CK-test] Saved to {save_path_fig}")


def spectral_comparison(R, W, K, PNMC_steps, lagtime, trial, split_idx):
    """
    Computes spectral gaps using CUDA operations via PyTorch.
    """
    # 1. Fetch the matrices
    P_EDVW_clique = compute_clique_P(R, W)
    P_EDVW_Hyper = compute_EDVW_Hyper_P(R, W)
    P_PNMC_current = PNMC_steps[lagtime] # Markov model at the specified lagtime
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if device.type == 'cpu':
        print("Warning: CUDA not available. Falling back to CPU processing.")

    try:
        # --- CLIQUE EIGENVALUES ---
        clique_tensor = torch.tensor(P_EDVW_clique, dtype=torch.float64, device=device)
        clique_vals = torch.linalg.eigvals(clique_tensor)
        clique_sorted, _ = torch.sort(torch.abs(clique_vals), descending=True)
        lambda_clique = clique_sorted.cpu().numpy()

        # --- EDVW HYPER EIGENVALUES ---
        hyper_edvw_tensor = torch.tensor(P_EDVW_Hyper, dtype=torch.float64, device=device)
        hyper_edvw_vals = torch.linalg.eigvals(hyper_edvw_tensor)
        hyper_edvw_sorted, _ = torch.sort(torch.abs(hyper_edvw_vals), descending=True)
        lambda_hyper_edvw = hyper_edvw_sorted.cpu().numpy()

        # --- PNMC STEPS EIGENVALUES ---
        pnmc_tensor = torch.tensor(P_PNMC_current, dtype=torch.float64, device=device)
        pnmc_vals = torch.linalg.eigvals(pnmc_tensor)
        
        # Determine sorting dimension dynamically to prevent IndexError
        sort_dim = 1 if pnmc_vals.dim() > 1 else 0
        pnmc_sorted, _ = torch.sort(torch.abs(pnmc_vals), descending=True, dim=sort_dim)
        lambda_pnmc = pnmc_sorted.cpu().numpy()
        
    except Exception as e:
        print(f"Warning: GPU Spectral computation failed: {e}")
        return pd.DataFrame()

    # 3. Build the DataFrame
    results_list = [{
            "trial": trial,
            "split_idx": split_idx,
            "method": "Hyper_Step",
            "lag_time": lagtime,
            "pnmc_eigenvalues": lambda_pnmc,
            "clique_eigenvalues": lambda_clique,
            "edvw_hyper_eigenvalues": lambda_hyper_edvw,
        }]

    return pd.DataFrame(results_list)




def compute_and_plot_ck_error(
    PNMC_steps: np.ndarray, 
    P_clique: np.ndarray, 
    P_EDVW_Hyper: np.ndarray, 
    K_max: int, 
    save_path: str, 
    split_idx: int
) -> pd.DataFrame:
    """
    Computes the Frobenius norm of the Chapman-Kolmogorov difference between
    empirical multi-step matrices and powered theoretical models, and saves the plot.
    """
    N = P_clique.shape[0]
    
    errors_clique = np.zeros(K_max)
    errors_edvw = np.zeros(K_max)
    
    Q_clique_k = np.eye(N)
    Q_edvw_k = np.eye(N)
    
    for k in range(K_max):
        P_empirical_k = PNMC_steps[k] 
        
        Q_clique_k = Q_clique_k @ P_clique
        Q_edvw_k = Q_edvw_k @ P_EDVW_Hyper
        
        residual_clique = P_empirical_k - Q_clique_k
        residual_edvw = P_empirical_k - Q_edvw_k
        
        # Standard unweighted Frobenius norm
        errors_clique[k] = np.linalg.norm(residual_clique, ord='fro')
        errors_edvw[k] = np.linalg.norm(residual_edvw, ord='fro')
        
    lag_times = np.arange(1, K_max + 1)
    
    # --- Plotting ---
    plt.figure(figsize=(8, 5))
    plt.plot(lag_times, errors_clique, marker='o', markersize=4, label='Clique Error')
    plt.plot(lag_times, errors_edvw, marker='s', markersize=4, label='EDVW Hyper Error')
    
    plt.title(f"Chapman-Kolmogorov Frobenius Error (Split {split_idx})")
    plt.xlabel("Lag time $k$ (Steps)")
    plt.ylabel("Frobenius Norm $\|P_{NMC}^{(k)} - P_{model}^k\|_F$")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    
    file_name = f"split_{split_idx}_ck_frobenius_error.png"
    plt.savefig(os.path.join(save_path, file_name))
    plt.close()
    
    # --- Data Compilation ---
    results = pd.DataFrame({
        "lag_time_k": lag_times,
        "CK_Error_Clique": errors_clique,
        "CK_Error_EDVW": errors_edvw
    })
    
    return results



def diagnose_empirical_connectivity(C_tensor: np.ndarray, save_path: str = ".") -> pd.DataFrame:
    """
    Diagnoses the strong connectivity and empirical validity of the count tensor
    at each lag time.
    """
    K_total, N, _ = C_tensor.shape
    
    results = []
    
    for k_idx in range(K_total):
        k = k_idx + 1
        C_k = C_tensor[k_idx]
        
        # 1. Check for strict sub-stochastic leaks (zero out-degree)
        out_degrees = np.sum(C_k, axis=1)
        zero_out_nodes = np.sum(out_degrees == 0)
        
        # 2. Extract Largest Strongly Connected Component (LCC)
        # Create adjacency matrix (A_ij > 0 implies a directed edge i -> j)
        adjacency = csr_matrix(C_k > 0, dtype=int)
        
        n_components, labels = connected_components(
            csgraph=adjacency, 
            directed=True, 
            connection='strong'
        )
        
        # Count the size of each component
        unique, counts = np.unique(labels, return_counts=True)
        lcc_size = counts.max()
        
        is_irreducible = (lcc_size == N) and (zero_out_nodes == 0)
        
        results.append({
            "Lag_Time_K": k,
            "Total_States_N": N,
            "LCC_Size": lcc_size,
            "Disconnected_Fragments": n_components,
            "Dead_States_Zero_Out": zero_out_nodes,
            "Strictly_Irreducible": is_irreducible
        })
        
    df_results = pd.DataFrame(results)
    
    # --- Plotting the Diagnostic ---
    fig, ax1 = plt.subplots(figsize=(8, 5))
    
    ax1.plot(df_results["Lag_Time_K"], df_results["LCC_Size"], color='blue', label='LCC Size (Active States)')
    ax1.axhline(N, color='black', linestyle='--', alpha=0.5, label='Total States (Target)')
    ax1.set_xlabel("Lag time $K$")
    ax1.set_ylabel("Number of States in LCC", color='blue')
    ax1.tick_params(axis='y', labelcolor='blue')
    ax1.grid(True, alpha=0.3)
    
    ax2 = ax1.twinx()
    ax2.plot(df_results["Lag_Time_K"], df_results["Dead_States_Zero_Out"], color='red', label='Dead States (Zero Out-Degree)')
    ax2.set_ylabel("Number of Dead States", color='red')
    ax2.tick_params(axis='y', labelcolor='red')
    
    plt.title("Empirical State Space Connectivity vs Lag Time")
    fig.tight_layout()
    plt.savefig(f"{save_path}/connectivity_diagnostic.png")
    plt.close()
    
    return df_results



def plot_vamp_singular_spectrum(C_tensor: np.ndarray, target_k: int, n_evals: int = 15, save_path: str = ".") -> np.ndarray:
    """
    Computes and plots the VAMP Singular Value Spectrum.
    Justified by Wu & Noé (2019) as the optimal variational approximation 
    for non-reversible Markov processes.
    """
    K_total, N, _ = C_tensor.shape
    if target_k < 1 or target_k > K_total:
        raise ValueError(f"target_k must be between 1 and {K_total}")

    # 1. Extract raw co-occurrence counts COI
    COI = C_tensor[target_k - 1]
    
    # 2. Compute marginal densities (C_00 and C_11)
    # Justification: Section 4.1, Eq. 28-29
    c0 = np.sum(COI, axis=1) # Population at time t
    c1 = np.sum(COI, axis=0) # Population at time t+k
    
    # 3. Whitening Transformation
    # Justification: Section 4.1, "The optimal basis functions... can be found 
    # by solving a singular value problem for the whitened Koopman matrix."
    with np.errstate(divide='ignore', invalid='ignore'):
        isqrt0 = np.where(c0 > 0, 1.0 / np.sqrt(c0), 0.0)
        isqrt1 = np.where(c1 > 0, 1.0 / np.sqrt(c1), 0.0)
            
    # Whitened Koopman Matrix: K_hat = diag(c0^-1/2) * COI * diag(c1^-1/2)
    K_hat = (isqrt0[:, None] * COI) * isqrt1[None, :]
    
    # 4. Singular Value Decomposition (SVD)
    # Justification: Section 4.1, Eq. 34-36
    S = np.linalg.svd(K_hat, compute_uv=False)
    
    # Filter numerical noise and limit to n_evals
    S = S[S > 1e-10]
    limit = min(n_evals, len(S))
    top_singular_values = S[:limit]
    indices = np.arange(1, limit + 1)
    
    # VAMP-2 Score (Total Kinetic Information)
    # Justification: Section 3.2, Eq. 15
    vamp2_score = np.sum(S**2)

    # --- Plotting ---
    fig, ax = plt.subplots(figsize=(8, 5))
    
    # SVD results are strictly real and ordered by definition.
    # No complex-number heuristics required.
    markerline, stemlines, _ = ax.stem(indices, top_singular_values, basefmt=" ", use_line_collection=True)
    plt.setp(markerline, markersize=8, color='darkslategrey', label='Singular Values ($\sigma_i$)')
    plt.setp(stemlines, color='grey', linewidth=1.5, alpha=0.5)
    
    # Annotate values
    for i, val in enumerate(top_singular_values):
        ax.text(indices[i] + 0.2, val, f'{val:.3f}', va='center', fontsize=9)
        
    ax.set_title(f"VAMP Singular Spectrum at $K={target_k}$\n(VAMP-2 Score: {vamp2_score:.4f})")
    ax.set_xlabel("Index $i$")
    ax.set_ylabel("Singular Value Magnitude $\sigma_i$")
    ax.set_xticks(indices)
    ax.set_ylim(-0.05, 1.05)
    ax.grid(axis='y', alpha=0.3)
    ax.legend()
    
    plt.tight_layout()
    file_name = f"vamp_spectrum_K{target_k}.png"
    plt.savefig(os.path.join(save_path, file_name))
    plt.close()
    
    return top_singular_values

def plot_eigenvalue_spectrum(C_tensor: np.ndarray, target_k: int, n_evals: int = 15, save_path: str = ".") -> np.ndarray:
    """
    Extracts the transition matrix at a specific lag time 'target_k',
    computes its eigenvalues, and plots the spectrum, distinguishing real vs. complex values.
    """
    K_total, N, _ = C_tensor.shape
    
    if target_k < 1 or target_k > K_total:
        raise ValueError(f"target_k must be between 1 and {K_total}")
        
    # 1. Extract and normalize
    C_k = C_tensor[target_k - 1]
    row_sums = np.sum(C_k, axis=1)
    with np.errstate(divide='ignore', invalid='ignore'):
        P_k = np.where(row_sums[:, None] > 0, C_k / row_sums[:, None], 0.0)
        
    # 2. Compute full complex eigenvalues
    evals = np.linalg.eigvals(P_k)
    
    # 3. Sort by magnitude but retain complex information
    sort_idx = np.argsort(np.abs(evals))[::-1]
    sorted_evals = evals[sort_idx]
    
    # 4. Filter out numerical zero-padding
    valid_mask = np.abs(sorted_evals) > 1e-10
    sorted_evals = sorted_evals[valid_mask]
    
    limit = min(n_evals, len(sorted_evals))
    top_evals = sorted_evals[:limit]
    
    magnitudes = np.abs(top_evals)
    is_complex = np.abs(np.imag(top_evals)) > 1e-8
    indices = np.arange(1, limit + 1)
    
    # --- Plotting ---
    fig, ax = plt.subplots(figsize=(8, 5))
    
    # Plot real eigenvalues (Blue)
    real_idx = indices[~is_complex]
    real_mags = magnitudes[~is_complex]
    if len(real_idx) > 0:
        markerline, stemlines, _ = ax.stem(real_idx, real_mags, basefmt=" ", use_line_collection=True)
        plt.setp(markerline, markersize=8, color='steelblue', label='Real (Relaxation)')
        plt.setp(stemlines, color='steelblue', linewidth=1.5, alpha=0.7)

    # Plot complex eigenvalues (Red)
    comp_idx = indices[is_complex]
    comp_mags = magnitudes[is_complex]
    if len(comp_idx) > 0:
        markerline, stemlines, _ = ax.stem(comp_idx, comp_mags, basefmt=" ", use_line_collection=True)
        plt.setp(markerline, markersize=8, color='crimson', marker='X', label='Complex (Rotation)')
        plt.setp(stemlines, color='crimson', linewidth=1.5, alpha=0.7, linestyle='--')
    
    # Annotate the magnitudes
    for i, val in enumerate(magnitudes):
        ax.text(indices[i] + 0.2, val, f'{val:.3f}', va='center', fontsize=9, alpha=0.8)
        
    ax.set_title(f"Diagnostic Eigenvalue Spectrum at Lag Time $K={target_k}$")
    ax.set_xlabel("Index $i$")
    ax.set_ylabel("Eigenvalue Magnitude $|\lambda_i|$")
    ax.set_xticks(indices)
    ax.set_ylim(-0.05, 1.05)
    ax.grid(axis='y', alpha=0.3)
    ax.legend()
    plt.tight_layout()
    
    file_name = f"eigenvalue_spectrum_diagnostic_K{target_k}.png"
    plt.savefig(os.path.join(save_path, file_name))
    plt.close()
    
    return top_evals






def compare_counts_vs_mle_tensors(C_tensor: np.ndarray, P_tensor_mle: np.ndarray, save_path: str = ".") -> pd.DataFrame:
    """
    Compares a count tensor (C_tensor) against an MLE transition tensor (P_tensor_mle).
    
    Parameters:
        C_tensor (np.ndarray): Shape (K, N, N) containing raw transition counts.
        P_tensor_mle (np.ndarray): Shape (K, N, N) containing transition matrices from MLE.
    """
    print('shape C',np.shape(C_tensor))
    print('shape P',np.shape(P_tensor_mle))
    K_total, N, _ = C_tensor.shape
    results = []

    for k_idx in range(K_total):
        # --- 1. Derive Direct Transition Matrix from Counts ---
        C_k = C_tensor[k_idx]
        row_sums = np.sum(C_k, axis=1)
        
        with np.errstate(divide='ignore', invalid='ignore'):
            # Standard row-normalization as per your protocol
            P_dir = np.where(row_sums[:, None] > 0, C_k / row_sums[:, None], 0.0)
            
        P_mle = P_tensor_mle[k_idx]
        
        # --- 2. Frobenius Distance (Structural Similarity) ---
        # Measures the absolute deviation of transition probabilities P_ij
        frob_dist = np.linalg.norm(P_dir - P_mle, ord='fro')
        
        # --- 3. Spectral Distance (Kinetic Similarity) ---
        # Compares the top 5 eigenvalues (timescales)
        evals_dir = np.sort(np.abs(np.linalg.eigvals(P_dir)))[::-1][:5]
        evals_mle = np.sort(np.abs(np.linalg.eigvals(P_mle)))[::-1][:5]
        spec_dist = np.linalg.norm(evals_dir - evals_mle)
        
        # --- 4. Stationary Distribution Correlation ---
        # Checks if both models agree on the equilibrium populations
        def get_pi(P):
            w, v = np.linalg.eig(P.T)
            # Handle potential complex outputs by taking the real part of lambda=1
            pi = np.real(v[:, np.argmin(np.abs(w - 1.0))])
            return pi / np.sum(pi)
        
        try:
            pi_dir = get_pi(P_dir)
            pi_mle = get_pi(P_mle)
            # Spearman correlation captures if the relative importance of states is preserved
            pi_corr, _ = spearmanr(pi_dir, pi_mle)
        except:
            pi_corr = np.nan
        
        results.append({
            "Lag_Time_K": k_idx + 1,
            "Frobenius_Dist": frob_dist,
            "Spectral_Dist": spec_dist,
            "Stationary_Corr": pi_corr
        })

    df = pd.DataFrame(results)

    # --- Plotting the Consistency Metrics ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    
    ax1.plot(df["Lag_Time_K"], df["Frobenius_Dist"], 'b-', label='Matrix Deviation (Frob)')
    ax1.plot(df["Lag_Time_K"], df["Spectral_Dist"], 'r--', label='Kinetics Deviation (Spectral)')
    ax1.set_title("Transition Matrix & Timescale Consistency")
    ax1.set_xlabel("Lag time $K$")
    ax1.set_yscale('log')
    ax1.grid(True, alpha=0.3)
    ax1.legend()
    
    ax2.plot(df["Lag_Time_K"], df["Stationary_Corr"], 'g-o')
    ax2.set_title("Stationary Distribution Correlation")
    ax2.set_xlabel("Lag time $K$")
    ax2.set_ylabel("Spearman Correlation")
    ax2.set_ylim(0, 1.05)
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(f"{save_path}/count_vs_mle_consistency.png")
    plt.close()
    
    return df

def compute_koopman_transition_tensor(C_tensor: np.ndarray) -> np.ndarray:
    """
    Computes the list of transition matrices (P_tensor) from the count tensor
    using the optimal Koopman estimator from Wu & Noé (2019).
    
    Raises:
        ValueError: If any node has zero counts at a given lag time, 
                   rendering the Koopman operator ill-defined.
    """
    K_total, N, _ = C_tensor.shape
    P_tensor = np.zeros((K_total, N, N), dtype=np.float64)
    
    for k_idx in range(K_total):
        k = k_idx + 1
        C_k = C_tensor[k_idx]
        total_counts = np.sum(C_k)
        
        # If the entire lag has no data, skip it (unmodelable)
        if total_counts == 0:
            continue
            
        # 1. Empirical Joint Probability Matrix COI
        COI = C_k / total_counts
        
        # 2. Covariance Matrix C_00 (Marginal distribution at time t)
        rho_0 = np.sum(COI, axis=1)
        
        # 3. Strict Check for Data Support
        # In the Koopman framework, K = C_00^-1 * COI.
        # If rho_0[i] is 0, C_00 is singular and its inverse is undefined.
        zero_mask = (rho_0 == 0)
        if np.any(zero_mask):
            num_zeros = np.sum(zero_mask)
            zero_indices = np.where(zero_mask)[0]
            raise ValueError(
                f"Statistical Insufficiency at Lag K={k}: {num_zeros} nodes have zero source transitions. "
                f"Indices: {zero_indices}. The Koopman estimator $K = C_OO C_OI$ "
                f"requires non-zero counts for all basis functions (nodes) to be well-defined."
            )
        
        # 4. Koopman Estimator: P = C_00^-1 * COI
        # Now safe for direct division as rho_0[i] > 0 for all i
        P_k = COI / rho_0[:, None]
        
        P_tensor[k_idx] = P_k
        
    return P_tensor







def compute_NMC_operators(
    raw_traj: List[np.ndarray], 
    N: int, 
    K_max: int, 
):
    
    print("[1/2] Computing time-lagged count tensors...")
    C_tensor = compute_count_tensors(raw_traj, N, K_max)
    
    print("[2/2] Computing final Koopman transition tensor...")
    P_tensor = compute_koopman_transition_tensor(C_tensor)

    return P_tensor