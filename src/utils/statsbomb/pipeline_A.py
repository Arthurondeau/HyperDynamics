"""
Pipeline A: Fixed H, Learn T
==============================
Given a known hypergraph incidence matrix H (e.g. from email metadata,
or from the true synthetic structure), learn ONLY the transition matrix T
via Baum-Welch EM.

Scientific question: "Given that we KNOW the hyperedge structure,
does the temporal memory encoded in T improve prediction over
the memoryless nulls?"

If Λ ≈ 0: the known hypergraph doesn't help — the dynamics are memoryless.
If Λ > 0: the dynamics genuinely exploit the hyperedge memory.
"""

import numpy as np
from typing import List, Dict, Optional

# These are imported from the main pipeline (pipeline B)
from src.utils.hmm_utils import (
    compute_S_B, compute_null_SB, compute_null_empirical,
    forward, backward, compute_posteriors,
    log_likelihood_hmm, log_likelihood_null,
    m_step_T, h_entropy,
    plot_training_curves, plot_cv_results,
)


# ═══════════════════════════════════════════════════════════════════════════════
# PIPELINE A: BAUM-WELCH WITH FIXED H
# ═══════════════════════════════════════════════════════════════════════════════

def baum_welch_fixed_H(
    train_trajs: List[List[int]],
    H_fixed: np.ndarray,
    test_trajs: Optional[List[List[int]]] = None,
    n_iter: int = 50,
    tol: float = 1e-4,
    seed: int = 42,
    verbose: bool = True,
) -> Dict:
    """
    Baum-Welch EM with H fixed. Learns ONLY T.

    H is never updated — S and B are computed once from H_fixed
    and remain constant throughout training.

    Parameters:
        train_trajs : list of integer-index trajectories
        H_fixed     : known incidence matrix (|V| x K), non-negative
        test_trajs  : optional held-out trajectories for evaluation
        n_iter      : max EM iterations
        tol         : convergence tolerance on LL
        seed        : random seed for T initialization
    """
    n_vertices, K = H_fixed.shape
    rng = np.random.default_rng(seed)

    # S, B are FIXED — computed once
    S, B = compute_S_B(H_fixed)

    # T is the only learned parameter
    T_mat = rng.dirichlet(np.ones(K), size=K)

    # Null models (both fixed throughout since H doesn't change)
    P_null_sb = compute_null_SB(S, B)
    P_null_emp = compute_null_empirical(train_trajs, n_vertices)

    # Pre-compute constant null LLs
    valid_trajs_all = [t for t in train_trajs if len(t) >= 2]
    ll_emp_train = log_likelihood_null(valid_trajs_all, P_null_emp)
    ll_sb_train = log_likelihood_null(valid_trajs_all, P_null_sb)

    if test_trajs is not None:
        valid_test_all = [t for t in test_trajs if len(t) >= 2]
        ll_emp_test = log_likelihood_null(valid_test_all, P_null_emp)
        ll_sb_test = log_likelihood_null(valid_test_all, P_null_sb)

    # Histories
    hist = {
        "train_ll_hmm": [], "train_ll_null_sb": [], "train_ll_null_emp": [],
        "test_ll_hmm": [],  "test_ll_null_sb": [],  "test_ll_null_emp": [],
    }
    prev_ll = -np.inf

    for iteration in range(n_iter):

        # ── E-step ────────────────────────────────────────────────────────
        all_xi = []
        for traj in train_trajs:
            if len(traj) < 2:
                all_xi.append(None)
                continue
            alpha, _ = forward(traj, S, B, T_mat)
            beta = backward(traj, S, B, T_mat)
            _, xi = compute_posteriors(alpha, beta, traj, S, B, T_mat)
            all_xi.append(xi)

        valid_xi = [x for x in all_xi if x is not None]

        # ── M-step: ONLY T ────────────────────────────────────────────────
        T_mat = m_step_T(valid_xi)

        # ── Evaluate: train ───────────────────────────────────────────────
        ll_hmm_train = log_likelihood_hmm(valid_trajs_all, S, B, T_mat)

        hist["train_ll_hmm"].append(ll_hmm_train)
        hist["train_ll_null_sb"].append(ll_sb_train)
        hist["train_ll_null_emp"].append(ll_emp_train)

        # ── Evaluate: test ────────────────────────────────────────────────
        if test_trajs is not None:
            ll_hmm_test = log_likelihood_hmm(valid_test_all, S, B, T_mat)
            hist["test_ll_hmm"].append(ll_hmm_test)
            hist["test_ll_null_sb"].append(ll_sb_test)
            hist["test_ll_null_emp"].append(ll_emp_test)

        if verbose:
            print(f"  Iter {iteration+1:3d} | LL_HMM={ll_hmm_train:.4f}  "
                  f"LL_SB={ll_sb_train:.4f}  LL_emp={ll_emp_train:.4f}")

        if abs(ll_hmm_train - prev_ll) < tol:
            if verbose:
                print(f"  Converged at iteration {iteration+1}")
            break
        prev_ll = ll_hmm_train

    return {
        "T": T_mat, "H": H_fixed, "S": S, "B": B,
        "P_null_sb": P_null_sb, "P_null_emp": P_null_emp,
        "ll_hmm": ll_hmm_train,
        "ll_null_sb": ll_sb_train, "ll_null_emp": ll_emp_train,
        "Lambda_sb": ll_hmm_train - ll_sb_train,
        "Lambda_emp": ll_hmm_train - ll_emp_train,
        "history": hist,
    }


# ═══════════════════════════════════════════════════════════════════════════════
# FULL PIPELINE A ENTRY POINT
# ═══════════════════════════════════════════════════════════════════════════════

def run_pipeline_A(
    trajectories: List[List[int]],
    H_fixed: np.ndarray,
    test_ratio: float = 0.2,
    n_iter: int = 50,
    seed: int = 42,
    verbose: bool = True,
    save_path: str = None,
) -> Dict:
    """
    Pipeline A: Given known H, learn T, evaluate vs nulls.

    No K selection needed — K is determined by H_fixed.shape[1].

    Args:
        trajectories : list of integer-index trajectories
        H_fixed      : known incidence matrix (|V| x K)
        test_ratio   : fraction held out for test
        n_iter       : max EM iterations
        seed         : random seed
    """
    n_vertices, K = H_fixed.shape

    if verbose:
        print(f"\n{'█'*60}")
        print(f"  PIPELINE A: Fixed H ({n_vertices} vertices, {K} hyperedges)")
        print(f"  Learning ONLY T (K×K = {K*K} parameters)")
        print(f"{'█'*60}")

    # ── Train/test split ──────────────────────────────────────────────────
    rng = np.random.default_rng(seed)
    indices = np.arange(len(trajectories))
    rng.shuffle(indices)
    n_test = max(1, int(len(trajectories) * test_ratio))
    train_trajs = [trajectories[i] for i in indices[n_test:]]
    test_trajs = [trajectories[i] for i in indices[:n_test]]

    if verbose:
        print(f"  Train: {len(train_trajs)} trajectories")
        print(f"  Test:  {len(test_trajs)} trajectories")

    # ── Fit ────────────────────────────────────────────────────────────────
    res = baum_welch_fixed_H(
        train_trajs, H_fixed,
        test_trajs=test_trajs,
        n_iter=n_iter, seed=seed, verbose=verbose,
    )

    # ── Final test evaluation ─────────────────────────────────────────────
    valid_test = [t for t in test_trajs if len(t) >= 2]
    ll_hmm_test = log_likelihood_hmm(valid_test, res["S"], res["B"], res["T"])
    ll_sb_test = log_likelihood_null(valid_test, res["P_null_sb"])
    ll_emp_test = log_likelihood_null(valid_test, res["P_null_emp"])

    test_metrics = {
        "ll_hmm": ll_hmm_test,
        "ll_null_sb": ll_sb_test, "ll_null_emp": ll_emp_test,
        "Lambda_sb": ll_hmm_test - ll_sb_test,
        "Lambda_emp": ll_hmm_test - ll_emp_test,
    }

    if verbose:
        print(f"\n{'='*55}")
        print(f"  PIPELINE A RESULTS  (K = {K}, H fixed)")
        print(f"{'='*55}")
        print(f"  TRAIN | LL_HMM = {res['ll_hmm']:.4f}")
        print(f"        | Λ_SB   = {res['Lambda_sb']:.4f}")
        print(f"        | Λ_emp  = {res['Lambda_emp']:.4f}")
        print(f"  TEST  | LL_HMM = {ll_hmm_test:.4f}")
        print(f"        | Λ_SB   = {test_metrics['Lambda_sb']:.4f}")
        print(f"        | Λ_emp  = {test_metrics['Lambda_emp']:.4f}")
        print(f"{'='*55}")

    # ── Plot ──────────────────────────────────────────────────────────────
    plot_training_curves(res["history"], null_mode="both",
                         best_K=K, save_path=save_path)

    return {
        "model": res,
        "test_metrics": test_metrics,
        "K": K,
        "n_train": len(train_trajs),
        "n_test": len(test_trajs),
    }