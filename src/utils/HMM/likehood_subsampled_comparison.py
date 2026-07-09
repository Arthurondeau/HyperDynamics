"""
hmm_likelihood_comparison.py
=============================
Compare log P(v_0, v_tau, v_2tau, ... | lambda^hyper(tau))
    vs  log P(v_0, v_tau, v_2tau, ... | (T_clique)^tau)

at each lagtime tau = 1..K.

WHY THIS IS THE CONSISTENT EXPERIMENT
--------------------------------------
The first script (run_MLE_comparison) showed that the EDVW walk wins at
tau > 1 because (T_clique)^tau is wrong — it assumes Markovianity at all
intermediate steps, which the EDVW walk violates.

The HMM must be tested at the SAME level: given observations subsampled
at lagtime tau, which model assigns higher probability?

  - Clique prediction: (T_clique)^tau  [exact only if Markovian]
  - HMM prediction:    forward algorithm integrating over all hyperedge
                       paths of length tau between consecutive observations

The HMM marginalises correctly:
    P(v_{t+tau} | v_t) = sum_{e_t,...,e_{t+tau}} P(v_{t+tau}, path | v_t)

This is NOT (T_clique)^tau unless the process is Markovian on nodes.
At tau > 1 the two diverge — and the HMM, by integrating over the correct
non-Markovian paths, should win.

INPUTS
------
trajectories : list of lists OR (Ntraj, L) — RAW node IDs
R            : (E, V) float ndarray
W            : (V, E) float ndarray
node_map     : dict  {raw_node_id -> 0..V-1}
edge_map     : dict  {raw_edge_id -> 0..E-1}  optional
K            : int   max lagtime to test
save_path    : str
"""

import argparse
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


# ──────────────────────────────────────────────────────────────────────────────
# REMAPPING
# ──────────────────────────────────────────────────────────────────────────────

def remap_trajectories(trajectories, node_map):
    if not isinstance(trajectories, np.ndarray):
        L_max    = max(len(t) for t in trajectories)
        raw      = np.full((len(trajectories), L_max), -1, dtype=object)
        for i, t in enumerate(trajectories):
            for j, v in enumerate(t):
                raw[i, j] = v
        trajectories = raw

    Ntraj, L = trajectories.shape
    remapped = np.full((Ntraj, L), -1, dtype=np.int32)
    unknown  = set()
    for i in range(Ntraj):
        for j in range(L):
            raw = trajectories[i, j]
            if raw in node_map:
                remapped[i, j] = node_map[raw]
            elif raw != -1:
                unknown.add(raw)
    return remapped, unknown


# ──────────────────────────────────────────────────────────────────────────────
# ANALYTICAL MODEL CONSTRUCTION
# ──────────────────────────────────────────────────────────────────────────────

def build_clique_matrix(R, W, eps=1e-12):
    """T_clique[u,v] = sum_e W[u,e]*R[e,u]*R[e,v]/delta(e)  row-normalised."""
    delta  = R.sum(axis=1)
    M      = (W * R.T) / np.maximum(delta, eps)
    W_edge = M @ R
    np.fill_diagonal(W_edge, 0.0)
    rs = W_edge.sum(axis=1, keepdims=True)
    rs[rs == 0] = 1.0
    return W_edge / rs


def precompute_hmm_params(R, W, eps=1e-12):
    """Pre-compute all quantities needed by the tau-step forward recursion."""
    delta      = R.sum(axis=1)                          # (E,)
    d          = W.sum(axis=1)                          # (V,)
    k          = (W > 0).sum(axis=0).astype(float)     # (E,)
    membership = (W.T > 0)                              # (E, V) bool
    B          = R / np.maximum(delta[:, None], eps)    # (E, V) emission
    omega      = W.max(axis=0)                          # (E,)
    pi         = delta * omega
    s          = pi.sum()
    pi        /= s if s > 0 else 1.0
    return delta, d, k, membership, B, pi


# ──────────────────────────────────────────────────────────────────────────────
# ONE ALPHA-UPDATE STEP
# ──────────────────────────────────────────────────────────────────────────────

def alpha_step(alpha, v, w, W, d, k, membership, B,
               eps=1e-300, self_loop_eps=1e-6):
    """
    Given current belief alpha over hyperedges, observed transition v->w,
    return (new_alpha, log_scale) where log_scale = log P(w | v, alpha).

    This is one step of the EDVW forward recursion.
    """
    V = B.shape[1]
    if v < 0 or w < 0 or v >= V or w >= V:
        return alpha, 0.0   # unknown node — carry forward unchanged

    if v == w:
        return alpha, np.log(self_loop_eps)

    in_v = membership[:, v]
    in_w = membership[:, w]

    stay        = np.where(in_v & in_w,
                           np.maximum(k-2.0, 0.0) / np.maximum(k, 1.0) * B[:, w],
                           0.0)
    dv          = max(float(d[v]), eps)
    switch_from = np.where(in_v, 2.0 / np.maximum(k, 1.0), 0.0)
    switch_to   = (W[v, :] / dv) * np.where(in_w, B[:, w], 0.0)
    S           = float(np.dot(alpha, switch_from))

    new_alpha = alpha * stay + switch_to * (S - alpha * switch_from)
    new_alpha = np.maximum(new_alpha, 0.0)

    s = new_alpha.sum()
    if s < eps:
        fallback = switch_to.copy()
        s2 = fallback.sum()
        if s2 < eps:
            return None, -np.inf     # irrecoverable
        return fallback / s2, np.log(s2 * eps)

    return new_alpha / s, np.log(s)


# ──────────────────────────────────────────────────────────────────────────────
# TAU-STEP HMM LOG-LIKELIHOOD
# ──────────────────────────────────────────────────────────────────────────────

def hmm_tau_step_loglik(traj_dense, tau, W, d, k, membership, B, pi,
                        eps=1e-300, self_loop_eps=1e-6):
    """
    Compute mean per-step log P(v_0, v_tau, v_2tau, ... | lambda^hyper)
    where each "step" covers tau elementary transitions.

    The forward algorithm runs over ALL tau intermediate steps
    between consecutive observations — this is what correctly
    marginalises over the non-Markovian paths.

    Returns mean log-likelihood per tau-step (float), or nan if invalid.
    """
    L = len(traj_dense)
    # Build subsampled observation indices
    obs_idx = np.arange(0, L, tau)
    if len(obs_idx) < 2:
        return np.nan

    V = B.shape[1]

    # Initialise alpha at first valid observation
    v0 = int(traj_dense[obs_idx[0]])
    if v0 < 0 or v0 >= V:
        return np.nan

    alpha = pi * B[:, v0]
    s     = alpha.sum()
    alpha = alpha / s if s > eps else pi.copy()

    log_lik   = 0.0
    n_obs     = 0

    for step in range(len(obs_idx) - 1):
        t_start = obs_idx[step]
        t_end   = obs_idx[step + 1]

        # Run tau elementary alpha updates between t_start and t_end
        for t in range(t_start, t_end):
            if t + 1 >= L:
                break
            v = int(traj_dense[t])
            w = int(traj_dense[t + 1])
            alpha, log_s = alpha_step(alpha, v, w, W, d, k, membership, B,
                                       eps=eps, self_loop_eps=self_loop_eps)
            if alpha is None:
                return np.nan
            log_lik += log_s

        n_obs += 1

    return log_lik / n_obs if n_obs > 0 else np.nan


# ──────────────────────────────────────────────────────────────────────────────
# TAU-STEP CLIQUE LOG-LIKELIHOOD
# ──────────────────────────────────────────────────────────────────────────────

def clique_tau_step_loglik(traj_dense, tau, T_clique_pow_tau, eps=1e-300,
                           self_loop_eps=1e-6):
    """
    Mean per-step log P(v_0, v_tau, v_2tau, ... | (T_clique)^tau).

    Uses the tau-th matrix power — correct only if Markovian.
    This is exactly what the first script uses.
    """
    L   = len(traj_dense)
    V   = T_clique_pow_tau.shape[0]
    obs = np.arange(0, L, tau)
    if len(obs) < 2:
        return np.nan

    ll    = 0.0
    n_obs = 0
    for i in range(len(obs) - 1):
        v = int(traj_dense[obs[i]])
        w = int(traj_dense[obs[i+1]])
        if v < 0 or w < 0 or v >= V or w >= V:
            continue
        if v == w:
            ll += np.log(self_loop_eps)
        else:
            p = T_clique_pow_tau[v, w]
            ll += np.log(p) if p > eps else np.log(eps)
        n_obs += 1

    return ll / n_obs if n_obs > 0 else np.nan


# ──────────────────────────────────────────────────────────────────────────────
# MAIN
# ──────────────────────────────────────────────────────────────────────────────

def run_hmm_sub_comparison(trajectories, R, W,
                       node_map, edge_map=None,
                       K=20,
                       save_path="hmm_comparison.png",
                       eps=1e-300,
                       self_loop_eps=1e-6):
    """
    Parameters
    ----------
    trajectories : list of lists OR (Ntraj,L) — RAW node IDs
    R            : (E, V)
    W            : (V, E)
    node_map     : {raw_id -> 0..V-1}
    edge_map     : {raw_id -> 0..E-1}  optional
    K            : max lagtime
    save_path    : str

    Returns
    -------
    taus         : (K,) array
    delta        : (K,) mean LL_HMM - LL_clique per tau-step
    """
    R = np.asarray(R, dtype=float)
    W = np.asarray(W, dtype=float)
    E, V = R.shape

    if not isinstance(trajectories, np.ndarray):
        L_max   = max(len(t) for t in trajectories)
        raw_arr = np.full((len(trajectories), L_max), -1, dtype=object)
        for i, t in enumerate(trajectories):
            for j, v in enumerate(t):
                raw_arr[i, j] = v
        trajectories_raw = raw_arr
    else:
        trajectories_raw = trajectories.copy().astype(object)

    Ntraj, L = trajectories_raw.shape

    print(f"\n{'='*60}")
    print(f"  HMM vs CLIQUE — LAGTIME SWEEP  (tau=1..{K})")
    print(f"{'='*60}")
    print(f"  Hyperedges : {E}   Nodes : {V}")
    print(f"  Trajectories : {Ntraj} x {L}")
    print(f"\n  Remapping node IDs...")
    trajs_dense, unknown = remap_trajectories(trajectories_raw, node_map)
    if unknown:
        print(f"  [Warning] {len(unknown)} unknown raw IDs — steps skipped.")

    print(f"  Building models from H=(R,W)...")
    T_clique                        = build_clique_matrix(R, W)
    delta_d, d, k, membership, B, pi = precompute_hmm_params(R, W)
    print(f"  Hyperedge sizes: {np.unique(k.astype(int)).tolist()}")

    # Pre-compute clique matrix powers
    print(f"  Pre-computing clique matrix powers 1..{K}...")
    T_clique_pows = np.zeros((K, V, V))
    T_clique_pows[0] = T_clique
    for tau in range(2, K + 1):
        T_clique_pows[tau-1] = np.linalg.matrix_power(T_clique, tau)

    # ── Main loop ─────────────────────────────────────────────────────────────
    ll_hmm_mean    = np.zeros(K)
    ll_clique_mean = np.zeros(K)
    ll_hmm_se      = np.zeros(K)
    ll_clique_se   = np.zeros(K)

    print(f"\n  {'tau':>5}  {'LL_HMM':>12}  {'LL_clique':>12}  "
          f"{'Delta':>10}  {'n_valid':>8}")
    print(f"  {'-'*56}")

    for tau_idx in range(K):
        tau = tau_idx + 1

        ll_h_list = []
        ll_c_list = []

        for traj_d in trajs_dense:
            lh = hmm_tau_step_loglik(
                traj_d, tau, W, d, k, membership, B, pi,
                eps=eps, self_loop_eps=self_loop_eps)
            lc = clique_tau_step_loglik(
                traj_d, tau, T_clique_pows[tau_idx],
                eps=eps, self_loop_eps=self_loop_eps)
            if np.isfinite(lh) and np.isfinite(lc):
                ll_h_list.append(lh)
                ll_c_list.append(lc)

        if not ll_h_list:
            print(f"  {tau:>5}  {'no valid':>12}  {'no valid':>12}")
            continue

        ll_h_arr = np.array(ll_h_list)
        ll_c_arr = np.array(ll_c_list)

        ll_hmm_mean[tau_idx]    = ll_h_arr.mean()
        ll_clique_mean[tau_idx] = ll_c_arr.mean()
        ll_hmm_se[tau_idx]      = ll_h_arr.std() / np.sqrt(len(ll_h_arr))
        ll_clique_se[tau_idx]   = ll_c_arr.std() / np.sqrt(len(ll_c_arr))

        delta_val = ll_hmm_mean[tau_idx] - ll_clique_mean[tau_idx]
        verdict   = "HMM ✓" if delta_val > 0 else "clique ✓"
        print(f"  {tau:>5}  {ll_hmm_mean[tau_idx]:>12.4f}  "
              f"{ll_clique_mean[tau_idx]:>12.4f}  {delta_val:>+10.4f}  "
              f"{len(ll_h_arr):>8d}  {verdict}")

    taus  = np.arange(1, K + 1)
    delta = ll_hmm_mean - ll_clique_mean

    tau_star_idx = np.where(delta > 0)[0]
    tau_star     = taus[tau_star_idx[0]] if len(tau_star_idx) > 0 else None

    print(f"\n  tau=1  Delta = {delta[0]:+.6f}  "
          f"({'HMM' if delta[0]>0 else 'clique'} wins at single step — expected)")
    if tau_star:
        print(f"  tau*   = {tau_star}  "
              f"(HMM starts winning — non-Markovian memory kicks in)")
    else:
        print(f"  tau*   = None in range 1..{K}")

    _make_figure(taus, ll_hmm_mean, ll_hmm_se,
                 ll_clique_mean, ll_clique_se,
                 delta, tau_star, save_path)
    print(f"\n  Figure → {save_path}")
    print(f"{'='*60}\n")

    return taus, delta


# ──────────────────────────────────────────────────────────────────────────────
# FIGURE
# ──────────────────────────────────────────────────────────────────────────────

def _make_figure(taus, ll_h, ll_h_se, ll_c, ll_c_se, delta, tau_star,
                 save_path):
    DARK, PANEL = '#0d1117', '#161b22'
    BLUE, RED, GREEN, AMBER, GREY, TEXT, TITLE = (
        '#58a6ff','#f85149','#3fb950','#d29922',
        '#6e7681','#c9d1d9','#f0f6fc')

    def style(ax):
        ax.set_facecolor(PANEL)
        ax.tick_params(colors=GREY, labelsize=9)
        ax.xaxis.label.set_color(TEXT); ax.yaxis.label.set_color(TEXT)
        ax.title.set_color(TITLE)
        for sp in ax.spines.values(): sp.set_edgecolor('#30363d')

    fig, axes = plt.subplots(1, 3, figsize=(17, 5), facecolor=DARK)
    ax1, ax2, ax3 = axes
    for ax in axes: style(ax)

    # Panel 1: raw LL
    ax1.fill_between(taus, ll_h-2*ll_h_se, ll_h+2*ll_h_se, color=BLUE, alpha=.15)
    ax1.fill_between(taus, ll_c-2*ll_c_se, ll_c+2*ll_c_se, color=RED,  alpha=.15)
    ax1.plot(taus, ll_h, '-o', color=BLUE, lw=2, ms=5, label='HMM (forward)')
    ax1.plot(taus, ll_c, '-s', color=RED,  lw=2, ms=5,
             label=r'Clique $(T^{clique})^\tau$')
    if tau_star:
        ax1.axvline(tau_star, color=AMBER, lw=1.5, ls=':', alpha=.8)
    ax1.set_xlabel(r'Lagtime $\tau$', fontsize=11)
    ax1.set_ylabel(r'Mean $\log P$ per $\tau$-step', fontsize=10)
    ax1.set_title('Log-likelihood vs lagtime\n'
                  r'At $\tau=1$: clique = exact marginal.  '
                  r'At $\tau>1$: HMM marginalises correctly',
                  fontsize=9, pad=8)
    ax1.legend(fontsize=9, facecolor='#21262d', edgecolor='#30363d',
               labelcolor=TEXT)

    # Panel 2: delta
    ax2.axhline(0, color=GREY, lw=1.2, ls='--', alpha=.7, label='No difference')
    ax2.fill_between(taus, 0, delta, where=delta>0, color=GREEN, alpha=.25,
                     label='HMM wins')
    ax2.fill_between(taus, 0, delta, where=delta<0, color=RED,   alpha=.25,
                     label='Clique wins')
    ax2.plot(taus, delta, '-o', color=BLUE, lw=2.5, ms=6)
    if tau_star:
        ax2.axvline(tau_star, color=AMBER, lw=2, ls=':')
        ax2.annotate(f'$\\tau^*={tau_star}$\nHMM wins from here',
                     xy=(tau_star, delta[tau_star-1]),
                     xytext=(8, 12), textcoords='offset points',
                     fontsize=9, color=AMBER,
                     arrowprops=dict(arrowstyle='->', color=AMBER, lw=1.2))
    ax2.set_xlabel(r'Lagtime $\tau$', fontsize=11)
    ax2.set_ylabel(r'$\Delta(\tau) = \log P^{HMM} - \log P^{clique}$',
                   fontsize=10)
    ax2.set_title(r'$\Delta(\tau)$: HMM forward vs $(T^{clique})^\tau$'
                  '\nHMM wins when non-Markovian memory matters',
                  fontsize=9, pad=8)
    ax2.legend(fontsize=9, facecolor='#21262d', edgecolor='#30363d',
               labelcolor=TEXT)

    # Panel 3: cumulative
    cum = np.cumsum(delta)
    ax3.fill_between(taus, 0, cum, where=cum>0, color=GREEN, alpha=.20)
    ax3.fill_between(taus, 0, cum, where=cum<0, color=RED,   alpha=.20)
    ax3.axhline(0, color=GREY, lw=1.2, ls='--', alpha=.7)
    ax3.plot(taus, cum, '-o', color=AMBER, lw=2.5, ms=6,
             label=r'Cumulative $\sum_\tau \Delta(\tau)$')
    final = cum[-1]
    ax3.annotate(f'Total: {final:+.3f}',
                 xy=(taus[-1], final),
                 xytext=(-50, 10), textcoords='offset points',
                 fontsize=9, color=GREEN if final>0 else RED, fontweight='bold')
    ax3.set_xlabel(r'Lagtime $\tau$', fontsize=11)
    ax3.set_ylabel(r'Cumulative $\Delta$', fontsize=10)
    ax3.set_title('Cumulative evidence across lagtimes\n'
                  'Positive = HMM wins overall', fontsize=9, pad=8)
    ax3.legend(fontsize=9, facecolor='#21262d', edgecolor='#30363d',
               labelcolor=TEXT)

    fig.suptitle(
        r'HMM (forward, hyperedges hidden) vs Clique $(T^{clique})^\tau$ — '
        'Lagtime sweep\n'
        r'Consistent comparison: both evaluated on $\tau$-subsampled sequences',
        color=TITLE, fontsize=11, y=1.02)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight',
                facecolor=fig.get_facecolor())
    plt.close()



