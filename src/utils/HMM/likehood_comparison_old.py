"""
hmm_likelihood_comparison.py
=============================
Compare log P(v_0,...,v_T | lambda^hyper) vs log P(v_0,...,v_T | T^clique)
as a function of trajectory length T.

KEY INSIGHT
-----------
At T=1 (single step), the clique IS the correct marginal of the EDVW walk,
so the HMM loses or ties.  As T grows, the HMM accumulates evidence about
which hyperedge the walker is in — group memory compounds over time.
The crossover T* where Delta(T) = 0 is your empirical tau*.

WHAT IS COMPUTED
----------------
For each trajectory of length L, we compute at every prefix length T=1..L:

    ll_hyper(T)  = log P(v_0,...,v_T | lambda^hyper)   [forward algorithm]
    ll_clique(T) = sum_{t=0}^{T-1} log T_clique[v_t, v_{t+1}]

    Delta(T)     = ll_hyper(T) - ll_clique(T)           [NOT normalised]
    Delta_per_step(T) = Delta(T) / T                    [normalised]

We plot the mean Delta(T) and Delta_per_step(T) across all trajectories.

INPUTS
------
trajectories : list of lists OR (Ntraj, L)  — RAW node IDs
R            : (E, V) float ndarray
W            : (V, E) float ndarray
node_map     : dict  {raw_node_id -> 0..V-1}
edge_map     : dict  {raw_edge_id -> 0..E-1}  (optional)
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
        L_max = max(len(t) for t in trajectories)
        raw   = np.full((len(trajectories), L_max), -1, dtype=object)
        for i, t in enumerate(trajectories):
            for j, v in enumerate(t):
                raw[i, j] = v
        trajectories = raw

    Ntraj, L  = trajectories.shape
    remapped  = np.full((Ntraj, L), -1, dtype=np.int32)
    unknown   = set()
    for i in range(Ntraj):
        for j in range(L):
            raw = trajectories[i, j]
            if raw in node_map:
                remapped[i, j] = node_map[raw]
            else:
                if raw != -1:
                    unknown.add(raw)
    return remapped, unknown


# ──────────────────────────────────────────────────────────────────────────────
# ANALYTICAL MODEL CONSTRUCTION
# ──────────────────────────────────────────────────────────────────────────────

def build_clique_matrix(R, W, eps=1e-12):
    delta  = R.sum(axis=1)
    M      = (W * R.T) / np.maximum(delta, eps)
    W_edge = M @ R
    np.fill_diagonal(W_edge, 0.0)
    rs = W_edge.sum(axis=1, keepdims=True)
    rs[rs == 0] = 1.0
    return W_edge / rs


def precompute_hmm_params(R, W, eps=1e-12):
    delta      = R.sum(axis=1)
    d          = W.sum(axis=1)
    k          = (W > 0).sum(axis=0).astype(float)
    membership = (W.T > 0)
    B          = R / np.maximum(delta[:, None], eps)
    omega      = W.max(axis=0)
    pi         = delta * omega
    s          = pi.sum()
    pi        /= s if s > 0 else 1.0
    return delta, d, k, membership, B, pi


# ──────────────────────────────────────────────────────────────────────────────
# FORWARD ALGORITHM — returns cumulative log-likelihood at every step
# ──────────────────────────────────────────────────────────────────────────────

def forward_cumulative(traj_dense, R, W, delta, d, k,
                       membership, B, pi,
                       eps=1e-300, self_loop_eps=1e-6):
    """
    Returns
    -------
    ll_cumulative : (T,) float array
        ll_cumulative[t] = log P(v_0,...,v_t | lambda^hyper)
        i.e. the log-likelihood of the prefix of length t+1.
        ll_cumulative[0] = log P(v_0) = 0  (uniform start convention)
    Returns None if the trajectory is irrecoverable.
    """
    # Strip leading unknowns
    start = 0
    while start < len(traj_dense) and traj_dense[start] < 0:
        start += 1
    traj = traj_dense[start:]
    T    = len(traj)
    if T < 2:
        return None

    E = R.shape[0]
    V = R.shape[1]

    v0    = int(traj[0])
    if v0 < 0 or v0 >= V:
        return None

    alpha   = pi * B[:, v0]
    s       = alpha.sum()
    alpha   = alpha / s if s > eps else pi.copy()

    log_lik    = 0.0
    cumulative = [0.0]          # ll at t=0 is 0 by convention

    for t in range(T - 1):
        v = int(traj[t])
        w = int(traj[t + 1])

        if v < 0 or w < 0 or v >= V or w >= V:
            # Unknown node — skip step, carry alpha forward unchanged
            cumulative.append(log_lik)
            continue

        if v == w:
            log_lik += np.log(self_loop_eps)
            cumulative.append(log_lik)
            continue

        in_v = membership[:, v]
        in_w = membership[:, w]

        stay        = np.where(in_v & in_w,
                               np.maximum(k-2.0,0.0)/np.maximum(k,1.0)*B[:,w],
                               0.0)
        dv          = max(float(d[v]), eps)
        switch_from = np.where(in_v, 2.0/np.maximum(k,1.0), 0.0)
        switch_to   = (W[v,:]/dv) * np.where(in_w, B[:,w], 0.0)
        S           = float(np.dot(alpha, switch_from))

        new_alpha = alpha*stay + switch_to*(S - alpha*switch_from)
        new_alpha = np.maximum(new_alpha, 0.0)

        s = new_alpha.sum()
        if s < eps:
            fallback = switch_to.copy()
            s2 = fallback.sum()
            if s2 < eps:
                return None          # irrecoverable
            new_alpha = fallback / s2
            log_lik  += np.log(s2 * eps)
        else:
            log_lik  += np.log(s)
            new_alpha = new_alpha / s

        alpha = new_alpha
        cumulative.append(log_lik)

    return np.array(cumulative)   # length T  (indices 0..T-1)


# ──────────────────────────────────────────────────────────────────────────────
# CLIQUE — cumulative log-likelihood at every step
# ──────────────────────────────────────────────────────────────────────────────

def clique_cumulative(traj_dense, T_clique, eps=1e-300, self_loop_eps=1e-6):
    """
    Returns (T,) array of cumulative log P(v_0,...,v_t | T_clique).
    Returns None if irrecoverable.
    """
    start = 0
    while start < len(traj_dense) and traj_dense[start] < 0:
        start += 1
    traj = traj_dense[start:]
    T    = len(traj)
    if T < 2:
        return None

    V          = T_clique.shape[0]
    log_lik    = 0.0
    cumulative = [0.0]

    for t in range(T - 1):
        v, w = int(traj[t]), int(traj[t+1])
        if v < 0 or w < 0:
            cumulative.append(log_lik)
            continue
        if v >= V or w >= V:
            return None
        if v == w:
            log_lik += np.log(self_loop_eps)
        else:
            p = T_clique[v, w]
            log_lik += np.log(p) if p > eps else np.log(eps)
        cumulative.append(log_lik)

    return np.array(cumulative)


# ──────────────────────────────────────────────────────────────────────────────
# MAIN
# ──────────────────────────────────────────────────────────────────────────────

def run_hmm_comparison(trajectories, R, W,
                       node_map, edge_map=None,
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
    save_path    : str

    Returns
    -------
    T_vals       : (L,) array of trajectory lengths
    delta_mean   : (L,) mean Delta(T)       across trajectories
    delta_ps_mean: (L,) mean Delta(T)/T     per-step normalised
    """
    R = np.asarray(R, dtype=float)
    W = np.asarray(W, dtype=float)
    E, V = R.shape

    # Convert to array of raw values
    if not isinstance(trajectories, np.ndarray):
        L_max = max(len(t) for t in trajectories)
        raw_arr = np.full((len(trajectories), L_max), -1, dtype=object)
        for i, t in enumerate(trajectories):
            for j, v in enumerate(t):
                raw_arr[i, j] = v
        trajectories_raw = raw_arr
    else:
        trajectories_raw = trajectories.copy().astype(object)

    Ntraj, L = trajectories_raw.shape

    print(f"\n{'='*60}")
    print(f"  HMM LIKELIHOOD vs TRAJECTORY LENGTH")
    print(f"{'='*60}")
    print(f"  Hyperedges (hidden states) : {E}")
    print(f"  Nodes      (observations)  : {V}")
    print(f"  Trajectories               : {Ntraj} x {L}")

    # Remap
    print(f"\n  Remapping node IDs via node_map ({len(node_map)} entries)...")
    trajs_dense, unknown = remap_trajectories(trajectories_raw, node_map)
    if unknown:
        print(f"  [Warning] {len(unknown)} unknown raw IDs — steps skipped.")

    # Build models
    print(f"  Building models from H=(R,W)...")
    T_clique                        = build_clique_matrix(R, W)
    delta, d, k, membership, B, pi = precompute_hmm_params(R, W)
    print(f"  Hyperedge sizes: {np.unique(k.astype(int)).tolist()}")

    # Compute cumulative log-likelihoods
    print(f"\n  Computing cumulative log-likelihoods for each prefix T=1..{L}...")

    # We'll store Delta(T) for every trajectory at every T
    # Use a list of arrays (trajectories may differ in valid length)
    all_delta    = []     # each element: (T,) array of Delta(T)
    all_delta_ps = []     # each element: (T,) array of Delta(T)/T
    n_invalid    = 0

    for i in range(Ntraj):
        if i % max(1, Ntraj // 20) == 0:
            print(f"    {i:>7d}/{Ntraj}...", end='\r')

        traj_d = trajs_dense[i]

        ll_h = forward_cumulative(traj_d, R, W, delta, d, k,
                                  membership, B, pi,
                                  eps=eps, self_loop_eps=self_loop_eps)
        ll_c = clique_cumulative(traj_d, T_clique,
                                 eps=eps, self_loop_eps=self_loop_eps)

        if ll_h is None or ll_c is None:
            n_invalid += 1
            continue

        # Align lengths (should be equal, but guard anyway)
        min_T = min(len(ll_h), len(ll_c))
        ll_h  = ll_h[:min_T]
        ll_c  = ll_c[:min_T]

        d_arr    = ll_h - ll_c                                  # Delta(T)
        T_arr    = np.arange(1, min_T + 1, dtype=float)
        d_ps_arr = d_arr / T_arr                                # Delta(T)/T

        all_delta.append(d_arr)
        all_delta_ps.append(d_ps_arr)

    print(f"    {Ntraj}/{Ntraj} done.          ")
    print(f"  Valid trajectories : {len(all_delta)}/{Ntraj}")
    if n_invalid:
        print(f"  Invalid (skipped)  : {n_invalid}")

    if not all_delta:
        print("  *** No valid trajectories. Check node_map. ***")
        return None, None, None

    # Aggregate: mean and std at each T, weighted by number of trajectories
    # that reached that length
    L_common = min(len(d) for d in all_delta)
    mat_d    = np.array([d[:L_common] for d in all_delta])     # (Ntraj_valid, L_common)
    mat_dps  = np.array([d[:L_common] for d in all_delta_ps])

    T_vals       = np.arange(1, L_common + 1)
    delta_mean   = mat_d.mean(axis=0)
    delta_std    = mat_d.std(axis=0)
    delta_se     = delta_std / np.sqrt(len(mat_d))
    dps_mean     = mat_dps.mean(axis=0)
    dps_se       = mat_dps.std(axis=0) / np.sqrt(len(mat_dps))

    # Find crossover T*
    crossover = np.where(delta_mean > 0)[0]
    T_star    = T_vals[crossover[0]] if len(crossover) > 0 else None

    print(f"\n  Delta(T=1)       = {delta_mean[0]:+.6f}  "
          f"({'HMM' if delta_mean[0]>0 else 'Clique'} wins at single step)")
    print(f"  Delta(T={L_common:3d})    = {delta_mean[-1]:+.6f}")
    if T_star is not None:
        print(f"  Crossover T*     = {T_star}  "
              f"(HMM starts winning at this trajectory length)")
    else:
        print(f"  Crossover T*     = None  (HMM never wins in this range)")

    _make_figure(T_vals, delta_mean, delta_se, dps_mean, dps_se,
                 T_star, save_path)
    print(f"\n  Figure saved → {save_path}")
    print(f"{'='*60}\n")

    return T_vals, delta_mean, dps_mean


# ──────────────────────────────────────────────────────────────────────────────
# FIGURE
# ──────────────────────────────────────────────────────────────────────────────

def _make_figure(T_vals, delta_mean, delta_se, dps_mean, dps_se,
                 T_star, save_path):
    DARK = '#0d1117'; PANEL = '#161b22'
    BLUE,RED,GREEN,AMBER,GREY,TEXT,TITLE = (
        '#58a6ff','#f85149','#3fb950','#d29922',
        '#6e7681','#c9d1d9','#f0f6fc')

    def style(ax):
        ax.set_facecolor(PANEL)
        ax.tick_params(colors=GREY, labelsize=9)
        ax.xaxis.label.set_color(TEXT); ax.yaxis.label.set_color(TEXT)
        ax.title.set_color(TITLE)
        for sp in ax.spines.values(): sp.set_edgecolor('#30363d')

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5), facecolor=DARK)
    for ax in [ax1, ax2]: style(ax)

    # ── Panel 1: cumulative Delta(T) ─────────────────────────────────────────
    ax1.axhline(0, color=GREY, lw=1.5, ls='--', alpha=0.7, label='No difference')
    ax1.fill_between(T_vals, delta_mean - 2*delta_se, delta_mean + 2*delta_se,
                     color=BLUE, alpha=0.15)
    ax1.fill_between(T_vals, 0, delta_mean,
                     where=delta_mean > 0, color=GREEN, alpha=0.25,
                     label='HMM wins')
    ax1.fill_between(T_vals, 0, delta_mean,
                     where=delta_mean < 0, color=RED,   alpha=0.25,
                     label='Clique wins')
    ax1.plot(T_vals, delta_mean, color=BLUE, lw=2.5, label='Mean Δ(T)')

    if T_star is not None:
        ax1.axvline(T_star, color=AMBER, lw=2, ls=':')
        ax1.annotate(f'$T^* = {T_star}$\nHMM takes over',
                     xy=(T_star, delta_mean[T_star-1]),
                     xytext=(12, -20), textcoords='offset points',
                     fontsize=9, color=AMBER,
                     arrowprops=dict(arrowstyle='->', color=AMBER, lw=1.2))

    ax1.set_xlabel('Trajectory length $T$', fontsize=11)
    ax1.set_ylabel('$\\Delta(T) = \\log P^{HMM} - \\log P^{clique}$', fontsize=10)
    ax1.set_title('Cumulative log-likelihood gap $\\Delta(T)$\n'
                  'Clique wins at short $T$, HMM accumulates evidence over time',
                  fontsize=10, pad=8)
    ax1.legend(fontsize=9, facecolor='#21262d', edgecolor='#30363d',
               labelcolor=TEXT)

    # ── Panel 2: per-step Delta(T)/T ─────────────────────────────────────────
    ax2.axhline(0, color=GREY, lw=1.5, ls='--', alpha=0.7, label='No difference')
    ax2.fill_between(T_vals, dps_mean - 2*dps_se, dps_mean + 2*dps_se,
                     color=BLUE, alpha=0.15)
    ax2.fill_between(T_vals, 0, dps_mean,
                     where=dps_mean > 0, color=GREEN, alpha=0.25,
                     label='HMM wins per step')
    ax2.fill_between(T_vals, 0, dps_mean,
                     where=dps_mean < 0, color=RED,   alpha=0.25,
                     label='Clique wins per step')
    ax2.plot(T_vals, dps_mean, color=BLUE, lw=2.5, label='Mean Δ(T)/T')

    if T_star is not None:
        ax2.axvline(T_star, color=AMBER, lw=2, ls=':',
                    label=f'$T^* = {T_star}$')

    ax2.set_xlabel('Trajectory length $T$', fontsize=11)
    ax2.set_ylabel('$\\Delta(T)/T$ (per step)', fontsize=10)
    ax2.set_title('Per-step log-likelihood gap $\\Delta(T)/T$\n'
                  'Converges to asymptotic advantage of HMM memory',
                  fontsize=10, pad=8)
    ax2.legend(fontsize=9, facecolor='#21262d', edgecolor='#30363d',
               labelcolor=TEXT)

    fig.suptitle(
        'HMM vs Clique — Log-Likelihood as Function of Trajectory Length\n'
        r'At $T=1$: clique = correct marginal.  '
        r'At $T > T^*$: HMM group memory dominates.',
        color=TITLE, fontsize=11, y=1.02)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight',
                facecolor=fig.get_facecolor())
    plt.close()

