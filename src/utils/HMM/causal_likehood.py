"""
hidden_variable_test.py
========================
Test whether the inferred hyperedge e_t carries predictive information
about v_{t+1} BEYOND what v_t alone provides.

THE TEST
--------
For each step t in every trajectory:

  1. Run Viterbi on v_0,...,v_t  →  inferred hyperedge e_hat_t
     (online Viterbi: uses only past observations, causal)

  2. Compute:
     p_clique(t) = T_clique[v_t, v_{t+1}]
         (prediction from v_t alone — the null)

     p_conditioned(t) = P(v_{t+1} | v_t, e_hat_t)
         (prediction from v_t AND inferred hyperedge)

     where P(v_{t+1} | v_t, e) is the EDVW one-step kernel:
       - stay in e:   (|e|-2)/|e|  *  B[e, v_{t+1}]   if v_{t+1} in e
       - switch from e:  2/|e|  *  sum_{e' containing v_{t+1}}
                                    W[v_t, e']/d(v_t) * B[e', v_{t+1}]

  3. Delta(t) = log p_conditioned(t) - log p_clique(t)

If the hyperedge is a REAL hidden variable: Delta(t) > 0 systematically.
If the hyperedge is a SPURIOUS hidden variable: Delta(t) ≈ 0 everywhere.

WHY THIS IS THE RIGHT TEST
--------------------------
- It does not require the HMM to be a correctly specified generative model.
- It directly asks: does knowing e_hat_t help predict the NEXT node?
- It is equivalent to a conditional mutual information test:
    I(v_{t+1} ; e_hat_t | v_t) > 0
- The clique is the correct null: P(v_{t+1}|v_t) = T_clique marginalises
  over all e, so any Delta > 0 is pure gain from the hidden variable.

INPUTS
------
trajectories : list of lists OR (Ntraj, L) — RAW node IDs
R            : (E, V) float ndarray   R[e,v] = gamma_e(v)
W            : (V, E) float ndarray   W[v,e] = omega(e) if v in e else 0
node_map     : dict  {raw_node_id -> 0..V-1}
edge_map     : dict  {raw_edge_id -> 0..E-1}  optional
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
    Ntraj, L = trajectories.shape
    remapped = np.full((Ntraj, L), -1, dtype=np.int32)
    unknown  = set()
    for i in range(Ntraj):
        for j in range(L):
            r = trajectories[i, j]
            if r in node_map:
                remapped[i, j] = node_map[r]
            elif r != -1:
                unknown.add(r)
    return remapped, unknown


# ──────────────────────────────────────────────────────────────────────────────
# ANALYTICAL MODEL
# ──────────────────────────────────────────────────────────────────────────────

def build_clique_matrix(R, W, eps=1e-12):
    delta  = R.sum(axis=1)
    M      = (W * R.T) / np.maximum(delta, eps)
    W_edge = M @ R
    np.fill_diagonal(W_edge, 0.0)
    rs = W_edge.sum(axis=1, keepdims=True)
    rs[rs == 0] = 1.0
    return W_edge / rs


def precompute_params(R, W, eps=1e-12):
    delta      = R.sum(axis=1)
    d          = W.sum(axis=1)
    k          = (W > 0).sum(axis=0).astype(float)
    membership = (W.T > 0)                            # (E, V) bool
    B          = R / np.maximum(delta[:, None], eps)  # (E, V) emission
    omega      = W.max(axis=0)
    pi         = delta * omega
    s          = pi.sum()
    pi        /= s if s > 0 else 1.0
    return delta, d, k, membership, B, pi


# ──────────────────────────────────────────────────────────────────────────────
# EDVW CONDITIONAL PREDICTION  P(w | v, e)
# ──────────────────────────────────────────────────────────────────────────────

def edvw_p_next(v, w, e, W, d, k, membership, B, eps=1e-12):
    """
    P(v_{t+1}=w | v_t=v, e_t=e)  under the EDVW walk.

    Stay:   (k_e - 2)/k_e  *  B[e, w]        if w in e
    Switch: 2/k_e  *  sum_{e': w in e', e'≠e}  W[v,e']/d(v) * B[e',w]
            + 2/k_e  *  W[v,e]/d(v) * B[e,w]  (switch back — possible)
    Actually the EDVW switch picks ANY e' containing v (including e itself
    is excluded only for the stay/switch distinction, not for e' selection).
    Re-reading EDVW: switch picks e' with prob W[v,e']/d(v) for ANY e'
    containing v (e' can equal e, giving a "switch" that stays in same edge).
    Here we implement exactly the EDVW kernel.
    """
    E = W.shape[1]
    V = B.shape[1]

    if v < 0 or w < 0 or v >= V or w >= V or e < 0 or e >= E:
        return eps

    ke = float(k[e])
    if ke < 1:
        return eps

    dv = max(float(d[v]), eps)

    # Stay probability: remain in e, move to w
    p_stay = 0.0
    if ke >= 2 and bool(membership[e, v]) and bool(membership[e, w]) and v != w:
        p_stay = max(ke - 2.0, 0.0) / ke * float(B[e, w])

    # Switch probability: pick e' ~ W[v,e']/d(v), then move to w in e'
    # sum over all e' containing v and w
    p_switch = 0.0
    switch_prob = 2.0 / ke   # total probability of switching
    in_w = membership[:, w]  # (E,) bool
    in_v_col = W[v, :]       # (E,) weights — nonzero iff v in e'
    # P(switch to e') = W[v,e']/d(v)
    # P(then land on w in e') = B[e',w]
    for ep in range(E):
        if in_w[ep] and W[v, ep] > 0 and w != v:
            p_switch += (W[v, ep] / dv) * float(B[ep, w])
    p_switch *= switch_prob

    p_total = p_stay + p_switch
    return max(p_total, eps)


def edvw_p_next_vectorised(v, w, W, d, k, membership, B, eps=1e-12):
    """
    Returns P(v_{t+1}=w | v_t=v, e_t=e) for ALL e simultaneously.
    Shape: (E,)
    """
    E  = W.shape[1]
    V  = B.shape[1]

    if v < 0 or w < 0 or v >= V or w >= V:
        return np.full(E, eps)

    dv    = max(float(d[v]), eps)
    in_v  = membership[:, v]   # (E,) bool — v in e
    in_w  = membership[:, w]   # (E,) bool — w in e

    # ── Stay term per edge e ─────────────────────────────────────────────────
    # P(stay in e, move to w | v, e) = (k_e-2)/k_e * B[e,w]  if v,w in e & v!=w
    stay = np.zeros(E)
    if v != w:
        stay = np.where(
            in_v & in_w,
            np.maximum(k - 2.0, 0.0) / np.maximum(k, 1.0) * B[:, w],
            0.0)

    # ── Switch term per edge e ───────────────────────────────────────────────
    # P(switch | e) = 2/k_e
    # P(switch to e'|e) * P(land on w | e') = W[v,e']/d(v) * B[e',w]
    # This is independent of e (the source edge)!
    switch_to_w = np.sum(W[v, :] / dv * np.where(in_w, B[:, w], 0.0))
    # total switch probability per source edge
    switch = (2.0 / np.maximum(k, 1.0)) * switch_to_w  # (E,)
    # Only non-zero if v in e (can only switch from e if currently in e)
    switch = np.where(in_v, switch, 0.0)

    p = stay + switch
    p = np.maximum(p, eps)
    return p   # (E,)


# ──────────────────────────────────────────────────────────────────────────────
# ONLINE VITERBI (causal — uses only past)
# ──────────────────────────────────────────────────────────────────────────────

def viterbi_online_step(alpha, v, w, W, d, k, membership, B, pi,
                        eps=1e-300):
    """
    Given current belief alpha (posterior over e_t given v_0..v_t),
    and observed transition v -> w, return:
      - e_hat  : argmax_e alpha[e]  (MAP estimate of e_t before seeing w)
      - new_alpha : updated belief after observing w

    alpha is the FORWARD variable (not Viterbi path), but argmax gives
    the MAP state at each step — this is the "online Viterbi" approximation.
    For the predictive test we only need e_hat_t, not the full path.
    """
    E = len(alpha)
    V = B.shape[1]

    # MAP estimate of current hyperedge
    e_hat = int(np.argmax(alpha))

    if v < 0 or w < 0 or v >= V or w >= V:
        return e_hat, alpha   # can't update — return unchanged

    if v == w:
        return e_hat, alpha

    # Standard forward update (same as before)
    in_v        = membership[:, v]
    in_w        = membership[:, w]
    dv          = max(float(d[v]), eps)
    stay        = np.where(in_v & in_w,
                           np.maximum(k-2.0,0.0)/np.maximum(k,1.0)*B[:,w],
                           0.0)
    switch_from = np.where(in_v, 2.0/np.maximum(k,1.0), 0.0)
    switch_to   = (W[v,:]/dv)*np.where(in_w, B[:,w], 0.0)
    S           = float(np.dot(alpha, switch_from))
    new_alpha   = alpha*stay + switch_to*(S - alpha*switch_from)
    new_alpha   = np.maximum(new_alpha, 0.0)
    s           = new_alpha.sum()
    if s < eps:
        new_alpha = pi.copy()
    else:
        new_alpha /= s

    return e_hat, new_alpha


# ──────────────────────────────────────────────────────────────────────────────
# PER-TRAJECTORY DELTA COMPUTATION
# ──────────────────────────────────────────────────────────────────────────────

def compute_delta_trajectory(traj_dense, T_clique, W, d, k,
                              membership, B, pi, eps=1e-300):
    """
    For each step t = 0..T-2:
      1. e_hat_t  = MAP hyperedge from forward belief at time t  (causal)
      2. p_cond   = P(v_{t+1} | v_t, e_hat_t)   [EDVW kernel, vectorised]
      3. p_clique = T_clique[v_t, v_{t+1}]       [null]
      4. delta(t) = log p_cond - log p_clique

    Returns arrays of delta values (one per valid step).
    Also returns e_hat sequence and whether each e_hat was in the
    correct support (v_t in e_hat_t) for diagnostic purposes.
    """
    L = len(traj_dense)
    V = T_clique.shape[0]
    E = len(pi)

    # Initialise forward belief
    v0 = int(traj_dense[0])
    if v0 < 0 or v0 >= V:
        return np.array([]), np.array([]), np.array([])

    alpha = pi * B[:, v0]
    s     = alpha.sum()
    alpha = alpha / s if s > eps else pi.copy()

    deltas      = []
    e_hats      = []
    in_support  = []   # was v_t actually in e_hat_t?

    for t in range(L - 1):
        v = int(traj_dense[t])
        w = int(traj_dense[t + 1])

        if v < 0 or w < 0 or v >= V or w >= V:
            continue
        if v == w:
            continue

        # Step 1: MAP hyperedge at time t (before observing w)
        e_hat = int(np.argmax(alpha))
        e_hats.append(e_hat)
        in_support.append(bool(membership[e_hat, v]))

        # Step 2: P(w | v, e_hat)  — EDVW conditional
        p_vec = edvw_p_next_vectorised(v, w, W, d, k, membership, B, eps=eps)
        p_cond = float(p_vec[e_hat])

        # Step 3: P(w | v) — clique null
        p_clique = max(float(T_clique[v, w]), eps)

        # Step 4: delta
        delta_t = np.log(p_cond) - np.log(p_clique)
        deltas.append(delta_t)

        # Update belief (forward step)
        _, alpha = viterbi_online_step(alpha, v, w, W, d, k,
                                       membership, B, pi, eps=eps)

    return (np.array(deltas),
            np.array(e_hats, dtype=int),
            np.array(in_support, dtype=bool))


# ──────────────────────────────────────────────────────────────────────────────
# MAIN
# ──────────────────────────────────────────────────────────────────────────────

def run_hidden_variable_test(trajectories, R, W,
                             node_map, edge_map=None,
                             save_path="hidden_variable_test.png",
                             eps=1e-300):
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
    all_deltas   : (N_valid_steps,) array of per-step delta values
    support_rate : float — fraction of steps where v_t in e_hat_t
    """
    R = np.asarray(R, dtype=float)
    W = np.asarray(W, dtype=float)
    E, V = R.shape

    if not isinstance(trajectories, np.ndarray):
        L_max = max(len(t) for t in trajectories)
        raw   = np.full((len(trajectories), L_max), -1, dtype=object)
        for i, t in enumerate(trajectories):
            for j, v in enumerate(t):
                raw[i, j] = v
        trajectories_raw = raw
    else:
        trajectories_raw = trajectories.copy().astype(object)

    Ntraj, L = trajectories_raw.shape

    print(f"\n{'='*60}")
    print(f"  HIDDEN VARIABLE TEST")
    print(f"  Does e_hat_t improve prediction of v_{{t+1}} beyond v_t?")
    print(f"{'='*60}")
    print(f"  Hyperedges : {E}   Nodes : {V}")
    print(f"  Trajectories : {Ntraj} x {L}")

    print(f"\n  Remapping node IDs...")
    trajs_dense, unknown = remap_trajectories(trajectories_raw, node_map)
    if unknown:
        print(f"  [Warning] {len(unknown)} unknown raw IDs skipped.")

    print(f"  Building models from H=(R,W)...")
    T_clique                        = build_clique_matrix(R, W)
    delta_d, d, k, membership, B, pi = precompute_params(R, W)
    print(f"  Hyperedge sizes: {np.unique(k.astype(int)).tolist()}")

    # ── Main loop ─────────────────────────────────────────────────────────────
    all_deltas     = []
    all_in_support = []

    print(f"\n  Computing per-step delta(t) = log P(w|v,e_hat) - log P(w|v)...")
    for i, traj_d in enumerate(trajs_dense):
        if i % max(1, Ntraj // 20) == 0:
            print(f"    {i:>7d}/{Ntraj}...", end='\r')

        deltas, _, in_sup = compute_delta_trajectory(
            traj_d, T_clique, W, d, k, membership, B, pi, eps=eps)

        all_deltas.extend(deltas.tolist())
        all_in_support.extend(in_sup.tolist())

    print(f"    {Ntraj}/{Ntraj} done.          ")

    all_deltas     = np.array(all_deltas)
    all_in_support = np.array(all_in_support)

    if len(all_deltas) == 0:
        print("  *** No valid steps. Check node_map. ***")
        return None, None

    # Support rate: fraction of steps where v_t was in the inferred e_hat_t
    support_rate = all_in_support.mean()

    # ── Summary ───────────────────────────────────────────────────────────────
    print(f"\n{'='*60}")
    print(f"  RESULTS")
    print(f"{'='*60}")
    print(f"\n  Total valid steps      : {len(all_deltas)}")
    print(f"  Support rate           : {support_rate*100:.1f}%")
    print(f"  (fraction where v_t ∈ e_hat_t — should be high if belief good)")
    print(f"\n  Mean  Δ(t)             : {all_deltas.mean():+.6f}")
    print(f"  Median Δ(t)            : {np.median(all_deltas):+.6f}")
    print(f"  Std   Δ(t)             : {all_deltas.std():.6f}")
    print(f"  Fraction Δ(t) > 0      : {(all_deltas>0).mean()*100:.1f}%")

    verdict = ("✓ HIDDEN VARIABLE SUPPORTED"
               if all_deltas.mean() > 0
               else "✗ NO ADVANTAGE — hidden variable not predictive")
    print(f"\n  Verdict: {verdict}")

    # Stratify by support
    d_sup   = all_deltas[all_in_support]
    d_nosup = all_deltas[~all_in_support]
    if len(d_sup) > 0:
        print(f"\n  Δ when v_t ∈ e_hat_t      : {d_sup.mean():+.6f}  "
              f"(n={len(d_sup)})")
    if len(d_nosup) > 0:
        print(f"  Δ when v_t ∉ e_hat_t      : {d_nosup.mean():+.6f}  "
              f"(n={len(d_nosup)})  ← belief not yet converged")

    _make_figure(all_deltas, all_in_support, support_rate, save_path)
    print(f"\n  Figure → {save_path}")
    print(f"{'='*60}\n")

    return all_deltas, support_rate


# ──────────────────────────────────────────────────────────────────────────────
# FIGURE
# ──────────────────────────────────────────────────────────────────────────────

def _make_figure(all_deltas, all_in_support, support_rate, save_path):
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

    # Panel 1: full distribution of delta
    bins = np.linspace(np.percentile(all_deltas,0.5),
                       np.percentile(all_deltas,99.5), 60)
    ax1.axvline(0, color=GREY, lw=1.5, ls='--', alpha=.7, label='Null: no gain')
    ax1.axvline(all_deltas.mean(), color=AMBER, lw=2,
                label=f'Mean = {all_deltas.mean():+.4f}')
    pos = all_deltas[all_deltas>0]; neg = all_deltas[all_deltas<=0]
    if len(pos): ax1.hist(pos, bins=bins, color=GREEN, alpha=.6,
                          label=f'Δ>0: {len(pos)/len(all_deltas)*100:.1f}%')
    if len(neg): ax1.hist(neg, bins=bins, color=RED,   alpha=.6,
                          label=f'Δ≤0: {len(neg)/len(all_deltas)*100:.1f}%')
    ax1.set_xlabel(r'$\Delta(t) = \log P(v_{t+1}|v_t,\hat{e}_t) - \log P(v_{t+1}|v_t)$',
                   fontsize=9)
    ax1.set_ylabel('Count', fontsize=10)
    ax1.set_title('All steps\n'
                  r'$\Delta>0$ → inferred hyperedge improves prediction',
                  fontsize=10, pad=8)
    ax1.legend(fontsize=8, facecolor='#21262d', edgecolor='#30363d',
               labelcolor=TEXT)

    # Panel 2: stratified by support (v_t in e_hat_t or not)
    d_sup   = all_deltas[all_in_support]
    d_nosup = all_deltas[~all_in_support]
    ax2.axvline(0, color=GREY, lw=1.5, ls='--', alpha=.7)
    if len(d_sup):
        ax2.hist(d_sup, bins=bins, color=BLUE, alpha=.7,
                 label=f'v_t ∈ ê_t  ({support_rate*100:.0f}%)\n'
                       f'mean={d_sup.mean():+.4f}')
    if len(d_nosup):
        ax2.hist(d_nosup, bins=bins, color=AMBER, alpha=.6,
                 label=f'v_t ∉ ê_t  ({(1-support_rate)*100:.0f}%)\n'
                       f'mean={d_nosup.mean():+.4f}')
    ax2.axvline(d_sup.mean() if len(d_sup) else 0,
                color=BLUE, lw=2, ls='-')
    ax2.set_xlabel(r'$\Delta(t)$', fontsize=10)
    ax2.set_ylabel('Count', fontsize=10)
    ax2.set_title('Stratified by belief support\n'
                  r'When $v_t \in \hat{e}_t$: belief has converged → Δ should be largest',
                  fontsize=10, pad=8)
    ax2.legend(fontsize=8, facecolor='#21262d', edgecolor='#30363d',
               labelcolor=TEXT)

    # Panel 3: cumulative mean delta over steps (convergence diagnostic)
    # Plot running mean of delta to show it stabilises above 0
    n_plot = min(len(all_deltas), 5000)
    idx    = np.random.choice(len(all_deltas), n_plot, replace=False)
    sample = all_deltas[idx]
    # Sort for CDF
    sorted_d = np.sort(all_deltas)
    cdf      = np.arange(1, len(sorted_d)+1) / len(sorted_d)
    ax3.fill_betweenx(cdf, 0, sorted_d, where=sorted_d>0,
                      color=GREEN, alpha=.2, label='HMM gains')
    ax3.fill_betweenx(cdf, sorted_d, 0, where=sorted_d<0,
                      color=RED,   alpha=.2, label='Clique gains')
    ax3.plot(sorted_d, cdf, color=BLUE, lw=2)
    ax3.axvline(0,                color=GREY,  lw=1.2, ls='--', alpha=.7)
    ax3.axvline(all_deltas.mean(),color=AMBER, lw=1.8,
                label=f'Mean={all_deltas.mean():+.4f}')
    frac = (all_deltas>0).mean()
    ax3.axhline(1-frac, color=GREEN, lw=1.2, ls=':',
                label=f'Δ>0 in {frac*100:.1f}% of steps')
    ax3.set_xlabel(r'$\Delta(t)$', fontsize=10)
    ax3.set_ylabel('CDF', fontsize=10)
    ax3.set_title('CDF of per-step Δ\n'
                  'Mass right of 0 = fraction of steps where HMM helps',
                  fontsize=10, pad=8)
    ax3.legend(fontsize=8, facecolor='#21262d', edgecolor='#30363d',
               labelcolor=TEXT)

    verdict = ("SUPPORTED" if all_deltas.mean() > 0 else "NOT SUPPORTED")
    col     = GREEN if all_deltas.mean() > 0 else RED
    fig.suptitle(
        f'Hidden Variable Test — Does $\\hat{{e}}_t$ improve prediction of $v_{{t+1}}$?\n'
        f'$\\Delta(t) = \\log P(v_{{t+1}}|v_t,\\hat{{e}}_t) - \\log P(v_{{t+1}}|v_t)$'
        f'   →   Mean $\\Delta = {all_deltas.mean():+.4f}$   '
        f'[{verdict}]',
        color=col, fontsize=11, y=1.02)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight',
                facecolor=fig.get_facecolor())
    plt.close()





