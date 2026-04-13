"""
likelihood_comparison.py
========================
Compare the log-likelihood of held-out EDVW trajectories under two models:
  1. EDVW hypergraph walk  — uses the pre-estimated (K, N, N) list of
                             transition matrices directly (no matrix power)
  2. Clique walk           — uses (T_clique)^tau  (matrix power, Markovian)
 
INPUTS
------
T_hyper  : (K, N, N) ndarray
    T_hyper[tau-1] = empirical transition matrix estimated from MC at lagtime tau
    (tau runs from 1 to K)
T_clique : (N, N) ndarray
    One-step clique transition matrix.  T_clique^tau is used at lagtime tau.
trajectories : (Ntraj, L) ndarray of int
    Each row is one walker trajectory of length L on the node state space.
    Node indices must be consistent with the rows/cols of T_hyper and T_clique.
save_path : str
    Where to save the output figure.
 
USAGE (from another script or notebook)
-----------------------------------------
    from likelihood_comparison import run_comparison
    run_comparison(T_hyper, T_clique, trajectories, save_path="comparison.png")
 
Or run standalone with synthetic data:
    python likelihood_comparison.py
"""
 
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from numpy.linalg import matrix_power 
 
# ──────────────────────────────────────────────────────────────────────────────
# CORE FUNCTION
# ──────────────────────────────────────────────────────────────────────────────
 
def run_MLE_comparison(T_hyper, T_clique, trajectories, save_path="comparison.png",
                   eps=1e-12):
    """
    Parameters
    ----------
    T_hyper      : (K, N, N) ndarray — estimated matrices at lagtimes 1..K
    T_clique     : (N, N) ndarray    — one-step clique matrix
    trajectories : (Ntraj, L) ndarray of int — walker trajectories
    save_path    : str
    eps          : float — floor for log to avoid log(0)
 
    Returns
    -------
    taus         : (K,) array of lagtimes
    delta        : (K,) array of mean log-likelihood differences per step
    """
 
    T_hyper     = np.asarray(T_hyper,     dtype=float)   # (K, N, N)
    T_clique    = np.asarray(T_clique,    dtype=float)   # (N, N)
    trajectories= np.asarray(trajectories, dtype=int)    # (Ntraj, L)
 
    K = T_hyper.shape[0]        # number of lagtimes
    Ntraj, L = trajectories.shape
 
    print(f"\n{'='*60}")
    print(f"  LIKELIHOOD COMPARISON — EDVW vs Clique")
    print(f"{'='*60}")
    print(f"  Lagtimes        : 1 .. {K}")
    print(f"  Nodes           : {T_hyper.shape[1]}")
    print(f"  Trajectories    : {Ntraj}  x  {L} steps")
 
    # Pre-compute clique matrix powers T_clique^tau for tau = 1..K
    print(f"\n  Pre-computing clique matrix powers...")
    T_clique_pow = np.zeros((K, T_clique.shape[0], T_clique.shape[1]))
    for tau in range(1, K + 1):
        T_clique_pow[tau - 1] = np.linalg.matrix_power(T_clique, tau)
 
    # ── Main loop over lagtimes ───────────────────────────────────────────────
    ll_hyper_mean  = np.zeros(K)   # mean log-likelihood per transition
    ll_clique_mean = np.zeros(K)
    ll_hyper_se    = np.zeros(K)   # standard error across trajectories
    ll_clique_se   = np.zeros(K)
 
    print(f"\n  {'tau':>5}  {'LL_hyper':>12}  {'LL_clique':>12}  {'Delta':>10}  {'n_trans':>8}")
    print(f"  {'-'*55}")
 
    for tau_idx in range(K):
        tau = tau_idx + 1
 
        Th = T_hyper[tau_idx]           # (N, N)  — just index, no power
        Tc = T_clique_pow[tau_idx]      # (N, N)  — matrix power
 
        # Collect per-trajectory log-likelihoods
        ll_h_traj = []
        ll_c_traj = []
 
        for traj in trajectories:
            # Build sub-sequence at lagtime tau: (v_0, v_tau, v_2tau, ...)
            steps = np.arange(0, L - tau, tau)
            if len(steps) < 1:
                continue
 
            sources = traj[steps]
            targets = traj[steps + tau]
 
            # Log-likelihood: sum over transitions
            p_h = np.clip(Th[sources, targets], eps, 1.0)
            p_c = np.clip(Tc[sources, targets], eps, 1.0)
 
            ll_h = np.sum(np.log(p_h)) / len(steps)   # per transition
            ll_c = np.sum(np.log(p_c)) / len(steps)
 
            ll_h_traj.append(ll_h)
            ll_c_traj.append(ll_c)
 
        ll_h_arr = np.array(ll_h_traj)
        ll_c_arr = np.array(ll_c_traj)
 
        ll_hyper_mean[tau_idx]  = ll_h_arr.mean()
        ll_clique_mean[tau_idx] = ll_c_arr.mean()
        ll_hyper_se[tau_idx]    = ll_h_arr.std() / np.sqrt(len(ll_h_arr))
        ll_clique_se[tau_idx]   = ll_c_arr.std() / np.sqrt(len(ll_c_arr))
 
        delta = ll_hyper_mean[tau_idx] - ll_clique_mean[tau_idx]
        n_trans = len(ll_h_traj) * (L // tau - 1)
 
        verdict = "hyper ✓" if delta > 0 else "clique ✓"
        print(f"  {tau:>5}  {ll_hyper_mean[tau_idx]:>12.4f}  "
              f"{ll_clique_mean[tau_idx]:>12.4f}  {delta:>+10.4f}  "
              f"{n_trans:>8d}  {verdict}")
 
    taus  = np.arange(1, K + 1)
    delta = ll_hyper_mean - ll_clique_mean
 
    # ── Figure ────────────────────────────────────────────────────────────────
    print(f"\n  Generating figure → {save_path}")
    _make_figure(taus, ll_hyper_mean, ll_hyper_se,
                 ll_clique_mean, ll_clique_se,
                 delta, save_path)
 
    print(f"\n{'='*60}")
    print(f"  DONE.")
    print(f"  Delta > 0 at all tau  : {np.all(delta > 0)}")
    print(f"  Max delta             : {delta.max():.4f}  at tau={taus[delta.argmax()]}")
    print(f"  Delta at tau=1        : {delta[0]:+.4f}")
    print(f"{'='*60}\n")
 
    return taus, delta
 
 
# ──────────────────────────────────────────────────────────────────────────────
# FIGURE
# ──────────────────────────────────────────────────────────────────────────────
 
def _make_figure(taus, ll_h, ll_h_se, ll_c, ll_c_se, delta, save_path):
 
    DARK_BG  = '#0d1117'
    PANEL_BG = '#161b22'
    BLUE     = '#58a6ff'
    RED      = '#f85149'
    GREEN    = '#3fb950'
    AMBER    = '#d29922'
    GREY     = '#6e7681'
    TEXT     = '#c9d1d9'
    TITLE    = '#f0f6fc'
 
    def style(ax):
        ax.set_facecolor(PANEL_BG)
        ax.tick_params(colors=GREY, labelsize=9)
        ax.xaxis.label.set_color(TEXT)
        ax.yaxis.label.set_color(TEXT)
        ax.title.set_color(TITLE)
        for sp in ax.spines.values():
            sp.set_edgecolor('#30363d')
 
    fig, axes = plt.subplots(1, 3, figsize=(17, 5), facecolor=DARK_BG)
    ax1, ax2, ax3 = axes
    for ax in axes:
        style(ax)
 
    # ── Panel 1: raw log-likelihoods ─────────────────────────────────────────
    ax1.fill_between(taus, ll_h - 2*ll_h_se, ll_h + 2*ll_h_se,
                     color=BLUE, alpha=0.15)
    ax1.fill_between(taus, ll_c - 2*ll_c_se, ll_c + 2*ll_c_se,
                     color=RED, alpha=0.15)
    ax1.plot(taus, ll_h, '-o', color=BLUE, lw=2, ms=5,
             label='EDVW hypergraph')
    ax1.plot(taus, ll_c, '-s', color=RED,  lw=2, ms=5,
             label='Clique walk')
 
    ax1.set_xlabel('Lagtime $\\tau$', fontsize=11)
    ax1.set_ylabel('Mean log-likelihood per transition', fontsize=10)
    ax1.set_title('Log-likelihood vs lagtime\n(shading = ±2 SE across trajectories)',
                  fontsize=10, pad=8)
    ax1.legend(fontsize=9, facecolor='#21262d', edgecolor='#30363d',
               labelcolor=TEXT)
 
    # ── Panel 2: delta = LL_hyper - LL_clique ────────────────────────────────
    ax2.axhline(0, color=GREY, lw=1.2, ls='--', alpha=0.7,
                label='No difference')
    ax2.fill_between(taus, 0, delta,
                     where=delta > 0, color=GREEN, alpha=0.25,
                     label='Hypergraph wins')
    ax2.fill_between(taus, 0, delta,
                     where=delta < 0, color=RED,   alpha=0.25,
                     label='Clique wins')
    ax2.plot(taus, delta, '-o', color=GREEN, lw=2.5, ms=6)
 
    # annotate tau* (where delta is max)
    tau_star = taus[delta.argmax()]
    ax2.axvline(tau_star, color=AMBER, lw=1.5, ls=':', alpha=0.8)
    ax2.annotate(f'$\\tau^*={tau_star}$',
                 xy=(tau_star, delta.max()),
                 xytext=(6, -14), textcoords='offset points',
                 fontsize=9, color=AMBER)
 
    ax2.set_xlabel('Lagtime $\\tau$', fontsize=11)
    ax2.set_ylabel('$\\Delta(\\tau) = LL_{\\rm hyper} - LL_{\\rm clique}$',
                   fontsize=10)
    ax2.set_title('Log-likelihood gap $\\Delta(\\tau)$\n'
                  '(> 0 → hypergraph better explains the trajectory)',
                  fontsize=10, pad=8)
    ax2.legend(fontsize=9, facecolor='#21262d', edgecolor='#30363d',
               labelcolor=TEXT)
 
    # ── Panel 3: cumulative evidence ─────────────────────────────────────────
    cumulative = np.cumsum(delta)
    ax3.fill_between(taus, 0, cumulative,
                     where=cumulative > 0, color=GREEN, alpha=0.20)
    ax3.fill_between(taus, 0, cumulative,
                     where=cumulative < 0, color=RED,   alpha=0.20)
    ax3.axhline(0, color=GREY, lw=1.2, ls='--', alpha=0.7)
    ax3.plot(taus, cumulative, '-o', color=AMBER, lw=2.5, ms=6,
             label='Cumulative $\\sum_\\tau \\Delta(\\tau)$')
 
    final = cumulative[-1]
    col   = GREEN if final > 0 else RED
    ax3.annotate(f'Total: {final:+.3f}',
                 xy=(taus[-1], final),
                 xytext=(-60, 10), textcoords='offset points',
                 fontsize=9, color=col, fontweight='bold')
 
    ax3.set_xlabel('Lagtime $\\tau$', fontsize=11)
    ax3.set_ylabel('Cumulative $\\Delta$', fontsize=10)
    ax3.set_title('Cumulative log-likelihood gap\n'
                  '(positive slope = sustained hypergraph advantage)',
                  fontsize=10, pad=8)
    ax3.legend(fontsize=9, facecolor='#21262d', edgecolor='#30363d',
               labelcolor=TEXT)
 
    fig.suptitle(
        'EDVW Hypergraph vs Clique Walk — Log-Likelihood Comparison\n'
        r'$\Delta(\tau)>0$: observed trajectory better explained by '
        r'hypergraph group structure than by clique projection',
        color=TITLE, fontsize=11, y=1.02)
 
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight',
                facecolor=fig.get_facecolor())
    plt.close()
 


