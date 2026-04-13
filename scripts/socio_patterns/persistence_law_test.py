"""
persistence_law_test.py
========================
Test the EDVW group persistence law on SocioPatterns RFID data.

INPUT FORMAT (SocioPatterns standard):
    Space-separated file with lines:  t  i  j
    - t : timestamp in seconds
    - i, j : anonymous person IDs in face-to-face contact during [t-20s, t]

USAGE:
    python persistence_law_test.py --data contacts.dat

DOWNLOADS (free, no login required):
    Conference HT09  : http://www.sociopatterns.org/datasets/hypertext-2009-dynamic-contact-network/
    Hospital LH10    : http://www.sociopatterns.org/datasets/hospital-ward-dynamic-contact-network/
    Primary school   : http://www.sociopatterns.org/datasets/primary-school-temporal-network/
    High school 2011 : http://www.sociopatterns.org/datasets/high-school-contact-and-friendship-networks/

After downloading, unzip and point --data at the contact list file.

WHAT THIS SCRIPT DOES:
    1. Loads raw pairwise (t, i, j) contacts
    2. At each 20-second window, reconstructs maximal cliques
       (Cencetti et al. 2021 standard procedure)
    3. Derives the lifted (v_t, e_t) trajectory for each individual
    4. Tests: p_persist(k) = P(e_{t+1} = e_t | |e_t| = k)
       vs EDVW prediction (k-2)/k
    5. Measures mean group durations vs EDVW prediction k/2
    6. Visualizes lifted trajectories and duration distributions

INTERPRETATION (run this BEFORE any walk model comparison):
    - If p_persist(k) ≈ (k-2)/k  → EDVW mechanism is grounded. Proceed.
    - If p_persist(k) increases with k but wrong shape → re-estimate restart
    - If p_persist(k) flat or random → no group persistence signal; EDVW
      has no empirical basis on this dataset.
"""

import argparse
import os
import glob
import gzip
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import networkx as nx
from collections import defaultdict

# ──────────────────────────────────────────────────────────────────────────────
# CONFIG — edit these paths if needed
# ──────────────────────────────────────────────────────────────────────────────

UPLOADS_DIR = '/home/rondeaua/PhD_AR/STAGE_1/HyperDynamics/datasets/socio-patterns'
OUTPUT_DIR  = '/home/rondeaua/PhD_AR/STAGE_1/HyperDynamics/experiments/socio-patterns/'

# ──────────────────────────────────────────────────────────────────────────────
# CLI
# ──────────────────────────────────────────────────────────────────────────────

parser = argparse.ArgumentParser(description='Persistence law test on RFID data')
parser.add_argument('--data',     type=str, default=None,
                    help='Path to contact file. If omitted, auto-detects '
                         '.dat/.gz in UPLOADS_DIR.')
parser.add_argument('--dt',       type=int, default=20,
                    help='Temporal resolution in seconds (default: 20)')
parser.add_argument('--min_k',    type=int, default=2,
                    help='Minimum group size to analyse (default: 2)')
parser.add_argument('--min_obs',  type=int, default=20,
                    help='Minimum observations per group size (default: 20)')
parser.add_argument('--n_traj',   type=int, default=3,
                    help='Number of individuals to show in trajectory plot')
parser.add_argument('--traj_len', type=int, default=80,
                    help='Number of timesteps to show in trajectory plot')
parser.add_argument('--out',      type=str, default=None,
                    help='Output figure path (auto-named if omitted)')
args = parser.parse_args()

# ── Auto-detect data file ─────────────────────────────────────────────────────
if args.data is None:
    candidates = (glob.glob(os.path.join(UPLOADS_DIR, '*.dat'))  +
                  glob.glob(os.path.join(UPLOADS_DIR, '*.dat.gz'))+
                  glob.glob(os.path.join(UPLOADS_DIR, '*.gz'))   +
                  glob.glob(os.path.join(UPLOADS_DIR, '*.txt')))
    # drop image files that might be in uploads
    candidates = [f for f in candidates
                  if not f.lower().endswith(('.png','.jpg','.jpeg','.pdf'))]
    if not candidates:
        raise FileNotFoundError(
            f"\n  No data file found in {UPLOADS_DIR}\n"
            "  Upload your SocioPatterns .dat or .dat.gz file and re-run,\n"
            "  or pass --data /path/to/your/file.dat explicitly.")
    args.data = sorted(candidates)[0]
    print(f"  [Auto-detected] Using: {args.data}")
    if len(candidates) > 1:
        print(f"  [Note] Multiple candidates found: {candidates}")
        print(f"         Using first alphabetically. Pass --data to override.")

if args.out is None:
    base = os.path.splitext(os.path.basename(args.data))[0]
    base = base.replace('.dat', '').replace('.csv', '').replace('.txt', '')
    args.out = os.path.join(OUTPUT_DIR, f'persistence_{base}.png')

# ── Load helper: handles plain .dat and .dat.gz ───────────────────────────────
def load_contacts(path):
    """Load SocioPatterns contact file (plain or gzipped).
    Expected format per line: t i j  (space or tab separated)
    Lines starting with # are skipped as comments.
    """
    opener = gzip.open if path.endswith('.gz') else open
    rows = []
    with opener(path, 'rt') as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith('#'):
                continue
            parts = line.split()
            if len(parts) >= 3:
                try:
                    rows.append((int(parts[0]), int(parts[1]), int(parts[2])))
                except ValueError:
                    continue   # skip any header line that slipped through
    df = pd.DataFrame(rows, columns=['t', 'i', 'j'])
    return df.sort_values('t').reset_index(drop=True)

# ──────────────────────────────────────────────────────────────────────────────
# 1. LOAD DATA
# ──────────────────────────────────────────────────────────────────────────────

print(f"\n{'='*60}")
print(f"  PERSISTENCE LAW TEST — SocioPatterns RFID Data")
print(f"{'='*60}")
print(f"\nLoading: {args.data}")

contacts = load_contacts(args.data)

timestamps = sorted(contacts['t'].unique())
all_nodes  = sorted(set(contacts['i']) | set(contacts['j']))

print(f"  Timesteps  : {len(timestamps)}")
print(f"  Nodes      : {len(all_nodes)}")
print(f"  Contacts   : {len(contacts)}")
print(f"  Duration   : {(timestamps[-1] - timestamps[0])/3600:.1f} hours")

# ──────────────────────────────────────────────────────────────────────────────
# 2. MAXIMAL CLIQUE RECONSTRUCTION
# ──────────────────────────────────────────────────────────────────────────────

print(f"\n[Step 2] Reconstructing maximal cliques at each {args.dt}s window...")
print(f"  (Cencetti et al. 2021 — standard procedure)")

node_clique_seq = {}   # (t, v) -> frozenset  (node's best/largest clique at t)

for ti, t in enumerate(timestamps):
    if ti % 100 == 0:
        print(f"  Processing timestep {ti}/{len(timestamps)}...", end='\r')

    rows = contacts[contacts['t'] == t]
    G = nx.Graph()
    G.add_edges_from(zip(rows['i'], rows['j']))

    # Find all maximal cliques (networkx)
    cliques = [frozenset(c) for c in nx.find_cliques(G)
               if len(c) >= args.min_k]

    # Assign each node to its LARGEST maximal clique at this timestep
    node_best = {}
    for c in cliques:
        for v in c:
            if v not in node_best or len(c) > len(node_best[v]):
                node_best[v] = c
    for v, c in node_best.items():
        node_clique_seq[(t, v)] = c

print(f"\n  Done. {len(node_clique_seq)} (node, timestep) assignments.")

# ──────────────────────────────────────────────────────────────────────────────
# 3. EXTRACT LIFTED (v_t, e_t) TRAJECTORIES
# ──────────────────────────────────────────────────────────────────────────────

print(f"\n[Step 3] Extracting lifted (v_t, e_t) trajectories...")

node_states = defaultdict(list)   # node -> [(t, frozenset), ...]
for t in timestamps:
    for v in all_nodes:
        if (t, v) in node_clique_seq:
            node_states[v].append((t, node_clique_seq[(t, v)]))

active = [v for v, s in node_states.items() if len(s) >= 2]
print(f"  {len(active)} individuals with >= 2 active timesteps.")
print(f"  Mean trajectory length: "
      f"{np.mean([len(node_states[v]) for v in active]):.1f} steps")

# ──────────────────────────────────────────────────────────────────────────────
# 4. PERSISTENCE LAW
# ──────────────────────────────────────────────────────────────────────────────

print(f"\n[Step 4] Computing persistence law p_persist(k)...")
print(f"  [!] This is the PREREQUISITE check — run before any walk model.\n")

persist_counts = defaultdict(lambda: [0, 0])   # k -> [n_persist, n_total]
switch_targets = defaultdict(list)             # k -> list of new group sizes

for v, states in node_states.items():
    for idx in range(len(states) - 1):
        t0, e0 = states[idx]
        t1, e1 = states[idx + 1]
        if t1 - t0 != args.dt:
            continue  # skip non-consecutive windows
        k = len(e0)
        persist_counts[k][1] += 1
        if e1 == e0:
            persist_counts[k][0] += 1
        else:
            switch_targets[k].append(len(e1))

# Results table
print(f"\n  {'k':>4}  {'p_emp':>8}  {'p_EDVW':>8}  {'diff':>8}  "
      f"{'n_obs':>8}  {'verdict':>10}")
print(f"  {'-'*56}")

k_vals, p_emp_vals, p_edvw_vals, n_obs_vals = [], [], [], []
for k in sorted(persist_counts):
    n_per, n_tot = persist_counts[k]
    if n_tot < args.min_obs:
        continue
    pe   = n_per / n_tot
    pd_  = (k - 2) / k
    diff = pe - pd_
    se   = np.sqrt(pe*(1-pe)/n_tot)
    # Verdict: within 2 standard errors?
    if abs(diff) < 2*se:
        verdict = '✓ MATCH'
    elif pe > pd_:
        verdict = '↑ ABOVE'
    else:
        verdict = '↓ BELOW'
    print(f"  {k:>4}  {pe:>8.3f}  {pd_:>8.3f}  {diff:>+8.3f}  "
          f"{n_tot:>8d}  {verdict:>10}")
    k_vals.append(k); p_emp_vals.append(pe)
    p_edvw_vals.append(pd_); n_obs_vals.append(n_tot)

# ──────────────────────────────────────────────────────────────────────────────
# 5. GROUP DURATION DISTRIBUTIONS
# ──────────────────────────────────────────────────────────────────────────────

print(f"\n[Step 5] Group duration distributions...")

edge_durations = defaultdict(list)   # k -> [duration in steps, ...]
for v, states in node_states.items():
    if len(states) < 2:
        continue
    run_e, run_len = states[0][1], 1
    for idx in range(1, len(states)):
        t_prev, e_prev = states[idx-1]
        t_cur,  e_cur  = states[idx]
        if t_cur - t_prev == args.dt and e_cur == e_prev:
            run_len += 1
        else:
            edge_durations[len(run_e)].append(run_len)
            run_e, run_len = e_cur, 1
    edge_durations[len(run_e)].append(run_len)

mean_dur = {}
print(f"\n  {'k':>4}  {'mean_dur':>10}  {'EDVW_pred':>10}  {'match':>8}")
print(f"  {'-'*38}")
for k in sorted(edge_durations):
    durs = edge_durations[k]
    if len(durs) < 5:
        continue
    md = np.mean(durs)
    pred = k / 2
    mean_dur[k] = md
    match = '✓' if abs(md - pred) / pred < 0.15 else '✗'
    print(f"  {k:>4}  {md:>8.2f}st  {pred:>8.1f}st  {match:>8}")

# ──────────────────────────────────────────────────────────────────────────────
# 6. FIGURE
# ──────────────────────────────────────────────────────────────────────────────

print(f"\n[Step 6] Generating figure...")

DARK_BG  = '#0d1117'
PANEL_BG = '#161b22'
BLUE     = '#58a6ff'
RED      = '#f85149'
GREEN    = '#3fb950'
AMBER    = '#d29922'
GREY     = '#6e7681'
TEXT     = '#c9d1d9'
TITLE    = '#f0f6fc'

def style_ax(ax):
    ax.set_facecolor(PANEL_BG)
    ax.tick_params(colors=GREY, labelsize=9)
    ax.xaxis.label.set_color(TEXT)
    ax.yaxis.label.set_color(TEXT)
    ax.title.set_color(TITLE)
    for spine in ax.spines.values():
        spine.set_edgecolor('#30363d')

fig = plt.figure(figsize=(17, 5), facecolor=DARK_BG)
ax1 = fig.add_subplot(131)
ax2 = fig.add_subplot(132)
ax3 = fig.add_subplot(133)
for ax in [ax1, ax2, ax3]:
    style_ax(ax)

# ── Panel 1: Persistence law ─────────────────────────────────────────────────
if k_vals:
    k_arr  = np.array(k_vals)
    p_arr  = np.array(p_emp_vals)
    n_arr  = np.array(n_obs_vals)
    se_arr = np.sqrt(p_arr*(1-p_arr)/n_arr)
    k_fine = np.linspace(1.8, max(k_arr)+0.8, 200)

    ax1.fill_between(k_fine, 0, (k_fine-2)/k_fine,
                     color=BLUE, alpha=0.08)
    ax1.plot(k_fine, (k_fine-2)/k_fine, '--', color=BLUE, lw=2.5,
             label='EDVW: $(k-2)/k$')
    ax1.axhline(0, color=GREY, lw=1.2, ls=':', alpha=0.7,
                label='Memoryless baseline')
    ax1.errorbar(k_arr, p_arr, yerr=2*se_arr,
                 fmt='o', color=RED, ms=9, lw=2, capsize=5, capthick=2,
                 label=r'Empirical $\hat{p}_{\rm persist}(k)$', zorder=5)

    for k, pe, pd_ in zip(k_arr, p_arr, p_edvw_vals):
        c = GREEN if abs(pe-pd_) < 0.05 else RED
        ax1.annotate(f'k={int(k)}', xy=(k, pe),
                     xytext=(7, 5), textcoords='offset points',
                     fontsize=8, color=c, fontweight='bold')

ax1.set_xlabel('Group size $k$', fontsize=11)
ax1.set_ylabel('Persistence probability', fontsize=11)
ax1.set_title('★ PREREQUISITE: Persistence Law\n'
              r'$\hat{p}_{\rm persist}(k)$ vs $(k{-}2)/k$',
              fontsize=10, pad=8)
ax1.legend(fontsize=8, facecolor='#21262d', edgecolor='#30363d',
           labelcolor=TEXT)
ax1.set_ylim(-0.08, 1.05)
ax1.set_xlim(1.5, (max(k_vals) if k_vals else 5)+0.8)

# ── Panel 2: Lifted trajectories ─────────────────────────────────────────────
top_nodes = sorted(active, key=lambda v: len(node_states[v]),
                   reverse=True)[:args.n_traj]
all_edges_sub = sorted(
    {e for v in top_nodes for _, e in node_states[v]},
    key=lambda e: (len(e), tuple(sorted(e))))
edge_idx = {e: i for i, e in enumerate(all_edges_sub)}

t_start = timestamps[0]
t_end   = timestamps[min(args.traj_len, len(timestamps)-1)]

traj_colors = [BLUE, GREEN, RED, AMBER]
for ci, v in enumerate(top_nodes[:3]):
    states = [(t, e) for t, e in node_states[v]
              if t_start <= t <= t_end and e in edge_idx]
    if len(states) < 2:
        continue
    ts_ = [t for t,e in states]
    ys_ = [edge_idx[e] for t,e in states]
    ax2.step(ts_, ys_, where='post', color=traj_colors[ci],
             lw=1.8, alpha=0.9, label=f'Person {v}')
    ax2.scatter(ts_, ys_, s=12, color=traj_colors[ci], alpha=0.7, zorder=5)
    # Shade persistence runs
    for idx in range(len(states)-1):
        t0,e0 = states[idx]; t1,e1 = states[idx+1]
        if t1-t0 == args.dt and e0 == e1:
            ax2.axvspan(t0, t1, alpha=0.08, color=traj_colors[ci])

ax2.set_xlabel('Time (s)', fontsize=11)
ax2.set_ylabel('Hyperedge index $e_t$', fontsize=11)
ax2.set_title('Lifted $(v_t, e_t)$ Trajectories\n'
              '(shading = group persists to next window)',
              fontsize=10, pad=8)
ax2.legend(fontsize=8, facecolor='#21262d', edgecolor='#30363d',
           labelcolor=TEXT)

# ── Panel 3: Duration distributions + mean vs EDVW ───────────────────────────
ax3b = ax3.twinx()
ax3b.set_facecolor(PANEL_BG)
ax3b.tick_params(colors=GREY, labelsize=9)
ax3b.yaxis.label.set_color(TEXT)
for spine in ax3b.spines.values():
    spine.set_edgecolor('#30363d')

size_colors = {2: BLUE, 3: GREEN, 4: RED, 5: AMBER, 6: '#c084fc'}
for k in sorted(edge_durations):
    durs = np.array(edge_durations[k])
    if len(durs) < 5:
        continue
    max_d = min(int(np.percentile(durs, 97))+1, 30)
    bins  = np.arange(0.5, max_d+1.5, 1)
    ax3.hist(durs, bins=bins, density=True, alpha=0.4,
             color=size_colors.get(k, GREY), label=f'k={k}')

k_dur     = sorted(mean_dur)
mean_emp  = [mean_dur[k] for k in k_dur]
mean_pred = [k/2         for k in k_dur]

ax3b.plot(k_dur, mean_pred, 's--', color=AMBER, ms=8, lw=2,
          label='EDVW: $k/2$ steps')
ax3b.plot(k_dur, mean_emp,  'o-',  color='white', ms=8, lw=2,
          label=r'Empirical $\bar{\tau}_e$')
ax3b.set_ylabel('Mean group duration (steps)', fontsize=10)
ax3b.legend(fontsize=8, facecolor='#21262d', edgecolor='#30363d',
            labelcolor=TEXT, loc='upper left')

ax3.set_xlabel('Group duration (timesteps)  |  Group size k (dots)',
               fontsize=9)
ax3.set_ylabel('Density', fontsize=11)
ax3.set_title('Duration Distribution\n'
              '(histogram by duration, dots by group size)',
              fontsize=10, pad=8)
ax3.legend(fontsize=8, facecolor='#21262d', edgecolor='#30363d',
           labelcolor=TEXT, loc='upper right')

fig.suptitle(
    'SocioPatterns RFID — Persistence Law Analysis\n'
    'Test p_persist(k) vs (k-2)/k  —  run BEFORE any walk model comparison',
    color=TITLE, fontsize=12, y=1.03)

plt.tight_layout()
plt.savefig(args.out, dpi=150, bbox_inches='tight',
            facecolor=fig.get_facecolor())
print(f"  Figure saved to: {args.out}")
print(f"\n{'='*60}")
print("  DONE. Check the persistence law plot before proceeding.")
print(f"{'='*60}\n")
