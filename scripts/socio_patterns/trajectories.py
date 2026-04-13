"""
trajectory_explorer.py
=======================
Visualise the lifted (v_t, e_t) trajectories extracted from SocioPatterns
RFID data and check whether the empirical stay/switch pattern is consistent
with the EDVW walk rather than the clique walk.

INPUT FORMAT (SocioPatterns standard):
    Space-separated file with lines:  t  i  j
    - t : timestamp in seconds
    - i, j : anonymous person IDs in face-to-face contact during [t-20s, t]

USAGE:
    python trajectory_explorer.py --data contacts.dat
    python trajectory_explorer.py --data contacts.dat --node 1234 --traj_len 200

WHAT THIS SCRIPT DOES:
    1. Loads raw pairwise (t, i, j) contacts
    2. Reconstructs maximal cliques at each window (Cencetti et al. 2021)
    3. Derives the lifted (v_t, e_t) trajectory for each individual
    4. Produces a 4-panel figure:
       Panel A — All-nodes group membership heatmap (colour = group)
       Panel B — Focal node lifted trajectory strip
                  bar height ∝ k, red = switch, green = stay
       Panel C — Empirical p_persist(k) vs EDVW (k-2)/k  [PREREQUISITE]
       Panel D — Group duration distributions + mean vs EDVW k/2

INTERPRETATION:
    Panel C is the decisive diagnostic (same as persistence_law_test.py).
    Panel B gives you visual intuition: long horizontal colour runs = group
    persistence = EDVW territory.  Rapid colour flickering = no persistence
    = clique walk may be the better model.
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
import matplotlib.patches as mpatches
import matplotlib.colors as mcolors
import networkx as nx
from collections import defaultdict

# ──────────────────────────────────────────────────────────────────────────────
# CONFIG
# ──────────────────────────────────────────────────────────────────────────────

DATA_DIR = '/home/rondeaua/PhD_AR/STAGE_1/HyperDynamics/datasets/socio-patterns'
OUTPUT_DIR  = '/home/rondeaua/PhD_AR/STAGE_1/HyperDynamics/experiments/socio-patterns/'

# ──────────────────────────────────────────────────────────────────────────────
# CLI
# ──────────────────────────────────────────────────────────────────────────────

parser = argparse.ArgumentParser(description='Lifted trajectory explorer for RFID data')
parser.add_argument('--data',      type=str,   default=None,
                    help='Path to contact file (.dat or .dat.gz). '
                         'Auto-detected if omitted.')
parser.add_argument('--dt',        type=int,   default=20,
                    help='Temporal resolution in seconds (default: 20)')
parser.add_argument('--node',      type=int,   default=None,
                    help='Focal node ID for Panel B. '
                         'Defaults to the most-active individual.')
parser.add_argument('--traj_len',  type=int,   default=150,
                    help='Number of consecutive timesteps to show (default: 150)')
parser.add_argument('--traj_start',type=int,   default=0,
                    help='Start timestep index for the trajectory window (default: 0)')
parser.add_argument('--min_k',     type=int,   default=2,
                    help='Minimum group size to analyse (default: 2)')
parser.add_argument('--min_obs',   type=int,   default=10,
                    help='Minimum observations per group size for Panel C (default: 10)')
parser.add_argument('--n_heatmap', type=int,   default=30,
                    help='Max number of nodes to show in Panel A heatmap (default: 30)')
parser.add_argument('--out',       type=str,   default=None,
                    help='Output figure path (auto-named if omitted)')
args = parser.parse_args()

# ── Auto-detect data file ─────────────────────────────────────────────────────
if args.data is None:
    candidates = (glob.glob(os.path.join(DATA_DIR, '*.dat'))   +
                  glob.glob(os.path.join(DATA_DIR, '*.dat.gz'))+
                  glob.glob(os.path.join(DATA_DIR, '*.gz'))    +
                  glob.glob(os.path.join(DATA_DIR, '*.txt')))
    candidates = [f for f in candidates
                  if not f.lower().endswith(('.png','.jpg','.jpeg','.pdf','.py'))]
    if not candidates:
        raise FileNotFoundError(
            f"\n  No data file found in '{DATA_DIR}'\n"
            "  Pass --data /path/to/contacts.dat explicitly.")
    args.data = sorted(candidates)[0]
    print(f"  [Auto-detected] {args.data}")

if args.out is None:
    base = os.path.splitext(os.path.basename(args.data))[0].replace('.dat','')
    args.out = os.path.join(OUTPUT_DIR, f'trajectories_{base}.png')

# ──────────────────────────────────────────────────────────────────────────────
# 1. LOAD
# ──────────────────────────────────────────────────────────────────────────────

def load_contacts(path):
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
                    continue
    df = pd.DataFrame(rows, columns=['t','i','j'])
    return df.sort_values('t').reset_index(drop=True)

print(f"\n{'='*60}")
print(f"  TRAJECTORY EXPLORER — SocioPatterns RFID Data")
print(f"{'='*60}")
print(f"\nLoading: {args.data}")

contacts   = load_contacts(args.data)
timestamps = sorted(contacts['t'].unique())
all_nodes  = sorted(set(contacts['i']) | set(contacts['j']))

print(f"  Timesteps : {len(timestamps)}")
print(f"  Nodes     : {len(all_nodes)}")
print(f"  Contacts  : {len(contacts)}")
print(f"  Duration  : {(timestamps[-1]-timestamps[0])/3600:.1f} h")

# ──────────────────────────────────────────────────────────────────────────────
# 2. MAXIMAL CLIQUE RECONSTRUCTION
# ──────────────────────────────────────────────────────────────────────────────

print(f"\n[Step 2] Maximal clique reconstruction...")

node_clique_seq = {}   # (t, v) -> frozenset

for ti, t in enumerate(timestamps):
    if ti % 200 == 0:
        print(f"  t {ti}/{len(timestamps)}...", end='\r')
    rows = contacts[contacts['t'] == t]
    G = nx.Graph()
    G.add_edges_from(zip(rows['i'], rows['j']))
    node_best = {}
    for c in nx.find_cliques(G):
        c = frozenset(c)
        if len(c) < args.min_k:
            continue
        for v in c:
            if v not in node_best or len(c) > len(node_best[v]):
                node_best[v] = c
    for v, c in node_best.items():
        node_clique_seq[(t, v)] = c

print(f"\n  {len(node_clique_seq)} (node, timestep) assignments.")

# ──────────────────────────────────────────────────────────────────────────────
# 3. LIFTED (v_t, e_t) TRAJECTORIES
# ──────────────────────────────────────────────────────────────────────────────

print(f"\n[Step 3] Extracting lifted trajectories...")

node_states = defaultdict(list)   # node -> [(t, frozenset), ...]
for t in timestamps:
    for v in all_nodes:
        if (t, v) in node_clique_seq:
            node_states[v].append((t, node_clique_seq[(t, v)]))

active = [v for v, s in node_states.items() if len(s) >= 2]
print(f"  {len(active)} individuals with >= 2 active steps.")
print(f"  Mean traj length : {np.mean([len(node_states[v]) for v in active]):.1f} steps")

# Focal node
if args.node is not None:
    focal = args.node
    if focal not in node_states:
        raise ValueError(f"Node {focal} not found in data.")
else:
    focal = max(active, key=lambda v: len(node_states[v]))
print(f"  Focal node       : {focal}  ({len(node_states[focal])} active steps)")

# ──────────────────────────────────────────────────────────────────────────────
# 4. STAY / SWITCH EVENTS FOR FOCAL NODE
# ──────────────────────────────────────────────────────────────────────────────

focal_states = node_states[focal]
# trim to window
t_win_start = args.traj_start
t_win_end   = min(t_win_start + args.traj_len, len(focal_states))
focal_win   = focal_states[t_win_start:t_win_end]

events = []   # list of dicts
for idx, (t, e) in enumerate(focal_win):
    if idx == 0:
        ev = 'start'
    elif focal_win[idx-1][1] == e:
        ev = 'stay'
    else:
        ev = 'switch'
    events.append({'t': t, 'e': e, 'k': len(e), 'event': ev})

n_stay   = sum(1 for ev in events if ev['event'] == 'stay')
n_switch = sum(1 for ev in events if ev['event'] == 'switch')
print(f"\n  [Focal node {focal}, window {t_win_start}:{t_win_end}]")
print(f"  Steps  : {len(events)}")
print(f"  Stays  : {n_stay}  |  Switches : {n_switch}  "
      f"|  Switch rate : {n_switch/max(1,len(events)-1)*100:.1f}%")
print(f"  Mean k : {np.mean([ev['k'] for ev in events]):.2f}")

# ──────────────────────────────────────────────────────────────────────────────
# 5. PERSISTENCE LAW
# ──────────────────────────────────────────────────────────────────────────────

print(f"\n[Step 4] Persistence law p_persist(k)...")

persist_counts = defaultdict(lambda: [0, 0])   # k -> [n_stay, n_total]
for v, states in node_states.items():
    for idx in range(len(states) - 1):
        t0, e0 = states[idx]
        t1, e1 = states[idx+1]
        if t1 - t0 != args.dt:
            continue
        k = len(e0)
        persist_counts[k][1] += 1
        if e1 == e0:
            persist_counts[k][0] += 1

k_vals, p_emp, p_edvw, n_obs = [], [], [], []
print(f"\n  {'k':>4}  {'p_emp':>8}  {'p_EDVW':>8}  {'diff':>8}  {'n':>8}  verdict")
print(f"  {'-'*55}")
for k in sorted(persist_counts):
    ns, nt = persist_counts[k]
    if nt < args.min_obs:
        continue
    pe = ns / nt
    pd = (k - 2) / k
    se = np.sqrt(pe * (1-pe) / nt)
    diff = pe - pd
    verdict = ('✓ MATCH' if abs(diff) < 2*se
               else '↑ ABOVE' if diff > 0 else '↓ BELOW')
    print(f"  {k:>4}  {pe:>8.3f}  {pd:>8.3f}  {diff:>+8.3f}  {nt:>8d}  {verdict}")
    k_vals.append(k); p_emp.append(pe); p_edvw.append(pd); n_obs.append(nt)

# ──────────────────────────────────────────────────────────────────────────────
# 6. GROUP DURATIONS
# ──────────────────────────────────────────────────────────────────────────────

print(f"\n[Step 5] Group duration distributions...")

edge_durations = defaultdict(list)
for v, states in node_states.items():
    if len(states) < 2:
        continue
    run_e, run_len = states[0][1], 1
    for idx in range(1, len(states)):
        t_p, e_p = states[idx-1]
        t_c, e_c = states[idx]
        if t_c - t_p == args.dt and e_c == e_p:
            run_len += 1
        else:
            edge_durations[len(run_e)].append(run_len)
            run_e, run_len = e_c, 1
    edge_durations[len(run_e)].append(run_len)

mean_dur = {}
print(f"\n  {'k':>4}  {'mean':>10}  {'EDVW k/2':>10}  match")
print(f"  {'-'*36}")
for k in sorted(edge_durations):
    durs = edge_durations[k]
    if len(durs) < 5:
        continue
    md   = np.mean(durs)
    pred = k / 2
    mean_dur[k] = md
    match = '✓' if abs(md - pred) / pred < 0.20 else '✗'
    print(f"  {k:>4}  {md:>8.2f} st  {pred:>8.1f} st  {match}")

# ──────────────────────────────────────────────────────────────────────────────
# 7. COLOUR MAP FOR GROUPS
#    Assign a consistent colour to each distinct group observed in the window
# ──────────────────────────────────────────────────────────────────────────────

all_groups_win = list({ev['e'] for ev in events})
all_groups_win.sort(key=lambda e: (len(e), tuple(sorted(e))))
group_palette = plt.cm.tab20.colors + plt.cm.tab20b.colors
group_color   = {e: group_palette[i % len(group_palette)]
                 for i, e in enumerate(all_groups_win)}

# ──────────────────────────────────────────────────────────────────────────────
# 8. FIGURE
# ──────────────────────────────────────────────────────────────────────────────

print(f"\n[Step 6] Generating figure → {args.out}")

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
    for sp in ax.spines.values():
        sp.set_edgecolor('#30363d')

fig = plt.figure(figsize=(20, 12), facecolor=DARK_BG)
gs  = fig.add_gridspec(3, 2,
                        height_ratios=[1.4, 1.8, 1.8],
                        hspace=0.45, wspace=0.32,
                        left=0.06, right=0.97,
                        top=0.92,  bottom=0.07)
axA  = fig.add_subplot(gs[0, :])   # full-width heatmap
axB  = fig.add_subplot(gs[1, :])   # full-width focal strip
axC  = fig.add_subplot(gs[2, 0])   # persistence law
axD  = fig.add_subplot(gs[2, 1])   # duration distributions
axD2 = axD.twinx()

for ax in [axA, axB, axC, axD, axD2]:
    style_ax(ax)

# ── Panel A: heatmap — all nodes × time ──────────────────────────────────────

# Collect all distinct groups in the full trajectory window (all nodes)
all_groups_global = sorted(
    {e for v in active for _, e in node_states[v]},
    key=lambda e: (len(e), tuple(sorted(e))))
gcolor_global = {e: group_palette[i % len(group_palette)]
                 for i, e in enumerate(all_groups_global)}

# Show top-n nodes sorted by activity in the window
t_s = timestamps[t_win_start]
t_e = timestamps[min(t_win_start + args.traj_len - 1, len(timestamps)-1)]

nodes_by_activity = sorted(
    active,
    key=lambda v: sum(1 for t, _ in node_states[v] if t_s <= t <= t_e),
    reverse=True)[:args.n_heatmap]

win_times = [t for t in timestamps if t_s <= t <= t_e]

# Build matrix: rows = nodes, cols = timesteps, value = group index (or NaN)
mat   = np.full((len(nodes_by_activity), len(win_times)), np.nan)
rgb   = np.zeros((len(nodes_by_activity), len(win_times), 4))
t_idx = {t: i for i, t in enumerate(win_times)}
for ri, v in enumerate(nodes_by_activity):
    for t, e in node_states[v]:
        if t in t_idx:
            col = gcolor_global.get(e, (0.2, 0.2, 0.2))
            rgb[ri, t_idx[t], :3] = col[:3]
            rgb[ri, t_idx[t],  3] = 0.9

axA.imshow(rgb, aspect='auto', interpolation='nearest',
           extent=[0, len(win_times), len(nodes_by_activity), 0])

# Mark focal node row
if focal in nodes_by_activity:
    fi = nodes_by_activity.index(focal)
    axA.axhline(fi + 0.5, color=RED, lw=1.5, ls='--', alpha=0.8)
    axA.axhline(fi - 0.5, color=RED, lw=1.5, ls='--', alpha=0.8)

# y-ticks: node IDs
axA.set_yticks(np.arange(len(nodes_by_activity)) + 0.5)
axA.set_yticklabels([str(v) for v in nodes_by_activity], fontsize=7, color=GREY)
axA.set_xlabel('Timestep index', fontsize=10)
axA.set_title(
    f'Panel A — Group membership heatmap  '
    f'(top {len(nodes_by_activity)} most-active nodes, '
    f'window [{t_win_start}:{t_win_start+args.traj_len}])  '
    f'| red dashes = focal node {focal}',
    fontsize=9, pad=6)

# ── Panel B: focal node lifted trajectory strip ───────────────────────────────

bar_w   = 0.8
bar_gap = 0.1
xs = np.arange(len(events))

for xi, ev in enumerate(events):
    col  = group_color[ev['e']]
    h    = ev['k']            # bar height = group size k
    edge = RED   if ev['event'] == 'switch' else \
           GREEN if ev['event'] == 'stay'   else GREY
    lw   = 2.0   if ev['event'] == 'switch' else \
           0.8   if ev['event'] == 'stay'   else 0.5
    axB.bar(xi, h, width=bar_w, bottom=0,
            color=col, alpha=0.85,
            edgecolor=edge, linewidth=lw)
    if ev['event'] == 'switch':
        axB.annotate('↕', xy=(xi, h + 0.1),
                     ha='center', va='bottom',
                     fontsize=7, color=RED, fontweight='bold')

# Shade isolation gaps (timesteps where node is not active)
# (already absent from events — just mark transition breaks)
for xi in range(1, len(events)):
    if events[xi]['event'] == 'switch':
        axB.axvline(xi - 0.5, color=RED, lw=0.8, ls=':', alpha=0.5)

axB.set_xlim(-0.6, len(events) - 0.4)
axB.set_ylim(0, max(ev['k'] for ev in events) + 1.2)
axB.set_xlabel('Timestep index (within window)', fontsize=10)
axB.set_ylabel('Group size $k$', fontsize=10)
axB.set_title(
    f'Panel B — Lifted $(v_t, e_t)$ trajectory  |  focal node {focal}  '
    f'|  stays {n_stay}  switches {n_switch}  '
    f'switch-rate {n_switch/max(1,len(events)-1)*100:.1f}%  '
    f'mean k={np.mean([ev["k"] for ev in events]):.2f}',
    fontsize=9, pad=6)

# x-tick labels: actual timestamps every ~20 steps
tick_step = max(1, len(events) // 20)
tick_xs   = xs[::tick_step]
tick_labs = [str(events[i]['t']) for i in tick_xs]
axB.set_xticks(tick_xs)
axB.set_xticklabels(tick_labs, rotation=30, ha='right', fontsize=7, color=GREY)

# Legend for Panel B
patches = [mpatches.Patch(color=RED,   label='switch ↕'),
           mpatches.Patch(color=GREEN, label='stay ·'),
           mpatches.Patch(color=GREY,  label='start')]
axB.legend(handles=patches, fontsize=8,
           facecolor='#21262d', edgecolor='#30363d', labelcolor=TEXT,
           loc='upper right')

# ── Panel C: persistence law ──────────────────────────────────────────────────

if k_vals:
    k_arr  = np.array(k_vals)
    p_arr  = np.array(p_emp)
    n_arr  = np.array(n_obs)
    se_arr = np.sqrt(p_arr * (1-p_arr) / n_arr)
    k_fine = np.linspace(1.8, max(k_arr) + 0.8, 200)

    axC.fill_between(k_fine, 0, (k_fine-2)/k_fine, color=BLUE, alpha=0.08)
    axC.plot(k_fine, (k_fine-2)/k_fine, '--', color=BLUE, lw=2.5,
             label='EDVW: $(k-2)/k$')
    axC.axhline(0, color=GREY, lw=1.2, ls=':', alpha=0.7,
                label='Memoryless baseline')
    axC.errorbar(k_arr, p_arr, yerr=2*se_arr,
                 fmt='o', color=RED, ms=9, lw=2, capsize=5, capthick=2,
                 label=r'Empirical $\hat{p}_{\rm persist}(k)$', zorder=5)

    for k, pe, pd in zip(k_arr, p_arr, p_edvw):
        c = GREEN if abs(pe - pd) < 0.05 else RED
        axC.annotate(f'k={int(k)}', xy=(k, pe),
                     xytext=(7, 5), textcoords='offset points',
                     fontsize=8, color=c, fontweight='bold')

axC.set_xlabel('Group size $k$', fontsize=10)
axC.set_ylabel('Persistence probability', fontsize=10)
axC.set_title('Panel C — ★ PREREQUISITE: Persistence Law\n'
              r'$\hat{p}_{\rm persist}(k)$ vs $(k{-}2)/k$',
              fontsize=9, pad=6)
axC.legend(fontsize=8, facecolor='#21262d', edgecolor='#30363d', labelcolor=TEXT)
axC.set_ylim(-0.08, 1.05)
axC.set_xlim(1.5, (max(k_vals) if k_vals else 5) + 0.8)

# ── Panel D: duration distributions ──────────────────────────────────────────

size_colors = {2: BLUE, 3: GREEN, 4: RED, 5: AMBER, 6: '#c084fc'}
for k in sorted(edge_durations):
    durs = np.array(edge_durations[k])
    if len(durs) < 5:
        continue
    max_d = min(int(np.percentile(durs, 97)) + 1, 30)
    bins  = np.arange(0.5, max_d + 1.5, 1)
    axD.hist(durs, bins=bins, density=True, alpha=0.45,
             color=size_colors.get(k, GREY), label=f'k={k}')

k_dur     = sorted(mean_dur)
mean_emp  = [mean_dur[k]  for k in k_dur]
mean_pred = [k / 2        for k in k_dur]
axD2.plot(k_dur, mean_pred, 's--', color=AMBER, ms=8, lw=2,
          label='EDVW: $k/2$ steps')
axD2.plot(k_dur, mean_emp,  'o-',  color='white', ms=8, lw=2,
          label=r'Empirical $\bar{\tau}_e$')
axD2.set_ylabel('Mean group duration (steps)', fontsize=9)
axD2.legend(fontsize=8, facecolor='#21262d', edgecolor='#30363d',
            labelcolor=TEXT, loc='upper left')

axD.set_xlabel('Group duration (timesteps)', fontsize=10)
axD.set_ylabel('Density', fontsize=10)
axD.set_title('Panel D — Duration distributions\n'
              '(histogram by duration  |  dots = mean vs EDVW k/2)',
              fontsize=9, pad=6)
axD.legend(fontsize=8, facecolor='#21262d', edgecolor='#30363d',
           labelcolor=TEXT, loc='upper right')

# ── Overall title ─────────────────────────────────────────────────────────────

dataset = os.path.splitext(os.path.basename(args.data))[0]
fig.suptitle(
    f'SocioPatterns RFID — Trajectory Explorer  |  {dataset}  '
    f'|  {len(all_nodes)} nodes  {len(timestamps)} timesteps',
    color=TITLE, fontsize=12, y=0.97)

plt.savefig(args.out, dpi=150, bbox_inches='tight',
            facecolor=fig.get_facecolor())
print(f"  Figure saved → {args.out}")
print(f"\n{'='*60}")
print("  DONE.")
print(f"  Re-run with --node <ID> to change focal node.")
print(f"  Re-run with --traj_start <N> --traj_len <M> to shift the window.")
print(f"{'='*60}\n")