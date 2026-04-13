"""
Utils related to the socio patterns datasets
"""
import numpy as np
import scipy.sparse as sp
import networkx as nx
from collections import defaultdict
import gzip
import xgi
import pandas as pd
import matplotlib
import bisect
from pathlib import Path
from typing import Iterable, Any, List, Tuple, Dict
import matplotlib.pyplot as plt
from collections import Counter
from tqdm import tqdm
import torch
matplotlib.use('Agg')


def load_contacts_window(path_folder, name_file, delta_t=None):
    """
    Loads temporal (t, i, j) contact data.
    
    If delta_t is None: returns raw contacts at native resolution.
    If delta_t is int:  aggregates all contacts within [t0 + k*delta_t, 
                        t0 + (k+1)*delta_t) into a single timestamp 
                        indexed as t0 + k*delta_t.
                        Duplicate (t, i, j) pairs within the same window
                        are deduplicated (contact either exists or not).
    
    Parameters
    ----------
    path_folder : str or Path
    name_file   : str
    delta_t     : int or None
        Aggregation window in seconds. None = native resolution.
    """
    target_dir = Path(path_folder)

    if name_file.endswith('.dat') or name_file.endswith('.dat.gz'):
        target_file = target_dir / name_file
    else:
        target_file = target_dir / f"{name_file}.dat"

    if not target_file.exists():
        fallback = target_dir / f"{name_file}.dat.gz"
        if fallback.exists():
            target_file = fallback
        else:
            raise FileNotFoundError(
                f"Dataset not found. Checked {target_file} and {fallback}"
            )

    rows = []
    opener = gzip.open if target_file.suffix == '.gz' else open

    with opener(target_file, 'rt') as f:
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

    if not rows:
        raise ValueError(f"No valid (t, i, j) rows parsed from {target_file}.")

    df = pd.DataFrame(rows, columns=['t', 'i', 'j'])
    df = df.sort_values('t').reset_index(drop=True)

    # ── Native resolution: return as-is ───────────────────────
    if delta_t is None or delta_t == 0:
        return df

    # ── Windowed aggregation ───────────────────────────────────
    t_min = df['t'].min()

    df['window'] = ((df['t'] - t_min) // delta_t).astype(int)
    df['t_agg']  = t_min + df['window'] * delta_t

    df_agg = (
        df[['t_agg', 'i', 'j']]
        .drop_duplicates()
        .rename(columns={'t_agg': 't'})
        .sort_values('t')
        .reset_index(drop=True)
    )

    return df_agg

def load_contacts(path_folder, name_file):
    """
    Loads temporal (t, i, j) contact data from a specifically named file
    and normalizes the timeline so that the first interaction occurs at t=0.
    
    Args:
        path_folder (str/Path): The directory containing the file.
        name_file (str): The name of the file (with or without .dat/.dat.gz extension).
        
    Returns:
        pd.DataFrame: Chronologically sorted dataframe of contacts, starting at t=0.
    """
    target_dir = Path(path_folder)
    
    # Safely construct the exact file path
    if name_file.endswith('.dat') or name_file.endswith('.dat.gz'):
        target_file = target_dir / name_file
    else:
        target_file = target_dir / f"{name_file}.dat"
        
    # Fallback check for compressed SocioPatterns data
    if not target_file.exists():
        fallback = target_dir / f"{name_file}.dat.gz"
        if fallback.exists():
            target_file = fallback
        else:
            raise FileNotFoundError(f"Dataset not found. Checked both {target_file} and {fallback}")

    rows = []
    opener = gzip.open if target_file.suffix == '.gz' else open
    
    with opener(target_file, 'rt') as f:
        for line in f:
            line = line.strip()
            # Skip empty lines or standard SocioPatterns metadata comments
            if not line or line.startswith('#'):
                continue
            
            parts = line.split()
            if len(parts) >= 3:
                try:
                    # Strictly enforce integer types for (t, i, j)
                    rows.append((int(parts[0]), int(parts[1]), int(parts[2])))
                except ValueError:
                    continue
                    
    if not rows:
        raise ValueError(f"No valid (t, i, j) integer rows could be parsed from {target_file}.")

    df = pd.DataFrame(rows, columns=['t', 'i', 'j'])
    
    # Sort by time to strictly preserve causal chronology for the trajectory extractor
    df = df.sort_values('t').reset_index(drop=True)
        
    return df

#### NAIVE TEST #####
def structural_hmm_impossibility(
    path_folder,
    dataset_name,
    delta_t_windows = [None, 20, 60, 300, 3600],
):
    import networkx as nx

    print("="*110)
    print(f"{'delta_t':>8} | {'frac_multi':>10} | "
          f"{'T[k,k,k] k=2':>13} | {'T[k,k,k] k=3':>13} | {'T[k,k,k] k=4':>13} | "
          f"{'T[k,*,0]':>10} | {'T[k,*,1]':>10} | {'T[k,*,c>1]':>11} | "
          f"{'n_unique':>9} | {'VERDICT':>28}")
    print("="*110)

    results = {}

    for delta_t in delta_t_windows:

        contact_data = load_contacts_window(
            path_folder = path_folder,
            name_file   = dataset_name,
            delta_t     = delta_t,
        )

        by_time = defaultdict(list)
        for t, i, j in zip(contact_data['t'],
                           contact_data['i'],
                           contact_data['j']):
            by_time[int(t)].append((int(i), int(j)))

        sorted_times = sorted(by_time.keys())

        # ── Build cliques ──────────────────────────────────────
        all_hyperedges = []
        for t in sorted_times:
            G = nx.Graph()
            G.add_edges_from(by_time[t])
            G.remove_nodes_from(list(nx.isolates(G)))
            for clique in nx.find_cliques(G):
                if len(clique) >= 2:
                    all_hyperedges.append((t, frozenset(clique)))

        n_unique = len(set(c for _, c in all_hyperedges))

        # ── Condition 1: frac_multi ────────────────────────────
        node_clique_count = defaultdict(int)
        for t, clique in all_hyperedges:
            for node in clique:
                node_clique_count[(node, t)] += 1
        counts     = np.array(list(node_clique_count.values()))
        frac_multi = (counts > 1).mean() if len(counts) > 0 else 0.0

        # ── Condition 2: full T[k,l,c] overview ───────────────
        # For EACH clique e at time t:
        #   find the next clique of ANY member after t
        #   record (k=|e|, l=|e_next|, c=|e∩e_next|)
        # Compute:
        #   T[k,k,k] for k=2,3,4 (exact same group reappears)
        #   T[k,*,0] (no overlap at all — c=0)
        #   T[k,*,1] (only walker shared — trivial overlap)
        #   T[k,*,c>1] (real overlap beyond walker)

        by_node = defaultdict(list)
        for t, clique in all_hyperedges:
            for node in clique:
                by_node[node].append((t, clique))
        for node in by_node:
            by_node[node].sort(key=lambda x: x[0])

        # Count transitions, stratified by k and c
        # counts_kc[k][c] = number of transitions from size-k group
        #                    where overlap with next group = c
        counts_kc  = defaultdict(lambda: defaultdict(int))
        total_by_k = defaultdict(int)

        # Sample: up to 5000 per size class for speed
        from collections import Counter
        size_counter = Counter(len(c) for _, c in all_hyperedges)

        sampled = defaultdict(int)
        sample_limit = 5000

        for t_anchor, group_anchor in all_hyperedges:
            k = len(group_anchor)
            if sampled[k] >= sample_limit:
                continue

            # Next clique of ANY member
            next_cliques = []
            for node in group_anchor:
                for t_k, clique_k in by_node[node]:
                    if t_k > t_anchor:
                        next_cliques.append((t_k, clique_k))
                        break

            if not next_cliques:
                continue

            _, e_next = min(next_cliques, key=lambda x: x[0])
            c = len(group_anchor & e_next)
            l = len(e_next)

            counts_kc[k][c] += 1
            total_by_k[k]   += 1
            sampled[k]       += 1

        # Compute summary statistics
        def T_kc(k, c):
            total = total_by_k.get(k, 0)
            return counts_kc[k][c] / total if total > 0 else 0.0

        def T_k_crange(k, c_min, c_max=None):
            total = total_by_k.get(k, 0)
            if total == 0:
                return 0.0
            if c_max is None:
                # c >= c_min
                return sum(counts_kc[k][c]
                           for c in counts_kc[k] if c >= c_min) / total
            return sum(counts_kc[k][c]
                       for c in counts_kc[k]
                       if c_min <= c <= c_max) / total

        # Summary across ALL k sizes (weighted by frequency)
        total_all = sum(total_by_k.values())
        T_exact   = sum(counts_kc[k][k] for k in counts_kc) / max(total_all, 1)
        T_zero    = sum(counts_kc[k][0] for k in counts_kc) / max(total_all, 1)
        T_one     = sum(counts_kc[k][1] for k in counts_kc) / max(total_all, 1)
        T_gt1     = sum(counts_kc[k][c]
                        for k in counts_kc
                        for c in counts_kc[k] if c > 1) / max(total_all, 1)

        # Per-k T[k,k,k]
        Tkk_2 = T_kc(2, 2)
        Tkk_3 = T_kc(3, 3)
        Tkk_4 = T_kc(4, 4)

        # ── Verdict ───────────────────────────────────────────
        cond1 = frac_multi > 0.05
        # Condition 2: is T strictly increasing in c?
        # Measure: T[k,*,c>1] should be >> T[k,*,c=1]
        cond2 = T_gt1 > 0.15 and Tkk_2 > 0.10

        if not cond1 and not cond2:
            verdict = "FAIL: no routing + no persistence"
        elif not cond1:
            verdict = "FAIL: no routing (algebraic)"
        elif not cond2:
            verdict = "FAIL: no persistence"
        else:
            verdict = "CONDITIONS MET"

        label = ("native"              if delta_t is None
                 else f"{delta_t}s"        if delta_t < 60
                 else f"{delta_t//60}min"   if delta_t < 3600
                 else f"{delta_t//3600}hr")

        results[delta_t] = {
            'frac_multi': frac_multi,
            'T_222'     : Tkk_2,
            'T_333'     : Tkk_3,
            'T_444'     : Tkk_4,
            'T_zero'    : T_zero,
            'T_one'     : T_one,
            'T_gt1'     : T_gt1,
            'n_unique'  : n_unique,
            'verdict'   : verdict,
            'counts_kc' : dict(counts_kc),
            'total_by_k': dict(total_by_k),
        }

        print(f"{label:>8} | {frac_multi:>10.4f} | "
              f"{Tkk_2:>13.4f} | {Tkk_3:>13.4f} | {Tkk_4:>13.4f} | "
              f"{T_zero:>10.4f} | {T_one:>10.4f} | {T_gt1:>11.4f} | "
              f"{n_unique:>9} | {verdict:>28}")

    print("="*110)

    # ── Per-k detailed breakdown for sweet-spot delta_t ───────
    print("\n--- Full T[k,c] distribution for each delta_t ---")
    for delta_t, res in results.items():
        label = ("native"              if delta_t is None
                 else f"{delta_t}s"        if delta_t < 60
                 else f"{delta_t//60}min"   if delta_t < 3600
                 else f"{delta_t//3600}hr")
        print(f"\n  delta_t={label}:")
        print(f"  {'k':>4} | {'n_trans':>8} | " +
              " | ".join(f"{'c='+str(c):>8}" for c in range(8)))
        print("  " + "-"*80)
        for k in sorted(res['counts_kc'].keys()):
            if k > 8:
                continue
            total = res['total_by_k'].get(k, 0)
            if total == 0:
                continue
            row = " | ".join(
                f"{res['counts_kc'][k].get(c, 0)/total:>8.3f}"
                for c in range(8)
            )
            print(f"  {k:>4} | {total:>8} | {row}")

    print("""
INTERPRETATION:
  frac_multi = 0    → HMM = null ALGEBRAICALLY (no routing choice)
  T[k,*,c>1] >> 0  → real overlap beyond trivial walker sharing
  T[k,k,k]         → exact same group reappears (strongest signal)
  T[k,*,0]  >> 0   → many completely new groups (weak signal context)

  CONDITIONS MET means:
    frac_multi > 0.05   (routing choice exists)
    T[k,k,k]   > 0.10  AND T[k,*,c>1] > 0.15
    (group overlap is above chance — HMM can exploit this)
""")

    return results

def check_hyperedge_persistence_sociopatterns_cohesion(
    path_folder, dataset_name,
    delta_T_seconds = [20, 60, 300, 3600],  # 1 timestamp, 1min, 5min, 1hr
):
    """
    For SocioPatterns data:
    For each clique (hyperedge) at time t with size >= 3,
    find all subsequent contacts involving ANY member of that clique
    within delta_T seconds. Then measure:
    
      - exact_recur        : fraction where exact clique reappears
      - partial_cohesion   : fraction of window contacts containing ≥2 clique members
      - mean_overlap_k     : mean number of clique members per window contact
      - frac_pairwise_only : fraction where NO window contact has ≥2 clique members
    
    delta_T_seconds tuned to SocioPatterns resolution (20s per timestamp)
    """
    import networkx as nx

    contact_data = load_contacts_window(path_folder=path_folder,name_file=dataset_name, delta_t=delta_T)
    # ── Build structures ───────────────────────────────────────
    by_time = defaultdict(list)
    for t, i, j in zip(contact_data['t'], contact_data['i'], contact_data['j']):
        by_time[int(t)].append((int(i), int(j)))

    sorted_times = sorted(by_time.keys())
    T = len(sorted_times)
    print(f"Unique timestamps : {T}")
    print(f"Time resolution   : {sorted_times[1]-sorted_times[0]}s "
          f"(min gap)")

    # ── Build cliques at each timestamp ───────────────────────
    print("Building cliques per timestamp...")
    cliques_by_time = {}   # t → list of frozensets
    for t in tqdm(sorted_times):
        G = nx.Graph()
        G.add_edges_from(by_time[t])
        cliques = [frozenset(c) for c in nx.find_cliques(G) if len(c) >= 2]
        cliques_by_time[t] = cliques

    # ── Flat list of (t, frozenset) for all cliques ────────────
    all_cliques = []
    for t in sorted_times:
        for c in cliques_by_time[t]:
            all_cliques.append((t, c))

    N             = len(all_cliques)
    all_nodes     = set()
    for _, c in all_cliques:
        all_nodes |= c
    N_total_nodes = len(all_nodes)
    print(f"Total cliques     : {N}")
    print(f"Total nodes       : {N_total_nodes}")

    # ── Build per-person timeline: person → sorted (t, clique) ─
    by_person = defaultdict(list)
    for t, clique in all_cliques:
        for person in clique:
            by_person[person].append((t, clique))
    # Already sorted by t since all_cliques is built from sorted_times

    # ── For each delta_T, compute cohesion metrics ─────────────
    print("\n" + "="*90)
    print(f"{'delta_T':>10} | {'exact_recur':>11} | {'partial_cohesion':>16} | "
          f"{'mean_overlap_k':>14} | {'frac_pairwise_only':>18} | {'n_anchors':>9}")
    print("="*90)

    results = {}

    for delta_T in delta_T_seconds:

        exact_recurrences  = []
        partial_cohesions  = []
        mean_overlaps      = []
        pairwise_only      = []
        n_anchors          = 0

        for t_anchor, group_anchor in all_cliques:

            # Only test groups of size >= 3
            if len(group_anchor) < 3:
                continue

            n_anchors += 1

            # Find all cliques involving ANY member of group_anchor
            # strictly AFTER t_anchor and within delta_T seconds
            window_cliques = []
            for person in group_anchor:
                for t_k, clique_k in by_person[person]:
                    if t_k <= t_anchor:
                        continue
                    if t_k > t_anchor + delta_T:
                        break
                    if clique_k == group_anchor and t_k == t_anchor:
                        continue   # skip anchor itself
                    window_cliques.append((t_k, clique_k))

            # Deduplicate (same clique can appear via multiple members)
            window_cliques = list({(t, c) for t, c in window_cliques})

            if not window_cliques:
                pairwise_only.append(1.0)
                exact_recurrences.append(0.0)
                partial_cohesions.append(0.0)
                continue

            # For each window clique, count overlap with anchor group
            overlaps    = []
            n_cohesive  = 0
            exact_found = False

            for t_k, clique_k in window_cliques:
                overlap_k = len(group_anchor & clique_k)
                overlaps.append(overlap_k)
                if overlap_k >= 2:
                    n_cohesive += 1
                if clique_k == group_anchor:
                    exact_found = True

            exact_recurrences.append(1.0 if exact_found else 0.0)
            partial_cohesions.append(n_cohesive / len(window_cliques))
            mean_overlaps.append(np.mean(overlaps))
            pairwise_only.append(
                1.0 if all(o <= 1 for o in overlaps) else 0.0
            )

        label = (f"{delta_T}s"       if delta_T < 60
                 else f"{delta_T//60}min"  if delta_T < 3600
                 else f"{delta_T//3600}hr")

        results[delta_T] = {
            'exact_recurrence'  : np.mean(exact_recurrences),
            'partial_cohesion'  : np.mean(partial_cohesions),
            'mean_overlap_k'    : np.mean(mean_overlaps) if mean_overlaps else 0.0,
            'frac_pairwise_only': np.mean(pairwise_only),
            'n_anchors'         : n_anchors,
        }

        print(f"{label:>10} | {np.mean(exact_recurrences):>11.4f} | "
              f"{np.mean(partial_cohesions):>16.4f} | "
              f"{np.mean(mean_overlaps) if mean_overlaps else 0.0:>14.4f} | "
              f"{np.mean(pairwise_only):>18.4f} | "
              f"{n_anchors:>9}")

    print("="*90)
    print("\nCOLUMN DEFINITIONS:")
    print("  exact_recur       : fraction of anchors where exact clique reappears")
    print("  partial_cohesion  : fraction of window cliques containing ≥2 anchor members")
    print("  mean_overlap_k    : mean number of anchor members in each window clique")
    print("  frac_pairwise_only: fraction of anchors where NO window clique has ≥2 members")
    print("\nEXPECTED PATTERN vs EMAIL-EU:")
    print("  SocioPatterns: groups persist across consecutive 20s timestamps")
    print("    → exact_recur HIGH at 20s, decays at 1hr")
    print("    → frac_pairwise_only LOW at 20s (groups survive)")
    print("  Email-Eu: groups ephemeral at hop level, persistent only weekly")
    print("    → exact_recur LOW at 1hr, only 43% at 1wk")
    print("    → frac_pairwise_only HIGH at 1hr")
    print("\n  The contrast between the two datasets is the core empirical finding:")
    print("  SocioPatterns HAS hop-level group persistence → HMM SHOULD win there")
    print("  Email-Eu lacks it                            → HMM correctly finds Δ≈0")

    return results

def check_hyperedge_persistence_sociopatterns(
    contact_data,
    delta_t_indices = [1, 2, 5, 10, 20, 50, 100],   # in number of timestamps
):
    """
    For SocioPatterns data (pairwise contacts → clique hyperedges):
    
    At each timestamp t, reconstruct the hyperedges as maximal cliques
    of simultaneous contacts. Then for each delta_t (in timestamp indices),
    check:
    
      1. EXACT SURVIVAL: fraction of hyperedges at t that appear IDENTICALLY at t+delta_t
      2. JACCARD OVERLAP: mean Jaccard between hyperedges at t and their
                          best-matching hyperedge at t+delta_t
      3. HYPERGRAPH DIVERSITY: number of distinct hyperedges at t+delta_t
                               (if this collapses to 1, the aggregation is too coarse)
    
    Parameters
    ----------
    contact_data : dict with keys 't', 'i', 'j'
    delta_t_indices : list of int
        Number of timestamp steps to look ahead
    """
    # ── Build timestamp → set of simultaneous contacts ────────
    by_time = defaultdict(set)
    for t, i, j in zip(contact_data['t'], contact_data['i'], contact_data['j']):
        by_time[int(t)].add((int(i), int(j)))
        by_time[int(t)].add((int(j), int(i)))

    sorted_times = sorted(by_time.keys())
    T = len(sorted_times)
    time_to_idx = {t: idx for idx, t in enumerate(sorted_times)}

    # ── Build hyperedges at each timestamp via clique detection ──
    import networkx as nx

    print("Building hyperedges at each timestamp...")
    hyperedges_by_idx = {}

    for idx, t in enumerate(tqdm(sorted_times)):
        contacts = by_time[t]
        if not contacts:
            hyperedges_by_idx[idx] = set()
            continue
        G = nx.Graph()
        G.add_edges_from(contacts)
        cliques = [frozenset(c) for c in nx.find_cliques(G) if len(c) >= 2]
        hyperedges_by_idx[idx] = set(cliques)

    # ── For each delta_t, compute persistence metrics ─────────
    print("\n" + "="*65)
    print(f"{'delta_t':>8} | {'exact_survival':>14} | {'mean_jaccard':>12} | "
          f"{'n_distinct_edges_t':>18} | {'n_distinct_edges_t+dt':>21}")
    print("="*65)

    results = {}

    for delta_t in delta_t_indices:
        exact_survivals = []
        jaccards        = []
        n_edges_t       = []
        n_edges_tdt     = []

        for idx in range(T - delta_t):
            edges_t   = hyperedges_by_idx[idx]
            edges_tdt = hyperedges_by_idx[idx + delta_t]

            if not edges_t or not edges_tdt:
                continue

            n_edges_t.append(len(edges_t))
            n_edges_tdt.append(len(edges_tdt))

            # EXACT SURVIVAL: fraction of edges at t still present at t+delta_t
            survived = edges_t & edges_tdt
            exact_survivals.append(len(survived) / len(edges_t))

            # JACCARD: for each edge at t, find best match at t+delta_t
            for e_t in edges_t:
                best_j = max(
                    len(e_t & e_tdt) / len(e_t | e_tdt)
                    for e_tdt in edges_tdt
                ) if edges_tdt else 0.0
                jaccards.append(best_j)

        if not exact_survivals:
            continue

        mean_survival  = np.mean(exact_survivals)
        mean_jaccard   = np.mean(jaccards)
        mean_n_t       = np.mean(n_edges_t)
        mean_n_tdt     = np.mean(n_edges_tdt)

        results[delta_t] = {
            'exact_survival' : mean_survival,
            'mean_jaccard'   : mean_jaccard,
            'mean_n_edges_t' : mean_n_t,
            'mean_n_edges_tdt': mean_n_tdt,
        }

        print(f"{delta_t:>8} | {mean_survival:>14.4f} | {mean_jaccard:>12.4f} | "
              f"{mean_n_t:>18.1f} | {mean_n_tdt:>21.1f}")

    print("="*65)
    print("\nINTERPRETATION:")
    print("  exact_survival → 0  : hyperedges are ephemeral (supports Δ≈0)")
    print("  mean_jaccard   → 0  : groups fully dissolve between steps")
    print("  n_distinct_edges → 1: time window too large, one giant hyperedge")
    return results


import numpy as np
from collections import defaultdict
def run_hmm_test(path_folder,dataset_name, delta_t=20, min_contacts=10):

    contact_data = load_contacts(path_folder=path_folder, name_file=dataset_name)


    by_person = defaultdict(list)
    for t, i, j in zip(contact_data['t'], contact_data['i'], contact_data['j']):
        by_person[int(i)].append((int(t), int(j)))
        by_person[int(j)].append((int(t), int(i)))
    for f in by_person:
        by_person[f].sort()

    def get_groups_at(f, t):
        groups_at_t = defaultdict(set)
        for tau, c in by_person[f]:
            if t - delta_t <= tau <= t:
                groups_at_t[tau].add(c)
        return [frozenset(members | {f}) 
                for members in groups_at_t.values()]

    all_deltas = []

    for f, contacts in by_person.items():
        if len(contacts) < min_contacts:
            continue

        hmm_ll  = 0.0
        null_ll = 0.0
        n_steps = 0

        # Belief state: distribution over PREVIOUS groups
        # Uniform at start — no information yet
        prev_belief = None   # dict {group -> weight}

        for step, (t, v) in enumerate(contacts):

            groups = get_groups_at(f, t)
            if not groups:
                prev_belief = None
                continue

            G = len(groups)

            # ── PRIOR over current groups ───────────────────────
            # This is computed from PAST information only — before seeing v
            if prev_belief is None:
                prior = {g: 1.0/G for g in groups}
            else:
                raw = {}
                for g_curr in groups:
                    raw[g_curr] = sum(
                        w * len((g_prev - {f}) & (g_curr - {f}))  # exclude focal person
                        for g_prev, w in prev_belief.items()
                    )
                total = sum(raw.values())
                if total <= 0:
                    prior = {g: 1.0/G for g in groups}
                else:
                    prior = {g: raw[g]/total for g in groups}

            # ── EMISSION: P(v | group) ──────────────────────────
            def B(g):
                return (1.0/len(g)) if v in g else 0.0

            # ── NULL: uniform prior, emit v ─────────────────────
            p_null = sum((1.0/G) * B(g) for g in groups)

            # ── HMM: overlap-weighted prior, emit v ─────────────
            p_hmm  = sum(prior[g] * B(g) for g in groups)

            if p_null <= 0 or p_hmm <= 0:
                prev_belief = None
                continue

            null_ll += np.log(p_null)
            hmm_ll  += np.log(p_hmm)
            n_steps += 1

            # ── UPDATE BELIEF using Bayes: posterior over groups ─
            # Now we use v to update — AFTER computing likelihoods
            posterior = {}
            for g in groups:
                posterior[g] = prior[g] * B(g)
            post_sum = sum(posterior.values())

            if post_sum > 0:
                prev_belief = {g: w/post_sum 
                               for g, w in posterior.items()}
            else:
                prev_belief = None

        if n_steps > 0:
            delta = (hmm_ll - null_ll) / n_steps
            all_deltas.append(delta)
            print(f"Person {f:5d} | steps={n_steps:5d} | "
                  f"null={null_ll/n_steps:.4f} | "
                  f"hmm={hmm_ll/n_steps:.4f} | "
                  f"delta={delta:+.4f}")

    all_deltas = np.array(all_deltas)
    print(f"\n{'='*40}")
    print(f"Mean Delta : {all_deltas.mean():+.6f}")
    print(f"Positive   : {(all_deltas > 0).sum()} / {len(all_deltas)}")

    from scipy.stats import wilcoxon
    if len(all_deltas) > 1:
        stat, p = wilcoxon(all_deltas)
        print(f"Wilcoxon p : {p:.4e}")
    print(f"{'='*40}")

    return all_deltas


### STEP I. Extract Empirical Trajectories

def extract_sociopatterns_trajectories(
    path_folder,
    dataset_name,
    n_walkers    = 200,
    max_steps    = 100,
    seed         = 42,
):
    """
    Extract random walk trajectories FROM REAL SocioPatterns contact data.
    
    At each step, the walker is at node v at time t.
    It finds the next timestamp t' > t where v is in contact.
    It then moves to one member of the contact group at t'.
    
    This is NOT simulation. The contact groups are real physical measurements.
    The only randomness is which member of the real group the walker visits.
    
    Returns
    -------
    trajectories : list of dicts
        Each dict has:
          'traj'   : list of node ids (observed)
          'groups' : list of frozensets (hidden states — KNOWN from data)
          'times'  : list of timestamps
    """
    rng = np.random.default_rng(seed)

    contact_data = load_contacts(path_folder=path_folder, name_file=dataset_name)
    # ── Build per-person contact timeline ─────────────────────
    # by_person[v] = sorted list of (t, frozenset of contacts at t)
    by_time = defaultdict(list)
    for t, i, j in zip(contact_data['t'], contact_data['i'], contact_data['j']):
        by_time[int(t)].append((int(i), int(j)))

    sorted_times = sorted(by_time.keys())

    import networkx as nx
    print("Building cliques per timestamp...")
    cliques_by_time = {}
    for t in tqdm(sorted_times):
        G = nx.Graph()
        G.add_edges_from(by_time[t])
        cliques = [frozenset(c) for c in nx.find_cliques(G) if len(c) >= 2]
        cliques_by_time[t] = cliques

    # For each person, sorted list of (t, clique) they appear in
    by_person = defaultdict(list)
    for t in sorted_times:
        for clique in cliques_by_time[t]:
            for person in clique:
                by_person[person].append((t, clique))

    all_nodes    = list(by_person.keys())
    print(f"Total nodes: {len(all_nodes)}")

    # ── Sample trajectories ────────────────────────────────────
    trajectories = []

    for walker_idx in range(n_walkers):
        # Start at a random node at a random time
        start_node = rng.choice(all_nodes)
        if not by_person[start_node]:
            continue

        # Pick a random starting contact event
        start_event_idx = rng.integers(0, len(by_person[start_node]))
        t_curr, group_curr = by_person[start_node][start_event_idx]

        # The walker moves to a random member of the current group
        candidates = list(group_curr - {start_node})
        if not candidates:
            continue

        current_node = int(rng.choice(candidates))
        current_time = t_curr

        traj   = [start_node, current_node]
        groups = [group_curr]          # group that generated hop 0→1
        times  = [t_curr, t_curr]

        for step in range(max_steps - 2):
            # Find next contact event involving current_node
            # strictly after current_time
            events = by_person[current_node]

            # Binary search for first event after current_time
            lo, hi = 0, len(events)
            while lo < hi:
                mid = (lo + hi) // 2
                if events[mid][0] <= current_time:
                    lo = mid + 1
                else:
                    hi = mid

            if lo >= len(events):
                break   # node has no more contacts

            t_next, group_next = events[lo]

            # Walker moves to a random member of group_next
            candidates = list(group_next - {current_node})
            if not candidates:
                break

            next_node = int(rng.choice(candidates))

            traj.append(next_node)
            groups.append(group_next)   # hidden state — KNOWN from sensor data
            times.append(t_next)

            current_node = next_node
            current_time = t_next

        if len(traj) >= 5:
            trajectories.append({
                'traj'  : traj,
                'groups': groups,
                'times' : times
            })

    print(f"Extracted {len(trajectories)} trajectories")
    print(f"Mean length : {np.mean([len(t['traj']) for t in trajectories]):.1f}")
    print(f"Min length  : {min(len(t['traj']) for t in trajectories)}")
    print(f"Max length  : {max(len(t['traj']) for t in trajectories)}")

    return trajectories

def extract_focal_person_trajectories(path_folder, dataset_name, min_length=5, start_index=0):
    

    contact_data = load_contacts(path_folder=path_folder, name_file=dataset_name) 


    unique_times = sorted(set(contact_data['t']))
    start_time   = int(unique_times[start_index])
    print(f"Index {start_index} → physical timestamp t = {start_time}")

    # Build: for each person, list of (t, contact) sorted by time
    by_node = defaultdict(list)
    for t, i, j in zip(contact_data['t'], contact_data['i'], contact_data['j']):
        t, i, j = int(t), int(i), int(j)
        if t >= start_time:
            by_node[i].append((t, j))
            by_node[j].append((t, i))

    trajectories      = {}
    max_t_encountered = start_time

    for focal_node, contacts in by_node.items():
        contacts_sorted = sorted(contacts, key=lambda x: x[0])

        if len(contacts_sorted) < min_length:
            continue

        # traj  = who focal_node talked to, in order
        # times = when each contact happened
        traj  = [c for _, c in contacts_sorted]
        times = [t for t, _ in contacts_sorted]

        max_t_encountered = max(max_t_encountered, times[-1])

        trajectories[focal_node] = [{'traj': traj, 'timestamp': times}]

    print(f"Extracted {len(trajectories)} focal trajectories")
    print(f"Timeline : [{start_time}, {max_t_encountered}]")

    return trajectories, start_time, int(max_t_encountered)


def extract_cohort_trajectories_by_index(path_folder, dataset_name, max_length, start_index=0, beam_width=None, seed=42):
    """
    Extracts trajectories originating strictly at the N-th active timestamp of the dataset.
    Returns the trajectories, the physical start_time, and the maximum timestamp encountered.
    """
    rng = np.random.default_rng(seed)
    contact_data = load_contacts(path_folder=path_folder, name_file=dataset_name)
    
    # 1. Extract the global, sorted timeline to resolve the index
    unique_times = sorted(list(set(contact_data['t'])))
    
    if start_index >= len(unique_times) or start_index < -len(unique_times):
        raise IndexError(f"[FATAL ERROR] start_index {start_index} is out of bounds for timeline of length {len(unique_times)}.")
        
    start_time = unique_times[start_index]
    print(f"Index {start_index} maps to physical timestamp t = {start_time}")
    
    # 2. Typecast and build fast-lookup dictionaries
    by_node = defaultdict(lambda: defaultdict(list))
    for t, i, j in zip(contact_data['t'], contact_data['i'], contact_data['j']):
        by_node[int(i)][t].append(int(j))
        by_node[int(j)][t].append(int(i))

    node_times = {node: sorted(times.keys()) for node, times in by_node.items()}
    trajectories_by_source = defaultdict(list)

    # 3. Initialize stack safely using the resolved physical time
    stack = []
    for node, times_dict in by_node.items():
        if start_time in times_dict:
            contacts_at_start = times_dict[start_time]
            for contact in contacts_at_start:
                stack.append((
                    contact, 
                    start_time, 
                    [node, contact], 
                    [start_time, start_time] 
                ))

    if not stack:
        # This should mathematically never happen if unique_times is built correctly,
        # but leaving the safety catch prevents silent downstream failures.
        print(f"[WARNING] No nodes were active at t={start_time}. Returning empty set.")
        return dict(trajectories_by_source), start_time, start_time

    print(f'Number of strictly rooted starting trajectories: {len(stack)}')
    
    stack_pop = stack.pop
    stack_append = stack.append
    
    pbar = tqdm(desc="Evaluating cohort branches", unit=" paths", total=None)
    ops_counter = 0
    max_t_encountered = start_time
    
    while stack:
        current_node, current_time, current_path, current_times = stack_pop()
        start_node = current_path[0]
        
        ops_counter += 1
        if ops_counter % 10000 == 0:
            pbar.update(10000)
            
        if current_time > max_t_encountered:
            max_t_encountered = current_time
        
        if len(current_path) >= max_length:
            trajectories_by_source[start_node].append({
                'timestamp': current_times,
                'traj': current_path
            })
            continue
            
        times_array = node_times[current_node]
        idx = bisect.bisect_right(times_array, current_time)
        
        if idx == len(times_array):
            trajectories_by_source[start_node].append({
                'timestamp': current_times,
                'traj': current_path
            })
            continue 
            
        next_time = times_array[idx]
        contacts = by_node[current_node][next_time]
        
        if beam_width is not None and len(contacts) > beam_width:
            contacts = rng.choice(contacts, size=beam_width, replace=False)
            
        for next_node in contacts:
            stack_append((
                next_node, 
                next_time, 
                current_path + [next_node],
                current_times + [next_time]
            ))

    pbar.update(ops_counter % 10000)
    pbar.close()

    print(f"Extraction complete. Timeline required: [{start_time}, {max_t_encountered}]")
    
    # MUST return start_time so the downstream hypergraph builder knows the lower bound
    return dict(trajectories_by_source), start_time, max_t_encountered



def extract_maximal_empirical_trajectories(path_folder, dataset_name, 
                                           min_length=None, max_length=None, beam_width=None, seed=42):
    """
    Extracts strictly time-respecting, MAXIMAL causal trajectories.
    Optimized with binary search and high-performance chunked progress telemetry.
    """
    rng = np.random.default_rng(seed)
    contact_data = load_contacts(path_folder=path_folder, name_file=dataset_name)
    
    by_node = defaultdict(lambda: defaultdict(list))
    for t, i, j in zip(contact_data['t'], contact_data['i'], contact_data['j']):
        by_node[int(i)][t].append(int(j))
        by_node[int(j)][t].append(int(i))

    node_times = {node: sorted(times.keys()) for node, times in by_node.items()}
    trajectories_by_source = defaultdict(list)

    stack = []
    for node, times in node_times.items():
        first_time = times[0]
        contacts_at_first_time = by_node[node][first_time]
        
        for contact in contacts_at_first_time:
            stack.append((
                contact, 
                first_time, 
                [node, contact], 
                [first_time, first_time] 
            ))

    print(f'Number of strictly root starting trajectories: {len(stack)}')
    
    stack_pop = stack.pop
    stack_append = stack.append
    
    # Initialize the progress bar. 
    # Since we don't know the exact final size of the exponential tree, total=None.
    # It will display the iterations per second (it/s) and total paths processed.
    pbar = tqdm(desc="Evaluating causal branches", unit=" paths", total=None)
    ops_counter = 0
    
    while stack:
        current_node, current_time, current_path, current_times = stack_pop()
        start_node = current_path[0]
        
        # Telemetry update (strictly chunked to prevent UI rendering bottlenecks)
        ops_counter += 1
        if ops_counter % 10000 == 0:
            pbar.update(10000)
        
        if max_length is not None and len(current_path) >= max_length:
            trajectories_by_source[start_node].append({
                'timestamp': current_times,
                'traj': current_path
            })
            continue
            
        times_array = node_times[current_node]
        idx = bisect.bisect_right(times_array, current_time)
        
        if idx == len(times_array):
            if min_length is None or len(current_path) >= min_length:
                trajectories_by_source[start_node].append({
                    'timestamp': current_times,
                    'traj': current_path
                })
            continue 
            
        next_time = times_array[idx]
        contacts = by_node[current_node][next_time]
        
        if beam_width is not None and len(contacts) > beam_width:
            contacts = rng.choice(contacts, size=beam_width, replace=False)
            
        for next_node in contacts:
            stack_append((
                next_node, 
                next_time, 
                current_path + [next_node],
                current_times + [next_time]
            ))

    # Catch any remaining counts that didn't neatly divide by 10,000
    pbar.update(ops_counter % 10000)
    pbar.close()

    return dict(trajectories_by_source)


def extract_maximal_empirical_trajectories_original(path_folder, dataset_name, 
                                           min_length=None, max_length=None, beam_width=None, seed=42):
    """
    Extracts strictly time-respecting, MAXIMAL causal trajectories.
    Utilizes an iterative explicit stack and root-only initialization.
    
    Returns a dictionary grouped by origin node:
    { origin_node: [{'timestamp': [t_list], 'traj': [node_list]}, ...] }
    """
    rng = np.random.default_rng(seed)
    contact_data = load_contacts(path_folder=path_folder, name_file=dataset_name)
    
    by_node = defaultdict(lambda: defaultdict(list))
    for t, i, j in zip(contact_data['t'], contact_data['i'], contact_data['j']):
        by_node[i][t].append(j)
        by_node[j][t].append(i)

    node_times = {node: sorted(times.keys()) for node, times in by_node.items()}
    
    # NEW: Dictionary to group trajectories by their starting node
    trajectories_by_source = defaultdict(list)

    # 1. Initialize the explicit stack strictly at TEMPORAL ROOTS
    stack = []
    
    for node, times in node_times.items():
        first_time = times[0]
        contacts_at_first_time = by_node[node][first_time]
        
        for contact in contacts_at_first_time:
            # We now track the parallel timeline: [time_at_node, time_at_contact]
            stack.append((
                int(contact), 
                first_time, 
                [int(node), int(contact)], 
                [first_time, first_time] 
            ))

    print(f'Number of strictly root starting trajectories: {len(stack)}')
    
    # 2. Process the stack iteratively
    while stack:
        # Unpack the parallel arrays
        current_node, current_time, current_path, current_times = stack.pop()
        
        # Identify the strict origin node of this specific cascade
        start_node = current_path[0]
        
        # Enforce max_length during exploration to prevent RAM explosion
        if max_length is not None and len(current_path) >= max_length:
            trajectories_by_source[start_node].append({
                'timestamp': current_times,
                'traj': current_path
            })
            continue
            
        future_times = [t for t in node_times[current_node] if t > current_time]
        
        # THE TERMINATION CONDITION
        if not future_times:
            if min_length is None or len(current_path) >= min_length:
                trajectories_by_source[start_node].append({
                    'timestamp': current_times,
                    'traj': current_path
                })
            continue 
            
        next_time = future_times[0]
        contacts = by_node[current_node][next_time]
        
        if beam_width is not None and len(contacts) > beam_width:
            contacts = rng.choice(contacts, size=beam_width, replace=False)
            
        # Push all future branches onto the stack, appending to both parallel lists
        for next_node in contacts:
            stack.append((
                int(next_node), 
                next_time, 
                current_path + [int(next_node)],
                current_times + [next_time]
            ))

    # Convert defaultdict back to standard dict for output purity
    return dict(trajectories_by_source)



### STEP II. Constructing Temporal Hypergraph 
def build_temporal_hypergraph_truncated(path_folder, dataset_name, max_t_encountered, start_time, delta_t=0):
    """
    Constructs the temporal hypergraph strictly up to the timeline boundary 
    required by the trajectories, completely ignoring downstream data.
    Includes consecutive timestamp hyperedge overlap diagnostics.
    """
    contact_data = load_contacts(path_folder=path_folder, name_file=dataset_name) 

    unique_raw_nodes = set(contact_data['i']).union(set(contact_data['j']))
    idx_to_node = sorted(unique_raw_nodes, key=stable_key_node)
    node_to_idx = {node: idx for idx, node in enumerate(idx_to_node)}
    num_nodes = len(idx_to_node)

    edges_by_time = defaultdict(list)
    for t, u, v in zip(contact_data['t'], contact_data['i'], contact_data['j']):
        if t <= start_time + max_t_encountered and t>= start_time:
            edges_by_time[t].append((u, v))
        
    sorted_times = sorted(edges_by_time.keys())
    print(f'Number of truncated timestamps to process: {len(sorted_times)}')
    
    max_edge_size = 2
    temporal_data = {}
    
    # --- ADDED: State tracker for the previous timestamp's edges ---
    prev_canonical_edges = set()
    
    for current_t in tqdm(sorted_times, desc="Building Truncated Hypergraphs"):
        window_start = current_t - delta_t
        
        G_t = nx.Graph()
        
        start_idx = bisect.bisect_left(sorted_times, window_start)
        end_idx = bisect.bisect_right(sorted_times, current_t)
        
        for i in range(start_idx, end_idx):
            G_t.add_edges_from(edges_by_time[sorted_times[i]])
        
        G_t.remove_nodes_from(list(nx.isolates(G_t)))
        raw_hyperedges = [c for c in nx.find_cliques(G_t) if len(c) > 1]
        
        if not raw_hyperedges:
            prev_canonical_edges = set() # Reset if the graph vanishes
            continue
            
        canonical_edges = canonicalize_edge_list(raw_hyperedges)
        
        E_t_size = len(canonical_edges)
        
        max_size = max([len(edge) for edge in canonical_edges])
        if max_size > max_edge_size:
            max_edge_size = max_size
        
        edge_to_idx = {edge: idx for idx, edge in enumerate(canonical_edges)}
        
        row_R, col_R, data_R = [], [], []
        row_W, col_W, data_W = [], [], []
        
        for e_idx, e_nodes in enumerate(canonical_edges):
            e_size = len(e_nodes)
            mapped_nodes = [node_to_idx[raw_v] for raw_v in e_nodes]
            
            row_R.extend([e_idx] * e_size)
            col_R.extend(mapped_nodes)
            data_R.extend([1.0] * e_size)
            
            row_W.extend(mapped_nodes)
            col_W.extend([e_idx] * e_size)
            data_W.extend([float(e_size)] * e_size)
                
        R_t = sp.csr_matrix((data_R, (row_R, col_R)), shape=(E_t_size, num_nodes))
        W_t = sp.csc_matrix((data_W, (row_W, col_W)), shape=(num_nodes, E_t_size))
        
        Ht = xgi.Hypergraph()
        Ht.add_edges_from(canonical_edges)
        
        temporal_data[current_t] = {
            'R_t': R_t,
            'W_t': W_t,
            'H_t': Ht,
            'edge_map': edge_to_idx,
        }
        
    return temporal_data, node_to_idx, max_edge_size


def stable_key_node(x):
    return str(x)

def stable_key_edge(edge):
    # Sorts edges first by length, then lexicographically by node strings
    return (len(edge), tuple(str(v) for v in edge))

def canonicalize_edge_list(edges: Iterable[Iterable[Any]]) -> List[Tuple[Any, ...]]:
    """
    Returns a deterministic list of hyperedges. Nodes within each hyperedge 
    are sorted, and the hyperedges themselves are sorted canonically.
    """
    norm = [tuple(sorted(edge, key=stable_key_node)) for edge in edges]
    norm.sort(key=stable_key_edge)
    return norm

def build_temporal_hypergraph_instantaneous(path_folder: str, dataset_name: str):
    """
    Constructs sparse Reception (R_t) and Weight (W_t) matrices purely on 
    instantaneous raw time steps, returning explicit bi-directional mappings.
    
    Returns
    -------
    temporal_data : dict
        Mapping time t -> {
            'R_t': scipy.sparse.csr_matrix,
            'W_t': scipy.sparse.csc_matrix,
            'Ht': xgi.Hypergraph(),
            'edge_to_idx': dict,
            'idx_to_edge': list
        }
    global_node_maps : tuple (node_to_idx, idx_to_node)
    """
    # 1. Load data
    contact_data = load_contacts(path_folder=path_folder, name_file=dataset_name) 

    # 2. Extract Global Canonical Node Mapping
    unique_raw_nodes = set(contact_data['i']).union(set(contact_data['j']))
    idx_to_node = sorted(unique_raw_nodes, key=stable_key_node)
    node_to_idx = {node: idx for idx, node in enumerate(idx_to_node)}
    num_nodes = len(idx_to_node)

    # 3. Group edges strictly by instantaneous timestamp
    edges_by_time = defaultdict(list)
    for t, u, v in zip(contact_data['t'], contact_data['i'], contact_data['j']):
        edges_by_time[t].append((u, v))
        
    max_edge_size = 2
    temporal_data = {}
    
    # 4. Iterate through each active timestamp
    for current_t, edges in edges_by_time.items():
        G_t = nx.Graph()
        G_t.add_edges_from(edges)
        
        # Extract MAXIMAL cliques at time t
        raw_hyperedges = [c for c in nx.find_cliques(G_t) if len(c) > 1]
        
        if not raw_hyperedges:
            continue
            
        # CANONICALIZE THE HYPEREDGES
        canonical_edges = canonicalize_edge_list(raw_hyperedges)
        E_t_size = len(canonical_edges)
        max_size = max([len(edge) for edge in canonical_edges])
        if max_size > max_edge_size:
            max_edge_size = max_size
        
        # Build local edge mapping for time t
        edge_to_idx = {edge: idx for idx, edge in enumerate(canonical_edges)}
        
        row_R, col_R, data_R = [], [], []
        row_W, col_W, data_W = [], [], []
        
        for e_idx, e_nodes in enumerate(canonical_edges):
            e_size = len(e_nodes)
            
            for raw_v in e_nodes:
                # Map the raw node ID to its deterministic global index
                v_idx = node_to_idx[raw_v]
                
                row_R.append(e_idx)
                col_R.append(v_idx)
                data_R.append(1.0)
                
                row_W.append(v_idx)
                col_W.append(e_idx)
                data_W.append(float(e_size))
                
        # Build sparse matrices with strictly mapped dimensions
        R_t = sp.csr_matrix((data_R, (row_R, col_R)), shape=(E_t_size, num_nodes))
        W_t = sp.csc_matrix((data_W, (row_W, col_W)), shape=(num_nodes, E_t_size))
        
        # Build Hypergraph
        Ht = xgi.Hypergraph()
        Ht.add_edges_from(canonical_edges)
        temporal_data[current_t] = {
            'R_t': R_t,
            'W_t': W_t,
            'H_t': Ht,
            'edge_map': edge_to_idx,
        }
        
    return temporal_data, node_to_idx, max_edge_size


def build_temporal_hypergraph(path_folder: str, dataset_name: str, delta_t: int = 300):
    """
    Constructs sparse Reception (R_t) and Weight (W_t) matrices.
    Aggregates raw dyadic interactions over a sliding backward window [t - delta_t, t]
    to counteract asynchronous sensor ping delays and recover physical cliques.
    """
    # 1. Load data
    contact_data = load_contacts(path_folder=path_folder, name_file=dataset_name) 

    # 2. Extract Global Canonical Node Mapping
    unique_raw_nodes = set(contact_data['i']).union(set(contact_data['j']))
    idx_to_node = sorted(unique_raw_nodes, key=stable_key_node)
    node_to_idx = {node: idx for idx, node in enumerate(idx_to_node)}
    num_nodes = len(idx_to_node)

    # 3. Group edges strictly by instantaneous timestamp
    edges_by_time = defaultdict(list)
    for t, u, v in zip(contact_data['t'], contact_data['i'], contact_data['j']):
        edges_by_time[t].append((u, v))
        
    sorted_times = sorted(edges_by_time.keys())
    print('number of times',len(sorted_times))
    max_edge_size = 2
    temporal_data = {}
    
    # 4. Iterate through each active timestamp, applying the backward window
    for current_t in sorted_times:
        window_start = current_t - delta_t
        
        G_t = nx.Graph()
        # Aggregate all edges that fired within [t - delta_t, t]
        for t_val in sorted_times:
            if window_start <= t_val <= current_t:
                G_t.add_edges_from(edges_by_time[t_val])
            elif t_val > current_t:
                break # sorted_times guarantees we can exit early
        
        # Extract MAXIMAL cliques in the aggregated window
        raw_hyperedges = [c for c in nx.find_cliques(G_t) if len(c) > 1 and len(c) < 15]
        
        if not raw_hyperedges:
            continue
            
        # CANONICALIZE THE HYPEREDGES
        canonical_edges = canonicalize_edge_list(raw_hyperedges)
        E_t_size = len(canonical_edges)
        
        # Track dynamic max edge size
        max_size = max([len(edge) for edge in canonical_edges])
        if max_size > max_edge_size:
            max_edge_size = max_size
        
        # Build local edge mapping for time t
        edge_to_idx = {edge: idx for idx, edge in enumerate(canonical_edges)}
        
        row_R, col_R, data_R = [], [], []
        row_W, col_W, data_W = [], [], []
        
        for e_idx, e_nodes in enumerate(canonical_edges):
            e_size = len(e_nodes)
            
            for raw_v in e_nodes:
                v_idx = node_to_idx[raw_v]
                
                row_R.append(e_idx)
                col_R.append(v_idx)
                data_R.append(1.0)
                
                row_W.append(v_idx)
                col_W.append(e_idx)
                data_W.append(float(e_size))
                
        # Build sparse matrices with strictly mapped dimensions
        R_t = sp.csr_matrix((data_R, (row_R, col_R)), shape=(E_t_size, num_nodes))
        W_t = sp.csc_matrix((data_W, (row_W, col_W)), shape=(num_nodes, E_t_size))
        
        # Build Hypergraph
        Ht = xgi.Hypergraph()
        Ht.add_edges_from(canonical_edges)
        
        temporal_data[current_t] = {
            'R_t': R_t,
            'W_t': W_t,
            'H_t': Ht,
            'edge_map': edge_to_idx,
        }
        
    return temporal_data, node_to_idx, max_edge_size




### STEP III. Transition Rules Between Hidden States

def get_jaccard(x, y):
    """
    Returns Jaccard coefficient
    """
    x = set(x)
    y = set(y)
    return len(x.intersection(y))/len(x.union(y))

def normalize_by_row(matrix):
    """
    Normalize numpy matrix by row.
    """
    row_sums = matrix.sum(axis=1)
    new_matrix = matrix / row_sums[:, np.newaxis]
    return new_matrix


def normalize_by_row(matrix):
    """
    Safely normalizes a matrix by row sums.
    Strictly handles 'empirical holes' where a specific group size 
    never acts as a valid transition source, preventing NaN crashes.
    """
    matrix_float = matrix.astype(float)
    row_sums = matrix_float.sum(axis=1)
    
    # Safe division: where row_sum is 0, leave the output row as 0.0
    norm_matrix = np.divide(
        matrix_float, 
        row_sums[:, np.newaxis], 
        out=np.zeros_like(matrix_float), 
        where=row_sums[:, np.newaxis] != 0
    )
    return norm_matrix

def normalize_transition_matrix(T):
    """
    Normalizes the transition matrix, first penalizing by target group size,
    then converting rows to probability distributions.
    """
    # Normalising by size of the target group (column index+1)
    # This matches your exact original code.
    norm_T = T / (np.arange(T.shape[-1]) + 1)

    # Normalizing matrix by row safely
    norm_matrix = normalize_by_row(norm_T)

    return norm_matrix


def get_transition_matrix(Hs, max_k=20, normed=True):
    """
    Executes the transition matrix calculation strictly on GPU via PyTorch.
    Bypasses PyTorch sparse API limitations via microscopic dynamic dense casting.
    """
    if not torch.cuda.is_available():
        raise RuntimeError("[FATAL ERROR] CUDA is not available to PyTorch.")
        
    device = torch.device('cuda')
    timestamps = sorted(list(Hs.keys()))
    
    # Initialize the T matrix directly on the GPU
    T_gpu = torch.zeros((max_k, max_k), dtype=torch.int32, device=device)
    
    # 1. Global Node Mapping (CPU)
    all_nodes = set()
    for H in Hs.values():
        all_nodes.update(H.nodes)
    node_to_idx = {n: i for i, n in enumerate(all_nodes)}
    N = len(node_to_idx)
    
    gpu_incidence_matrices = {}
    gpu_edge_sizes = {}
    
    print("Pre-loading temporal matrices into PyTorch VRAM...")
    for t in timestamps:
        H = Hs[t]
        edges = list(H.edges)
        E = len(edges)
        
        row, col = [], []
        sizes = np.zeros(E, dtype=int)
        
        for e_idx, e_id in enumerate(edges):
            nodes = H._edge[e_id]
            sizes[e_idx] = len(nodes)
            for n in nodes:
                row.append(e_idx)
                col.append(node_to_idx[n])
                
        if E > 0:
            # Build PyTorch Sparse COO Tensors natively
            indices = torch.tensor([row, col], dtype=torch.int64, device=device)
            # Use float32 for values as torch.mm natively prefers floats for dense mult
            values = torch.ones(len(row), dtype=torch.float32, device=device)
            R_gpu = torch.sparse_coo_tensor(indices, values, size=(E, N), device=device)
        else:
            R_gpu = torch.sparse_coo_tensor(
                torch.empty((2, 0), dtype=torch.int64, device=device),
                torch.empty(0, dtype=torch.float32, device=device),
                size=(0, N), device=device
            )
            
        gpu_incidence_matrices[t] = R_gpu
        gpu_edge_sizes[t] = torch.tensor(sizes, dtype=torch.int32, device=device)

    # 3. The Pure GPU Evaluation Loop
    for idx in tqdm(range(len(timestamps) - 1), desc="PyTorch CUDA Multiplication"):
        t_curr = timestamps[idx]
        t_next = timestamps[idx + 1]
        
        R_sparse_curr = gpu_incidence_matrices[t_curr]
        R_sparse_next = gpu_incidence_matrices[t_next]
        
        if R_sparse_curr.shape[0] == 0 or R_sparse_next.shape[0] == 0:
            continue
            
        # ALGORITHMIC LEAP: Dynamic Dense Casting
        # Cast to dense instantly on the GPU. For E < 1000, this is blazing fast.
        R_curr = R_sparse_curr.to_dense()
        R_next = R_sparse_next.to_dense()
        
        # Dense matrix multiplication: C shape is (E_curr, E_next)
        C = torch.mm(R_curr, R_next.t()).to(torch.int32)
        
        # Extract coordinates directly on the GPU where intersection > 0
        curr_indices, next_indices = (C > 0).nonzero(as_tuple=True)
        
        if len(curr_indices) == 0:
            continue
            
        shared_counts = C[curr_indices, next_indices]
        
        sizes_curr = gpu_edge_sizes[t_curr][curr_indices]
        sizes_next = gpu_edge_sizes[t_next][next_indices]
        
        # VECTORIZED GPU RULES EVALUATION
        valid_mask = (sizes_curr <= max_k) & (sizes_next <= max_k)
        identity_mask = (sizes_curr == sizes_next) & (shared_counts == sizes_curr)
        final_mask = valid_mask & (~identity_mask)
        
        # Filter arrays using the boolean mask
        k_curr_filtered = sizes_curr[final_mask] - 1
        k_next_filtered = sizes_next[final_mask] - 1
        counts_filtered = shared_counts[final_mask]
        
        if len(counts_filtered) == 0:
            continue
            
        # TENSOR ACCUMULATION
        # Flatten the 2D coordinates into 1D indices for rapid binning
        flat_indices = (k_curr_filtered * max_k + k_next_filtered).to(torch.int64)
        
        # PyTorch bincount accumulates the weights
        T_step_flat = torch.bincount(flat_indices, weights=counts_filtered.to(torch.float32), minlength=max_k * max_k)
        
        # Add to global tensor
        T_gpu += T_step_flat.reshape((max_k, max_k)).to(torch.int32)

    # 4. Return to CPU
    # Pull the final matrix off VRAM into standard NumPy
    T = T_gpu.cpu().numpy().astype(int)

    if normed:
        # Pass to your normalization function
        T = normalize_transition_matrix(T)

    return T


def get_transition_matrix_original(Hs, max_k = None, normed=True):
    """
    Compute the node transition matrix from list of hypergraphs.
    Each entry is the number of times that a node belonging to a group of size k (x-axis)
    joins a different group of size k' (y-axis). The limit max_k is enforced, so if bigger
    groups appear they are not counted. 

    Parameters
    ---------
    Hs: dict
        Input dictionary of xgi.Hypergraphs objects, indexed by time of interaction.
    max_k: int
        Maximal dimension of the transition matrix to compute.
    normed: bool (default=True)
        The output matrix will be normalized by row.
        
    Returns
    -------
    T: np.array
        Transition matrix of shape (max_k, max_k).
    """
    
    #Initializing an empty transition matrix T to fill
    timestamps = list(Hs.keys())
    T = np.zeros((max_k, max_k), dtype=int)
    # Iterate by index rather than integer addition
    for idx in range(len(timestamps) - 1):
        t_current = timestamps[idx]
        t_next = timestamps[idx + 1]
        for n in Hs[t_current].nodes:
            #If the node is also present at time t+1
            if n in Hs[t_next].nodes:
                #Looping over the groups of n at t
                for group_t in Hs[t_current].nodes.memberships(n):
                    #Computing the size of the group as the order of the edge+1
                    k_t = Hs[t_current].order(group_t)+1
                    #Looping over the groups of n at t+1
                    for group_t1 in Hs[t_next].nodes.memberships(n):
                        #Computing the size of the group as the order of the edge+1
                        k_t1 = Hs[t_next].order(group_t1)+1
                        
                        if k_t!=k_t1: #If there is a change in the group size
                            try:
                                T[k_t-1][k_t1-1]+=1       #-1 since it starts from 0
                            except IndexError: #One of the two group sizes is bigger than the provided max_k
                                continue
                        
                        else: #Same group size, but the groups might still be different
                            if get_jaccard(Hs[t_current]._edge[group_t], Hs[t_next]._edge[group_t1])!=k_t:
                                #Groups do not overlap perfectly, so it's OK
                                try:
                                    T[k_t-1][k_t1-1]+=1   #-1 since it starts from 0  
                                except IndexError: #One of the two group sizes is bigger than the provided max_k
                                    continue

    if normed:
        T = normalize_transition_matrix(T)

    return T



def plot_temporal_edge_distribution(Hs, save_path):
    """
    Plots the distribution of hyperedge sizes across all time steps.
    
    Parameters
    ----------
    Hs : dict
        Dictionary of xgi.Hypergraph objects indexed by time.
        
    Returns
    -------
    counts : Counter
        The raw frequency dictionary of {size: count}.
    """
    edge_sizes = []
    
    # Extract the physical size of every edge at every active timestamp
    for t, H in Hs.items():
        for e in H.edges:
            # xgi requires accessing the members to get the true node count
            edge_sizes.append(len(H.edges.members(e)))
            
    if not edge_sizes:
        print("Error: No edges found in the provided temporal hypergraphs.")
        return None

    # Tally the frequencies
    counts = Counter(edge_sizes)
    
    # Sort for plotting
    sizes = sorted(counts.keys())
    frequencies = [counts[s] for s in sizes]
    
    # Generate the visualization
    plt.figure(figsize=(10, 6))
    bars = plt.bar(sizes, frequencies, color='slategray', edgecolor='black', zorder=3)
    
    plt.yscale('log')
    plt.xlabel("Hyperedge Size (k)", fontsize=12)
    plt.ylabel("Total Temporal Occurrences (Log Scale)", fontsize=12)
    plt.title("Empirical Distribution of Group Sizes Across All Time Steps", fontsize=14)
    
    # Ensure every discrete size has a tick mark
    plt.xticks(np.arange(min(sizes), max(sizes) + 1, 1))
    plt.grid(axis='y', linestyle='--', alpha=0.7, zorder=0)
    
    # Annotate the exact counts on top of the bars for rigorous inspection
    for bar in bars:
        yval = bar.get_height()
        plt.text(
            bar.get_x() + bar.get_width()/2, 
            yval * 1.1, 
            int(yval), 
            ha='center', va='bottom', fontsize=10
        )
        
    plt.tight_layout()
    plt.savefig(save_path + "edges_distrib.png")
    
    return counts



def run_methodological_autopsy(Te, trajectories, temporal_data):



    print("\n==================================================")
    print(" INVESTIGATION 2: TOPOLOGICAL EPHEMERALITY")
    print("==================================================")
    
    total_jumps = 0
    cliques_survived = 0
    cliques_dissolved = 0
    
    for start_node, path_list in trajectories.items():
        for path_data in path_list:
            times = path_data['timestamp']
            traj = path_data['traj']
            L = len(traj)
            
            # We need at least a step 1 -> 2 to evaluate survival across a temporal gap
            if L < 3:
                continue 
            
            for step in range(2, L):
                t_prev = times[step - 1]
                t_curr = times[step]
                v_prev = traj[step - 1]                
                edge_map_prev = temporal_data[t_prev]['edge_map']
                edge_map_curr = temporal_data[t_curr]['edge_map']
                
                # 1. Identify all cliques the walker belonged to at t_prev
                cliques_at_t_prev = [edge for edge in edge_map_prev.keys() if v_prev in edge]
                
                # 2. Check if ANY of those exact cliques survived the jump to t_curr
                survival_flag = False
                for edge in cliques_at_t_prev:
                    if edge in edge_map_curr:
                        survival_flag = True
                        break
                        
                total_jumps += 1
                if survival_flag:
                    cliques_survived += 1
                else:
                    cliques_dissolved += 1
                    
    print(f"Total temporal jumps evaluated: {total_jumps}")
    
    if total_jumps > 0:
        surv_pct = (cliques_survived / total_jumps) * 100
        diss_pct = (cliques_dissolved / total_jumps) * 100
        print(f"Jumps where origin cliques SURVIVED:  {cliques_survived} ({surv_pct:.2f}%)")
        print(f"Jumps where origin cliques DISSOLVED: {cliques_dissolved} ({diss_pct:.2f}%)")
        
        if cliques_dissolved == total_jumps:
            print("\n>>> FATAL DIAGNOSIS: 100% Topological Destruction. The empirical network flashes out of existence between every jump. Memory is physically impossible.")
        elif cliques_survived > 0:
            print("\n>>> VERDICT: Cliques DO survive. The Delta = 0.000000 is likely caused by the 'Inertia Paradox' (the walker Abandons the surviving clique).")
    else:
        print("\n>>> FATAL DIAGNOSIS: No valid jumps to evaluate.")
    print("==================================================\n")





##### STEP IV. CK TEST 

def run_ck_test(trajectories, node_map, max_lag=10):
    """
    Chapman-Kolmogorov test on extracted trajectories.
    Estimates P(lag) empirically and checks P(k*lag) ≈ P(lag)^k.
    """
    import numpy as np
    N = len(node_map)

    def estimate_P(trajectories, lag):
        counts = np.zeros((N, N))
        for traj_data in trajectories:
            traj = traj_data['traj']
            for i in range(len(traj) - lag):
                u = node_map.get(traj[i],   -1)
                v = node_map.get(traj[i+lag],-1)
                if u >= 0 and v >= 0:
                    counts[u, v] += 1
        row_sums = counts.sum(axis=1, keepdims=True)
        row_sums[row_sums == 0] = 1
        return counts / row_sums

    print("\n--- Chapman-Kolmogorov Test ---")
    print(f"{'lag k':>6} | {'||P(k) - P(1)^k||_F':>20}")
    print("-" * 32)

    P1 = estimate_P(trajectories, lag=1)
    Pk = np.eye(N)

    ck_errors = []
    for k in range(1, max_lag + 1):
        Pk = Pk @ P1
        Pk_emp = estimate_P(trajectories, lag=k)
        error = np.linalg.norm(Pk_emp - Pk, 'fro')
        ck_errors.append(error)
        print(f"{k:>6} | {error:>20.6f}")

    return ck_errors



def check_edge_multiplicity(
    contact_data,
    delta_t_windows = [0, 20, 60, 300, 3600],
):
    """
    For each node v at each timestamp t, counts how many
    simultaneous hyperedges v belongs to.

    Two regimes:
      delta_t = 0  : strictly simultaneous (native resolution)
      delta_t > 0  : aggregate contacts within [t, t+delta_t]
                     into a single hypergraph, then count

    Reports:
      mean_edges_per_node : mean number of incident hyperedges per node
                            (= 1 means no routing choice → HMM = null)
      frac_multi          : fraction of (node, timestamp) pairs where
                            node belongs to >1 hyperedge
      n_unique_hyperedges : number of distinct hyperedges
                            (diversity check — collapses if window too large)
      mean_edge_size      : mean hyperedge size
    """
    import networkx as nx

    by_time = defaultdict(list)
    for t, i, j in zip(contact_data['t'], contact_data['i'], contact_data['j']):
        by_time[int(t)].append((int(i), int(j)))

    sorted_times = sorted(by_time.keys())
    all_nodes    = set()
    for edges in by_time.values():
        for i, j in edges:
            all_nodes.add(i); all_nodes.add(j)
    N_nodes = len(all_nodes)

    print(f"Total timestamps : {len(sorted_times)}")
    print(f"Total nodes      : {N_nodes}")

    print("\n" + "="*80)
    print(f"{'delta_t':>10} | {'mean_edges/node':>15} | {'frac_multi':>10} | "
          f"{'n_unique_HE':>12} | {'mean_HE_size':>12}")
    print("="*80)

    results = {}

    for delta_t in delta_t_windows:

        edges_per_node  = []   # number of incident hyperedges per (node, t)
        all_hyperedges  = set()
        edge_sizes      = []

        if delta_t == 0:
            # ── Strictly simultaneous ─────────────────────────
            for t in sorted_times:
                G = nx.Graph()
                G.add_edges_from(by_time[t])
                cliques = [frozenset(c) for c in nx.find_cliques(G)
                           if len(c) >= 2]

                if not cliques:
                    continue

                # For each node active at t, count incident cliques
                node_cliques = defaultdict(int)
                for clique in cliques:
                    all_hyperedges.add(clique)
                    edge_sizes.append(len(clique))
                    for node in clique:
                        node_cliques[node] += 1

                for node, count in node_cliques.items():
                    edges_per_node.append(count)

        else:
            # ── Aggregated window [t, t+delta_t] ─────────────
            # For each anchor timestamp t, aggregate all contacts
            # within [t, t+delta_t] into one hypergraph
            # then count incident hyperedges per node
            for t_idx, t_anchor in enumerate(sorted_times):
                G_window = nx.Graph()

                for t2 in sorted_times[t_idx:]:
                    if t2 - t_anchor > delta_t:
                        break
                    G_window.add_edges_from(by_time[t2])

                G_window.remove_nodes_from(list(nx.isolates(G_window)))
                if G_window.number_of_edges() == 0:
                    continue

                cliques = [frozenset(c) for c in nx.find_cliques(G_window)
                           if len(c) >= 2]
                if not cliques:
                    continue

                node_cliques = defaultdict(int)
                for clique in cliques:
                    all_hyperedges.add(clique)
                    edge_sizes.append(len(clique))
                    for node in clique:
                        node_cliques[node] += 1

                for node, count in node_cliques.items():
                    edges_per_node.append(count)

        if not edges_per_node:
            continue

        edges_per_node  = np.array(edges_per_node)
        mean_edges      = edges_per_node.mean()
        frac_multi      = (edges_per_node > 1).mean()
        n_unique        = len(all_hyperedges)
        mean_size       = np.mean(edge_sizes)

        label = f"{delta_t}s"

        results[delta_t] = {
            'mean_edges_per_node' : mean_edges,
            'frac_multi'          : frac_multi,
            'n_unique_hyperedges' : n_unique,
            'mean_edge_size'      : mean_size,
        }

        print(f"{label:>10} | {mean_edges:>15.4f} | {frac_multi:>10.4f} | "
              f"{n_unique:>12} | {mean_size:>12.4f}")

    print("="*80)
    print("\nINTERPRETATION:")
    print("  mean_edges/node = 1.0  → every node in exactly one HE")
    print("                          → HMM = null by construction")
    print("  frac_multi      = 0.0  → no node ever faces a routing choice")
    print("  n_unique_HE → 1        → window too large, diversity lost")
    print("  SWEET SPOT: frac_multi > 0 AND n_unique_HE >> 1")
    print("  (if no sweet spot: HMM cannot outperform null on this data)")

    return results









def check_hmm_viability_sociopatterns(
    contact_data,
    delta_t_seconds = 20,
    min_contacts    = 5,
    n_walkers       = 300,
    max_steps       = 30,
    train_ratio     = 0.7,
    k_max           = 20,
    seed            = 42,
):
    """
    Three-way HMM viability test on SocioPatterns contact data.

    TRAJECTORY DEFINITION:
        At each timestamp t, the contact graph is a set of cliques.
        Walker is at node v at time t.
        v moves to a random contact from its clique at t.
        Then follows that contact's NEXT clique within delta_t seconds.

        Node      = individual
        Hyperedge = maximal clique at one timestamp (simultaneous group)
        Hidden state = clique that produced each hop

    THREE-WAY TEST:
        Null   : P(v_curr | v_prev) — pairwise contact frequency
        Learned: P(v_curr | e_prev, v_prev) using T_learned from train
        Oracle : P(v_curr | v_prev, e_prev) estimated directly
                 from test transitions (correct direct MLE)

        Oracle Delta ≤ 0 → Failure A: no group signal (structural)
        Oracle Delta > 0, Learned ≤ 0 → Failure B: signal exists, T noisy
        Both > 0 → HMM justified
    """
    import networkx as nx
    rng = np.random.default_rng(seed)

    # ── 1. Build cliques per timestamp ────────────────────────
    by_time = defaultdict(list)
    for t, i, j in zip(contact_data['t'],
                       contact_data['i'],
                       contact_data['j']):
        by_time[int(t)].append((int(i), int(j)))

    sorted_times = sorted(by_time.keys())
    time_to_idx  = {t: i for i, t in enumerate(sorted_times)}

    print("Building cliques per timestamp...")
    cliques_by_time = {}
    for t in tqdm(sorted_times):
        G = nx.Graph()
        G.add_edges_from(by_time[t])
        cliques_by_time[t] = [
            frozenset(c) for c in nx.find_cliques(G) if len(c) >= 2
        ]

    # posts[idx] = (timestamp, frozenset_clique)
    posts = []
    for t in sorted_times:
        for clique in cliques_by_time[t]:
            posts.append((t, clique))
    print(f"Total cliques (posts)    : {len(posts)}")

    # ── 2. Build by_node ──────────────────────────────────────
    # by_node[v] = sorted [(timestamp, post_idx)]
    # This is the equivalent of by_author — ALL cliques containing v
    by_node = defaultdict(list)
    for idx, (t, clique) in enumerate(posts):
        for node in clique:
            by_node[node].append((t, idx))
    for node in by_node:
        by_node[node].sort(key=lambda x: x[0])

    all_nodes = sorted(by_node.keys())
    print(f"Unique nodes             : {len(all_nodes)}")

    # ── 3. Diagnostics ────────────────────────────────────────
    degree     = np.array([len(v) for v in by_node.values()])
    frac_multi_native = (
        np.array([
            sum(1 for _ in cliques_by_time[t]
                if node in [n for clique in cliques_by_time[t]
                            for n in clique])
            for t in sorted_times[:100]
            for node in all_nodes[:10]
        ]) > 1
    ).mean()

    # Simpler frac_multi: at each timestamp, does any node appear
    # in more than one clique?
    multi_count = 0
    total_count = 0
    for t in sorted_times[:500]:   # sample for speed
        node_clique_count = defaultdict(int)
        for clique in cliques_by_time[t]:
            for node in clique:
                node_clique_count[node] += 1
        for count in node_clique_count.values():
            total_count += 1
            if count > 1:
                multi_count += 1
    frac_multi = multi_count / max(total_count, 1)

    print(f"frac_multi (native res)  : {frac_multi:.4f}")
    print(f"Mean cliques/node        : {degree.mean():.1f}")

    # Pairwise entropy
    cooc = defaultdict(lambda: defaultdict(int))
    for _, clique in posts:
        ents = list(clique)
        for a in ents:
            for b in ents:
                if a != b:
                    cooc[a][b] += 1
    entropies = []
    for v, counts in cooc.items():
        total = sum(counts.values())
        probs = np.array(list(counts.values())) / total
        entropies.append(-np.sum(probs * np.log(probs + 1e-300)))
    print(f"Mean pairwise entropy    : {np.mean(entropies):.2f}")

    # ── 4. Extract trajectories ────────────────────────────────
    # Rule: walker at v, in clique e at time t
    #       → moves to random member of e (emission)
    #       → finds v_new's NEXT clique within delta_t seconds
    #       → moves to random member of that clique
    print(f"\nExtracting trajectories (delta_t={delta_t_seconds}s)...")

    active_nodes = [n for n in all_nodes
                    if len(by_node[n]) >= min_contacts]
    print(f"Active nodes             : {len(active_nodes)}")

    trajectories = []

    for _ in range(n_walkers):
        start_node = int(rng.choice(active_nodes))
        events     = by_node[start_node]

        if len(events) < 2:
            continue

        # Random starting clique
        evt_idx          = int(rng.integers(len(events) - 1))
        t_curr, p_idx    = events[evt_idx]
        _, clique_curr   = posts[p_idx]

        contacts = list(clique_curr - {start_node})
        if not contacts:
            continue

        current_node  = int(rng.choice(contacts))
        current_time  = t_curr
        current_group = clique_curr

        traj   = [start_node, current_node]
        groups = [clique_curr]       # hidden state = clique from data
        times  = [t_curr, t_curr]

        for _ in range(max_steps - 2):
            node_events = by_node.get(current_node, [])

            # Binary search: first event STRICTLY after current_time
            lo, hi = 0, len(node_events)
            while lo < hi:
                mid = (lo + hi) // 2
                if node_events[mid][0] <= current_time:
                    lo = mid + 1
                else:
                    hi = mid

            if lo >= len(node_events):
                break

            t_next, next_p_idx  = node_events[lo]
            _, next_clique      = posts[next_p_idx]

            # ── Delta_t constraint ─────────────────────────────
            if t_next - current_time > delta_t_seconds:
                break

            contacts = list(next_clique - {current_node})
            if not contacts:
                break

            next_node = int(rng.choice(contacts))
            traj.append(next_node)
            groups.append(next_clique)
            times.append(t_next)

            current_node  = next_node
            current_time  = t_next

        if len(traj) >= 5:
            trajectories.append({
                'traj'  : traj,
                'groups': groups,
                'times' : times,
            })

    print(f"Trajectories extracted   : {len(trajectories)}")
    if not trajectories:
        print("No trajectories. Try larger delta_t or lower min_contacts.")
        return None

    lengths = [len(t['traj']) for t in trajectories]
    print(f"Mean length              : {np.mean(lengths):.1f}")

    # Overlap diagnostic — key predictor of oracle delta sign
    c_dist = defaultdict(int)
    for td in trajectories:
        for s in range(len(td['groups']) - 1):
            c = len(td['groups'][s] & td['groups'][s+1])
            c_dist[c] += 1
    total_c = sum(c_dist.values())
    print("\nOverlap c between consecutive cliques:")
    for c in sorted(c_dist):
        label = ('impossible'            if c == 0 else
                 'trivial (walker only)' if c == 1 else
                 'REAL SIGNAL')
        print(f"  c={c}: {c_dist[c]/total_c:.3f}  [{label}]")

    # ── 5. Train / test split ─────────────────────────────────
    perm        = rng.permutation(len(trajectories))
    split       = int(train_ratio * len(trajectories))
    train_trajs = [trajectories[i] for i in perm[:split]]
    test_trajs  = [trajectories[i] for i in perm[split:]]
    print(f"\nTrain: {len(train_trajs)}  Test: {len(test_trajs)}")

    # ── 6. Learn T[k,l,c] ─────────────────────────────────────
    T_learned, counts = learn_T_from_trajectories(train_trajs, k_max=k_max)

    # ── 7. Three-way test ─────────────────────────────────────
    # Reuse evaluate_three_way — identical structure
    # by_author = by_node: v's "papers" = ALL cliques containing v
    delta_learned, delta_oracle = evaluate_three_way(
        test_trajectories  = test_trajs,
        train_trajectories = train_trajs,
        posts              = posts,
        by_author          = by_node,
        T_learned          = T_learned,
        k_max              = k_max,
    )

    # ── 8. Summary ────────────────────────────────────────────
    c_gt1 = sum(v for c, v in c_dist.items() if c > 1) / max(total_c, 1)

    print(f"\n{'='*60}")
    print(f"  VIABILITY SUMMARY  (delta_t={delta_t_seconds}s)")
    print(f"{'='*60}")
    print(f"  frac_multi (native)  : {frac_multi:.4f}")
    print(f"  Mean entropy         : {np.mean(entropies):.2f}")
    print(f"  c>1 fraction         : {c_gt1:.3f}")
    print(f"  Delta learned        : {delta_learned:+.4f}")
    print(f"  Delta oracle         : {delta_oracle:+.4f}")

    if delta_oracle <= 0.01:
        print("\n  VERDICT: Failure A — no group signal")
        print("  Group context adds nothing beyond pairwise history.")
        print("  Hypergraph HMM is structurally unjustified here.")
    elif delta_learned <= 0:
        print("\n  VERDICT: Failure B — signal exists, T poorly estimated")
        print(f"  Increase n_walkers (current: {n_walkers})")
    else:
        print("\n  VERDICT: HMM JUSTIFIED ✓")

    return {
        'delta_learned' : delta_learned,
        'delta_oracle'  : delta_oracle,
        'frac_multi'    : frac_multi,
        'mean_entropy'  : float(np.mean(entropies)),
        'c_distribution': dict(c_dist),
        'trajectories'  : trajectories,
        'T_learned'     : T_learned,
        'train_trajs'   : train_trajs,
        'test_trajs'    : test_trajs,
        'posts'         : posts,
        'by_node'       : by_node,
    }





def learn_T_from_trajectories(train_trajectories, k_max=20, eps=1e-10):
    """
    Directly count group-to-group transitions from trajectories
    where hidden states (groups) are KNOWN from sensor data.

    No EM needed — this is supervised counting, not inference.
    T[k,l,c] = P(next group has size l, shares c members |
                 current group has size k)

    This is the NON-TAUTOLOGICAL part: we learn a universal law
    from training walkers and apply it to test walkers.
    """
    counts = np.zeros((k_max+1, k_max+1, k_max+1), dtype=np.float64)

    for traj_data in train_trajectories:
        groups = traj_data['groups']

        for t in range(len(groups) - 1):
            e_curr = groups[t]
            e_next = groups[t+1]

            k = min(len(e_curr), k_max)
            l = min(len(e_next), k_max)
            c = min(len(e_curr & e_next), k_max)

            counts[k, l, c] += 1

    # Normalize per origin class k
    T = np.zeros_like(counts)
    for k in range(k_max+1):
        total = counts[k].sum()
        if total > 0:
            T[k] = counts[k] / total

    # Print learned law summary
    print("\n--- Learned T[k,l,c] diagonal (stay probability) ---")
    print(f"{'k':>4} | {'T[k,k,k]':>10} | {'EDVW (k-2)/k':>14} | {'n_obs':>8}")
    print("-" * 45)
    for k in range(2, min(k_max+1, 10)):
        n_obs = int(counts[k].sum())
        if n_obs > 0:
            edvw  = max(0, (k-2)/k)
            print(f"{k:>4} | {T[k,k,k]:>10.4f} | {edvw:>14.4f} | {n_obs:>8}")

    return T, counts



def evaluate_three_way(
    test_trajectories,
    train_trajectories,
    posts,
    by_author,
    T_learned,
    k_max = 20,
    eps   = 1e-300,
):
    """
    Three-way test with CORRECT oracle.

    Oracle definition:
        At each step, given (v_prev, e_prev, t_curr):
        P_oracle(v_curr) ∝ T_oracle[k,l,c] × S[v_prev,e] × B[e,v_curr]
        where T_oracle is computed from training trajectories
        (same as T_learned) but evaluated on the TEST set.

        The TRUE oracle is: use T estimated from test data itself.
        But to avoid the normalization inconsistency, we compute
        the oracle as the DIRECT empirical probability:

        P_oracle(v_curr | v_prev, e_prev, t_curr) =
            count(v_curr appeared as next node after (v_prev, e_prev))
            ─────────────────────────────────────────────────────────
            count(any node appeared as next node after (v_prev, e_prev))

        This is the maximum likelihood estimator for this exact
        conditional distribution — no normalization issue possible.
    """

    # ── Build null from training ───────────────────────────────
    coauth_counts = defaultdict(lambda: defaultdict(float))
    for traj_data in train_trajectories:
        traj  = traj_data['traj']
        times = traj_data['times']
        for step in range(len(traj) - 1):
            v      = traj[step]
            t_step = times[step]
            for t_pub, post_idx in by_author.get(v, []):
                if t_pub > t_step:
                    break
                _, paper_authors = posts[post_idx]
                for w in paper_authors:
                    if w != v:
                        coauth_counts[v][w] += 1.0

    P_null = {}
    for v, counts in coauth_counts.items():
        total = sum(counts.values())
        if total > 0:
            P_null[v] = {w: c/total for w, c in counts.items()}

    # ── Build oracle from TEST trajectories directly ───────────
    # P_oracle[(v_prev, group_key)][v_curr] = empirical count
    # This is the direct MLE — no forward algorithm, no normalization issue
    oracle_counts = defaultdict(lambda: defaultdict(int))
    for traj_data in test_trajectories:
        traj   = traj_data['traj']
        groups = traj_data['groups']
        for step in range(1, len(traj) - 1):
            v_prev    = traj[step]
            v_curr    = traj[step + 1]
            e_prev    = groups[step - 1]
            group_key = frozenset(e_prev)
            oracle_counts[(v_prev, group_key)][v_curr] += 1

    P_oracle = {}
    for key, counts in oracle_counts.items():
        total = sum(counts.values())
        if total > 0:
            P_oracle[key] = {w: c/total for w, c in counts.items()}

    # ── Evaluate all three models ──────────────────────────────
    null_lls   = []
    learned_lls = []
    oracle_lls  = []

    for traj_data in tqdm(test_trajectories, desc="Three-way eval"):
        traj   = traj_data['traj']
        groups = traj_data['groups']
        times  = traj_data['times']
        L      = len(traj)
        if L < 3:
            continue

        null_ll   = 0.0
        learned_ll = 0.0
        oracle_ll  = 0.0
        valid      = True

        # Step 0→1: all models identical (no prior group)
        v_0, v_1, t_1 = traj[0], traj[1], times[1]
        papers_v0 = [(t, i) for t, i in by_author.get(v_0, [])
                     if t <= t_1]
        if not papers_v0:
            continue

        s_w = 1.0 / len(papers_v0)
        p0  = sum(s_w / len(posts[i][1])
                  for _, i in papers_v0 if v_1 in posts[i][1])
        if p0 < eps:
            continue

        null_ll    += np.log(p0)
        learned_ll += np.log(p0)
        oracle_ll  += np.log(p0)

        # Alpha for learned HMM
        alpha_sparse = {i: (s_w / len(posts[i][1])) / p0
                        for _, i in papers_v0
                        if v_1 in posts[i][1]
                        and s_w / len(posts[i][1]) > eps}

        for step in range(2, L):
            v_prev = traj[step-1]
            v_curr = traj[step]
            t_curr = times[step]
            e_prev = groups[step-2]   # group from PREVIOUS step

            papers_vprev = [(t, i) for t, i in by_author.get(v_prev, [])
                            if t <= t_curr]
            if not papers_vprev:
                valid = False; break

            s_w = 1.0 / len(papers_vprev)

            # ── NULL ──────────────────────────────────────────
            p_null = P_null.get(v_prev, {}).get(v_curr, None)
            if p_null is None:
                count  = sum(1 for _, i in papers_vprev
                             if v_curr in posts[i][1])
                p_null = count / len(papers_vprev)
            if p_null < eps:
                valid = False; break

            # ── ORACLE: direct empirical conditional ──────────
            # P_oracle(v_curr | v_prev, e_prev)
            # estimated directly from test transitions
            # → by definition cannot be worse than null in expectation
            group_key  = frozenset(e_prev)
            oracle_dist = P_oracle.get((v_prev, group_key), {})
            p_oracle    = oracle_dist.get(v_curr, None)

            if p_oracle is None:
                # Unseen (v_prev, group) context → fall back to null
                p_oracle = p_null

            # ── LEARNED HMM: forward algorithm ────────────────
            numerator = 0.0
            Z_full    = 0.0
            alpha_new = {}

            for t_pub, post_idx_curr in papers_vprev:
                _, paper_curr = posts[post_idx_curr]
                l_curr   = min(len(paper_curr), k_max)
                set_curr = set(paper_curr)

                t_weight = sum(
                    a * T_learned[min(len(posts[pi][1]), k_max),
                                  l_curr,
                                  min(len(set(posts[pi][1]) & set_curr), k_max)]
                    for pi, a in alpha_sparse.items()
                )
                Z_full += t_weight

                if v_curr in paper_curr:
                    b = 1.0 / len(paper_curr)
                    numerator += t_weight * b
                    if t_weight * b > eps:
                        alpha_new[post_idx_curr] = t_weight * b

            if Z_full < eps:
                p_learned = p_null
                alpha_sparse = {}
                for _, i in papers_vprev:
                    if v_curr in posts[i][1]:
                        w = s_w / len(posts[i][1])
                        if w > eps:
                            alpha_sparse[i] = w
                norm = sum(alpha_sparse.values())
                if norm > eps:
                    alpha_sparse = {k: v/norm for k, v in alpha_sparse.items()}
            else:
                p_learned    = numerator / Z_full
                alpha_sparse = {k: v/numerator
                                for k, v in alpha_new.items()
                                if numerator > eps}

            null_ll    += np.log(max(p_null,    eps))
            learned_ll += np.log(max(p_learned, eps))
            oracle_ll  += np.log(max(p_oracle,  eps))

        if not valid:
            continue

        n = L - 1
        null_lls.append(null_ll     / n)
        learned_lls.append(learned_ll / n)
        oracle_lls.append(oracle_ll  / n)

    null_lls    = np.array(null_lls)
    learned_lls = np.array(learned_lls)
    oracle_lls  = np.array(oracle_lls)

    delta_learned = (learned_lls - null_lls).mean()
    delta_oracle  = (oracle_lls  - null_lls).mean()

    print(f"\n{'='*60}")
    print(f"  THREE-WAY COMPARISON")
    print(f"{'='*60}")
    print(f"  n trajectories  : {len(null_lls)}")
    print(f"  Null     : {null_lls.mean():.4f}")
    print(f"  Learned  : {learned_lls.mean():.4f}  Delta={delta_learned:+.4f}")
    print(f"  Oracle   : {oracle_lls.mean():.4f}  Delta={delta_oracle:+.4f}")
    print()

    if delta_oracle < -0.01:
        # This should now be mathematically impossible
        print("  WARNING: oracle < null — check P_null estimation")
    elif delta_oracle <= 0.01:
        print("  DIAGNOSIS: Failure A")
        print("  Even knowing exact (v_prev, group) context,")
        print("  next hop is not predictable beyond pairwise history.")
        print("  → No group signal in this data/walk.")
    elif delta_learned <= 0:
        print("  DIAGNOSIS: Failure B")
        print(f"  Oracle wins (+{delta_oracle:.4f}) but learned loses.")
        print("  Group signal EXISTS — T is poorly estimated.")
        print("  → Need more training data.")
    else:
        print("  DIAGNOSIS: SUCCESS")
        print("  Both oracle and learned beat null.")
        print("  Hypergraph HMM is empirically justified.")

    return delta_learned, delta_oracle