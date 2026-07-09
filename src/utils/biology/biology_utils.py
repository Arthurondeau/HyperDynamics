import numpy as np
import scipy.sparse as sp
import networkx as nx
from collections import defaultdict
from scipy.stats import wilcoxon
from tqdm import tqdm


#### STEP I. CONSTRUCTING THE HYPERGRAPH ####

def download_kegg_data(output_dir="kegg_data"):
    """
    Downloads all KEGG human metabolic pathway data to disk.
    Run this ONCE. All subsequent runs use load_kegg_data().

    Output structure:
      kegg_data/
        pathway_list.txt          ← all hsa metabolic pathway IDs
        compound_pathway_links.txt← all compound-to-pathway links (ONE API call)
        kgml/
          hsa00010.xml            ← one KGML file per pathway
          hsa00020.xml
          ...
    """
    import os
    import requests
    import time

    os.makedirs(output_dir, exist_ok=True)
    os.makedirs(os.path.join(output_dir, "kgml"), exist_ok=True)

    # ── 1. Pathway list ───────────────────────────────────────
    # ONE call — all human pathways
    path_list_file = os.path.join(output_dir, "pathway_list.txt")
    if not os.path.exists(path_list_file):
        print("Fetching pathway list...")
        r = requests.get("https://rest.kegg.jp/list/pathway/hsa")
        with open(path_list_file, 'w') as f:
            f.write(r.text)
        print(f"  Saved {len(r.text.strip().split(chr(10)))} pathways")
        time.sleep(0.34)
    else:
        print("pathway_list.txt already exists, skipping.")

    # ── 2. Compound-pathway links ─────────────────────────────
    # ONE call — gets ALL compound↔pathway links for human
    # This replaces ~120 individual calls (massive speedup)
    links_file = os.path.join(output_dir, "compound_pathway_links.txt")
    if not os.path.exists(links_file):
        print("Fetching ALL compound-pathway links (one call)...")
        r = requests.get("https://rest.kegg.jp/link/compound/hsa")
        with open(links_file, 'w') as f:
            f.write(r.text)
        n_links = len(r.text.strip().split('\n'))
        print(f"  Saved {n_links} compound-pathway links")
        time.sleep(0.34)
    else:
        print("compound_pathway_links.txt already exists, skipping.")

    # ── 3. KGML files (reactions) ─────────────────────────────
    # One file per pathway — ~120 calls but saved to disk
    with open(path_list_file) as f:
        pathway_ids = [
            line.split('\t')[0].replace('path:', '').strip()
            for line in f if line.strip()
            and line.split('\t')[0].replace('path:', '').strip().startswith('hsa0')
        ]

    print(f"Downloading KGML files for {len(pathway_ids)} metabolic pathways...")
    n_downloaded = 0
    n_skipped    = 0

    for pathway_id in tqdm(pathway_ids):
        kgml_path = os.path.join(output_dir, "kgml", f"{pathway_id}.xml")
        if os.path.exists(kgml_path):
            n_skipped += 1
            continue
        time.sleep(0.34)  # KEGG rate limit: 3 calls/second
        r = requests.get(
            f"https://rest.kegg.jp/get/{pathway_id}/kgml"
        )
        if r.status_code == 200 and len(r.text) > 100:
            with open(kgml_path, 'w') as f:
                f.write(r.text)
            n_downloaded += 1
        # else: pathway has no KGML (normal for some pathways)

    print(f"  Downloaded: {n_downloaded}  Skipped (cached): {n_skipped}")
    print(f"\nAll data saved to '{output_dir}/'")
    print("Run load_kegg_data(output_dir) for instant loading.")


def load_kegg_data(data_dir="kegg_data"):
    """
    Loads KEGG data purely from local files — no API calls.

    Extracts from each KGML XML file:
      - Compound membership: entry type="compound" → pathway hyperedge
      - Reactions: reaction/substrate + reaction/product → directed edges
    """
    import os
    import xml.etree.ElementTree as ET
    from collections import defaultdict

    kgml_dir = os.path.join(data_dir, "kgml")
    xml_files = [f for f in os.listdir(kgml_dir) if f.endswith('.xml')]
    print(f"KGML files found: {len(xml_files)}")

    pathway_compounds = {}   # pathway_id → frozenset of compound IDs
    reactions         = set()  # (substrate, product)

    for fname in tqdm(xml_files):
        fpath      = os.path.join(kgml_dir, fname)
        pathway_id = fname.replace('.xml', '')

        try:
            tree = ET.parse(fpath)
            root = tree.getroot()
        except ET.ParseError:
            continue

        # ── Compounds in this pathway ──────────────────────────
        # entry elements with type="compound" and name="cpd:CXXXXX"
        compounds = set()
        for entry in root.findall('entry'):
            if entry.get('type') == 'compound':
                name = entry.get('name', '')
                # name can be "cpd:C00031" or "cpd:C00031 cpd:C00032"
                for part in name.split():
                    if part.startswith('cpd:'):
                        compounds.add(part.replace('cpd:', '').strip())

        if len(compounds) >= 3:
            pathway_compounds[pathway_id] = frozenset(compounds)

        # ── Reactions ─────────────────────────────────────────
        # reaction elements with substrate and product children
        for reaction in root.findall('reaction'):
            substrates = [
                s.get('name', '').replace('cpd:', '').strip()
                for s in reaction.findall('substrate')
                if s.get('name', '').startswith('cpd:')
            ]
            products = [
                p.get('name', '').replace('cpd:', '').strip()
                for p in reaction.findall('product')
                if p.get('name', '').startswith('cpd:')
            ]
            # Add directed edges s → p
            for s in substrates:
                for p in products:
                    if s and p:
                        reactions.add((s, p))
            # If reversible: also add p → s
            if reaction.get('type') == 'reversible':
                for s in substrates:
                    for p in products:
                        if s and p:
                            reactions.add((p, s))

    reactions = list(reactions)
    print(f"Pathways with ≥3 compounds : {len(pathway_compounds)}")
    print(f"Unique reactions           : {len(reactions)}")

    # ── Global node mapping ────────────────────────────────────
    all_compounds = sorted(set(
        c for cpds in pathway_compounds.values() for c in cpds
    ))
    node_to_idx = {c: i for i, c in enumerate(all_compounds)}
    num_nodes   = len(all_compounds)
    print(f"Unique compounds (nodes)   : {num_nodes}")

    if num_nodes == 0:
        print("ERROR: No compounds parsed. Check XML files.")
        return None

    # ── Build static R and W matrices ─────────────────────────
    all_edges = list(dict.fromkeys(
        tuple(sorted(cpds)) for cpds in pathway_compounds.values()
    ))
    edge_map  = {e: i for i, e in enumerate(all_edges)}
    num_edges = len(all_edges)

    row_R, col_R, data_R = [], [], []
    row_W, col_W, data_W = [], [], []

    for e_idx, e_nodes in enumerate(all_edges):
        e_size = len(e_nodes)
        for v in e_nodes:
            v_idx = node_to_idx.get(v)
            if v_idx is None:
                continue
            row_R.append(e_idx); col_R.append(v_idx); data_R.append(1.0)
            row_W.append(v_idx); col_W.append(e_idx); data_W.append(float(e_size))

    R = sp.csr_matrix(
        (data_R, (row_R, col_R)), shape=(num_edges, num_nodes)
    )
    W = sp.csc_matrix(
        (data_W, (row_W, col_W)), shape=(num_nodes, num_edges)
    )

    # ── posts and by_compound ──────────────────────────────────
    posts = [(0, frozenset(e)) for e in all_edges]

    by_compound = defaultdict(list)
    for idx, (t, compounds) in enumerate(posts):
        for compound in compounds:
            by_compound[compound].append((t, idx))

    # ── Structural diagnostic ──────────────────────────────────
    degree     = np.array([len(v) for v in by_compound.values()])
    frac_multi = (degree > 1).mean()
    print(f"\n--- Structural Diagnostic ---")
    print(f"  frac_multi             : {frac_multi:.4f}")
    print(f"  Mean pathways/compound : {degree.mean():.1f}")
    print(f"  Max  pathways/compound : {degree.max()}")

    # Check reaction coverage
    cpds_with_reactions = set(s for s, _ in reactions) | \
                          set(p for _, p in reactions)
    cpds_in_pathways    = set(all_compounds)
    coverage = len(cpds_with_reactions & cpds_in_pathways) / \
               max(len(cpds_in_pathways), 1)
    print(f"  Reaction coverage      : {coverage:.3f} "
          f"({len(cpds_with_reactions & cpds_in_pathways)} / "
          f"{len(cpds_in_pathways)} compounds have reactions)")


    # Check frac_multi restricted to compounds WITH reactions
    active_cpds = set(s for s, _ in reactions) | set(p for _, p in reactions)
    active_cpds &= set(node_to_idx.keys())   # must also be in pathways

    active_degrees = np.array([
        len(by_compound[c]) for c in active_cpds
        if c in by_compound
    ])

    print(f"Active compounds (have reactions): {len(active_cpds)}")
    print(f"frac_multi (active only)         : {(active_degrees > 1).mean():.4f}")
    print(f"Mean pathways/active compound    : {active_degrees.mean():.1f}")
    print(f"Max  pathways/active compound    : {active_degrees.max()}")

    # Check trajectory viability: how many reaction steps are possible?
    reaction_graph = defaultdict(list)
    for s, p in reactions:
        reaction_graph[s].append(p)

    # Active starters: in reactions AND multi-pathway
    active_starters = [
        c for c in active_cpds
        if c in by_compound
        and len(by_compound[c]) >= 2       # multi-pathway
        and len(reaction_graph[c]) >= 1    # has outgoing reactions
    ]
    print(f"\nValid walk starters              : {len(active_starters)}")

    # Simulate mean reachable depth
    depths = []
    for start in active_starters[:200]:
        depth = 0
        curr  = start
        for _ in range(50):
            nexts = reaction_graph.get(curr, [])
            nexts_active = [n for n in nexts if n in active_cpds]
            if not nexts_active:
                break
            curr = nexts_active[0]
            depth += 1
        depths.append(depth)
    print(f"Mean reachable depth (sample)    : {np.mean(depths):.1f}")
    print(f"Frac trajectories ≥5 steps       : {np.mean([d>=4 for d in depths]):.3f}")

    return R, W, node_to_idx, edge_map, all_edges, posts, by_compound, reactions


#### STEP II. EXTRACTING THE TRAJECTORIES #### 


def extract_kegg_trajectories(
    posts,
    reactions,
    by_compound,
    n_walkers  = 500,
    max_steps  = 50,
    seed       = 42,
):
    """
    Random walk on the KEGG reaction graph.

    Walker at metabolite v:
      → finds a random reaction v → w (directed edge from KEGG)
      → moves to w
      → w's pathway membership = hidden state (from KEGG, observed)

    This is causal at the reaction level — each hop is a
    real biochemical reaction, not a metaphor.
    """
    rng = np.random.default_rng(seed)

    # Build reaction adjacency: compound → list of products
    reaction_graph = defaultdict(list)
    for substrate, product in reactions:
        reaction_graph[substrate].append(product)

    # Only start from compounds with reactions AND pathway membership
    active = [c for c in reaction_graph
              if len(reaction_graph[c]) >= 1
              and c in by_compound
              and len(by_compound[c]) >= 2]   # multi-pathway (frac_multi)
    print(f"Active compounds (multi-pathway + reactions): {len(active)}")

    trajectories = []

    for _ in range(n_walkers):
        start = rng.choice(active)

        # Hidden state = ALL pathways containing start
        # (consistent with your framework: group = frozenset)
        start_pathways = frozenset(
            idx for _, idx in by_compound[start]
        )

        current_node  = start
        current_group = start_pathways

        traj   = [start]
        groups = []
        times  = [0]

        for _ in range(max_steps - 1):
            products = reaction_graph.get(current_node, [])
            if not products:
                break

            next_node = rng.choice(products)

            # Hidden state = pathways containing current_node
            # (the group that PRODUCED this hop)
            group = frozenset(
                posts[idx][1]
                for _, idx in by_compound.get(current_node, [])
            )
            # Flatten: union of all pathway compound sets
            # containing current_node
            combined = frozenset(
                c for pathway_set in group
                for c in pathway_set
            )

            traj.append(next_node)
            groups.append(combined)
            times.append(0)   # static — no temporal order

            current_node  = next_node

        if len(traj) >= 5:
            trajectories.append({
                'traj'  : traj,
                'groups': groups,
                'times' : times,
            })

    print(f"Trajectories: {len(trajectories)}, "
          f"mean length: {np.mean([len(t['traj']) for t in trajectories]):.1f}")
    return trajectories




def learn_T_klc_from_trajectories(train_trajectories, k_max=20):
    """
    Learns the 3D transition kernel T[k, l, c] directly from the 
    sequence of groups traversed by the walkers in the training set.
    
    k = size of the group at step t
    l = size of the group at step t+1
    c = overlap (number of shared nodes) between the two groups
    """
    print(f"Learning T[k,l,c] strictly from {len(train_trajectories)} training trajectories...")
    
    # Initialize the 3D Count Tensor
    counts = np.zeros((k_max + 1, k_max + 1, k_max + 1), dtype=np.float64)
    
    for traj_data in train_trajectories:
        groups = traj_data['groups']
        
        # Iterate through every step in the walker's path
        for t in range(len(groups) - 1):
            g_curr = groups[t]
            g_next = groups[t+1]
            
            # Skip if the walker wasn't in a group
            if g_curr is None or g_next is None:
                raise ValueError("No current group")
                
            # Extract dimensions directly from the sets/frozensets
            k = min(len(g_curr), k_max)
            l = min(len(g_next), k_max)
            
            # The critical overlap calculation!
            c = min(len(set(g_curr).intersection(set(g_next))), k_max)
            
            # Log the empirical transition of this specific walker
            counts[k, l, c] += 1.0

    # Row-Normalize: The probability mass exiting a group of size k must sum to 1
    T_learned = np.zeros_like(counts)
    for k in range(2, k_max + 1): # Valid groups start at size 2
        total_exits = counts[k, :, :].sum()
        if total_exits > 0:
            T_learned[k, :, :] = counts[k, :, :] / total_exits

    # ── Diagnostics: Show the Empirical Inertia of the Training Walkers ──
    print("\n--- Learned T[k,k,k] — Training Set Hyperedge Inertia ---")
    print(f"{'Group Size (k)':>15} | {'Prob of Staying (c=k)':>21} | {'Obs (Total Exits)'}")
    print("-" * 65)
    for k in range(2, min(k_max + 1, 10)):
        obs = counts[k, :, :].sum()
        if obs > 0:
            # The probability that the walker stayed in the exact same group
            p_stay = T_learned[k, k, k]
            print(f"{k:>15} | {p_stay:>21.4f} | {int(obs):>15}")

    return T_learned, counts


#### HMM FORWARD ALGO #### 

def evaluate_temporal_emp_trajectories(
    trajectories,
    temporal_data,
    Te,
    node_map,
    save_path = None,
):
    """
    Forward algorithm with T[k,l,c] kernel.

    α_{t+1}(e) = B_{e,v_{t+1}} [
        α_t(e) · T[|e|,|e|,|e|] · (1 - S[v_t,e])
      + S[v_t,e] · Σ_{e'} α_t(e') · T[|e'|,|e|,|e'∩e|]
    ]

    Te    : 3D array shape (k_max+1, k_max+1, k_max+1)
    Static hypergraph: temporal_data has a single key (t=0).
                       B, S, edge structures precomputed ONCE.
    """
    total_hmm_ll      = 0.0
    total_clique_ll   = 0.0
    total_transitions = 0
    traj_clique_mles  = []
    traj_hmm_mles     = []
    step_gaps_hmm     = defaultdict(list)

    k_max     = Te.shape[0] - 1
    is_static = (len(temporal_data) == 1 and 0 in temporal_data)

    # ── STATIC: precompute everything once ────────────────────
    if is_static:
        td          = temporal_data[0]
        B_s, S_s, _, _, P_clique_s = precompute_temporal_hmm_matrices(
            td['R_t'], td['W_t'], np.zeros((k_max+1, k_max+1))
        )
        edge_map_s      = td['edge_map']
        idx_to_edge_s   = {idx: e for e, idx in edge_map_s.items()}
        edges_sets_s    = {idx: frozenset(e) for e, idx in edge_map_s.items()}
        sizes_s         = np.array(
            [min(len(idx_to_edge_s[i]), k_max)
             for i in range(len(idx_to_edge_s))],
            dtype=np.int32
        )
        # per-node incident edge indices (for sparse alpha init)
        node_to_incident = defaultdict(list)
        for e, e_idx in edge_map_s.items():
            for v in e:
                v_idx = node_map.get(v, -1)
                if v_idx >= 0:
                    node_to_incident[v_idx].append(e_idx)

    # ── Trajectory iteration ───────────────────────────────────
    for start_node, path_list in trajectories.items():
        for path_data in path_list:
            times = path_data['timestamp']
            traj  = path_data['traj']
            L     = len(traj)
            if L < 3:
                continue

            traj_hmm_ll    = 0.0
            traj_clique_ll = 0.0
            temp_step_gaps = []

            # ── Resolve static vs temporal at step 1 ──────────
            t_1 = times[1]
            if is_static:
                B1, S1, P_clique1  = B_s, S_s, P_clique_s
                edge_map_1         = edge_map_s
                idx_to_edge_1      = idx_to_edge_s
                edges_sets_1       = edges_sets_s
                sizes_1            = sizes_s
            else:
                td_1               = temporal_data[t_1]
                B1, S1, _, _, P_clique1 = precompute_temporal_hmm_matrices(
                    td_1['R_t'], td_1['W_t'],
                    np.zeros((k_max+1, k_max+1))
                )
                edge_map_1   = td_1['edge_map']
                idx_to_edge_1 = {idx: e for e, idx in edge_map_1.items()}
                edges_sets_1  = {idx: frozenset(e) for e, idx in edge_map_1.items()}
                sizes_1       = np.array(
                    [min(len(idx_to_edge_1[i]), k_max)
                     for i in range(len(idx_to_edge_1))],
                    dtype=np.int32
                )

            # ══════════════════════════════════════════════════
            # STEP 1: Initial draw
            # ══════════════════════════════════════════════════
            v_0, v_1 = traj[0], traj[1]
            v_0_idx  = node_map.get(v_0, -1)
            v_1_idx  = node_map.get(v_1, -1)
            if v_0_idx < 0 or v_1_idx < 0:
                continue

            prob_clique = P_clique1[v_0_idx, v_1_idx]

            S1_row = S1[v_0_idx, :].toarray().flatten() \
                     if sp.issparse(S1) else S1[v_0_idx, :]
            B1_col = B1[:, v_1_idx].toarray().flatten() \
                     if sp.issparse(B1) else B1[:, v_1_idx]

            alpha_dense  = S1_row * B1_col
            prob_hmm     = alpha_dense.sum()

            if prob_hmm == 0.0 or prob_clique == 0.0:
                continue

            traj_clique_ll += np.log(prob_clique)
            traj_hmm_ll    += np.log(prob_hmm)
            temp_step_gaps.append(np.log(prob_hmm) - np.log(prob_clique))

            # Sparse alpha: {edge_idx: weight}
            alpha_sparse = {
                i: alpha_dense[i] / prob_hmm
                for i in np.nonzero(alpha_dense)[0]
                if alpha_dense[i] / prob_hmm > 1e-300
            }

            idx_to_edge_prev = idx_to_edge_1
            edges_sets_prev  = edges_sets_1
            sizes_prev       = sizes_1
            edge_map_prev    = edge_map_1

            # ══════════════════════════════════════════════════
            # STEP 2 to L
            # ══════════════════════════════════════════════════
            for step in range(2, L):
                v_prev = traj[step-1]
                v_curr = traj[step]
                t_curr = times[step]

                v_prev_idx = node_map.get(v_prev, -1)
                v_curr_idx = node_map.get(v_curr, -1)
                if v_prev_idx < 0 or v_curr_idx < 0:
                    break

                if is_static:
                    B_curr, S_curr, P_clique_curr = B_s, S_s, P_clique_s
                    edge_map_curr  = edge_map_s
                    idx_to_edge_curr = idx_to_edge_s
                    edges_sets_curr  = edges_sets_s
                    sizes_curr       = sizes_s
                    E_curr           = len(idx_to_edge_s)


                prob_clique = P_clique_curr[v_prev_idx, v_curr_idx]

                S_curr_row = S_curr[v_prev_idx, :].toarray().flatten() \
                             if sp.issparse(S_curr) else S_curr[v_prev_idx, :]
                B_curr_col = B_curr[:, v_curr_idx].toarray().flatten() \
                             if sp.issparse(B_curr) else B_curr[:, v_curr_idx]

                # ── T[k,l,c] STATE PRIOR ──────────────────────
                # Incident edges of v_prev (S_curr_row > 0)
                # Only these need full computation — others are zero
                incident_curr = np.nonzero(S_curr_row)[0]

                state_prior = np.zeros(E_curr, dtype=np.float64)

                for j in incident_curr:
                    s_j   = S_curr_row[j]
                    l_j   = sizes_curr[j]
                    set_j = edges_sets_curr[j]

                    # Switch term — inner loop over SPARSE alpha only
                    switch_sum = 0.0
                    for i, a_i in alpha_sparse.items():
                        k_i  = sizes_prev[i]
                        c_ij = min(len(edges_sets_prev[i] & set_j), k_max)
                        switch_sum += a_i * Te[k_i, l_j, c_ij]
                    term2 = s_j * switch_sum

                    # Stay term — only if exact edge survived
                    e_curr_tuple = idx_to_edge_curr[j]
                    prev_idx     = edge_map_prev.get(e_curr_tuple, None)
                    if prev_idx is not None and prev_idx in alpha_sparse:
                        term1 = (alpha_sparse[prev_idx]
                                 * Te[l_j, l_j, l_j]
                                 * (1.0 - s_j))
                    else:
                        term1 = 0.0

                    state_prior[j] = term1 + term2

                # Normalize
                Z = state_prior.sum()
                if Z < 1e-300:
                    break
                state_prior /= Z

                alpha_unnorm = state_prior * B_curr_col
                prob_hmm     = alpha_unnorm.sum()

                if prob_hmm == 0.0 or prob_clique == 0.0:
                    break

                traj_clique_ll += np.log(prob_clique)
                traj_hmm_ll    += np.log(prob_hmm)
                temp_step_gaps.append(np.log(prob_hmm) - np.log(prob_clique))

                # Update sparse alpha
                alpha_sparse = {
                    int(i): alpha_unnorm[i] / prob_hmm
                    for i in np.nonzero(alpha_unnorm)[0]
                    if alpha_unnorm[i] / prob_hmm > 1e-300
                }

                # Update edge bookkeeping (no-op for static)
                if not is_static:
                    idx_to_edge_prev = idx_to_edge_curr
                    edges_sets_prev  = edges_sets_curr
                    sizes_prev       = sizes_curr
                    edge_map_prev    = edge_map_curr

            # ── Record ────────────────────────────────────────
            if L > 1:
                traj_hmm_mles.append(traj_hmm_ll    / (L-1))
                traj_clique_mles.append(traj_clique_ll / (L-1))
                total_hmm_ll      += traj_hmm_ll
                total_clique_ll   += traj_clique_ll
                total_transitions += (L-1)
                for t_idx, gap in enumerate(temp_step_gaps):
                    step_gaps_hmm[t_idx+1].append(gap)

    # ── Summary ───────────────────────────────────────────────
    if total_transitions == 0:
        print("No transitions evaluated.")
        return 0.0, 0.0

    avg_hmm_mle    = total_hmm_ll    / total_transitions
    avg_clique_mle = total_clique_ll / total_transitions
    delta_hmm      = avg_hmm_mle - avg_clique_mle

    print(f"\n--- MLE COMPARISON RESULTS ---")
    print(f"Total Transitions Evaluated : {total_transitions}")
    print(f"Clique Baseline (per step)  : {avg_clique_mle:.6f}")
    print(f"T[k,l,c] HMM    (per step)  : {avg_hmm_mle:.6f}")
    print(f"Delta (HMM - Clique)        : {delta_hmm:+.6f}")

    run_statistical_validation(traj_hmm_mles, traj_clique_mles)


    return avg_hmm_mle, avg_clique_mle

def run_kegg_hmm_test(
    n_walkers   = 500,
    max_steps   = 50,
    train_ratio = 0.7,
    k_max       = 20,
    seed        = 42,
):
    rng = np.random.default_rng(seed)

    # LOAD THE DATA 
    #download_kegg_data(output_dir="/home/rondeaua/PhD_AR/STAGE_1/HyperDynamics/datasets/KEGG")

    # ── All subsequent runs: instant ──────────────────────────
    R, W, node_to_idx, edge_map, all_edges, posts, by_compound, reactions = \
        load_kegg_data(data_dir="/home/rondeaua/PhD_AR/STAGE_1/HyperDynamics/datasets/KEGG/")


    # Pack into temporal_data format expected by evaluate functions
    # Single timestamp t=0 — the whole hypergraph
    temporal_data = {0: {
        'R_t'     : R,
        'W_t'     : W,
        'edge_map': edge_map,
    }}

    # ── 3. Extract trajectories ────────────────────────────────
    print("\n=== STEP 3: Extract Trajectories ===")
    all_trajs = extract_kegg_trajectories(
        posts, reactions, by_compound,
        n_walkers=n_walkers, max_steps=max_steps, seed=seed,
    )
    if not all_trajs:
        print("No trajectories."); return None

    # ── 4. Train / test split ──────────────────────────────────
    idx         = rng.permutation(len(all_trajs))
    split       = int(train_ratio * len(all_trajs))
    train_trajs = [all_trajs[i] for i in idx[:split]]
    test_trajs  = [all_trajs[i] for i in idx[split:]]
    print(f"Train: {len(train_trajs)}  Test: {len(test_trajs)}")

    # ── 5. Learn T[k,l,c] ─────────────────────────────────────
    print("\n=== STEP 4: Learn T[k,l,c] ===")
    T_learned, counts = learn_T_klc_from_trajectories(train_trajs, k_max=k_max)

    # ── 6. Evaluate — static fast path ────────────────────────
    # evaluate_sociopatterns_trajectories already handles static
    # hypergraphs efficiently (sparse alpha, no matrix rebuild)
    print("\n=== STEP 5: Evaluate ===")
    avg_hmm, avg_null = evaluate_sociopatterns_trajectories(
        trajectories_list = test_trajs,
        temporal_data     = temporal_data,   # single t=0 snapshot
        T_learned         = T_learned,
        node_map          = node_to_idx,
        k_max             = k_max,
    )

    # ── 7. Three-way test ─────────────────────────────────────
    print("\n=== STEP 6: Oracle Test ===")
    delta_learned, delta_oracle = evaluate_three_way(
        test_trajectories  = test_trajs,
        train_trajectories = train_trajs,
        posts              = posts,
        by_author          = by_compound,
        T_learned          = T_learned,
        k_max              = k_max,
    )

    print(f"\n{'='*50}")
    print(f"  Delta learned : {delta_learned:+.4f}")
    print(f"  Delta oracle  : {delta_oracle:+.4f}")
    if delta_oracle <= 0:
        print("  VERDICT: Failure A — no group signal")
    elif delta_learned <= 0:
        print("  VERDICT: Failure B — signal exists, T noisy")
    else:
        print("  VERDICT: HMM JUSTIFIED ✓")

    return {
        'R'            : R,
        'W'            : W,
        'node_to_idx'  : node_to_idx,
        'posts'        : posts,
        'by_compound'  : by_compound,
        'train_trajs'  : train_trajs,
        'test_trajs'   : test_trajs,
        'T_learned'    : T_learned,
        'delta_learned': delta_learned,
        'delta_oracle' : delta_oracle,
        'temporal_data': temporal_data,
    }


def run_statistical_validation(traj_hmm_mles, traj_clique_mles):
    """
    Executes a Wilcoxon signed-rank test on the paired array of trajectory MLEs.
    """
    hmm_scores = np.array(traj_hmm_mles)
    clique_scores = np.array(traj_clique_mles)
    
    differences = hmm_scores - clique_scores
    
    mean_delta = np.mean(differences)
    std_delta = np.std(differences, ddof=1)
    positive_ratio = np.sum(differences > 0) / len(differences)
    
    stat, p_value = wilcoxon(hmm_scores, clique_scores, alternative='greater')
    
    print(f"{'='*50}")
    print(f"  STATISTICAL VALIDATION (Wilcoxon Signed-Rank)")
    print(f"{'='*50}")
    print(f"  Sample Size (Trajectories) : {len(differences)}")
    print(f"  Mean Delta                 : {mean_delta:+.6f}")
    print(f"  Standard Deviation         : {std_delta:.6f}")
    print(f"  HMM Win Rate               : {positive_ratio * 100:.2f}%")
    print(f"  Test Statistic (W)         : {stat}")
    print(f"  p-value                    : {p_value:.3e}")
    print(f"{'='*50}")
    
    alpha = 0.05
    if p_value < alpha:
        print("\n  CONCLUSION: SIGNIFICANT")
        print("  The null hypothesis is rejected.")
        print("  The EDVW model provides a statistically significant predictive")
        print("  advantage over the memoryless clique projection.")
    else:
        print("\n  CONCLUSION: NOT SIGNIFICANT")
        print("  The null hypothesis cannot be rejected.")
        print("  The predictive advantage of the EDVW model is indistinguishable")
        print("  from random noise across this sample.")

    return p_value, positive_ratio
