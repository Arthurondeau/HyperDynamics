import numpy as np
import scipy.sparse as sp
from collections import defaultdict
from tqdm import tqdm
from scipy import stats
from src.utils.socio_patterns.sp_utils import load_contacts, load_contacts_window
from src.utils.HMM.condition_likehood_comparison import evaluate_sociopatterns_trajectories, evaluate_coauthorship_causal_fast

# ─────────────────────────────────────────────────────────────────
# HELPER FUNCTIONS
# ─────────────────────────────────────────────────────────────────
def diagnose_hyperedge_routing_rule(trajectories, temporal_data):
    """
    Diagnoses if empirical trajectories exhibit a statistically significant 
    preference for structural continuity (memory) compared to a memoryless baseline.
    """
    empirical_overlaps = []
    null_overlaps = []
    
    # Iterate through all extracted trajectories
    for source_node, paths in tqdm(trajectories.items(), desc="Evaluating Trajectory Context"):
        for path_dict in paths:
            traj = path_dict['traj']
            times = path_dict['timestamp']
            
            # We need at least 3 nodes (2 steps) to evaluate context from step 1 to step 2
            if len(traj) < 3:
                continue
                
            for k in range(len(traj) - 2):
                v_prev = traj[k]
                v_curr = traj[k+1]
                v_next = traj[k+2]
                
                t_curr = times[k+1]
                t_next = times[k+2]
                
                # Check if temporal data exists for these timestamps
                if t_curr not in temporal_data or t_next not in temporal_data:
                    continue
                    
                edge_map_curr = temporal_data[t_curr]['edge_map']
                edge_map_next = temporal_data[t_next]['edge_map']
                
                # 1. Identify the origin state(s) at t_curr containing (v_prev, v_curr)
                origin_hyperedges = []
                for edge_tuple in edge_map_curr.keys():
                    if v_prev in edge_tuple and v_curr in edge_tuple:
                        origin_hyperedges.append(set(edge_tuple))
                        
                if not origin_hyperedges:
                    continue # The dyad was not part of any higher-order structure
                
                # Assume the walker occupies the largest hyperedge containing the dyad
                best_origin = max(origin_hyperedges, key=len)
                
                # 2. Identify the empirical destination state(s) at t_next containing (v_curr, v_next)
                dest_hyperedges = []
                for edge_tuple in edge_map_next.keys():
                    if v_curr in edge_tuple and v_next in edge_tuple:
                        dest_hyperedges.append(set(edge_tuple))
                        
                if not dest_hyperedges:
                    continue
                    
                best_dest = max(dest_hyperedges, key=len)
                
                # Calculate Empirical Jaccard Overlap
                intersection = len(best_origin.intersection(best_dest))
                union = len(best_origin.union(best_dest))
                emp_overlap = intersection / union if union > 0 else 0
                
                # 3. Calculate the Null Expectation
                available_null_edges = []
                for edge_tuple in edge_map_next.keys():
                    if v_curr in edge_tuple:
                        available_null_edges.append(set(edge_tuple))
                        
                # THE FIX: Only evaluate if the walker actually had a choice
                if len(available_null_edges) < 2:
                    continue
                    
                null_overlap_sum = 0
                for null_edge in available_null_edges:
                    n_inter = len(best_origin.intersection(null_edge))
                    n_union = len(best_origin.union(null_edge))
                    null_overlap_sum += (n_inter / n_union) if n_union > 0 else 0
                    
                expected_null_overlap = null_overlap_sum / len(available_null_edges)
                
                empirical_overlaps.append(emp_overlap)
                null_overlaps.append(expected_null_overlap)

    if not empirical_overlaps:
        print("[FAIL] No valid higher-order transitions with branching choices found.")
        return

    # 4. Statistical Validation
    emp_array = np.array(empirical_overlaps)
    null_array = np.array(null_overlaps)
    
    mean_emp = np.mean(emp_array)
    mean_null = np.mean(null_array)
    delta = emp_array - null_array
    
    print("==================================================")
    print(" ROUTING RULE DIAGNOSTIC: TOPOLOGICAL OVERLAP")
    print("==================================================")
    print(f" Valid branching transitions evaluated : {len(emp_array)}")
    print(f" Mean Empirical Overlap                : {mean_emp:.4f}")
    print(f" Mean Null Expected Overlap            : {mean_null:.4f}")
    print(f" Mean Difference (Empirical - Null)    : {np.mean(delta):.4f}")
    print("--------------------------------------------------")
    
    # THE FIX: Catch the zero-variance error
    if np.all(delta == 0):
        print(" [WARNING] All empirical choices perfectly matched the null average.")
        print(" Wilcoxon Statistic : N/A (Zero Variance)")
        print(" -> CONCLUSION: No structural bias detected. Transitions are neutral.")
    else:
        statistic, p_value = stats.wilcoxon(emp_array, null_array)
        print(f" Wilcoxon Statistic : {statistic}")
        print(f" p-value            : {p_value:.4e}")
        print("==================================================")
        
        if p_value < 0.05 and mean_emp > mean_null:
            print(" -> CONCLUSION: A statistically significant routing rule exists.")
            print("    Walkers actively bias their jumps to maintain structural continuity.")
        else:
            print(" -> CONCLUSION: No rule detected. Routing is indistinguishable from random.")
    
def _compute_B_S(R, W):
    delta_e = np.array(R.sum(axis=1)).flatten()
    d_v     = np.array(W.sum(axis=1)).flatten()

    # Safe inversion: allocate zeros, then fill only valid entries
    inv_delta_e          = np.zeros_like(delta_e, dtype=float)
    inv_d_v              = np.zeros_like(d_v,     dtype=float)
    inv_delta_e[delta_e > 0] = 1.0 / delta_e[delta_e > 0]
    inv_d_v[d_v > 0]         = 1.0 / d_v[d_v > 0]

    B = sp.diags(inv_delta_e) @ R
    S = sp.diags(inv_d_v)     @ W
    return B, S

def _get_row(M, idx):
    """Extracts a dense 1D row from a sparse or dense matrix."""
    row = M[idx, :]
    return row.toarray().flatten() if sp.issparse(row) else np.asarray(row).flatten()

def _get_col(M, idx):
    """Extracts a dense 1D column from a sparse or dense matrix."""
    col = M[:, idx]
    return col.toarray().flatten() if sp.issparse(col) else np.asarray(col).flatten()

def _get_edge_list(edge_map):
    """Returns edges ordered by their index: index -> edge_tuple."""
    return [edge for edge, _ in sorted(edge_map.items(), key=lambda x: x[1])]

def _safe_get_temporal(temporal_data, t):
    """Returns None if timestamp missing — caller handles gracefully."""
    return temporal_data.get(t, None)


def _compute_A(T_table, edges_prev, edges_curr, S_curr_row, k_max):
    """
    A[i,j] = T[k,l,c] * S[v_prev, e_curr_j]
    NO row normalization — S already provides the structural prior.
    c=0 transitions are allowed with a small floor to prevent dead states.
    """
    E_prev = len(edges_prev)
    E_curr = len(edges_curr)
    A = np.zeros((E_prev, E_curr), dtype=np.float64)

    for i, ep in enumerate(edges_prev):
        k      = min(len(ep), k_max)
        set_ep = set(ep)
        row_sum = 0.0
        for j, ec in enumerate(edges_curr):
            s = S_curr_row[j]
            if s == 0.0:
                continue
            l   = min(len(ec), k_max)
            c   = min(len(set_ep & set(ec)), k_max)
            val = T_table[k, l, c] * s
            A[i, j] = val
            row_sum += val

        # Normalize per-row so it is a proper conditional distribution
        # but only if the row has mass — otherwise leave as zero
        if row_sum > 0:
            A[i, :] /= row_sum

    return A

def _normalize_T(T_table, k_max):
    """
    Normalizes T so that for each origin class k:
        Σ_{l,c} T[k,l,c] = 1
    """
    for k in range(k_max + 1):
        s = T_table[k].sum()
        if s > 0:
            T_table[k] /= s

def _normalize_T_from_counts(T_table, n_hat, k_max, eps=1e-300):
    """M-step: replace T with normalized expected counts."""
    T_table[:] = 0.0
    for k in range(k_max + 1):
        s = n_hat[k].sum()
        if s > eps:
            T_table[k] = n_hat[k] / s


# ─────────────────────────────────────────────────────────────────
# CORE EM LOOP
# ─────────────────────────────────────────────────────────────────
def _init_T_table(k_max, eps_floor=1e-6):
    """
    Uniform initialization over ALL (k,l,c) pairs including c=0.
    c=0 means no overlap — still structurally possible (different cliques
    sharing only the focal person, who is not in the emission sequence).
    """
    T = np.full((k_max+1, k_max+1, k_max+1), eps_floor, dtype=np.float64)
    for k in range(1, k_max+1):
        for l in range(1, k_max+1):
            for c in range(0, min(k, l) + 1):   # c=0 now included
                T[k, l, c] = 1.0
    _normalize_T(T, k_max)
    return T

def learn_transition_table(
    trajectories,
    temporal_data,
    node_map,
    k_max   = 20,
    n_iter  = 30,
    eps     = 1e-300,
    tol     = 1e-5,
):
    T_table = _init_T_table(k_max)
    prev_ll = -np.inf

    for iteration in range(n_iter):

        n_hat    = np.zeros_like(T_table)
        total_ll = 0.0
        n_trajs  = 0
        n_skipped_missing_t  = 0
        n_skipped_zero_alpha = 0

        for start_node, path_list in tqdm(
            trajectories.items(),
            desc=f"EM iter {iteration+1}",
            leave=False
        ):
            for path_data in path_list:
                times = path_data['timestamp']
                traj  = path_data['traj']
                L     = len(traj)
                if L < 2:
                    continue

                # ════════════════════════════════════════════════
                # FORWARD PASS
                # ════════════════════════════════════════════════
                alphas         = []
                scales         = []
                edge_lists     = []
                trans_matrices = []
                B_next_cols    = []

                # ── Initial step t=0 → t=1 ──────────────────────
                v_0     = traj[0];  v_1     = traj[1]
                t_1     = times[1]

                td_1 = _safe_get_temporal(temporal_data, t_1)
                if td_1 is None:
                    n_skipped_missing_t += 1
                    continue

                v_0_idx = node_map.get(v_0, -1)
                v_1_idx = node_map.get(v_1, -1)
                if v_0_idx < 0 or v_1_idx < 0:
                    continue

                B1, S1  = _compute_B_S(td_1['R_t'], td_1['W_t'])
                edges_1 = _get_edge_list(td_1['edge_map'])

                S1_row = _get_row(S1, v_0_idx)
                B1_col = _get_col(B1, v_1_idx)

                alpha_1 = S1_row * B1_col
                scale_1 = alpha_1.sum()
                if scale_1 < eps:
                    n_skipped_zero_alpha += 1
                    continue
                alpha_1 /= scale_1

                alphas.append(alpha_1)
                scales.append(scale_1)
                edge_lists.append(edges_1)
                B_next_cols.append(B1_col)

                valid = True

                # ── Steps t=1 → t=2 … L-1 ───────────────────────
                for step in range(2, L):
                    v_prev     = traj[step-1]; v_curr     = traj[step]
                    t_curr     = times[step]

                    td_curr = _safe_get_temporal(temporal_data, t_curr)
                    if td_curr is None:
                        n_skipped_missing_t += 1
                        valid = False
                        break

                    v_prev_idx = node_map.get(v_prev, -1)
                    v_curr_idx = node_map.get(v_curr, -1)
                    if v_prev_idx < 0 or v_curr_idx < 0:
                        valid = False
                        break

                    B_curr, S_curr = _compute_B_S(td_curr['R_t'], td_curr['W_t'])
                    edges_curr     = _get_edge_list(td_curr['edge_map'])

                    S_curr_row = _get_row(S_curr, v_prev_idx)
                    B_curr_col = _get_col(B_curr, v_curr_idx)

                    A = _compute_A(T_table, edge_lists[-1], edges_curr,
                                   S_curr_row, k_max)
                    trans_matrices.append(A)

                    alpha_new = B_curr_col * (A.T @ alphas[-1])
                    scale_new = alpha_new.sum()
                    if scale_new < eps:
                        valid = False
                        break
                    alpha_new /= scale_new

                    alphas.append(alpha_new)
                    scales.append(scale_new)
                    edge_lists.append(edges_curr)
                    B_next_cols.append(B_curr_col)

                if not valid or len(trans_matrices) == 0:
                    continue

                total_ll += sum(np.log(max(s, eps)) for s in scales)
                n_trajs  += 1

                # ════════════════════════════════════════════════
                # BACKWARD PASS
                # ════════════════════════════════════════════════
                T_steps = len(alphas)
                betas   = [None] * T_steps
                betas[-1] = np.ones(len(alphas[-1]))

                for t in range(T_steps - 2, -1, -1):
                    A         = trans_matrices[t]
                    b_next    = B_next_cols[t+1]
                    beta_next = betas[t+1]
                    denom     = max(scales[t+1], eps)
                    betas[t]  = A @ (b_next * beta_next) / denom

                # ════════════════════════════════════════════════
                # E-STEP
                # ════════════════════════════════════════════════
                for t in range(T_steps - 1):
                    A         = trans_matrices[t]
                    b_next    = B_next_cols[t+1]
                    beta_next = betas[t+1]

                    xi     = (alphas[t][:, None]
                              * A
                              * (b_next * beta_next)[None, :])
                    xi_sum = xi.sum()
                    if xi_sum < eps:
                        continue
                    xi /= xi_sum

                    for i, ep in enumerate(edge_lists[t]):
                        k      = min(len(ep), k_max)
                        set_ep = set(ep)
                        for j, ec in enumerate(edge_lists[t+1]):
                            if xi[i, j] < eps:
                                continue
                            l = min(len(ec),               k_max)
                            c = min(len(set_ep & set(ec)), k_max)
                            n_hat[k, l, c] += xi[i, j]

        # ════════════════════════════════════════════════════════
        # M-STEP
        # ════════════════════════════════════════════════════════
        _normalize_T_from_counts(T_table, n_hat, k_max, eps)

        print(f"Iter {iteration+1:3d} | LL = {total_ll:12.4f} | "
              f"ΔLL = {total_ll - prev_ll:+.6f} | "
              f"Trajs = {n_trajs} | "
              f"Skipped (missing t) = {n_skipped_missing_t} | "
              f"Skipped (zero α) = {n_skipped_zero_alpha}")

        if n_trajs == 0:
            print("[FATAL] No valid trajectories. Check timestamp alignment "
                  "and node_map coverage.")
            break

        if abs(total_ll - prev_ll) < tol and iteration > 0:
            print("Converged.")
            break
        prev_ll = total_ll

    return T_table

# ─────────────────────────────────────────────────────────────────
# EVALUATION WITH LEARNED T  (replaces evaluate_temporal_emp_trajectories)
# ─────────────────────────────────────────────────────────────────

def evaluate_with_learned_T(
    trajectories,
    temporal_data,
    node_map,
    T_table,
    k_max = 20,
    eps   = 1e-300,
    save_path = None,
):
    """
    Evaluates trajectory likelihoods using the LEARNED T_table.
    Structurally identical to the old evaluate function but:
      - No Te parameter
      - No stay_prob / switch_prob
      - Transition governed purely by T_table via _compute_A
    """
    total_hmm_ll    = 0.0
    total_clique_ll = 0.0
    total_transitions = 0

    traj_hmm_mles    = []
    traj_clique_mles = []
    step_gaps_hmm    = defaultdict(list)

    for start_node, path_list in trajectories.items():
        for path_data in path_list:
            times = path_data['timestamp']
            traj  = path_data['traj']
            L     = len(traj)
            if L < 2:
                continue

            traj_hmm_ll    = 0.0
            traj_clique_ll = 0.0
            temp_gaps      = []

            # ── Initial step ────────────────────────────────────
            v_0     = traj[0]; v_1     = traj[1]
            v_0_idx = node_map[v_0]; v_1_idx = node_map[v_1]
            t_1     = times[1]

            td_1          = temporal_data[t_1]
            B1, S1        = _compute_B_S(td_1['R_t'], td_1['W_t'])
            edges_1       = _get_edge_list(td_1['edge_map'])
            P_clique1     = S1 @ B1

            S1_row   = _get_row(S1, v_0_idx)
            B1_col   = _get_col(B1, v_1_idx)

            alpha    = S1_row * B1_col
            prob_hmm = alpha.sum()
            prob_clique = _get_clique_prob(P_clique1, v_0_idx, v_1_idx)

            if prob_hmm < eps or prob_clique < eps:
                continue

            traj_hmm_ll    += np.log(prob_hmm)
            traj_clique_ll += np.log(prob_clique)
            temp_gaps.append(np.log(prob_hmm) - np.log(prob_clique))
            alpha /= prob_hmm   # normalize belief state

            edges_prev = edges_1

            # ── Steps 2 … L ─────────────────────────────────────
            valid = True
            for step in range(2, L):
                v_prev    = traj[step - 1]; v_curr    = traj[step]
                v_prev_idx = node_map[v_prev]; v_curr_idx = node_map[v_curr]
                t_curr    = times[step]

                td_curr        = temporal_data[t_curr]
                B_curr, S_curr = _compute_B_S(td_curr['R_t'], td_curr['W_t'])
                edges_curr     = _get_edge_list(td_curr['edge_map'])
                P_clique_curr  = S_curr @ B_curr

                S_curr_row = _get_row(S_curr, v_prev_idx)
                B_curr_col = _get_col(B_curr, v_curr_idx)

                # Transition via learned T_table
                A          = _compute_A(T_table, edges_prev, edges_curr,
                                        S_curr_row, k_max)
                alpha_new  = B_curr_col * (A.T @ alpha)
                prob_hmm   = alpha_new.sum()
                prob_clique = _get_clique_prob(P_clique_curr, v_prev_idx, v_curr_idx)

                if prob_hmm < eps or prob_clique < eps:
                    valid = False
                    break

                traj_hmm_ll    += np.log(prob_hmm)
                traj_clique_ll += np.log(prob_clique)
                temp_gaps.append(np.log(prob_hmm) - np.log(prob_clique))
                alpha      = alpha_new / prob_hmm
                edges_prev = edges_curr

            if not valid:
                continue

            n_steps = L - 1
            traj_hmm_mles.append(traj_hmm_ll / n_steps)
            traj_clique_mles.append(traj_clique_ll / n_steps)
            total_hmm_ll    += traj_hmm_ll
            total_clique_ll += traj_clique_ll
            total_transitions += n_steps

            for t_idx, gap in enumerate(temp_gaps):
                step_gaps_hmm[t_idx + 1].append(gap)

    avg_hmm    = total_hmm_ll    / total_transitions
    avg_clique = total_clique_ll / total_transitions
    delta      = avg_hmm - avg_clique

    print(f"\n--- MLE COMPARISON (Learned T) ---")
    print(f"Transitions  : {total_transitions}")
    print(f"Clique (null): {avg_clique:.6f}")
    print(f"HMM (learned): {avg_hmm:.6f}")
    print(f"Delta        : {delta:+.6f}")


    return avg_hmm, avg_clique


def _get_clique_prob(P_clique, v_idx, w_idx):
    p = P_clique[v_idx, w_idx]
    if sp.issparse(P_clique):
        p = p.toarray().item() if hasattr(p, 'toarray') else float(p)
    return float(p)













######


import numpy as np
import networkx as nx
from collections import defaultdict
from tqdm import tqdm
from scipy.stats import wilcoxon


# ─────────────────────────────────────────────────────────────────────────────
# STEP 1 — Extract trajectories from SocioPatterns
# ─────────────────────────────────────────────────────────────────────────────
def build_sociopatterns_temporal_hypergraph(contact_data):
    """
    Builds temporal hypergraph from SocioPatterns contact data.
    Identical structure to build_temporal_hypergraph_truncated.
    Each timestamp → cliques → R_t, W_t, edge_map.
    """
    # ── Global node mapping ───────────────────────────────────
    all_nodes    = sorted(set(contact_data['i']) | set(contact_data['j']))
    node_to_idx  = {n: i for i, n in enumerate(all_nodes)}
    num_nodes    = len(all_nodes)

    # ── Group contacts by timestamp ───────────────────────────
    by_time = defaultdict(list)
    for t, i, j in zip(contact_data['t'], contact_data['i'], contact_data['j']):
        by_time[int(t)].append((int(i), int(j)))

    sorted_times = sorted(by_time.keys())
    temporal_data = {}

    print(f"Building hypergraphs for {len(sorted_times)} timestamps...")
    for t in tqdm(sorted_times):
        G = nx.Graph()
        G.add_edges_from(by_time[t])
        G.remove_nodes_from(list(nx.isolates(G)))

        raw_hyperedges = [
            c for c in nx.find_cliques(G) if len(c) >= 2
        ]
        if not raw_hyperedges:
            continue

        canonical_edges = [tuple(sorted(e)) for e in raw_hyperedges]
        E_t             = len(canonical_edges)
        edge_to_idx     = {e: i for i, e in enumerate(canonical_edges)}

        row_R, col_R, data_R = [], [], []
        row_W, col_W, data_W = [], [], []

        for e_idx, e_nodes in enumerate(canonical_edges):
            e_size      = len(e_nodes)
            mapped      = [node_to_idx[v] for v in e_nodes]

            row_R.extend([e_idx] * e_size)
            col_R.extend(mapped)
            data_R.extend([1.0]   * e_size)

            row_W.extend(mapped)
            col_W.extend([e_idx]  * e_size)
            data_W.extend([float(e_size)] * e_size)

        R_t = sp.csr_matrix((data_R, (row_R, col_R)),
                             shape=(E_t, num_nodes))
        W_t = sp.csc_matrix((data_W, (row_W, col_W)),
                             shape=(num_nodes, E_t))

        temporal_data[t] = {
            'R_t'     : R_t,
            'W_t'     : W_t,
            'edge_map': edge_to_idx,
        }

    return temporal_data, node_to_idx


def reformat_trajectories_for_eval(trajectories_list):
    """
    Converts list of {'traj', 'groups', 'times'} dicts
    into the {start_node: [path_data]} format expected
    by evaluate_temporal_emp_trajectories.
    """
    out = defaultdict(list)
    for traj_data in trajectories_list:
        start_node = traj_data['traj'][0]
        out[start_node].append({
            'traj'     : traj_data['traj'],
            'timestamp': traj_data['times'],
        })
    return dict(out)

def build_Te_from_T_learned(T_learned, max_k=20):
    """
    Te[k, l] is used by precompute_temporal_hmm_matrices as:
        stay_prob[e]   = Te[size_e, size_e]
        switch_prob[e] = 1 - stay_prob[e]

    The diagonal Te[k, k] must encode EXACT group survival:
        P(next group = same group | current group has size k)
        = T_learned[k, k, k]   ← size k, overlap k = full overlap

    Off-diagonal Te[k, l] encodes switching to a group of size l:
        = T_learned[k, l, :].sum()  (marginal over overlap c)
    But only the diagonal is used by the existing function.
    """
    k_max = max(max_k, T_learned.shape[0] - 1)
    Te    = np.zeros((k_max + 1, k_max + 1), dtype=np.float64)

    for k in range(k_max + 1):
        for l in range(k_max + 1):
            if k < T_learned.shape[0] and l < T_learned.shape[1]:
                if k == l:
                    # EXACT SAME GROUP: full overlap c = k
                    c = min(k, T_learned.shape[2] - 1)
                    Te[k, l] = T_learned[k, l, c]
                else:
                    # DIFFERENT SIZE: marginal over overlap c
                    Te[k, l] = T_learned[k, l, :].sum()

        # Normalize row
        row_sum = Te[k, :].sum()
        if row_sum > 0:
            Te[k, :] /= row_sum

    # Diagnostic
    print("\n--- Te diagonal (stay probability per group size) ---")
    print(f"{'k':>4} | {'Te[k,k] (learned)':>18} | {'T[k,k,k] raw':>14} | {'EDVW (k-2)/k':>14}")
    print("-" * 58)
    for k in range(2, min(k_max + 1, 12)):
        raw    = T_learned[k, k, k] if k < T_learned.shape[0] else 0.0
        edvw   = max(0.0, (k - 2) / k)
        print(f"{k:>4} | {Te[k,k]:>18.4f} | {raw:>14.4f} | {edvw:>14.4f}")

    return Te

def extract_sociopatterns_trajectories(contact_data, n_walkers=500,
                                        max_steps=100, seed=42):
    rng = np.random.default_rng(seed)

    by_time = defaultdict(list)
    for t, i, j in zip(contact_data['t'], contact_data['i'], contact_data['j']):
        by_time[int(t)].append((int(i), int(j)))
    sorted_times = sorted(by_time.keys())

    print("Building cliques...")
    cliques_by_time = {}
    for t in tqdm(sorted_times):
        G = nx.Graph()
        G.add_edges_from(by_time[t])
        cliques_by_time[t] = [frozenset(c) for c in nx.find_cliques(G) if len(c) >= 2]

    by_person = defaultdict(list)
    for t in sorted_times:
        for clique in cliques_by_time[t]:
            for person in clique:
                by_person[person].append((t, clique))

    all_nodes = list(by_person.keys())
    trajectories = []

    for _ in range(n_walkers):
        start_node = int(rng.choice(all_nodes))
        if not by_person[start_node]:
            continue

        start_idx = int(rng.integers(0, len(by_person[start_node])))
        t_curr, group_curr = by_person[start_node][start_idx]

        candidates = list(group_curr - {start_node})
        if not candidates:
            continue

        current_node = int(rng.choice(candidates))
        current_time = t_curr

        traj   = [start_node, current_node]
        groups = [group_curr]
        times  = [t_curr, t_curr]

        for step in range(max_steps - 2):
            events = by_person[current_node]

            # Binary search for first event strictly after current_time
            lo, hi = 0, len(events)
            while lo < hi:
                mid = (lo + hi) // 2
                if events[mid][0] <= current_time:
                    lo = mid + 1
                else:
                    hi = mid

            if lo >= len(events):
                break

            t_next, group_next = events[lo]

            # ── KEY CONSTRAINT: consecutive timestamps only ────────────
            if t_next - current_time > 20:   # SocioPatterns resolution = 20s
                break

            candidates = list(group_next - {current_node})
            if not candidates:
                break

            next_node = int(rng.choice(candidates))
            traj.append(next_node)
            groups.append(group_next)
            times.append(t_next)

            current_node = next_node
            current_time = t_next

        if len(traj) >= 5:
            trajectories.append({
                'traj'  : traj,
                'groups': groups,   # hidden states — from sensor data
                'times' : times
            })

    print(f"Extracted {len(trajectories)} trajectories")
    print(f"Mean length : {np.mean([len(t['traj']) for t in trajectories]):.1f}")
    return trajectories, by_person, cliques_by_time


# ─────────────────────────────────────────────────────────────────────────────
# STEP 2 — Learn T[k,l,c] from TRAINING trajectories
# ─────────────────────────────────────────────────────────────────────────────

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


# ─────────────────────────────────────────────────────────────────────────────
# STEP 3 — Evaluate L_HMM vs L_null on TEST trajectories
# ─────────────────────────────────────────────────────────────────────────────


def evaluate_hmm_vs_null(test_trajectories, T_learned, by_person,
                          k_max=20, eps=1e-300):
    """
    For each test trajectory, compute:
      L_null : log P(trajectory | pairwise Markov chain)
      L_HMM  : log P(trajectory | T_learned group transition law)

    KEY SEPARATION:
      - Hidden states (groups) are KNOWN from sensor data
      - T_learned was estimated on TRAINING trajectories only
      - Test trajectories were NEVER seen during learning
      - Delta > 0 means T generalizes: a universal group law exists

    The null model uses empirical pairwise transition frequencies
    estimated from the SAME training trajectories — so both models
    have access to the same information, just at different orders.
    """

    # ── Build null model from training pairwise frequencies ───
    # (estimated from by_person, which covers all walkers)
    # P_null[v][w] = empirical P(next contact = w | current = v)
    pairwise_counts = defaultdict(lambda: defaultdict(float))
    for node, timeline in by_person.items():
        for i in range(len(timeline) - 1):
            t_curr, group_curr = timeline[i]
            t_next, group_next = timeline[i+1]
            # Walker at node contacts someone in group_next
            for w in group_next:
                if w != node:
                    pairwise_counts[node][w] += 1.0

    # Normalize to probabilities
    P_null = {}
    for v, counts in pairwise_counts.items():
        total = sum(counts.values())
        if total > 0:
            P_null[v] = {w: c/total for w, c in counts.items()}

    # ── Evaluate each test trajectory ─────────────────────────
    traj_hmm_lls  = []
    traj_null_lls = []
    traj_deltas   = []

    for traj_data in test_trajectories:
        traj   = traj_data['traj']
        groups = traj_data['groups']
        T      = len(traj)

        if T < 3:
            continue

        hmm_ll  = 0.0
        null_ll = 0.0
        n_steps = 0
        valid   = True

        for t in range(1, T-1):
            v_prev  = traj[t]       # current node
            v_curr  = traj[t+1]     # next node (what we predict)
            e_prev  = groups[t-1]   # group that led to v_prev
            e_curr  = groups[t]     # group that led to v_curr (KNOWN)

            # ── NULL: pairwise P(v_curr | v_prev) ────────────
            p_null = P_null.get(v_prev, {}).get(v_curr, eps)
            if p_null < eps:
                valid = False
                break
            null_ll += np.log(p_null)

            # ── HMM: P(v_curr | e_prev, v_prev) ──────────────
            # = sum over possible next groups e of:
            #   T[|e_prev|, |e|, |e_prev ∩ e|] * P(v_curr ∈ e) / |e|
            #
            # But we KNOW e_curr from the sensor data.
            # So the HMM probability is:
            #   P(e_curr | e_prev) * P(v_curr | e_curr)
            #
            # P(e_curr | e_prev) from T[k,l,c]
            k = min(len(e_prev), k_max)
            l = min(len(e_curr), k_max)
            c = min(len(e_prev & e_curr), k_max)

            p_transition = T_learned[k, l, c]

            # P(v_curr | e_curr) = 1/|e_curr| if v_curr in e_curr
            if v_curr not in e_curr:
                valid = False
                break
            p_emission = 1.0 / len(e_curr)

            p_hmm = p_transition * p_emission
            if p_hmm < eps:
                # Smooth: T[k,l,c] might be zero for unseen transitions
                p_hmm = eps
            hmm_ll += np.log(p_hmm)
            n_steps += 1

        if not valid or n_steps == 0:
            continue

        per_step_hmm  = hmm_ll  / n_steps
        per_step_null = null_ll / n_steps
        delta         = per_step_hmm - per_step_null

        traj_hmm_lls.append(per_step_hmm)
        traj_null_lls.append(per_step_null)
        traj_deltas.append(delta)

    # ── Statistical summary ────────────────────────────────────
    traj_deltas   = np.array(traj_deltas)
    traj_hmm_lls  = np.array(traj_hmm_lls)
    traj_null_lls = np.array(traj_null_lls)

    print(f"\n{'='*50}")
    print(f"  TEST RESULTS ({len(traj_deltas)} valid trajectories)")
    print(f"{'='*50}")
    print(f"  Mean L_null  (per step) : {traj_null_lls.mean():.4f}")
    print(f"  Mean L_HMM   (per step) : {traj_hmm_lls.mean():.4f}")
    print(f"  Mean Delta              : {traj_deltas.mean():+.4f}")
    print(f"  Positive Delta          : "
          f"{(traj_deltas > 0).sum()}/{len(traj_deltas)} "
          f"({100*(traj_deltas>0).mean():.1f}%)")

    if len(traj_deltas) >= 10:
        stat, p = wilcoxon(traj_deltas)
        print(f"  Wilcoxon p-value        : {p:.4e}")
        if p < 0.05 and traj_deltas.mean() > 0:
            print("\n  CONCLUSION: T[k,l,c] generalizes to held-out trajectories.")
            print("  A universal group transition law exists in this dataset.")
            print("  Hypergraph structure is empirically beneficial.")
        else:
            print("\n  CONCLUSION: No significant advantage for group transition law.")
            print("  Pairwise model is sufficient for this dataset.")

    return traj_deltas, traj_hmm_lls, traj_null_lls


# ─────────────────────────────────────────────────────────────────────────────
# FULL PIPELINE
# ─────────────────────────────────────────────────────────────────────────────

def run_sociopatterns_hmm_test(path_folder, dataset_name, delta_t, n_walkers=500, max_steps=100,
                                train_ratio=0.7, k_max=20, seed=42):
    """
    Complete pipeline:
      1. Extract trajectories from real SocioPatterns contact data
      2. Split into train/test (by walker, never by time)
      3. Learn T[k,l,c] on training walkers
      4. Evaluate L_HMM vs L_null on test walkers
      5. Report Delta and statistical significance

    The train/test split is across WALKERS not time, so:
      - Training walkers inform the group transition law T
      - Test walkers evaluate whether T generalizes
      - No data leakage between train and test
    """

    # ── Load contacts ONCE with the chosen delta_t ────────────────
    contact_data = load_contacts_window(
        path_folder = path_folder,
        name_file   = dataset_name,
        delta_t     = delta_t,      # applies to EVERYTHING downstream
    )

    # ── 1. Build temporal hypergraph from SocioPatterns ───────────
    temporal_data, node_map = build_sociopatterns_temporal_hypergraph(
        contact_data
    )
    print('temporal_data',temporal_data)

    # ── Extract trajectories from THE SAME contact_data ───────────
    all_trajs, by_person, cliques_by_time = \
        extract_consecutive_trajectories(
            contact_data,           # ← same aggregated data
            max_gap_seconds = contact_data['t'].diff().median() * 1.5
                              if delta_t is None else delta_t * 1.5,
            n_walkers       = n_walkers,
            max_steps       = max_steps,
            seed            = seed,
        )

    rng        = np.random.default_rng(42)
    idx        = np.random.permutation(len(all_trajs))
    split      = int(train_ratio * len(all_trajs))
    train_trajs = [all_trajs[i] for i in idx[:split]]
    test_trajs  = [all_trajs[i] for i in idx[split:]]

    # ── 3. Learn T[k,l,c] on training trajectories ────────────────
    T_learned, counts = learn_T_from_trajectories(train_trajs, k_max=k_max)


    # Check max edge size in your data before building Te
    max_edge_size = max(
        R.getnnz(axis=1).max()
        for t_data in temporal_data.values()
        for R in [t_data['R_t']]
    )
    print(f"Max edge size in data: {max_edge_size}")

    
    # Build Te with sufficient size
    Te = build_Te_from_T_learned(T_learned, max_k=k_max)

    # ── 5. Reformat test trajectories ─────────────────────────────
    test_formatted  = reformat_trajectories_for_eval(test_trajs)
    train_formatted = reformat_trajectories_for_eval(train_trajs)

    # Check actual gap distribution in your trajectories
    gaps = []
    survival = []
    for traj_data in test_trajs:
        times = traj_data['times']
        groups = traj_data['groups']
        for i in range(len(times)-1):
            gap = times[i+1] - times[i]
            gaps.append(gap)
            # Did the group survive?
            if i < len(groups)-1:
                survival.append(1.0 if groups[i] == groups[i+1] else 0.0)

    print(f"Mean gap          : {np.mean(gaps):.1f}s")
    print(f"Max gap           : {max(gaps):.1f}s")
    print(f"Fraction gap=20s  : {np.mean([g<=20 for g in gaps]):.3f}")
    print(f"Group survival    : {np.mean(survival):.3f}")
    print(f"N test trajs      : {len(test_trajs)}")
    print(f"Mean traj length  : {np.mean([len(t['traj']) for t in test_trajs]):.1f}")





    # ── 6. Evaluate — EXACTLY the existing function, zero changes ─
    avg_hmm, avg_null = evaluate_sociopatterns_trajectories(
        trajectories_list = test_trajs,
        temporal_data     = temporal_data,
        T_learned         = T_learned,
        node_map          = node_map,
        k_max             = k_max,
    )



    return {
        'T_learned'  : T_learned,
        'counts'     : counts,
        'hmm_lls'    : avg_hmm,
        'null_lls'   : avg_null,
        'train_trajs': train_trajs,
        'test_trajs' : test_trajs,
    }




def extract_consecutive_trajectories(
    contact_data,
    max_gap_seconds = 20,    # only follow contacts at t+20s
    n_walkers       = 500,
    max_steps       = 50,
    seed            = 42,
):
    """
    Extracts trajectories where CONSECUTIVE steps happen at
    consecutive timestamps (gap <= max_gap_seconds).

    This guarantees that the group at step t has a real chance
    of surviving to step t+1 — which is what your persistence
    analysis showed (28% exact survival at 20s gap).

    If no contact exists at the next timestamp, the trajectory ends.
    """
    rng = np.random.default_rng(seed)

    by_time = defaultdict(list)
    for t, i, j in zip(contact_data['t'], contact_data['i'], contact_data['j']):
        by_time[int(t)].append((int(i), int(j)))

    sorted_times = sorted(by_time.keys())

    import networkx as nx
    print("Building cliques...")
    cliques_by_time = {}
    for t in tqdm(sorted_times):
        G = nx.Graph()
        G.add_edges_from(by_time[t])
        cliques_by_time[t] = [
            frozenset(c) for c in nx.find_cliques(G) if len(c) >= 2
        ]

    # Per person: sorted list of (t, clique)
    by_person = defaultdict(list)
    for t in sorted_times:
        for clique in cliques_by_time[t]:
            for person in clique:
                by_person[person].append((t, clique))

    # Time → index for fast lookup
    time_to_idx = {t: i for i, t in enumerate(sorted_times)}

    all_nodes    = list(by_person.keys())
    trajectories = []

    for _ in range(n_walkers):
        start_node = int(rng.choice(all_nodes))
        if not by_person[start_node]:
            continue

        # Pick a random starting event
        start_evt_idx = int(rng.integers(0, len(by_person[start_node])))
        t_curr, group_curr = by_person[start_node][start_evt_idx]

        candidates = list(group_curr - {start_node})
        if not candidates:
            continue

        current_node = int(rng.choice(candidates))
        current_time = t_curr

        traj   = [start_node, current_node]
        groups = [group_curr]
        times  = [t_curr, t_curr]

        for _ in range(max_steps - 2):
            # Find NEXT timestamp for current_node
            # that is within max_gap_seconds
            t_idx = time_to_idx.get(current_time, -1)
            if t_idx < 0:
                break

            # Look at immediately next timestamps only
            found = False
            for next_t_idx in range(t_idx + 1, len(sorted_times)):
                t_next = sorted_times[next_t_idx]

                # ── KEY CONSTRAINT ─────────────────────────────
                if t_next - current_time > max_gap_seconds:
                    break   # gap too large → trajectory ends

                # Does current_node appear at t_next?
                next_cliques = [
                    c for c in cliques_by_time.get(t_next, [])
                    if current_node in c
                ]
                if not next_cliques:
                    continue

                # Pick a random clique and a random next node
                group_next = next_cliques[int(rng.integers(len(next_cliques)))]
                candidates = list(group_next - {current_node})
                if not candidates:
                    continue

                next_node = int(rng.choice(candidates))

                traj.append(next_node)
                groups.append(group_next)
                times.append(t_next)

                current_node = next_node
                current_time = t_next
                found = True
                break

            if not found:
                break   # no valid next step → trajectory ends

        if len(traj) >= 5:
            trajectories.append({
                'traj'  : traj,
                'groups': groups,
                'times' : times,
            })

    print(f"Extracted {len(trajectories)} trajectories")
    if trajectories:
        lengths = [len(t['traj']) for t in trajectories]
        print(f"Mean length : {np.mean(lengths):.1f}")
        print(f"Min length  : {min(lengths)}")
        print(f"Max length  : {max(lengths)}")

        # Verify gap constraint
        gaps = []
        for t in trajectories:
            for i in range(len(t['times']) - 1):
                gaps.append(t['times'][i+1] - t['times'][i])
        print(f"Mean time gap between steps : {np.mean(gaps):.1f}s")
        print(f"Max  time gap between steps : {max(gaps):.1f}s")

    return trajectories, by_person, cliques_by_time





#### CO AUTHORSHIP ##### 


def build_dblp_temporal_hypergraph(posts, node_to_idx):
    """
    Builds CUMULATIVE temporal hypergraph from DBLP.

    At year t: hyperedges = ALL papers published UP TO year t.
    This is causal: at hop time t, S[v,e] only weights
    papers that existed when the hop was made.

    Returns temporal_data keyed by year.
    """
    num_nodes = len(node_to_idx)

    # Group papers by year
    by_year = defaultdict(list)
    for t, authors in posts:
        by_year[t].append(authors)

    sorted_years = sorted(by_year.keys())
    print(f"Year range: {sorted_years[0]} → {sorted_years[-1]}")

    temporal_data = {}
    
    # Build CUMULATIVELY: each year adds new papers to previous
    cumulative_edges   = {}   # edge_tuple → edge_idx
    row_R, col_R, data_R = [], [], []
    row_W, col_W, data_W = [], [], []
    e_idx = 0

    for year in tqdm(sorted_years, desc="Building temporal HG"):
        # Add papers published THIS year
        for authors in by_year[year]:
            e_tuple = tuple(sorted(authors))
            if e_tuple not in cumulative_edges:
                cumulative_edges[e_tuple] = e_idx
                e_size = len(e_tuple)
                mapped = [node_to_idx[v] for v in e_tuple]
                row_R.extend([e_idx] * e_size)
                col_R.extend(mapped)
                data_R.extend([1.0] * e_size)
                row_W.extend(mapped)
                col_W.extend([e_idx] * e_size)
                data_W.extend([float(e_size)] * e_size)
                e_idx += 1

        E_t = e_idx  # number of edges up to this year

        # Build sparse matrices for this cumulative snapshot
        R_t = sp.csr_matrix(
            (data_R[:], (row_R[:], col_R[:])),
            shape=(E_t, num_nodes)
        )
        W_t = sp.csc_matrix(
            (data_W[:], (row_W[:], col_W[:])),
            shape=(num_nodes, E_t)
        )

        temporal_data[year] = {
            'R_t'     : R_t,
            'W_t'     : W_t,
            'edge_map': dict(cumulative_edges),  # snapshot copy
        }

    print(f"Built {len(temporal_data)} yearly snapshots")
    print(f"Final hyperedge count: {e_idx}")
    return temporal_data


def extract_coauthorship_trajectories_causal(
    posts, node_to_idx,
    min_papers = 5,
    n_walkers  = 500,
    max_steps  = 50,
    seed       = 42,
):
    """
    Chronological walk with REAL timestamps stored.
    Causal: at each step, only past papers are visible.
    """
    rng = np.random.default_rng(seed)

    by_author = defaultdict(list)
    for idx, (t, authors) in enumerate(posts):
        for author in authors:
            by_author[author].append((t, idx))
    for author in by_author:
        by_author[author].sort(key=lambda x: x[0])

    active_authors = [a for a, papers in by_author.items()
                      if len(papers) >= min_papers]

    trajectories = []

    for _ in range(n_walkers):
        start_author = int(rng.choice(active_authors))
        events       = by_author[start_author]
        start_evt    = int(rng.integers(len(events) - 1))

        t_start, post_idx     = events[start_evt]
        _, paper_authors      = posts[post_idx]
        coauthors             = list(paper_authors - {start_author})
        if not coauthors:
            continue

        current_node = int(rng.choice(coauthors))
        current_time = t_start

        traj   = [start_author, current_node]
        groups = [paper_authors]
        times  = [t_start, t_start]   # ← REAL timestamps, not 0

        for _ in range(max_steps - 2):
            node_events = by_author.get(current_node, [])
            if not node_events:
                break

            # Strictly next paper chronologically
            lo, hi = 0, len(node_events)
            while lo < hi:
                mid = (lo + hi) // 2
                if node_events[mid][0] <= current_time:
                    lo = mid + 1
                else:
                    hi = mid

            if lo >= len(node_events):
                break

            t_next, next_post_idx    = node_events[lo]
            _, next_paper_authors    = posts[next_post_idx]
            coauthors                = list(next_paper_authors - {current_node})
            if not coauthors:
                break

            next_node = int(rng.choice(coauthors))
            traj.append(next_node)
            groups.append(next_paper_authors)
            times.append(t_next)          # ← real timestamp

            current_node = next_node
            current_time = t_next

        if len(traj) >= 5:
            trajectories.append({
                'traj'  : traj,
                'groups': groups,
                'times' : times,   # real years, e.g. [2010, 2011, 2013]
            })

    return trajectories, by_author



def run_coauthorship_hmm_test_causal(
    path_nverts, path_simplices, path_times,
    min_size    = 2,
    min_papers  = 5,
    n_walkers   = 500,
    max_steps   = 50,
    train_ratio = 0.7,
    k_max       = 20,
    seed        = 42,
):
    rng = np.random.default_rng(seed)

    # ── Load ──────────────────────────────────────────────────
    nverts    = np.loadtxt(path_nverts,    dtype=int)
    simplices = np.loadtxt(path_simplices, dtype=int)
    times     = np.loadtxt(path_times,     dtype=int)

    posts, pointer = [], 0
    for i in range(len(nverts)):
        size    = nverts[i]
        t       = int(times[i])
        authors = frozenset(int(x) for x in simplices[pointer:pointer+size])
        pointer += size
        if len(authors) >= min_size:
            posts.append((t, authors))
    posts.sort(key=lambda x: x[0])

    all_authors = sorted(set(a for _, authors in posts for a in authors))
    node_to_idx = {n: i for i, n in enumerate(all_authors)}
    print(f"Authors: {len(node_to_idx)}  Papers: {len(posts)}")

    # ── Build CAUSAL temporal hypergraph ──────────────────────
    temporal_data = build_dblp_temporal_hypergraph(posts, node_to_idx)

    # ── Extract causal trajectories ───────────────────────────
    all_trajs, by_author = extract_coauthorship_trajectories_causal(
        posts, node_to_idx,
        min_papers=min_papers, n_walkers=n_walkers,
        max_steps=max_steps, seed=seed,
    )

    # ── Split ─────────────────────────────────────────────────
    idx         = rng.permutation(len(all_trajs))
    split       = int(train_ratio * len(all_trajs))
    train_trajs = [all_trajs[i] for i in idx[:split]]
    test_trajs  = [all_trajs[i] for i in idx[split:]]
    diagnose_beta_result(all_trajs, posts, by_author)

    # ── Learn T ───────────────────────────────────────────────
    T_learned, counts = learn_T_from_trajectories(train_trajs, k_max=k_max)

    # ── Evaluate with TEMPORAL function ───────────────────────
    # This uses temporal_data[year] at each step → fully causal
    Te = build_Te_from_T_learned(T_learned, max_k=k_max)

    test_formatted = reformat_trajectories_for_eval(test_trajs)

    beta, deltas, null_lls, model_lls = evaluate_with_beta(
        test_trajectories  = test_trajs,
        train_trajectories = train_trajs,
        posts              = posts,
        by_author          = by_author,
    )
    print('delta',deltas)
    avg_hmm, avg_null = evaluate_coauthorship_causal_fast(
        test_trajectories  = test_trajs,
        train_trajectories = train_trajs,
        posts              = posts,
        by_author          = by_author,
        T_learned          = T_learned,
        k_max              = 20,
    )

    return avg_hmm, avg_null





def learn_beta_team_persistence(trajectories, by_author, posts, eps=1e-300):
    """
    Learn ONE parameter β capturing team persistence.

    P(next paper e | prev paper e', current author v)
      ∝ exp(β × |e' ∩ e|) × S[v, e]

    β > 0: team persistence (shared coauthors → higher probability)
    β = 0: null model (overlap irrelevant)
    β < 0: team avoidance

    Estimated by MLE on training trajectories.
    One parameter → no overfitting.
    Uses ACTUAL IDENTITY of hyperedges, not just sizes.
    """
    from scipy.optimize import minimize_scalar

    def neg_log_likelihood(beta):
        total_ll = 0.0
        for traj_data in trajectories:
            traj   = traj_data['traj']
            groups = traj_data['groups']
            times  = traj_data['times']

            for step in range(len(groups) - 1):
                v_prev  = traj[step + 1]  # walker after hop
                t_curr  = times[step + 1]
                e_prev  = groups[step]    # previous hyperedge identity
                e_curr  = groups[step+1]  # next hyperedge identity

                # Causal papers of v_prev
                papers_vprev = [(t, i) for t, i in by_author.get(v_prev, [])
                                if t <= t_curr]
                if not papers_vprev:
                    continue

                # Compute unnormalized weights for each candidate paper
                c_curr = len(set(e_prev) & set(e_curr))  # actual overlap

                # Numerator: weight of the actual next paper
                numerator = np.exp(beta * c_curr)

                # Denominator: sum over ALL causal papers of v_prev
                denominator = 0.0
                for _, post_idx in papers_vprev:
                    _, paper = posts[post_idx]
                    c_j = len(set(e_prev) & set(paper))
                    denominator += np.exp(beta * c_j)

                if denominator < eps:
                    continue

                total_ll += np.log(numerator / denominator)

        return -total_ll   # minimize negative LL

    # Line search over β
    result = minimize_scalar(
        neg_log_likelihood,
        bounds=(-5, 10),
        method='bounded'
    )
    beta_hat = result.x
    ll_hat   = -result.fun

    # Null model: β=0
    ll_null  = -neg_log_likelihood(0.0)

    # Likelihood ratio test
    lr_stat  = 2 * (ll_hat - ll_null)
    from scipy.stats import chi2
    p_value  = chi2.sf(lr_stat, df=1)   # one degree of freedom

    print(f"\n{'='*60}")
    print(f"  TEAM PERSISTENCE TEST (β model)")
    print(f"{'='*60}")
    print(f"  β_hat          : {beta_hat:+.4f}")
    print(f"  LL(β=β_hat)    : {ll_hat:.2f}")
    print(f"  LL(β=0, null)  : {ll_null:.2f}")
    print(f"  LR statistic   : {lr_stat:.2f}")
    print(f"  p-value (χ²)   : {p_value:.4e}")
    print()
    if beta_hat > 0 and p_value < 0.05:
        print(f"  CONCLUSION: TEAM PERSISTENCE EXISTS ✓")
        print(f"  β={beta_hat:+.4f} > 0, p={p_value:.2e}")
        print(f"  Each additional shared coauthor multiplies")
        print(f"  transition probability by {np.exp(beta_hat):.2f}×")
    else:
        print(f"  CONCLUSION: No team persistence detected")

    return beta_hat, p_value, lr_stat


def evaluate_with_beta(
    test_trajectories,
    train_trajectories,
    posts,
    by_author,
    eps = 1e-300,
):
    """
    Full pipeline: learn β on train, evaluate on test.

    This is a genuine generalization test:
      β estimated from training trajectories
      evaluated on held-out test trajectories

    The model:
      P(v_curr | v_prev, e_prev) 
        ∝ Σ_{e ∋ v_curr} exp(β × |e_prev ∩ e|) × S[v_prev, e]

    vs Null:
      P(v_curr | v_prev) = Σ_{e ∋ v_curr} S[v_prev, e] × B[e, v_curr]
      (β = 0 → exp(0 × c) = 1 for all papers → uniform weighting)
    """

    # ── Learn β from training ──────────────────────────────────
    print("Learning β from training trajectories...")
    beta_hat, p_val, lr = learn_beta_team_persistence(
        train_trajectories, by_author, posts
    )

    # ── Evaluate on test ───────────────────────────────────────
    null_lls  = []
    model_lls = []

    for traj_data in tqdm(test_trajectories, desc="Evaluating β model"):
        traj   = traj_data['traj']
        groups = traj_data['groups']
        times  = traj_data['times']
        L      = len(traj)
        if L < 3:
            continue

        traj_null_ll  = 0.0
        traj_model_ll = 0.0
        valid         = True

        for step in range(len(groups) - 1):
            v_prev = traj[step + 1]
            v_curr = traj[step + 2] if step+2 < len(traj) else None
            t_curr = times[step + 1]
            e_prev = groups[step]   # ACTUAL previous hyperedge identity

            if v_curr is None:
                break

            papers_vprev = [(t, i) for t, i in by_author.get(v_prev, [])
                            if t <= t_curr]
            if not papers_vprev:
                valid = False; break

            s_w = 1.0 / len(papers_vprev)

            # ── NULL: β=0 ─────────────────────────────────────
            p_null = 0.0
            for _, post_idx in papers_vprev:
                _, paper = posts[post_idx]
                if v_curr in paper:
                    p_null += s_w / len(paper)

            if p_null < eps:
                valid = False; break

            # ── MODEL: β=β_hat ────────────────────────────────
            # w[e] = exp(β × |e_prev ∩ e|) × S[v_prev, e]
            # P(v_curr) = Σ_{e ∋ v_curr} w[e] / Σ_{all e} w[e]

            numerator   = 0.0
            denominator = 0.0

            for _, post_idx in papers_vprev:
                _, paper = posts[post_idx]
                c_j = len(set(e_prev) & set(paper))  # actual overlap
                w_j = np.exp(beta_hat * c_j) * s_w

                denominator += w_j
                if v_curr in paper:
                    numerator += w_j / len(paper)

            p_model = numerator / denominator if denominator > eps \
                      else p_null

            traj_null_ll  += np.log(max(p_null,  eps))
            traj_model_ll += np.log(max(p_model, eps))

        if valid and len(groups) > 1:
            n = len(groups) - 1
            null_lls.append(traj_null_ll  / n)
            model_lls.append(traj_model_ll / n)

    null_lls  = np.array(null_lls)
    model_lls = np.array(model_lls)
    deltas    = model_lls - null_lls

    from scipy.stats import wilcoxon
    stat, p = wilcoxon(deltas)

    print(f"\n{'='*60}")
    print(f"  β MODEL vs NULL (test set)")
    print(f"{'='*60}")
    print(f"  β_hat          : {beta_hat:+.4f}")
    print(f"  Null (per step): {null_lls.mean():.4f}")
    print(f"  Model(per step): {model_lls.mean():.4f}")
    print(f"  Delta          : {deltas.mean():+.4f}")
    print(f"  Win rate       : {(deltas>0).mean():.1%}")
    print(f"  Wilcoxon p     : {p:.4e}")

    if deltas.mean() > 0 and p < 0.05:
        print(f"\n  CONCLUSION: GROUP INFLUENCE CONFIRMED ✓")
        print(f"  Team persistence generalizes to held-out data.")
        print(f"  Each shared coauthor × {np.exp(beta_hat):.2f} more likely")
    else:
        print(f"\n  CONCLUSION: No significant group influence")

    return beta_hat, deltas, null_lls, model_lls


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

def _compute_null_ll(traj_data, P_null, by_author, posts, eps):
    """Compute per-step null log-likelihood for one trajectory."""
    traj  = traj_data['traj']
    times = traj_data['times']
    L     = len(traj)
    if L < 3:
        return np.nan

    ll = 0.0

    # Step 0→1: same as HMM
    v_0, v_1, t_1 = traj[0], traj[1], times[1]
    papers_v0 = [(t, i) for t, i in by_author.get(v_0, []) if t <= t_1]
    if not papers_v0:
        return np.nan

    s_w = 1.0 / len(papers_v0)
    p   = sum(s_w / len(posts[i][1])
              for _, i in papers_v0 if v_1 in posts[i][1])
    if p < eps:
        return np.nan
    ll += np.log(p)

    for step in range(2, L):
        v_prev = traj[step-1]
        v_curr = traj[step]
        t_curr = times[step]

        p_null = P_null.get(v_prev, {}).get(v_curr, None)
        if p_null is None:
            papers = [(t, i) for t, i in by_author.get(v_prev, [])
                      if t <= t_curr]
            if not papers:
                return np.nan
            count = sum(1 for _, i in papers if v_curr in posts[i][1])
            p_null = count / len(papers) if papers else eps

        if p_null < eps:
            return np.nan
        ll += np.log(p_null)

    return ll / (L - 1)









def diagnose_beta_result(trajectories, posts, by_author):
    """
    Full diagnostic to understand why β = -0.39.
    """

    # ── 1. Overlap distribution ────────────────────────────────
    c_counts = defaultdict(int)
    total    = 0

    for traj_data in trajectories:
        traj   = traj_data['traj']
        groups = traj_data['groups']
        times  = traj_data['times']

        for step in range(len(groups) - 1):
            e_prev = frozenset(groups[step])
            e_curr = frozenset(groups[step + 1])
            c = len(e_prev & e_curr)
            c_counts[c] += 1
            total += 1

    print("=== Overlap distribution c = |e_prev ∩ e_curr| ===")
    for c in sorted(c_counts):
        label = ('impossible'             if c == 0 else
                 'walker only (trivial)'  if c == 1 else
                 'REAL TEAM OVERLAP'      if c > 1 else '')
        print(f"  c={c}: {c_counts[c]/total:.3f} "
              f"({c_counts[c]} steps)  [{label}]")

    frac_trivial = c_counts[1] / total
    frac_signal  = sum(v for k,v in c_counts.items() if k > 1) / total
    print(f"\n  Trivial (c=1) : {frac_trivial:.3f}")
    print(f"  Signal  (c>1) : {frac_signal:.3f}")

    # ── 2. β by trajectory length ──────────────────────────────
    print("\n=== Delta by trajectory characteristics ===")

    deltas_by_c = defaultdict(list)
    for traj_data in trajectories:
        traj   = traj_data['traj']
        groups = traj_data['groups']
        times  = traj_data['times']

        traj_c_vals = []
        for step in range(len(groups)-1):
            c = len(frozenset(groups[step]) & frozenset(groups[step+1]))
            traj_c_vals.append(c)

        mean_c = np.mean(traj_c_vals) if traj_c_vals else 0
        bucket = 'c=1 always' if max(traj_c_vals, default=0) <= 1 \
                 else 'c>1 exists'
        deltas_by_c[bucket].append(mean_c)

    for bucket, vals in deltas_by_c.items():
        print(f"  {bucket}: {len(vals)} trajectories, "
              f"mean c = {np.mean(vals):.2f}")

    # ── 3. What does β<0 actually mean here? ──────────────────
    print("\n=== Interpretation ===")
    if frac_trivial > 0.90:
        print("""
  c=1 dominates (>90% of transitions).
  The walker is ALWAYS the only shared member
  between consecutive papers.

  β operates on c ∈ {1} almost always.
  exp(β × 1) = constant → β has no effect.
  The -0.39 estimate is noise from the 10%
  of transitions where c > 1.

  This means: YOUR TRAJECTORY DEFINITION
  does not produce team persistence signal.

  The walk: Alice → Bob (from paper {Alice,Bob,Carol})
            Bob's next paper: {Bob, Dave, Eve}
            c = 1 (only Bob shared)

  Consecutive papers of the SAME AUTHOR rarely
  share other coauthors → c=1 always.

  Fix: look at c>1 transitions separately.
        """)
    elif frac_signal > 0.20:
        print(f"""
  {frac_signal:.1%} of transitions have c>1.
  β = -0.39 means: TEAM AVOIDANCE.
  Authors tend to publish with NEW collaborators
  after a team paper, not the same team again.

  This is a real finding: in DBLP, researchers
  diversify their collaborators sequentially.
  The hypergraph is not irrelevant — it shows
  the OPPOSITE of team persistence.

  Test: split by c value to see clearly:
        """)

    # ── 4. Log-likelihood split by c ──────────────────────────
    print("\n=== LL gain by overlap value c ===")
    print("  (positive = β model wins for steps with this c)")

    ll_by_c = defaultdict(list)

    for traj_data in trajectories:
        traj   = traj_data['traj']
        groups = traj_data['groups']
        times  = traj_data['times']

        for step in range(len(groups) - 1):
            v_prev = traj[step + 1]
            v_curr = traj[step + 2] if step+2 < len(traj) else None
            t_curr = times[step + 1]
            e_prev = frozenset(groups[step])

            if v_curr is None:
                continue

            papers_vprev = [(t, i) for t, i in by_author.get(v_prev, [])
                            if t <= t_curr]
            if not papers_vprev:
                continue

            s_w = 1.0 / len(papers_vprev)
            beta = -0.3969   # use your estimated beta

            p_null  = 0.0
            num_b   = 0.0
            den_b   = 0.0
            c_actual = None

            for _, post_idx in papers_vprev:
                _, paper = posts[post_idx]
                c_j = len(e_prev & set(paper))
                w_j = np.exp(beta * c_j) * s_w
                den_b += w_j
                if v_curr in paper:
                    p_null  += s_w / len(paper)
                    num_b   += w_j / len(paper)
                    c_actual = c_j   # overlap of ACTUAL next paper

            if p_null > 0 and den_b > 0 and c_actual is not None:
                p_beta = num_b / den_b
                delta  = np.log(p_beta) - np.log(p_null)
                ll_by_c[c_actual].append(delta)

    for c in sorted(ll_by_c):
        vals  = ll_by_c[c]
        label = 'trivial' if c == 1 else 'SIGNAL'
        print(f"  c={c} ({label}): n={len(vals):>5}, "
              f"mean delta={np.mean(vals):+.4f}, "
              f"win rate={np.mean([v>0 for v in vals]):.1%}")

    print("""
=== WHAT TO DO NEXT ===
  If c=1 dominates:
    → Change walk definition so consecutive papers
      share coauthors (e.g. focal author stays in walk)
    → OR accept: DBLP sequential papers don't have
      team persistence at the hop level

  If c>1 exists and β<0:
    → Real finding: team AVOIDANCE in DBLP
    → Authors diversify after team papers
    → Still a hypergraph signal, just negative

  If c>1 exists and β=0 (not significant):
    → Genuine null result for DBLP
    → Move to NDC-substances
    """)