import random
import numpy as np
from src.utils.utils import (
    random_walk_P,
    generate_connected_Em_Eo_split_from_H,
    generate_connected_Em_Eo_split_from_H_list,
    random_walk_P_from_hyperedges,
    compute_pairwise_transition_matrix,
    random_walk_P_from_hyperedges_old,
    compute_gh_transition_matrix,
    random_walk_P_old,
    random_walk_sanity_check,
    compare_matrices,
    compute_projected_transition_matrix,
    compute_weighted_adjacency_simple,
    compute_clique_P,
    compute_R_W_EDVW,
    compute_R_W_EDVW_clique,
    compute_EDVW_Hyper_P,
    build_pairwise_role_mapping_with_edge_list,
)
from concurrent.futures import ProcessPoolExecutor, as_completed

from src.utils.MC_utils import compute_stationary_distribution, check_detailed_balance, analyze_detailed_balance, analyze_detailed_balance_results_set, check_irreducible, has_self_loop, is_row_stochastic
from scripts.generate_transition_matrix_pipeline import generate_P_steps
from src.utils.NMC_utils import simulate_random_walks_hyperwalk, step_distributions_from_paths, plot_zero_evolution, aggregate_P_steps_no_start_with_progress
from collections import defaultdict
import xgi 
from omegaconf import DictConfig
import scipy.sparse as sp
from collections import Counter
import matplotlib.pyplot as plt
import os

def check_MC_hypergraph_reversibility(H: xgi.hypergraph, edge_role_mapping: dict, edge_ID_mapping: dict, cfg: DictConfig, num_folds: int, seeds = list):
    """
    Check if the hypergraph random walk can be reduced to a random walk on an undirected graph.
    This function generates Em and Eo sets from the hypergraph, check if the random walk on the hypergraph is reversible for each Eo set.

    Args:
        H (xgi.Hypergraph): The hypergraph to check.
        edge_role_mapping (dict): Mapping of hyperedges to their roles.
        edge_ID_mapping (dict): Mapping of hyperedges to their IDs.
        cfg (DictConfig): Configuration object containing parameters.
        alpha_value (float): Parameter for generating negative samples.

    """
    import matplotlib.pyplot as plt
    import numpy as np
    from collections import defaultdict
    from concurrent.futures import ProcessPoolExecutor, as_completed

    experiment_type = cfg.experiments.experiment_type
    splits, _ = generate_connected_Em_Eo_split_from_H_list(H, num_folds=num_folds, ratio=cfg['experiments'][experiment_type]['params']['ratio_split'], seeds=seeds, cfg=cfg)
    
    # Compute the time reversibility check for all splits 
    results_list = []
    with ProcessPoolExecutor() as executor:
        futures = [
            executor.submit(
                single_trial_check, Eo_raw,edge_role_mapping, edge_ID_mapping, cfg, trial)
            for trial, (Eo_raw, Em) in enumerate(splits)
        ]

        for future in as_completed(futures):
            result = future.result()
            if result is None:
                continue
            is_balanced, balance_matrix, max_violation, violations = result
            results_list.append((is_balanced, balance_matrix, max_violation, violations))
    # Analyze the results
    detailed_tol = cfg['experiments'][cfg.experiments.experiment_type]['params']['detailed_balance_tol']
    architecture = cfg['experiments'][cfg.experiments.experiment_type]['architecture']
    analysis = analyze_detailed_balance_results_set(results_list, architecture, tol=detailed_tol, verbose=True,)






def single_trial_check(Eo_raw, edge_role_mapping, edge_ID_mapping, cfg, trial):
    """Check the reversibility of the MC for each trial (set of Eo)

    Args:
        Eo_raw (_type_): Set of observables hyperedges to check for reversibility.
        all_edges (_type_): _description_
        V (_type_): _description_
        edge_role_mapping (_type_): _description_
        edge_ID_mapping (_type_): _description_
        cfg (_type_): _description_
        alpha_value (float, optional): _description_. Defaults to 0.5.
        lam (int, optional): _description_. Defaults to 1.

    Returns:
        _type_: _description_
    """
    experiment_type = cfg['experiments']['experiment_type']        
    ##### Sanity checks ##### 
    Heo = xgi.Hypergraph()
    Heo.add_edges_from(Eo_raw)

    # Check connectivity of Eo
    components = list(xgi.connected_components(Heo))
    if len(components) > 1:
        raise ValueError(
            f"Hypergraph Eo is not connected. Number of components: {len(components)}"
        )
    
    all_edges = [list(Heo.edges.members(e)) for e in Heo.edges]
    duplicates = [item for item, count in Counter(map(frozenset, all_edges)).items() if count > 1]
    if duplicates:
        raise ValueError(
            f"Hypergraph Eo contains duplicate hyperedges: {duplicates}. "
            "This is not allowed."
        )
    #check that non edge is empty
    if any(len(e) == 0 for e in all_edges):
        raise ValueError("Eo_raw contains empty hyperedges. This is not allowed.")
    
    """
    ### Build the edge map and node map #### 
    edge_map = {frozenset(edge): i for i, edge in enumerate(all_edges)}
    node_map = {node: i for i, node in enumerate(Heo.nodes)}
    """
    def stable_key_edge(x):
        # stable sorting across mixed types
        return (len(x), tuple(sorted(map(str, x))))

    edges_sorted = sorted(all_edges, key=stable_key_edge)
    edge_map = {frozenset(edge): i for i, edge in enumerate(edges_sorted)}

    def stable_key_node(x):
        # Sorts consistently across runs and types
        return (type(x).__name__, str(x))

    nodes_sorted = sorted(list(Heo.nodes), key=stable_key_node)
    node_map = {node: i for i, node in enumerate(nodes_sorted)}
    print('node map', node_map,'for trial', trial)
    R, W  = compute_R_W_EDVW(Eo_raw, edge_role_mapping, node_map, edge_map, cfg, normalized=False)

    ### COMPUTE TRANSITION MATRIXES ### 

    # EDVW Hypergraph
    P_hyper_MC = compute_EDVW_Hyper_P(R,W) #(N,N) matrix
    P_hyper_MC = np.expand_dims(P_hyper_MC, axis=0) # (1, N, N)
    # Clique Graph 
    P_clique = compute_clique_P(R,W) #(N,N) matrix
    P_clique = np.expand_dims(P_clique, axis=0) # (1, N, N)


    if cfg['experiments'][experiment_type]['load_matrix'] == True:
        # HyperWalk
        # load previous R, W 
        dir_RW = cfg['experiments'][experiment_type]['non_markov_P_Path']
        R1_path = dir_RW + 'trial_00' + str(trial) + '/R.npy'
        W1_path = dir_RW + 'trial_00' + str(trial) + '/W.npy'
        R1 = np.load(R1_path)
        W1 = np.load(W1_path)

        
        # Check if R1 and W1 equal R and W (ensure consistency of loaded P)
        if not (np.array_equal(R1, R) and np.array_equal(W1, W)):
            # shape of 
            raise ValueError("Loaded matrices (R1, W1) do not match expected (R, W).")
        
        P_steps_hyper = np.load(os.path.join(cfg['experiments'][experiment_type]['non_markov_P_Path'], 'trial_00' + str(trial) + '/' + 'matrix.npy'))
    else:
        P_steps_hyper = generate_P_steps(R=R, W=W, node_map=node_map, cfg=cfg)    

    P_hyper_NMC = P_steps_hyper #(K,N,N) matrix



    ### DEPRECATED PART WHERE THE FUNCTIONS ONLY HANDLE A SINGLE P as A 2D MATRIX 
    
    # Check if the transition matrices from Markovian RW are equal
    result = compare_matrices(P_clique,P_hyper_MC,tol=1e-10) #Handles 2D Matrices
    print(f"Pairwise and Hypergraph transition matrices are equal: {result}")

    # Check if P is a valid probability matrix
    is_prob_matrix, diagnostics = is_probability_matrix(P, tol=cfg['experiments'][experiment_type]['params']['tol'])
    # Check how many zeros are in the matrix
    num_zeros = np.count_nonzero(np.isclose(P, 0, atol=cfg['experiments'][experiment_type]['params']['tol']))
    print(f"Number of zeros in the transition matrix P: {num_zeros}")
    # Check if P is a sparse matrix and convert to dense if needed
    if sp.issparse(P):
        P = P.todense()

    # Ensure it's a NumPy array of floats
    P = np.array(P, dtype=np.float64)

    # Optional: safety checks
    if not np.all(np.isfinite(P)):
        raise ValueError("Transition matrix P contains NaNs or Infs.")
    

    tol = cfg['experiments'][experiment_type]['params']['tol']
    detailed_tol = cfg['experiments'][experiment_type]['params']['detailed_balance_tol']

    # Check if P correspond to a irreducible Markov Chain
    is_irreducible, info = check_irreducible(P)
    if not is_irreducible:
        raise ValueError(
            f"Transition matrix P for trial {trial} is not irreducible. Info: {info}"
        )
    
    # Check if P has self-loops
    self_loop = has_self_loop(P, tol=tol)
    if not self_loop:
        raise ValueError(
            "Transition matrix P does not have self-loops. "
            "This is required for the random walk to be aperiodic."
        )
    if self_loop and is_irreducible:
        print("Transition matrix P is irreducible and aperiodic for trial:", trial,". Stationary distribution exists and it is unique. Proceeding with reversibility check.")

    # Compute Stationary Distribution
    pi, Pn = compute_stationary_distribution(P, tol=tol)

    # Check Reversibility of the Markov Chain
    is_balanced, balance_matrix, max_violation, violations = check_detailed_balance(P, pi, tol=detailed_tol)
    #analysis = analyze_detailed_balance(P, pi, tol=1e-6, verbose=True)


    return is_balanced, balance_matrix, max_violation, violations

#######
#UTILS#
#######


def compute_sampled_auc(R1, R0, n=1000, seed=None):
    """
    Compute sampled AUC by performing n pairwise comparisons between scores from R1 and R0.
    
    R1: list or array of scores for true/missing edges
    R0: list or array of scores for fake/non-existent edges
    n: number of random comparisons
    seed: optional random seed for reproducibility
    """
    if seed is not None:
        np.random.seed(seed)

    R1 = np.array(R1)
    R0 = np.array(R0)

    gt = 0  # R1 > R0
    eq = 0  # R1 == R0

    for _ in range(n):
        s1 = np.random.choice(R1)
        s0 = np.random.choice(R0)
        if s1 > s0:
            gt += 1
        elif s1 == s0:
            eq += 1

    auc = (gt + 0.5 * eq) / n
    return auc


def generate_negative_samples(Em, V, original_set, isolated_nodes, alpha=0.5, lam=1):
    """
    Generate Ef such that each fake hyperedge:
    - replaces (1 - alpha) fraction of nodes from each Em edge
    - does not include any isolated node
    - is not already in the original set
    """
    Ef = []
    V_pool = list(set(V) - set(isolated_nodes))  # Exclude isolated nodes
    existing = {frozenset(e) for e in original_set}

    for e in Em:
        size = len(e)
        num_replace = int((1 - alpha) * size)
        num_preserve = size - num_replace
        count = 0
        while count < lam:
            preserved = random.sample(e, num_preserve)
            replaced = random.sample([v for v in V_pool if v not in preserved], num_replace)
            fake_edge = preserved + replaced
            if frozenset(fake_edge) not in existing:
                Ef.append(fake_edge)
                existing.add(frozenset(fake_edge))
                count += 1

    print(f"Generated {len(Ef)} fake hyperedges (Ef) from {len(Em)} Em.")
    return Ef


def build_pairwise_role_mapping_with_edge_list(all_edges, edge_role_mapping, cfg):
    """
    Builds a pairwise role/weight mapping and edge list.
    For 'senate-bills', computes weights per node in each pair using:
        weight = 1 + sign * ((#Dem - #Rep) / (#Dem + #Rep))
        sign = +1 if node is Democrat, -1 if Republican
        If all same party, assigns weight = 1

    Returns:
        cleaned_role_mapping: dict of pair -> dict of node -> [role or weight]
        cleaned_edge_list: list of (node1, node2)
    """
    pairwise_role_mapping = defaultdict(lambda: defaultdict(set))
    edge_list = set()

    for hyperedge in all_edges:
        he_set = frozenset(hyperedge)
        role_map = edge_role_mapping.get(he_set, {})

        # Filter valid party roles
        party_roles = {
            node: role_map[node][0]
            for node in hyperedge
            if node in role_map and role_map[node][0] in {"Democrat", "Republican"}
        }

        dem_count = sum(1 for p in party_roles.values() if p == "Democrat")
        rep_count = sum(1 for p in party_roles.values() if p == "Republican")
        total = dem_count + rep_count

        if total > 0:
            homogeneous = (dem_count == total or rep_count == total)
            ratio = (dem_count - rep_count) / total if not homogeneous else 0

        for i in range(len(hyperedge)):
            for j in range(i + 1, len(hyperedge)):
                e1 = list(hyperedge)[i]
                e2 = list(hyperedge)[j]
                pair = frozenset([e1, e2])
                edge_list.add(pair)

                if cfg.networks.dataset_name == 'senate-bills':
                    for e in (e1, e2):
                        party = party_roles.get(e)
                        if not party:
                            continue
                        sign = 1 if party == "Democrat" else -1
                        weight = 1 if total == 0 or homogeneous else round(1 + sign * ratio, 4)
                        pairwise_role_mapping[pair][e].add(weight)
                else:
                    if e1 in role_map:
                        pairwise_role_mapping[pair][e1].update(role_map[e1])
                    if e2 in role_map:
                        pairwise_role_mapping[pair][e2].update(role_map[e2])

    # Final cleanup
    cleaned_role_mapping = {
        pair: {entity: sorted(list(roles)) for entity, roles in role_dict.items()}
        for pair, role_dict in pairwise_role_mapping.items()
    }

    cleaned_edge_list = [tuple(sorted(pair)) for pair in edge_list]


    return cleaned_role_mapping, cleaned_edge_list






def is_probability_matrix(P, tol=1e-12):
    """
    Check if a matrix is a valid transition probability matrix.

    Args:
        P (np.ndarray): Matrix to check (n x n)
        tol (float): Numerical tolerance for sum-to-1 check

    Returns:
        bool: True if P is a valid probability matrix, False otherwise
        dict: Detailed diagnostics
    """
    P = np.array(P, dtype=float)  # ensure float type

    # Condition 1: Non-negativity
    non_neg = np.all(P >= -tol)  # allow tiny negative values due to floating point errors

    # Condition 2: Rows sum to 1
    row_sums = P.sum(axis=1)
    rows_sum_to_1 = np.all(np.abs(row_sums - 1.0) <= tol)

    diagnostics = {
        "shape": P.shape,
        "non_negative": non_neg,
        "rows_sum_to_1": rows_sum_to_1,
        "min_value": P.min(),
        "max_value": P.max(),
        "max_row_sum_error": np.max(np.abs(row_sums - 1.0))
    }

    return non_neg and rows_sum_to_1, diagnostics