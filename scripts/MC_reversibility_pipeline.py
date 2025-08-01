import random
import numpy as np
from src.utils.utils import (
    random_walk_P,
)
from src.utils.MC_utils import compute_stationary_distribution, check_detailed_balance, analyze_detailed_balance, analyze_detailed_balance_results_set, check_irreducible, has_self_loop
from collections import defaultdict
import xgi 
from omegaconf import DictConfig
import scipy.sparse as sp


def check_MC_hypergraph_reversibility(H: xgi.hypergraph, edge_role_mapping: dict, edge_ID_mapping: dict, cfg: DictConfig, num_trials: int = 10):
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

    splits, _ = generate_connected_Em_Eo_split_from_H(H, num_trials=num_trials, ratio=0.1)
    
    # Compute the time reversibility check for all splits 
    results_list = []
    with ProcessPoolExecutor() as executor:
        futures = [
            executor.submit(
                single_trial_check, Eo_raw,edge_role_mapping, edge_ID_mapping, cfg)
            for Eo_raw, Em in splits
        ]

        for future in as_completed(futures):
            result = future.result()
            if result is None:
                continue
            is_balanced, balance_matrix, max_violation, violations = result
            results_list.append((is_balanced, balance_matrix, max_violation, violations))
    # Analyze the results
    analysis = analyze_detailed_balance_results_set(results_list, tol=1e-6, verbose=True)




def generate_connected_Em_Eo_split_from_H(H: xgi.Hypergraph, num_trials=10, ratio=0.2, seed=42):
    """
    Generate Em and Eo sets from a hypergraph by removing a portion of hyperedges to form Em,
    and retaining the rest in Eo, ensuring Eo is fully connected.

    Args:
        H (xgi.Hypergraph): Original hypergraph
        num_trials (int): Number of valid splits to return
        ratio (float): Proportion of hyperedges to remove for Em
        seed (int): Random seed for reproducibility

    Returns:
        all_splits (list of tuples): List of (Eo_edges, Em_edges) where each edge list contains node sets
    """
    random.seed(seed)
    np.random.seed(seed)

    edge_ids = list(H.edges)
    all_splits = []
    print('num trials', num_trials)
    while len(all_splits) < num_trials:

        # Sample Em edges by ID
        num_to_remove = int(len(edge_ids) * ratio)
        Em_ids = set(random.sample(edge_ids, num_to_remove))

        # Create Eo as a copy of H and remove Em
        H_Eo = H.copy()
        H_Eo.remove_edges_from(Em_ids)

        Em = [H.edges.members(e) for e in Em_ids]
        Eo = [H.edges.members(e) for e in H_Eo.edges]
        # Check if Eo has isolated nodes : 
        isolated_nodes = H_Eo.nodes.isolates()
        print(f"Trial: {len(all_splits) + 1}, isolated nodes in Eo: {len(isolated_nodes)}")

        #Check that Eo has the same number of nodes as original hypergraph
        Eo_nodes = len(set(node for hedge in Eo for node in hedge))
        # Remove Em edges containing isolated nodes
        Em = [e for e in Em if not any(node in isolated_nodes for node in e)]
        all_splits.append((Eo, Em))


    return all_splits, isolated_nodes



def single_trial_check(Eo_raw, edge_role_mapping, edge_ID_mapping, cfg):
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
    import xgi

    # Check that the subset Eo_raw is connected
    
    Heo = xgi.Hypergraph()
    Heo.add_edges_from(Eo_raw)

    # Print number of components of the hypergraph
    components = list(xgi.connected_components(Heo))
    if len(components) > 1:
        raise ValueError(
            f"Hypergraph Eo is not connected. Number of components: {len(components)}"
        )
    
    ## Compute the Random Walk
    node_map = {node: i for i, node in enumerate(Heo.nodes)}

    # EDVW Hypergraph
    P = random_walk_P_from_hyperedges(Eo_raw, edge_role_mapping, node_map, edge_ID_mapping, cfg)

    # Check if P is a sparse matrix and convert to dense if needed
    if sp.issparse(P):
        P = P.todense()

    # Ensure it's a NumPy array of floats
    P = np.array(P, dtype=np.float64)

    # Optional: safety checks
    if not np.all(np.isfinite(P)):
        raise ValueError("Transition matrix P contains NaNs or Infs.")
    
    stochastic = is_row_stochastic(P)
    if not stochastic:
        raise ValueError("Transition matrix P is not row-stochastic. Each row must sum to 1.")
    
    """
    P = np.array([
        [0.6, 0.3, 0.1],
        [0.5, 0.4, 0.1],
        [0.25, 0.15, 0.6]
    ])
    """
    # Check if P correspond to a irreducible Markov Chain
    is_irreducible, info = check_irreducible(P)
    if not is_irreducible:
        raise ValueError(
            f"Transition matrix P is not irreducible. Info: {info}"
        )
    
    # Check if P has self-loops
    self_loop = has_self_loop(P, tol=1e-10)
    if not self_loop:
        raise ValueError(
            "Transition matrix P does not have self-loops. "
            "This is required for the random walk to be aperiodic."
        )
    if self_loop and is_irreducible:
        print("Transition matrix P is irreducible and aperiodic. Stationary distribution exists and it is unique. Proceeding with reversibility check.")

    # Compute Stationary Distribution
    pi, Pn = compute_stationary_distribution(P, tol=1e-10)

    # Check Reversibility of the Markov Chain
    is_balanced, balance_matrix, max_violation, violations = check_detailed_balance(P, pi, tol=1e-6)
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

def random_walk_P_from_hyperedges(hyperedges, edge_role_mapping, node_map, edge_ID_mapping, cfg):
    m = len(hyperedges)
    n = len(node_map)


    R = np.zeros([m, n])
    W = np.zeros([n, m])

    if cfg.networks.dataset_name in ['senate-bills', 'senate-committees']:
        for i, hyperedge in enumerate(hyperedges):
            roles = edge_role_mapping.get(frozenset(hyperedge), {})

            # Classify nodes by party
            party_map = {
                node: roles[node][0]
                for node in hyperedge
                if node in roles and roles[node][0] in {'Democrat', 'Republican'}
            }

            dem_count = sum(1 for p in party_map.values() if p == 'Democrat')
            rep_count = sum(1 for p in party_map.values() if p == 'Republican')
            total = dem_count + rep_count

            # Compute weights
            if dem_count == total or rep_count == total:
                # Homogeneous party: assign weight 1 to all known-party nodes
                for node in party_map:
                    idx = node_map.get(node)
                    R[i, idx] = 1
                    if cfg.networks.EDVW_params.W_type == 'random_uniform':
                        W[idx,i] = np.random.uniform(0, 1)
                    elif cfg.networks.EDVW_params.W_type == 'uniform':
                        W[idx,i] = 1       
            else:
                # Mixed-party: apply signed relative ratio
                ratio = (dem_count - rep_count) / total
                for node, party in party_map.items():
                    idx = node_map.get(node)
                    sign = +1 if party == 'Democrat' else -1
                    R[i, idx] = 1 + sign * ratio
                    if cfg.networks.EDVW_params.W_type == 'random_uniform':
                        W[idx,i] = np.random.uniform(0, 1)
                    elif cfg.networks.EDVW_params.W_type == 'uniform':
                        W[idx,i] = 1
    else:
        for i, hyperedge in enumerate(hyperedges):
            for entity in hyperedge:
                if entity not in node_map:
                    continue
                direction = edge_role_mapping[frozenset(hyperedge)].get(entity)
                idx = node_map[entity]
                if direction == ['From', 'To']:
                    R[i, idx] = 1.5 # 1.5
                elif direction == ['From']:
                    R[i, idx] = 2 # 2 
                elif direction == ['To']:
                    R[i, idx] = 1 # 1 
                if cfg.networks.EDVW_params.W_type == 'random_uniform':
                    W[idx,i] = np.random.uniform(0, 1)
                elif cfg.networks.EDVW_params.W_type == 'uniform':
                    W[idx,i] = 1
    
    P = random_walk_P(R, W)

    return P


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


def is_row_stochastic(P, tol=1e-10):
    P = np.array(P)
    
    # Check that all entries are non-negative
    non_negative = np.all(P >= 0)
    
    # Check that each row sums to 1 within a tolerance
    row_sums = np.sum(P, axis=1)
    rows_sum_to_one = np.all(np.abs(row_sums - 1) < tol)
    
    return non_negative and rows_sum_to_one