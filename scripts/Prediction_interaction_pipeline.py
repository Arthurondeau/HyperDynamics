# Full implementation of the corrected and complete EDVW-based random walk prediction pipeline
# Includes strict connectivity-preserving Em sampling and Ef validity checks

import random
import numpy as np
import torch
import xgi
import pandas as pd
from tqdm import tqdm
import traceback

from src.utils.utils import (
    generate_connected_Em_Eo_split_from_H_old,
    generate_connected_Em_Eo_split_from_H,
    random_walk_P_from_hyperedges,

    compute_hyperedge_lrw_scores,
    compute_hyperedge_scores_steps,
    compute_EDVW_Hyper_P,
    compute_clique_P,
    compute_R_W_EDVW,
    compute_R_W_EDVW_clique,
    steps_score_walk_matrix,
    evaluate_scores_per_step_dict,
    aggregate_supra_results_over_trials,
    amw_scores_from_paths,
    within_edge_coverage_before_exit_steps,
    coverage_allnodes_before_K_steps,
    simulate_random_walks_markov,
    count_zeros_per_K,
    edge_key,
    
)
from src.utils.NMC_utils import (simulate_random_walks_hyperwalk, simulate_random_walks_EDVW_hypergraph, step_distributions_from_paths,score_steps_matrixes_NMC_RW)
from src.utils.MC_utils import (
    compute_stationary_distribution,
    is_row_stochastic,
    
)
from src.utils.sampling_utils import (guess_neighbors_partition,mean_correct_ratio_from_Ems)
from collections import defaultdict
import os
import matplotlib.pyplot as plt
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
import multiprocessing as mp
from omegaconf import OmegaConf
import scipy.sparse as sp
from omegaconf import ListConfig


def generate_connected_Em_Eo_split_old(hyperedges, num_trials=10, ratio=0.1, seed=42):
    """
    Carefully split hyperedges into Em and Eo such that Eo remains fully connected after each Em extraction.
    Provides verbose progress reporting.
    """
    random.seed(seed)
    np.random.seed(seed)
    all_splits = []

    for trial_index in range(num_trials):
        print(f"Generating split {trial_index + 1}/{num_trials}...")
        shuffled = hyperedges.copy()
        random.shuffle(shuffled)

        Eo = shuffled.copy()
        Em = []
        attempted = 0

        for hedge in tqdm(shuffled, desc=f"[Trial {trial_index + 1}] Extracting Em"):
            attempted += 1
            Eo_candidate = Eo.copy()
            Eo_candidate.remove(hedge)
            H_tmp = xgi.Hypergraph()
            H_tmp.add_edges_from(Eo_candidate)
            components = list(xgi.connected_components(H_tmp))

            if len(components) == 1:
                Em.append(hedge)
                Eo.remove(hedge)

            if len(Em) >= int(len(hyperedges) * ratio):
                break

        print(f"Split {trial_index + 1}: selected {len(Em)} Em out of {attempted} attempts. Eo has {len(Eo)} hyperedges remaining.")
        all_splits.append((Eo, Em))

    return all_splits

# Full implementation of the corrected and complete EDVW-based random walk prediction pipeline
# Includes strict connectivity-preserving Em sampling and Ef validity checks

import random
import numpy as np
import torch
import xgi
import pandas as pd
from tqdm import tqdm
from sklearn.metrics import roc_auc_score, f1_score
from src.utils.utils import (
    score_walk_matrix,
    compute_hyperedge_scores,
    compute_AUC_U_test,
    random_walk_P,
    compute_pairwise_hyperedge_scores,
)


def generate_connected_Em_Eo_split(hyperedges, num_trials=10, ratio=0.1, seed=42):
    """
    Efficiently split hyperedges into Em and Eo such that Eo is initially connected, and then filter Em
    to ensure that all its nodes are at least weakly connected to Eo.
    """
    random.seed(seed)
    np.random.seed(seed)
    all_splits = []

    for trial_index in range(num_trials):
        print(f"Generating split {trial_index + 1}/{num_trials}...")
        shuffled = hyperedges.copy()
        random.shuffle(shuffled)

        cutoff = int(len(hyperedges) * ratio)
        Em_candidate = shuffled[:cutoff]
        Eo = shuffled[cutoff:]

        H_Eo = xgi.Hypergraph()
        H_Eo.add_edges_from(Eo)
        components = list(xgi.connected_components(H_Eo))
        print('components', components)
        if len(components) != 1:
            print(f"Warning: Eo is not fully connected (found {len(components)} components). Skipping trial.")
            continue

        largest_cc = max(components, key=len)
        connected_nodes = set(largest_cc)

        Em = [e for e in Em_candidate if any(node in connected_nodes for node in e)]
        # Count number of nodes in Eo
        Eo_nodes = len(set(node for hedge in Eo for node in hedge))
        E_nodes = len(set(node for hedge in hyperedges for node in hedge))

        print('number of nodes in Eo',Eo_nodes)
        print('number of nodes original', E_nodes)
        print(f"Split {trial_index + 1}: {len(Em)} Em edges remain after connectivity filtering. Eo has {len(Eo)} hyperedges.")
        all_splits.append((Eo, Em))

    return all_splits


import random
import numpy as np
import xgi
from typing import List, Tuple

def generate_kfold_connected_Em_Eo_splits(H: xgi.Hypergraph, k=10, seed=42) -> Tuple[List[Tuple[List[List[int]], List[List[int]]]], List[int]]:
    """
    Perform k-fold cross-validation splitting of hyperedges from the hypergraph H.
    Ensures Eo is fully connected in terms of node coverage (no isolated nodes).

    Args:
        H (xgi.Hypergraph): Original hypergraph
        k (int): Number of folds
        seed (int): Random seed

    Returns:
        all_splits (list of tuples): List of (Eo_edges, Em_edges) where each edge list contains node sets
        last_isolated_nodes (list): List of nodes that were isolated in the last valid split (for logging)
    """
    random.seed(seed)
    np.random.seed(seed)

    edge_ids = list(H.edges)
    random.shuffle(edge_ids)

    # Partition edge_ids into k folds
    fold_size = len(edge_ids) // k
    folds = [edge_ids[i * fold_size: (i + 1) * fold_size] for i in range(k - 1)]
    folds.append(edge_ids[(k - 1) * fold_size:])  # Add remaining edges to last fold

    all_splits = []
    for i in range(k):
        Em_ids = set(folds[i])
        Eo_ids = set(e for j, fold in enumerate(folds) if j != i for e in fold)

        H_Eo = H.copy()
        H_Eo.remove_edges_from(Em_ids)

        isolated_nodes = list(H_Eo.nodes.isolates())
        print(f"Fold {i + 1}: isolated nodes in Eo: {len(isolated_nodes)}")

        Em = [H.edges.members(e) for e in Em_ids]
        Eo = [H.edges.members(e) for e in Eo_ids]

        # Remove Em edges that contain isolated nodes
        Em = [e for e in Em if not any(node in isolated_nodes for node in e)]

        all_splits.append((Eo, Em))

    return all_splits, isolated_nodes



def generate_negative_samples_old(Em, V, original_set, isolated_nodes, alpha=0.5, lam=1):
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



def generate_alpha_negative_samples(Em, Vpool, E, alpha=0.5, lam=1,seed=42):
    """
    Generate Ef such that each fake hyperedge:
    - replaces (1 - alpha) fraction of nodes from each Em edge
    - does not include any isolated node
    - is not already in the original set
    """
    random.seed(seed)  # Set the seed for reproducibility
    Ef = []
    V_pool = list(set(Vpool))
    existing = {frozenset(e) for e in E}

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


def generate_negative_samples_k_replace(Em, Vpool, E, k_nodes=1, lam=1, seed=42):
    """
    Generate Ef such that each fake hyperedge:
    - replaces exactly k_nodes from each Em edge
    - if k_nodes > size of edge, replace all nodes
    - does not include any isolated node
    - is not already in the original set

    Parameters:
    -----------
    Em : list of lists
        List of true/missing hyperedges
    Vpool : iterable
        List or set of all available node IDs
    E : list of lists
        Original set of real edges (for exclusion)
    k_nodes : int
        Number of nodes to replace in each Em edge
    lam : int
        Number of fake edges to generate per Em edge

    Returns:
    --------
    Ef : list of lists
        Generated fake hyperedges
    """
    random.seed(seed)  # Set the seed for reproducibility

    Ef = []
    V_pool = list(set(Vpool))
    existing = {frozenset(e) for e in E}

    for e in Em:
        size = len(e)
        
        # If more nodes to replace than available, replace them all
        if k_nodes >= size:
            num_replace = size
            num_preserve = 0
        else:
            num_replace = k_nodes
            num_preserve = size - k_nodes

        count = 0
        while count < lam:
            preserved = random.sample(e, num_preserve) if num_preserve > 0 else []
            replaced = random.sample([v for v in V_pool if v not in preserved], num_replace)
            fake_edge = preserved + replaced
            
            if frozenset(fake_edge) not in existing:
                Ef.append(fake_edge)
                existing.add(frozenset(fake_edge))
                count += 1

    print(f"Generated {len(Ef)} fake hyperedges (Ef) from {len(Em)} Em.")
    return Ef

import bisect

def generate_degree_negative_samples(Em, Vpool, E, degrees, lam=1, max_attempts=10,seed=42):
    """
    Generate Ef such that each fake hyperedge:
    - has the same size and approximate degree distribution as the corresponding Em edge
    - avoids duplicates and existing real edges

    Returns:
    --------
    Ef : list of fake hyperedges
    """
    random.seed(seed)  # Set the seed for reproducibility

    Ef = []
    V_pool = list(set(Vpool))
    existing = {frozenset(e) for e in E}

    # Inverse index: degree -> list of nodes
    degree_to_nodes = defaultdict(list)
    for v in V_pool:
        d = degrees.get(v, 0)
        degree_to_nodes[d].append(v)

    # Sorted list of unique degrees for fast matching
    sorted_degrees = sorted(degree_to_nodes.keys())

    def find_closest_degree(d_target):
        """Binary search to find the closest available degree"""
        pos = bisect.bisect_left(sorted_degrees, d_target)
        if pos == 0:
            return sorted_degrees[0]
        if pos == len(sorted_degrees):
            return sorted_degrees[-1]
        before = sorted_degrees[pos - 1]
        after = sorted_degrees[pos]
        return before if abs(before - d_target) <= abs(after - d_target) else after

    for e in Em:
        edge_degrees = [degrees.get(v, 0) for v in e]
        count = 0
        attempts = 0

        while count < lam and attempts < max_attempts:
            sampled_nodes = set()
            for d in edge_degrees:
                matched_d = find_closest_degree(d)
                candidates = [v for v in degree_to_nodes[matched_d] if v not in sampled_nodes]
                if not candidates:
                    break  # retry whole edge
                sampled_nodes.add(random.choice(candidates))

            if len(sampled_nodes) != len(e):
                attempts += 1
                continue

            fake = tuple(sorted(sampled_nodes))
            if frozenset(fake) not in existing:
                Ef.append(fake)
                existing.add(frozenset(fake))
                count += 1
            else:
                attempts += 1

    print(f"Generated {len(Ef)} degree-matched fake hyperedges (Ef) from {len(Em)} Em.")
    return Ef

def generate_degree_negative_samples_k_replace(Em, Vpool, E, degrees, k_nodes=1, lam=1, max_attempts=10, seed=42):
    """
    Generate Ef such that each fake hyperedge:
    - replaces exactly k_nodes from each Em edge
    - replaced nodes are selected to match degree distribution as closely as possible
    - avoids duplicates and existing real edges

    Parameters:
    -----------
    Em : list of lists
        List of true/missing hyperedges
    Vpool : iterable
        List or set of all available node IDs
    E : list of lists
        Original set of real edges (for exclusion)
    degrees : dict
        Mapping node -> degree
    k_nodes : int
        Number of nodes to replace
    lam : int
        Number of fake edges to generate per Em edge
    max_attempts : int
        Attempts before skipping
    seed : int
        Random seed for reproducibility
    """
    random.seed(seed)

    Ef = []
    V_pool = list(set(Vpool))
    existing = {frozenset(e) for e in E}

    # Map: degree -> nodes
    degree_to_nodes = defaultdict(list)
    for v in V_pool:
        d = degrees.get(v, 0)
        degree_to_nodes[d].append(v)

    sorted_degrees = sorted(degree_to_nodes.keys())

    def find_closest_degree(d_target):
        pos = bisect.bisect_left(sorted_degrees, d_target)
        if pos == 0:
            return sorted_degrees[0]
        if pos == len(sorted_degrees):
            return sorted_degrees[-1]
        before = sorted_degrees[pos - 1]
        after = sorted_degrees[pos]
        return before if abs(before - d_target) <= abs(after - d_target) else after

    for e in Em:
        size = len(e)
        if k_nodes >= size:  # replace all
            preserve_count = 0
            replace_count = size
        else:
            preserve_count = size - k_nodes
            replace_count = k_nodes

        count = 0
        attempts = 0

        while count < lam :
            preserved_nodes = random.sample(e, preserve_count) if preserve_count > 0 else []
            replaced_nodes = []

            # Pick k_nodes replacements matching degree of replaced nodes
            nodes_to_replace = [v for v in e if v not in preserved_nodes]
            for v_old in nodes_to_replace:
                d_old = degrees.get(v_old, 0)
                matched_d = find_closest_degree(d_old)
                candidates = [v for v in degree_to_nodes[matched_d] 
                              if v not in preserved_nodes and v not in replaced_nodes]
                if not candidates:
                    break
                replaced_nodes.append(random.choice(candidates))

            if len(replaced_nodes) != replace_count:
                attempts += 1
                continue

            fake_edge = preserved_nodes + replaced_nodes
            if frozenset(fake_edge) not in existing:
                Ef.append(fake_edge)
                existing.add(frozenset(fake_edge))
                count += 1
            else:
                attempts += 1

    print(f"Generated {len(Ef)} degree-matched k-replace fake hyperedges (Ef) from {len(Em)} Em.")
    return Ef



def single_trial_pred(Eo, Em, edge_role_mapping, cfg, lam=1, K=10, N_walks = 1000, size_range=(2, 5), seed=42):
    import xgi
    from src.utils.utils import (
        compute_hyperedge_scores,
        score_walk_matrix_sparse,
    )
    experiment_type = cfg['experiments']['experiment_type']
    scoring_methods = cfg.experiments[experiment_type]['score_methods']
    similarity_method = cfg['experiments'][experiment_type]['similarity_method']
    
    ##### Sanity checks ##### 
    Heo = xgi.Hypergraph()
    Heo.add_edges_from(Eo)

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
    

    ### Build the edge map and node map #### 
    edge_map = {frozenset(edge): i for i, edge in enumerate(all_edges)}
    node_map = {node: i for i, node in enumerate(Heo.nodes)}


    ### Generate Ef (negative samples) ###
    experiment_type = cfg['experiments']['experiment_type']
    negative_sampling_method = cfg['experiments'][experiment_type]['negative_sampling_method']
    param_negative_sampling = cfg['experiments'][experiment_type][negative_sampling_method]['param']

    if negative_sampling_method is None:
        print(f"No negative sampling method found for experiment type '{experiment_type}'. Skipping trial.")
        return None

    method_map = {
        'degree_method': generate_degree_negative_samples_k_replace,
        'alpha_method': generate_alpha_negative_samples,
        'k_replace_method': generate_negative_samples_k_replace,
    }

    if negative_sampling_method not in method_map:
        raise ValueError(f"Unknown negative sampling method: {negative_sampling_method}")

    Hem = xgi.Hypergraph()
    Hem.add_edges_from(Em)

    
    # Print distribution of size of hyperedges
    def plot_hyperedge_size_histogram(Em, bins='auto'):
        sizes = [len(e) for e in Em]
        plt.figure()
        plt.hist(sizes, bins=bins)
        plt.xlabel("Hyperedge size")
        plt.ylabel("Count")
        plt.title("Distribution of Hyperedge Sizes")
        plt.show()
    plot_hyperedge_size_histogram(Em, bins='auto')

    # Filter Ef and Em by size range
    Em = [e for e in Em if size_range[0] <= len(e) <= size_range[1]]

    print(f"Filtered Em: {len(Em)} edges within size range {size_range}")


     
    ### HYPERWALK ###
    R, W  = compute_R_W_EDVW(Eo, edge_role_mapping, node_map, edge_map, cfg, normalized=False)
    #P_pair = compute_pairwise_transition_matrix(R, W)
    
    vertex_paths_by_start_hyperwalk = defaultdict(list)
    edge_paths_by_start_hyperwalk = defaultdict(list)

    with ProcessPoolExecutor() as executor:
        futures = [
            executor.submit(
                simulate_random_walks_hyperwalk, W, R, node_map,
                K=K, N=1, seed=None,  # different seeds per worker
            )
            for i in range(N_walks)
        ]
        for future in as_completed(futures):
            try:
                paths_vertex, paths_edge = future.result()
            except Exception as e:
                print(f"[WARN] A trial failed: {e}")
                continue

            for k, paths in paths_vertex.items():
                vertex_paths_by_start_hyperwalk[k].extend(paths)
            for k, paths in paths_edge.items():
                edge_paths_by_start_hyperwalk[k].extend(paths)
    
    ### SCORES OF HYPERWALK ###       
    V = len(node_map)
    P_steps_hyper = step_distributions_from_paths(vertex_paths_by_start_hyperwalk, V, K)
    S_steps_hyperwalk = score_steps_matrixes_NMC_RW(P_steps_hyper, method=similarity_method)
    Se_steps_EDVW_hyperwalk = compute_hyperedge_scores_steps(Em, S_steps_hyperwalk, node_map, methods=scoring_methods)
    
    ### GUESS NEIGHBORS FOR HYPERWALK ###


    # --------------------- Example outer loop with progress + storage --------------------- #

    hyperwalk_guesses = {}
    for em in tqdm(Em, desc="Guessing neighbors", unit="edge"):
        key = edge_key(em, ordered=False)  # hashable key (frozenset)
        trials = guess_neighbors(
            em,
            S_steps=S_steps_hyperwalk,
            Vpool=list(node_map.keys()),
            node_map=node_map,
            trial=3,        # e.g., run 3 trials per edge
            alpha=0.5,
            seed=seed,
        )
        # Store list of trials for this edge
        hyperwalk_guesses[key] = trials
    print('Em', Em)
    print('hyperwalk_guesses first', hyperwalk_guesses.get(edge_key(Em[0]), []))
    print('hyperwalk_guesses first', hyperwalk_guesses.get(edge_key(Em[1]), []))

    print('hyperwalk_guesses first', hyperwalk_guesses.get(edge_key(Em[2]), []))
    print('hyperwalk_guesses first', hyperwalk_guesses.get(edge_key(Em[3]), []))


    mean_ratio_hyperwalk = mean_correct_ratio_from_Ems(hyperwalk_guesses, edge_key, Em)
    print('mean_ratio_hyperwalk',mean_ratio_hyperwalk)

    # --------------------------------------------------------------------------------------- #
    ### EDVW HYPERGRAPH WALK ###
    
    P_EDVW_Hyper = compute_EDVW_Hyper_P(R,W)
    P_EDVW_Hyper = sp.csr_matrix(P_EDVW_Hyper)
    # Compute scores for EDVW hypergraph Walk
    S_steps_EDVW_hyper, _ = steps_score_walk_matrix(P_EDVW_Hyper, K=K, method=similarity_method)

    EDVW_hypergraph_guesses = {}
    for em in tqdm(Em, desc="Guessing neighbors", unit="edge"):
        key = edge_key(em, ordered=False)  # hashable key (frozenset)
        trials = guess_neighbors(
            em,
            S_steps=S_steps_EDVW_hyper,
            Vpool=list(node_map.keys()),
            node_map=node_map,
            trial=3,        # e.g., run 3 trials per edge
            alpha=0.5,
            seed=seed,
        )
        # Store list of trials for this edge
        EDVW_hypergraph_guesses[key] = trials

    mean_ratio_EDVW_Hypergraph = mean_correct_ratio_from_Ems(EDVW_hypergraph_guesses, edge_key, Em)
    print('mean_ratio_EDVW_Hypergraph',mean_ratio_EDVW_Hypergraph)

    Se_steps_EDVW_hyper = compute_hyperedge_scores_steps(Em, S_steps_EDVW_hyper, node_map, methods=scoring_methods)
    ### EDVW CLIQUE GRAPH ###
    P_EDVW_clique = compute_clique_P(R,W)
    P_EDVW_clique = sp.csr_matrix(P_EDVW_clique)
    # Compute scores for EDVW hypergraph Walk
    S_steps_EDVW_clique, _ = steps_score_walk_matrix(P_EDVW_clique, K=K, method=similarity_method)
    EDVW_clique_guesses = {}
    for em in tqdm(Em, desc="Guessing neighbors", unit="edge"):
        key = edge_key(em, ordered=False)  # hashable key (frozenset)
        trials = guess_neighbors(
            em,
            S_steps=S_steps_EDVW_clique,
            Vpool=list(node_map.keys()),
            node_map=node_map,
            trial=3,        # e.g., run 3 trials per edge
            alpha=0.5,
            seed=seed,
        )
        # Store list of trials for this edge
        EDVW_clique_guesses[key] = trials

    mean_ratio_EDVW_Clique = mean_correct_ratio_from_Ems(EDVW_clique_guesses, edge_key, Em)
    print('mean_ratio_EDVW_Hypergraph',mean_ratio_EDVW_Clique)
    Se_steps_EDVW_clique = compute_hyperedge_scores_steps(Em, S_steps_EDVW_clique, node_map, methods=scoring_methods)
    
    random_guesses = {}
    for em in tqdm(Em, desc="Guessing neighbors", unit="edge"):
        key = edge_key(em, ordered=False)  # hashable key (frozenset)
        trials = guess_neighbors_random(
            em,
            Vpool=list(node_map.keys()),
            trial=3,        # e.g., run 3 trials per edge
            alpha=0.5,
            seed=seed,
        )
        # Store list of trials for this edge
        random_guesses[key] = trials

    mean_ratio_random = mean_correct_ratio_from_Ems(random_guesses, edge_key, Em)
    print('mean_ratio_random',mean_ratio_random) 


    try:
        supra_results = {}

        for method in scoring_methods:
            supra_results[method] = {
                "hyperwalk": evaluate_scores_per_step_dict(Se_steps_EDVW_hyperwalk, method, Em, cfg, experiment_type, seed=seed),
                "EDVW_hyper": evaluate_scores_per_step_dict(Se_steps_EDVW_hyper, method, Em, cfg, experiment_type, seed=seed),
                "EDVW_clique": evaluate_scores_per_step_dict(Se_steps_EDVW_clique, method, Em, cfg, experiment_type, seed=seed),
            }

    except Exception as e:
        print(f"Error during summary scoring: {e}")
        return None


    return supra_results



def guess_neighbors_old(Em, S_steps, Vpool, node_map, alpha=0.5, seed=42):
    """
    Generate Ef such that each fake hyperedge:
    - replaces (1 - alpha) fraction of nodes from each Em edge
    - does not include any isolated node
    - is not already in the original set
    """
    random.seed(seed)  # Set the seed for reproducibility
    guess_neighbors_all_trials = {}
    result = {}
    V_pool = list(set(Vpool))


    size = len(Em)
    num_missing = int((1 - alpha) * size) # Number of nodes to guess in Em
    num_preserve = size - num_missing # Number of nodes to preserve in Em
    count = 0


    while count < num_preserve: # Number of trials
        preserved = random.sample(Em, num_preserve)
        for v in preserved:
            guess_neighbors = []
            for k in range(1,num_missing):
                score = 0
                for j in V_pool:
                    if v not in preserved:
                        score_j = compute_hyperedge_scores_steps([Em.add(j)], S_steps[k], node_map, methods='js_generalized')
                    if score_j > score:
                        score = score_j
                        next_node = j
                guess_neighbors.append(next_node)
        guess_neighbors_all_trials[preserved].extend(guess_neighbors)

    
    return guess_neighbors_all_trials
    
import random

def guess_neighbors(Em, S_steps, Vpool, node_map, trial, alpha=0.5, seed=42):
    """
    For one missing (true) hyperedge Em (iterable of nodes):
      - Preserve floor(alpha * |Em|) nodes chosen uniformly at random.
      - Greedily guess the remaining nodes using S_steps[min(k, K-1)] at each pick.
      - FINAL score is computed on the LAST step only: S_steps[-1].

    Returns:
      List[dict], one per trial:
        {
          'preserved': tuple,
          'guessed': list,
          'completed': tuple,
          'score': float,            # computed with S_steps[-1] only
          'target_missing': tuple,
          'correct': tuple,
          'correct_count': int,
          'correct_ratio': float
        }
    """
    import random

    rng = random.Random(seed)

    # Normalize inputs
    Em_list = list(Em)               # true edge nodes
    V_pool  = list(set(Vpool))       # candidate pool (deduped)

    m = len(Em_list)
    if m == 0:
        return []

    K = len(S_steps)
    if K == 0:
        raise ValueError("S_steps is empty; need at least one step.")

    num_preserve = max(1, int(alpha * m))
    num_missing  = m - num_preserve
    if num_missing <= 0:
        raise ValueError("alpha is too high; no nodes left to guess.")
    S_last = S_steps[-1]
    trials_out = []

    for _ in range(trial):
        if num_missing <= 0:
            preserved_list = Em_list[:num_preserve]
            final_nodes = tuple(preserved_list)

            scored_final = compute_hyperedge_scores(
                [list(final_nodes)], S_last, node_map, methods=['js_generalized']
            )
            final_score = float(scored_final['js_generalized'][0])

            trials_out.append({
                'preserved': tuple(preserved_list),
                'guessed':   [],
                'completed': final_nodes,
                'score':     final_score,
                'target_missing': tuple(),
                'correct':   tuple(),
                'correct_count': 0,
                'correct_ratio': 1.0
            })
            continue

        # Choose which nodes from Em to preserve
        preserved_list = rng.sample(Em_list, num_preserve)
        target_missing = [x for x in Em_list if x not in preserved_list]

        guessed = []
        used = set(preserved_list)

        # Greedy selection of the remaining nodes
        for k in range(num_missing):
            best_j = None
            best_score = float("-inf")

            S_curr = S_steps[min(k, K - 1)]
            for j in V_pool:
                if j in used:
                    continue

                cand_edge = preserved_list + guessed + [j]
                scored = compute_hyperedge_scores(
                    [cand_edge],
                    S_curr,
                    node_map,
                    methods=['js_generalized']
                )
                score_j = scored['js_generalized'][0]

                if score_j > best_score:
                    best_score = score_j
                    best_j = j

            if best_j is None:
                remaining = [x for x in V_pool if x not in used]
                if not remaining:
                    break
                best_j = remaining[0]

            guessed.append(best_j)
            used.add(best_j)

        final_nodes = tuple(list(preserved_list) + guessed)

        # FINAL score on LAST step only
        scored_final = compute_hyperedge_scores(
            [list(final_nodes)], S_last, node_map, methods=['js_generalized']
        )
        final_score = float(scored_final['js_generalized'][0])

        correct = tuple(g for g in guessed if g in target_missing)
        correct_count = len(correct)
        denom = len(target_missing)
        correct_ratio = (correct_count / denom) if denom > 0 else 1.0

        trials_out.append({
            'preserved': tuple(preserved_list),
            'guessed':   list(guessed),
            'completed': final_nodes,
            'score':     final_score,  # last-step only
            'target_missing': tuple(target_missing),
            'correct':   correct,
            'correct_count': int(correct_count),
            'correct_ratio': float(correct_ratio),
        })

    return trials_out


def guess_neighbors_random(Em, Vpool, trial, alpha=0.5, seed=42):
    """
    Random guessing baseline for edge completion.

    Args
    ----
    Em : iterable
        The true (missing) hyperedge's nodes.
    Vpool : iterable
        Candidate node pool to guess from (can include nodes from Em).
    trial : int
        Number of independent trials to run.
    alpha : float in (0,1]
        Fraction of |Em| to preserve (floor(alpha * |Em|)).
    seed : int
        Random seed for reproducibility.

    Returns
    -------
    List[dict] (one per trial):
        {
          'preserved': tuple,
          'guessed': list,
          'completed': tuple,            # preserved + guessed
          'target_missing': tuple,       # ground-truth nodes to recover
          'correct': tuple,              # guessed ∩ target_missing
          'correct_count': int,
          'correct_ratio': float         # correct_count / len(target_missing)
        }
    """
    rng = random.Random(seed)

    Em_list = list(Em)
    V_pool = list(set(Vpool))  # dedupe

    m = len(Em_list)
    if m == 0:
        return []

    num_preserve = max(1, int(alpha * m))
    num_missing = m - num_preserve

    out = []
    for _ in range(trial):
        if num_missing <= 0:
            preserved = tuple(Em_list[:num_preserve])
            out.append({
                'preserved': preserved,
                'guessed':   [],
                'completed': preserved,
                'target_missing': tuple(),
                'correct':   tuple(),
                'correct_count': 0,
                'correct_ratio': 1.0
            })
            continue

        # Randomly choose which true nodes to preserve
        preserved_list = rng.sample(Em_list, num_preserve)
        preserved_set = set(preserved_list)
        target_missing = [x for x in Em_list if x not in preserved_set]

        # Randomly guess the remaining from the pool, avoiding duplicates
        candidates = [v for v in V_pool if v not in preserved_set]
        k = min(num_missing, len(candidates))
        guessed = rng.sample(candidates, k=k) if k > 0 else []

        completed = tuple(preserved_list + guessed)

        # Evaluate
        correct = tuple(g for g in guessed if g in target_missing)
        correct_count = len(correct)
        denom = len(target_missing)
        correct_ratio = (correct_count / denom) if denom > 0 else 1.0

        out.append({
            'preserved': tuple(preserved_list),
            'guessed':   list(guessed),
            'completed': completed,
            'target_missing': tuple(target_missing),
            'correct':   correct,
            'correct_count': int(correct_count),
            'correct_ratio': float(correct_ratio),
        })

    return out

def run_hyperedge_prediction(H, edge_role_mapping, edge_ID_mapping, cfg,
                                                        k_range=20, k_step=2,
                                                        num_trials=1, lam=1,
                                                        ratio_split=0.1,
                                                        size_bins=[(2, 2), (3, 5), (6, 9), (10, float('inf'))], N_walks=1000, seeds=List):
    import matplotlib.pyplot as plt
    import numpy as np
    from collections import defaultdict
    from concurrent.futures import ProcessPoolExecutor, as_completed

    ### Generate Eo and Em splits for each trial ###
    splits, _ = generate_connected_Em_Eo_split_from_H_old(H, num_trials=num_trials, ratio=ratio_split,seeds=seeds)

    results_by_bin = defaultdict(list)
    all_results = []

    for bin_idx, size_range in enumerate(size_bins):
        label = f"{int(size_range[0])}–{int(size_range[1])}" if size_range[1] != float('inf') else f"{int(size_range[0])}–∞"
        print(f"\n### Size bin: {label}")

        # RESET per-bin trials
        trial_supras = []

        # (Optional but recommended) derive per-bin seeds for determinism
        # from numpy.random import SeedSequence
        # bin_seed = int(SeedSequence(seed).spawn(len(size_bins))[bin_idx].entropy)
        bin_seed = seeds  # keep your seed if you prefer

        with ProcessPoolExecutor() as executor:
            futures = [
                executor.submit(
                    single_trial_pred, Eo, Em,
                    edge_role_mapping, cfg, lam, k_range, N_walks,
                    size_range,           # << pass the bin
                    seed=bin_seed         # << seed per bin/trial if desired
                )
                for Eo, Em in splits
            ]
            for future in as_completed(futures):
                try:
                    result = future.result()
                except Exception as e:
                    print(f"[WARN] A trial failed: {e}")
                    tqdm.write("".join(traceback.format_exc()))
                    continue
                if result is not None:
                    trial_supras.append(result)

        # Aggregate *only the trials of this bin*
        agg = aggregate_supra_results_over_trials(trial_supras)

        negative_samp_method = cfg['experiments'][cfg['experiments']['experiment_type']]['negative_sampling_method']

        for method, models in agg.items():
            for model_name, step_records in models.items():
                for rec in step_records:
                    step_k = rec['step']
                    auc_mean = rec['auc_mean']
                    pre_mean = rec['precision_mean']
                    print('Step:', step_k, 'Method:', method, 'Model:', model_name,
                        'AUC:', auc_mean, 'Precision:', pre_mean)

                    results_by_bin[label].append({
                        'K': step_k,
                        'step': step_k,
                        'method': method,
                        'model': model_name,
                        'auc_mean': auc_mean,
                        'auc_std': rec['auc_std'],
                        'precision_mean': pre_mean,
                        'precision_std': rec['precision_std'],
                    })

                    all_results.append({
                        'experiment_type': cfg['experiments']['experiment_type'],
                        'dataset_name': cfg['networks']['dataset_name'],
                        'negative_sampling_method': negative_samp_method,
                        'params_negative_sampling': cfg['experiments'][cfg['experiments']['experiment_type']][negative_samp_method]['param'],
                        'Number_of_trials': num_trials,
                        'lambda': lam,
                        'k_step': k_step,
                        'k_range': str(k_range),
                        'size_bin': label,
                        'K': step_k,
                        'score_methods': cfg['experiments'][cfg['experiments']['experiment_type']]['score_methods'],
                        'model': model_name,
                        'method': method,
                        'step': step_k,
                        'AUC_mean': auc_mean,
                        'AUC_std': rec['auc_std'],
                        'Precision_mean': pre_mean,
                        'Precision_std': rec['precision_std'],
                    })

    # ---- save CSV ----
    experiment_type = cfg['experiments']['experiment_type']
    output_dir = cfg['experiments'][experiment_type]['output_dir']
    os.makedirs(output_dir, exist_ok=True)

    base_filename = "edge_prediction_summary.csv"
    csv_path = os.path.join(output_dir, base_filename)

    # If file exists, append a suffix number
    if os.path.exists(csv_path):
        counter = 1
        base_name, ext = os.path.splitext(base_filename)
        while True:
            new_filename = f"{base_name}_{counter}{ext}"
            new_csv_path = os.path.join(output_dir, new_filename)
            if not os.path.exists(new_csv_path):
                csv_path = new_csv_path
                break
            counter += 1

    pd.DataFrame(all_results).to_csv(csv_path, index=False)
    print(f"\nSaved detailed results to {csv_path}")

    return results_by_bin



