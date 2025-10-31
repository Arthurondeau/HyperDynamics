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
    aggregate_supra_results_per_fold,
    amw_scores_from_paths,
    within_edge_coverage_before_exit_steps,
    coverage_allnodes_before_K_steps,
    simulate_random_walks_markov,
    count_zeros_per_K,
    edge_key,
    
)
from src.utils.NMC_utils import (simulate_random_walks_hyperwalk, simulate_random_walks_EDVW_hypergraph, step_distributions_from_paths,score_steps_matrixes_NMC_RW, aggregate_P_steps_no_start_with_progress)
from src.utils.MC_utils import (
    compute_stationary_distribution,
    is_row_stochastic,
    
)
from src.utils.sampling_utils import (guess_neighbors_partition,mean_correct_ratio_from_Ems, correct_ratios_from_Ems, all_correct_ratios_from_Ems)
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



def single_trial_pred(Eo, Em, edge_role_mapping, cfg, K=10, size_range=(2, 5), seed=42, trial=0):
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

    
    # Filter Ef and Em by size range
    Em = [e for e in Em if size_range[0] <= len(e) <= size_range[1]]

    print(f"Filtered Em: {len(Em)} edges within size range {size_range}")

    ### Parameters Edge Prediction ### 
    trial_guess = cfg['experiments'][experiment_type]['params']['guess_trials']
    alpha = cfg['experiments'][experiment_type]['params']['alpha']
    n_passes = cfg['experiments'][experiment_type]['params']['n_passes']
    guess_trials_seeds = cfg['experiments'][experiment_type]['params']['guess_trials_seeds']
    print("Computing Scores for Hyperwalk")
    
    
    ### HYPERWALK ###
    V = len(node_map)

    R, W  = compute_R_W_EDVW(Eo, edge_role_mapping, node_map, edge_map, cfg, normalized=False)
    # load previous R, W 
    dir_RW = cfg['experiments'][experiment_type]['non_markov_P_Path']
    R1_path = dir_RW + 'trial_00' + str(trial) + '/R.npy'
    W1_path = dir_RW + 'trial_00' + str(trial) + '/W.npy'
    R1 = np.load(R1_path)
    W1 = np.load(W1_path)

    
    # Check if R1 and W1 equal R and W (ensure consistency of loaded P)
    if not (np.array_equal(R1, R) and np.array_equal(W1, W)):
        raise ValueError("Loaded matrices (R1, W1) do not match expected (R, W).")
    
    # Load P_steps_hyper
    P_steps_hyper = np.load(os.path.join(cfg['experiments'][experiment_type]['non_markov_P_Path'], 'trial_00' + str(trial) + '/' + 'matrix.npy'))
    print('P_steps_hyper shape', P_steps_hyper.shape)
    ### SCORES OF HYPERWALK ###       
    S_steps_hyperwalk = score_steps_matrixes_NMC_RW(P_steps_hyper, method=similarity_method,K_range=K)

    print("Guessing neighbors for Hyperwalk")
    ### GUESS NEIGHBORS FOR HYPERWALK ###


    # --------------------- Example outer loop with progress + storage --------------------- #

    hyperwalk_guesses = {}
    for em in tqdm(Em, desc="Guessing neighbors", unit="edge"):
        key = edge_key(em, ordered=False)  # hashable key (frozenset)
        trials, duplicates_count = guess_neighbors_refine_all_trials(
            em,
            S_steps=S_steps_hyperwalk,
            Vpool=list(node_map.keys()),
            node_map=node_map,
            trial=trial_guess,        # e.g., run 3 trials per edge
            alpha=alpha,
            n_passes=n_passes,
            seed=guess_trials_seeds,
        )
        # Store list of trials for this edge
        hyperwalk_guesses[key] = trials
    # --------------------------------------------------------------------------------------- #
    # Compute mean correct ratio for hyperwalk guesses
    hyperwalk_global_summary = ratios_correct_over_theoretical(hyperwalk_guesses, Eo)
    print('HYPERWALK SUMMARY', hyperwalk_global_summary)

    trials_results_hyperwalk = per_trial_correct_from_Ems(hyperwalk_guesses, edge_key, Em)
    
    print('trials_results_hyperwalk',trials_results_hyperwalk)
    
    # --------------------------------------------------------------------------------------- #
    ### EDVW HYPERGRAPH WALK ###
    print("Computing Scores for EDVW hypergraph Walk")
    P_EDVW_Hyper = compute_EDVW_Hyper_P(R,W)
    P_EDVW_Hyper = sp.csr_matrix(P_EDVW_Hyper)
    # Compute scores for EDVW hypergraph Walk
    S_steps_EDVW_hyper, _ = steps_score_walk_matrix(P_EDVW_Hyper, K=K, method=similarity_method)
    print("Guessing neighbors for EDVW hypergraph Walk")
    EDVW_hypergraph_guesses = {}
    for em in tqdm(Em, desc="Guessing neighbors", unit="edge"):
        key = edge_key(em, ordered=False)  # hashable key (frozenset)
        trials, duplicates_count = guess_neighbors_refine_all_trials(
            em,
            S_steps=S_steps_EDVW_hyper,
            Vpool=list(node_map.keys()),
            node_map=node_map,
            trial=trial_guess,        # e.g., run 3 trials per edge
            alpha=alpha,
            n_passes=n_passes,
            seed=guess_trials_seeds,
        )
        # Store list of trials for this edge
        EDVW_hypergraph_guesses[key] = trials

    EDVW_hypergraph_global_summary = ratios_correct_over_theoretical(EDVW_hypergraph_guesses, Eo)
    print('EDVW HYPERGRAPH SUMMARY', EDVW_hypergraph_global_summary)

    trials_results_edvw_hypergraph = per_trial_correct_from_Ems(EDVW_hypergraph_guesses, edge_key, Em)
    
    print('trials_results_edvw_hypergraph',trials_results_edvw_hypergraph)

    ### EDVW CLIQUE GRAPH ###
    P_EDVW_clique = compute_clique_P(R,W)
    P_EDVW_clique = sp.csr_matrix(P_EDVW_clique)
    # Compute scores for EDVW hypergraph Walk
    S_steps_EDVW_clique, _ = steps_score_walk_matrix(P_EDVW_clique, K=K, method=similarity_method)
    EDVW_clique_guesses = {}
    for em in tqdm(Em, desc="Guessing neighbors", unit="edge"):
        key = edge_key(em, ordered=False)  # hashable key (frozenset)
        trials, duplicates_count = guess_neighbors_refine_all_trials(
            em,
            S_steps=S_steps_EDVW_clique,
            Vpool=list(node_map.keys()),
            node_map=node_map,
            trial=trial_guess,        # e.g., run 3 trials per edge
            alpha=alpha,
            n_passes=n_passes,
            seed=guess_trials_seeds,
        )
        # Store list of trials for this edge
        EDVW_clique_guesses[key] = trials


    EDVW_clique_global_summary = ratios_correct_over_theoretical(EDVW_clique_guesses, Eo)
    print('EDVW CLIQUE SUMMARY', EDVW_clique_global_summary)
    trials_results_edvw_clique = per_trial_correct_from_Ems(EDVW_clique_guesses, edge_key, Em)
    
    print('trials_results_edvw_clique',trials_results_edvw_clique)
    
    print("Computing scores for Random Guesser")
    random_guesses = {}
    for em in tqdm(Em, desc="Guessing neighbors", unit="edge"):
        key = edge_key(em, ordered=False)

        # Option A: keep duplicate count, but store only trials
        trials_out, _dupes = guess_neighbors_random(
            em,
            Vpool=list(node_map.keys()),
            trial=trial_guess,
            alpha=alpha,
            seed=guess_trials_seeds,
            report_duplicates=True,   # default; explicit for clarity
        )
        random_guesses[key] = trials_out
    random_global_summary = ratios_correct_over_theoretical(random_guesses, Eo)

    trials_results_random = per_trial_correct_from_Ems(random_guesses, edge_key, Em)
    print('mean_ratrials_results_randomtio_random',trials_results_random) 
    

    try:
        supra_results = {}

        for method in scoring_methods:
            supra_results[method] = {
                "hyperwalk": hyperwalk_global_summary,
                "EDVW_hyper": EDVW_hypergraph_global_summary,
                "EDVW_clique": EDVW_clique_global_summary,
                "random": random_global_summary,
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

from collections import Counter
def guess_neighbors_refine_all_trials(
    Em,
    S_steps,
    Vpool,
    node_map,
    trial,
    alpha=0.5,
    seed=42,
    n_passes=5,
    pivot_strategy="cycle",   # "cycle" or "first"
    early_stop=True,
    patience=1,
    report_trace=True,
    dedupe_by="set"           # "set" (order-independent) or "ordered"
):
    """
    Iterative refinement with deduplication:
    - After building a completed guess (post-refinement), we only add it once
      per unique (preserved, guessed) pair, according to `dedupe_by`.
    - Returns (trials_out, num_duplicates_skipped).
    """
    import random
    rng = random.Random(seed)

    def greedy_fill(preserved, must_keep, need, S_steps, V_pool, node_map):
        K = len(S_steps)
        chosen = list(must_keep)
        used = set(preserved) | set(must_keep)
        for t in range(need):
            best_j, best_score = None, float("-inf")
            S_curr = S_steps[min(t, K - 1)]
            for j in V_pool:
                if j in used:
                    continue
                cand_edge = preserved + chosen + [j]
                scored = compute_hyperedge_scores([cand_edge], S_curr, node_map, methods=['js_generalized'])
                s = float(scored['js_generalized'][0])
                if s > best_score:
                    best_score, best_j = s, j
            if best_j is None:
                break
            chosen.append(best_j)
            used.add(best_j)
        return chosen

    def score_edge(nodes_tuple, S_last, node_map):
        scored_final = compute_hyperedge_scores([list(nodes_tuple)], S_last, node_map, methods=['js_generalized'])
        return float(scored_final['js_generalized'][0])

    # Normalize
    Em_list = list(Em)
    V_pool  = sorted(set(Vpool))  # stable tie-breaking

    m = len(Em_list)
    if m == 0:
        return [], 0

    K = len(S_steps)
    if K == 0:
        raise ValueError("S_steps is empty; need at least one step.")

    num_preserve = max(1, int(alpha * m))
    num_missing  = m - num_preserve
    if num_missing <= 0:
        raise ValueError("alpha is too high; no nodes left to guess.")

    S_last = S_steps[-1]
    trials_out = []

    # For deduplication
    seen = set()
    num_duplicates_skipped = 0

    for trial_idx in range(trial):
        # preserved subset
        
        preserved_list = rng.sample(Em_list, num_preserve)
        target_missing = [x for x in Em_list if x not in preserved_list]
        # initial greedy
        guessed = greedy_fill(
            preserved=preserved_list,
            must_keep=[],
            need=num_missing,
            S_steps=S_steps,
            V_pool=V_pool,
            node_map=node_map
        )
        completed = tuple(list(preserved_list) + guessed)
        best_score = score_edge(completed, S_last, node_map)

        trace = []
        if report_trace:
            trace.append({'pass': 0, 'pivot': None, 'completed': completed, 'score': best_score})

        # refinement
        no_improve_passes = 0
        if pivot_strategy not in ("cycle", "first"):
            raise ValueError("pivot_strategy must be 'cycle' or 'first'.")

        for p in range(1, n_passes + 1):
            if not guessed:
                break
            pivot = guessed[(p - 1) % len(guessed)] if pivot_strategy == "cycle" else guessed[0]
            must_keep = [pivot]
            need = max(0, num_missing - len(must_keep))

            new_guessed = greedy_fill(
                preserved=preserved_list,
                must_keep=must_keep,
                need=need,
                S_steps=S_steps,
                V_pool=V_pool,
                node_map=node_map
            )
            new_completed = tuple(list(preserved_list) + new_guessed)
            new_score = score_edge(new_completed, S_last, node_map)

            improved = new_score > best_score
            if improved:
                guessed = list(new_guessed)
                completed = new_completed
                best_score = new_score
                no_improve_passes = 0
            else:
                no_improve_passes += 1

            if report_trace:
                trace.append({
                    'pass': p, 'pivot': pivot, 'completed': new_completed,
                    'score': new_score, 'accepted': bool(improved)
                })

            if early_stop and no_improve_passes >= patience:
                break

        # correctness
        correct = tuple(g for g in guessed if g in target_missing)
        correct_count = len(correct)
        denom = len(target_missing)
        correct_ratio = (correct_count / denom) if denom > 0 else 1.0

        # ---- Deduplication key
        if dedupe_by == "set":
            key = (frozenset(preserved_list), frozenset(guessed))
        elif dedupe_by == "ordered":
            key = (tuple(preserved_list), tuple(guessed))
        else:
            raise ValueError("dedupe_by must be 'set' or 'ordered'.")

        if key in seen:
            num_duplicates_skipped += 1
            continue
        seen.add(key)

        trials_out.append({
            'trial_number': trial_idx,
            'preserved': tuple(preserved_list),
            'guessed':   list(guessed),
            'completed': completed,
            'score':     best_score,  # last-step score
            'target_missing': tuple(target_missing),
            'correct':   correct,
            'correct_count': int(correct_count),
            'correct_ratio': float(correct_ratio),
            **({'trace': trace} if report_trace else {})
        })

    return trials_out, num_duplicates_skipped


def per_trial_correct_from_Ems(hyperwalk_guesses, edge_key, Em):
    """
    For the given set of edges Em, compute — for EACH trial — the number of
    correctly guessed nodes over the total missing nodes (summed across the
    provided edges), without agglomerating all trials together.

    Parameters
    ----------
    hyperwalk_guesses : dict
        Mapping: edge_key -> list[dict] where each dict is a trial like:
        {
          'trial_number': int,
          'target_missing': tuple,
          'correct_count': int,
          'correct_ratio': float,
          ...
        }
    edge_key : callable
        Function that takes an edge (iterable) and ordered=False and returns
        the key used in hyperwalk_guesses.
    Em : list
        List of edges (iterables) to evaluate.

    Returns
    -------
    list of dict
        One dict per trial_number (sorted by trial_number):
        [
          {
            'trial_number': int,
            'total_correct': int,
            'total_missing': int,
            'ratio': float,                # total_correct / total_missing (0 if denom=0)
            'edges_contributed': int       # how many edges had a trial with this number
          },
          ...
        ]
    """
    # Accumulate per-trial totals across all provided edges
    per_trial_correct = defaultdict(int)
    per_trial_missing = defaultdict(int)
    per_trial_edges   = defaultdict(int)  # counts edges that contributed this trial_number

    for e in Em:
        key = edge_key(e, ordered=False)
        guesses = hyperwalk_guesses.get(key, [])
        # Mark which trial_numbers appeared for this edge to count edges_contributed once per edge
        seen_trial_nums_for_edge = set()

        for g in guesses:
            tn = g.get('trial_number')
            if tn is None:
                # Fallback: if absent, skip or infer; here we skip to avoid mixing
                continue

            correct_count   = int(g.get('correct_count', 0))
            target_missing  = g.get('target_missing', ())
            denom           = len(target_missing)

            per_trial_correct[tn] += correct_count
            per_trial_missing[tn] += denom

            if tn not in seen_trial_nums_for_edge:
                per_trial_edges[tn] += 1
                seen_trial_nums_for_edge.add(tn)

    # Build a sorted list of results
    trial_numbers = sorted(set(per_trial_correct.keys()) | set(per_trial_missing.keys()))
    out = []
    for tn in trial_numbers:
        total_corr = per_trial_correct[tn]
        total_miss = per_trial_missing[tn]
        ratio = (total_corr / total_miss) if total_miss > 0 else 0.0
        out.append({
            'trial_number': tn,
            'total_correct': total_corr,
            'total_missing': total_miss,
            'ratio': float(ratio),
            'edges_contributed': per_trial_edges[tn],
        })

    return out

def guess_neighbors(Em, S_steps, Vpool, node_map, trial, alpha=0.5, seed=42, report_duplicates=True):
    """
    As before, but also tracks how many times the same preserved set occurred across trials.
    If report_duplicates=True, returns (trials_out, num_preserved_duplicates).
    Otherwise returns trials_out (backward-compatible).
    """
    import random
    rng = random.Random(seed)

    # Normalize inputs
    Em_list = list(Em)                 # true edge nodes
    V_pool  = sorted(set(Vpool))       # deterministic order for tie-breaking

    m = len(Em_list)
    if m == 0:
        return [] if not report_duplicates else ([], 0)

    K = len(S_steps)
    if K == 0:
        raise ValueError("S_steps is empty; need at least one step.")

    num_preserve = max(1, int(alpha * m))
    num_missing  = m - num_preserve
    if num_missing <= 0:
        raise ValueError("alpha is too high; no nodes left to guess.")

    S_last = S_steps[-1]
    trials_out = []
    preserved_counter = Counter()

    for _ in range(trial):
        # Choose which nodes from Em to preserve
        preserved_list = rng.sample(Em_list, num_preserve)
        # Count duplicates using a canonical (order-independent) key
        preserved_key = tuple(sorted(preserved_list))
        preserved_counter[preserved_key] += 1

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
                scored = compute_hyperedge_scores([cand_edge], S_curr, node_map, methods=['js_generalized'])
                score_j = float(scored['js_generalized'][0])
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
        scored_final = compute_hyperedge_scores([list(final_nodes)], S_last, node_map, methods=['js_generalized'])
        final_score = float(scored_final['js_generalized'][0])

        correct = tuple(g for g in guessed if g in target_missing)
        correct_count = len(correct)
        denom = len(target_missing)
        correct_ratio = (correct_count / denom) if denom > 0 else 1.0

        trials_out.append({
            'preserved': tuple(preserved_list),      # keep original (order as sampled)
            'guessed':   list(guessed),
            'completed': final_nodes,
            'score':     final_score,                # last-step only
            'target_missing': tuple(target_missing),
            'correct':   correct,
            'correct_count': int(correct_count),
            'correct_ratio': float(correct_ratio),
        })

    # Number of duplicate occurrences = sum over (count - 1) for preserved sets seen >1 time
    num_preserved_duplicates = sum(c - 1 for c in preserved_counter.values() if c > 1)

    if report_duplicates:
        return trials_out, num_preserved_duplicates
    return trials_out

def guess_neighbors_random(Em, Vpool, trial, alpha=0.5, seed=42, report_duplicates=True):
    """
    As before, but also tracks how many times the same preserved set occurred across trials.
    If report_duplicates=True, returns (trials_out, num_preserved_duplicates).
    Otherwise returns trials_out (backward-compatible).
    """
    import random
    rng = random.Random(seed)

    # Normalize inputs
    Em_list = list(Em)                 # true edge nodes
    V_pool  = sorted(set(Vpool))       # deterministic order for tie-breaking

    m = len(Em_list)
    if m == 0:
        return [] if not report_duplicates else ([], 0)



    num_preserve = max(1, int(alpha * m))
    num_missing  = m - num_preserve
    if num_missing <= 0:
        raise ValueError("alpha is too high; no nodes left to guess.")

    trials_out = []
    preserved_counter = Counter()

    for _ in range(trial):
        # Choose which nodes from Em to preserve
        preserved_list = rng.sample(Em_list, num_preserve)
        # Count duplicates using a canonical (order-independent) key
        preserved_key = tuple(sorted(preserved_list))
        preserved_counter[preserved_key] += 1

        target_missing = [x for x in Em_list if x not in preserved_list]
        guessed = []
        used = set(preserved_list)

        # Greedy selection of the remaining nodes
        for k in range(num_missing):
            # Pick a random node from the pool, avoiding duplicates
            best_j = random.choice([j for j in V_pool if j not in used])

            if best_j is None:
                remaining = [x for x in V_pool if x not in used]
                if not remaining:
                    break
                best_j = remaining[0]

            guessed.append(best_j)
            used.add(best_j)

        final_nodes = tuple(list(preserved_list) + guessed)

        correct = tuple(g for g in guessed if g in target_missing)
        correct_count = len(correct)
        denom = len(target_missing)
        correct_ratio = (correct_count / denom) if denom > 0 else 1.0

        trials_out.append({
            'preserved': tuple(preserved_list),      # keep original (order as sampled)
            'guessed':   list(guessed),
            'completed': final_nodes,
            'score':     None,                # no score for random
            'target_missing': tuple(target_missing),
            'correct':   correct,
            'correct_count': int(correct_count),
            'correct_ratio': float(correct_ratio),
        })

    # Number of duplicate occurrences = sum over (count - 1) for preserved sets seen >1 time
    num_preserved_duplicates = sum(c - 1 for c in preserved_counter.values() if c > 1)

    if report_duplicates:
        return trials_out, num_preserved_duplicates
    return trials_out



def run_hyperedge_prediction(H, edge_role_mapping, edge_ID_mapping, cfg,
                                                        k_range=20, k_step=2,
                                                        num_trials=1,
                                                        ratio_split=0.1,
                                                        size_bins=[(2, 2), (3, 5), (6, 9), (10, float('inf'))], seeds=List):
    import matplotlib.pyplot as plt
    import numpy as np
    from collections import defaultdict
    from concurrent.futures import ProcessPoolExecutor, as_completed

    ### Generate Eo and Em splits for each trial ###
    splits, _ = generate_connected_Em_Eo_split_from_H_old(H, num_trials=num_trials, ratio=ratio_split,seeds=seeds,cfg=cfg)

    results_by_bin = defaultdict(list)
    all_results = []


    if size_bins is None or len(size_bins) == 0:
        all_sizes_edges = [len(H.edges.members(e)) for e in H.edges]
        size_bins = [(size,size) for size in np.unique(all_sizes_edges).tolist()]

    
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
                    edge_role_mapping, cfg, k_range,
                    size_range,           # << pass the bin
                    seed=bin_seed,         # << seed per bin/trial if desired
                    trial=trial
                )
                for trial, (Eo, Em) in enumerate(splits)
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
        print('trial_supras',trial_supras)
        agg = aggregate_supra_results_per_fold(trial_supras)  # typo? ensure it's trial_supras
        print('agg',agg)
        negative_samp_method = cfg['experiments'][cfg['experiments']['experiment_type']]['negative_sampling_method']



        for fold_idx, methods in agg.items():
            for method, models in methods.items():
                for model_name, rec in models.items():
                    flat = _flatten_entry(rec)

                    # results_by_bin (compact)
                    results_by_bin[label].append({
                        'K': -1,
                        'method': method,
                        'model': model_name,
                        'fold': fold_idx,
                        'level': 'per_fold',
                        **flat,
                    })

                    # all_results (detailed with metadata)
                    all_results.append({
                        'experiment_type': cfg['experiments']['experiment_type'],
                        'dataset_name': cfg['networks']['dataset_name'],
                        'negative_sampling_method': negative_samp_method,
                        'params_negative_sampling': cfg['experiments'][cfg['experiments']['experiment_type']][negative_samp_method]['param'],
                        'Number_of_folds': num_trials,
                        'Number_of_trials_per_guess': cfg['experiments'][cfg['experiments']['experiment_type']]['params']['guess_trials'],
                        'n_passes': cfg['experiments'][cfg['experiments']['experiment_type']]['params']['n_passes'],
                        'k_step': k_step,
                        'k_range': str(k_range),
                        'size_bin': label,
                        'K': -1,
                        'split_seeds': seeds,
                        'split_ratio': ratio_split,
                        'score_methods': cfg['experiments'][cfg['experiments']['experiment_type']]['score_methods'],
                        'model': model_name,
                        'method': method,
                        'fold': fold_idx,
                        'level': 'per_fold',
                        **flat,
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


from itertools import combinations
from itertools import combinations as it_combinations

from math import comb
from statistics import median
from typing import Dict, Any, Iterable, Tuple
from math import comb




def ratios_correct_over_theoretical(
    hyperwalk_guesses,
    Eo,
    max_exact_combinations=10_000,  # K: per-trial cap of existing alternatives to count
):
    """
    Aggregate correctness and split results into:
      - novel: trials where (P ∪ C) is NOT a subset of any eo in Eo
      - seen:  trials where (P ∪ C) IS a subset of at least one eo in Eo
        For seen trials, count up to K alternative edges that ACTUALLY EXIST in Eo
        and have the form P ∪ others with |others|=|C|, excluding the self edge.
        Among those alternatives, split into:
          - with_overlap: (others ∩ C) ≠ ∅
          - no_overlap : (others ∩ C) = ∅
    """
    # Normalize Eo into convenient structures
    Eo_sets = [set(e) for e in Eo]
    print('Eo_sets',Eo_sets)
    # Global accumulators
    overall_correct = 0
    overall_theomax = 0
    overall_trials  = 0

    buckets = {
        'novel':        {'correct': 0, 'theomax': 0, 'n': 0},
        'seen':         {'correct': 0, 'theomax': 0, 'n': 0},
        'seen_unique':  {'correct': 0, 'theomax': 0, 'n': 0},
        'seen_crowded': {
            'correct': 0, 'theomax': 0, 'n': 0,
            # existing (≤ K) alternative statistics
            'alt_sum_sampled_K': 0,
            'alt_sum_nooverlap_K': 0,
            'alt_sum_overlap_K': 0,
            'n_crowded_sampled_K': 0,
        },
    }

    for trials in hyperwalk_guesses.values():
        for tr in trials:
            P = set(tr.get('preserved', ()))
            C = set(tr.get('correct', ()))
            T = set(tr.get('target_missing', ()))

            combined = P | C
            k = len(C)

            theo = len(T)
            corr = len(C)

            # Update overall tallies
            overall_correct += corr
            overall_theomax += theo
            overall_trials  += 1

            # Seen vs novel — by (P ∪ C) ⊆ eo
            is_seen = any(combined.issubset(eo) for eo in Eo_sets)

            if is_seen:
                # Always contribute to 'seen'
                buckets['seen']['correct'] += corr
                buckets['seen']['theomax'] += theo
                buckets['seen']['n']       += 1

                # If k == 0, there can be no alternatives beyond itself
                if k == 0:
                    buckets['seen_unique']['correct'] += corr
                    buckets['seen_unique']['theomax'] += theo
                    buckets['seen_unique']['n']       += 1
                    continue

                # EXISTING alternatives in Eo:
                # any edge e ∈ Eo such that P ⊆ e and |e| == |P| + k,
                # excluding the self edge (if present).
                target_size = len(P) + k
                combined_fs = frozenset(combined)

                alt_total_K = 0
                alt_nooverlap_K = 0
                alt_overlap_K = 0

                for e in Eo_sets:
                    if alt_total_K >= max_exact_combinations:
                        break
                    if len(e) != target_size:
                        continue
                    if not P.issubset(e):
                        continue
                    if frozenset(e) == combined_fs:
                        continue  # exclude the self edge

                    # 'others' are exactly the k nodes beyond P in that edge
                    others = e - P  # size k by construction

                    # Categorize by overlap against guessed C (P is inherent)
                    if others & C:
                        alt_overlap_K += 1
                    else:
                        alt_nooverlap_K += 1

                    alt_total_K += 1

                if alt_total_K > 0:
                    sc = buckets['seen_crowded']
                    sc['correct']  += corr
                    sc['theomax']  += theo
                    sc['n']        += 1

                    sc['alt_sum_sampled_K']   += alt_total_K
                    sc['alt_sum_nooverlap_K'] += alt_nooverlap_K
                    sc['alt_sum_overlap_K']   += alt_overlap_K
                    sc['n_crowded_sampled_K'] += 1
                else:
                    su = buckets['seen_unique']
                    su['correct']   += corr
                    su['theomax']   += theo
                    su['n']         += 1

            else:
                print('combined novel',combined)

                # Novel bucket
                nv = buckets['novel']
                nv['correct'] += corr
                nv['theomax'] += theo
                nv['n']       += 1

    # --------------------------
    # Consistency checks
    # --------------------------
    # seen ≡ seen_unique + seen_crowded (for counts, theomax, n)
    seen_corr_check = buckets['seen_unique']['correct'] + buckets['seen_crowded']['correct']
    seen_theo_check = buckets['seen_unique']['theomax'] + buckets['seen_crowded']['theomax']
    seen_n_check    = buckets['seen_unique']['n']       + buckets['seen_crowded']['n']
    if (seen_corr_check != buckets['seen']['correct'] or
        seen_theo_check != buckets['seen']['theomax'] or
        seen_n_check    != buckets['seen']['n']):
        raise ValueError(
            "[consistency] seen != seen_unique + seen_crowded:\n"
            f"  seen.correct={buckets['seen']['correct']} vs {seen_corr_check}\n"
            f"  seen.theomax={buckets['seen']['theomax']} vs {seen_theo_check}\n"
            f"  seen.n={buckets['seen']['n']} vs {seen_n_check}"
        )

    # overall ≡ seen + novel (for counts, theomax, n)
    tot_corr_check = buckets['seen']['correct'] + buckets['novel']['correct']
    tot_theo_check = buckets['seen']['theomax'] + buckets['novel']['theomax']
    tot_n_check    = buckets['seen']['n']       + buckets['novel']['n']
    if (overall_correct != tot_corr_check or
        overall_theomax != tot_theo_check or
        overall_trials  != tot_n_check):
        raise ValueError(
            "[consistency] overall != seen + novel:\n"
            f"  overall.correct={overall_correct} vs {tot_corr_check}\n"
            f"  overall.theomax={overall_theomax} vs {tot_theo_check}\n"
            f"  overall.n_trials={overall_trials} vs {tot_n_check}"
        )

    # --------------------------
    # Pack result
    # --------------------------
    def pack(correct, theo, n, extra=None):
        out = {
            'correct': int(correct),
            'theoretical_max': int(theo),
            'ratio': (correct / theo) if theo else 0.0,
            'n_trials': int(n),
        }
        if extra: out.update(extra)
        return out

    sc = buckets['seen_crowded']
    crowded_extra = {
        'avg_alternatives_sampled_K':
            (sc['alt_sum_sampled_K'] / sc['n']) if sc['n'] > 0 else 0.0,
        'sum_alternatives_sampled_K': int(sc['alt_sum_sampled_K']),

        'avg_alt_nooverlap_K':
            (sc['alt_sum_nooverlap_K'] / sc['n']) if sc['n'] > 0 else 0.0,
        'sum_alt_nooverlap_K': int(sc['alt_sum_nooverlap_K']),

        'avg_alt_overlap_K':
            (sc['alt_sum_overlap_K'] / sc['n']) if sc['n'] > 0 else 0.0,
        'sum_alt_overlap_K': int(sc['alt_sum_overlap_K']),

        'n_crowded_sampled_K': int(sc['n_crowded_sampled_K']),
    }

    return {
        'overall': pack(overall_correct, overall_theomax, overall_trials),
        'by_seen': {
            'novel': pack(buckets['novel']['correct'], buckets['novel']['theomax'], buckets['novel']['n']),
            'seen':  pack(buckets['seen']['correct'],  buckets['seen']['theomax'],  buckets['seen']['n']),
            'seen_unique':  pack(buckets['seen_unique']['correct'], buckets['seen_unique']['theomax'], buckets['seen_unique']['n']),
            'seen_crowded': pack(sc['correct'], sc['theomax'], sc['n'], extra=crowded_extra),
        }
    }

def ratios_correct_over_theoretical_old(
    hyperwalk_guesses,
    Eo,
    max_exact_combinations=10_000,  # K: per-trial cap of unique alternatives to collect
):
    """
    Alternative counting with per-trial cap K (no full enumeration).
    For each trial (P=preserved, C=correct, k=|C|):

      - seen:        (P ∪ C) ⊆ some Eo edge?
      - alternatives: for every eo with P ⊆ eo, form A_eo = { P ∪ combo | combo ⊂ (eo\P), |combo|=k }
                      iterate across pools and collect up to K DISTINCT alternatives (deduplicated).
                      exclude the exact trial set (P ∪ C).

      - Among the collected alternatives, record:
          * alt_no_overlap_K: count with (combo ∩ C) = ∅
          * alt_with_overlap_K: count with (combo ∩ C) ≠ ∅
        (Overlap is measured **against C** only; overlap with P is inherent.)

      - crowded iff seen and (#collected alternatives) > 0

    Returns
    -------
    dict with the usual overall/by_seen structure plus, in 'seen_crowded':
      - avg_alternatives_sampled_K, sum_alternatives_sampled_K
      - avg_alt_nooverlap_K,      sum_alt_nooverlap_K
      - avg_alt_overlap_K,        sum_alt_overlap_K
      - n_crowded_sampled_K
    """
    Eo_sets = [set(e) for e in Eo]

    # Global accumulators
    overall_correct = 0
    overall_theomax = 0
    overall_trials  = 0

    buckets = {
        'novel':        {'correct': 0, 'theomax': 0, 'n': 0},
        'seen':         {'correct': 0, 'theomax': 0, 'n': 0},
        'seen_unique':  {'correct': 0, 'theomax': 0, 'n': 0},
        'seen_crowded': {
            'correct': 0, 'theomax': 0, 'n': 0,
            # sampled (≤ K) alternative statistics
            'alt_sum_sampled_K': 0,
            'alt_sum_nooverlap_K': 0,
            'alt_sum_overlap_K': 0,
            'n_crowded_sampled_K': 0,
        },
    }

    for trials in hyperwalk_guesses.values():
        for tr in trials:
            P = set(tr.get('preserved', ()))
            C = set(tr.get('correct', ()))
            T = set(tr.get('target_missing', ()))
            combined = P | C
            k = len(C)

            theo = len(T)
            corr = len(C)

            # Seen vs novel
            is_seen = any(combined.issubset(eo) for eo in Eo_sets)

            # Sample up to K distinct alternatives only for seen & k>0
            alt_total_K = 0
            alt_nooverlap_K = 0
            alt_overlap_K = 0

            if is_seen and k > 0:
                candidate_eos = [eo for eo in Eo_sets if P.issubset(eo)]
                pools = [eo - P for eo in candidate_eos]

                collected = set()                  # distinct alternatives (frozensets)
                combined_fs = frozenset(combined)  # to skip the self set

                # Deterministic order for reproducibility
                pools_sorted = [tuple(sorted(pool)) for pool in pools]

                # Iterate until we gather K distinct alternatives (excluding the self)
                for pool_tuple in pools_sorted:
                    if alt_total_K >= max_exact_combinations:
                        break
                    n = len(pool_tuple)
                    if n < k:
                        continue

                    for combo in it_combinations(pool_tuple, k):
                        if alt_total_K >= max_exact_combinations:
                            break
                        alt_fs = frozenset(P.union(combo))
                        if alt_fs == combined_fs:
                            continue  # exclude the trial itself
                        if alt_fs in collected:
                            continue  # de-duplicate across pools

                        # categorize overlap w.r.t. guessed nodes C (ignore P)
                        combo_set = set(combo)
                        has_overlap = bool(combo_set & C)

                        collected.add(alt_fs)
                        alt_total_K += 1
                        if has_overlap:
                            alt_overlap_K += 1
                        else:
                            alt_nooverlap_K += 1

                        if alt_total_K >= max_exact_combinations:
                            break

            # Update overall
            overall_correct += corr
            overall_theomax += theo
            overall_trials  += 1

            # Buckets
            if is_seen:
                buckets['seen']['correct']   += corr
                buckets['seen']['theomax']   += theo
                buckets['seen']['n']         += 1

                if alt_total_K > 0:
                    sc = buckets['seen_crowded']
                    sc['correct']  += corr
                    sc['theomax']  += theo
                    sc['n']        += 1

                    sc['alt_sum_sampled_K']   += alt_total_K
                    sc['alt_sum_nooverlap_K'] += alt_nooverlap_K
                    sc['alt_sum_overlap_K']   += alt_overlap_K
                    sc['n_crowded_sampled_K'] += 1
                else:
                    if k > 0:  # exclude cases with no correct guess
                        buckets['seen_unique']['correct'] += corr
                        buckets['seen_unique']['theomax'] += theo
                        buckets['seen_unique']['n']       += 1
            else:
                buckets['novel']['correct'] += corr
                buckets['novel']['theomax'] += theo
                buckets['novel']['n']       += 1

    def pack(correct, theo, n, extra=None):
        out = {
            'correct': int(correct),
            'theoretical_max': int(theo),
            'ratio': (correct / theo) if theo else 0.0,
            'n_trials': int(n),
        }
        if extra: out.update(extra)
        return out

    sc = buckets['seen_crowded']
    crowded_extra = {
        'avg_alternatives_sampled_K':
            (sc['alt_sum_sampled_K'] / sc['n']) if sc['n'] > 0 else 0.0,
        'sum_alternatives_sampled_K': int(sc['alt_sum_sampled_K']),

        'avg_alt_nooverlap_K':
            (sc['alt_sum_nooverlap_K'] / sc['n']) if sc['n'] > 0 else 0.0,
        'sum_alt_nooverlap_K': int(sc['alt_sum_nooverlap_K']),

        'avg_alt_overlap_K':
            (sc['alt_sum_overlap_K'] / sc['n']) if sc['n'] > 0 else 0.0,
        'sum_alt_overlap_K': int(sc['alt_sum_overlap_K']),

        'n_crowded_sampled_K': int(sc['n_crowded_sampled_K']),
    }

    return {
        'overall': pack(overall_correct, overall_theomax, overall_trials),
        'by_seen': {
            'novel': pack(buckets['novel']['correct'], buckets['novel']['theomax'], buckets['novel']['n']),
            'seen':  pack(buckets['seen']['correct'],  buckets['seen']['theomax'],  buckets['seen']['n']),
            'seen_unique':  pack(buckets['seen_unique']['correct'], buckets['seen_unique']['theomax'], buckets['seen_unique']['n']),
            'seen_crowded': pack(sc['correct'], sc['theomax'], sc['n'], extra=crowded_extra),
        }
    }

def ratios_correct_over_theoretical_old(
    hyperwalk_guesses,
    Eo,
    max_exact_combinations=10000,  # set to an int to hard-stop if enumeration would exceed this
):
    """
    EXACT alternative counting (no bounds, no estimates).

    For each trial (P=preserved, C=correct, k=|C|):
      - seen: (P ∪ C) ⊆ some Eo edge?
      - exact alternatives:
          seen_sets = ⋃_{eo: P⊆eo} { P ∪ combo | combo ⊂ (eo \ P), |combo| = k }
          alt_exact = |seen_sets| - 1{(P∪C) ∈ seen_sets}
      - crowded iff seen and alt_exact > 0

    If max_exact_combinations is not None and the *total* number of combinations
    to enumerate for a trial exceeds it, a ValueError is raised (to prevent blowups).

    Returns
    -------
    dict
      {
        'overall': {'correct', 'theoretical_max', 'ratio', 'n_trials'},
        'by_seen': {
          'novel': {...},
          'seen':  {...},
          'seen_unique':  {...},
          'seen_crowded': {
             'correct','theoretical_max','ratio','n_trials',
             'avg_alternatives_exact': float,
             'sum_alternatives_exact': int,
             'n_crowded_exact': int
          }
        }
      }
    """
    Eo_sets = [set(e) for e in Eo]

    # Global accumulators
    overall_correct = 0
    overall_theomax = 0
    overall_trials  = 0

    buckets = {
        'novel':        {'correct': 0, 'theomax': 0, 'n': 0},
        'seen':         {'correct': 0, 'theomax': 0, 'n': 0},
        'seen_unique':  {'correct': 0, 'theomax': 0, 'n': 0},
        'seen_crowded': {'correct': 0, 'theomax': 0, 'n': 0, 'alt_sum_exact': 0},
    }

    for trials in hyperwalk_guesses.values():
        for tr in trials:
            P = set(tr.get('preserved', ()))
            C = set(tr.get('correct', ()))
            T = set(tr.get('target_missing', ()))
            combined = P | C
            k = len(C)

            theo = len(T)
            corr = len(C)

            # Seen vs novel
            is_seen = any(combined.issubset(eo) for eo in Eo_sets)

            # Exact alternatives
            alt_exact = 0
            if k > 0:
                candidate_eos = [eo for eo in Eo_sets if P.issubset(eo)]
                pools = [eo - P for eo in candidate_eos]


                combination_counter = 0
                # enumerate & deduplicate
                seen_sets = set()
                for pool in pools:
                    if combination_counter <= max_exact_combinations:
                        n = len(pool)
                        if n >= k:
                            pool_tuple = tuple(pool)
                            for combo in it_combinations(pool_tuple, k):
                                seen_sets.add(frozenset(P.union(combo)))
                                combination_counter += 1

                # exclude the trial's own set
                if frozenset(combined) in seen_sets:
                    alt_exact = len(seen_sets) - 1
                else:
                    alt_exact = len(seen_sets)
            # else k == 0 → no alternatives after excluding itself

            # Update overall
            overall_correct += corr
            overall_theomax += theo
            overall_trials  += 1

            # Buckets
            if is_seen:
                buckets['seen']['correct']   += corr
                buckets['seen']['theomax']   += theo
                buckets['seen']['n']         += 1

                if alt_exact > 0:
                    buckets['seen_crowded']['correct']      += corr
                    buckets['seen_crowded']['theomax']      += theo
                    buckets['seen_crowded']['n']            += 1
                    buckets['seen_crowded']['alt_sum_exact'] += alt_exact
                else:
                    if k>0: # Exlude the case where there are no correct guess
                        buckets['seen_unique']['correct'] += corr
                        buckets['seen_unique']['theomax'] += theo
                        buckets['seen_unique']['n']       += 1
            else:
                buckets['novel']['correct'] += corr
                buckets['novel']['theomax'] += theo
                buckets['novel']['n']       += 1

    def pack(correct, theo, n, extra=None):
        out = {
            'correct': int(correct),
            'theoretical_max': int(theo),
            'ratio': (correct / theo) if theo else 0.0,
            'n_trials': int(n),
        }
        if extra: out.update(extra)
        return out

    sc = buckets['seen_crowded']
    crowded_extra = {
        'avg_alternatives_exact': (sc['alt_sum_exact'] / sc['n']) if sc['n'] > 0 else 0.0,
        'sum_alternatives_exact': int(sc['alt_sum_exact']),
        'n_crowded_exact': int(sc['n']),
    }

    return {
        'overall': pack(overall_correct, overall_theomax, overall_trials),
        'by_seen': {
            'novel': pack(buckets['novel']['correct'], buckets['novel']['theomax'], buckets['novel']['n']),
            'seen':  pack(buckets['seen']['correct'],  buckets['seen']['theomax'],  buckets['seen']['n']),
            'seen_unique':  pack(buckets['seen_unique']['correct'], buckets['seen_unique']['theomax'], buckets['seen_unique']['n']),
            'seen_crowded': pack(sc['correct'], sc['theomax'], sc['n'], extra=crowded_extra),
        }
    }



def _flatten_entry(rec):
    """Return a flat dict with key metrics from merged summary (incl. exact + K-sampled alts)."""
    over = rec.get('overall', {}) or {}
    by   = rec.get('by_seen', {}) or {}
    sc   = by.get('seen_crowded', {}) or {}

    # Sums for K-sampled alternatives
    sum_sampled_K = int(sc.get('sum_alternatives_sampled_K', 0))
    sum_no_K      = int(sc.get('sum_alt_nooverlap_K', 0))
    sum_ov_K      = int(sc.get('sum_alt_overlap_K', 0))

    # Shares among K-sampled (derived)
    share_no_K = (sum_no_K / sum_sampled_K) if sum_sampled_K else 0.0
    share_ov_K = (sum_ov_K / sum_sampled_K) if sum_sampled_K else 0.0

    flat = {
        # ===== overall =====
        'overall_ratio': over.get('ratio', 0.0),
        'overall_correct': int(over.get('correct', 0)),
        'overall_theoretical_max': int(over.get('theoretical_max', 0)),
        'overall_n_trials': int(over.get('n_trials', rec.get('num_trials', 0))),

        # ===== by_seen: novel =====
        'novel_ratio': by.get('novel', {}).get('ratio', 0.0),
        'novel_correct': int(by.get('novel', {}).get('correct', 0)),
        'novel_theoretical_max': int(by.get('novel', {}).get('theoretical_max', 0)),
        'novel_n_trials': int(by.get('novel', {}).get('n_trials', 0)),

        # ===== by_seen: seen (all seen) =====
        'seen_ratio': by.get('seen', {}).get('ratio', 0.0),
        'seen_correct': int(by.get('seen', {}).get('correct', 0)),
        'seen_theoretical_max': int(by.get('seen', {}).get('theoretical_max', 0)),
        'seen_n_trials': int(by.get('seen', {}).get('n_trials', 0)),

        # ===== by_seen: seen_unique =====
        'seen_unique_ratio': by.get('seen_unique', {}).get('ratio', 0.0),
        'seen_unique_correct': int(by.get('seen_unique', {}).get('correct', 0)),
        'seen_unique_theoretical_max': int(by.get('seen_unique', {}).get('theoretical_max', 0)),
        'seen_unique_n_trials': int(by.get('seen_unique', {}).get('n_trials', 0)),

        # ===== by_seen: seen_crowded =====
        'seen_crowded_ratio': sc.get('ratio', 0.0),
        'seen_crowded_correct': int(sc.get('correct', 0)),
        'seen_crowded_theoretical_max': int(sc.get('theoretical_max', 0)),
        'seen_crowded_n_trials': int(sc.get('n_trials', 0)),

        # --- exact alternatives (if present) ---
        'seen_crowded_avg_alternatives_exact': sc.get('avg_alternatives_exact', 0.0),
        'seen_crowded_sum_alternatives_exact': int(sc.get('sum_alternatives_exact', 0)),
        'seen_crowded_n_crowded_exact': int(sc.get('n_crowded_exact', 0)),

        # --- K-sampled alternatives (new) ---
        'seen_crowded_avg_alternatives_sampled_K': sc.get('avg_alternatives_sampled_K', 0.0),
        'seen_crowded_sum_alternatives_sampled_K': sum_sampled_K,
        'seen_crowded_avg_alt_nooverlap_K': sc.get('avg_alt_nooverlap_K', 0.0),
        'seen_crowded_sum_alt_nooverlap_K': sum_no_K,
        'seen_crowded_avg_alt_overlap_K': sc.get('avg_alt_overlap_K', 0.0),
        'seen_crowded_sum_alt_overlap_K': sum_ov_K,
        'seen_crowded_n_crowded_sampled_K': int(sc.get('n_crowded_sampled_K', 0)),

        # --- Derived shares among sampled K (new) ---
        'seen_crowded_share_alt_nooverlap_K': share_no_K,
        'seen_crowded_share_alt_overlap_K':   share_ov_K,
    }
    return flat

def _flatten_entry_old(rec):
    """Return a flat dict with key metrics from merged summary (incl. exact alts)."""
    over = rec['overall']
    by   = rec['by_seen']
    sc   = by.get('seen_crowded', {}) or {}

    flat = {
        # overall
        'overall_ratio': over.get('ratio', 0.0),
        'overall_correct': over.get('correct', 0),
        'overall_theoretical_max': over.get('theoretical_max', 0),
        'overall_n_trials': over.get('n_trials', rec.get('num_trials', 0)),

        # by_seen buckets (ratios + counts)
        'novel_ratio': by.get('novel', {}).get('ratio', 0.0),
        'novel_correct': by.get('novel', {}).get('correct', 0),
        'novel_theoretical_max': by.get('novel', {}).get('theoretical_max', 0),
        'novel_n_trials': by.get('novel', {}).get('n_trials', 0),

        'seen_ratio': by.get('seen', {}).get('ratio', 0.0),
        'seen_correct': by.get('seen', {}).get('correct', 0),
        'seen_theoretical_max': by.get('seen', {}).get('theoretical_max', 0),
        'seen_n_trials': by.get('seen', {}).get('n_trials', 0),

        'seen_unique_ratio': by.get('seen_unique', {}).get('ratio', 0.0),
        'seen_unique_correct': by.get('seen_unique', {}).get('correct', 0),
        'seen_unique_theoretical_max': by.get('seen_unique', {}).get('theoretical_max', 0),
        'seen_unique_n_trials': by.get('seen_unique', {}).get('n_trials', 0),

        'seen_crowded_ratio': sc.get('ratio', 0.0),
        'seen_crowded_correct': sc.get('correct', 0),
        'seen_crowded_theoretical_max': sc.get('theoretical_max', 0),
        'seen_crowded_n_trials': sc.get('n_trials', 0),

        # exact alternatives (crowded only)
        'seen_crowded_avg_alternatives_exact': sc.get('avg_alternatives_exact', 0.0),
        'seen_crowded_sum_alternatives_exact': sc.get('sum_alternatives_exact', 0),
        'seen_crowded_n_crowded_exact': sc.get('n_crowded_exact', 0),
    }
    return flat


