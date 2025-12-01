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
    compute_topN_ranking_report,
    compare_effective_reports_over_K,
    plot_true_and_topN_ranks,
    compare_true_vs_nontrue_candidates,
    ratios_over_trials_all_combinations,
    add_em_ratios_records,
    summarize_by_size_bins,
    summarize_overall,
    plot_scores_evolution_from_records,
    multiK_greedy_ratios_dual,
    compare_true_vs_nontrue_candidates_heatmap,
    ranking_gap_based_guessing,
    compute_classic_topK_node_metrics,
    compute_classic_ranking_metrics,
    greedy_based_guessing,
    summarize_greedy_models,
    ranking_gap_based_guessing_constraint,
    plot_avg_true_and_bestK1_rank_clique_vs_hyper,
    compute_avg_true_and_bestK1_rank_among_negatives_over_K,
    guess_neighbors_multik_rankvote,
    steps_score_propflow,
    compute_avg_true_and_bestK1_rank_among_negatives_over_K_CONSISTENCY,
    diagnose_true_rank_stability,
    infomap_partition_from_transition,
    compare_partition_with_hyperedges,
    guess_neighbors_likehood,
    fit_multik_gaussian_metascore,
    guess_neighbors_likehood_topN,
    analyze_topN_guesses_over_all_Em,
    guess_neighbors_likehood_topN_compare,
    plot_topN_stability_over_K_for_models,
    guess_neighbors_consistency_based_topN,
    compute_local_vs_global_frequency_tf_idf,\
    inspect_tf_idf_results,
    plot_topN_stability_over_K_for_models_tf,
    score_candidates_multiK_hyperwalk,
    greedy_guess_hyperedge_multiK,
    interpret_greedy_results,
    interpret_greedy_results_aggregate,
    guess_neighbors_pipeline,
    plot_greedy_summary_for_edge,
    aggregate_greedy_summaries_all_edges,
    aggregate_stable_nodes_across_edges,
    plot_topN_stability_over_K_for_models_hubs,
    build_label_aware_node_penalties_from_summary,
    build_mle_node_priors_from_summary,
    plot_topN_stability_over_K_for_models_mle,
    build_mle_node_priors_from_summary,
    plot_topN_stability_over_K_for_models_old,
    choose_best_subset_exhaustive,
    plot_subset_evolution_over_K,
    identify_true_nodes_entropy_pairs,
    identify_true_nodes_entropy_pairs_from_results,
    guess_true_nodes_single_trial,
    guess_true_nodes_single_trial_pairs,
    guess_true_nodes_from_bars,
    evaluate_models_over_edges_precomputed,
    make_results_for_edge,
    grid_search_K_ranges_for_sources,
    plot_topN_scored_perK_panels,
    best_K_combo_for_true_nodes,
    summarize_best_K_combo_over_edges,
    unsupervised_select_Ks_and_consensus_topN,
    print_model_summary,
    bootstrap_ci_over_edges,
    summarize_best_K_combo_over_edges_parallel,
    interpret_K_combo_summary,
)
from src.utils.NMC_utils import (simulate_random_walks_hyperwalk, simulate_random_walks_EDVW_hypergraph, step_distributions_from_paths,score_steps_matrixes_NMC_RW,score_steps_matrixes_NMC_RW_propflow)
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
    ## Check connectivity of nodes in Em
    Hem = xgi.Hypergraph()
    Hem.add_edges_from(Em)
    components_Em = list(xgi.connected_components(Hem))
    print(f"Number of components in Hem: {len(components_Em)}")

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
    from pathlib import Path
    dir_RW = Path(dir_RW + 'trial_00' + str(trial))
    node_map_saved = np.load(dir_RW/'node_map.npy', allow_pickle=True).item()
    edge_map_saved = np.load(dir_RW/'edge_map.npy', allow_pickle=True).item()

    if node_map_saved != node_map or edge_map_saved != edge_map:
        print("Maps differ (could be a permutation).")

    # Load P_steps_hyper
    P_steps_hyper = np.load(os.path.join(cfg['experiments'][experiment_type]['non_markov_P_Path'], 'trial_00' + str(trial) + '/' + 'matrix.npy'))
    print("Guessing neighbors for Hyperwalk")
    ### GUESS NEIGHBORS FOR HYPERWALK ###

    """
    # --------------------- Example outer loop with progress + storage --------------------- #
    hyper_trials_over_k = {}
    for K in range(1,2):  
        hyperwalk_guesses = {}
        for em in tqdm(Em, desc="Guessing neighbors", unit="edge"):
            key = edge_key(em, ordered=False)  # hashable key (frozenset)
            trials_hyper, duplicates_count = guess_neighbors_refine_all_trials(
                em,
                S_steps=S_steps_hyperwalk,
                Vpool=list(node_map.keys()),
                node_map=node_map,
                trial=trial_guess, 
                alpha=alpha,
                #lambda_retention=1,
                n_passes=n_passes,
                #L=L,
                K=K,
                seed=guess_trials_seeds,
                #seed=42,

            )
            # Store list of trials for this edge
            hyperwalk_guesses[key] = trials_hyper
        # --------------------------------------------------------------------------------------- #
        # Compute mean correct ratio for hyperwalk guesses
        hyperwalk_global_summary = ratios_correct_over_theoretical(hyperwalk_guesses, Eo)
        print('HYPERWALK SUMMARY', hyperwalk_global_summary)
        trials_results_hyperwalk = per_trial_correct_from_Ems(hyperwalk_guesses, edge_key, Em)
        
        print('trials_results_hyperwalk',trials_results_hyperwalk)
        hyper_trials_over_k[K] = hyperwalk_guesses
    print('hyper_trials_over_k', hyper_trials_over_k)
    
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
    """


    ### EDVW HYPERGRAPH ### 
    P_EDVW_Hyper = compute_EDVW_Hyper_P(R,W)
    P_EDVW_Hyper = sp.csr_matrix(P_EDVW_Hyper)
    # Compute scores for EDVW hypergraph Walk
    
    ### EDVW CLIQUE GRAPH ###
    P_EDVW_clique = compute_clique_P(R,W)
    P_EDVW_clique = sp.csr_matrix(P_EDVW_clique)
    # Compute scores for EDVW hypergraph Walk
    clique_trials_over_k = {}
    hyper_trials_over_k = {}
    records_per_K = {}

    for K in [100]:



        ### SCORES OF HYPERWALK & CLIQUE ###   
        V_pool = list(node_map.keys())
        S_steps_hyperwalk = score_steps_matrixes_NMC_RW(P_steps_hyper, method=similarity_method,K_range=K)
        S_steps_EDVW_clique, _ = steps_score_walk_matrix(P_EDVW_clique, K=K, method=similarity_method)
        #S_steps_hyperwalk, _ = steps_score_walk_matrix(P_EDVW_Hyper, K=K, method=similarity_method)

        # 1) Build PropFlow score tensor
        #S_steps_EDVW_clique, _ = steps_score_propflow(P_EDVW_clique, K)
        #S_steps_hyperwalk = score_steps_matrixes_NMC_RW_propflow(S_steps= P_steps_hyper, method="cumsum",K_range=K)
        EDVW_clique_guesses = {}
        EDVW_hypergraph_guesses = {}
        all_trials = []   # will hold trials for BOTH models over ALL Em
        ### LIKEHOOD GUESSING ###
        Vpool = list(node_map.keys())

        """
        #### MAIN GRID SEARCH CALL ####
        search_result = grid_search_K_ranges_for_sources(
            Em_list=Em,
            Vpool=Vpool,
            node_map=node_map,
            models={"Hyperwalk": S_steps_hyperwalk, "Clique": S_steps_EDVW_clique},
            K_max=K,

            candidate_starts=(20,30),
            candidate_lengths=(1,5,10,15,20,30,40),

            sources=("topN","consecutive","intersection"),

            N_top=100, alpha=alpha, n_trials=1, method="js_generalized", seed=123,
            rerank_topN=100, rerank_pool_from_bars=True,

            do_greedy_baseline=True, K_greedy=3,

            verbose=True,                         # ← prints every job with flush
            write_log_path="grid_progress.csv",   # ← optional: tail -f this file
        )

        from pprint import pprint
        print("\n=== BEST RANGES PER MODEL & SOURCE ===")
        pprint(search_result["best"])
        """
        
        ### SUPERVISED GRID SEARCH FOR BEST K COMBO FOR EACH EDGE ###

        summary = summarize_best_K_combo_over_edges(
            Em_list=Em,
            Vpool=Vpool,
            node_map=node_map,
            S_steps_hyperwalk=S_steps_hyperwalk,
            S_steps_clique=S_steps_EDVW_clique,
            method="js_generalized",
            alpha=0.5,
            seed=42,
            K_candidates=range(1,100),
            normalize="rank",
            agg="mean",
            search="exhaustive",          # or "exhaustive" if K small
            combo_sizes=(1,2,3,4,6,8,10,20,30,50),
            beam_width=25,
            N_top_mode="missing",   # Top-|missing| per edge
            candidate_pool=None,
            verbose_edges=False,    # set True if you still want per-edge prints
        )


        ## ANALYSE RESULTS ## 
        interpret_K_combo_summary(summary)
        print('Best K hist Hyperwalk',summary["summary"]["Hyperwalk"]["best_K_hist"])
        print('Best K hist Clique',summary["summary"]["Clique"]["best_K_hist"])

        ## SUPERVISED GRID SEARCH FOR BEST K COMBO OVER ALL Edges ##
        # --- Hyperwalk ---
        sum_h = summarize_best_K_combo_over_edges_parallel(
            Em_list=Em,
            S_steps=S_steps_hyperwalk,
            Vpool=Vpool,
            node_map=node_map,
            method="js_generalized",
            alpha=0.5, seed=42,
            K_candidates=range(1,50),
            normalize="rank", agg="mean",
            search="beam", beam_width=25,
            combo_sizes=(1,2,3),
            global_objective="micro_f1",
            N_top_mode="missing",
            n_jobs=8,
            use_fast=True,
            pool_topM_perK=200,
            prune_upper_bound=True,
            do_global_search=True,
            global_beam_width=15,
            global_combo_sizes=(1,2,3),
            show_progress=True,
            progress_desc="Per-edge K-combo search (Hyperwalk)"
        )

        # --- Clique ---
        sum_c = summarize_best_K_combo_over_edges_parallel(
            Em_list=Em,
            S_steps=S_steps_EDVW_clique,
            Vpool=Vpool,
            node_map=node_map,
            method="js_generalized",
            alpha=0.5, seed=42,
            K_candidates=range(1,50),
            normalize="rank", agg="mean",
            search="beam", beam_width=25,
            combo_sizes=(1,2,3),
            global_objective="micro_f1",
            N_top_mode="missing",
            n_jobs=8,
            use_fast=True,
            pool_topM_perK=200,
            prune_upper_bound=True,
            do_global_search=True,
            global_beam_width=15,
            global_combo_sizes=(1,2,3),
            show_progress=True,
            progress_desc="Per-edge K-combo search (Hyperwalk)"
        )


        ## RESULTS 

        print_model_summary("Hyperwalk", sum_h)
        print_model_summary("Clique",    sum_c)

        for name, summary in [("Hyperwalk", sum_h), ("Clique", sum_c)]:
            meanF1, lo, hi = bootstrap_ci_over_edges(summary, metric="micro_f1", B=1000)
            print(f"{name} bootstrap mean micro-F1 = {meanF1:.3f} (95% CI [{lo:.3f}, {hi:.3f}])")


        ### UNSUPERVISED SELECTION OF K RANGES + CONSENSUS TOP-N ###

        # Hyperwalk (unsupervised)
        unsup_h = unsupervised_select_Ks_and_consensus_topN(
            Em, S_steps_hyperwalk, Vpool, node_map,
            method="js_generalized",
            alpha=0.5, seed=42,
            K_candidates=range(1,51),   # or None for all
            normalize="rank",
            select_budget=5,            # choose up to 5 K’s
            beta_diversity=0.7,         # encourage diversity across K
            gamma_longwalk=0.3,         # bias toward longer walks
            N_top=None                  # default: |missing| inferred from alpha
        )

        # Clique (unsupervised)
        unsup_c = unsupervised_select_Ks_and_consensus_topN(
            Em, S_steps_EDVW_clique, Vpool, node_map,
            method="js_generalized",
            alpha=0.5, seed=42,
            K_candidates=range(1,51),
            normalize="rank",
            select_budget=5,
            beta_diversity=0.7,
            gamma_longwalk=0.3,
            N_top=None
        )
        
        print("Hyperwalk  → Ks:", unsup_h["selected_Ks"], "weights:", unsup_h["weights"], "TopN:", unsup_h["topN"])
        print("Clique     → Ks:", unsup_c["selected_Ks"], "weights:", unsup_c["weights"], "TopN:", unsup_c["topN"])
        
        for em in tqdm(Em, desc="Guessing neighbors (Hyperwalk + Clique)", unit="edge"):
            key = edge_key(em, ordered=False)
            print("Em being processed", em)
            ### ANALYZE STABILITY + TOP-N OVER K FOR BOTH MODELS ###
            results_perK = plot_topN_scored_perK_panels(
            Em=em,
            S_steps_models=[S_steps_hyperwalk, S_steps_EDVW_clique],
            Vpool=list(node_map.keys()),
            node_map=node_map,
            labels=["Hyperwalk","Clique"],
            N_top=2*len(em),
            alpha=0.5,
            seed=42,
            method="js_generalized",
            K_group_size=2,
            do_plots=True,
            )
            ### FIND THE OPTIMAL K-RANGES FROM GRID SEARCH ###
            # HYPERWALK
            res_h = best_K_combo_for_true_nodes(
                em, S_steps_hyperwalk, Vpool, node_map,
                method="js_generalized",
                alpha=0.5, seed=42,            # or pass missing_true_set=...
                K_candidates=range(1, 51),     # try K=1..50
                normalize="rank",
                agg="mean",
                search="exhaustive", beam_width=25,  # fast & strong; use "exhaustive" if K small
                combo_sizes=(1,2,3,4,10,20,30,50),         # try sizes 1..4
            )
            ### PRINT BEST RESULTS ###
            print("HYPERWALK best Ks:", res_h["best"]["Ks"],
                "hits:", res_h["best"]["hits"],
                "P/R/F1:", res_h["best"]["precision"], res_h["best"]["recall"], res_h["best"]["f1"])
            print("Top-N under best combo:", res_h["best"]["topN"][:10])
            # CLIQUE

            res_c = best_K_combo_for_true_nodes(
                em, S_steps_EDVW_clique, Vpool, node_map,
                method="js_generalized",
                alpha=0.5, seed=42,            # or pass missing_true_set=...
                K_candidates=range(1, 51),     # try K=1..50
                normalize="rank",
                agg="mean",
                search="exhaustive", beam_width=25,  # fast & strong; use "exhaustive" if K small
                combo_sizes=(1,2,3,4,10,20,30,50),         # try sizes 1..4
            )

            print("CLIQUE best Ks:", res_c["best"]["Ks"],
                "hits:", res_c["best"]["hits"],
                "P/R/F1:", res_c["best"]["precision"], res_c["best"]["recall"], res_c["best"]["f1"])
            print("Top-N under best combo:", res_c["best"]["topN"][:len(em)])


            
            """
            # --- stability + Top-N info for BOTH models ---
            results = plot_topN_stability_over_K_for_models(
                em, [S_steps_hyperwalk, S_steps_EDVW_clique], Vpool, node_map,
                N_top=50, n_trials=1,
                common_nodes_source=['topN','consecutive','intersection'],
                topN_range=(1,20),
                consecutive_range=(1,40),
                intersection_range=(1,20),
                labels=['Hyperwalk','Clique'],
                # Optional reranking:
                rerank_topN=50,
                rerank_pool_from_bars=True,
                alpha=alpha,
                seed=42,
                # Restrictive feature:
                do_restrictive_plots=False,
                restrictive_sources=['topN','consecutive','intersection'],
                restrictive_K_range=(90,100),  # e.g., compare full vs K=3..5
                restrictive_topN=20,        # compare Top-20 vs Top-20
                restrictive_pool_from_bars=True,
            )

            

            model_label = "Hyperwalk"   # or "Clique"
            source = "topn"             # "topn" | "consecutive" | "intersection" (lowercase)
            # restrictive analysis for Clique model
            topN_nodes = results["topN_nodes"][model_label]



            rr = results["reranked_topN"][model_label][source]   # ← this is a list of dicts
            stable_pool = [d["node"] for d in rr]
            print("size stable pool", len(stable_pool))
            print('number of trials missing true sets', len(results["missing_true_sets"]))
            res = plot_subset_evolution_over_K(
                em,
                topN_nodes,
                alpha=alpha,
                n_trials=len(results["missing_true_sets"]),
                subset_size=4,
                subset_N_limit=15,
                max_subsets_to_show=None,
                label=model_label,
                do_plots=False,  # or False if you don’t want per-edge plots
                node_pool=stable_pool,
                missing_true_per_trial=results["missing_true_sets"],
            )
            
            # ---- store per-edge results ----
            subset_pred_results[key] = {
                "Em": em,
                "predicted_nodes_k1": res["predicted_nodes_k1"],
                "precision_micro":   res["precision_k1_micro"],
                "recall_micro":      res["recall_k1_micro"],
                "f1_micro":          res["f1_k1_micro"],
                "precision_macro":   res["precision_k1_macro"],
                "recall_macro":      res["recall_k1_macro"],
                "f1_macro":          res["f1_k1_macro"],
            }

            print("predicted_nodes_k1 =", res["predicted_nodes_k1"])
            print(
                "precision_micro, recall_micro, f1_micro =",
                res["precision_k1_micro"],
                res["recall_k1_micro"],
                res["f1_k1_micro"],
            )
            
            # collect metrics for averages (skip None)
            if res["precision_k1_micro"] is not None:
                prec_micro_list.append(res["precision_k1_micro"])
            if res["recall_k1_micro"] is not None:
                rec_micro_list.append(res["recall_k1_micro"])
            if res["f1_k1_micro"] is not None:
                f1_micro_list.append(res["f1_k1_micro"])

            if res["precision_k1_macro"] is not None:
                prec_macro_list.append(res["precision_k1_macro"])
            if res["recall_k1_macro"] is not None:
                rec_macro_list.append(res["recall_k1_macro"])
            if res["f1_k1_macro"] is not None:
                f1_macro_list.append(res["f1_k1_macro"])
            
            # after you run plot_topN_stability_over_K_for_models(...):
            #det_hyper = identify_true_nodes_entropy_pairs_from_results(results, label="Hyperwalk", do_plots=True)
            #det_clique = identify_true_nodes_entropy_pairs_from_results(results, label="Clique", do_plots=True)

            #print("Hyperwalk selected nodes:", det_hyper["selected_nodes"])
            #print("Clique selected nodes:", det_clique["selected_nodes"])
            """
        # ---- after the loop: show average values ----

        def safe_mean(xs):
            return float(np.mean(xs)) if xs else float("nan")

        avg_prec_micro = safe_mean(prec_micro_list)
        avg_rec_micro  = safe_mean(rec_micro_list)
        avg_f1_micro   = safe_mean(f1_micro_list)

        avg_prec_macro = safe_mean(prec_macro_list)
        avg_rec_macro  = safe_mean(rec_macro_list)
        avg_f1_macro   = safe_mean(f1_macro_list)

        print("\n=== AVERAGE METRICS OVER ALL Em (Clique, K=1-based predictor) ===")
        print(f"Micro  – precision: {avg_prec_micro:.4f}, "
            f"recall: {avg_rec_micro:.4f}, "
            f"F1: {avg_f1_micro:.4f}")
        print(f"Macro  – precision: {avg_prec_macro:.4f}, "
            f"recall: {avg_rec_macro:.4f}, "
            f"F1: {avg_f1_macro:.4f}")

        """
            # helper: build candidate pool from Top-N(K) across K
            def build_candidate_pool(topN_nodes_dict, M_prefilter=20):
                freq = Counter()
                for K_val, lists_at_K in topN_nodes_dict.items():
                    for topN_list in lists_at_K:   # works for n_trials >= 1
                        freq.update(topN_list)
                sorted_nodes = [node for node, _ in freq.most_common()]
                return sorted_nodes[:M_prefilter]

            # --- 1) candidate pools for each model ---
            topN_nodes_clique   = results["topN_nodes"]["Clique"]
            topN_nodes_hyper    = results["topN_nodes"]["Hyperwalk"]

            M_prefilter = 20  # or max(5 * num_missing, 20)
            candidate_pool_clique  = build_candidate_pool(topN_nodes_clique,  M_prefilter)
            candidate_pool_hyper   = build_candidate_pool(topN_nodes_hyper,   M_prefilter)

            # --- 2) preserved / missing split (shared across models) ---
            Em_list = list(em)
            m = len(Em_list)
            alpha = 0.5
            num_preserve = max(1, int(alpha * m))
            num_missing = m - num_preserve

            rng = random.Random(seed)
            preserved = rng.sample(Em_list, num_preserve)
            target_missing = [u for u in Em_list if u not in preserved]

            # don’t try to guess preserved nodes
            cand_clique_eff = [j for j in candidate_pool_clique if j not in preserved]
            cand_hyper_eff  = [j for j in candidate_pool_hyper  if j not in preserved]

            # --- 3) set-based prediction for Clique ---
            guessed_clique, score_clique = choose_best_subset_exhaustive(
                preserved=preserved,
                candidate_pool=cand_clique_eff,
                num_missing=num_missing,
                S_last=S_steps_EDVW_clique[-1],
                node_map=node_map,
            )
            completed_clique = preserved + guessed_clique
            correct_clique = [g for g in guessed_clique if g in target_missing]
            correct_ratio_clique = len(correct_clique) / len(target_missing)

            # --- 4) set-based prediction for Hyperwalk ---
            guessed_hyper, score_hyper = choose_best_subset_exhaustive(
                preserved=preserved,
                candidate_pool=cand_hyper_eff,
                num_missing=num_missing,
                S_last=S_steps_hyperwalk[-1],
                node_map=node_map,
            )
            completed_hyper = preserved + guessed_hyper
            correct_hyper = [g for g in guessed_hyper if g in target_missing]
            correct_ratio_hyper = len(correct_hyper) / len(target_missing)

            # here you can store / print both ratios to compare:
            print(
                f"Em={em} | Clique correct_ratio={correct_ratio_clique:.2f}, "
                f"Hyperwalk correct_ratio={correct_ratio_hyper:.2f}"
            )
            # (or accumulate them in lists/dicts for later summary)
        """
        """
            print("Greedy guessing neighbors – Hyperwalk & Clique (all modes)")

            trials_by_model = {}

            # --- Hyperwalk ---

            # Baseline single-K (K=1)
            trials_hyp_single, dup = guess_neighbors_pipeline(
                em, S_steps_hyperwalk, Vpool, node_map,
                trial=1,
                K=1,
                alpha=0.2,
                seed=123,
                multiK_mode="singleK",   # original behaviour
                recompute_ranking_each_step = False,             # use K=1..5 steps internally
            )
            trials_by_model["Hyperwalk singleK K=1"] = trials_hyp_single

            # Multi-K variants: "topN", "intersection", "common"
            for mode in ["topN", "intersection", "common", 'consecutive']:
                print(f"  Hyperwalk multiK mode = {mode}")
                trials_mode, dup_mode = guess_neighbors_pipeline(
                    em, S_steps_hyperwalk, Vpool, node_map,
                    trial=1,              # you can keep trial=1 if you prefer
                    K=50,                 # large K; actually capped by max_K below
                    alpha=0.2,
                    seed=123,
                    multiK_mode=mode,
                    N_top_per_K=50,
                    max_K=50,
                    recompute_ranking_each_step = False,             # use K=1..5 steps internally
                )
                label = f"Hyperwalk multiK={mode}"
                trials_by_model[label] = trials_mode

            # --- EDVW Clique ---

            # Baseline single-K (K=1)
            trials_clique_single, dup = guess_neighbors_pipeline(
                em, S_steps_EDVW_clique, Vpool, node_map,
                trial=1,
                K=1,
                alpha=0.2,
                seed=123,
                multiK_mode="singleK",
                recompute_ranking_each_step = False,             # use K=1..5 steps internally

            )
            trials_by_model["Clique singleK K=1"] = trials_clique_single

            # Multi-K variants: "topN", "intersection", "common"
            for mode in ["topN", "intersection", "common", "consecutive"]:
                print(f"  Clique multiK mode = {mode}")
                trials_mode, dup_mode = guess_neighbors_pipeline(
                    em, S_steps_EDVW_clique, Vpool, node_map,
                    trial=1,
                    K=50,
                    alpha=0.2,
                    seed=123,
                    multiK_mode=mode,
                    N_top_per_K=50,
                    max_K=50,
                    recompute_ranking_each_step = False,             # use K=1..5 steps internally
                )
                label = f"Clique multiK={mode}"
                trials_by_model[label] = trials_mode

            # --- Plot & summarize for this edge ---

            summary_edge = plot_greedy_summary_for_edge(
                em,
                trials_by_model,
                title_prefix=f"|Em|={len(em)}",
                show=True,
            )
            all_edge_summaries.append(summary_edge)
            """
            
        # AFTER THE LOOP: global summary over all edges
        global_summary = aggregate_greedy_summaries_all_edges(all_edge_summaries)

        """
            trials, dup = guess_neighbors_likehood_topN_compare(
                Em=em,
                S_steps=S_steps_EDVW_clique,          # still required, but S_steps_list overrides main if provided
                Vpool=list(node_map.keys()),
                node_map=node_map,
                trial=1,
                K=K,
                alpha=alpha,
                S_steps_list=[S_steps_EDVW_clique, S_steps_hyperwalk],
                model_labels=["Clique", "Hyperwalk"],
                plot_gap_vs_rank=True,
                plot_gap_topN=200,
            )
            
            trials_clique, duplicates_count = guess_neighbors_consistency_based_topN(
                Em=em,
                S_steps=S_steps_EDVW_clique,
                Vpool=list(node_map.keys()),
                node_map=node_map,
                trial=trial_guess,
                K=K,
                alpha=alpha,
                seed=guess_trials_seeds,
                n_passes=n_passes,
                pivot_strategy="cycle",
                early_stop=True,
                patience=1,
                report_trace=True,
                dedupe_by="set",
                metascore_model=None,  # or None if you don't use likelihood
                method="js_generalized",
                topN=50, 
                plot_gap_vs_rank=False,
            )   
            EDVW_clique_guesses[key] = trials_clique
            print("Guessing neighbors (EDVW Hyperwalk)")
            trials_hyper, dup = guess_neighbors_consistency_based_topN(
                Em=em,
                S_steps=S_steps_hyperwalk,
                Vpool=list(node_map.keys()),
                node_map=node_map,
                trial=trial_guess,
                K=K,
                alpha=alpha,
                seed=guess_trials_seeds,
                n_passes=n_passes,
                pivot_strategy="cycle",
                early_stop=True,
                patience=1,
                report_trace=True,
                dedupe_by="set",
                metascore_model=None,  # or None if you don't use likelihood
                method="js_generalized",
                topN=50,
                plot_gap_vs_rank=False,
            )
            EDVW_hypergraph_guesses[key] = trials_hyper
            """
        # e.g. look at ranks up to 5
        summary_hyper = analyze_topN_guesses_over_all_Em(EDVW_hypergraph_guesses,max_rank=50)
        summary_clique = analyze_topN_guesses_over_all_Em(EDVW_clique_guesses,max_rank=50)

        print("Hyperwalk cumulative:")
        for R, stats in summary_hyper["cumulative"].items():
            print(
                f"R≤{R}: "
                f"hit_any={stats['hit_any_rate']:.3f}, "
                f"exact_any={stats['exact_any_rate']:.3f}, "
                f"best_ratio={stats['mean_best_correct_ratio']:.3f}"
            )

        print("\nClique cumulative:")
        for R, stats in summary_clique["cumulative"].items():
            print(
                f"R≤{R}: "
                f"hit_any={stats['hit_any_rate']:.3f}, "
                f"exact_any={stats['exact_any_rate']:.3f}, "
                f"best_ratio={stats['mean_best_correct_ratio']:.3f}"
            )
        """
        #### INFOMAP PARTITIONING ####

        # node_map already defined as {node: i for i, node in enumerate(nodes_sorted)}
        partition = infomap_partition_from_transition(P_steps_hyper[5], node_map, num_trials=20)
        print('Infomap Partition:', partition)

        #summary = compare_partition_with_hyperedges(partition, Em)
        print('Infomap Partition vs Em Summary:')
        print(summary)
        # Some useful numbers:
        summary["pure_fraction"]
        summary["mean_majority_fraction"]
        summary["edges"][0]["module_counts"]
        
        # Clique
        print("Computing average true and best-K1 ranks for Clique")
        results_true_clique, results_bestK1_clique = \
            compute_avg_true_and_bestK1_rank_among_negatives_over_K(
                Em_all=Em,
                S_steps=S_steps_EDVW_clique,
                Vpool=list(node_map.keys()),
                node_map=node_map,
                completion_sizes=[1,2,3,4,5,6,7,8],
                n_trials_per_edge=1,
                seed=123,
            )

        # Hyperwalk
        print("Computing average true and best-K1 ranks for Hyperwalk")
        results_true_hyper, results_bestK1_hyper = \
            compute_avg_true_and_bestK1_rank_among_negatives_over_K(
                Em_all=Em,
                S_steps=S_steps_hyperwalk,
                Vpool=list(node_map.keys()),
                node_map=node_map,
                completion_sizes=[1,2,3,4,5,6,7,8],
                n_trials_per_edge=1,
                seed=123,
            )

        # Two figures: true-tiny vs fakes, and best-K1 fake vs fakes
        plot_avg_true_and_bestK1_rank_clique_vs_hyper(
            results_true_clique,
            results_true_hyper,
            results_bestK1_clique,
            results_bestK1_hyper,
        )
        """

        """
        for em in tqdm(Em, desc="Guessing neighbors", unit="edge"):
            key = edge_key(em, ordered=False)
            trials_clique, dup_c = greedy_simple(
                Em=em,
                S_steps=S_steps_EDVW_clique,
                Vpool=list(node_map.keys()),
                node_map=node_map,
                trial=trial_guess,
                alpha=alpha,
                k_select=1,
                model_label="Clique",
            )

            trials_hyper, dup_h = greedy_simple(
                Em=em,
                S_steps=S_steps_hyperwalk,
                Vpool=list(node_map.keys()),
                node_map=node_map,
                trial=trial_guess,
                alpha=alpha,
                k_select=10,
                model_label="Hyperwalk",
            )

            EDVW_hypergraph_guesses[key] = trials_hyper
            
    
        summary = summarize_greedy_models(EDVW_clique_guesses, EDVW_hypergraph_guesses)
        print('Greedy Model Summary:', summary)


        
            trials_out, dup_h = greedy_based_guessing(
            Em=em,                      # nodes of the true hyperedge
            S_steps=S_steps_EDVW_clique,
            Vpool=list(node_map.keys()),
            node_map=node_map,
            trial=trial_guess,
            K=K,
            alpha=alpha,
            topN=10,
            model_label="Clique",
            )
            
            trials_out, num_dup = ranking_gap_based_guessing(
                em=em,
                Em_all=Em,
                Eo_all=Eo,
                S_steps_clique=S_steps_EDVW_clique,
                S_steps_hyper=S_steps_hyperwalk,
                Vpool=list(node_map.keys()),
                node_map=node_map,
                method="js_generalized",
                preserved=None,
                max_candidates=4000,
                sample_mode="exhaustive_if_small",
                topN_to_show=300,
                seed=123,
                lambda_score=1,
                alpha=alpha,
                draw_plots=False,
            )
            
            # optional: keep track of which true edge this trial came from
            for t in trials_out:
                t["edge_key"] = key
            
            all_trials.extend(trials_out)
            """
        metrics_topK = compute_classic_topK_node_metrics(
            all_trials,
            ks=(1, 3, 5, 10),
        )
        print('TopK Metrics:')
        metrics_topK["overall"]["Hyperwalk"][5]   # hits@5, prec@5, recall@5, F1@5 for Hyperwalk
        metrics_topK["overall"]["Clique"][5]      # same for Clique

        metrics_rank = compute_classic_ranking_metrics(
            all_trials,
            ks=(3, 5, 10),
        )
        print('Ranking Metrics:')
        metrics_rank["per_model"]["Hyperwalk"]["MRR"]
        metrics_rank["per_model"]["Clique"]["MRR"]

        metrics_rank["per_model"]["Hyperwalk"]["MAP"]
        metrics_rank["per_model"]["Clique"]["MAP"]

        metrics_rank["per_model"]["Hyperwalk"]["NDCG"][5]
        metrics_rank["per_model"]["Clique"]["NDCG"][5]
        
        """
            #### RETENTION ###
            ### CLIQUE ###
            print('CLIQUE GUESSING FOR EDGE WITH RETENTION')
            trials_clique, dups = guess_neighbors_retention_all_trials_TopN(
            Em=em,
            S_steps=S_steps_EDVW_clique,
            Vpool=list(node_map.keys()),
            node_map=node_map,
            trial=8,
            alpha=0.5,
            L=K,
            lambda_retention=0.9,
            retention_k_min=3,
            retention_k_max=K,
            topN=50,
            )
            EDVW_clique_guesses[key] = trials_clique
            #out_clique = plot_true_and_topN_ranks(trials_clique, max_trials_strip=10)

            ### HYPERWALK ###
            print('HYPERWALK GUESSING FOR EDGE WITH RETENTION')
            trials_hyper, dups = guess_neighbors_retention_all_trials_TopN(
            Em=em,
            S_steps=S_steps_hyperwalk,
            Vpool=list(node_map.keys()),
            node_map=node_map,
            trial=8,
            alpha=0.5,
            L=K,
            lambda_retention=0.9,
            retention_k_min=3,
            retention_k_max=K,
            topN=50,
            )
            EDVW_hypergraph_guesses[key] = trials_hyper
            #out_hyper = plot_true_and_topN_ranks(trials_hyper, max_trials_strip=10)
    

    
        clique_trials_over_k[K] = EDVW_clique_guesses
        hyper_trials_over_k[K] = EDVW_hypergraph_guesses
        
        """
    ## Compute summaries
    report_clique = compute_topN_ranking_report(clique_trials_over_k, topNs=[1,3,5,10])
    print('report_clique', report_clique)
    report_hyper = compute_topN_ranking_report(hyper_trials_over_k, topNs=[1,3,5,10])
    print('report_hyper', report_hyper)

    ## COMPARE EFFECTIVE REPORTS OVER K

    comparison_report = compare_effective_reports_over_K(report_clique, report_hyper, label1="EDVW Clique", label2="Hyperwalk")
    ## save to file

    print('Comparison Report',comparison_report)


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
from typing import Any, Iterable, Optional, Union
def guess_neighbors_refine_all_trials_outlier_retention(
    Em,
    S_steps,
    Vpool,
    node_map,
    trial,
    K,
    alpha=0.5,
    seed=42,
    n_passes=5,
    pivot_strategy="cycle",
    early_stop=True,
    patience=1,
    report_trace=True,
    dedupe_by="set",

    # ---- retention knobs ----
    lambda_retention: float = 0.5,     # trade-off for retention term
    L_ret: int = 5,                    # retention horizon (>=2)
    weight_mode: str = "exp",          # {"linear","poly","exp"}
    weight_param: float = 1.2,         # base (exp>1) / p (poly>=1)
    retention_k_min: int = 1,          # mask early steps for retention sum
    retention_k_max: int = None,
    normalize_weights: bool = True,

    # ---- outlier-aware knobs (score-gap at K) ----
    gap_mode: str = "relative",        # {"relative","abs"}
    outlier_mu: float = 0.8,           # residual penalty weight
    ref_sample_size: int = 8000,       # cloud to fit y = a + b x
    ref_sample_seed: int = 777,
    eps: float = 1e-12,
    select_by: str = "objective",      # {"objective","score"}
):
    """
    Greedy + pivot refinement that MAXIMIZES:
        J(U) = λ * F_retention(U) + (1-λ) * [ score_K(U) - μ * max(0, gap_K(U) - (a+b*score_K(U))) ]

    where F_retention is computed on the induced subwalk over U with horizon L_ret and
    time weights (masked to k>=retention_k_min), and (a,b) is the fitted score–gap trend
    from a sampled cloud for the current preserved set at horizon K.
    """
    import random
    rng = random.Random(seed)

    # ---------- helpers ----------
    def _get_indexer(node_map):
        if callable(node_map): return lambda u: int(node_map(u))
        if hasattr(node_map, "get"): return lambda u: int(node_map[u])
        return lambda u: int(u)
    idx_of = _get_indexer(node_map)

    def score_at_K(nodes, K):
        S = S_steps[K - 1]
        sc = compute_hyperedge_scores([list(nodes)], S, node_map, methods=['js_generalized'])
        return float(sc['js_generalized'][0])

    def score_edge_last(nodes_tuple, S_last):
        sc = compute_hyperedge_scores([list(nodes_tuple)], S_last, node_map, methods=['js_generalized'])
        return float(sc['js_generalized'][0])

    def score_edge_over_k(nodes_tuple):
        out = []
        lt = list(nodes_tuple)
        for S in S_steps:
            sc = compute_hyperedge_scores([lt], S, node_map, methods=['js_generalized'])
            out.append(float(sc['js_generalized'][0]))
        return out

    # row-stochastic from S_steps[0]
    def _ensure_csr_rowstochastic(P_dense) -> sp.csr_matrix:
        P = sp.csr_matrix(np.asarray(P_dense, float))
        rs = np.asarray(P.sum(axis=1)).ravel()
        Dinv = sp.diags(1.0 / np.where(rs > 0, rs, 1.0))
        return (Dinv @ P).tocsr()

    P_rw = _ensure_csr_rowstochastic(S_steps[0])

    def _make_time_weights(Lh: int) -> np.ndarray:
        t = np.arange(Lh, dtype=float)
        if weight_mode == "linear":
            w = t; w[0] = 0.0
        elif weight_mode == "poly":
            p = float(weight_param); 
            if p < 1: raise ValueError("poly p>=1")
            w = t**p; w[0] = 0.0
        else:  # "exp"
            base = float(weight_param)
            if base <= 1.0: raise ValueError("exp base>1")
            w = np.power(base, t)
        if normalize_weights and w.sum() > 0:
            w = w / w.sum()
        return w

    def _mask_range(w: np.ndarray, k_min: int, k_max: Optional[int]) -> np.ndarray:
        w2 = w.copy()
        if k_min > 0: w2[:k_min] = 0.0
        if k_max is not None and k_max + 1 < len(w2): w2[k_max+1:] = 0.0
        s = w2.sum()
        return (w2 / s) if (normalize_weights and s > 0) else w2

    w_ret = _mask_range(_make_time_weights(L_ret), retention_k_min, retention_k_max)

    def F_retention(U_nodes: Iterable[Any], S_nodes: Iterable[Any]) -> float:
        U_list = list(U_nodes)
        if not U_list: return 0.0
        idxs = [idx_of(u) for u in U_list]
        pos  = {u: i for i, u in enumerate(U_list)}
        Sloc = [pos[u] for u in S_nodes if u in pos]
        if not Sloc: return 0.0
        Q = P_rw[idxs, :][:, idxs].tocsr()
        y = np.zeros(len(idxs)); y[Sloc] = 1.0/len(Sloc)
        total = 0.0
        for t in range(L_ret):
            total += w_ret[t] * float(y.sum())
            if t < L_ret-1:
                y = y @ Q
                if y.sum() <= 1e-15: break
        return total

    # fit y = a + b x on a sampled cloud for current preserved at horizon K
    def fit_line_score_gap_K(preserved, V_pool, num_missing, true_score_K, sample_size, seed_fit):
        if sample_size <= 2: return 0.0, 0.0
        np_rng = np.random.default_rng(seed_fit)
        X, Y = [], []
        Vcand = [v for v in V_pool if v not in preserved]
        seen = set(); tries = 0; max_tries = 10*sample_size
        while len(X) < sample_size and tries < max_tries:
            tries += 1
            pick = tuple(sorted(np_rng.choice(Vcand, size=num_missing, replace=False).tolist()))
            if pick in seen: continue
            seen.add(pick)
            U = tuple(preserved) + pick
            x = score_at_K(U, K)
            y_raw = abs(x - true_score_K)
            y = y_raw/(abs(x)+abs(true_score_K)+eps) if gap_mode=="relative" else y_raw
            X.append(x); Y.append(y)
        if len(X) < 3: return 0.0, 0.0
        X = np.asarray(X, float); Y = np.asarray(Y, float)
        A = np.vstack([np.ones_like(X), X]).T
        coef, _, _, _ = np.linalg.lstsq(A, Y, rcond=None)
        return float(coef[0]), float(coef[1])

    def penalized_objective(U_nodes, preserved, true_score_K, a, b):
        # retention
        F = F_retention(U_nodes, preserved)
        # score & gap at K
        x = score_at_K(U_nodes, K)
        gap_raw = abs(x - true_score_K)
        gap = gap_raw/(abs(x)+abs(true_score_K)+eps) if gap_mode=="relative" else gap_raw
        resid_pos = max(0.0, gap - (a + b*x))
        return lambda_retention*F + (1.0 - lambda_retention)*(x - outlier_mu*resid_pos), x, gap, resid_pos

    # ---------- normalize inputs ----------
    Em_list = list(Em)
    V_pool  = sorted(set(Vpool))
    m = len(Em_list)
    if m == 0: return [], 0

    num_preserve = max(1, int(alpha * m))
    num_missing  = m - num_preserve
    if num_missing <= 0:
        raise ValueError("alpha is too high; no nodes left to guess.")

    S_last = S_steps[-1]
    trials_out, seen_keys = [], set()
    num_duplicates_skipped = 0

    for trial_idx in range(trial):
        preserved_list = rng.sample(Em_list, num_preserve)
        target_missing = [x for x in Em_list if x not in preserved_list]
        true_edge = tuple(preserved_list + target_missing)

        # Fit line in this trial’s feasible space
        true_score_K = score_at_K(true_edge, K)
        a_hat, b_hat = fit_line_score_gap_K(
            preserved_list, V_pool, num_missing, true_score_K,
            ref_sample_size, ref_sample_seed + trial_idx
        )

        # ------- greedy fill under penalized objective (with retention) -------
        def greedy_fill(preserved, must_keep, need):
            chosen, used = list(must_keep), set(preserved) | set(must_keep)
            for _ in range(need):
                best_j, best_val = None, float("-inf")
                for j in V_pool:
                    if j in used: continue
                    cand = tuple(preserved + chosen + [j])
                    obj, x, g, r = penalized_objective(cand, preserved, true_score_K, a_hat, b_hat)
                    val = obj if select_by=="objective" else x
                    if val > best_val:
                        best_val, best_j = val, j
                if best_j is None: break
                chosen.append(best_j); used.add(best_j)
            return chosen

        guessed = greedy_fill(preserved_list, [], num_missing)
        completed = tuple(list(preserved_list) + guessed)

        best_score_last = score_edge_last(completed, S_last)
        best_obj_K, _, _, _ = penalized_objective(completed, preserved_list, true_score_K, a_hat, b_hat)
        best_score_curve = [best_score_last]
        best_objective_curve = [best_obj_K]

        trace = []
        if report_trace:
            trace.append({'pass':0,'pivot':None,'completed':completed,
                          'score_Slast':best_score_last,'objective_K':best_obj_K,
                          'fit_line':{'a':a_hat,'b':b_hat,'K':K,'gap_mode':gap_mode},
                          'accepted':True,'best_so_far_score':best_score_last,'best_so_far_obj':best_obj_K})

        no_improve = 0
        if pivot_strategy not in ("cycle","first"):
            raise ValueError("pivot_strategy must be 'cycle' or 'first'.")

        for p in range(1, n_passes+1):
            if not guessed:
                best_score_curve.append(best_score_curve[-1])
                best_objective_curve.append(best_objective_curve[-1])
                if report_trace:
                    trace.append({'pass':p,'pivot':None,'completed':completed,
                                  'score_Slast':best_score_last,'objective_K':best_obj_K,
                                  'accepted':False,'best_so_far_score':best_score_curve[-1],
                                  'best_so_far_obj':best_objective_curve[-1]})
                if early_stop: break
                continue

            pivot = guessed[(p-1)%len(guessed)] if pivot_strategy=="cycle" else guessed[0]
            must_keep = [pivot]
            need = max(0, num_missing - len(must_keep))

            new_guessed = greedy_fill(preserved_list, must_keep, need)
            new_completed = tuple(list(preserved_list) + new_guessed)

            new_score_last = score_edge_last(new_completed, S_last)
            new_obj_K, _, _, _ = penalized_objective(new_completed, preserved_list, true_score_K, a_hat, b_hat)

            improved = (new_obj_K > best_obj_K) if (select_by=="objective") else (new_score_last > best_score_last)
            if improved:
                guessed = list(new_guessed); completed = new_completed
                best_score_last = new_score_last; best_obj_K = new_obj_K; no_improve = 0
            else:
                no_improve += 1

            best_score_curve.append(max(best_score_curve[-1], new_score_last))
            best_objective_curve.append(max(best_objective_curve[-1], new_obj_K))

            if report_trace:
                trace.append({'pass':p,'pivot':pivot,'completed':new_completed,
                              'score_Slast':new_score_last,'objective_K':new_obj_K,
                              'accepted':bool(improved),'best_so_far_score':best_score_curve[-1],
                              'best_so_far_obj':best_objective_curve[-1]})

            if early_stop and no_improve >= patience:
                break

        # correctness + diagnostics
        correct = tuple(g for g in guessed if g in target_missing)
        correct_count = len(correct)
        denom = len(target_missing)
        correct_ratio = (correct_count / denom) if denom > 0 else 1.0

        score_over_k_pred = score_edge_over_k(completed)
        score_over_k_true = score_edge_over_k(true_edge)
        score_over_k_gap  = [t - p_ for t, p_ in zip(score_over_k_true, score_over_k_pred)]

        score_true_last = score_edge_last(true_edge, S_last)
        score_gap_best_vs_true = score_true_last - best_score_last
        score_gap_curve_best_vs_true = [score_true_last - s for s in best_score_curve]

        # dedupe
        key = (frozenset(preserved_list), frozenset(guessed)) if dedupe_by=="set" else (tuple(preserved_list), tuple(guessed))
        if key in seen_keys:
            num_duplicates_skipped += 1
            continue
        seen_keys.add(key)

        trials_out.append({
            'trial_number': trial_idx,
            'preserved': tuple(preserved_list),
            'guessed':   list(guessed),
            'completed': completed,
            'score':     best_score_last,
            'objective': best_obj_K,
            'target_missing': tuple(target_missing),
            'correct':   correct,
            'correct_count': int(correct_count),
            'correct_ratio': float(correct_ratio),

            'score_curve': best_score_curve,
            'objective_curve': best_objective_curve,

            'score_true_last': score_true_last,
            'score_gap_best_vs_true': score_gap_best_vs_true,
            'score_gap_curve_best_vs_true': score_gap_curve_best_vs_true,

            'score_over_k_pred': score_over_k_pred,
            'score_over_k_true': score_over_k_true,
            'score_over_k_gap':  score_over_k_gap,

            'fit_line': {'a': a_hat, 'b': b_hat, 'K': K, 'gap_mode': gap_mode},
        })

    return trials_out, num_duplicates_skipped

def guess_neighbors_refine_all_trials_outlier(
    Em,
    S_steps,
    Vpool,
    node_map,
    trial,
    K,
    alpha=0.5,
    seed=42,
    n_passes=5,
    pivot_strategy="cycle",     # "cycle" or "first"
    early_stop=True,
    patience=1,
    report_trace=True,
    dedupe_by="set",

    # ---- NEW: outlier-aware knobs ----
    gap_mode: str = "relative", # {"relative","abs"} gap to TRUE at K
    outlier_mu: float = 1.0,    # residual penalty weight (0 => disabled)
    ref_sample_size: int = 8000,# size of reference cloud to fit y=a+b x
    ref_sample_seed: int = 777, # seed for the cloud
    eps: float = 1e-12,         # numerical safety for "relative" gaps
    select_by: str = "objective"# {"objective","score"} acceptance criterion
):
    """
    Same API as guess_neighbors_refine_all_trials, but selection/refinement
    optimize a penalized objective at horizon K:

        objective_K(U) = score_K(U) - outlier_mu * max(0, gap_K(U) - (a + b*score_K(U)))

    where (a,b) fit the empirical score-gap trend from a sampled cloud of
    feasible completions for the current trial (same preserved set).
    RAW scores at S_last are still recorded for reporting.

    Returned trial dicts also include:
      - 'objective': best penalized objective at K
      - 'objective_curve': best-so-far objective over passes
      - 'fit_line': {'a': a, 'b': b, 'K': K, 'gap_mode': gap_mode}
    """
    import random, math
    import numpy as np

    rng = random.Random(seed)

    # --- helpers over S_steps ---
    def score_at_K(nodes, S_steps, node_map, K):
        S = S_steps[K - 1]
        sc = compute_hyperedge_scores([list(nodes)], S, node_map, methods=['js_generalized'])
        return float(sc['js_generalized'][0])

    def score_edge_last(nodes_tuple, S_last, node_map):
        sc = compute_hyperedge_scores([list(nodes_tuple)], S_last, node_map, methods=['js_generalized'])
        return float(sc['js_generalized'][0])

    def score_edge_over_k(nodes_tuple, S_steps, node_map):
        out = []
        lt = list(nodes_tuple)
        for S in S_steps:
            sc = compute_hyperedge_scores([lt], S, node_map, methods=['js_generalized'])
            out.append(float(sc['js_generalized'][0]))
        return out

    # --- residual penalty at K (relative or absolute gap) ---
    def fit_line_score_gap_K(preserved, V_pool, num_missing, true_score_K, S_steps, node_map,
                             sample_size, seed):
        """Sample 'sample_size' completions, compute (x=score_K, y=gap_K), fit y≈a+b x."""
        if sample_size <= 2:
            return 0.0, 0.0
        np_rng = np.random.default_rng(seed)
        X, Y = [], []
        Vcand = [v for v in V_pool if v not in preserved]
        seen = set()
        max_tries = 10 * sample_size
        tries = 0
        while len(X) < sample_size and tries < max_tries:
            tries += 1
            pick = tuple(sorted(np_rng.choice(Vcand, size=num_missing, replace=False).tolist()))
            if pick in seen:
                continue
            seen.add(pick)
            U = tuple(preserved) + pick
            x = score_at_K(U, S_steps, node_map, K)
            y_raw = abs(x - true_score_K)
            if gap_mode == "relative":
                denom = abs(x) + abs(true_score_K) + eps
                y = y_raw / denom
            else:
                y = y_raw
            X.append(x); Y.append(y)
        if len(X) < 3:
            return 0.0, 0.0
        X = np.asarray(X, float); Y = np.asarray(Y, float)
        A = np.vstack([np.ones_like(X), X]).T
        coef, _, _, _ = np.linalg.lstsq(A, Y, rcond=None)
        a, b = float(coef[0]), float(coef[1])
        return a, b

    def penalized_objective_K(nodes, true_score_K, a, b):
        """score_K - mu * positive_residual_K (residual = gap - (a + b*score))."""
        x = score_at_K(nodes, S_steps, node_map, K)
        gap_raw = abs(x - true_score_K)
        if gap_mode == "relative":
            gap = gap_raw / (abs(x) + abs(true_score_K) + eps)
        else:
            gap = gap_raw
        resid_pos = max(0.0, gap - (a + b * x))
        return x - outlier_mu * resid_pos, x, gap, resid_pos

    # Normalize inputs
    Em_list = list(Em)
    V_pool  = sorted(set(Vpool))
    m = len(Em_list)
    if m == 0:
        return [], 0

    num_preserve = max(1, int(alpha * m))
    num_missing  = m - num_preserve
    if num_missing <= 0:
        raise ValueError("alpha is too high; no nodes left to guess.")

    S_last = S_steps[-1]
    trials_out = []
    seen = set()
    num_duplicates_skipped = 0

    for trial_idx in range(trial):
        # preserved subset and TRUE edge
        preserved_list = rng.sample(Em_list, num_preserve)
        target_missing = [x for x in Em_list if x not in preserved_list]
        true_edge = tuple(preserved_list + target_missing)

        # --- fit reference line y = a + b x in this trial's feasible space (at K) ---
        true_score_K = score_at_K(true_edge, S_steps, node_map, K)
        a_hat, b_hat = (0.0, 0.0)
        if outlier_mu > 0:
            a_hat, b_hat = fit_line_score_gap_K(
                preserved=preserved_list,
                V_pool=V_pool,
                num_missing=num_missing,
                true_score_K=true_score_K,
                S_steps=S_steps,
                node_map=node_map,
                sample_size=ref_sample_size,
                seed=ref_sample_seed + trial_idx,
            )

        # -------- initial greedy fill (maximize penalized objective at K) --------
        def greedy_fill(preserved, must_keep, need, S_steps, V_pool, node_map, K):
            chosen = list(must_keep)
            used = set(preserved) | set(must_keep)
            for _ in range(need):
                best_j, best_val = None, float("-inf")
                for j in V_pool:
                    if j in used:
                        continue
                    cand_edge = preserved + chosen + [j]
                    obj, x, g, r = penalized_objective_K(cand_edge, true_score_K, a_hat, b_hat)
                    val = obj if select_by == "objective" else x
                    if val > best_val:
                        best_val, best_j = val, j
                if best_j is None:
                    break
                chosen.append(best_j)
                used.add(best_j)
            return chosen

        guessed = greedy_fill(
            preserved=preserved_list,
            must_keep=[],
            need=num_missing,
            S_steps=S_steps,
            V_pool=V_pool,
            node_map=node_map,
            K=K,
        )
        completed = tuple(list(preserved_list) + guessed)

        # base metrics
        best_score_last = score_edge_last(completed, S_last, node_map)
        best_obj_K, _, _, _ = penalized_objective_K(completed, true_score_K, a_hat, b_hat)

        # curves
        best_score_curve = [best_score_last]
        best_objective_curve = [best_obj_K]

        trace = []
        if report_trace:
            trace.append({
                'pass': 0,
                'pivot': None,
                'completed': completed,
                'score_Slast': best_score_last,
                'objective_K': best_obj_K,
                'accepted': True,
                'best_so_far_score': best_score_last,
                'best_so_far_obj': best_obj_K,
                'fit_line': {'a': a_hat, 'b': b_hat, 'K': K, 'gap_mode': gap_mode},
            })

        # -------- refinement passes (pivoted re-greedy under same objective) --------
        no_improve_passes = 0
        if pivot_strategy not in ("cycle", "first"):
            raise ValueError("pivot_strategy must be 'cycle' or 'first'.")

        for p in range(1, n_passes + 1):
            if not guessed:
                best_score_curve.append(best_score_curve[-1])
                best_objective_curve.append(best_objective_curve[-1])
                if report_trace:
                    trace.append({
                        'pass': p, 'pivot': None, 'completed': completed,
                        'score_Slast': best_score_last,
                        'objective_K': best_obj_K,
                        'accepted': False,
                        'best_so_far_score': best_score_curve[-1],
                        'best_so_far_obj': best_objective_curve[-1],
                    })
                if early_stop:
                    break
                continue

            pivot = guessed[(p - 1) % len(guessed)] if pivot_strategy == "cycle" else guessed[0]
            must_keep = [pivot]
            need = max(0, num_missing - len(must_keep))

            new_guessed = greedy_fill(
                preserved=preserved_list,
                must_keep=must_keep,
                need=need,
                S_steps=S_steps,
                V_pool=V_pool,
                node_map=node_map,
                K=K
            )
            new_completed = tuple(list(preserved_list) + new_guessed)

            new_score_last = score_edge_last(new_completed, S_last, node_map)
            new_obj_K, _, _, _ = penalized_objective_K(new_completed, true_score_K, a_hat, b_hat)

            improved = (new_obj_K > best_obj_K) if (select_by == "objective") else (new_score_last > best_score_last)
            if improved:
                guessed = list(new_guessed)
                completed = new_completed
                best_score_last = new_score_last
                best_obj_K = new_obj_K
                no_improve_passes = 0
            else:
                no_improve_passes += 1

            best_score_curve.append(max(best_score_curve[-1], new_score_last))
            best_objective_curve.append(max(best_objective_curve[-1], new_obj_K))

            if report_trace:
                trace.append({
                    'pass': p,
                    'pivot': pivot,
                    'completed': new_completed,
                    'score_Slast': new_score_last,
                    'objective_K': new_obj_K,
                    'accepted': bool(improved),
                    'best_so_far_score': best_score_curve[-1],
                    'best_so_far_obj': best_objective_curve[-1],
                })

            if early_stop and no_improve_passes >= patience:
                break

        # correctness stats
        correct = tuple(g for g in guessed if g in target_missing)
        correct_count = len(correct)
        denom = len(target_missing)
        correct_ratio = (correct_count / denom) if denom > 0 else 1.0

        # per-k curves for FINAL predicted vs TRUE (for diagnostics)
        score_over_k_pred = score_edge_over_k(completed, S_steps, node_map)
        score_over_k_true = score_edge_over_k(true_edge,   S_steps, node_map)
        score_over_k_gap  = [t - p for t, p in zip(score_over_k_true, score_over_k_pred)]

        # GAP vs TRUE at S_last (your legacy metrics)
        score_true_last = score_edge_last(true_edge, S_last, node_map)
        score_gap_best_vs_true = score_true_last - best_score_last
        score_gap_curve_best_vs_true = [score_true_last - s for s in best_score_curve]

        # dedupe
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
            'score':     best_score_last,                    # best raw score at S_last
            'objective': best_obj_K,                        # best penalized objective at K
            'target_missing': tuple(target_missing),
            'correct':   correct,
            'correct_count': int(correct_count),
            'correct_ratio': float(correct_ratio),

            # curves
            'score_curve': best_score_curve,
            'objective_curve': best_objective_curve,

            # GAP vs TRUE (legacy)
            'score_true_last': score_true_last,
            'score_gap_best_vs_true': score_gap_best_vs_true,
            'score_gap_curve_best_vs_true': score_gap_curve_best_vs_true,

            # Per-k scores for final edges
            'score_over_k_pred': score_over_k_pred,
            'score_over_k_true': score_over_k_true,
            'score_over_k_gap':  score_over_k_gap,

            # Fitted trend
            'fit_line': {'a': a_hat, 'b': b_hat, 'K': K, 'gap_mode': gap_mode},

            **({'trace': trace} if report_trace else {})
        })

    return trials_out, num_duplicates_skipped
from collections import defaultdict, Counter
import math

def _mean_std_ci(xs, conf=0.95):
    xs = [float(x) for x in xs]
    n = len(xs)
    if n == 0:
        return dict(mean=float("nan"), std=float("nan"), moe=float("nan"), ci=(float("nan"), float("nan")), n=0, conf=conf)
    m = sum(xs)/n
    if n == 1:
        return dict(mean=m, std=0.0, moe=0.0, ci=(m, m), n=1, conf=conf)
    var = sum((x-m)**2 for x in xs)/(n-1)
    sd = math.sqrt(var)
    z = 1.96 if abs(conf-0.95) < 1e-9 else 1.96  # simple
    moe = z * sd / math.sqrt(n)
    return dict(mean=m, std=sd, moe=moe, ci=(m-moe, m+moe), n=n, conf=conf)

def summarize_rank_trials(trials, conf=0.95):
    out = {}

    # discover all K’s that appear
    Ks = sorted({k for t in trials for k in (t.get('metrics_topk') or {}).keys()})

    # global counters
    n_trials = len(trials)
    out['n_trials'] = n_trials

    # correct_ratio
    out['correct_ratio'] = _mean_std_ci([t.get('correct_ratio', float('nan')) for t in trials if 'correct_ratio' in t], conf)

    # MRR & MAP
    out['MRR'] = _mean_std_ci([t.get('metrics_mrr') for t in trials if 'metrics_mrr' in t], conf)
    out['MAP'] = _mean_std_ci([t.get('metrics_map') for t in trials if 'metrics_map' in t], conf)

    # best/avg rank of true items per trial (lower is better)
    best_true_ranks = []
    avg_true_ranks = []
    for t in trials:
        ranks = t.get('ranking_ranks_true') or {}
        if ranks:
            rs = list(ranks.values())
            best_true_ranks.append(min(rs))
            avg_true_ranks.append(sum(rs)/len(rs))
    out['best_true_rank'] = _mean_std_ci(best_true_ranks, conf)
    out['avg_true_rank']  = _mean_std_ci(avg_true_ranks, conf)

    # per-K aggregates
    perK = {}
    for K in Ks:
        # collect per-trial metrics
        hits_list, rec_list, prec_list, ndcg_list = [], [], [], []
        denom_sum = 0  # sum of #relevant (|target_missing|)
        hits_sum  = 0  # micro hits
        trials_withK = 0
        any_hit = 0

        for t in trials:
            mt = (t.get('metrics_topk') or {}).get(K)
            if not mt:
                continue
            trials_withK += 1
            h = mt.get('hits', 0)
            r = mt.get('recall', 0.0)
            p = mt.get('precision', 0.0)
            d = mt.get('ndcg', 0.0)

            hits_list.append(h)
            rec_list.append(r)
            prec_list.append(p)
            ndcg_list.append(d)

            hits_sum += h
            denom_sum += len(t.get('target_missing', []))
            if h > 0:
                any_hit += 1

        # macro (simple mean of per-trial values)
        macro = {
            'hits': _mean_std_ci(hits_list, conf),
            'recall': _mean_std_ci(rec_list, conf),
            'precision': _mean_std_ci(prec_list, conf),
            'ndcg': _mean_std_ci(ndcg_list, conf),
        }

        # micro (pooled)
        micro = {}
        if trials_withK > 0:
            micro['hits'] = hits_sum
            micro['precision'] = hits_sum / (K * trials_withK)
            micro['recall'] = (hits_sum / denom_sum) if denom_sum > 0 else float('nan')
            micro['ndcg_mean'] = sum(ndcg_list)/trials_withK if ndcg_list else float('nan')
            micro['any_hit_rate'] = any_hit / trials_withK
            micro['trials'] = trials_withK
        else:
            micro = {'hits': 0, 'precision': float('nan'), 'recall': float('nan'),
                     'ndcg_mean': float('nan'), 'any_hit_rate': float('nan'), 'trials': 0}

        perK[K] = {'macro': macro, 'micro': micro}

    out['perK'] = perK
    return out

def pretty_print_summary(summary):
    n = summary['n_trials']
    def fmt(stat): 
        m, moe = stat['mean'], stat['moe']
        return f"{m:.3f} ± {moe:.3f} (n={stat['n']})"

    print(f"# Trials: {n}")
    if 'correct_ratio' in summary:
        print(f"Correct ratio (macro): {fmt(summary['correct_ratio'])}")
    if 'MRR' in summary:
        print(f"MRR (macro): {fmt(summary['MRR'])}")
    if 'MAP' in summary:
        print(f"MAP (macro): {fmt(summary['MAP'])}")
    if 'best_true_rank' in summary:
        print(f"Best true rank ↓ (macro): {fmt(summary['best_true_rank'])}")
    if 'avg_true_rank' in summary:
        print(f"Avg true rank ↓ (macro):  {fmt(summary['avg_true_rank'])}")

    print("\nPer-K metrics")
    for K, block in summary['perK'].items():
        M = block['macro']; μ = block['micro']
        print(f"\n  @K={K}  (trials={μ['trials']})")
        print(f"    Macro  hits: {fmt(M['hits'])} | recall: {fmt(M['recall'])} | precision: {fmt(M['precision'])} | ndcg: {fmt(M['ndcg'])}")
        print(f"    Micro  hits: {μ['hits']} | recall: {μ['recall']:.3f} | precision: {μ['precision']:.3f} | ndcg_mean: {μ['ndcg_mean']:.3f} | any_hit_rate: {μ['any_hit_rate']:.3f}")

def guess_neighbors_refine_all_trials_rank(
    Em,
    S_steps,
    Vpool,
    node_map,
    trial,
    K,
    alpha=0.5,
    seed=42,
    n_passes=5,
    pivot_strategy="cycle",   # "cycle" or "first"
    early_stop=True,
    patience=1,
    report_trace=True,
    dedupe_by="set",          # "set" (order-independent) or "ordered"

    # --- NEW: ranking & metrics knobs ---
    metrics_topk=(1, 3, 5, 10),       # K-values for Hits/Recall/Precision/NDCG
    rank_strategy="greedy-completion",# {"greedy-completion","marginal"}
    mix_over_k=False,                 # if True, average scores across all steps up to K
    mix_weights=None,                 # optional list/np.array of length K for weighted mix
    score_method="js_generalized",    # passed into compute_hyperedge_scores
):
    """
    Iterative refinement with FULL-CANDIDATE RANKING and ranking metrics.

    What changed vs your previous version:
    1) Before refinement, we compute a ranking of *all* candidate nodes (Vpool \ preserved).
       - 'greedy-completion': for each candidate j, we *fix j*, then greedy-fill the remaining
         (num_missing-1) slots and score the completed hyperedge. This is robust because each
         candidate is evaluated at the final target cardinality.
       - 'marginal': we score the partial hyperedge preserved + {j} directly (fast, but cardinality
         effects can bias scales).

       Optionally, we can mix scores across steps (1..K) via simple/weighted average.

    2) Initial 'guessed' list is the top 'num_missing' from the ranking (instead of a single greedy build).

    3) We compute standard ranking metrics against the ground-truth set of missing nodes:
       - Hits@K (count of relevant in top-K)
       - Recall@K = hits@K / |target_missing|
       - Precision@K = hits@K / K
       - MRR (first relevant’s reciprocal rank)
       - MAP (average precision for multi-relevant)
       - NDCG@K (binary relevance; DCG/log2 with ideal DCG from perfect ranking)

    Returns:
        (trials_out, num_duplicates_skipped)
        Each trial dict extends your fields with:
            'ranking_list':      [(node, score), ...] sorted desc
            'ranking_ranks_true': {true_node: rank_1based, ...}
            'metrics_topk':       {K: {'hits': int, 'recall': float, 'precision': float, 'ndcg': float}, ...}
            'metrics_mrr':        float
            'metrics_map':        float
    """
    import random
    from math import log2

    rng = random.Random(seed)

    # ---------------------- helpers ---------------------- #
    def _score_edge(S_like, nodes_tuple):
        scored = compute_hyperedge_scores([list(nodes_tuple)], S_like, node_map, methods=[score_method])
        return float(scored[score_method][0])

    def _score_edge_over_steps(nodes_tuple):
        # returns list of length K (1..K) of per-step scores
        vals = []
        for S in S_steps[:K]:  # safety if S_steps longer than K
            scored = compute_hyperedge_scores([list(nodes_tuple)], S, node_map, methods=[score_method])
            vals.append(float(scored[score_method][0]))
        return vals

    def _mix_scores(vals):
        # simple or weighted average over steps
        if not mix_over_k:
            return vals[-1]  # last step only
        if mix_weights is None:
            return sum(vals) / len(vals)
        # weighted
        w = list(mix_weights)
        if len(w) != len(vals):
            raise ValueError("mix_weights length must equal number of steps mixed.")
        sw = sum(w)
        if sw == 0:
            return 0.0
        return sum(v * ww for v, ww in zip(vals, w)) / sw

    def greedy_fill(preserved, must_keep, need, S_steps, V_pool, K_local):
        chosen = list(must_keep)
        used = set(preserved) | set(must_keep)
        for _ in range(need):
            best_j, best_s = None, float("-inf")
            # ranking may want the same horizon as refinement selection; we use S_steps[:K_local]
            for j in V_pool:
                if j in used:
                    continue
                cand = preserved + chosen + [j]
                # score this candidate at chosen mixing policy
                vals = _score_edge_over_steps(tuple(cand))
                s = _mix_scores(vals)
                if s > best_s:
                    best_s, best_j = s, j
            if best_j is None:
                break
            chosen.append(best_j)
            used.add(best_j)
        return chosen

    def _rank_all_candidates(preserved, num_missing, V_pool):
        """Return sorted list [(node, score), ...] by chosen rank_strategy."""
        cand_nodes = [j for j in V_pool if j not in set(preserved)]
        out = []

        if rank_strategy == "greedy-completion":
            # fix candidate j, then greedy-fill the rest to full size and score the completed edge
            for j in cand_nodes:
                fill = greedy_fill(preserved, [j], max(0, num_missing - 1), S_steps, V_pool, K)
                completed = tuple(preserved + fill)
                vals = _score_edge_over_steps(completed)
                score = _mix_scores(vals)
                out.append((j, score))
        elif rank_strategy == "marginal":
            # score preserved + {j} without filling to the target cardinality
            for j in cand_nodes:
                vals = _score_edge_over_steps(tuple(preserved + [j]))
                score = _mix_scores(vals)
                out.append((j, score))
        else:
            raise ValueError("rank_strategy must be {'greedy-completion','marginal'}")

        # stable sort: by score desc, then by node id for determinism
        out.sort(key=lambda x: (-x[1], x[0]))
        return out

    def _ranks_and_metrics(ranking_list, target_missing, topk):
        """Compute classic ranking metrics for a *multi-relevant* query."""
        gt = set(target_missing)
        # ranks (1-based) of each relevant item
        pos = {node: idx+1 for idx, (node, _) in enumerate(ranking_list)}
        ranks_true = {t: pos.get(t, None) for t in gt}

        # helper: DCG with binary gains
        def dcg_at_k(k):
            score = 0.0
            for i, (node, _) in enumerate(ranking_list[:k], start=1):
                rel = 1.0 if node in gt else 0.0
                if rel > 0:
                    score += rel / log2(i + 1.0)
            return score

        # ideal DCG
        def idcg_at_k(k):
            # at most |gt| ones can appear ideally in top-k
            m = min(k, len(gt))
            return sum(1.0 / log2(i + 1.0) for i in range(1, m + 1))

        # MRR (first relevant)
        finite_ranks = [r for r in ranks_true.values() if r is not None]
        if len(finite_ranks) == 0:
            mrr = 0.0
        else:
            mrr = 1.0 / min(finite_ranks)

        # MAP for multiple relevant items (binary relevance)
        # AP = mean over relevant of Precision@rank_of_that_relevant
        def precision_at_k(k):
            hits = sum(1 for node, _ in ranking_list[:k] if node in gt)
            return hits / max(1, k)

        ap_terms = []
        for t, r in ranks_true.items():
            if r is not None:
                ap_terms.append(precision_at_k(r))
        map_ = (sum(ap_terms) / len(gt)) if len(gt) > 0 else 1.0

        # Hits/Recall/Precision/NDCG at requested K
        metrics_k = {}
        for k in topk:
            kk = min(k, len(ranking_list))
            hits_k = sum(1 for node, _ in ranking_list[:kk] if node in gt)
            recall_k = hits_k / max(1, len(gt))
            precision_k = hits_k / max(1, kk)
            ndcg_k = 0.0
            idcg_k = idcg_at_k(kk)
            if idcg_k > 0:
                ndcg_k = dcg_at_k(kk) / idcg_k
            metrics_k[k] = {
                'hits': int(hits_k),
                'recall': float(recall_k),
                'precision': float(precision_k),
                'ndcg': float(ndcg_k),
            }

        return ranks_true, metrics_k, float(mrr), float(map_)

    # ---------------------- normalize inputs ---------------------- #
    Em_list = list(Em)
    V_pool  = sorted(set(Vpool))

    m = len(Em_list)
    if m == 0:
        return [], 0

    num_preserve = max(1, int(alpha * m))
    num_missing  = m - num_preserve
    if num_missing <= 0:
        raise ValueError("alpha is too high; no nodes left to guess.")

    trials_out = []
    seen = set()
    num_duplicates_skipped = 0

    # ---------------------- main loop ---------------------- #
    for trial_idx in range(trial):
        # preserved subset
        preserved_list = rng.sample(Em_list, num_preserve)
        target_missing = [x for x in Em_list if x not in preserved_list]
        true_edge = tuple(preserved_list + target_missing)

        # 1) FULL CANDIDATE RANKING
        ranking_list = _rank_all_candidates(preserved_list, num_missing, V_pool)

        # initial guess = top num_missing from ranking
        guessed = [node for node, _ in ranking_list[:num_missing]]
        completed = tuple(list(preserved_list) + guessed)

        # compute ranks & metrics against target_missing
        ranks_true, metrics_k, mrr, map_ = _ranks_and_metrics(ranking_list, target_missing, metrics_topk)

        # 2) REFINEMENT PASSES (same as your original, starting from ranked init)
        trace = []
        S_last = S_steps[min(K, len(S_steps)) - 1]
        best_score = _score_edge(S_last, completed)
        best_score_curve = [best_score]

        if report_trace:
            trace.append({
                'pass': 0, 'pivot': None, 'completed': completed, 'score': best_score,
                'accepted': True, 'best_so_far': best_score
            })

        no_improve_passes = 0
        if pivot_strategy not in ("cycle", "first"):
            raise ValueError("pivot_strategy must be 'cycle' or 'first'.")

        for p in range(1, n_passes + 1):
            if not guessed:
                best_score_curve.append(best_score_curve[-1])
                if report_trace:
                    trace.append({
                        'pass': p, 'pivot': None, 'completed': completed,
                        'score': best_score, 'accepted': False, 'best_so_far': best_score_curve[-1]
                    })
                if early_stop:
                    break
                continue

            pivot = guessed[(p - 1) % len(guessed)] if pivot_strategy == "cycle" else guessed[0]
            must_keep = [pivot]
            need = max(0, num_missing - len(must_keep))

            new_guessed = greedy_fill(
                preserved=preserved_list,
                must_keep=must_keep,
                need=need,
                S_steps=S_steps,
                V_pool=V_pool,
                K_local=K
            )
            new_completed = tuple(list(preserved_list) + new_guessed)
            new_score = _score_edge(S_last, new_completed)

            improved = new_score > best_score
            if improved:
                guessed = list(new_guessed)
                completed = new_completed
                best_score = new_score
                no_improve_passes = 0
            else:
                no_improve_passes += 1

            best_score_curve.append(max(best_score_curve[-1], new_score))

            if report_trace:
                trace.append({
                    'pass': p, 'pivot': pivot, 'completed': new_completed,
                    'score': new_score, 'accepted': bool(improved),
                    'best_so_far': best_score_curve[-1],
                })

            if early_stop and no_improve_passes >= patience:
                break

        # correctness stats (kept from your version)
        correct = tuple(g for g in guessed if g in target_missing)
        correct_count = len(correct)
        denom = len(target_missing)
        correct_ratio = (correct_count / denom) if denom > 0 else 1.0

        # per-k curves for FINAL predicted vs TRUE (for diagnostics)
        def _score_edge_over_k(nodes_tuple, S_steps_local):
            out = []
            lt = list(nodes_tuple)
            for S in S_steps_local[:K]:
                scored = compute_hyperedge_scores([lt], S, node_map, methods=[score_method])
                out.append(float(scored[score_method][0]))
            return out

        score_over_k_pred = _score_edge_over_k(completed, S_steps)
        score_over_k_true = _score_edge_over_k(true_edge,   S_steps)
        score_over_k_gap  = [t - p for t, p in zip(score_over_k_true, score_over_k_pred)]

        score_true_last = _score_edge(S_last, true_edge)
        score_gap_best_vs_true = score_true_last - best_score
        score_gap_curve_best_vs_true = [score_true_last - s for s in best_score_curve]

        # dedup (same as your logic)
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
            'score':     best_score,
            'target_missing': tuple(target_missing),
            'correct':   correct,
            'correct_count': int(correct_count),
            'correct_ratio': float(correct_ratio),

            # evolution & gaps
            'score_curve': best_score_curve,
            'score_true_last': score_true_last,
            'score_gap_best_vs_true': score_gap_best_vs_true,
            'score_gap_curve_best_vs_true': score_gap_curve_best_vs_true,

            # per-k final edges
            'score_over_k_pred': score_over_k_pred,
            'score_over_k_true': score_over_k_true,
            'score_over_k_gap':  score_over_k_gap,

            # --- NEW: full ranking & metrics ---
            'ranking_list': ranking_list,                # [(node, score), ...] desc
            'ranking_ranks_true': ranks_true,            # {true_node: rank_1based or None}
            'metrics_topk': metrics_k,                   # {K: {...}}
            'metrics_mrr': mrr,
            'metrics_map': map_,

            **({'trace': trace} if report_trace else {})
        })

    return trials_out, num_duplicates_skipped

def guess_neighbors_retention_all_trials_rank(
    Em,
    S_steps,                 # sequence/array of step matrices; S_steps[k] ~ P^{k+1}
    Vpool,
    node_map,                # node_id -> matrix index (0..n-1) OR callable
    trial,
    alpha: float = 0.5,
    L: int = 5,              # horizon (we will use min(L, len(S_steps)))
    seed: int = 42,

    # ---- time weighting over k = 1..L (score & retention sides) ----
    weight_mode: str = "exp",     # {"linear","poly","exp","custom"}
    weight_param: float = 1.2,    # exp: base>1;  poly: p>=1
    time_weights=None,            # if "custom": sequence of length L
    normalize_weights: bool = True,

    # ---- joint objective knobs ----
    method_score: str = "js_generalized",   # passed to compute_hyperedge_scores
    lambda_retention: float = 0.5,          # trade-off λ in [0,1]; 0=only score, 1=only retention
    share_weights: bool = True,             # if False, you can set separate weights via tail_mode

    # ---- inline tail emphasis from gap(true, pred) ----
    tail_mode: str = "none",                # {"none","auto_gap_true_pred"}
    tail_k_min: int = 3,                    # start emphasizing from this k (1-based)
    tail_transform: str = "softplus",       # {"relu","softplus"} for gap -> weight mapping
    tail_eps: float = 1e-9,

    # ---- ranking & refinement ----
    metrics_topk=(1, 3, 5, 10),
    rank_strategy: str = "greedy-completion",  # {"greedy-completion","marginal"}
    n_passes: int = 0,                     # optional refinement passes after ranked init
    pivot_strategy: str = "cycle",         # "cycle" or "first"
    early_stop: bool = True,
    patience: int = 1,
    dedupe_by: str = "set",                # "set" (order-independent) or "ordered"
    report_trace: bool = True,
):
    """
    Rank-all + metrics + retention-based objective.

    Joint score for a candidate COMPLETED hyperedge e (at cardinality |preserved|+num_missing):
        J(e) = (1 - λ) * ScoreMix(e) + λ * RetentionMix(e)

    where each mix aggregates k=1..L:
        ScoreMix(e)     = sum_k w_k^S * score_k(e)
        RetentionMix(e) = sum_k w_k^R * retention_k(e)

    - score_k(e): compute_hyperedge_scores([e], S_steps[k-1], node_map, methods=[method_score])
    - retention_k(e): fraction of random-walk mass retained inside e after k steps:
            retention_k(e) = (1/|e|) * sum_{i in e} sum_{j in e} P^k[i,j]
      where P^k = S_steps[k-1] (assumed row-stochastic).

    Time-weights:
      * If weight_mode != "custom", base weights are built and (optionally) normalized.
      * If tail_mode == "auto_gap_true_pred", we compute a per-trial tail vector from the
        score gap_k = score_k(true) - score_k(pred_init). For k >= tail_k_min, we upweight
        k by f(gap_k) where f is ReLU or softplus. These "tail" weights are then normalized
        and used as w^S (and, if share_weights=True, also as w^R).

    Ranking:
      * "greedy-completion": fix candidate j, greedily fill remaining slots to full size by J(·),
        then rank candidates by J of that completed edge. Robust, but heavier.
      * "marginal": rank candidate j by J on the partial edge preserved + {j}. Faster, but may
        miscalibrate across sizes.

    Outputs (per trial; backward-compatible fields preserved):
      - 'ranking_list'           : [(node, joint_score), ...] sorted desc
      - 'ranking_ranks_true'     : {true_node: rank_1based or None}
      - 'metrics_topk'           : {K: {'hits','recall','precision','ndcg'}}
      - 'metrics_mrr', 'metrics_map'
      - plus your fields: guessed, completed, correct_ratio, score curves, gaps, etc.
    """
    import random
    from math import log2

    rng = random.Random(seed)

    # ---------------- utilities ---------------- #
    def _as_index(u):
        return node_map(u) if callable(node_map) else node_map[u]

    def _build_base_weights(L_eff):
        if time_weights is not None and weight_mode == "custom":
            w = list(time_weights)
            if len(w) != L_eff:
                raise ValueError("custom time_weights must have length L.")
        else:
            if weight_mode == "exp":
                # w_k ∝ (weight_param)^(k-1), k=1..L
                w = [weight_param ** (k - 1) for k in range(1, L_eff + 1)]
            elif weight_mode == "poly":
                # w_k ∝ k^p
                p = max(1.0, float(weight_param))
                w = [float(k ** p) for k in range(1, L_eff + 1)]
            elif weight_mode == "linear":
                w = [float(k) for k in range(1, L_eff + 1)]
            else:
                # default uniform
                w = [1.0] * L_eff
        if normalize_weights:
            s = sum(w)
            w = [wk / s if s > 0 else 0.0 for wk in w]
        return w

    def _score_edge_k(edge_nodes, k_idx):
        S_k = S_steps[k_idx]
        val = compute_hyperedge_scores([list(edge_nodes)], S_k, node_map, methods=[method_score])
        return float(val[method_score][0])

    def _score_edge_over_k(edge_nodes, L_eff):
        return [_score_edge_k(edge_nodes, k-1) for k in range(1, L_eff + 1)]

    def _retention_k(edge_nodes, k_idx):
        S_k = S_steps[k_idx]
        idx = [_as_index(u) for u in edge_nodes]
        # average (over starts in e) probability of being in e after k
        # = (1/|e|) * sum_i sum_j S_k[i,j], with i,j restricted to e
        # Note: works for dense or csr (supports slicing/advanced indexing if dense).
        tot = 0.0
        for ii in idx:
            row = S_k[ii]
            # row may be sparse; handle both
            if hasattr(row, "toarray"):
                row = row.toarray().ravel()
            tot += float(sum(row[jj] for jj in idx))
        return tot / max(1, len(idx))

    def _retention_over_k(edge_nodes, L_eff):
        return [_retention_k(edge_nodes, k-1) for k in range(1, L_eff + 1)]

    def _mix(vals, weights):
        return sum(v * w for v, w in zip(vals, weights))

    def _joint(edge_nodes, wS, wR, L_eff):
        s_vals = _score_edge_over_k(edge_nodes, L_eff)
        r_vals = _retention_over_k(edge_nodes, L_eff)
        score_mix = _mix(s_vals, wS)
        reten_mix = _mix(r_vals, wR)
        return (1 - lambda_retention) * score_mix + lambda_retention * reten_mix, s_vals, r_vals

    def _make_tail_from_gap(gap_vals, L_eff):
        # Emphasize tail k >= tail_k_min based on positive gaps
        out = [0.0] * L_eff
        for k in range(1, L_eff + 1):
            g = gap_vals[k - 1]
            if k >= max(1, tail_k_min):
                if tail_transform == "relu":
                    out[k - 1] = g if g > 0 else 0.0
                else:
                    # softplus(g) = log(1 + e^g) ~ max(g,0) but smooth
                    out[k - 1] = __softplus(g)
            else:
                out[k - 1] = 0.0
        s = sum(out)
        if s <= tail_eps:
            # fallback to uniform tail over k >= tail_k_min
            out = [1.0 if k >= max(1, tail_k_min) else 0.0 for k in range(1, L_eff + 1)]
            s = sum(out)
        return [x / s for x in out]

    def __softplus(x):
        # stable-ish softplus
        if x > 20:
            return x  # approx
        if x < -20:
            return 0.0
        from math import log, exp
        return log(1.0 + exp(x))

    def _rank_candidates(preserved, num_missing, wS, wR, L_eff, V_pool_local):
        cand_nodes = [j for j in V_pool_local if j not in set(preserved)]
        out = []
        if rank_strategy == "greedy-completion":
            for j in cand_nodes:
                fill = _greedy_fill(preserved, [j], max(0, num_missing - 1), wS, wR, L_eff, V_pool_local)
                comp = tuple(preserved + fill)
                jscore, _, _ = _joint(comp, wS, wR, L_eff)
                out.append((j, jscore))
        elif rank_strategy == "marginal":
            for j in cand_nodes:
                comp = tuple(preserved + [j])
                jscore, _, _ = _joint(comp, wS, wR, L_eff)
                out.append((j, jscore))
        else:
            raise ValueError("rank_strategy must be {'greedy-completion','marginal'}")
        out.sort(key=lambda x: (-x[1], x[0]))
        return out

    def _greedy_fill(preserved, must_keep, need, wS, wR, L_eff, V_pool_local):
        chosen = list(must_keep)
        used = set(preserved) | set(must_keep)
        for _ in range(need):
            best_j, best_s = None, float("-inf")
            for j in V_pool_local:
                if j in used:
                    continue
                cand = tuple(preserved + chosen + [j])
                val, _, _ = _joint(cand, wS, wR, L_eff)
                if val > best_s:
                    best_s, best_j = val, j
            if best_j is None:
                break
            chosen.append(best_j)
            used.add(best_j)
        return chosen

    def _ranks_and_metrics(ranking_list, target_missing, topk):
        gt = set(target_missing)
        pos = {node: idx + 1 for idx, (node, _) in enumerate(ranking_list)}
        ranks_true = {t: pos.get(t, None) for t in gt}

        def dcg_at_k(k):
            s = 0.0
            for i, (node, _) in enumerate(ranking_list[:k], start=1):
                if node in gt:
                    s += 1.0 / log2(i + 1.0)
            return s

        def idcg_at_k(k):
            m = min(k, len(gt))
            return sum(1.0 / log2(i + 1.0) for i in range(1, m + 1))

        finite = [r for r in ranks_true.values() if r is not None]
        mrr = 0.0 if not finite else 1.0 / min(finite)

        def precision_at_k(k):
            hits = sum(1 for node, _ in ranking_list[:k] if node in gt)
            return hits / max(1, k)

        ap_terms = []
        for t, r in ranks_true.items():
            if r is not None:
                ap_terms.append(precision_at_k(r))
        map_ = (sum(ap_terms) / len(gt)) if len(gt) > 0 else 1.0

        metrics_k = {}
        for k in topk:
            kk = min(k, len(ranking_list))
            hits_k = sum(1 for node, _ in ranking_list[:kk] if node in gt)
            recall_k = hits_k / max(1, len(gt))
            precision_k = hits_k / max(1, kk)
            ndcg_k = 0.0
            idcg_k = idcg_at_k(kk)
            if idcg_k > 0:
                ndcg_k = dcg_at_k(kk) / idcg_k
            metrics_k[k] = {
                'hits': int(hits_k),
                'recall': float(recall_k),
                'precision': float(precision_k),
                'ndcg': float(ndcg_k),
            }
        return ranks_true, metrics_k, float(mrr), float(map_)

    # ---------------- setup ---------------- #
    Em_list = list(Em)
    V_pool  = sorted(set(Vpool))
    m = len(Em_list)
    if m == 0:
        return [], 0

    num_preserve = max(1, int(alpha * m))
    num_missing  = m - num_preserve
    if num_missing <= 0:
        raise ValueError("alpha is too high; no nodes left to guess.")

    L_eff = max(1, min(L, len(S_steps)))

    # base weights
    w_base = _build_base_weights(L_eff)
    wS = list(w_base)
    wR = list(w_base) if share_weights else list(w_base)  # may be overwritten by tail

    trials_out = []
    seen = set()
    num_duplicates_skipped = 0

    # ---------------- trials ---------------- #
    for trial_idx in range(trial):
        preserved_list = rng.sample(Em_list, num_preserve)
        target_missing = [x for x in Em_list if x not in preserved_list]
        true_edge = tuple(preserved_list + target_missing)

        # --- initial ranking weights (may be adapted below) --- #
        wS_local = list(wS)
        wR_local = list(wR)

        # 1) Build an *initial* prediction to enable tail auto-weights if requested
        ranking_init = _rank_candidates(preserved_list, num_missing, wS_local, wR_local, L_eff, V_pool)
        guessed_init = [node for node, _ in ranking_init[:num_missing]]
        pred_init = tuple(preserved_list + guessed_init)

        # 2) Tail auto-weights from gap(true, pred_init)
        if tail_mode == "auto_gap_true_pred":
            true_scores_k = _score_edge_over_k(true_edge, L_eff)
            pred_scores_k = _score_edge_over_k(pred_init, L_eff)
            gap_k = [t - p for t, p in zip(true_scores_k, pred_scores_k)]
            w_tail = _make_tail_from_gap(gap_k, L_eff)
            wS_local = w_tail
            if share_weights:
                wR_local = w_tail

        # 3) FINAL ranking with (possibly) adapted weights
        ranking_list = _rank_candidates(preserved_list, num_missing, wS_local, wR_local, L_eff, V_pool)
        guessed = [node for node, _ in ranking_list[:num_missing]]
        completed = tuple(preserved_list + guessed)

        # ranks & metrics
        ranks_true, metrics_k, mrr, map_ = _ranks_and_metrics(ranking_list, target_missing, metrics_topk)

        # optional refinement passes (uses joint objective J)
        trace = []
        best_val, s_vals_pred, r_vals_pred = _joint(completed, wS_local, wR_local, L_eff)
        best_curve = [best_val]

        if report_trace:
            trace.append({'pass': 0, 'pivot': None, 'completed': completed,
                          'score_joint': best_val, 'accepted': True, 'best_so_far': best_val})

        no_improve = 0
        if pivot_strategy not in ("cycle", "first"):
            raise ValueError("pivot_strategy must be 'cycle' or 'first'.")

        for p in range(1, n_passes + 1):
            if not guessed:
                best_curve.append(best_curve[-1])
                if report_trace:
                    trace.append({'pass': p, 'pivot': None, 'completed': completed,
                                  'score_joint': best_val, 'accepted': False, 'best_so_far': best_curve[-1]})
                if early_stop:
                    break
                continue

            pivot = guessed[(p - 1) % len(guessed)] if pivot_strategy == "cycle" else guessed[0]
            must_keep = [pivot]
            need = max(0, num_missing - len(must_keep))
            new_guessed = _greedy_fill(preserved_list, must_keep, need, wS_local, wR_local, L_eff, V_pool)
            new_completed = tuple(preserved_list + new_guessed)
            new_val, _, _ = _joint(new_completed, wS_local, wR_local, L_eff)

            improved = new_val > best_val
            if improved:
                guessed = list(new_guessed)
                completed = new_completed
                best_val = new_val
                no_improve = 0
            else:
                no_improve += 1

            best_curve.append(max(best_curve[-1], new_val))
            if report_trace:
                trace.append({'pass': p, 'pivot': pivot, 'completed': new_completed,
                              'score_joint': new_val, 'accepted': bool(improved),
                              'best_so_far': best_curve[-1]})
            if early_stop and no_improve >= patience:
                break

        # correctness stats (as in your previous structure)
        correct = tuple(g for g in guessed if g in target_missing)
        correct_count = len(correct)
        denom = len(target_missing)
        correct_ratio = (correct_count / denom) if denom > 0 else 1.0

        # per-k diagnostics (true vs final pred)
        score_over_k_true = _score_edge_over_k(true_edge, L_eff)
        score_over_k_pred = _score_edge_over_k(completed, L_eff)
        score_over_k_gap  = [t - p for t, p in zip(score_over_k_true, score_over_k_pred)]

        retention_over_k_true = _retention_over_k(true_edge, L_eff)
        retention_over_k_pred = _retention_over_k(completed, L_eff)
        retention_over_k_gap  = [t - p for t, p in zip(retention_over_k_true, retention_over_k_pred)]

        # dedup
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
            'target_missing': tuple(target_missing),

            'guessed': list(guessed),
            'completed': completed,

            # correctness summary
            'correct': correct,
            'correct_count': int(correct_count),
            'correct_ratio': float(correct_ratio),

            # ranking outputs
            'ranking_list': ranking_list,          # [(node, joint_score), ...]
            'ranking_ranks_true': ranks_true,
            'metrics_topk': metrics_k,
            'metrics_mrr': mrr,
            'metrics_map': map_,

            # evolution of best joint score during refinement
            'joint_best_curve': best_curve,

            # diagnostics over k
            'score_over_k_true': score_over_k_true,
            'score_over_k_pred': score_over_k_pred,
            'score_over_k_gap':  score_over_k_gap,

            'retention_over_k_true': retention_over_k_true,
            'retention_over_k_pred': retention_over_k_pred,
            'retention_over_k_gap':  retention_over_k_gap,

            # weights actually used this trial
            'weights_score_used': wS_local,
            'weights_retention_used': wR_local,

            **({'trace': trace} if report_trace else {})
        })

    return trials_out, num_duplicates_skipped


def guess_neighbors_refine_all_trials_TopN(
    Em,
    S_steps,
    Vpool,
    node_map,
    trial,
    K,
    alpha=0.5,
    seed=42,
    n_passes=5,
    pivot_strategy="cycle",   # "cycle" or "first"
    early_stop=True,
    patience=1,
    report_trace=True,
    dedupe_by="set",          # "set" (order-independent) or "ordered"
    topN=5,                   # how many guesses to keep per trial
    one_swap_cap=500,         # cap # of 1-swap variants generated if we need more candidates
    # -------- NEW plotting knobs --------
    plot_topN: bool = False,
    plot_max_trials: int = 12,
    plot_cols: int = 3,
):
    """
    Iterative refinement with deduplication + Top-N:
    - We keep ALL unique completed guesses encountered during refinement (baseline + passes).
    - If we still have < topN candidates, we add naive 1-swap neighbors around the best completion.
    - Finally we batch-score all candidates at S_last and return the topN by score.

    Returns (trials_out, num_duplicates_skipped).

    Per-trial fields include legacy top-1 fields plus Top-N payloads:
      - 'topN_guessed','topN_completed','topN_scores','topN_lastK','topN_obj'
    NEW:
      - 'topN_true_rank'          : int, 1 + #cands with score > true_score
      - 'topN_rank_scores'        : {'ranks': [...], 'scores': [...]}
      - 'topN_true_score'         : float (score of true edge at last-K)
    If plot_topN=True, a grid of scatter subplots is displayed:
      x = rank (1..N), y = score(last K), star marker for the true edge.
    """
    import random
    rng = random.Random(seed)

    # -------------- helpers --------------
    def _idx_of(u):
        return node_map(u) if callable(node_map) else node_map[u]

    def _score_edges_batch(edges, S, node_map):
        if not edges:
            return []
        scored = compute_hyperedge_scores(edges, S, node_map, methods=['js_generalized'])
        arr = scored['js_generalized']
        return [float(x) for x in arr]

    def greedy_fill(preserved, must_keep, need, S_steps, V_pool, node_map, K):
        chosen = list(must_keep)
        used = set(preserved) | set(must_keep)
        for t in range(need):
            S_curr = S_steps[min(t, K - 1)]  # horizon used for selection
            pool = [j for j in V_pool if j not in used]
            if not pool:
                break
            cand_edges = [preserved + chosen + [j] for j in pool]
            scores = _score_edges_batch(cand_edges, S_curr, node_map)
            j_best_idx = max(range(len(pool)), key=lambda i: (scores[i], pool[i]))
            best_j = pool[j_best_idx]
            chosen.append(best_j)
            used.add(best_j)
        return chosen

    def score_edge_last(nodes_tuple, S_last, node_map):
        return _score_edges_batch([list(nodes_tuple)], S_last, node_map)[0]

    # Normalize inputs
    Em_list = list(Em)
    V_pool  = sorted(set(Vpool))

    m = len(Em_list)
    if m == 0:
        return [], 0

    num_preserve = max(1, int(alpha * m))
    num_missing  = m - num_preserve
    if num_missing <= 0:
        raise ValueError("alpha is too high; no nodes left to guess.")

    S_last = S_steps[-1]
    trials_out = []

    # Dedup across trials (based on final top-1)
    seen = set()
    num_duplicates_skipped = 0

    # -------- NEW: collect payloads for plotting after loop --------
    _plot_payloads = []  # list of dicts: {'scores': list, 'true_score': float, 'title': str}

    for trial_idx in range(trial):
        # preserved subset
        preserved_list = rng.sample(Em_list, num_preserve)
        target_missing = [x for x in Em_list if x not in preserved_list]
        true_edge = tuple(preserved_list + target_missing)
        true_missing_set = set(target_missing)
        denom = len(target_missing) if target_missing else 1

        # ---- initial greedy fill (baseline) ----
        guessed = greedy_fill(
            preserved=preserved_list,
            must_keep=[],
            need=num_missing,
            S_steps=S_steps,
            V_pool=V_pool,
            node_map=node_map,
            K=K,
        )
        completed = tuple(list(preserved_list) + guessed)
        best_score = score_edge_last(completed, S_last, node_map)

        # Collect ALL unique candidates (local to this trial)
        local_cands = {}  # key -> (guessed_list, completed_tuple)
        def _cand_key(g):
            return (frozenset(preserved_list), frozenset(g)) if dedupe_by=="set" else (tuple(preserved_list), tuple(g))
        local_cands[_cand_key(guessed)] = (list(guessed), completed)

        # best-so-far evolution (includes pass 0)
        best_score_curve = [best_score]
        trace = []
        if report_trace:
            trace.append({
                'pass': 0,
                'pivot': None,
                'completed': completed,
                'score': best_score,
                'accepted': True,
                'best_so_far': best_score,
            })

        # ---- refinement passes (store every new completion we build) ----
        no_improve_passes = 0
        if pivot_strategy not in ("cycle", "first"):
            raise ValueError("pivot_strategy must be 'cycle' or 'first'.")

        for p in range(1, n_passes + 1):
            if not guessed:
                best_score_curve.append(best_score_curve[-1])
                if report_trace:
                    trace.append({
                        'pass': p, 'pivot': None, 'completed': completed,
                        'score': best_score, 'accepted': False, 'best_so_far': best_score_curve[-1]
                    })
                if early_stop:
                    break
                else:
                    continue

            pivot = guessed[(p - 1) % len(guessed)] if pivot_strategy == "cycle" else guessed[0]
            must_keep = [pivot]
            need = max(0, num_missing - len(must_keep))

            new_guessed = greedy_fill(
                preserved=preserved_list,
                must_keep=must_keep,
                need=need,
                S_steps=S_steps,
                V_pool=V_pool,
                node_map=node_map,
                K=K
            )
            new_completed = tuple(list(preserved_list) + new_guessed)
            new_score = score_edge_last(new_completed, S_last, node_map)

            # store candidate regardless of acceptance
            key_ng = _cand_key(new_guessed)
            if key_ng not in local_cands:
                local_cands[key_ng] = (list(new_guessed), new_completed)

            improved = new_score > best_score
            if improved:
                guessed = list(new_guessed)
                completed = new_completed
                best_score = new_score
                no_improve_passes = 0
            else:
                no_improve_passes += 1

            best_score_curve.append(max(best_score_curve[-1], new_score))

            if report_trace:
                trace.append({
                    'pass': p,
                    'pivot': pivot,
                    'completed': new_completed,
                    'score': new_score,
                    'accepted': bool(improved),
                    'best_so_far': best_score_curve[-1],
                })

            if early_stop and no_improve_passes >= patience:
                break

        # ---- If we still have fewer than topN, add naive 1-swap neighbors of the BEST ----
        if len(local_cands) < topN and num_missing > 0:
            best_g = list(guessed)  # current best after refinement
            used_base = set(preserved_list) | set(best_g)
            pool = [u for u in V_pool if u not in used_base]

            gen = 0
            for pos in range(len(best_g)):
                for u in pool:
                    g1 = list(best_g)
                    g1[pos] = u
                    if dedupe_by == "set" and len(set(g1)) < len(g1):
                        continue
                    k1 = _cand_key(g1)
                    if k1 in local_cands:
                        continue
                    c1 = tuple(list(preserved_list) + g1)
                    local_cands[k1] = (g1, c1)
                    gen += 1
                    if gen >= one_swap_cap or len(local_cands) >= 8*topN:
                        break
                if gen >= one_swap_cap or len(local_cands) >= 8*topN:
                    break

        # ---- Score all local candidates at S_last, take topN ----
        cand_items = list(local_cands.values())
        cand_edges = [comp for (_, comp) in cand_items]
        cand_scores = _score_edges_batch([list(c) for c in cand_edges], S_last, node_map)

        pack = []
        for (g, comp), sc in zip(cand_items, cand_scores):
            corr = tuple(x for x in g if x in true_missing_set)
            rr = len(corr) / denom
            pack.append((g, comp, float(sc), corr, len(corr), float(rr)))

        pack.sort(key=lambda z: (z[2], z[1]), reverse=True)
        pack = pack[:max(1, topN)]

        # ---- choose top-1 for legacy fields ----
        g1, e1, s1, corr1, cc1, rr1 = pack[0]

        # Per-k curves for FINAL predicted vs TRUE (top-1)
        def _score_over_k_tuple(nodes_tuple):
            return [score_edge_last(nodes_tuple, S_k, node_map) for S_k in S_steps]

        score_over_k_pred = _score_over_k_tuple(e1)
        score_over_k_true = _score_over_k_tuple(true_edge)
        score_over_k_gap  = [t - p for t, p in zip(score_over_k_true, score_over_k_pred)]

        # GAPs vs TRUE (top-1)
        score_true_last = score_edge_last(true_edge, S_last, node_map)
        score_gap_best_vs_true = score_true_last - s1
        best_score_curve_final = best_score_curve
        score_gap_curve_best_vs_true = [score_true_last - s for s in best_score_curve_final]

        # ---- NEW: ranks vs scores payload (Top-N) ----
        topN_scores = [float(s) for (_, _, s, _, _, _) in pack]  # sorted desc
        ranks = list(range(1, len(topN_scores) + 1))
        true_rank = 1 + sum(1 for s in topN_scores if s > score_true_last)

        # ---- cross-trial dedupe on top-1 ----
        if dedupe_by == "set":
            key = (frozenset(preserved_list), frozenset(g1))
        else:
            key = (tuple(preserved_list), tuple(g1))
        if key in seen:
            num_duplicates_skipped += 1
            continue
        seen.add(key)

        trial_record = {
            'trial_number': trial_idx,
            'preserved': tuple(preserved_list),
            'guessed':   list(g1),
            'completed': e1,
            'score':     float(s1),
            'target_missing': tuple(target_missing),
            'correct':   tuple(corr1),
            'correct_count': int(cc1),
            'correct_ratio': float(rr1),

            # evolution & gaps
            'score_curve': best_score_curve_final,
            'score_true_last': float(score_true_last),
            'score_gap_best_vs_true': float(score_gap_best_vs_true),
            'score_gap_curve_best_vs_true': [float(x) for x in score_gap_curve_best_vs_true],

            # per-k curves for final top-1
            'score_over_k_pred': [float(x) for x in score_over_k_pred],
            'score_over_k_true': [float(x) for x in score_over_k_true],
            'score_over_k_gap':  [float(x) for x in score_over_k_gap],

            # ---- Top-N payload (for your report function) ----
            'topN_guessed':   [list(g) for (g, _, _, _, _, _) in pack],
            'topN_completed': [comp     for (_, comp, _, _, _, _) in pack],
            'topN_scores':    topN_scores,
            'topN_lastK':     topN_scores,   # alias
            'topN_obj':       topN_scores,   # alias

            # ---- NEW: rank-score fields ----
            'topN_rank_scores': {'ranks': ranks, 'scores': topN_scores},
            'topN_true_rank': int(true_rank),
            'topN_true_score': float(score_true_last),

            **({'trace': trace} if report_trace else {})
        }

        trials_out.append(trial_record)

        # ---- NEW: prepare plotting payload for this trial ----
        _plot_payloads.append({
            'scores': topN_scores,
            'true_score': float(score_true_last),
            'true_rank': int(true_rank),
            'title': f"trial {trial_idx+1}",
        })

    # -------- NEW: draw plots (x=rank, y=score) if requested --------
    if plot_topN and _plot_payloads:
        import math
        import matplotlib.pyplot as plt

        T = min(len(_plot_payloads), plot_max_trials)
        cols = max(1, plot_cols)
        rows = math.ceil(T / cols)
        fig, axes = plt.subplots(rows, cols, figsize=(4*cols, 3.2*rows), squeeze=False)
        axes_flat = axes.ravel()

        for i in range(T):
            payload = _plot_payloads[i]
            ax = axes_flat[i]
            scores = payload['scores']
            N = len(scores)
            ranks = list(range(1, N+1))
            ax.scatter(ranks, scores)  # candidates
            # true:
            tr = payload['true_rank']
            ts = payload['true_score']
            ax.scatter([tr], [ts], marker='*', s=200)  # highlighted true edge
            ax.axvline(tr, linestyle='--', linewidth=1)
            ax.set_title(payload['title'])
            ax.set_xlabel("Rank (Top-N)")
            ax.set_ylabel("Score (last K)")
            ax.set_xlim(0.5, max(N, tr) + 0.5)

        # hide any unused subplots
        for j in range(T, len(axes_flat)):
            axes_flat[j].axis('off')

        fig.suptitle("Top-N rank vs score per trial (true hyperedge highlighted)", y=1.02)
        fig.tight_layout()
        plt.show()

    return trials_out, num_duplicates_skipped

def greedy_hardgap_first(
    Em,
    S_steps,
    Vpool,
    node_map,
    trial: int,
    *,
    alpha: float = 0.5,
    K_max: int = None,               # max K to use for stability; None => all
    stability_quantile: float = 0.9, # (currently unused in this version)
    seed: int = 42,
    dedupe_by: str = "set",          # "set" or "ordered"
    report_trace: bool = True,
    model_label: str = "Hyperwalk",  # or "Clique" for bookkeeping
):
    """
    Greedy completion using a multi-K **population-based rank objective**.

    At each greedy step t, for THIS model (Clique or Hyperwalk):

      1) Enumerate candidates obtained by adding one node j to current partial
         edge T_t:
             U_j = T_t ∪ {j}  for all j not used yet.

      2) For all candidates U_j and for K = 1..K_use, compute scores via S_steps
         and convert them to ranks rank_k(U) among *all* candidates at step t
         (1 = best, M = worst).

      3) Convert ranks to "percentiles" per step:
             perc_k(U) = 1 - (rank_k(U) - 1) / (M - 1)
         so that higher is better and perc ∈ [0,1].

      4) For each candidate U, build a multi-K objective:

             p_mean(U)  = mean_k perc_k(U)
             p_min(U)   = min_k perc_k(U)
             p1(U)      = perc_1(U)
             plast(U)   = perc_Kuse(U)
             trend(U)   = plast(U) - p1(U)

         and then

             J(U) = w_mean * p_mean(U)
                    + w_cons * p_min(U)
                    + w_trend * trend(U)

         where (by default)
             w_mean  = 1.0   (average quality across K)
             w_cons  = 0.5   (consistency / worst-K protection)
             w_trend = 0.5   (reward for not deteriorating / improving with K).

      5) Pick the candidate U with the **largest J(U)** and append its node.

    Notes
    -----
    - This function uses only one model (given by S_steps). To compare
      Clique vs Hyperwalk, call it twice with different S_steps/model_label.
    - If K_use == 1 or there is only one candidate, we fall back to
      plain K=1 score selection (equivalent to the old greedy rule).

    Returns
    -------
    trials_out : list of dicts
        For each non-duplicate trial:
          - 'model'
          - 'trial_number'
          - 'preserved'
          - 'guessed'
          - 'completed'
          - 'target_missing'
          - 'correct'
          - 'correct_count'
          - 'correct_ratio'
          - (optional) 'trace'
    num_duplicates_skipped : int
        Number of trials skipped because final prediction duplicated an
        earlier trial (according to dedupe_by).
    """
    import random
    import numpy as np

    rng = random.Random(seed)

    # ---------- helpers ---------------------------------------------------
    def _score_edges_batch(edges, S):
        """Score a batch of hyperedges with a single matrix S."""
        if not edges:
            return []
        scored = compute_hyperedge_scores(edges, S, node_map, methods=['js_generalized'])
        arr = scored['js_generalized']
        return [float(x) for x in arr]

    def _dedupe_key(preserved_list, guessed_list):
        if dedupe_by == "set":
            return (frozenset(preserved_list), frozenset(guessed_list))
        elif dedupe_by == "ordered":
            return (tuple(preserved_list), tuple(guessed_list))
        else:
            raise ValueError("dedupe_by must be 'set' or 'ordered'.")

    # ---------- normalize inputs -----------------------------------------
    Em_list = list(Em)
    V_pool  = sorted(set(Vpool))

    m = len(Em_list)
    if m == 0:
        return [], 0

    num_preserve = max(1, int(alpha * m))
    num_missing  = m - num_preserve
    if num_missing <= 0:
        raise ValueError("alpha is too high; no nodes left to guess.")

    S_k1    = S_steps[0]          # this model's K=1 matrix
    K_total = len(S_steps)
    if K_max is None:
        K_use = K_total
    else:
        K_use = max(1, min(K_max, K_total))

    # weights for the multi-K objective J(U)
    w_mean  = 1.0
    w_cons  = 0.5
    w_trend = 0.5

    trials_out = []
    seen = set()
    num_duplicates_skipped = 0

    # ---------- main loop over trials ------------------------------------
    for trial_idx in range(trial):
        # split Em into preserved + missing
        preserved_list = rng.sample(Em_list, num_preserve)
        target_missing = [x for x in Em_list if x not in preserved_list]
        true_missing_set = set(target_missing)
        denom = len(target_missing) if target_missing else 1

        chosen = []
        used = set(preserved_list)
        trace = []

        # greedy completion with multi-K population objective at every step
        for step_idx in range(num_missing):
            candidates_nodes = [u for u in V_pool if u not in used]
            if not candidates_nodes:
                break

            # partial hyperedges for this step
            partial_edges = [
                list(preserved_list + chosen + [j]) for j in candidates_nodes
            ]
            M = len(partial_edges)

            # --- case 1: full multi-K objective ---
            if K_use > 1 and M > 1:
                # score & rank matrix over K
                score_mat = np.zeros((M, K_use), dtype=float)
                rank_mat  = np.zeros((M, K_use), dtype=float)

                for k_idx in range(K_use):
                    S_k = S_steps[k_idx]
                    scores_k = np.asarray(_score_edges_batch(partial_edges, S_k))
                    score_mat[:, k_idx] = scores_k

                    order = np.argsort(-scores_k)       # best first
                    ranks = np.empty(M, dtype=float)
                    ranks[order] = np.arange(1, M + 1)  # 1..M
                    rank_mat[:, k_idx] = ranks

                # convert ranks to percentiles in [0,1], higher is better
                if M > 1:
                    perc_mat = 1.0 - (rank_mat - 1.0) / float(M - 1)
                else:
                    perc_mat = np.ones_like(rank_mat)

                p_mean = perc_mat.mean(axis=1)
                p_min  = perc_mat.min(axis=1)
                p1     = perc_mat[:, 0]
                plast  = perc_mat[:, K_use - 1]
                trend  = plast - p1

                J = (w_mean * p_mean
                     + w_cons * p_min
                     + w_trend * trend)

                best_idx = int(np.argmax(J))
                reason = "multiK_rank_objective"

                if report_trace:
                    tr = {
                        "step": step_idx,
                        "candidates": candidates_nodes,
                        "reason": reason,
                        "best_idx": best_idx,
                        "J": J.tolist(),
                        "p_mean": p_mean.tolist(),
                        "p_min": p_min.tolist(),
                        "p1": p1.tolist(),
                        "plast": plast.tolist(),
                        "trend": trend.tolist(),
                    }
                    trace.append(tr)

            # --- case 2: fallback to pure K=1 (e.g. K_use==1 or M==1) ---
            else:
                scores_k1 = _score_edges_batch(partial_edges, S_k1)
                best_idx = max(range(M), key=lambda t: scores_k1[t])
                reason = "fallback_pure_k1"

                if report_trace:
                    tr = {
                        "step": step_idx,
                        "candidates": candidates_nodes,
                        "reason": reason,
                        "scores_k1": [float(s) for s in scores_k1],
                        "best_idx": best_idx,
                    }
                    trace.append(tr)

            best_node = candidates_nodes[best_idx]
            chosen.append(best_node)
            used.add(best_node)

        # final edge & correctness
        completed = tuple(preserved_list + chosen)
        correct_nodes = tuple(x for x in chosen if x in true_missing_set)
        correct_count = len(correct_nodes)
        correct_ratio = correct_count / denom if denom > 0 else 1.0

        # dedupe across trials
        k_final = _dedupe_key(preserved_list, chosen)
        if k_final in seen:
            num_duplicates_skipped += 1
            continue
        seen.add(k_final)

        trial_record = {
            "model": model_label,
            "trial_number": trial_idx,
            "preserved": tuple(preserved_list),
            "guessed":   list(chosen),
            "completed": completed,
            "target_missing": tuple(target_missing),
            "correct":   correct_nodes,
            "correct_count": int(correct_count),
            "correct_ratio": float(correct_ratio),
        }
        if report_trace:
            trial_record["trace"] = trace

        trials_out.append(trial_record)

    return trials_out, num_duplicates_skipped

def greedy_simple(
    Em,
    S_steps,
    Vpool,
    node_map,
    trial: int,
    *,
    alpha: float = 0.5,
    k_select: int = 1,             # which step's matrix to use (1-based, default: 1)
    seed: int = 42,
    dedupe_by: str = "set",        # "set" or "ordered"
    report_trace: bool = True,
    model_label: str = "Hyperwalk" # or "Clique" for bookkeeping
):
    """
    Very simple greedy completion:

    For a single model (Clique OR Hyperwalk):

      - For each trial:
          1) Randomly split the true hyperedge Em into
               preserved_list  (alpha fraction, at least 1)
               target_missing  (rest, to recover)

          2) Start with chosen = [].
             Repeat until we've added all missing nodes:
               - For each candidate node j not in preserved_list ∪ chosen:
                     U_j = preserved_list + chosen + [j]
                 Score U_j using a single matrix S_select:
                     score(U_j) = score at K = k_select
               - Pick j with the highest score(U_j) and append it to chosen.

          3) Evaluate how many of chosen are in target_missing.

      - No multi-K objective, no stability constraint, no beam search.
        This is just "always pick the node that gives the best current score".

    To compare Clique vs Hyperwalk, call this function twice with
    different S_steps and model_label.

    Returns
    -------
    trials_out : list of dicts
        For each non-duplicate trial:
          - 'model'
          - 'trial_number'
          - 'preserved'
          - 'guessed'
          - 'completed'
          - 'target_missing'
          - 'correct'
          - 'correct_count'
          - 'correct_ratio'
          - (optional) 'trace'
    num_duplicates_skipped : int
        Number of trials skipped because final prediction duplicated an
        earlier trial (according to dedupe_by).
    """
    import random
    import numpy as np

    rng = random.Random(seed)

    # ---------- helpers ---------------------------------------------------
    def _score_edges_batch(edges, S):
        """Score a batch of hyperedges with a single matrix S."""
        if not edges:
            return []
        scored = compute_hyperedge_scores(edges, S, node_map,
                                          methods=['js_generalized'])
        arr = scored['js_generalized']
        return [float(x) for x in arr]

    def _dedupe_key(preserved_list, guessed_list):
        if dedupe_by == "set":
            return (frozenset(preserved_list), frozenset(guessed_list))
        elif dedupe_by == "ordered":
            return (tuple(preserved_list), tuple(guessed_list))
        else:
            raise ValueError("dedupe_by must be 'set' or 'ordered'.")

    # ---------- normalize inputs -----------------------------------------
    Em_list = list(Em)
    V_pool  = sorted(set(Vpool))

    m = len(Em_list)
    if m == 0:
        return [], 0

    num_preserve = max(1, int(alpha * m))
    num_missing  = m - num_preserve
    if num_missing <= 0:
        raise ValueError("alpha is too high; no nodes left to guess.")

    # choose which S to use (default: K=1)
    if k_select < 1 or k_select > len(S_steps):
        raise ValueError(f"k_select must be in [1, {len(S_steps)}]")
    S_select = S_steps[k_select - 1]

    trials_out = []
    seen = set()
    num_duplicates_skipped = 0

    # ---------- main loop over trials ------------------------------------
    for trial_idx in range(trial):
        # split Em into preserved + missing
        preserved_list = rng.sample(Em_list, num_preserve)
        target_missing = [x for x in Em_list if x not in preserved_list]
        true_missing_set = set(target_missing)
        denom = len(target_missing) if target_missing else 1

        chosen = []
        used = set(preserved_list)
        trace = []

        # simple greedy: at each step, pick the node that maximizes the score
        for step_idx in range(num_missing):
            candidates_nodes = [u for u in V_pool if u not in used]
            if not candidates_nodes:
                break

            partial_edges = [
                list(preserved_list + chosen + [j]) for j in candidates_nodes
            ]

            scores = _score_edges_batch(partial_edges, S_select)
            # pick argmax score
            best_pos = max(range(len(candidates_nodes)),
                           key=lambda t: scores[t])
            best_idx = best_pos
            best_node = candidates_nodes[best_idx]

            chosen.append(best_node)
            used.add(best_node)

            if report_trace:
                trace.append({
                    "step": step_idx,
                    "candidates": candidates_nodes,
                    "scores": [float(s) for s in scores],
                    "chosen": best_node,
                })

        # final edge & correctness
        completed = tuple(preserved_list + chosen)
        correct_nodes = tuple(x for x in chosen if x in true_missing_set)
        correct_count = len(correct_nodes)
        correct_ratio = correct_count / denom if denom > 0 else 1.0

        # dedupe across trials
        k_final = _dedupe_key(preserved_list, chosen)
        if k_final in seen:
            num_duplicates_skipped += 1
            continue
        seen.add(k_final)

        trial_record = {
            "model": model_label,
            "trial_number": trial_idx,
            "preserved": tuple(preserved_list),
            "guessed":   list(chosen),
            "completed": completed,
            "target_missing": tuple(target_missing),
            "correct":   correct_nodes,
            "correct_count": int(correct_count),
            "correct_ratio": float(correct_ratio),
        }
        if report_trace:
            trial_record["trace"] = trace

        trials_out.append(trial_record)

    return trials_out, num_duplicates_skipped



def guess_neighbors_refine_all_trials_constraint(
    Em,
    S_steps,
    Vpool,
    node_map,
    trial,
    K,
    alpha: float = 0.5,
    seed: int = 42,
    n_passes: int = 5,
    pivot_strategy: str = "cycle",   # "cycle" or "first"
    early_stop: bool = True,
    patience: int = 1,
    report_trace: bool = True,
    dedupe_by: str = "set",          # "set" (order-independent) or "ordered"

    # ----- SELECTION KNOBS -----
    TOP_M: int = 10000,                 # how many best-by-K1 candidates to keep
    gap_quantile: float = 0.90,      # percentile for gap constraint (0–1)
):
    """
    Greedy neighbor-guessing with refinement + rank + GAP **constraint**.

    Idea
    ----
    - Among negatives-only, TRUE edges tend to have:
         * very good rank at K=1;
         * relatively stable rank across walk lengths K (esp. Hyperwalk).
    - We therefore:
         1) Use K=1 score to pick a shortlist of promising candidates;
         2) Among this shortlist, keep only candidates whose rank 'gap'
            across K is not too large (constraint);
         3) From the remaining ones, pick the best K=1 candidate.

    Per-trial pipeline
    ------------------
    1) Split the true hyperedge Em into:
         - preserved_list
         - target_missing

    2) Generate candidates via greedy fill + refinement passes.
       Every distinct (preserved_list, guessed) is stored locally.

    3) Selection among local candidates:

       Stage 1: K=1 gatekeeper
         - Score all candidates at S_steps[0] (K=1).
         - Keep TOP_M best by score.

       Stage 2: GAP-as-CONSTRAINT on shortlist
         - For each candidate U in the shortlist, compute rank trajectories
           r_k(U) among the shortlist for each step k.
         - Define
               gap(U) = mean_k max(0, r_k(U) - r_1(U))
           (average deterioration in rank relative to K=1).
         - Compute a threshold tau as given quantile (gap_quantile) of gap(U).
         - Keep only candidates with gap(U) <= tau.
         - Among these surviving candidates, pick the one with best r_1(U).
         - If no candidate satisfies the constraint, fall back to the
           global best by K=1.

    Returns
    -------
    trials_out, num_duplicates_skipped

    Each trial in trials_out has:
      - 'trial_number'
      - 'preserved'
      - 'guessed'
      - 'completed'
      - 'target_missing'
      - 'correct'
      - 'correct_count'
      - 'correct_ratio'
      - 'score'         : score at S_last
      - 'rank1'         : rank at K=1 inside shortlist (1 = best)
      - 'gap_rank'      : gap(U) as defined above
      - optional 'trace'
    """
    import random
    import numpy as np

    rng = random.Random(seed)

    # ---------- helpers ---------------------------------------------------
    def _score_edges_batch(edges, S, node_map):
        """
        Score a batch of hyperedges 'edges' on a single walk matrix S.
        Uses 'js_generalized' in compute_hyperedge_scores.
        """
        if not edges:
            return []
        scored = compute_hyperedge_scores(edges, S, node_map, methods=['js_generalized'])
        arr = scored['js_generalized']
        return [float(x) for x in arr]

    def greedy_fill(preserved, must_keep, need, S_steps, V_pool, node_map, K):
        """
        Basic greedy fill:
          - Start from preserved + must_keep.
          - At each step, pick node j (not used yet) that maximizes score
            at the current step (up to horizon K).
        """
        chosen = list(must_keep)
        used = set(preserved) | set(must_keep)
        for t in range(need):
            best_j, best_s = None, float("-inf")
            S_curr = S_steps[min(t, K - 1)]
            for j in V_pool:
                if j in used:
                    continue
                cand_edge = preserved + chosen + [j]
                scored = compute_hyperedge_scores([cand_edge], S_curr, node_map,
                                                  methods=['js_generalized'])
                s = float(scored['js_generalized'][0])
                if s > best_s:
                    best_s, best_j = s, j
            if best_j is None:
                break
            chosen.append(best_j)
            used.add(best_j)
        return chosen

    def score_edge_last(nodes_tuple, S_last, node_map):
        scored_final = compute_hyperedge_scores([list(nodes_tuple)], S_last,
                                                node_map, methods=['js_generalized'])
        return float(scored_final['js_generalized'][0])

    # ---------- normalize inputs ------------------------------------------
    Em_list = list(Em)
    V_pool  = sorted(set(Vpool))

    m = len(Em_list)
    if m == 0:
        return [], 0

    num_preserve = max(1, int(alpha * m))
    num_missing  = m - num_preserve
    if num_missing <= 0:
        raise ValueError("alpha is too high; no nodes left to guess.")

    S_last  = S_steps[-1]
    S_first = S_steps[0]      # used for K=1 scoring
    Klen    = len(S_steps)

    trials_out = []

    # Global dedup across trials (based on final (preserved, guessed))
    seen = set()
    num_duplicates_skipped = 0

    # clip quantile just in case
    gap_quantile = float(max(0.0, min(1.0, gap_quantile)))

    # ---------- main loop over trials -------------------------------------
    for trial_idx in range(trial):
        # 1) preserved subset & ground truth
        preserved_list = rng.sample(Em_list, num_preserve)
        target_missing = [x for x in Em_list if x not in preserved_list]
        true_missing_set = set(target_missing)
        denom = len(target_missing) if len(target_missing) > 0 else 1

        # local candidate bag: key -> (guessed_list, completed_tuple)
        local_cands = {}

        def _cand_key(glist):
            if dedupe_by == "set":
                return (frozenset(preserved_list), frozenset(glist))
            elif dedupe_by == "ordered":
                return (tuple(preserved_list), tuple(glist))
            else:
                raise ValueError("dedupe_by must be 'set' or 'ordered'.")

        # 2) initial greedy completion (baseline candidate)
        guessed = greedy_fill(
            preserved=preserved_list,
            must_keep=[],
            need=num_missing,
            S_steps=S_steps,
            V_pool=V_pool,
            node_map=node_map,
            K=K,
        )
        completed = tuple(list(preserved_list) + guessed)
        best_score_last = score_edge_last(completed, S_last, node_map)

        key0 = _cand_key(guessed)
        local_cands[key0] = (list(guessed), completed)

        trace = []
        if report_trace:
            trace.append({
                'pass': 0,
                'pivot': None,
                'completed': completed,
                'score': best_score_last,
                'accepted': True,
            })

        # 3) refinement passes: generate more candidates (full-size edges)
        no_improve_passes = 0
        if pivot_strategy not in ("cycle", "first"):
            raise ValueError("pivot_strategy must be 'cycle' or 'first'.")

        for p in range(1, n_passes + 1):
            if not guessed:
                if report_trace:
                    trace.append({
                        'pass': p,
                        'pivot': None,
                        'completed': completed,
                        'score': best_score_last,
                        'accepted': False,
                    })
                if early_stop:
                    break
                else:
                    continue

            # choose pivot among currently guessed nodes
            pivot = guessed[(p - 1) % len(guessed)] if pivot_strategy == "cycle" else guessed[0]
            must_keep = [pivot]
            need = max(0, num_missing - len(must_keep))

            new_guessed = greedy_fill(
                preserved=preserved_list,
                must_keep=must_keep,
                need=need,
                S_steps=S_steps,
                V_pool=V_pool,
                node_map=node_map,
                K=K,
            )
            new_completed = tuple(list(preserved_list) + new_guessed)
            new_score_last = score_edge_last(new_completed, S_last, node_map)

            # store candidate regardless of acceptance
            key_ng = _cand_key(new_guessed)
            if key_ng not in local_cands:
                local_cands[key_ng] = (list(new_guessed), new_completed)

            improved = new_score_last > best_score_last
            if improved:
                guessed = list(new_guessed)
                completed = new_completed
                best_score_last = new_score_last
                no_improve_passes = 0
            else:
                no_improve_passes += 1

            if report_trace:
                trace.append({
                    'pass': p,
                    'pivot': pivot,
                    'completed': new_completed,
                    'score': new_score_last,
                    'accepted': bool(improved),
                })

            if early_stop and no_improve_passes >= patience:
                break

        # ---------- candidate selection with K=1 + GAP constraint ----------
        cand_items = list(local_cands.values())  # [(guessed_list, completed_tuple), ...]
        if not cand_items:
            continue

        edges_all = [comp for (_, comp) in cand_items]

        # (a) K=1 gatekeeping: score all candidates at K=1
        scores_k1 = _score_edges_batch([list(e) for e in edges_all], S_first, node_map)
        scores_k1_arr = np.asarray(scores_k1)
        idx_sorted_score = np.argsort(-scores_k1_arr)  # best (highest score) first

        M = min(len(edges_all), max(1, TOP_M))
        shortlist_idx = idx_sorted_score[:M]

        # If only K=1 available or just one candidate, no stability notion
        if Klen == 1 or M == 1:
            best_idx_global = int(shortlist_idx[0])
            best_guessed, best_completed = cand_items[best_idx_global]
            rank1_val = 1.0
            gap_val = 0.0
        else:
            # (b) Rank trajectories across K for SHORTLIST
            M = len(shortlist_idx)
            rank_mat = np.zeros((M, Klen), dtype=float)

            for k_idx, S_k in enumerate(S_steps):
                # scores for shortlist candidates at step k
                scores_k = _score_edges_batch(
                    [list(edges_all[i]) for i in shortlist_idx],
                    S_k,
                    node_map,
                )
                scores_k = np.asarray(scores_k)
                order = np.argsort(-scores_k)  # best first
                ranks = np.empty(M, dtype=float)
                ranks[order] = np.arange(1, M + 1)
                rank_mat[:, k_idx] = ranks

            # rank at K=1 (within shortlist)
            r1 = rank_mat[:, 0]

            # gap(U): average deterioration vs r1
            diff = rank_mat - r1[:, None]
            diff_pos = np.maximum(diff, 0.0)
            gap = diff_pos.mean(axis=1)

            # GAP CONSTRAINT: keep those with gap <= tau
            tau = float(np.percentile(gap, 100 * gap_quantile)) if M > 1 else float(gap[0])
            ok_rows = [i for i in range(M) if gap[i] <= tau]

            if ok_rows:
                # among constraint-satisfying candidates, choose best r1
                best_row = min(ok_rows, key=lambda i: r1[i])
            else:
                # if everyone fails the constraint, fall back to best r1 overall
                best_row = int(np.argmin(r1))

            best_idx_global = int(shortlist_idx[best_row])
            best_guessed, best_completed = cand_items[best_idx_global]
            rank1_val = float(r1[best_row])
            gap_val = float(gap[best_row])

        # ---------- final correctness stats --------------------------------
        correct = tuple(g for g in best_guessed if g in true_missing_set)
        correct_count = len(correct)
        correct_ratio = correct_count / denom if denom > 0 else 1.0
        final_score_last = score_edge_last(best_completed, S_last, node_map)

        # cross-trial deduplication on final prediction
        if dedupe_by == "set":
            key_final = (frozenset(preserved_list), frozenset(best_guessed))
        else:
            key_final = (tuple(preserved_list), tuple(best_guessed))

        if key_final in seen:
            num_duplicates_skipped += 1
            continue
        seen.add(key_final)

        trial_record = {
            'trial_number': trial_idx,
            'preserved': tuple(preserved_list),
            'guessed':   list(best_guessed),
            'completed': tuple(best_completed),
            'score':     float(final_score_last),          # score at S_last
            'target_missing': tuple(target_missing),
            'correct':   correct,
            'correct_count': int(correct_count),
            'correct_ratio': float(correct_ratio),

            # GAP constraint diagnostics
            'rank1': float(rank1_val),
            'gap_rank': float(gap_val),
        }

        if report_trace:
            trial_record['trace'] = trace

        trials_out.append(trial_record)

    return trials_out, num_duplicates_skipped

def guess_neighbors_refine_all_trials(
    Em,
    S_steps,
    Vpool,
    node_map,
    trial,
    K,
    alpha: float = 0.5,
    seed: int = 42,
    n_passes: int = 5,
    pivot_strategy: str = "cycle",   # "cycle" or "first"
    early_stop: bool = True,
    patience: int = 1,
    report_trace: bool = True,
    dedupe_by: str = "set",          # "set" (order-independent) or "ordered"

    # ----- NEW OBJECTIVE KNOBS -----
    TOP_M: int = 50,                 # how many best-by-K1 candidates to keep
    w_rank1: float = 1.0,            # weight on K=1 rank
    w_stab: float = 1.0,             # weight on stability penalty
):
    """
    Greedy neighbor-guessing with refinement + *rank+stability* candidate selection.

    Observation used
    ----------------
    - Among negatives-only, the TRUE hyperedge tends to have its *best*
      (lowest) rank at K=1 (especially for the clique walk).
    - For the Hyperwalk, the TRUE hyperedge's rank is also much more
      *stable* across walk lengths K.

    This function exploits that:
      - First, it looks at K=1 to find good candidates.
      - Then, **among those**, it prefers candidates whose ranks stay
        close to their K=1 rank across all K (small deterioration).

    Per-trial pipeline
    ------------------
    1) Split the true hyperedge Em into:
         - preserved_list
         - target_missing  (nodes to recover)

    2) Generate candidates via:
         - greedy fill
         - refinement passes (pivot-based)
       Every distinct (preserved_list, guessed) is stored as a candidate.
       These are your "fake" completions among which the TRUE edge should
       stand out.

    3) Selection among candidates (NEGATIVES-ONLY spirit):
       Let 'edges_all' be all completed candidates generated in this trial.

       a) Gatekeeping by K=1 score:
            - Score each candidate U at S_steps[0] (i.e. K=1).
            - Keep the TOP_M best by score (or all if fewer than TOP_M).

       b) Rank-based stability across K (on the shortlist only):
            - For each step k, compute scores for the shortlist and convert
              them into ranks r_k(U) (1 = best among the shortlist).
            - For each candidate U, define:
                  r1(U)   = r_1(U)
                  stab(U) = mean_k max(0, r_k(U) - r1(U))
              so stab(U) measures how much the rank gets *worse* on average
              when K increases (improvement is not penalized).

       c) Final objective (minimize):
              J(U) = w_rank1 * r1(U) + w_stab * stab(U)
          - Pick the candidate with minimal J(U).
          - If Klen == 1, fall back to pure K=1 ranking.

    Returns
    -------
    trials_out, num_duplicates_skipped

    Each trial in trials_out has:
      - 'trial_number'
      - 'preserved'
      - 'guessed'
      - 'completed'
      - 'target_missing'
      - 'correct'
      - 'correct_count'
      - 'correct_ratio'
      - 'score'          (score at S_last)
      - 'rank1'          (rank at K=1 within shortlist)
      - 'stab_penalty'   (stab(U) as defined above)
      - 'J_obj'          (value of the objective J(U))
      - optional 'trace' (refinement log)
    """
    import random
    import numpy as np

    rng = random.Random(seed)

    # ---------- helpers ---------------------------------------------------
    def _score_edges_batch(edges, S, node_map):
        """
        Score a batch of hyperedges 'edges' on a single walk matrix S.
        Uses 'js_generalized' in compute_hyperedge_scores.
        """
        if not edges:
            return []
        scored = compute_hyperedge_scores(edges, S, node_map, methods=['js_generalized'])
        arr = scored['js_generalized']
        return [float(x) for x in arr]

    def greedy_fill(preserved, must_keep, need, S_steps, V_pool, node_map, K):
        """
        Basic greedy fill:
          - Start from preserved + must_keep.
          - At each step, pick node j (not used yet) that maximizes score
            at the current step (up to horizon K).
        """
        chosen = list(must_keep)
        used = set(preserved) | set(must_keep)
        for t in range(need):
            best_j, best_s = None, float("-inf")
            S_curr = S_steps[min(t, K - 1)]
            for j in V_pool:
                if j in used:
                    continue
                cand_edge = preserved + chosen + [j]
                scored = compute_hyperedge_scores([cand_edge], S_curr, node_map,
                                                  methods=['js_generalized'])
                s = float(scored['js_generalized'][0])
                if s > best_s:
                    best_s, best_j = s, j
            if best_j is None:
                break
            chosen.append(best_j)
            used.add(best_j)
        return chosen

    def score_edge_last(nodes_tuple, S_last, node_map):
        scored_final = compute_hyperedge_scores([list(nodes_tuple)], S_last,
                                                node_map, methods=['js_generalized'])
        return float(scored_final['js_generalized'][0])

    # ---------- normalize inputs ------------------------------------------
    Em_list = list(Em)
    V_pool  = sorted(set(Vpool))

    m = len(Em_list)
    if m == 0:
        return [], 0

    num_preserve = max(1, int(alpha * m))
    num_missing  = m - num_preserve
    if num_missing <= 0:
        raise ValueError("alpha is too high; no nodes left to guess.")

    S_last  = S_steps[-1]
    S_first = S_steps[0]      # used for K=1 scoring
    Klen    = len(S_steps)

    trials_out = []

    # Global dedup across trials (based on final (preserved, guessed))
    seen = set()
    num_duplicates_skipped = 0

    # ---------- main loop over trials -------------------------------------
    for trial_idx in range(trial):
        # 1) preserved subset & ground truth
        preserved_list = rng.sample(Em_list, num_preserve)
        target_missing = [x for x in Em_list if x not in preserved_list]
        true_missing_set = set(target_missing)
        denom = len(target_missing) if len(target_missing) > 0 else 1

        # local candidate bag: key -> (guessed_list, completed_tuple)
        local_cands = {}

        def _cand_key(glist):
            if dedupe_by == "set":
                return (frozenset(preserved_list), frozenset(glist))
            elif dedupe_by == "ordered":
                return (tuple(preserved_list), tuple(glist))
            else:
                raise ValueError("dedupe_by must be 'set' or 'ordered'.")

        # 2) initial greedy completion (baseline candidate)
        guessed = greedy_fill(
            preserved=preserved_list,
            must_keep=[],
            need=num_missing,
            S_steps=S_steps,
            V_pool=V_pool,
            node_map=node_map,
            K=K,
        )
        completed = tuple(list(preserved_list) + guessed)
        best_score_last = score_edge_last(completed, S_last, node_map)

        key0 = _cand_key(guessed)
        local_cands[key0] = (list(guessed), completed)

        trace = []
        if report_trace:
            trace.append({
                'pass': 0,
                'pivot': None,
                'completed': completed,
                'score': best_score_last,
                'accepted': True,
            })

        # 3) refinement passes: generate more candidates (full-size edges)
        no_improve_passes = 0
        if pivot_strategy not in ("cycle", "first"):
            raise ValueError("pivot_strategy must be 'cycle' or 'first'.")

        for p in range(1, n_passes + 1):
            if not guessed:
                if report_trace:
                    trace.append({
                        'pass': p,
                        'pivot': None,
                        'completed': completed,
                        'score': best_score_last,
                        'accepted': False,
                    })
                if early_stop:
                    break
                else:
                    continue

            # choose pivot among currently guessed nodes
            pivot = guessed[(p - 1) % len(guessed)] if pivot_strategy == "cycle" else guessed[0]
            must_keep = [pivot]
            need = max(0, num_missing - len(must_keep))

            new_guessed = greedy_fill(
                preserved=preserved_list,
                must_keep=must_keep,
                need=need,
                S_steps=S_steps,
                V_pool=V_pool,
                node_map=node_map,
                K=K,
            )
            new_completed = tuple(list(preserved_list) + new_guessed)
            new_score_last = score_edge_last(new_completed, S_last, node_map)

            # store candidate regardless of acceptance
            key_ng = _cand_key(new_guessed)
            if key_ng not in local_cands:
                local_cands[key_ng] = (list(new_guessed), new_completed)

            improved = new_score_last > best_score_last
            if improved:
                guessed = list(new_guessed)
                completed = new_completed
                best_score_last = new_score_last
                no_improve_passes = 0
            else:
                no_improve_passes += 1

            if report_trace:
                trace.append({
                    'pass': p,
                    'pivot': pivot,
                    'completed': new_completed,
                    'score': new_score_last,
                    'accepted': bool(improved),
                })

            if early_stop and no_improve_passes >= patience:
                break

        # ---------- candidate selection with rank+stability ----------------
        cand_items = list(local_cands.values())  # [(guessed_list, completed_tuple), ...]
        if not cand_items:
            # Nothing generated -> skip this trial
            continue

        edges_all = [comp for (_, comp) in cand_items]

        # (a) K=1 gatekeeping: score all candidates at K=1
        scores_k1 = _score_edges_batch([list(e) for e in edges_all], S_first, node_map)
        scores_k1_arr = np.asarray(scores_k1)
        idx_sorted_score = np.argsort(-scores_k1_arr)  # best (highest score) first

        M = min(len(edges_all), max(1, TOP_M))
        shortlist_idx = idx_sorted_score[:M]

        # If only K=1, we cannot talk about stability: pure K=1 choice
        if Klen == 1 or M == 1:
            best_idx_global = int(shortlist_idx[0])
            best_guessed, best_completed = cand_items[best_idx_global]
            rank1_val = 1      # best by construction
            stab_penalty = 0.0
            J_obj = float(w_rank1 * rank1_val)
        else:
            # (b) Rank trajectories across K for SHORTLIST
            M = len(shortlist_idx)
            rank_mat = np.zeros((M, Klen), dtype=float)

            for k_idx, S_k in enumerate(S_steps):
                # scores for shortlist candidates at step k
                scores_k = _score_edges_batch(
                    [list(edges_all[i]) for i in shortlist_idx],
                    S_k,
                    node_map,
                )
                scores_k = np.asarray(scores_k)
                order = np.argsort(-scores_k)  # best first
                ranks = np.empty(M, dtype=float)
                ranks[order] = np.arange(1, M + 1)
                rank_mat[:, k_idx] = ranks

            # r1: rank at K=1 for each candidate (within shortlist)
            r1 = rank_mat[:, 0]

            # stability penalty: average deterioration relative to K=1
            # (only penalize worse ranks; improvement is free)
            diff = rank_mat - r1[:, None]
            diff_pos = np.maximum(diff, 0.0)
            stab = diff_pos.mean(axis=1)

            # final objective J(U) = w_rank1 * r1 + w_stab * stab
            obj = w_rank1 * r1 + w_stab * stab

            best_row = int(np.argmin(obj))
            best_idx_global = int(shortlist_idx[best_row])
            best_guessed, best_completed = cand_items[best_idx_global]

            rank1_val = float(r1[best_row])
            stab_penalty = float(stab[best_row])
            J_obj = float(obj[best_row])

        # ---------- final correctness stats --------------------------------
        correct = tuple(g for g in best_guessed if g in true_missing_set)
        correct_count = len(correct)
        correct_ratio = correct_count / denom if denom > 0 else 1.0
        final_score_last = score_edge_last(best_completed, S_last, node_map)

        # cross-trial deduplication on final prediction
        if dedupe_by == "set":
            key_final = (frozenset(preserved_list), frozenset(best_guessed))
        else:
            key_final = (tuple(preserved_list), tuple(best_guessed))

        if key_final in seen:
            num_duplicates_skipped += 1
            continue
        seen.add(key_final)

        trial_record = {
            'trial_number': trial_idx,
            'preserved': tuple(preserved_list),
            'guessed':   list(best_guessed),
            'completed': tuple(best_completed),
            'score':     float(final_score_last),          # score at S_last
            'target_missing': tuple(target_missing),
            'correct':   correct,
            'correct_count': int(correct_count),
            'correct_ratio': float(correct_ratio),

            # NEW: info about the rank+stability objective
            'rank1': float(rank1_val),          # rank at K=1 in shortlist
            'stab_penalty': float(stab_penalty),
            'J_obj': float(J_obj),
        }

        if report_trace:
            trial_record['trace'] = trace

        trials_out.append(trial_record)

    return trials_out, num_duplicates_skipped


def guess_neighbors_refine_all_trials_two_stages(
    Em,
    S_steps,
    Vpool,
    node_map,
    trial,
    K,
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
    Greedy neighbor-guessing with refinement + simple two-stage candidate selection.

    Per-trial pipeline
    ------------------
    1) Split the true hyperedge Em into:
         - preserved_list
         - target_missing  (nodes to recover)

    2) Generate candidates via:
         - greedy fill
         - refinement passes (pivot-based)

       Every distinct (preserved_list, guessed) is stored as a candidate.

    3) Two-stage selection among candidates:

       Stage 1 (gatekeeper):
         - Score all candidates at K=1 (S_steps[0]).
         - Keep only the TOP_M best ones by this score.

       Stage 2 (stability filter):
         - On the shortlist, compute rank trajectories across all K:
               rank_k(U) from scores at each step.
         - Compute a simple "gap" per candidate:
               gap(U) = mean_k |rank_k(U) - mean_k rank_k(U)|
         - Filter out only the very unstable ones (gap(U) > tau),
           where tau is a high percentile (e.g. 90th).

       Final choice:
         - Among the remaining stable candidates, pick the one
           with the best K=1 score.
         - If everyone is filtered out, fallback to the global
           best by K=1 score.

    Returns
    -------
    trials_out, num_duplicates_skipped

    Each trial in trials_out has:
      - 'trial_number'
      - 'preserved'
      - 'guessed'
      - 'completed'
      - 'target_missing'
      - 'correct'
      - 'correct_count'
      - 'correct_ratio'
      - 'score'          (score at the last S_steps[-1])
      - optional 'trace' (refinement log)
    """
    import random
    import numpy as np

    rng = random.Random(seed)

    # ---------- Helpers ---------------------------------------------------
    def _score_edges_batch(edges, S, node_map):
        """
        Score a batch of hyperedges 'edges' on a single walk matrix S.
        """
        if not edges:
            return []
        scored = compute_hyperedge_scores(edges, S, node_map, methods=['js_generalized'])
        arr = scored['js_generalized']
        return [float(x) for x in arr]

    def greedy_fill(preserved, must_keep, need, S_steps, V_pool, node_map, K):
        """
        Basic greedy fill:
          - Start from preserved + must_keep.
          - At each step, pick node j (not used yet) that maximizes score at
            the current step (up to horizon K).
        """
        chosen = list(must_keep)
        used = set(preserved) | set(must_keep)
        for t in range(need):
            best_j, best_s = None, float("-inf")
            S_curr = S_steps[min(t, K - 1)]  # horizon used for selection
            for j in V_pool:
                if j in used:
                    continue
                cand_edge = preserved + chosen + [j]
                scored = compute_hyperedge_scores([cand_edge], S_curr, node_map, methods=['js_generalized'])
                s = float(scored['js_generalized'][0])
                if s > best_s:
                    best_s, best_j = s, j
            if best_j is None:
                break
            chosen.append(best_j)
            used.add(best_j)
        return chosen

    def score_edge_last(nodes_tuple, S_last, node_map):
        """
        Score a single hyperedge at the last walk matrix S_last.
        """
        scored_final = compute_hyperedge_scores([list(nodes_tuple)], S_last, node_map, methods=['js_generalized'])
        return float(scored_final['js_generalized'][0])

    # ---------- Normalize inputs ------------------------------------------
    Em_list = list(Em)
    V_pool  = sorted(set(Vpool))

    m = len(Em_list)
    if m == 0:
        return [], 0

    num_preserve = max(1, int(alpha * m))
    num_missing  = m - num_preserve
    if num_missing <= 0:
        raise ValueError("alpha is too high; no nodes left to guess.")

    S_last  = S_steps[-1]
    S_first = S_steps[0]      # used for K=1 scoring
    Klen    = len(S_steps)

    trials_out = []

    # Global dedup across trials (based on final (preserved, guessed))
    seen = set()
    num_duplicates_skipped = 0

    # ---------- Main loop over trials -------------------------------------
    for trial_idx in range(trial):
        # 1) Random preserved subset
        preserved_list = rng.sample(Em_list, num_preserve)
        target_missing = [x for x in Em_list if x not in preserved_list]
        true_missing_set = set(target_missing)
        denom = len(target_missing) if len(target_missing) > 0 else 1

        # 2) Local candidate bag for this trial:
        #    key -> (guessed_list, completed_tuple)
        local_cands = {}

        def _cand_key(glist):
            if dedupe_by == "set":
                return (frozenset(preserved_list), frozenset(glist))
            elif dedupe_by == "ordered":
                return (tuple(preserved_list), tuple(glist))
            else:
                raise ValueError("dedupe_by must be 'set' or 'ordered'.")

        # 3) Initial greedy completion (baseline candidate)
        guessed = greedy_fill(
            preserved=preserved_list,
            must_keep=[],
            need=num_missing,
            S_steps=S_steps,
            V_pool=V_pool,
            node_map=node_map,
            K=K,
        )
        completed = tuple(list(preserved_list) + guessed)
        best_score_last = score_edge_last(completed, S_last, node_map)

        # Add baseline candidate to local_cands
        key0 = _cand_key(guessed)
        local_cands[key0] = (list(guessed), completed)

        trace = []
        if report_trace:
            trace.append({
                'pass': 0,
                'pivot': None,
                'completed': completed,
                'score': best_score_last,
                'accepted': True,
            })

        # 4) Refinement passes (generate more candidates)
        no_improve_passes = 0
        if pivot_strategy not in ("cycle", "first"):
            raise ValueError("pivot_strategy must be 'cycle' or 'first'.")

        for p in range(1, n_passes + 1):
            if not guessed:
                # Nothing to refine
                if report_trace:
                    trace.append({
                        'pass': p,
                        'pivot': None,
                        'completed': completed,
                        'score': best_score_last,
                        'accepted': False,
                    })
                if early_stop:
                    break
                else:
                    continue

            # Choose pivot
            if pivot_strategy == "cycle":
                pivot = guessed[(p - 1) % len(guessed)]
            else:  # "first"
                pivot = guessed[0]

            must_keep = [pivot]
            need = max(0, num_missing - len(must_keep))

            new_guessed = greedy_fill(
                preserved=preserved_list,
                must_keep=must_keep,
                need=need,
                S_steps=S_steps,
                V_pool=V_pool,
                node_map=node_map,
                K=K
            )
            new_completed = tuple(list(preserved_list) + new_guessed)
            new_score_last = score_edge_last(new_completed, S_last, node_map)

            # Store candidate regardless of whether it improves
            key_ng = _cand_key(new_guessed)
            if key_ng not in local_cands:
                local_cands[key_ng] = (list(new_guessed), new_completed)

            improved = new_score_last > best_score_last
            if improved:
                guessed = list(new_guessed)
                completed = new_completed
                best_score_last = new_score_last
                no_improve_passes = 0
            else:
                no_improve_passes += 1

            if report_trace:
                trace.append({
                    'pass': p,
                    'pivot': pivot,
                    'completed': new_completed,
                    'score': new_score_last,
                    'accepted': bool(improved),
                })

            if early_stop and no_improve_passes >= patience:
                break

        # ---------- Two-stage selection over local_cands ------------------
        cand_items = list(local_cands.values())  # [(guessed_list, completed_tuple), ...]
        edges_all = [comp for (_, comp) in cand_items]
        if not edges_all:
            # Fallback: no candidates -> skip trial
            continue

        # Stage 1: score at K=1 for ALL candidates
        scores_k1 = _score_edges_batch([list(e) for e in edges_all], S_first, node_map)
        scores_k1_arr = np.asarray(scores_k1)
        idx_sorted_score = np.argsort(-scores_k1_arr)  # best first

        # Shortlist size M (e.g., 50 or all if fewer)
        TOP_M = 50
        M = min(len(edges_all), TOP_M)
        short_idx = idx_sorted_score[:M]

        # Stage 2: rank-gap stability filter on shortlist
        if Klen > 1 and M > 1:
            rank_mat = np.zeros((M, Klen), dtype=float)

            # Build rank matrix for the SHORTLIST only
            for k_idx, S_k in enumerate(S_steps):
                # scores for shortlist candidates at step k
                scores_k = _score_edges_batch(
                    [list(edges_all[i]) for i in short_idx],
                    S_k,
                    node_map
                )
                scores_k = np.asarray(scores_k)
                order = np.argsort(-scores_k)  # best first
                ranks = np.empty(M, dtype=float)
                ranks[order] = np.arange(1, M + 1)
                rank_mat[:, k_idx] = ranks

            mean_rank = rank_mat.mean(axis=1)
            gap = np.mean(np.abs(rank_mat - mean_rank[:, None]), axis=1)

            # Threshold tau = high percentile of gap (e.g. 90%)
            tau = float(np.percentile(gap, 90.0))
            ok_rows = [r for r in range(M) if gap[r] <= tau]
        else:
            # If only one K or only one candidate, keep all shortlist
            ok_rows = list(range(M))

        # Choose best candidate:
        if ok_rows:
            # Among acceptable candidates, pick highest K=1 score
            best_row = max(ok_rows, key=lambda r: scores_k1_arr[short_idx[r]])
            best_idx_global = int(short_idx[best_row])
        else:
            # If everybody filtered out by gap, fallback to pure K=1 best
            best_idx_global = int(idx_sorted_score[0])

        best_guessed, best_completed = cand_items[best_idx_global]

        # ---------- Final correctness stats -------------------------------
        correct = tuple(g for g in best_guessed if g in true_missing_set)
        correct_count = len(correct)
        correct_ratio = correct_count / denom if denom > 0 else 1.0

        final_score_last = score_edge_last(best_completed, S_last, node_map)

        # Cross-trial dedup based on final prediction
        if dedupe_by == "set":
            key_final = (frozenset(preserved_list), frozenset(best_guessed))
        else:  # "ordered"
            key_final = (tuple(preserved_list), tuple(best_guessed))

        if key_final in seen:
            num_duplicates_skipped += 1
            continue
        seen.add(key_final)

        trial_record = {
            'trial_number': trial_idx,
            'preserved': tuple(preserved_list),
            'guessed':   list(best_guessed),
            'completed': tuple(best_completed),
            'score':     float(final_score_last),          # score at S_last
            'target_missing': tuple(target_missing),
            'correct':   correct,
            'correct_count': int(correct_count),
            'correct_ratio': float(correct_ratio),
        }

        if report_trace:
            trial_record['trace'] = trace

        trials_out.append(trial_record)

    return trials_out, num_duplicates_skipped



def guess_neighbors_refine_all_trials_original(
    Em,
    S_steps,
    Vpool,
    node_map,
    trial,
    K,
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

    Conventions:
    - score_curve: BEST score so far after each pass (includes pass 0), using S_last.
    - score_true_last: score of TRUE edge (preserved + target_missing) at S_last.
    - score_gap_best_vs_true: score_true_last - best_score (scalar).
    - score_gap_curve_best_vs_true: elementwise (score_true_last - best_so_far) over passes.
    - score_over_k_pred/true/gap: per-k curves for FINAL predicted vs TRUE edges.
    """
    import random
    rng = random.Random(seed)

    def greedy_fill(preserved, must_keep, need, S_steps, V_pool, node_map, K):
        chosen = list(must_keep)
        used = set(preserved) | set(must_keep)
        for t in range(need):
            best_j, best_s = None, float("-inf")
            S_curr = S_steps[min(t,K - 1)]  # horizon used for selection
            for j in V_pool:
                if j in used:
                    continue
                cand_edge = preserved + chosen + [j]
                scored = compute_hyperedge_scores([cand_edge], S_curr, node_map, methods=['js_generalized'])
                s = float(scored['js_generalized'][0])
                if s > best_s:
                    best_s, best_j = s, j
            if best_j is None:
                break
            chosen.append(best_j)
            used.add(best_j)
        return chosen

    def score_edge_last(nodes_tuple, S_last, node_map):
        scored_final = compute_hyperedge_scores([list(nodes_tuple)], S_last, node_map, methods=['js_generalized'])
        return float(scored_final['js_generalized'][0])

    def score_edge_over_k(nodes_tuple, S_steps, node_map):
        out = []
        lt = list(nodes_tuple)
        for S in S_steps:
            scored = compute_hyperedge_scores([lt], S, node_map, methods=['js_generalized'])
            out.append(float(scored['js_generalized'][0]))
        return out

    # Normalize inputs
    Em_list = list(Em)
    V_pool  = sorted(set(Vpool))

    m = len(Em_list)
    if m == 0:
        return [], 0

    num_preserve = max(1, int(alpha * m))
    num_missing  = m - num_preserve
    if num_missing <= 0:
        raise ValueError("alpha is too high; no nodes left to guess.")

    S_last = S_steps[-1]
    trials_out = []

    # Deduplication
    seen = set()
    num_duplicates_skipped = 0

    for trial_idx in range(trial):
        # preserved subset
        preserved_list = rng.sample(Em_list, num_preserve)
        target_missing = [x for x in Em_list if x not in preserved_list]
        true_edge = tuple(preserved_list + target_missing)

        # initial greedy fill
        guessed = greedy_fill(
            preserved=preserved_list,
            must_keep=[],
            need=num_missing,
            S_steps=S_steps,
            V_pool=V_pool,
            node_map=node_map,
            K=K,
        )
        completed = tuple(list(preserved_list) + guessed)
        best_score = score_edge_last(completed, S_last, node_map)

        # best-so-far evolution (includes pass 0)
        best_score_curve = [best_score]

        trace = []
        if report_trace:
            trace.append({
                'pass': 0,
                'pivot': None,
                'completed': completed,
                'score': best_score,
                'accepted': True,
                'best_so_far': best_score,
            })

        # refinement passes
        no_improve_passes = 0
        if pivot_strategy not in ("cycle", "first"):
            raise ValueError("pivot_strategy must be 'cycle' or 'first'.")

        for p in range(1, n_passes + 1):
            if not guessed:
                # plateau record
                best_score_curve.append(best_score_curve[-1])
                if report_trace:
                    trace.append({
                        'pass': p, 'pivot': None, 'completed': completed,
                        'score': best_score, 'accepted': False, 'best_so_far': best_score_curve[-1]
                    })
                if early_stop:
                    break
                else:
                    continue

            pivot = guessed[(p - 1) % len(guessed)] if pivot_strategy == "cycle" else guessed[0]
            must_keep = [pivot]
            need = max(0, num_missing - len(must_keep))

            new_guessed = greedy_fill(
                preserved=preserved_list,
                must_keep=must_keep,
                need=need,
                S_steps=S_steps,
                V_pool=V_pool,
                node_map=node_map,
                K=K
            )
            new_completed = tuple(list(preserved_list) + new_guessed)
            new_score = score_edge_last(new_completed, S_last, node_map)

            improved = new_score > best_score
            if improved:
                guessed = list(new_guessed)
                completed = new_completed
                best_score = new_score
                no_improve_passes = 0
            else:
                no_improve_passes += 1

            best_score_curve.append(max(best_score_curve[-1], new_score))

            if report_trace:
                trace.append({
                    'pass': p,
                    'pivot': pivot,
                    'completed': new_completed,
                    'score': new_score,
                    'accepted': bool(improved),
                    'best_so_far': best_score_curve[-1],
                })

            if early_stop and no_improve_passes >= patience:
                break

        # correctness stats
        correct = tuple(g for g in guessed if g in target_missing)
        correct_count = len(correct)
        denom = len(target_missing)
        correct_ratio = (correct_count / denom) if denom > 0 else 1.0

        # per-k curves for FINAL predicted vs TRUE
        score_over_k_pred = score_edge_over_k(completed, S_steps, node_map)
        score_over_k_true = score_edge_over_k(true_edge,   S_steps, node_map)
        score_over_k_gap  = [t - p for t, p in zip(score_over_k_true, score_over_k_pred)]

        # ---- GAP requested: target – best (at S_last) + its pass-wise evolution
        score_true_last = score_edge_last(true_edge, S_last, node_map)
        score_gap_best_vs_true = score_true_last - best_score
        score_gap_curve_best_vs_true = [score_true_last - s for s in best_score_curve]

        # dedup key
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
            'score':     best_score,                    # best score at S_last
            'target_missing': tuple(target_missing),
            'correct':   correct,
            'correct_count': int(correct_count),
            'correct_ratio': float(correct_ratio),

            # Best-so-far evolution & gaps vs TRUE
            'score_curve': best_score_curve,            # best-so-far per pass (S_last)
            'score_true_last': score_true_last,         # scalar
            'score_gap_best_vs_true': score_gap_best_vs_true,              # scalar: true - best
            'score_gap_curve_best_vs_true': score_gap_curve_best_vs_true,  # per-pass: true - best_so_far

            # Per-k scores for final edges
            'score_over_k_pred': score_over_k_pred,
            'score_over_k_true': score_over_k_true,
            'score_over_k_gap':  score_over_k_gap,

            **({'trace': trace} if report_trace else {})
        })

    return trials_out, num_duplicates_skipped

def guess_neighbors_refine_all_trials_plot(
    Em,
    S_steps,
    Vpool,
    node_map,
    trial,
    K,
    alpha=0.5,
    seed=42,
    n_passes=5,
    pivot_strategy="cycle",   # "cycle" or "first"
    early_stop=True,
    patience=1,
    report_trace=True,
    dedupe_by="set",          # "set" (order-independent) or "ordered"
    # --- NEW plotting knobs ---
    plot_progress=True,
    plot_each_trial=True,
    ax=None,
    show=True,
    title_prefix="",
    linewidth=2.5,
    marker="o",
):
    """
    Iterative refinement with deduplication + progress plot.

    NEW:
    - If plot_progress is True, for each trial we plot:
        • best-so-far score vs refinement iteration (pass 0 = initial greedy fill)
        • horizontal line: score of the original hyperedge (Em)
      Use `plot_each_trial=False` to collect multiple trials on the same axes (pass your own `ax`).

    Returns:
        trials_out, num_duplicates_skipped
    """
    import random
    rng = random.Random(seed)

    # --- helpers ---
    def greedy_fill(preserved, must_keep, need, S_steps, V_pool, node_map, K):
        chosen = list(must_keep)
        used = set(preserved) | set(must_keep)
        for t in range(need):
            best_j, best_score = None, float("-inf")
            #S_curr = S_steps[min(t, K - 1)]
            S_curr= S_steps[K - 1]
            for j in V_pool:
                if j in used:
                    continue
                cand_edge = preserved + chosen + [j]
                scored = compute_hyperedge_scores([cand_edge], S_curr, node_map, methods=['js_generalized'])
                s = float(scored['js_generalized'][0])
                if s > best_score:
                    print('best score update', s)
                    best_score, best_j = s, j
            if best_j is None:
                break
            chosen.append(best_j)
            used.add(best_j)
        return chosen

    def score_edge(nodes_tuple, S_last, node_map):
        scored_final = compute_hyperedge_scores([list(nodes_tuple)], S_last, node_map, methods=['js_generalized'])
        return float(scored_final['js_generalized'][0])

    # --- normalize inputs ---
    Em_list = list(Em)
    V_pool  = sorted(set(Vpool))  # stable tie-breaking

    m = len(Em_list)
    if m == 0:
        return [], 0

    num_preserve = max(1, int(alpha * m))
    num_missing  = m - num_preserve
    if num_missing <= 0:
        raise ValueError("alpha is too high; no nodes left to guess.")

    # Use K-aware "last" score matrix (falls back if K > len(S_steps))
    S_last = S_steps[min(max(K-1, 0), len(S_steps)-1)]
    # Score of the original hyperedge (constant reference line)
    original_score = score_edge(tuple(Em_list), S_last, node_map)

    trials_out = []
    seen = set()
    num_duplicates_skipped = 0

    # Prepare axes if plotting all trials together
    import matplotlib.pyplot as plt
    if plot_progress and ax is None and not plot_each_trial:
        _, ax = plt.subplots(figsize=(7, 4.5))

    for trial_idx in range(trial):
        # --- preserved subset & initial greedy guess ---
        preserved_list = rng.sample(Em_list, num_preserve)
        target_missing = [x for x in Em_list if x not in preserved_list]

        guessed = greedy_fill(
            preserved=preserved_list,
            must_keep=[],
            need=num_missing,
            S_steps=S_steps,
            V_pool=V_pool,
            node_map=node_map,
            K=K,
        )
        completed = tuple(list(preserved_list) + guessed)
        best_score = score_edge(completed, S_last, node_map)

        # --- trace bookkeeping (both for return + plotting) ---
        trace = []
        iter_ids = [0]                 # iteration index: 0 = initial greedy
        raw_scores = [best_score]      # raw score at each pass (pre-accept check)
        best_so_far = [best_score]     # cumulative max

        if report_trace:
            trace.append({'pass': 0, 'pivot': None, 'completed': completed, 'score': best_score})

        # --- refinement passes ---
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
                node_map=node_map,
                K=K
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

            # record for plotting
            iter_ids.append(p)
            raw_scores.append(new_score)
            best_so_far.append(max(best_so_far[-1], new_score))

            if report_trace:
                trace.append({
                    'pass': p, 'pivot': pivot, 'completed': new_completed,
                    'score': new_score, 'accepted': bool(improved),
                    'best_so_far': best_so_far[-1],
                })

            if early_stop and no_improve_passes >= patience:
                break

        # --- correctness summary ---
        correct = tuple(g for g in guessed if g in target_missing)
        correct_count = len(correct)
        denom = len(target_missing)
        correct_ratio = (correct_count / denom) if denom > 0 else 1.0

        # --- deduplication key ---
        if dedupe_by == "set":
            key = (frozenset(preserved_list), frozenset(guessed))
        elif dedupe_by == "ordered":
            key = (tuple(preserved_list), tuple(guessed))
        else:
            raise ValueError("dedupe_by must be 'set' or 'ordered'.")

        if key in seen:
            num_duplicates_skipped += 1
        else:
            seen.add(key)
            trials_out.append({
                'trial_number': trial_idx,
                'preserved': tuple(preserved_list),
                'guessed':   list(guessed),
                'completed': completed,
                'score':     best_score,  # last-step (best) score
                'target_missing': tuple(target_missing),
                'correct':   correct,
                'correct_count': int(correct_count),
                'correct_ratio': float(correct_ratio),
                'original_score': float(original_score),
                **({'trace': trace} if report_trace else {}),
                # also return the plotting series so you can re-plot later if needed
                'progress': {
                    'iter': iter_ids,
                    'raw_scores': raw_scores,
                    'best_so_far': best_so_far,
                }
            })

        # --- plot for this trial (or accumulate) ---
        if plot_progress:
            # choose axes
            _ax = ax
            if plot_each_trial:
                _, _ax = plt.subplots(figsize=(7, 4.5))

            # curves
            _ax.plot(iter_ids, best_so_far, marker=marker, linewidth=linewidth, label=f"Best score (trial {trial_idx})")
            _ax.plot(iter_ids, raw_scores, marker=marker, linewidth=1.0, linestyle="--", label=f"Raw score (trial {trial_idx})")

            # reference line: original hyperedge score
            _ax.axhline(original_score, linestyle=":", linewidth=linewidth,
                        label=f"Original edge score = {original_score:.4f}")

            # cosmetics
            ttl = (title_prefix + " " if title_prefix else "") + f"Score evolution (trial {trial_idx})"
            _ax.set_title(ttl)
            _ax.set_xlabel("Refinement pass")
            _ax.set_ylabel("Score (js_generalized)")
            _ax.set_xticks(iter_ids)
            _ax.grid(True, alpha=0.3)
            _ax.legend(loc="best")

            if plot_each_trial and show:
                import matplotlib.pyplot as plt
                plt.tight_layout()
                plt.show()

    # if plotting all trials on one axes
    if plot_progress and (not plot_each_trial) and show and ax is not None:
        import matplotlib.pyplot as plt
        plt.tight_layout()
        plt.show()
    elif plot_progress and (not plot_each_trial) and show and ax is None:
        # we created our own fig earlier
        import matplotlib.pyplot as plt
        plt.tight_layout()
        plt.show()

    return trials_out, num_duplicates_skipped

def guess_neighbors_refine_all_trials_old(
    Em,
    S_steps,
    Vpool,
    node_map,
    trial,
    K,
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

    def greedy_fill(preserved, must_keep, need, S_steps, V_pool, node_map, K):
        K = K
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

    #K = len(S_steps)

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
            node_map=node_map,
            K = K,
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
                node_map=node_map,
                K=K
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

def guess_neighbors_refine_all_trials_Top_N_old(
    Em,
    S_steps,
    Vpool,
    node_map,
    trial,
    K,
    alpha=0.5,
    seed=42,
    n_passes=5,
    pivot_strategy="cycle",   # "cycle" or "first"
    early_stop=True,
    patience=1,
    report_trace=True,
    dedupe_by="set",          # "set" (order-independent) or "ordered"
    topN=5,                   # how many completed guesses to keep per trial

    # --- NEW: real branching so Top-N differs ---
    branch_per_parent=3,      # children kept per partial at each layer
    beam_width=50,            # partials kept per layer after pruning

    # --- Optional multi-K objective (default keeps original: last-K only) ---
    objective="lastK",        # {"lastK","wlong"}
    w_long_mode="exp",        # {"exp","linear","poly","custom"} for objective="wlong"
    w_long_param=1.2,
    w_long=None               # np.ndarray of length K-1 for custom weights over k=2..K
):
    """
    Iterative refinement with narrow-beam Top-N (NO K=1 guard; original scoring kept).

    Core behavior preserved:
      - Growth uses S_curr = S_steps[min(t, K-1)] at step t (0-based).
      - Final ranking defaults to the last-step score S_last (objective="lastK"),
        exactly like your original implementation.

    Changes:
      - Beam actually branches (branch_per_parent, beam_width) so Top-N > 1 produces
        distinct candidates and your Top-N metrics aren’t identical across N.
      - Optional objective="wlong": rank by a weighted sum of scores for k=2..K
        (normalized weights). Defaults to "lastK" to match original behavior.

    Returns (trials_out, num_duplicates_skipped).
    """
    import random
    import numpy as np

    # -------------------- helpers --------------------
    def _score_edge_single(edge_nodes, S):
        scored = compute_hyperedge_scores([edge_nodes], S, node_map, methods=['js_generalized'])
        return float(scored['js_generalized'][0])

    def _scores_allK(edge_nodes, S_steps_local, K_eff_local):
        return [_score_edge_single(edge_nodes, S_steps_local[k]) for k in range(K_eff_local)]

    def _long_weights(K_eff_local, mode, param, custom):
        if K_eff_local <= 1:
            return np.array([], dtype=float)
        if custom is not None:
            w = np.array(custom, dtype=float)
            if len(w) != K_eff_local - 1:
                raise ValueError("w_long must have length K-1 for k=2..K.")
        else:
            idx = np.arange(1, K_eff_local)  # 1 -> k=2 .. K_eff-1 -> k=K
            if mode == "exp":
                w = (float(param) ** idx)
            elif mode == "linear":
                w = idx.astype(float)
            elif mode == "poly":
                w = (idx.astype(float)) ** float(param)
            else:
                w = np.ones(K_eff_local - 1, dtype=float)
        s = w.sum()
        return (w / s) if s > 0 else w

    def _objective_score(edge_nodes, S_steps_local, K_eff_local, w_long_vec):
        if K_eff_local <= 0:
            return 0.0, 0.0  # (obj, lastK)
        lastK = _score_edge_single(edge_nodes, S_steps_local[K_eff_local - 1])
        if objective == "lastK":
            return float(lastK), float(lastK)
        # objective == "wlong": weighted sum over k=2..K
        if K_eff_local == 1 or len(w_long_vec) == 0:
            return float(lastK), float(lastK)
        allk = _scores_allK(edge_nodes, S_steps_local, K_eff_local)
        Fl = float(sum(w_long_vec[k-1] * allk[k] for k in range(1, K_eff_local)))
        return float(Fl), float(lastK)

    def _best_extensions(preserved, chosen, used, S_steps_local, V_pool, K_eff_local, take):
        """
        Return up to 'take' best next nodes by S_curr (original criterion),
        together with their S_curr scores for stable ordering.
        """
        t = len(chosen)
        S_curr = S_steps_local[min(t, K_eff_local - 1)]
        pool = [j for j in V_pool if j not in used]
        if not pool:
            return []
        edges = [preserved + chosen + [j] for j in pool]
        scores = [_score_edge_single(e, S_curr) for e in edges]
        idxs = sorted(range(len(pool)),
                      key=lambda i: (scores[i], pool[i]),
                      reverse=True)[:max(1, int(take))]
        return [(pool[i], scores[i]) for i in idxs]

    def _beam_fill_topN_branching(preserved, num_missing, S_steps_local, V_pool, K_eff_local,
                                  topN_local, take_children, beam_keep):
        """
        Branching beam on S_curr (original rule). Produces up to topN completed guesses.
        """
        beam = [ ([], set(preserved), float("-inf"), ()) ]  # (chosen, used, last_Scurr, tie_key)

        for _ in range(num_missing):
            next_partials = []
            for chosen, used, _, _ in beam:
                for nxt, sc in _best_extensions(preserved, chosen, used, S_steps_local,
                                                V_pool, K_eff_local, take_children):
                    new = chosen + [nxt]
                    next_partials.append((new, used | {nxt}, sc, tuple(new)))

            if not next_partials:
                break

            # sort & dedupe within layer
            next_partials.sort(key=lambda x: (x[2], x[3]), reverse=True)
            deduped, seen = [], set()
            for ch, us, sc, key in next_partials:
                if key in seen:
                    continue
                seen.add(key)
                deduped.append((ch, us, sc, key))

            beam = deduped[:max(1, int(beam_keep))]

        outs = [ch for (ch, _, _, _) in beam if len(ch) == num_missing]
        return outs[:topN_local] if outs else []

    def _refine_once(preserved, guessed, num_missing, S_steps_local, V_pool,
                     K_eff_local, w_long_vec_local, n_passes_local,
                     pivot_strategy_local, early_stop_local, patience_local):
        """
        Lightweight refinement: pivot+refill using ORIGINAL growth rule (S_curr),
        accept iff objective score strictly improves (tie broken by lastK).
        """
        def _greedy_refill(must_keep):
            chosen = list(must_keep)
            used = set(preserved) | set(must_keep)
            for _ in range(max(0, num_missing - len(must_keep))):
                exts = _best_extensions(preserved, chosen, used, S_steps_local,
                                        V_pool, K_eff_local, take=1)
                if not exts:
                    break
                best_j, _ = exts[0]
                chosen.append(best_j)
                used.add(best_j)
            return chosen

        best = list(guessed)
        edge_best = preserved + best
        obj_best, lastK_best = _objective_score(edge_best, S_steps_local, K_eff_local, w_long_vec_local)

        if pivot_strategy_local not in ("cycle", "first"):
            raise ValueError("pivot_strategy must be 'cycle' or 'first'.")

        no_improve = 0
        for p in range(1, n_passes_local + 1):
            if not best:
                break
            pivot = best[(p - 1) % len(best)] if pivot_strategy_local == "cycle" else best[0]
            cand = _greedy_refill([pivot])

            edge_c = preserved + cand
            obj_c, lastK_c = _objective_score(edge_c, S_steps_local, K_eff_local, w_long_vec_local)

            accept = (obj_c > obj_best + 1e-15) or (abs(obj_c - obj_best) <= 1e-15 and lastK_c > lastK_best)
            if accept:
                best, obj_best, lastK_best = cand, obj_c, lastK_c
                no_improve = 0
            else:
                no_improve += 1
            if early_stop_local and no_improve >= patience_local:
                break

        return best, float(obj_best), float(lastK_best)

    # -------------------- normalize inputs --------------------
    Em_list = list(Em)
    m = len(Em_list)
    if m == 0:
        return [], 0

    rng = random.Random(seed)
    V_pool = sorted(set(Vpool))  # stable tie-breaks

    num_preserve = max(1, int(alpha * m))
    num_missing  = m - num_preserve
    if num_missing <= 0:
        raise ValueError("alpha is too high; no nodes left to guess.")

    K_eff = max(1, min(int(K), len(S_steps)))
    w_long_vec = _long_weights(K_eff, w_long_mode, w_long_param, w_long) if objective == "wlong" else None

    trials_out = []
    seen_global = set()   # global de-dup across trials
    num_duplicates_skipped = 0

    # -------------------- main loop over randomized trials --------------------
    for trial_idx in range(trial):
        preserved_list = rng.sample(Em_list, num_preserve)
        target_missing = [x for x in Em_list if x not in preserved_list]

        # Branching beam grown by ORIGINAL S_curr rule
        guessed_list = _beam_fill_topN_branching(
            preserved=preserved_list,
            num_missing=num_missing,
            S_steps_local=S_steps,
            V_pool=V_pool,
            K_eff_local=K_eff,
            topN_local=max(topN, 1),
            take_children=branch_per_parent,
            beam_keep=beam_width
        )
        if not guessed_list:
            continue  # couldn’t grow any candidate

        # Optional refinement, then score
        scored = []
        for g in guessed_list:
            g2, obj_s, lastK_s = _refine_once(
                preserved=preserved_list,
                guessed=g,
                num_missing=num_missing,
                S_steps_local=S_steps,
                V_pool=V_pool,
                K_eff_local=K_eff,
                w_long_vec_local=w_long_vec,
                n_passes_local=n_passes,
                pivot_strategy_local=pivot_strategy,
                early_stop_local=early_stop,
                patience_local=patience
            )
            edge = tuple(preserved_list + g2)

            correct = tuple(x for x in g2 if x in target_missing)
            denom = len(target_missing) or 1
            ratio = len(correct) / denom

            # ranking by objective, tie-break by lastK then lex edge
            scored.append((g2, edge, float(obj_s), float(lastK_s), correct, len(correct), float(ratio)))

        if not scored:
            continue

        scored.sort(key=lambda z: (z[2], z[3], z[1]), reverse=True)

        # Global de-dup across trials (per-candidate)
        kept = []
        for g2, edge, obj_s, lastK_s, corr, cc, rr in scored:
            if dedupe_by == "set":
                key = (frozenset(preserved_list), frozenset(g2))
            elif dedupe_by == "ordered":
                key = (tuple(preserved_list), tuple(g2))
            else:
                raise ValueError("dedupe_by must be 'set' or 'ordered'.")

            if key in seen_global:
                num_duplicates_skipped += 1
                continue
            seen_global.add(key)
            kept.append((g2, edge, obj_s, lastK_s, corr, cc, rr))
            if len(kept) >= topN:
                break

        if not kept:
            continue

        # Expose top-1 fields for backward-compat (score = lastK to match original)
        g1, e1, obj1, lastK1, corr1, cc1, rr1 = kept[0]

        trial_record = {
            'trial_number': trial_idx,
            'preserved': tuple(preserved_list),
            'target_missing': tuple(target_missing),

            # legacy fields (keep 'score' as S_last like original)
            'guessed':   list(g1),
            'completed': e1,
            'score':     float(lastK1),         # last-K score (original behavior)
            'correct':   tuple(corr1),
            'correct_count': int(cc1),
            'correct_ratio': float(rr1),

            # full Top-N payload
            'topN_guessed':   [list(g) for (g, _, _, _, _, _, _) in kept],
            'topN_completed': [comp     for (_, comp, _, _, _, _, _) in kept],
            'topN_scores':    [float(s) for (_, _, _, s, _, _, _) in kept],   # last-K scores (back-compat)
            'topN_lastK':     [float(s) for (_, _, _, s, _, _, _) in kept],
            'topN_obj':       [float(o) for (_, _, o, _, _, _, _) in kept],   # objective scores used for ranking
        }

        if report_trace:
            trial_record['trace'] = [
                {'pass': 0, 'pivot': None,
                 'completed': e1,
                 'score_lastK': float(lastK1),
                 'score_obj': float(obj1),
                 'accepted': True}
            ]

        trials_out.append(trial_record)

    return trials_out, num_duplicates_skipped


def guess_neighbors_partition_beamsearch_fast(
    Em,
    S_steps,
    Vpool,
    node_map,
    trial,
    K,
    alpha=0.5,
    seed=42,

    # ---- speed knobs ----
    pool_size=48,              # |C|, keeps runtime low (try 32–64)
    pool_head_frac=0.4,        # fraction of C from head (k<=1); rest from tail
    beam_width=8,              # beam over C only
    branch_top=10,             # per partial, try top-j from C\used
    use_local_1swap=False,     # cheap final polish (default off)

    # ---- objective controls ----
    head_mass=0.65,            # k=0..1 keep weight
    tail_decay_mode="exp",     # {"exp","flat"} for k>=2
    tail_decay_base=1.15,
    stability_gamma=0.0,
    method_score="js_generalized",

    report_trace=True,
    dedupe_by="set",           # "set" or "ordered"
):
    """
    Fast global search:
      1) Build a small candidate pool C mixing head- and tail-ranked nodes.
      2) Beam search over C with deterministic greedy completion by tail-proxy.
      3) (Optional) single 1-swap hill climb.

    Returns (trials_out, num_duplicates_skipped).
    """
    import random, math
    rng = random.Random(seed)

    # ---------- weights & scoring ----------
    def _tail_raw(K, mode="exp", base=1.15):
        if K <= 2: return []
        if mode == "flat": return [1.0]*(K-2)
        return [base ** (-(k-1)) for k in range(2, K)]

    def _weights(K, head_mass=0.65):
        if K <= 0: return []
        if K == 1: return [1.0]
        tail_mass = 1.0 - head_mass
        w0 = w1 = head_mass/2.0
        w = [w0, w1]
        if K > 2:
            tr = _tail_raw(K, tail_decay_mode, tail_decay_base)
            s = sum(tr) or 1.0
            w.extend([tail_mass * x / s for x in tr])
        S = sum(w) or 1.0
        return [x/S for x in w]

    w_full = _weights(K, head_mass=head_mass)
    w_tail = _weights(K, head_mass=0.0)
    w_head = _weights(K, head_mass=1.0) if K >= 2 else [1.0]

    _perk_cache = {}
    def perk(nodes):
        key = frozenset(nodes)
        if key in _perk_cache:
            return _perk_cache[key]
        vals = []
        upto = min(K, len(S_steps))
        for kk in range(upto):
            sc = compute_hyperedge_scores([list(nodes)], S_steps[kk], node_map, methods=[method_score])
            vals.append(float(sc[method_score][0]))
        while len(vals) < K:
            sc = compute_hyperedge_scores([list(nodes)], S_steps[-1], node_map, methods=[method_score])
            vals.append(float(sc[method_score][0]))
        _perk_cache[key] = vals
        return vals

    def agg(per_k, w):
        mu = sum(wk*sk for wk, sk in zip(w, per_k))
        if stability_gamma > 0.0 and len(per_k) >= 2:
            m = sum(per_k)/len(per_k)
            var = sum((s-m)**2 for s in per_k) / (len(per_k)-1)
            mu -= stability_gamma * var
        return mu

    def head_proxy(nodes):
        s = perk(nodes)
        if K == 1: return s[0]
        return 0.5*s[0] + 0.5*s[1]

    def tail_proxy(nodes):
        s = perk(nodes)
        return sum(wk*sk for wk, sk in zip(w_tail, s))

    # ---------- complete quickly (deterministic fill) ----------
    def greedy_complete_from_pool(preserved, chosen, need, used, pool_list):
        curr = list(chosen)
        used_local = set(used)
        remain = [x for x in pool_list if x not in used_local]
        for _ in range(need - len(curr)):
            if not remain: break
            # pick argmax tail-proxy among remaining
            best_j, best_v = None, -float('inf')
            for j in remain:
                v = tail_proxy(preserved + curr + [j])
                if v > best_v:
                    best_v, best_j = v, j
            curr.append(best_j)
            used_local.add(best_j)
            remain.remove(best_j)
        comp = tuple(list(preserved) + curr)
        return comp, agg(perk(comp), w_full)

    # ---------- small candidate pool C ----------
    def build_pool(preserved, used, V_all):
        # rank all nodes once by head & tail using (preserved + [j])
        head_scores, tail_scores = [], []
        for j in V_all:
            if j in used: continue
            base = preserved + [j]
            head_scores.append((head_proxy(base), j))
            tail_scores.append((tail_proxy(base), j))
        head_scores.sort(reverse=True, key=lambda x: x[0])
        tail_scores.sort(reverse=True, key=lambda x: x[0])

        n_head = int(pool_size * pool_head_frac)
        n_tail = max(0, pool_size - n_head)

        pool = []
        pool.extend([j for _, j in head_scores[:n_head]])
        for _, j in tail_scores:
            if j not in pool:
                pool.append(j)
            if len(pool) >= pool_size:
                break
        return pool

    # ---------- beam over C only ----------
    def search_once(preserved, num_missing):
        used0 = set(preserved)
        pool = build_pool(preserved, used0, V_pool)

        beam = [{'chosen': [], 'used': set(used0), 'score_est': -float('inf'), 'comp': None}]

        for depth in range(num_missing):
            next_pool = []
            for st in beam:
                chosen, used = st['chosen'], st['used']
                # screen candidates within C only
                cand = [j for j in pool if j not in used]
                if not cand: continue
                # rank by tail-proxy quickly
                scored = []
                for j in cand:
                    scored.append((tail_proxy(preserved + chosen + [j]), j))
                scored.sort(reverse=True, key=lambda x: x[0])
                scored = scored[:max(1, min(branch_top, len(scored)))]
                for _, j in scored:
                    new_chosen = chosen + [j]
                    new_used = set(used); new_used.add(j)
                    comp, est = greedy_complete_from_pool(preserved, new_chosen, num_missing, new_used, pool)
                    next_pool.append({'chosen': new_chosen, 'used': new_used, 'score_est': est, 'comp': comp})
            if not next_pool:
                break
            next_pool.sort(reverse=True, key=lambda z: z['score_est'])
            beam = next_pool[:max(1, min(beam_width, len(next_pool)))]

        if not beam:
            # fallback: complete directly from empty
            comp, est = greedy_complete_from_pool(preserved, [], num_missing, set(preserved), pool)
            return comp, est
        best = max(beam, key=lambda z: z['score_est'])
        return best['comp'], best['score_est']

    # ---------- optional micro local polish ----------
    def local_1swap(comp):
        if not use_local_1swap or comp is None:
            return comp
        preserved = list(comp[:num_preserve])
        guessed   = list(comp[num_preserve:])
        used = set(comp)
        outside = [v for v in V_pool if v not in used]
        best = comp
        best_s = agg(perk(comp), w_full)
        # try a few random swaps
        tries = min(8, len(guessed)*max(1, len(outside)//max(1, len(guessed))))
        for _ in range(tries):
            if not guessed or not outside: break
            gi = rng.randrange(len(guessed))
            oi = rng.randrange(len(outside))
            g, o = guessed[gi], outside[oi]
            if o in preserved: continue
            new_guess = guessed[:]; new_guess[gi] = o
            new_comp = tuple(preserved + new_guess)
            s = agg(perk(new_comp), w_full)
            if s > best_s:
                best, best_s = new_comp, s
        return best

    # ---------- main ----------
    Em_list = list(Em)
    V_pool  = sorted(set(Vpool))
    m = len(Em_list)
    if m == 0:
        return [], 0

    num_preserve = max(1, int(alpha * m))
    num_missing  = m - num_preserve
    if num_missing <= 0:
        raise ValueError("alpha too high; no nodes left to guess.")

    trials_out = []
    seen = set()
    num_duplicates_skipped = 0

    for trial_idx in range(trial):
        preserved_list = rng.sample(Em_list, num_preserve)
        target_missing = [x for x in Em_list if x not in preserved_list]

        completed, est = search_once(preserved_list, num_missing)
        completed = local_1swap(completed)
        guessed = [x for x in completed if x not in preserved_list]

        correct = tuple(g for g in guessed if g in target_missing)
        correct_count = len(correct)
        denom = len(target_missing)
        correct_ratio = (correct_count / denom) if denom > 0 else 1.0

        if report_trace:
            trace = [{'stage': 'end', 'completed': completed, 'score': float(agg(perk(completed), w_full))}]
        else:
            trace = None

        # dedupe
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

        out = {
            'trial_number': trial_idx,
            'preserved': tuple(preserved_list),
            'guessed':   list(guessed),
            'completed': tuple(completed),
            'score':     float(agg(perk(completed), w_full)),
            'target_missing': tuple(target_missing),
            'correct':   correct,
            'correct_count': int(correct_count),
            'correct_ratio': float(correct_ratio),
        }
        if trace is not None:
            out['trace'] = trace
        trials_out.append(out)

    return trials_out, num_duplicates_skipped

def guess_neighbors_hierarchical(
    Em,
    S_steps,
    Vpool,
    node_map,
    trial,
    K,
    alpha=0.5,
    seed=42,
    n_passes=5,          # unused (kept for API compatibility)
    pivot_strategy="cycle",  # unused
    early_stop=True,     # unused
    patience=1,          # unused
    report_trace=True,
    dedupe_by="set"      # "set" (order-independent) or "ordered"
):
    """
    Progressive shrinking-K subset selection.

    For each trial:
      1) Randomly split the true edge Em into preserved (size = floor(alpha * |Em|)) and target_missing.
      2) Let k_start = clamp(K, lower=num_missing, upper=min(len(S_steps), |V_pool\preserved|)).
      3) Choose the best k_start-subset among V_pool\preserved by maximizing
         score(preserved + subset) using S_steps[k_start-1].
      4) Restrict the candidate set to that chosen subset and repeat for k=k_start-1,
         using S_steps[k-1], until k == num_missing.
      5) The final guessed set is the best num_missing-subset found at the last step.

    Returns:
      (trials_out, num_duplicates_skipped)

    Notes:
      - Early-stop/pivot args are ignored in this strategy (kept to preserve the signature).
      - Deduplication happens on (preserved, guessed) pairs according to `dedupe_by`.
      - Uses exact combinational search when tractable; otherwise falls back to a beam search.
    """
    import math
    import itertools
    import random

    rng = random.Random(seed)

    # ---- Heuristics for combinational search
    MAX_ENUMERATE = 200_000     # max number of combinations for exact search
    BEAM_WIDTH    = 64          # beam width for large problems
    BATCH_SIZE    = 4096        # batch size for scoring calls

    def _score_edges(edge_lists, S_curr, node_map):
        out = compute_hyperedge_scores(edge_lists, S_curr, node_map, methods=['js_generalized'])
        return [float(x) for x in out['js_generalized']]

    def _best_subset_bruteforce(preserved, cand_list, size, S_curr):
        """Exact search when C(n, size) is small enough. Returns (subset_list, score)."""
        best_subset, best_score = None, float("-inf")
        batch = []
        combs = itertools.combinations(cand_list, size)

        def _flush(batch_subsets, best_subset, best_score):
            if not batch_subsets:
                return best_subset, best_score
            edges = [list(preserved) + list(s) for s in batch_subsets]
            scores = _score_edges(edges, S_curr, node_map)
            for s, sc in zip(batch_subsets, scores):
                # deterministic tie-break on lexicographic order
                if sc > best_score or (sc == best_score and (best_subset is None or s < best_subset)):
                    best_subset, best_score = s, sc
            return best_subset, best_score

        count = 0
        for s in combs:
            batch.append(s)
            count += 1
            if len(batch) >= BATCH_SIZE:
                best_subset, best_score = _flush(batch, best_subset, best_score)
                batch = []
        # flush remaining
        best_subset, best_score = _flush(batch, best_subset, best_score)
        return list(best_subset), best_score

    def _best_subset_beam(preserved, cand_list, size, S_curr):
        """
        Beam search for best 'size'-subset among cand_list, scoring with S_curr.
        Returns (subset_list, score).
        """
        n = len(cand_list)
        if size <= 0 or n == 0:
            return [], float("-inf")
        # Work with indices to enforce canonical growth (increasing indices).
        idxs = list(range(n))
        # d = 1 (seed beam with all singletons)
        edges = [list(preserved) + [cand_list[i]] for i in idxs]
        scores = _score_edges(edges, S_curr, node_map)
        beam = sorted(zip([(i,) for i in idxs], scores), key=lambda x: x[1], reverse=True)[:BEAM_WIDTH]

        # grow to desired size
        for d in range(2, size + 1):
            candidates = []
            for tup, _ in beam:
                last = tup[-1]
                for j in range(last + 1, n):
                    candidates.append(tup + (j,))
            if not candidates:
                break
            edges = [list(preserved) + [cand_list[i] for i in t] for t in candidates]
            scores = _score_edges(edges, S_curr, node_map)
            pairs  = list(zip(candidates, scores))
            beam   = sorted(pairs, key=lambda x: x[1], reverse=True)[:BEAM_WIDTH]

        best_idx_tuple, best_score = max(beam, key=lambda x: x[1])
        return [cand_list[i] for i in best_idx_tuple], float(best_score)

    def choose_best_subset(preserved, cand_list, size, S_curr):
        """
        Wrapper: exact search if feasible; otherwise beam search.
        """
        n = len(cand_list)
        if size <= 0 or n == 0 or size > n:
            size = max(0, min(size, n))
            if size == 0:
                return [], float("-inf")
        # Try exact if small enough
        try:
            num_combos = math.comb(n, size)
        except Exception:
            # Fallback estimate (very large)
            num_combos = float('inf')

        if num_combos <= MAX_ENUMERATE:
            return _best_subset_bruteforce(preserved, cand_list, size, S_curr)
        else:
            return _best_subset_beam(preserved, cand_list, size, S_curr)

    # ---- Normalize inputs
    Em_list = list(Em)
    V_pool  = sorted(set(Vpool))  # stable tie-breaking

    m = len(Em_list)
    if m == 0:
        return [], 0

    num_preserve = max(1, int(alpha * m))
    num_missing  = m - num_preserve
    if num_missing <= 0:
        raise ValueError("alpha is too high; no nodes left to guess.")

    trials_out = []
    seen = set()
    num_duplicates_skipped = 0

    S_len = len(S_steps)

    for trial_idx in range(trial):
        # --- Random preserved subset; target to recover is what's left.
        preserved_list = rng.sample(Em_list, num_preserve)
        preserved_set  = set(preserved_list)
        target_missing = [x for x in Em_list if x not in preserved_set]

        # Candidate pool excludes preserved nodes
        avail = [v for v in V_pool if v not in preserved_set]
        if not avail:
            # Can't guess anything; record empty guess.
            guessed = []
            completed = tuple(preserved_list)
            final_score = float("-inf")
            trace = [{'k': 0, 'subset': tuple(), 'score': final_score}] if report_trace else []
        else:
            # k_start must be >= num_missing and within available bounds and S_steps length
            k_start = max(num_missing, min(K, len(avail), S_len))
            # Progressive shrinking
            trace = []
            pool_for_k = list(avail)
            chosen_k = None
            score_k  = None
            for k_curr in range(k_start, max(num_missing, 1) - 1, -1):
                S_curr = S_steps[k_curr - 1]
                subset, sc = choose_best_subset(preserved_list, pool_for_k, k_curr, S_curr)
                # Record trace
                if report_trace:
                    trace.append({'k': k_curr, 'subset': tuple(subset), 'score': float(sc)})
                # Next round: restrict to the chosen subset
                pool_for_k = list(subset)
                chosen_k = subset
                score_k  = float(sc)
                if k_curr == num_missing:
                    break

            guessed = list(chosen_k) if chosen_k is not None else []
            completed = tuple(list(preserved_list) + guessed)
            # The "final" score corresponds to S_steps[num_missing-1] by construction
            final_score = float(score_k) if score_k is not None else float("-inf")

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

        rec = {
            'trial_number': trial_idx,
            'preserved': tuple(preserved_list),
            'guessed':   list(guessed),
            'completed': completed,
            'score':     final_score,             # score at k = num_missing, i.e., with S[num_missing-1]
            'target_missing': tuple(target_missing),
            'correct':   correct,
            'correct_count': int(correct_count),
            'correct_ratio': float(correct_ratio),
        }
        if report_trace:
            rec['trace'] = trace

        trials_out.append(rec)

    return trials_out, num_duplicates_skipped


from typing import Iterable, List, Tuple, Dict, Any, Callable, Optional
import numpy as np
import scipy.sparse as sp
import heapq


def guess_neighbors_retention_all_trials(
    Em,
    S_steps,                 # (K, n, n) score/transition tensors; S_steps[0] ~ P
    Vpool,
    node_map,               # node_id -> matrix index (0..n-1) OR callable
    trial,
    alpha: float = 0.5,
    L: int = 5,             # horizon for retention & score-mix (>=2)
    seed: int = 42,

    # ---- time weighting for multi-step effects (score side: G_w) ----
    weight_mode: str = "exp",       # {"linear","poly","exp","custom"}
    weight_param: float = 1.2,      # exp: base>1; poly: p>=1
    time_weights: Optional[np.ndarray] = None, # if custom: length L
    normalize_weights: bool = True,

    # ---- knobs for the joint objective ----
    method_score: str = "js_generalized",  # method passed to compute_hyperedge_scores
    lambda_retention: float = 0.5,         # trade-off λ in [0,1]
    score_agg: str = "weighted_mean",      # {"weighted_mean","uniform_mean","min"}

    # ---- NEW: make F_w long-walk only (ignore local) ----
    retention_k_min: int = 1,              # burn-in: steps t < retention_k_min get zero weight in F_w
    retention_k_max: Optional[int] = None, # optional cap; keep None for "to the end"
    retention_normalize_after_mask: bool = True,

    report_trace: bool = True,
    dedupe_by: str = "set"                 # "set" or "ordered"
) -> Tuple[List[Dict[str, Any]], int]:
    """
    Joint hyperedge completion maximizing:
        J(U) = λ * F_w(U) + (1-λ) * G_w(U)

    Where
      - F_w(U): *long-walk retention* over the induced subgraph on U (only steps t in [retention_k_min, retention_k_max]).
      - G_w(U): aggregates the hyperedge score of U across steps k using `compute_hyperedge_scores`.

    Why this change?
    ----------------
    Clique walks quickly mix for large k → gap(true, guessed) ≈ 0.
    Hypergraph walks keep structure at larger k → gap stays informative.
    By masking out local steps in F_w, we avoid double-counting local info (already in G_w)
    and explicitly reward long-walk separability where hypergraphs shine.
    """

    # ---------- helpers: mapping & RNG ----------
    import numpy as np, heapq
    import scipy.sparse as sp
    from typing import Any, Dict, List, Tuple, Iterable, Optional, Callable

    def _get_indexer(node_map) -> Callable[[Any], int]:
        if callable(node_map):
            return lambda u: int(node_map(u))
        if hasattr(node_map, "get"):
            return lambda u: int(node_map[u])
        return lambda u: int(u)

    node_to_idx = _get_indexer(node_map)

    def _ensure_csr_rowstochastic(P_dense: np.ndarray) -> sp.csr_matrix:
        P = sp.csr_matrix(P_dense, dtype=np.float64)
        rs = np.asarray(P.sum(axis=1)).ravel()
        safe = rs > 0
        Dinv = sp.diags(1.0 / np.where(safe, rs, 1.0))
        return (Dinv @ P).tocsr()

    def _to_indices(nodes: Iterable[Any]) -> List[int]:
        return [node_to_idx(u) for u in nodes]

    # generic time weights for length Lh
    def _make_time_weights(Lh: int) -> np.ndarray:
        if time_weights is not None:
            w = np.asarray(time_weights, dtype=float)
            if w.shape != (Lh,):
                raise ValueError(f"time_weights must have shape ({Lh},)")
            if normalize_weights and w.sum() > 0:
                w = w / w.sum()
            return w

        t = np.arange(Lh, dtype=float)
        if weight_mode == "linear":
            w = t
        elif weight_mode == "poly":
            p = float(weight_param)
            if p < 1:
                raise ValueError("For 'poly', weight_param p must be >= 1.")
            w = t**p
        elif weight_mode == "exp":
            base = float(weight_param)
            if base <= 1.0:
                raise ValueError("For 'exp', weight_param (base) must be > 1.")
            w = np.power(base, t)  # includes t=0 term (=1)
        elif weight_mode == "custom":
            raise ValueError("Provide `time_weights` when weight_mode='custom'.")
        else:
            raise ValueError("weight_mode must be one of {'linear','poly','exp','custom'}.")

        if weight_mode in {"linear", "poly"}:
            w[0] = 0.0  # don't reward the trivial start

        if normalize_weights and w.sum() > 0:
            w = w / w.sum()
        return w

    # mask out early steps for retention (long-walk only)
    def _mask_and_norm_weights(w: np.ndarray,
                               k_min: int,
                               k_max: Optional[int],
                               renorm: bool) -> np.ndarray:
        w2 = w.copy()
        k_min_eff = max(0, int(k_min))
        if k_min_eff > 0:
            w2[:k_min_eff] = 0.0
        if k_max is not None:
            k_max_eff = int(k_max)
            if k_max_eff + 1 < len(w2):
                w2[k_max_eff+1:] = 0.0
        if renorm and w2.sum() > 0:
            w2 = w2 / w2.sum()
        return w2

    # ---------- objectives ----------
    def _retention_score_weighted(P: sp.csr_matrix, U_nodes: Iterable[Any],
                                  S_nodes: Iterable[Any], Lh: int, w: np.ndarray) -> float:
        """
        Mass retained inside U over multiple steps of the induced walk, starting
        from a uniform distribution on seeds S∩U, with step-weights w (already masked).
        """
        U_list_nodes = list(U_nodes)
        if not U_list_nodes:
            return 0.0
        U_idx = _to_indices(U_list_nodes)
        local_pos = {u: i for i, u in enumerate(U_list_nodes)}
        S_in_local = [local_pos[u] for u in S_nodes if u in local_pos]
        if len(S_in_local) == 0:
            return 0.0

        Q = P[U_idx, :][:, U_idx].tocsr()
        y = np.zeros(len(U_idx), dtype=np.float64)
        y[S_in_local] = 1.0 / len(S_in_local)

        total = 0.0
        for t in range(Lh):
            total += w[t] * float(y.sum())
            if t < Lh - 1:
                y = y @ Q
                if y.sum() <= 1e-15:
                    break
        return total

    # cache scores for sets we've already evaluated (by frozenset key)
    _score_cache: Dict[frozenset, float] = {}

    # we’ll use only the first L steps of S_steps for the score part
    if isinstance(S_steps, np.ndarray):
        K_all = S_steps.shape[0]
        S_list_all = [S_steps[k] for k in range(K_all)]
    else:
        S_list_all = list(Steps for Steps in S_steps)
        K_all = len(S_list_all)

    L_eff = min(L, K_all)  # make sure we don't exceed available steps
    w_time_score = _make_time_weights(L_eff)  # for G_w
    # build retention weights: same base length L, but mask early (and optionally late) steps
    w_time_ret_base = _make_time_weights(L)
    w_time_ret = _mask_and_norm_weights(
        w_time_ret_base, retention_k_min, retention_k_max, retention_normalize_after_mask
    )

    def _score_mix_for_set(U_nodes: Iterable[Any]) -> float:
        key = frozenset(U_nodes)
        if key in _score_cache:
            return _score_cache[key]

        edge_list = [list(U_nodes)]

        if score_agg == "uniform_mean":
            vals = []
            for k in range(L_eff):
                res = compute_hyperedge_scores(edge_list, S_list_all[k], node_map, methods=[method_score])
                vals.append(float(np.asarray(res[method_score], float).ravel()[0]))
            out = float(np.mean(vals))

        elif score_agg == "min":
            mn = np.inf
            for k in range(L_eff):
                res = compute_hyperedge_scores(edge_list, S_list_all[k], node_map, methods=[method_score])
                v = float(np.asarray(res[method_score], float).ravel()[0])
                if v < mn:
                    mn = v
            out = float(mn) if mn < np.inf else 0.0

        else:  # "weighted_mean" (default)
            s = 0.0
            for k in range(L_eff):
                res = compute_hyperedge_scores(edge_list, S_list_all[k], node_map, methods=[method_score])
                v = float(np.asarray(res[method_score], float).ravel()[0])
                s += w_time_score[k] * v
            out = float(s)

        _score_cache[key] = out
        return out

    def _joint_objective(P: sp.csr_matrix, U_nodes: Iterable[Any], S_nodes: Iterable[Any]) -> float:
        r = _retention_score_weighted(P, U_nodes, S_nodes, L, w_time_ret)   # long-walk only
        s = _score_mix_for_set(U_nodes)                                     # usual G_w
        return lambda_retention * r + (1.0 - lambda_retention) * s

    # ---------- lazy greedy (CELF) over the joint objective ----------
    def _lazy_greedy_select(P: sp.csr_matrix, seeds_S: List[Any], V_pool_nodes: List[Any],
                            need: int, trace_list: Optional[List[Dict]]) -> List[Any]:
        if need <= 0:
            return []

        U = set(seeds_S)
        base = _joint_objective(P, U, seeds_S)

        heap = []    # (-gain, node, when_computed)
        chosen = []

        # initial gains
        for v in V_pool_nodes:
            if v in U:
                continue
            gain = _joint_objective(P, U | {v}, seeds_S) - base
            heapq.heappush(heap, (-gain, v, 0))

        while len(chosen) < need and heap:
            neg_gain, v, when = heapq.heappop(heap)
            if when < len(chosen):
                new_gain = _joint_objective(P, U | {v}, seeds_S) - _joint_objective(P, U, seeds_S)
                heapq.heappush(heap, (-new_gain, v, len(chosen)))
                continue

            gain = -neg_gain
            U.add(v)
            chosen.append(v)
            base += gain
            if trace_list is not None:
                trace_list.append({'step': len(chosen), 'picked': v,
                                   'marginal_gain': float(gain), 'J': float(base)})
        return chosen

    # ---------- inputs & setup ----------
    Em_list = list(Em)
    V_pool  = sorted(set(Vpool))
    m = len(Em_list)
    if m == 0:
        return [], 0
    if L < 2:
        raise ValueError("L must be >= 2 for multi-step effects.")

    # P from first-step matrix, normalized defensively
    P_dense = S_steps[0] if isinstance(S_steps, np.ndarray) else S_steps[0]
    P_rw = _ensure_csr_rowstochastic(np.asarray(P_dense, dtype=np.float64))

    # sanity check node_map
    _ = node_to_idx(Em_list[0])

    num_preserve = max(1, int(alpha * m))
    num_missing  = m - num_preserve
    if num_missing <= 0:
        raise ValueError("alpha too high; nothing left to guess.")

    S_last = S_list_all[-1]  # for reporting only (unchanged)
    rng = np.random.default_rng(seed)

    trials_out: List[Dict[str, Any]] = []
    seen = set()
    num_duplicates_skipped = 0

    for trial_idx in range(trial):
        preserved_list = rng.choice(Em_list, size=num_preserve, replace=False).tolist()
        target_missing = [x for x in Em_list if x not in preserved_list]
        V_cand = [v for v in V_pool if v not in preserved_list]

        trace = [] if report_trace else None
        guessed = _lazy_greedy_select(
            P=P_rw,
            seeds_S=preserved_list,
            V_pool_nodes=V_cand,
            need=num_missing,
            trace_list=trace
        )

        completed = tuple(list(preserved_list) + list(guessed))

        # reporting score at S_last (legacy metric)
        scored_final = compute_hyperedge_scores([list(completed)], S_last, node_map, methods=[method_score])
        best_score = float(np.asarray(scored_final[method_score], float).ravel()[0])

        # correctness stats
        correct = tuple(g for g in guessed if g in target_missing)
        correct_count = len(correct)
        denom = len(target_missing)
        correct_ratio = (correct_count / denom) if denom > 0 else 1.0

        # (optional) de-duplication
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

        # package output
        out = {
            'trial_number': trial_idx,
            'preserved': tuple(preserved_list),
            'guessed':   list(guessed),
            'completed': completed,
            'score':     best_score,
            'target_missing': tuple(target_missing),
            'correct':   correct,
            'correct_count': int(correct_count),
            'correct_ratio': float(correct_ratio),

            # meta so you remember how F_w was computed
            'retention_k_min': int(retention_k_min),
            'retention_k_max': None if retention_k_max is None else int(retention_k_max),
            'lambda_retention': float(lambda_retention),
        }
        if report_trace:
            out['trace'] = trace
        trials_out.append(out)

    return trials_out, num_duplicates_skipped

def make_tail_weights_from_gap(avg_gap, k_min=3, eps=1e-12):
    g = np.maximum(0.0, -np.asarray(avg_gap, dtype=float))  # keep only negative-gap magnitude
    g[:k_min] = 0.0                                         # zero out early steps
    s = g.sum()
    if s <= eps:
        # fallback: uniform over the tail region
        w = np.zeros_like(g, dtype=float)
        w[k_min:] = 1.0
        return w / w.sum()
    return g / s
def guess_neighbors_retention_all_trials_v3(
    Em,
    S_steps,                 # (K, n, n); S_steps[0] ~ P
    Vpool,
    node_map,
    trial,
    alpha: float = 0.5,
    L: int = 5,
    seed: int = 42,

    # ----- time weighting for G_w -----
    weight_mode: str = "exp",
    weight_param: float = 1.2,
    time_weights: "Optional[np.ndarray]" = None,
    normalize_weights: bool = True,

    # ----- joint objective knobs -----
    method_score: str = "js_generalized",
    lambda_retention: float = 0.5,
    score_agg: str = "weighted_mean",

    # ----- retention long-walk mask -----
    retention_k_min: int = 1,
    retention_k_max: "Optional[int]" = None,
    retention_normalize_after_mask: bool = True,

    # ===== tail booster & two-phase refine =====
    use_two_phase: bool = True,
    eta_tail: float = 0.35,                  # default eta (if no schedule)
    k_boost_min: int = 3,                    # default tail start (if no override)
    refine_iters: int = 20,
    head_drop_tol: float = 0.0,
    swap_candidates_out: int = 3,
    swap_candidates_in: int = 30,

    # ===== static tail controls (optional) =====
    tail_weights_override: "Optional[np.ndarray]" = None,   # length L_eff, sums to 1
    eta_tail_schedule: "Optional[tuple[float, float]]" = None,  # (eta_start, eta_end)

    # ===== INLINE GAP ADAPTATION (now uses |gap|) =====
    inline_gap_update: bool = True,
    inline_gap_lr: float = 0.5,
    inline_gap_kmin: int = 3,
    inline_gap_every: int = 1,
    inline_gap_eps: float = 1e-12,

    report_trace: bool = True,
    dedupe_by: str = "set"
):
    """
    Partition selection objective = minimize weighted ABSOLUTE gap to the true scores.

    At selection time we maximize:
        J_abs(U) = λ * F_retention(U) - (1-λ) * <w_gap(η), |s_pred(U) - s_true|>
    where:
        - s_true: per-k scores of the TRUE edge (known in this evaluation setting),
        - s_pred(U): per-k scores of current predicted U,
        - w_gap(η) = (1-η) * w_time + η * w_tail_current.

    Inline adaptation now uses |gap_k| to reweight tail steps, so it reacts
    whether the true is *higher* or *lower* than the predicted.
    """
    import numpy as np, heapq
    import scipy.sparse as sp
    from typing import Any, Dict, List, Tuple, Iterable, Optional, Callable

    # ---------- mapping ----------
    def _get_indexer(node_map) -> "Callable[[Any], int]":
        if callable(node_map): return lambda u: int(node_map(u))
        if hasattr(node_map, "get"): return lambda u: int(node_map[u])
        return lambda u: int(u)
    node_to_idx = _get_indexer(node_map)

    # ---------- weights ----------
    def _make_time_weights(Lh: int) -> np.ndarray:
        if time_weights is not None:
            w = np.asarray(time_weights, float)
            if w.shape != (Lh,): raise ValueError(f"time_weights must have shape ({Lh},)")
            return (w / w.sum()) if (normalize_weights and w.sum() > 0) else w
        t = np.arange(Lh, dtype=float)
        if weight_mode == "linear":
            w = t; w[0] = 0.0
        elif weight_mode == "poly":
            p = float(weight_param)
            if p < 1: raise ValueError("poly p>=1")
            w = t**p; w[0] = 0.0
        elif weight_mode == "exp":
            base = float(weight_param)
            if base <= 1.0: raise ValueError("exp base>1")
            w = np.power(base, t)
        else:
            raise ValueError("weight_mode in {linear,poly,exp} or supply time_weights")
        return (w / w.sum()) if (normalize_weights and w.sum() > 0) else w

    def _mask_range(w: np.ndarray, k_min: int, k_max: "Optional[int]", renorm: bool) -> np.ndarray:
        w2 = w.copy()
        if k_min > 0: w2[:k_min] = 0.0
        if k_max is not None and k_max + 1 < len(w2): w2[k_max+1:] = 0.0
        return (w2 / w2.sum()) if (renorm and w2.sum() > 0) else w2

    # ---------- retention ----------
    def _ensure_csr_rowstochastic(P_dense) -> sp.csr_matrix:
        P = sp.csr_matrix(np.asarray(P_dense, float))
        rs = np.asarray(P.sum(axis=1)).ravel()
        Dinv = sp.diags(1.0 / np.where(rs > 0, rs, 1.0))
        return (Dinv @ P).tocsr()

    def _F_retention(P: sp.csr_matrix, U_nodes: "Iterable[Any]", S_nodes: "Iterable[Any]",
                     Lh: int, w_masked: np.ndarray) -> float:
        U_list = list(U_nodes)
        if not U_list: return 0.0
        idx = [node_to_idx(u) for u in U_list]
        loc = {u: i for i, u in enumerate(U_list)}
        Sloc = [loc[u] for u in S_nodes if u in loc]
        if not Sloc: return 0.0
        Q = P[idx, :][:, idx].tocsr()
        y = np.zeros(len(idx)); y[Sloc] = 1.0/len(Sloc)
        total = 0.0
        for t in range(Lh):
            total += w_masked[t] * float(y.sum())
            if t < Lh-1:
                y = y @ Q
                if y.sum() <= 1e-15: break
        return total

    # ---------- prep steps ----------
    if isinstance(S_steps, np.ndarray):
        K_all = S_steps.shape[0]
        S_list = [S_steps[k] for k in range(K_all)]
    else:
        S_list = list(S_steps); K_all = len(S_list)

    L_eff = min(L, K_all)
    if L_eff < 1: raise ValueError("No step matrices available for scoring.")

    w_time = _make_time_weights(L_eff)                    # for base time-weighted things
    w_ret_base = _make_time_weights(L)                    # base for retention
    w_ret = _mask_range(w_ret_base, retention_k_min, retention_k_max, True)

    # ---- tail weights (CURRENT & MUTABLE) ----
    k_boost_min_eff = max(0, int(k_boost_min))
    if tail_weights_override is not None:
        w_tail_current = np.asarray(tail_weights_override, float)
        if w_tail_current.shape != (L_eff,):
            raise ValueError(f"tail_weights_override must have length {L_eff}")
        s = w_tail_current.sum()
        w_tail_current = w_tail_current / (s if s > 0 else 1.0)
    else:
        w_tail_current = _mask_range(_make_time_weights(L_eff), k_boost_min_eff, None, True)

    # ---- eta schedule ----
    if eta_tail_schedule is not None:
        eta0, eta1 = float(eta_tail_schedule[0]), float(eta_tail_schedule[1])
    else:
        eta0 = eta1 = float(eta_tail)
    def _eta_at(step_idx: int, need: int) -> float:
        if need <= 1: return eta1
        return eta0 + (eta1 - eta0) * (step_idx / float(need))

    # ---------- per-k scoring CACHE ----------
    _perk_cache: Dict[frozenset, List[float]] = {}
    def _per_k_scores(U_nodes: "Iterable[Any]") -> "List[float]":
        key = frozenset(U_nodes)
        hit = _perk_cache.get(key)
        if hit is not None:
            return hit
        edge = [list(U_nodes)]
        vals = []
        for k in range(L_eff):
            res = compute_hyperedge_scores(edge, S_list[k], node_map, methods=[method_score])
            vals.append(float(np.asarray(res[method_score], float).ravel()[0]))
        _perk_cache[key] = vals
        return vals

    # ---- helper aggregates (still available) ----
    def _G_std(U_nodes: "Iterable[Any]") -> float:
        s_k = _per_k_scores(U_nodes)
        if score_agg == "uniform_mean":
            return float(np.mean(s_k))
        elif score_agg == "min":
            return float(np.min(s_k))
        else:  # weighted_mean
            return float(np.dot(w_time, s_k))

    def _G_tail(U_nodes: "Iterable[Any]") -> float:
        s_k = _per_k_scores(U_nodes)
        return float(np.dot(w_tail_current, s_k))

    # ---------- NEW: ABS-GAP objective ----------
    def _J_abs(P_rw: sp.csr_matrix, U_nodes: "Iterable[Any]", S_nodes: "Iterable[Any]",
               s_true_k: np.ndarray, eta_current: float) -> float:
        """
        Maximize λ * F_retention - (1-λ) * <w_gap(η), |s_pred - s_true|>,
        where w_gap(η) = (1-η)*w_time + η*w_tail_current.
        """
        F  = _F_retention(P_rw, U_nodes, S_nodes, L, w_ret)
        s_pred_k = np.asarray(_per_k_scores(U_nodes), float)
        w_gap = (1.0 - eta_current) * w_time + eta_current * w_tail_current
        abs_gap = np.abs(s_pred_k - s_true_k)
        gap_val = float(np.dot(w_gap, abs_gap))
        return lambda_retention * F - (1.0 - lambda_retention) * gap_val

    # ---------- quick greedy tail-completion (proxy) minimizing ABS-GAP ----------
    def _greedy_tail_complete_abs_gap(preserved, chosen, need, V_all, s_true_k, eta_for_gap: float):
        U = list(preserved) + list(chosen)
        used = set(U)
        w_gap = (1.0 - eta_for_gap) * w_time + eta_for_gap * w_tail_current
        for _ in range(need - len(chosen)):
            best_v, best_val = None, +1e18  # minimize abs-gap
            for v in V_all:
                if v in used: continue
                cand = U + [v]
                s_pred = np.asarray(_per_k_scores(cand), float)
                val = float(np.dot(w_gap, np.abs(s_pred - s_true_k)))
                if val < best_val:
                    best_val, best_v = val, v
            if best_v is None: break
            U.append(best_v); used.add(best_v)
        return U

    # ---------- CELF (phase-1) with eta ramp + INLINE GAP ADAPT (|gap|) ----------
    def _celf_select(P_rw, seeds_S, V_cand, need, true_edge, trace_list):
        if need <= 0: return []
        U = set(seeds_S)
        chosen = []

        # precompute true per-k vector
        s_true_k = np.asarray(_per_k_scores(true_edge), float)

        base = _J_abs(P_rw, U, seeds_S, s_true_k, _eta_at(0, need))
        heap = []

        # initial gains at step 1
        for v in V_cand:
            if v in U: continue
            gain = _J_abs(P_rw, U | {v}, seeds_S, s_true_k, _eta_at(1, need)) - base
            heapq.heappush(heap, (-gain, v, 0))

        picks_since_update = 0
        while len(chosen) < need and heap:
            ng, v, when = heapq.heappop(heap)
            if when < len(chosen):
                eta_now  = _eta_at(len(chosen),   need)
                eta_next = _eta_at(len(chosen)+1, need)
                curr = _J_abs(P_rw, U,           seeds_S, s_true_k, eta_now)
                new  = _J_abs(P_rw, U | {v},     seeds_S, s_true_k, eta_next)
                heapq.heappush(heap, (-(new - curr), v, len(chosen)))
                continue

            gain = -ng
            U.add(v); chosen.append(v)
            base = _J_abs(P_rw, U, seeds_S, s_true_k, _eta_at(len(chosen), need))
            picks_since_update += 1

            if trace_list is not None:
                trace_list.append({'phase': 1, 'step': len(chosen),
                                   'picked': v, 'marginal_gain': float(gain),
                                   'J_abs': float(base), 'w_tail_sum': float(np.sum(w_tail_current))})

            # ---- INLINE GAP UPDATE (now using |gap|) ----
            if inline_gap_update and (picks_since_update % inline_gap_every == 0):
                eta_for_proxy = _eta_at(len(chosen), need)
                proxy_full = _greedy_tail_complete_abs_gap(seeds_S, chosen, need, V_cand, s_true_k, eta_for_proxy)
                s_pred = np.asarray(_per_k_scores(proxy_full), float)
                gap = np.abs(s_true_k - s_pred)  # <--- absolute gap
                if inline_gap_kmin > 0:
                    gap[:inline_gap_kmin] = 0.0
                s = float(gap.sum())
                if s <= inline_gap_eps:
                    # fallback: keep current (or uniform over tail region)
                    tgt = w_tail_current.copy()
                    if tgt.sum() <= inline_gap_eps:
                        tgt = np.zeros_like(gap); tgt[inline_gap_kmin:] = 1.0
                        tgt = tgt / tgt.sum()
                else:
                    tgt = gap / s
                # EMA/blend toward tgt
                w_tail_new = (1.0 - inline_gap_lr) * w_tail_current + inline_gap_lr * tgt
                sw = float(w_tail_new.sum())
                w_tail_current[:] = w_tail_new / (sw if sw > 0 else 1.0)
                picks_since_update = 0  # reset

        return chosen

    # ---------- Phase-2: refinement using ABS-GAP objective ----------
    def _refine_tail(P_rw, preserved, guessed, V_pool_all, s_true_k, guard_drop=head_drop_tol, trace_list=None):
        U = set(preserved) | set(guessed)
        eta_final = eta1
        Gs_base = _G_std(U)
        J_base  = _J_abs(P_rw, U, preserved, s_true_k, eta_final)

        for it in range(refine_iters):
            # rank guessed by (low) tail contribution (heuristic)
            contrib = []
            for g in guessed:
                Uminus = (U - {g})
                contrib.append((_G_tail(U) - _G_tail(Uminus), g))
            contrib.sort(key=lambda x: x[0])
            outs = [g for _, g in contrib[:max(1, min(swap_candidates_out, len(contrib)))]]

            improved = False
            outside = [v for v in V_pool_all if v not in U]
            cand_gain = []
            for v in outside:
                cand_gain.append((_G_tail(U | {v}) - _G_tail(U), v))
            cand_gain.sort(reverse=True, key=lambda x: x[0])
            ins = [v for _, v in cand_gain[:max(1, min(swap_candidates_in, len(cand_gain)))]]

            for g in outs:
                for v in ins:
                    if v in preserved: continue
                    U_new = (U - {g}) | {v}
                    if (_G_std(U_new) + 1e-12) < (Gs_base - guard_drop):
                        continue
                    J_new = _J_abs(P_rw, U_new, preserved, s_true_k, eta_final)
                    if J_new > J_base + 1e-12:
                        U = U_new
                        guessed = [x for x in U if x not in preserved]
                        J_base = J_new
                        Gs_base = _G_std(U)
                        improved = True
                        if trace_list is not None:
                            trace_list.append({'phase': 2, 'iter': it+1, 'swap_out': g, 'swap_in': v,
                                               'J_abs': float(J_base), 'G_std': float(Gs_base),
                                               'G_tail': float(_G_tail(U))})
                        break
                if improved: break
            if not improved:
                break
        return list(guessed)

    # ---------- setup ----------
    Em_list = list(Em)
    V_pool_all  = sorted(set(Vpool))
    m = len(Em_list)
    if m == 0: return [], 0
    if L < 2: raise ValueError("L must be >= 2.")

    P_rw = _ensure_csr_rowstochastic(S_steps[0])
    _ = node_to_idx(Em_list[0])  # sanity

    num_preserve = max(1, int(alpha * m))
    num_missing  = m - num_preserve
    if num_missing <= 0:
        raise ValueError("alpha too high; nothing to guess.")

    S_last = S_list[-1]
    rng = np.random.default_rng(seed)

    if eta_tail_schedule is not None:
        eta0, eta1 = float(eta_tail_schedule[0]), float(eta_tail_schedule[1])
    else:
        eta0 = eta1 = float(eta_tail)

    trials_out, seen = [], set()
    num_duplicates_skipped = 0

    # global gap trackers
    gap_sum = np.zeros(L_eff, dtype=float)
    gap_abs_sum = np.zeros(L_eff, dtype=float)
    gap_count = 0

    def _per_k_scores_no_cache(U_nodes: "Iterable[Any]") -> "List[float]":
        return _per_k_scores(U_nodes)

    for trial_idx in range(trial):
        preserved_list = rng.choice(Em_list, size=num_preserve, replace=False).tolist()
        target_missing = [x for x in Em_list if x not in preserved_list]
        V_cand = [v for v in V_pool_all if v not in preserved_list]

        trace = [] if report_trace else None

        # True edge (known in this evaluation setting)
        true_edge = list(preserved_list + target_missing)
        s_true_k_arr = np.asarray(_per_k_scores_no_cache(true_edge), float)

        # Phase 1 with eta ramp + inline |gap| adaptation
        guessed = _celf_select(P_rw, preserved_list, V_cand, num_missing, true_edge, trace)

        # Phase 2 refinement
        if use_two_phase and guessed:
            guessed = _refine_tail(P_rw, preserved_list, guessed, V_pool_all, s_true_k_arr, head_drop_tol, trace)

        completed = tuple(list(preserved_list) + list(guessed))

        # legacy report at last step (score of predicted completion at S_last)
        scored_final = compute_hyperedge_scores([list(completed)], S_last, node_map, methods=[method_score])
        best_score = float(np.asarray(scored_final[method_score], float).ravel()[0])

        # correctness
        correct = tuple(g for g in guessed if g in target_missing)
        denom = len(target_missing)
        correct_ratio = (len(correct) / denom) if denom > 0 else 1.0

        # ---- per-k gaps for reporting ----
        s_true = s_true_k_arr
        s_pred = np.asarray(_per_k_scores_no_cache(completed), float)
        gap_k = (s_true - s_pred).tolist()
        gap_abs_k = np.abs(s_true - s_pred).tolist()
        gap_sum += np.asarray(gap_k, float)
        gap_abs_sum += np.asarray(gap_abs_k, float)
        gap_count += 1

        # dedupe
        if dedupe_by == "set":
            key = (frozenset(preserved_list), frozenset(guessed))
        elif dedupe_by == "ordered":
            key = (tuple(preserved_list), tuple(guessed))
        else:
            raise ValueError("dedupe_by ∈ {'set','ordered'}")
        if key in seen:
            num_duplicates_skipped += 1
            continue
        seen.add(key)

        out = {
            'trial_number': trial_idx,
            'preserved': tuple(preserved_list),
            'guessed':   list(guessed),
            'completed': tuple(completed),
            'score':     best_score,
            'target_missing': tuple(target_missing),
            'correct':   correct,
            'correct_count': int(len(correct)),
            'correct_ratio': float(correct_ratio),

            # provenance / snapshot of final tail weights
            'eta_tail_final': float(eta1),
            'w_tail_final': np.array(w_tail_current, dtype=float).tolist(),
            'k_boost_min': int(k_boost_min),
            'retention_k_min': int(retention_k_min),
            'retention_k_max': None if retention_k_max is None else int(retention_k_max),

            # final gaps
            'gap_per_k': gap_k,
            'gap_abs_per_k': gap_abs_k,
        }
        if report_trace: out['trace'] = trace
        trials_out.append(out)

    # ---- print global gap summary ----
    if gap_count > 0:
        avg_gap = (gap_sum / gap_count).tolist()
        avg_gap_abs = (gap_abs_sum / gap_count).tolist()
        avg_gap_str = ", ".join(f"{g:.6f}" for g in avg_gap)
        avg_gap_abs_str = ", ".join(f"{g:.6f}" for g in avg_gap_abs)
        print(f"[Retention-v3 ABS] Mean signed gap per k (true - predicted) over {gap_count} trials:")
        print(f"  k=0..{L_eff-1}: [{avg_gap_str}]")
        print(f"[Retention-v3 ABS] Mean ABS gap per k over {gap_count} trials:")
        print(f"  k=0..{L_eff-1}: [{avg_gap_abs_str}]")

    return trials_out, num_duplicates_skipped




def guess_neighbors_retention_all_trials_old(
    Em,
    S_steps,                 # shape: (K, n, n); S_steps[0] is 1-step RW (P)
    Vpool,
    node_map,               # mapping: node_id -> matrix index (0..n-1) OR callable
    trial,
    alpha: float = 0.5,
    L: int = 5,             # horizon (>=2); larger L -> stronger multi-step bias
    seed: int = 42,
    # ---- new knobs for time bias ----
    weight_mode: str = "exp",   # {"linear","poly","exp","custom"}
    weight_param: float = 2.0,   # poly: p>=1; exp: base>1
    time_weights: Optional[np.ndarray] = None,  # if weight_mode="custom": array length L
    normalize_weights: bool = True,             # normalize w to sum=1 (scale-invariant)
    report_trace: bool = True,
    dedupe_by: str = "set"      # "set" or "ordered"
) -> Tuple[List[Dict[str, Any]], int]:
    """
    Joint hyperedge completion by maximizing a *time-weighted* retention:

        F_w(U) = sum_{t=0}^{L-1} w_t * (x0^T Q_U^t 1)

    where w_t increases with t so longer walks carry more weight.
    Outside V\\U is absorbing. Start x0 is uniform over preserved seeds.

    weight_mode:
      - "linear": w_t = t
      - "poly"  : w_t = t^p  (p = weight_param, default 2.0)  [w_0=0]
      - "exp"   : w_t = (base)^t (base = weight_param, base>1)
      - "custom": use `time_weights` directly (array of length L)

    If `normalize_weights` is True, weights are scaled so sum_t w_t = 1.
    """

    # ---------- helpers: mapping & RNG ----------
    def _get_indexer(node_map) -> Callable[[Any], int]:
        if callable(node_map):
            return lambda u: int(node_map(u))
        if hasattr(node_map, "get"):
            return lambda u: int(node_map[u])
        return lambda u: int(u)

    node_to_idx = _get_indexer(node_map)

    def _ensure_csr_rowstochastic(P_dense: np.ndarray) -> sp.csr_matrix:
        P = sp.csr_matrix(P_dense, dtype=np.float64)
        rs = np.asarray(P.sum(axis=1)).ravel()
        safe = rs > 0
        Dinv = sp.diags(1.0 / np.where(safe, rs, 1.0))
        return (Dinv @ P).tocsr()

    def _to_indices(nodes: Iterable[Any]) -> List[int]:
        return [node_to_idx(u) for u in nodes]

    def _make_time_weights(Lh: int) -> np.ndarray:
        """Build increasing weights w[0..L-1] according to mode/params."""
        if time_weights is not None:
            w = np.asarray(time_weights, dtype=float)
            if w.shape != (Lh,):
                raise ValueError(f"time_weights must have shape ({Lh},)")
            return w

        t = np.arange(Lh, dtype=float)
        if weight_mode == "linear":
            w = t  # (0,1,2,...)
        elif weight_mode == "poly":
            p = float(weight_param)
            if p < 1:
                raise ValueError("For 'poly', weight_param p must be >= 1.")
            w = t**p
        elif weight_mode == "exp":
            base = float(weight_param)
            if base <= 1.0:
                raise ValueError("For 'exp', weight_param (base) must be > 1.")
            w = np.power(base, t)  # (base^0, base^1, ...)
            # Optional: zero-out t=0 if you don't want the trivial start to dominate:
            # w[0] = 0.0
        elif weight_mode == "custom":
            raise ValueError("Provide `time_weights` when weight_mode='custom'.")
        else:
            raise ValueError("weight_mode must be one of {'linear','poly','exp','custom'}.")

        # default: do not reward the trivial starting mass at t=0
        if weight_mode in {"linear","poly"}:
            w[0] = 0.0

        if normalize_weights:
            s = w.sum()
            if s > 0:
                w = w / s
        return w

    # ---------- time-weighted retention ----------
    def _retention_score_weighted(P: sp.csr_matrix, U_nodes: Iterable[Any], S_nodes: Iterable[Any],
                                  Lh: int, w: np.ndarray) -> float:
        """
        F_w(U) = sum_{t=0}^{L-1} w_t * (x0^T Q_U^t 1), with x0 uniform on S∩U.
        """
        U_list_nodes = list(U_nodes)
        if not U_list_nodes:
            return 0.0

        U_idx = _to_indices(U_list_nodes)
        local_pos = {u: i for i, u in enumerate(U_list_nodes)}
        S_in_local = [local_pos[u] for u in S_nodes if u in local_pos]
        if len(S_in_local) == 0:
            return 0.0

        Q = P[U_idx, :][:, U_idx].tocsr()

        y = np.zeros(len(U_idx), dtype=np.float64)
        y[S_in_local] = 1.0 / len(S_in_local)

        total = 0.0
        # t = 0..L-1
        for t in range(Lh):
            s = float(y.sum())
            total += w[t] * s
            if t < Lh - 1:
                y = y @ Q
                if y.sum() <= 1e-15:
                    # remaining terms contribute ~0 (weights nonnegative)
                    break
        return total

    def _lazy_greedy_select(P: sp.csr_matrix, seeds_S: List[Any], V_pool_nodes: List[Any],
                            need: int, Lh: int, w: np.ndarray,
                            trace_list: Optional[List[Dict]]) -> List[Any]:
        """
        CELF lazy greedy on the *weighted* retention objective.
        """
        if need <= 0:
            return []

        U = set(seeds_S)
        base = _retention_score_weighted(P, U, seeds_S, Lh, w)

        heap = []  # (-gain, node, when_computed)
        chosen: List[Any] = []

        # initial gains
        for v in V_pool_nodes:
            if v in U:
                continue
            gain = _retention_score_weighted(P, U | {v}, seeds_S, Lh, w) - base
            heapq.heappush(heap, (-gain, v, 0))

        while len(chosen) < need and heap:
            neg_gain, v, when = heapq.heappop(heap)
            # Recompute lazily if U changed since last computation
            if when < len(chosen):
                new_gain = _retention_score_weighted(P, U | {v}, seeds_S, Lh, w) - \
                           _retention_score_weighted(P, U, seeds_S, Lh, w)
                heapq.heappush(heap, (-new_gain, v, len(chosen)))
                continue

            gain = -neg_gain
            U.add(v)
            chosen.append(v)
            base += gain
            if trace_list is not None:
                trace_list.append({'step': len(chosen), 'picked': v, 'marginal_gain': float(gain), 'F_w': float(base)})

        return chosen

    def score_edge(nodes_tuple, S_last, node_map):
        scored_final = compute_hyperedge_scores([list(nodes_tuple)], S_last, node_map, methods=['js_generalized'])
        return float(scored_final['js_generalized'][0])

    # ---------- inputs & setup ----------
    Em_list = list(Em)
    V_pool  = sorted(set(Vpool))
    m = len(Em_list)
    if m == 0:
        return [], 0
    if L < 2:
        raise ValueError("L must be >= 2 for multi-step effects.")

    # P from first-step matrix, normalized defensively
    P_dense = S_steps[0] if isinstance(S_steps, np.ndarray) else S_steps[0]
    P_rw = _ensure_csr_rowstochastic(np.asarray(P_dense, dtype=np.float64))

    # build time weights (increasing with t)
    w = _make_time_weights(L)

    # sanity check node_map
    _ = node_to_idx(Em_list[0])

    num_preserve = max(1, int(alpha * m))
    num_missing  = m - num_preserve
    if num_missing <= 0:
        raise ValueError("alpha too high; nothing left to guess.")

    S_last = S_steps[-1]
    rng = np.random.default_rng(seed)

    trials_out: List[Dict[str, Any]] = []
    seen = set()
    num_duplicates_skipped = 0

    for trial_idx in range(trial):
        preserved_list = rng.choice(Em_list, size=num_preserve, replace=False).tolist()
        target_missing = [x for x in Em_list if x not in preserved_list]
        V_cand = [v for v in V_pool if v not in preserved_list]

        trace = [] if report_trace else None
        guessed = _lazy_greedy_select(
            P=P_rw,
            seeds_S=preserved_list,
            V_pool_nodes=V_cand,
            need=num_missing,
            Lh=L,
            w=w,
            trace_list=trace
        )

        completed = tuple(list(preserved_list) + list(guessed))
        best_score = score_edge(completed, S_last, node_map)

        correct = tuple(g for g in guessed if g in target_missing)
        correct_count = len(correct)
        denom = len(target_missing)
        correct_ratio = (correct_count / denom) if denom > 0 else 1.0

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

        out = {
            'trial_number': trial_idx,
            'preserved': tuple(preserved_list),
            'guessed':   list(guessed),
            'completed': completed,
            'score':     best_score,   # keep your js_generalized reporting
            'target_missing': tuple(target_missing),
            'correct':   correct,
            'correct_count': int(correct_count),
            'correct_ratio': float(correct_ratio),
        }
        if report_trace:
            out['trace'] = trace
        trials_out.append(out)

    return trials_out, num_duplicates_skipped

### PLOT SCORES #### 
from typing import Dict, Any, Tuple, List, Optional
import numpy as np
import matplotlib.pyplot as plt
import math
from itertools import combinations
from typing import Dict, Any, Iterable, List, Optional, Union, Tuple
import numpy as np
import scipy.sparse as sp
import matplotlib.pyplot as plt

# ---------- core helpers (same as the guesser) ----------
def _get_indexer(node_map):
    if callable(node_map): return lambda u: int(node_map(u))
    if hasattr(node_map, "get"): return lambda u: int(node_map[u])
    return lambda u: int(u)

def _ensure_csr_rowstochastic(P_dense) -> sp.csr_matrix:
    P = sp.csr_matrix(np.asarray(P_dense, float))
    rs = np.asarray(P.sum(axis=1)).ravel()
    Dinv = sp.diags(1.0 / np.where(rs > 0, rs, 1.0))
    return (Dinv @ P).tocsr()

def _make_time_weights(Lh: int, mode: str, param: float, normalize: bool=True) -> np.ndarray:
    t = np.arange(Lh, dtype=float)
    if mode == "linear":
        w = t; w[0] = 0.0
    elif mode == "poly":
        p = float(param)
        if p < 1: raise ValueError("poly p>=1")
        w = t**p; w[0] = 0.0
    else:  # exp
        base = float(param)
        if base <= 1.0: raise ValueError("exp base>1")
        w = np.power(base, t)
    return (w / w.sum()) if (normalize and w.sum() > 0) else w

def _mask_range(w: np.ndarray, k_min: int, k_max: Optional[int], normalize: bool=True) -> np.ndarray:
    w2 = w.copy()
    if k_min > 0: w2[:k_min] = 0.0
    if k_max is not None and k_max + 1 < len(w2): w2[k_max+1:] = 0.0
    return (w2 / w2.sum()) if (normalize and w2.sum() > 0) else w2

def _fit_line_score_gap_K(
    preserved: Iterable[Any],
    V_pool: List[Any],
    num_missing: int,
    true_score_K: float,
    score_at_K_fn,
    *,
    sample_size: int,
    seed_fit: int,
    gap_mode: str = "relative",
    eps: float = 1e-12,
) -> Tuple[float, float]:
    if sample_size <= 2:
        return 0.0, 0.0
    np_rng = np.random.default_rng(seed_fit)
    X, Y = [], []
    preserved = tuple(preserved)
    rest = [v for v in V_pool if v not in preserved]
    seen = set(); tries = 0; max_tries = 10*sample_size
    while len(X) < sample_size and tries < max_tries:
        tries += 1
        pick = tuple(sorted(np_rng.choice(rest, size=num_missing, replace=False).tolist()))
        if pick in seen: continue
        seen.add(pick)
        U = tuple(preserved) + pick
        x = score_at_K_fn(U)
        g_raw = abs(x - true_score_K)
        g = g_raw/(abs(x)+abs(true_score_K)+eps) if gap_mode=="relative" else g_raw
        X.append(x); Y.append(g)
    if len(X) < 3:
        return 0.0, 0.0
    X = np.asarray(X, float); Y = np.asarray(Y, float)
    A = np.vstack([np.ones_like(X), X]).T
    coef, _, _, _ = np.linalg.lstsq(A, Y, rcond=None)
    return float(coef[0]), float(coef[1])

def _rank_in_desc(arr_sorted_desc: np.ndarray, val: float) -> int:
    # 1 + count of elements >= val
    return int(1 + np.sum(arr_sorted_desc >= val))


def _get_indexer(node_map):
    if callable(node_map): return lambda u: int(node_map(u))
    if hasattr(node_map, "get"): return lambda u: int(node_map[u])
    return lambda u: int(u)

def _ensure_csr_rowstochastic(P_dense: np.ndarray) -> sp.csr_matrix:
    P = sp.csr_matrix(np.asarray(P_dense, float))
    rs = np.asarray(P.sum(axis=1)).ravel()
    Dinv = sp.diags(1.0 / np.where(rs > 0, rs, 1.0))
    return (Dinv @ P).tocsr()

def _make_time_weights_ret(
    Lh: int,
    weight_mode: str,
    weight_param: float,
    time_weights: Optional[np.ndarray],
    normalize_weights: bool
) -> np.ndarray:
    if time_weights is not None:
        w = np.asarray(time_weights, float)
        if w.shape != (Lh,):
            raise ValueError(f"time_weights must have shape ({Lh},)")
        return (w / w.sum()) if (normalize_weights and w.sum() > 0) else w

    t = np.arange(Lh, dtype=float)
    if weight_mode == "linear":
        w = t
        w[0] = 0.0
    elif weight_mode == "poly":
        p = float(weight_param)
        if p < 1: raise ValueError("poly p>=1")
        w = t**p
        w[0] = 0.0
    elif weight_mode == "exp":
        base = float(weight_param)
        if base <= 1.0: raise ValueError("exp base>1")
        w = np.power(base, t)
    else:
        raise ValueError("weight_mode must be one of {'linear','poly','exp'}")
    return (w / w.sum()) if (normalize_weights and w.sum() > 0) else w

def _mask_and_norm_weights(w: np.ndarray,
                           k_min: int,
                           k_max: Optional[int],
                           renorm: bool) -> np.ndarray:
    w2 = w.copy()
    k_min_eff = max(0, int(k_min))
    if k_min_eff > 0:
        w2[:k_min_eff] = 0.0
    if k_max is not None:
        k_max_eff = int(k_max)
        if k_max_eff + 1 < len(w2):
            w2[k_max_eff+1:] = 0.0
    if renorm and w2.sum() > 0:
        w2 = w2 / w2.sum()
    return w2

def _rank_in_desc(arr_sorted_desc: np.ndarray, val: float) -> int:
    # 1 + count of elements >= val
    return int(1 + np.sum(arr_sorted_desc >= val))

def _rank_gap_for_trial_at_K(
    Em: Iterable[Any],
    trial_entry: Dict[str, Any],
    S_steps: Union[List[np.ndarray], np.ndarray],
    Vpool: Iterable[Any],
    node_map,
    *,
    # --- K controls the score horizon (G_w uses k=0..K-1); retention uses L_ret ---
    K: int,
    # --- UNUSED legacy knobs below (kept for API compatibility) ---
    gap_mode: str = "relative",
    outlier_mu: float = 0.8,
    # --------------------------------------------------------------
    lambda_retention: float = 0.5,
    L_ret: int = 5,
    weight_mode: str = "exp",
    weight_param: float = 1.2,
    time_weights: Optional[np.ndarray] = None,
    normalize_weights: bool = True,
    score_agg: str = "weighted_mean",  # {"weighted_mean","uniform_mean","min"}
    method_score: str = "js_generalized",

    retention_k_min: int = 1,
    retention_k_max: Optional[int] = None,
    retention_normalize_after_mask: bool = True,

    ref_sample_size: int = 8000,      # UNUSED here; kept for compatibility
    ref_sample_seed: int = 777,       # UNUSED
    eps: float = 1e-12,               # UNUSED
    max_candidates: int = 50_000,
    rng_seed: Optional[int] = 123,
) -> Dict[str, Any]:
    """
    For this trial (fixed preserved & guess), build the candidate space of completions,
    compute J_K(U) = λ F_ret(U) + (1-λ) G_{w,K}(U), and return rank(TRUE), rank(GUESS), and gap.

    - G_{w,K} aggregates hyperedge score over steps k=0..K-1 using the same scheme as the guesser.
    - F_ret uses L_ret and (retention_k_min, retention_k_max) masking, same as the guesser.
    """
    Em = tuple(Em)
    preserved = tuple(trial_entry['preserved'])
    guess_edge = tuple(trial_entry['completed'])
    m = len(Em)

    # S_steps -> list
    if isinstance(S_steps, np.ndarray):
        max_K_available = S_steps.shape[0]
        S_list = [S_steps[k] for k in range(max_K_available)]
    else:
        S_list = list(S_steps)
        max_K_available = len(S_list)
    if not (1 <= K <= max_K_available):
        raise ValueError(f"K must be in 1..{max_K_available}")

    # --- retention walk from first-step matrix
    P_rw = _ensure_csr_rowstochastic(S_list[0])

    # --- weights for score aggregation over first K steps
    L_eff = K
    w_time_score = _make_time_weights_ret(
        Lh=L_eff,
        weight_mode=weight_mode,
        weight_param=weight_param,
        time_weights=time_weights,
        normalize_weights=normalize_weights
    )

    # --- retention weights (length L_ret), then masked to long-walk window
    w_time_ret_base = _make_time_weights_ret(
        Lh=L_ret,
        weight_mode=weight_mode,
        weight_param=weight_param,
        time_weights=None,  # retention has its own base
        normalize_weights=normalize_weights
    )
    w_time_ret = _mask_and_norm_weights(
        w_time_ret_base, retention_k_min, retention_k_max, retention_normalize_after_mask
    )

    node_to_idx = _get_indexer(node_map)

    # --- F_ret(U; preserved)
    def F_retention(U_nodes: Iterable[Any]) -> float:
        U_list = list(U_nodes)
        if not U_list: return 0.0
        idx = [node_to_idx(u) for u in U_list]
        loc = {u: i for i, u in enumerate(U_list)}
        Sloc = [loc[u] for u in preserved if u in loc]
        if not Sloc: return 0.0
        Q = P_rw[idx, :][:, idx].tocsr()
        y = np.zeros(len(idx)); y[Sloc] = 1.0/len(Sloc)
        total = 0.0
        for t in range(L_ret):
            total += w_time_ret[t] * float(y.sum())
            if t < L_ret-1:
                y = y @ Q
                if y.sum() <= 1e-15: break
        return total

    # --- G_{w,K}(U): aggregate score over steps 0..K-1
    def G_score(U_nodes: Iterable[Any]) -> float:
        edge = [list(U_nodes)]
        if score_agg == "uniform_mean":
            vals = []
            for k in range(L_eff):
                res = compute_hyperedge_scores(edge, S_list[k], node_map, methods=[method_score])
                vals.append(float(np.asarray(res[method_score], float).ravel()[0]))
            return float(np.mean(vals)) if vals else 0.0
        elif score_agg == "min":
            mn = np.inf
            for k in range(L_eff):
                res = compute_hyperedge_scores(edge, S_list[k], node_map, methods=[method_score])
                v = float(np.asarray(res[method_score], float).ravel()[0])
                if v < mn:
                    mn = v
            return float(mn if mn < np.inf else 0.0)
        else:  # "weighted_mean"
            s = 0.0
            for k in range(L_eff):
                res = compute_hyperedge_scores(edge, S_list[k], node_map, methods=[method_score])
                v = float(np.asarray(res[method_score], float).ravel()[0])
                s += w_time_score[k] * v
            return float(s)

    # --- joint objective J_K(U)
    def J_of(U_nodes: Iterable[Any]) -> float:
        F = F_retention(U_nodes)
        G = G_score(U_nodes)
        return lambda_retention * F + (1.0 - lambda_retention) * G

    # --- candidate space: completions of preserved
    V_all = list(dict.fromkeys(list(Vpool)))
    for v in preserved:
        if v not in V_all:
            V_all.append(v)

    k_missing = m - len(preserved)
    if k_missing < 0:
        raise ValueError("preserved larger than Em.")
    true_edge = tuple(Em)
    rest = [v for v in V_all if v not in preserved]
    n_total = math.comb(len(rest), k_missing)

    rng = np.random.default_rng(rng_seed)
    sampled = False
    if n_total <= max_candidates:
        C_iter = combinations(rest, k_missing)
        comps = [tuple(sorted(c)) for c in C_iter]
    else:
        sampled = True
        seen = set(); comps = []
        while len(comps) < max_candidates:
            pick = tuple(sorted(rng.choice(rest, size=k_missing, replace=False).tolist()))
            if pick not in seen:
                seen.add(pick); comps.append(pick)

    candidates = [tuple(preserved) + c for c in comps]
    candidates = [u for u in candidates if u != true_edge and u != guess_edge]

    if len(candidates) == 0:
        J_true, J_guess = J_of(true_edge), J_of(guess_edge)
        return {
            "n": 0,
            "rank_true": 1, "rank_guess": 1, "rank_gap": 0, "rank_gap_norm": 0.0,
            "J_true": float(J_true), "J_guess": float(J_guess),
            "sampled": bool(sampled)
        }

    J_vals = np.array([J_of(U) for U in candidates], dtype=float)
    J_sorted = np.sort(J_vals)[::-1]
    J_true  = J_of(true_edge)
    J_guess = J_of(guess_edge)

    r_true  = _rank_in_desc(J_sorted, J_true)
    r_guess = _rank_in_desc(J_sorted, J_guess)
    gap = abs(r_true - r_guess)

    return {
        "n": int(len(candidates)),
        "rank_true": int(r_true),
        "rank_guess": int(r_guess),
        "rank_gap": int(gap),
        "rank_gap_norm": float(gap / max(1, len(candidates))),
        "J_true": float(J_true),
        "J_guess": float(J_guess),
        "sampled": bool(sampled),
    }



# ---------- aggregate across many trials & edges for a list of K ----------
def compute_mean_rank_gap_vs_K(
    guesses_by_key: Dict[Any, List[Dict[str, Any]]],   # key -> [trial dicts]
    Em_by_key: Dict[Any, Iterable[Any]],               # key -> Em (true edge)
    S_steps: Union[List[np.ndarray], np.ndarray],
    Vpool: Iterable[Any],
    node_map,
    *,
    K_values: Optional[List[int]] = None,

    # --- SAME knobs as the retention guesser ---
    lambda_retention: float = 0.5,
    L_ret: int = 5,
    weight_mode: str = "exp",
    weight_param: float = 1.2,
    time_weights: Optional[np.ndarray] = None,
    normalize_weights: bool = True,
    score_agg: str = "weighted_mean",
    method_score: str = "js_generalized",

    retention_k_min: int = 1,
    retention_k_max: Optional[int] = None,
    retention_normalize_after_mask: bool = True,

    # sampling + CI
    max_candidates: int = 50_000,
    rng_seed: Optional[int] = 123,
    alpha: float = 0.05,
) -> Dict[str, Any]:
    # S_steps -> list
    if isinstance(S_steps, np.ndarray):
        max_K_available = S_steps.shape[0]
        S_list = [S_steps[k] for k in range(max_K_available)]
    else:
        S_list = list(S_steps)
        max_K_available = len(S_list)
    if not S_list:
        raise ValueError("S_steps is empty.")
    if K_values is None:
        K_values = list(range(1, max_K_available + 1))

    # t critical (scipy if available -> else normal)
    def t_crit(df: int, alpha: float = 0.05) -> float:
        try:
            from scipy.stats import t as student_t
            return float(student_t.ppf(1 - alpha/2.0, df))
        except Exception:
            return 1.96

    out = {"K": [], "mean_gap": [], "moe_gap": [], "mean_gap_norm": [], "moe_gap_norm": [], "n_trials": []}

    for K in tqdm(K_values):
        per_trial_gaps = []
        per_trial_gaps_norm = []
        n_trials = 0

        for key, trials in tqdm(guesses_by_key.items()):
            Em = Em_by_key[key]
            for tr in trials:
                stats = _rank_gap_for_trial_at_K(
                    Em=Em,
                    trial_entry=tr,
                    S_steps=S_steps,
                    Vpool=Vpool,
                    node_map=node_map,
                    K=K,

                    # match the guesser’s scoring J_K(U)
                    lambda_retention=lambda_retention,
                    L_ret=L_ret,
                    weight_mode=weight_mode,
                    weight_param=weight_param,
                    time_weights=time_weights,
                    normalize_weights=normalize_weights,
                    score_agg=score_agg,
                    method_score=method_score,
                    retention_k_min=retention_k_min,
                    retention_k_max=retention_k_max,
                    retention_normalize_after_mask=retention_normalize_after_mask,

                    # sampling
                    max_candidates=max_candidates,
                    rng_seed=rng_seed,
                )
                per_trial_gaps.append(stats["rank_gap"])
                per_trial_gaps_norm.append(stats["rank_gap_norm"])
                n_trials += 1

        if n_trials == 0:
            continue

        gaps = np.array(per_trial_gaps, float)
        gaps_n = np.array(per_trial_gaps_norm, float)
        mean_gap = float(gaps.mean())
        mean_gap_norm = float(gaps_n.mean())

        if n_trials >= 2:
            s_gap = float(gaps.std(ddof=1)); s_gap_n = float(gaps_n.std(ddof=1))
            tcv = t_crit(n_trials - 1, alpha)
            moe_gap = tcv * s_gap / math.sqrt(n_trials)
            moe_gap_n = tcv * s_gap_n / math.sqrt(n_trials)
        else:
            moe_gap = 0.0; moe_gap_n = 0.0

        out["K"].append(K)
        out["mean_gap"].append(mean_gap)
        out["moe_gap"].append(moe_gap)
        out["mean_gap_norm"].append(mean_gap_norm)
        out["moe_gap_norm"].append(moe_gap_n)
        out["n_trials"].append(n_trials)

    return out

# ---------- nice, thick plots for two models ----------
def plot_mean_rank_gap_two_models(
    stats_clique: Dict[str, Any],
    stats_hyper: Dict[str, Any],
    *,
    normalize: bool = False,
    title: str = "Average rank gap vs K (TRUE vs GUESS)",
    y_label: Optional[str] = None
):
    Kc = np.array(stats_clique["K"]); Kh = np.array(stats_hyper["K"])
    if normalize:
        yc = np.array(stats_clique["mean_gap_norm"])
        eh_c = np.array(stats_clique["moe_gap_norm"])
        yh = np.array(stats_hyper["mean_gap_norm"])
        eh_h = np.array(stats_hyper["moe_gap_norm"])
        ylabel = y_label or "mean normalized rank gap"
    else:
        yc = np.array(stats_clique["mean_gap"])
        eh_c = np.array(stats_clique["moe_gap"])
        yh = np.array(stats_hyper["mean_gap"])
        eh_h = np.array(stats_hyper["moe_gap"])
        ylabel = y_label or "mean rank gap"

    plt.figure(figsize=(7.2, 4.8))
    # thick lines + CI bands
    plt.plot(Kc, yc, linewidth=3, label="Clique")
    plt.fill_between(Kc, yc - eh_c, yc + eh_c, alpha=0.15)
    plt.plot(Kh, yh, linewidth=3, label="Hypergraph")
    plt.fill_between(Kh, yh - eh_h, yh + eh_h, alpha=0.15)
    plt.xlabel("walk length K")
    plt.ylabel(ylabel)
    plt.title(title)
    plt.legend()
    plt.tight_layout()
    plt.show()


def plot_rank_curve_like_guesser(
    Em: Iterable[Any],
    trial_entry: Dict[str, Any],              # one dict from the trials list
    Vpool: Iterable[Any],
    S_steps: Union[List[np.ndarray], np.ndarray],
    node_map,
    *,
    method_score: str = "js_generalized",
    K: Optional[int] = None,
    gap_mode: Optional[str] = None,           # {"relative","abs"}
    a_hat: Optional[float] = None,
    b_hat: Optional[float] = None,

    outlier_mu: float = 0.8,
    lambda_retention: float = 0.5,
    L_ret: int = 5,
    weight_mode: str = "exp",
    weight_param: float = 1.2,
    retention_k_min: int = 1,
    retention_k_max: Optional[int] = None,
    normalize_weights: bool = True,
    eps: float = 1e-12,

    max_candidates: int = 50_000,
    rng_seed: Optional[int] = 123,
    title_prefix: str = "Rank curve (guesser metric)",
    annotate_points: bool = True,
) -> Dict[str, Any]:
    """
    Plot the exact objective the guesser maximizes:
        J(U) = λ F_retention(U) + (1-λ) [ score_K(U) - μ * max(0, gap_K(U) - (a + b*score_K(U))) ]
    over completions of the trial's preserved set. Marks TRUE and GUESS.
    """

    # ---------- normalize inputs ----------
    Em = tuple(Em)
    preserved = tuple(trial_entry['preserved'])
    guess_edge = tuple(trial_entry['completed'])
    m = len(Em)

    # S_steps -> list (NO walrus operator)
    if isinstance(S_steps, np.ndarray):
        max_K_available = S_steps.shape[0]
        S_list = [S_steps[k] for k in range(max_K_available)]
    else:
        S_list = list(S_steps)
        max_K_available = len(S_list)
    if max_K_available == 0:
        raise ValueError("S_steps is empty.")

    # Infer K/gap_mode/(a,b) from trial if not provided
    fit_line = trial_entry.get('fit_line', {})
    if K is None:
        K = int(fit_line.get('K', max_K_available))
    if gap_mode is None:
        gap_mode = fit_line.get('gap_mode', 'relative')
    if a_hat is None:
        a_hat = float(fit_line.get('a', 0.0))
    if b_hat is None:
        b_hat = float(fit_line.get('b', 0.0))
    if not (1 <= K <= max_K_available):
        raise ValueError(f"K must be in 1..{max_K_available} (got {K})")

    # ---------- utility: node indexer ----------
    def _get_indexer(node_map_):
        if callable(node_map_): return lambda u: int(node_map_(u))
        if hasattr(node_map_, "get"): return lambda u: int(node_map_[u])
        return lambda u: int(u)
    node_to_idx = _get_indexer(node_map)

    # ---------- scoring at K ----------
    def score_at_K(nodes) -> float:
        S = S_list[K - 1]
        res = compute_hyperedge_scores([list(nodes)], S, node_map, methods=[method_score])
        return float(np.asarray(res[method_score]).ravel()[0])

    # ---------- retention helpers ----------
    def _ensure_csr_rowstochastic(P_dense) -> sp.csr_matrix:
        P = sp.csr_matrix(np.asarray(P_dense, float))
        rs = np.asarray(P.sum(axis=1)).ravel()
        Dinv = sp.diags(1.0 / np.where(rs > 0, rs, 1.0))
        return (Dinv @ P).tocsr()

    def _make_time_weights(Lh: int) -> np.ndarray:
        t = np.arange(Lh, dtype=float)
        if weight_mode == "linear":
            w = t; w[0] = 0.0
        elif weight_mode == "poly":
            p = float(weight_param)
            if p < 1: raise ValueError("poly p>=1")
            w = t**p; w[0] = 0.0
        else:  # "exp"
            base = float(weight_param)
            if base <= 1.0: raise ValueError("exp base>1")
            w = np.power(base, t)
        if normalize_weights and w.sum() > 0:
            w = w / w.sum()
        return w

    def _mask_range(w: np.ndarray, k_min: int, k_max: Optional[int]) -> np.ndarray:
        w2 = w.copy()
        if k_min > 0: w2[:k_min] = 0.0
        if k_max is not None and k_max + 1 < len(w2): w2[k_max+1:] = 0.0
        s = w2.sum()
        return (w2 / s) if (normalize_weights and s > 0) else w2

    w_ret = _mask_range(_make_time_weights(L_ret), retention_k_min, retention_k_max)
    P_rw = _ensure_csr_rowstochastic(S_list[0])

    def F_retention(U_nodes: Iterable[Any], S_nodes: Iterable[Any]) -> float:
        U_list = list(U_nodes)
        if not U_list: return 0.0
        idx = [node_to_idx(u) for u in U_list]
        loc = {u: i for i, u in enumerate(U_list)}
        Sloc = [loc[u] for u in S_nodes if u in loc]
        if not Sloc: return 0.0
        Q = P_rw[idx, :][:, idx].tocsr()
        y = np.zeros(len(idx)); y[Sloc] = 1.0/len(Sloc)
        total = 0.0
        for t in range(L_ret):
            total += w_ret[t] * float(y.sum())
            if t < L_ret-1:
                y = y @ Q
                if y.sum() <= 1e-15: break
        return total

    # ---------- candidate space: completions of preserved ----------
    V_all = list(dict.fromkeys(list(Vpool)))
    for v in preserved:
        if v not in V_all:
            V_all.append(v)
    k_missing = m - len(preserved)
    if k_missing < 0:
        raise ValueError("preserved larger than Em.")
    true_edge = tuple(Em)
    rest = [v for v in V_all if v not in preserved]
    n_total = math.comb(len(rest), k_missing)
    rng = np.random.default_rng(rng_seed)
    sampled = False
    if n_total <= max_candidates:
        C_iter = combinations(rest, k_missing)
        C_list = [tuple(sorted(c)) for c in C_iter]
    else:
        sampled = True
        seen = set(); C_list = []
        while len(C_list) < max_candidates:
            pick = tuple(sorted(rng.choice(rest, size=k_missing, replace=False).tolist()))
            if pick not in seen:
                seen.add(pick); C_list.append(pick)
    candidates = [tuple(preserved) + c for c in C_list]
    candidates = [u for u in candidates if u != true_edge and u != guess_edge]

    # ---------- objective J consistent with guesser ----------
    true_score_K = score_at_K(true_edge)

    def J_of(U) -> float:
        x = score_at_K(U)
        gap_raw = abs(x - true_score_K)
        if gap_mode == "relative":
            gap = gap_raw / (abs(x) + abs(true_score_K) + eps)
        else:
            gap = gap_raw
        resid_pos = max(0.0, gap - (a_hat + b_hat * x))
        F = F_retention(U, preserved)
        return lambda_retention * F + (1.0 - lambda_retention) * (x - outlier_mu * resid_pos)

    J_vals = np.array([J_of(U) for U in candidates], dtype=float)
    J_true  = J_of(true_edge)
    J_guess = J_of(guess_edge)

    # ---------- rank curve (descending J) ----------
    order = np.argsort(-J_vals)
    J_sorted = J_vals[order]
    x_rank = np.arange(1, len(J_sorted) + 1)

    def rank_of(val: float) -> int:
        return int(1 + np.sum(J_sorted >= val))

    r_true  = rank_of(J_true)
    r_guess = rank_of(J_guess)

    # ---------- plot ----------
    plt.figure(figsize=(7, 4.8))
    if len(J_sorted) > 0:
        plt.plot(x_rank, J_sorted, linewidth=2, label="candidates")
    plt.scatter([r_true],  [J_true],  s=90, marker="*", label="TRUE")
    plt.scatter([r_guess], [J_guess], s=70, marker="s", label="GUESS")

    ttl_suffix = f"K={K} (sampled {len(candidates)}/{n_total})" if sampled else f"K={K}"
    plt.title(f"{title_prefix} — {ttl_suffix}")
    plt.xlabel("sample rank (desc by J)")
    plt.ylabel("objective J (same as guesser)")
    if annotate_points:
        plt.annotate(f"TRUE (r={r_true})",  (r_true,  J_true),  xytext=(5, 5), textcoords="offset points")
        plt.annotate(f"GUESS (r={r_guess})", (r_guess, J_guess), xytext=(5, 5), textcoords="offset points")
    plt.legend()
    plt.tight_layout()
    plt.show()

    return {
        "true_J": float(J_true), "guess_J": float(J_guess),
        "true_rank": int(r_true), "guess_rank": int(r_guess),
        "n_candidates": int(len(candidates)),
        "sampled": bool(sampled),
        "K": int(K),
        "gap_mode": str(gap_mode),
        "a": float(a_hat), "b": float(b_hat),
    }

def plot_score_gap_evolution(
    clique_trials_over_k: Dict[int, Dict[Any, List[dict]]],
    hyper_trials_over_k: Dict[int, Dict[Any, List[dict]]],
    S_steps_clique: List[np.ndarray],
    S_steps_hyper: List[np.ndarray],
    node_map: Dict[Any, int],
    score_method: str = "js_generalized",
    show_ci: bool = True,
    ci_level: float = 0.95,
    ax: Optional[plt.Axes] = None,
) -> Dict[str, Dict[str, List[float]]]:
    """
    Plot the evolution over K of the average score GAP between the true hyperedge and the predicted one
    for both EDVW-clique and Hyperwalk trials. The score for each edge is computed using S_steps[k-1].

    GAP_K = score_K(true_edge) - score_K(predicted_edge),
        true_edge     = preserved ∪ target_missing
        predicted_edge= completed (i.e., preserved + guessed)

    Parameters
    ----------
    clique_trials_over_k : dict[int -> dict[edge_key -> list[trial_dict]]]
        Trials collected for the EDVW-clique walk, keyed by K.
    hyper_trials_over_k : dict[int -> dict[edge_key -> list[trial_dict]]]
        Trials collected for the Hyperwalk, keyed by K.
    S_steps_clique : list of np.ndarray
        Score/transition matrices per step for the clique walk. Must have length >= max K.
    S_steps_hyper : list of np.ndarray
        Score/transition matrices per step for the hyperwalk. Must have length >= max K.
    node_map : dict
        Mapping node_id -> matrix index used by compute_hyperedge_scores.
    score_method : str
        Method name to pick from compute_hyperedge_scores (default: 'js_generalized').
    show_ci : bool
        If True, shade 95% (or ci_level) confidence intervals (normal approximation).
    ci_level : float
        Confidence level for the interval (default 0.95).
    ax : matplotlib.axes.Axes or None
        If provided, plot into this axis; otherwise create a new figure.

    Returns
    -------
    summary : dict
        {
          'clique': {'K': [...], 'mean_gap': [...], 'ci_low': [...], 'ci_high': [...], 'n': [...]},
          'hyper' : {'K': [...], 'mean_gap': [...], 'ci_low': [...], 'ci_high': [...], 'n': [...]}
        }
    """
    # --- Expect compute_hyperedge_scores to be available in scope ---
    try:
        _ = compute_hyperedge_scores
    except NameError:
        raise RuntimeError("compute_hyperedge_scores must be defined in the current scope.")

    def _compute_stats_for_method(
        trials_over_k: Dict[int, Dict[Any, List[dict]]],
        S_steps: List[np.ndarray],
    ) -> Tuple[List[int], List[float], List[float], List[float], List[int]]:
        Ks = sorted(trials_over_k.keys())
        mean_gap, ci_low, ci_high, n_eff = [], [], [], []

        z = 1.96 if abs(ci_level - 0.95) < 1e-9 else None  # use normal approx; 95% by default

        for K in Ks:
            S_k = S_steps[K - 1]
            gaps = []

            # Flatten across edges and trials
            bucket = trials_over_k[K]
            for _edge_key, trials in bucket.items():
                for tr in trials:
                    preserved = list(tr['preserved'])
                    target_missing = list(tr['target_missing'])
                    predicted_completed = list(tr['completed'])
                    # True edge is preserved U target_missing
                    true_completed = preserved + target_missing  # disjoint by construction

                    s_true = float(
                        compute_hyperedge_scores([true_completed], S_k, node_map, methods=[score_method])[score_method][0]
                    )
                    s_pred = float(
                        compute_hyperedge_scores([predicted_completed], S_k, node_map, methods=[score_method])[score_method][0]
                    )
                    gaps.append(s_true - s_pred)

            n = len(gaps)
            n_eff.append(n)
            if n == 0:
                mean_gap.append(np.nan); ci_low.append(np.nan); ci_high.append(np.nan)
                continue

            arr = np.asarray(gaps, dtype=float)
            m = float(np.mean(arr))
            mean_gap.append(m)

            if show_ci and n > 1:
                # Normal approximation for CI on the mean
                se = float(np.std(arr, ddof=1)) / np.sqrt(n)
                z_use = z if z is not None else 1.96  # keep it simple
                moe = z_use * se
                ci_low.append(m - moe)
                ci_high.append(m + moe)
            else:
                ci_low.append(np.nan)
                ci_high.append(np.nan)

        return Ks, mean_gap, ci_low, ci_high, n_eff

    Ks_c, mean_c, low_c, high_c, n_c = _compute_stats_for_method(clique_trials_over_k, S_steps_clique)
    Ks_h, mean_h, low_h, high_h, n_h = _compute_stats_for_method(hyper_trials_over_k, S_steps_hyper)

    if ax is None:
        fig, ax = plt.subplots(figsize=(6.5, 4.0))

    # --- Plot (thick lines + optional CI bands) ---
    def _plot_one(Ks, mean, low, high, label):
        ax.plot(Ks, mean, linewidth=3.0, label=label)
        if show_ci and all(not np.isnan(x) for x in low) and all(not np.isnan(x) for x in high):
            ax.fill_between(Ks, low, high, alpha=0.18)

    _plot_one(Ks_c, mean_c, low_c, high_c, label="EDVW Clique")
    _plot_one(Ks_h, mean_h, low_h, high_h, label="Hyperwalk")

    ax.axhline(0.0, linewidth=1.0, linestyle='--', alpha=0.6)
    ax.set_xlabel("K (walk length / step index)")
    ax.set_ylabel("Average score gap: s_K(true) − s_K(pred)")
    ax.set_title("Evolution of average score gap over K")
    ax.grid(True, alpha=0.3)
    ax.legend()
    return {
        'clique': {'K': Ks_c, 'mean_gap': mean_c, 'ci_low': low_c, 'ci_high': high_c, 'n': n_c},
        'hyper':  {'K': Ks_h, 'mean_gap': mean_h, 'ci_low': low_h, 'ci_high': high_h, 'n': n_h},
    }

import math
import numpy as np
from typing import Dict, List, Tuple, Union, Any, Optional

TrialsLike = Union[List[dict], Dict[Any, List[dict]]]

from itertools import combinations
from typing import Iterable, Any, Dict, List, Optional, Tuple, Sequence, Union
import math
import numpy as np

def plot_space_from_em_with_guess_perK(
    Em: Iterable[Any],
    guess: Iterable[Any],
    Vpool: Iterable[Any],
    S_steps: Union[List[np.ndarray], np.ndarray],  # use S_steps[K-1]
    node_map,
    *,
    method_score: str = "js_generalized",
    K_values: Optional[Sequence[int]] = None,      # defaults to 1..len(S_steps)
    gap_mode: str = "abs",                         # {"abs","relative"}
    eps: float = 1e-12,
    max_candidates: int = 50_000,                  # how many "other" hyperedges to map
    sample_if_exceeds: bool = True,                # sample if comb(n,m) > cap
    rng_seed: Optional[int] = 123,
    title_prefix: str = "Score space (per K)",
    annotate_points: bool = True                   # annotate TRUE / GUESS
) -> Dict[int, Dict[str, float]]:
    """
    For each K in K_values, make ONE plot:
        x-axis: score_K(U)       using S_steps[K-1]
        y-axis: gap_K(U) to TRUE (abs or relative)

    Highlights:
      - TRUE edge  (star)
      - GUESSED    (square)
      - Many OTHER candidates (dots), same size as Em.

    Returns a dict[K] -> {"true_score": ..., "true_gap": ..., "guess_score": ..., "guess_gap": ...}
    """

    # ---- normalize inputs ----
    Em = tuple(Em)
    guess = tuple(guess)
    if len(Em) == 0:
        raise ValueError("Em must be non-empty.")
    if len(guess) != len(Em):
        raise ValueError(f"guess must have same size as Em (|Em|={len(Em)}).")
    m = len(Em)

    # S_steps -> list
    if isinstance(S_steps, np.ndarray):
        S_list = [S_steps[k] for k in range(S_steps.shape[0])]
    else:
        S_list = list(S_steps)
    if len(S_list) == 0:
        raise ValueError("S_steps is empty.")

    # K range
    max_K_available = len(S_list)
    if K_values is None:
        K_values = list(range(1, max_K_available + 1))
    else:
        K_values = list(K_values)
        if any(k < 1 or k > max_K_available for k in K_values):
            raise ValueError(f"K_values must be in 1..{max_K_available} (got {K_values}).")

    # Ensure Em & guess in Vpool
    V_all = list(dict.fromkeys(list(Vpool)))
    for v in Em + guess:
        if v not in V_all:
            V_all.append(v)

    # Candidate set (same size as Em), sample once then reuse across K
    n_total = math.comb(len(V_all), m)
    rng = np.random.default_rng(rng_seed)
    sampled = False
    if n_total <= max_candidates:
        C_iter = combinations(V_all, m)
        C_list = [tuple(sorted(c)) for c in C_iter]
    else:
        sampled = True
        seen = set()
        C_list = []
        while len(C_list) < max_candidates:
            pick = tuple(sorted(rng.choice(V_all, size=m, replace=False).tolist()))
            if pick not in seen:
                seen.add(pick)
                C_list.append(pick)

    # Drop TRUE and GUESS from "others" (we’ll plot them separately)
    true_sorted = tuple(sorted(Em))
    guess_sorted = tuple(sorted(guess))
    C_list = [c for c in C_list if c != true_sorted and c != guess_sorted]

    # scoring helper for a single K
    def _score_at_K(U_nodes: Iterable[Any], K: int) -> float:
        S = S_list[K - 1]
        res = compute_hyperedge_scores([list(U_nodes)], S, node_map, methods=[method_score])
        return float(np.asarray(res[method_score]).ravel()[0])

    out_marks: Dict[int, Dict[str, float]] = {}

    # ---- loop over K: one figure per K ----
    for K in K_values:
        # scores
        s_true = _score_at_K(true_sorted, K)
        s_guess = _score_at_K(guess_sorted, K)

        xs, ys = [], []
        for c in C_list:
            sc = _score_at_K(c, K)
            if gap_mode == "relative":
                gap = abs(sc - s_true) / (abs(sc) + abs(s_true) + eps)
            else:
                gap = abs(sc - s_true)
            xs.append(sc)
            ys.append(gap)

        # guess gap
        if gap_mode == "relative":
            guess_gap = abs(s_guess - s_true) / (abs(s_guess) + abs(s_true) + eps)
            true_gap = 0.0
        else:
            guess_gap = abs(s_guess - s_true)
            true_gap = 0.0  # |true-true| = 0

        # plot
        plt.figure(figsize=(7, 4.8))
        if xs:
            plt.scatter(np.array(xs), np.array(ys), s=12, label="others")
        plt.scatter([s_true],  [true_gap],  s=90, marker="*", label="true")
        plt.scatter([s_guess], [guess_gap], s=70, marker="s", label="guess")

        if annotate_points:
            plt.annotate("TRUE",  (s_true,  true_gap),  xytext=(5, 5), textcoords="offset points")
            plt.annotate("GUESS", (s_guess, guess_gap), xytext=(5, 5), textcoords="offset points")

        title_suffix = f"K={K}" + (f" (sampled {len(C_list)}/{n_total})" if sampled else "")
        plt.title(f"{title_prefix} — {title_suffix}")
        plt.xlabel(f"score at K={K}")
        ylabel = f"{'relative ' if gap_mode=='relative' else ''}gap to TRUE at K={K}"
        plt.ylabel(ylabel)
        plt.legend()
        plt.tight_layout()
        plt.show()

        out_marks[K] = {
            "true_score": s_true, "true_gap": true_gap,
            "guess_score": s_guess, "guess_gap": guess_gap,
            "n_others": len(C_list), "sampled": float(sampled),
        }

    return out_marks

# --- Small plotting helper (no seaborn, single-plot figures) ---
import matplotlib.pyplot as plt

def plot_score_space_from_em(df_land, title="Score space from Em"):
    """
    Expects the DataFrame returned by map_score_space_from_em(...).
    Produces:
      1) aggregated gap vs candidate rank, with the true edge highlighted;
      2) per-K gap profile for the best candidate (and the true, if present).
    """
    if df_land is None or len(df_land) == 0:
        print("Empty DataFrame.")
        return

    df_sorted = df_land.sort_values("gap_agg", ascending=True, ignore_index=True)
    ranks = np.arange(1, len(df_sorted) + 1)
    gaps = df_sorted["gap_agg"].to_numpy()

    # 1) rank curve
    plt.figure(figsize=(7, 4))
    plt.plot(ranks, gaps, linewidth=2)
    if "is_true" in df_sorted.columns and df_sorted["is_true"].any():
        idx_true = df_sorted.index[df_sorted["is_true"]].tolist()[0]
        true_rank = int(np.where(df_sorted.index.values == idx_true)[0][0]) + 1
        true_gap = float(df_sorted.loc[idx_true, "gap_agg"])
        plt.scatter([true_rank], [true_gap], s=70, label="true edge")
        plt.legend()
        plt.title(f"{title}: gap vs rank (true rank = {true_rank})")
    else:
        plt.title(f"{title}: gap vs rank")
    plt.xlabel("Candidate rank (by smallest aggregated gap)")
    plt.ylabel("Aggregated gap")
    plt.tight_layout()
    plt.show()

    # 2) per-K profile for best candidate (+ true if present)
    try:
        K_len = len(df_sorted.loc[0, "gap_abs_per_K"])
        Ks = np.arange(1, K_len + 1)
        best_gapK = np.array(df_sorted.loc[0, "gap_abs_per_K"], float)

        plt.figure(figsize=(7, 4))
        plt.plot(Ks, best_gapK, linewidth=2, marker="s", label="best candidate")
        if "is_true" in df_land.columns and df_land["is_true"].any():
            true_row = df_land[df_land["is_true"]].iloc[0]
            true_gapK = np.array(true_row["gap_abs_per_K"], float)
            plt.plot(Ks, true_gapK, linewidth=2, marker="o", label="true edge")
        plt.xlabel("K")
        plt.ylabel("|score_pred(K) - score_true(K)|")
        plt.title(f"{title}: per-K gap")
        plt.legend()
        plt.tight_layout()
        plt.show()
    except Exception:
        pass



def plot_evolution_comparison(summary: Dict[str, Any],
                              title: Optional[str] = None,
                              ax=None,
                              linewidth: float = 3.0,
                              y_label: Optional[str] = None,
                              close: bool = False):
    import matplotlib.pyplot as plt

    created_fig = False
    if ax is None:
        fig, ax = plt.subplots(figsize=(7, 4.5))
        created_fig = True
    else:
        fig = ax.figure

    x = summary['x_passes']

    # Clique
    m, lo, hi = summary['clique']['mean'], summary['clique']['ci_low'], summary['clique']['ci_high']
    ax.plot(x, m, label="Clique", lw=linewidth)
    ax.fill_between(x, lo, hi, alpha=0.15)

    # Hyper
    m, lo, hi = summary['hyper']['mean'], summary['hyper']['ci_low'], summary['hyper']['ci_high']
    ax.plot(x, m, label="Hyper", lw=linewidth)
    ax.fill_between(x, lo, hi, alpha=0.15)

    ax.set_xlabel("Refinement pass")
    if y_label is None:
        is_gap = bool(title and ("gap" in title.lower()))
        y_label = "Gap (true − best)" if is_gap else "Score"
    ax.set_ylabel(y_label)
    if title:
        ax.set_title(title)
    ax.legend()
    ax.grid(True, alpha=0.3)

    if close and created_fig:
        plt.close(fig)

    return fig, ax

def compute_avg_gap_true_pred_over_k(
    trials_out,
    S_steps,
    node_map,
    method: str = "js_generalized",
):
    """
    Compute mean/std of the score GAP per step k:
        gap_k = score_k(true_edge) - score_k(predicted_edge)
    across all trials in `trials_out`.

    Also returns:
        ratio_mean, ratio_std, n_trials
    where per-trial ratio = (#correct guessed) / (#target_missing),
    using 0.0 if #target_missing == 0.

    Returns
    -------
    ks, avg, std, ratio_mean, ratio_std, n_trials
    """
    # -- normalize to a flat list of trial dicts
    def _as_trials_list(val):
        if isinstance(val, list):
            return val
        if isinstance(val, dict):
            L = []
            for v in val.values():
                if isinstance(v, list):
                    L.extend(v)
                elif isinstance(v, tuple) and len(v) >= 1 and isinstance(v[0], list):
                    L.extend(v[0])
            return L
        if isinstance(val, tuple) and len(val) >= 1 and isinstance(val[0], list):
            return val[0]
        return []

    trials = _as_trials_list(trials_out)

    true_edges = []
    pred_edges = []
    ratios = []  # per-trial correctness ratios

    for tr in trials:
        if not isinstance(tr, dict):
            continue

        # predicted edge
        if tr.get('completed'):
            pred = list(tr['completed'])
        else:
            P0 = tr.get('preserved', ())
            if tr.get('guessed'):
                pred = list(P0) + list(tr['guessed'])
            elif tr.get('correct'):
                pred = list(P0) + list(tr['correct'])
            else:
                pred = None

        # true edge = preserved ∪ target_missing
        P = set(tr.get('preserved', ()))
        T = set(tr.get('target_missing', ()))
        true_e = list(P | T) if (P or T) else None

        # ratio = |correct| / |target_missing|
        corr = tr.get('correct', ())
        theo = T
        if isinstance(corr, (list, tuple, set)):
            corr_len = len(corr)
        else:
            corr_len = 0
        theo_len = len(theo) if isinstance(theo, (set, list, tuple)) else 0
        ratio_i = (corr_len / theo_len) if theo_len > 0 else 0.0
        ratios.append(ratio_i)

        if pred and true_e:
            pred_edges.append(pred)
            true_edges.append(true_e)

    if len(pred_edges) == 0:
        raise ValueError("No usable (true, predicted) hyperedge pairs found in trials_out.")

    # normalize S_steps to list
    if isinstance(S_steps, np.ndarray):
        K = S_steps.shape[0]
        S_list = [S_steps[k] for k in range(K)]
    else:
        S_list = list(S for S in S_steps)
        K = len(S_list)

    ks  = np.arange(1, K + 1)
    avg = np.zeros(K, dtype=float)
    std = np.zeros(K, dtype=float)

    # per-k scoring
    for k in range(K):
        S_k = S_list[k]
        pos = compute_hyperedge_scores(true_edges, S_k, node_map, methods=[method])[method]
        neg = compute_hyperedge_scores(pred_edges, S_k, node_map, methods=[method])[method]
        vals = np.asarray(pos, float).ravel() - np.asarray(neg, float).ravel()
        avg[k] = np.nanmean(vals)
        std[k] = np.nanstd(vals)

    ratios_arr = np.asarray(ratios, dtype=float)
    ratio_mean = float(np.nanmean(ratios_arr)) if ratios_arr.size else 0.0
    ratio_std  = float(np.nanstd(ratios_arr, ddof=1)) if ratios_arr.size > 1 else 0.0
    n_trials   = int(ratios_arr.size)

    return ks, avg, std, ratio_mean, ratio_std, n_trials


def plot_avg_found_edge_score(
    trials_out,
    S_steps,
    node_map,
    method: str = "js_generalized",
    with_std: bool = True,
    title: str = None,
    savepath: str = None,
    ax=None,
    # optional second series (e.g., clique)
    trials_out_b=None,
    S_steps_b=None,
    label_a: str = "EDVW Hyperwalk",
    label_b: str = "EDVW Clique",
):
    """
    Plot mean ± std of the **score gap** (true − predicted) vs step k.
    If `trials_out_b` & `S_steps_b` are given, plot both series.

    This function is backward-compatible with the older 3-tuple return,
    but also supports the extended 6-tuple from compute_avg_gap_true_pred_over_k.
    """

    resA = compute_avg_gap_true_pred_over_k(trials_out, S_steps, node_map, method=method)
    # Unpack robustly (3-tuple old vs 6-tuple new)
    if len(resA) == 3:
        ks, avg_A, std_A = resA
        ratio_mean_A = ratio_std_A = nA = None
    else:
        ks, avg_A, std_A, ratio_mean_A, ratio_std_A, nA = resA

    new_fig = False
    if ax is None:
        fig, ax = plt.subplots(figsize=(6.0, 4.0))
        new_fig = True

    labelA_full = label_a if ratio_mean_A is None else f"{label_a} (ratio={ratio_mean_A:.3f}±{(ratio_std_A or 0):.3f}, n={nA})"
    ax.plot(ks, avg_A, linewidth=2, label=labelA_full)
    if with_std:
        ax.fill_between(ks, avg_A - std_A, avg_A + std_A, alpha=0.2)

    # Optional Series B
    avg_B = std_B = None
    if (trials_out_b is not None) and (S_steps_b is not None):
        resB = compute_avg_gap_true_pred_over_k(trials_out_b, S_steps_b, node_map, method=method)
        if len(resB) == 3:
            ks_B, avg_B, std_B = resB
            ratio_mean_B = ratio_std_B = nB = None
        else:
            ks_B, avg_B, std_B, ratio_mean_B, ratio_std_B, nB = resB
        if not np.array_equal(ks, ks_B):
            raise ValueError("Both series must have the same number of steps K.")
        labelB_full = label_b if ratio_mean_B is None else f"{label_b} (ratio={ratio_mean_B:.3f}±{(ratio_std_B or 0):.3f}, n={nB})"
        ax.plot(ks, avg_B, linewidth=2, label=labelB_full)
        if with_std:
            ax.fill_between(ks, avg_B - std_B, avg_B + std_B, alpha=0.2)

    ax.axhline(0.0, ls="--", lw=1, alpha=0.6)
    ax.set_xlabel("k (steps)")
    ax.set_ylabel(f"Average GAP (true − predicted) score ({method})")
    ax.set_xticks(ks)
    if title:
        ax.set_title(title)
    ax.grid(True, alpha=0.25)
    ax.legend(frameon=False)

    if savepath:
        plt.savefig(savepath, bbox_inches="tight", dpi=150)
    if new_fig:
        plt.show()

    if avg_B is None:
        return ks, avg_A, std_A, ax
    else:
        return ks, avg_A, std_A, avg_B, std_B, ax
    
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
# If you already defined this earlier, you can skip redefining it.
def tidy_rw_results_from_lists(
    clique_list: List[Dict[str, Any]],
    hyperwalk_list: List[Dict[str, Any]],
    types: Tuple[str, str] = ("clique", "hyperwalk"),
) -> pd.DataFrame:
    base_fields = {
        "correct", "theoretical_max", "ratio", "ratio_mean",
        "ratio_moe", "confidence_level", "n_trials"
    }
    crowded_extra_fields = {
        "avg_alternatives_sampled_K", "sum_alternatives_sampled_K",
        "avg_alt_nooverlap_K", "sum_alt_nooverlap_K",
        "avg_alt_overlap_K", "sum_alt_overlap_K",
        "n_crowded_sampled_K"
    }

    def _flatten_ci(ci_val):
        if isinstance(ci_val, (list, tuple)) and len(ci_val) == 2:
            return ci_val[0], ci_val[1]
        return None, None

    def _extract_k_and_block(item: Dict[str, Any], idx: int):
        int_keys = [k for k in item.keys() if isinstance(k, int)]
        if len(item) == 1 and len(int_keys) == 1:
            k = int_keys[0]
            return k, item[k]
        if "K" in item and isinstance(item["K"], int) and ("overall" in item or "by_seen" in item):
            k = item["K"]
            block = {kk: vv for kk, vv in item.items() if kk != "K"}
            return k, block
        if "overall" in item or "by_seen" in item:
            return idx, item
        return idx, item

    def _rows_from_list(items: List[Dict[str, Any]], method_name: str):
        rows = []
        for idx, item in enumerate(items):
            K, block = _extract_k_and_block(item, idx)

            overall = block.get("overall", {})
            ci_low, ci_high = _flatten_ci(overall.get("ratio_ci"))
            row_overall = {
                "method": method_name, "K": K,
                "level": "overall", "bucket": "overall",
                "ratio_ci_low": ci_low, "ratio_ci_high": ci_high,
            }
            for f in base_fields:
                row_overall[f] = overall.get(f)
            rows.append(row_overall)

            by_seen = block.get("by_seen", {})
            for bucket_name, stats in by_seen.items():
                ci_low, ci_high = _flatten_ci(stats.get("ratio_ci"))
                row_bucket = {
                    "method": method_name, "K": K,
                    "level": "by_seen", "bucket": bucket_name,
                    "ratio_ci_low": ci_low, "ratio_ci_high": ci_high,
                }
                for f in base_fields:
                    row_bucket[f] = stats.get(f)
                for f in crowded_extra_fields:
                    row_bucket[f] = stats.get(f)
                rows.append(row_bucket)
        return rows

    rows = []
    rows.extend(_rows_from_list(clique_list, types[0]))
    rows.extend(_rows_from_list(hyperwalk_list, types[1]))
    df = pd.DataFrame(rows)

    col_order = [
        "method", "K", "level", "bucket",
        "correct", "theoretical_max", "ratio", "ratio_mean",
        "ratio_moe", "ratio_ci_low", "ratio_ci_high",
        "confidence_level", "n_trials",
        "avg_alternatives_sampled_K", "sum_alternatives_sampled_K",
        "avg_alt_nooverlap_K", "sum_alt_nooverlap_K",
        "avg_alt_overlap_K", "sum_alt_overlap_K",
        "n_crowded_sampled_K",
    ]
    remaining = [c for c in df.columns if c not in col_order]
    df = df[[c for c in col_order if c in df.columns] + remaining]
    if "K" in df.columns:
        df["K"] = pd.to_numeric(df["K"], errors="coerce")
    return df.sort_values(["method", "K", "level", "bucket"]).reset_index(drop=True)


def compare_novel_ratio_ci(
    clique_list: List[Dict[str, Any]],
    hyperwalk_list: List[Dict[str, Any]],
    round_to: int = 4,
) -> pd.DataFrame:
    """
    Returns a per-K table comparing ratio_mean and ratio_ci for the 'novel' bucket
    between clique and hyperwalk. Flags CI overlap and strict winners (non-overlapping CIs).
    """
    df = tidy_rw_results_from_lists(clique_list, hyperwalk_list)

    nov = df[(df["level"] == "by_seen") & (df["bucket"] == "novel")].copy()
    # Ensure numeric
    for c in ["ratio_mean", "ratio_ci_low", "ratio_ci_high"]:
        nov[c] = pd.to_numeric(nov[c], errors="coerce")

    wide = nov.pivot(index="K", columns="method", values=["ratio_mean","ratio_ci_low","ratio_ci_high"])
    # Flatten columns like "ratio_mean_clique"
    wide.columns = [f"{a}_{b}" for a, b in wide.columns]
    wide = wide.reset_index()

    # Compute overlap and winners
    c_low  = wide.get("ratio_ci_low_clique")
    c_high = wide.get("ratio_ci_high_clique")
    h_low  = wide.get("ratio_ci_low_hyperwalk")
    h_high = wide.get("ratio_ci_high_hyperwalk")

    # CI overlap if intervals intersect
    ci_overlap = (c_low <= h_high) & (h_low <= c_high)

    # Strict non-overlap margins (signed): >0 means the method on the left is strictly higher
    gap_clique_over_hyper = c_low - h_high
    gap_hyper_over_clique = h_low - c_high

    strict_winner = np.where(
        gap_clique_over_hyper > 0, "clique",
        np.where(gap_hyper_over_clique > 0, "hyperwalk", "none")
    )

    winner_by_mean = np.where(
        wide["ratio_mean_clique"] > wide["ratio_mean_hyperwalk"], "clique",
        np.where(wide["ratio_mean_clique"] < wide["ratio_mean_hyperwalk"], "hyperwalk", "tie")
    )

    out = pd.DataFrame({
        "K": wide["K"],
        "clique_ratio_mean": wide["ratio_mean_clique"],
        "clique_ci_low":     c_low,
        "clique_ci_high":    c_high,
        "hyper_ratio_mean":  wide["ratio_mean_hyperwalk"],
        "hyper_ci_low":      h_low,
        "hyper_ci_high":     h_high,
        "ci_overlap":        ci_overlap.astype("boolean"),
        # Positive => first method strictly better at 95% (assuming your CIs are 95%)
        "clique_over_hyper_nonoverlap_gap": gap_clique_over_hyper,
        "hyper_over_clique_nonoverlap_gap": gap_hyper_over_clique,
        "strict_winner":     strict_winner,
        "winner_by_mean":    winner_by_mean,
    }).sort_values("K").reset_index(drop=True)

    if round_to is not None:
        float_cols = out.select_dtypes(include="number").columns
        out[float_cols] = out[float_cols].round(round_to)

    return out


def tidy_rw_results_from_lists(
    clique_list: List[Dict[str, Any]],
    hyperwalk_list: List[Dict[str, Any]],
    types: Tuple[str, str] = ("clique", "hyperwalk"),
) -> pd.DataFrame:
    base_fields = {
        "correct", "theoretical_max", "ratio", "ratio_mean",
        "ratio_moe", "confidence_level", "n_trials"
    }
    crowded_extra_fields = {
        "avg_alternatives_sampled_K", "sum_alternatives_sampled_K",
        "avg_alt_nooverlap_K", "sum_alt_nooverlap_K",
        "avg_alt_overlap_K", "sum_alt_overlap_K",
        "n_crowded_sampled_K"
    }

    def _flatten_ci(ci_val):
        if isinstance(ci_val, (list, tuple)) and len(ci_val) == 2:
            return ci_val[0], ci_val[1]
        return None, None

    def _extract_k_and_block(item: Dict[str, Any], idx: int):
        int_keys = [k for k in item.keys() if isinstance(k, int)]
        if len(item) == 1 and len(int_keys) == 1:
            k = int_keys[0]
            return k, item[k]
        if "K" in item and isinstance(item["K"], int) and ("overall" in item or "by_seen" in item):
            k = item["K"]
            block = {kk: vv for kk, vv in item.items() if kk != "K"}
            return k, block
        if "overall" in item or "by_seen" in item:
            return idx, item
        return idx, item

    def _rows_from_list(items: List[Dict[str, Any]], method_name: str):
        rows = []
        for idx, item in enumerate(items):
            K, block = _extract_k_and_block(item, idx)

            overall = block.get("overall", {})
            ci_low, ci_high = _flatten_ci(overall.get("ratio_ci"))
            row_overall = {
                "method": method_name, "K": K,
                "level": "overall", "bucket": "overall",
                "ratio_ci_low": ci_low, "ratio_ci_high": ci_high,
            }
            for f in base_fields:
                row_overall[f] = overall.get(f)
            rows.append(row_overall)

            by_seen = block.get("by_seen", {})
            for bucket_name, stats in by_seen.items():
                ci_low, ci_high = _flatten_ci(stats.get("ratio_ci"))
                row_bucket = {
                    "method": method_name, "K": K,
                    "level": "by_seen", "bucket": bucket_name,
                    "ratio_ci_low": ci_low, "ratio_ci_high": ci_high,
                }
                for f in base_fields:
                    row_bucket[f] = stats.get(f)
                for f in crowded_extra_fields:
                    row_bucket[f] = stats.get(f)
                rows.append(row_bucket)
        return rows

    rows = []
    rows.extend(_rows_from_list(clique_list, types[0]))
    rows.extend(_rows_from_list(hyperwalk_list, types[1]))
    df = pd.DataFrame(rows)

    col_order = [
        "method", "K", "level", "bucket",
        "correct", "theoretical_max", "ratio", "ratio_mean",
        "ratio_moe", "ratio_ci_low", "ratio_ci_high",
        "confidence_level", "n_trials",
        "avg_alternatives_sampled_K", "sum_alternatives_sampled_K",
        "avg_alt_nooverlap_K", "sum_alt_nooverlap_K",
        "avg_alt_overlap_K", "sum_alt_overlap_K",
        "n_crowded_sampled_K",
    ]
    remaining = [c for c in df.columns if c not in col_order]
    df = df[[c for c in col_order if c in df.columns] + remaining]
    if "K" in df.columns:
        df["K"] = pd.to_numeric(df["K"], errors="coerce")
    return df.sort_values(["method", "K", "level", "bucket"]).reset_index(drop=True)


def plot_ci_upper_novel(
    clique_list: List[Dict[str, Any]],
    hyperwalk_list: List[Dict[str, Any]],
    title: str = "Upper 95% CI (ratio) vs K – Novel hyperedges",
    marker: str = "o",
    linewidth: float = 2.0,
    markersize: float = 5.0,
):
    """
    Plots ratio_ci_high over K for the 'novel' bucket, for both clique and hyperwalk.
    Uses matplotlib (no seaborn) and avoids specifying colors explicitly.
    """
    df = tidy_rw_results_from_lists(clique_list, hyperwalk_list)

    nov = df[(df["level"] == "by_seen") & (df["bucket"] == "novel")].copy()
    nov["ratio_ci_high"] = pd.to_numeric(nov["ratio_ci_high"], errors="coerce")
    nov = nov.dropna(subset=["K", "ratio_ci_high"])

    # Split per method and sort by K
    c = nov[nov["method"] == "clique"].sort_values("K")
    h = nov[nov["method"] == "hyperwalk"].sort_values("K")

    plt.figure(figsize=(8, 5))
    plt.plot(c["K"], c["ratio_ci_high"], marker=marker, linewidth=linewidth, markersize=markersize, label="clique")
    plt.plot(h["K"], h["ratio_ci_high"], marker=marker, linewidth=linewidth, markersize=markersize, label="hyperwalk")

    plt.xlabel("Random walk length K")
    plt.ylabel("Upper CI bound of ratio (ratio_ci_high)")
    plt.title(title)
    plt.legend()
    plt.grid(True, linestyle="--", alpha=0.4)

    # Make K ticks integers if possible
    try:
        k_min, k_max = int(np.nanmin(nov["K"])), int(np.nanmax(nov["K"]))
        if k_max - k_min <= 25:  # avoid too many ticks
            plt.xticks(range(k_min, k_max + 1))
    except Exception:
        pass

    plt.tight_layout()
    plt.show()
    return {"data_clique": c[["K", "ratio_ci_high"]].reset_index(drop=True),
            "data_hyperwalk": h[["K", "ratio_ci_high"]].reset_index(drop=True)}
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



def run_hyperedge_prediction(H, edge_role_mapping, cfg,
                                                        k_range=20, k_step=2,
                                                        num_trials=1,
                                                        ratio_split=0.1,
                                                        size_bins=[(2, 2), (3, 5), (6, 9), (10, float('inf'))], seeds=List):
    import matplotlib.pyplot as plt
    import numpy as np
    from collections import defaultdict
    from concurrent.futures import ProcessPoolExecutor, as_completed

    ### Generate Eo and Em splits for each trial ###
    splits = generate_connected_Em_Eo_split_from_H_old(H, num_trials=num_trials, ratio=ratio_split,seeds=seeds,cfg=cfg)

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
    alpha: float = 0.05,    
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

    On top of totals, also computes per-category mean of per-trial ratios
    (correct/theomax) and its t-based margin of error.
    """
    import numpy as np

    # -- helper: t critical value with SciPy if available, else normal fallback
    def t_crit(df: int, alpha: float) -> float:
        try:
            from scipy.stats import t as student_t
            return float(student_t.ppf(1 - alpha / 2.0, df))
        except Exception:
            # Normal fallback if SciPy isn't available
            try:
                from statistics import NormalDist
                return float(NormalDist().inv_cdf(1 - alpha / 2.0))
            except Exception:
                # very rough fallback
                import math
                return 1.96 if alpha == 0.05 else math.sqrt(2)  # not ideal, but safe fallback

    # Normalize Eo into convenient structures
    Eo_sets = [set(e) for e in Eo]

    # Global accumulators
    overall_correct = 0
    overall_theomax = 0
    overall_trials  = 0
    overall_ratios  = []  # per-trial ratios for CI

    # Buckets + per-trial ratio lists
    buckets = {
        'novel':        {'correct': 0, 'theomax': 0, 'n': 0, 'ratios': []},
        'seen':         {'correct': 0, 'theomax': 0, 'n': 0, 'ratios': []},
        'seen_unique':  {'correct': 0, 'theomax': 0, 'n': 0, 'ratios': []},
        'seen_crowded': {
            'correct': 0, 'theomax': 0, 'n': 0, 'ratios': [],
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
            ratio_i = (corr / theo) if theo else 0.0  # per-trial ratio

            # Update overall tallies
            overall_correct += corr
            overall_theomax += theo
            overall_trials  += 1
            overall_ratios.append(ratio_i)

            # Seen vs novel — by (P ∪ C) ⊆ eo
            is_seen = any(combined.issubset(eo) for eo in Eo_sets)

            if is_seen:
                # Always contribute to 'seen'
                buckets['seen']['correct'] += corr
                buckets['seen']['theomax'] += theo
                buckets['seen']['n']       += 1
                buckets['seen']['ratios'].append(ratio_i)

                # If k == 0, there can be no alternatives beyond itself
                if k == 0:
                    buckets['seen_unique']['correct'] += corr
                    buckets['seen_unique']['theomax'] += theo
                    buckets['seen_unique']['n']       += 1
                    buckets['seen_unique']['ratios'].append(ratio_i)
                    continue

                # EXISTING alternatives in Eo:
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
                    sc['ratios'].append(ratio_i)

                    sc['alt_sum_sampled_K']   += alt_total_K
                    sc['alt_sum_nooverlap_K'] += alt_nooverlap_K
                    sc['alt_sum_overlap_K']   += alt_overlap_K
                    sc['n_crowded_sampled_K'] += 1
                else:
                    su = buckets['seen_unique']
                    su['correct']   += corr
                    su['theomax']   += theo
                    su['n']         += 1
                    su['ratios'].append(ratio_i)
            else:
                nv = buckets['novel']
                nv['correct'] += corr
                nv['theomax'] += theo
                nv['n']       += 1
                nv['ratios'].append(ratio_i)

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
    # Packing with CI
    # --------------------------
    def summarize_ratios(ratios_list):
        n = len(ratios_list)
        if n == 0:
            return 0.0, 0.0, (0.0, 0.0)
        mean = float(np.mean(ratios_list))
        if n >= 2:
            s = float(np.std(ratios_list, ddof=1))
            moe = t_crit(n - 1, alpha) * s / np.sqrt(n)
        else:
            s = 0.0
            moe = 0.0
        # clamp CI to [0,1] since ratios are in [0,1]
        low = max(0.0, mean - moe)
        high = min(1.0, mean + moe)
        return mean, moe, (low, high)

    def pack(correct, theo, n, ratios_list=None, extra=None):
        agg_ratio = (correct / theo) if theo else 0.0
        mean_ratio, moe, ci = summarize_ratios(ratios_list or [])
        out = {
            'correct': int(correct),
            'theoretical_max': int(theo),
            # aggregated ratio from totals (legacy)
            'ratio': agg_ratio,
            # requested stats from per-trial ratios
            'ratio_mean': mean_ratio,
            'ratio_moe': moe,
            'ratio_ci': ci,  # (lower, upper)
            'confidence_level': 1.0 - alpha,
            'n_trials': int(n),
        }
        if extra:
            out.update(extra)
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
        'overall': pack(overall_correct, overall_theomax, overall_trials, ratios_list=overall_ratios),
        'by_seen': {
            'novel': pack(
                buckets['novel']['correct'], buckets['novel']['theomax'], buckets['novel']['n'],
                ratios_list=buckets['novel']['ratios']
            ),
            'seen':  pack(
                buckets['seen']['correct'],  buckets['seen']['theomax'],  buckets['seen']['n'],
                ratios_list=buckets['seen']['ratios']
            ),
            'seen_unique':  pack(
                buckets['seen_unique']['correct'], buckets['seen_unique']['theomax'], buckets['seen_unique']['n'],
                ratios_list=buckets['seen_unique']['ratios']
            ),
            'seen_crowded': pack(
                sc['correct'], sc['theomax'], sc['n'], ratios_list=sc['ratios'], extra=crowded_extra
            ),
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


def guess_neighbors_retention_all_trials_TopN(
    Em,
    S_steps,                 # (K, n, n) score/transition tensors; S_steps[0] ~ P
    Vpool,
    node_map,               # node_id -> matrix index (0..n-1) OR callable
    trial,

    # ---- split of preserved vs missing ----
    alpha: float = 0.5,

    # ---- horizon & weights ----
    L: int = 5,             # horizon for retention & score-mix (>=1)
    weight_mode: str = "exp",       # {"linear","poly","exp","custom"}
    weight_param: float = 1.2,      # exp: base>1; poly: p>=1
    time_weights: Optional['np.ndarray'] = None, # if custom: length L
    normalize_weights: bool = True,

    # ---- J(U) = λ F_w + (1-λ) G_w ----
    method_score: str = "js_generalized",
    lambda_retention: float = 0.5,
    score_agg: str = "weighted_mean",      # {"weighted_mean","uniform_mean","min"}

    # ---- make F_w long-walk only (ignore local) ----
    retention_k_min: int = 1,              # steps t < k_min get zero weight in F_w
    retention_k_max: Optional[int] = None, # optional cap; None => no upper mask
    retention_normalize_after_mask: bool = True,

    # ---- pure random Top-N with light refinement ----
    topN: int = 10,                 # how many final proposals to return
    n_init: int = 300,              # initial random candidates to sample
    n_passes: int = 3,              # refinement passes
    neighbors_per_pass: int = 200,  # total 1-swap neighbors evaluated per pass
    expand_factor: int = 3,         # generate neighbors around top (expand_factor*topN)
    per_leader_swaps: int = 8,      # cap #neighbors per leader per pass

    # ---- misc ----
    seed: int = 42,
    report_trace: bool = True,
    dedupe_by: str = "set"          # {"set","ordered"}; set=order-invariant dedupe
) -> Tuple[List[Dict[str, Any]], int]:
    """
    Random-sampling Top-N (no greedy):
    ----------------------------------
    For each trial:
      1) Randomly sample `n_init` unique candidate guesses g (size = #missing).
      2) Rank by J(U) = λ F_w(U) + (1-λ) G_w(U), keep the top `topN`.
      3) For each of `n_passes`:
           - Take the current top `expand_factor * topN` leaders,
           - Generate up to `neighbors_per_pass` 1-swap neighbors (cap `per_leader_swaps` per leader),
           - Score by J, merge & re-rank, keep the top `expand_factor * topN`.
      4) Output the final Top-N by J.

    Notes:
      - Now supports L=1. If masking would null all retention weights, we fall back
        to a single effective step so F_w remains defined.
      - For L=1 with weight_mode in {"linear","poly"}, weights auto-fallback to [1.0].
    """
    import numpy as np, math, heapq, random
    import scipy.sparse as sp

    # -------- helpers: mapping ----------
    def _get_indexer(node_map) -> Callable[[Any], int]:
        if callable(node_map):
            return lambda u: int(node_map(u))
        if hasattr(node_map, "get"):
            return lambda u: int(node_map[u])
        return lambda u: int(u)

    node_to_idx = _get_indexer(node_map)

    def _to_indices(nodes: Iterable[Any]) -> List[int]:
        return [node_to_idx(u) for u in nodes]

    # -------- weight builders ----------
    def _make_time_weights(Lh: int) -> 'np.ndarray':
        # custom provided
        if time_weights is not None:
            w = np.asarray(time_weights, dtype=float)
            if w.shape != (Lh,):
                raise ValueError(f"time_weights must have shape ({Lh},)")
            if normalize_weights and w.sum() > 0:
                w = w / w.sum()
            # safety: if it still sums to 0, force a unit mass on the last step
            if w.sum() == 0:
                w = np.zeros(Lh, dtype=float); w[-1] = 1.0
            return w

        t = np.arange(Lh, dtype=float)
        if weight_mode == "linear":
            w = t
            # classic choice zeroes t=0; for Lh==1 this would be all zeros
        elif weight_mode == "poly":
            p = float(weight_param)
            if p < 1:
                raise ValueError("For 'poly', weight_param p must be >= 1.")
            w = t**p
        elif weight_mode == "exp":
            base = float(weight_param)
            if base <= 1.0:
                raise ValueError("For 'exp', weight_param (base) must be > 1.")
            w = np.power(base, t)  # includes t=0 term (=1)
        else:
            raise ValueError("weight_mode must be one of {'linear','poly','exp','custom'}.")

        # For linear/poly we usually set w[0]=0; ensure not all-zero when Lh==1.
        if weight_mode in {"linear","poly"}:
            if Lh >= 1:
                w[0] = 0.0
        # normalize (if nonzero)
        if normalize_weights and w.sum() > 0:
            w = w / w.sum()
        # safety fallback: if still zero vector (e.g., Lh==1 & linear/poly), put all mass on step 0
        if w.sum() == 0:
            w = np.zeros(Lh, dtype=float); w[0] = 1.0
        return w

    def _mask_and_norm_weights(w: 'np.ndarray',
                               k_min: int,
                               k_max: Optional[int],
                               renorm: bool) -> 'np.ndarray':
        Lh = len(w)
        w2 = w.copy()
        k_min_eff = max(0, int(k_min))
        if k_min_eff > 0:
            w2[:k_min_eff] = 0.0
        if k_max is not None:
            k_max_eff = max(0, int(k_max))
            if k_max_eff + 1 < Lh:
                w2[k_max_eff+1:] = 0.0
        # If masking killed everything, pick a single effective step safely.
        if w2.sum() == 0:
            # choose the last available step in [0, Lh-1] respecting k_min
            idx = min(max(k_min_eff, 0), Lh - 1)
            w2[idx] = 1.0
        elif renorm:
            w2 = w2 / w2.sum()
        return w2

    # -------- objectives ----------
    # we’ll use only the first L steps of S_steps for the G_w side
    if isinstance(S_steps, np.ndarray):
        K_all = S_steps.shape[0]
        S_list_all = [S_steps[k] for k in range(K_all)]
    else:
        S_list_all = list(Steps for Steps in S_steps)
        K_all = len(S_list_all)

    if L < 1:
        raise ValueError("L must be >= 1.")
    L_eff = min(L, K_all)

    w_time_score = _make_time_weights(L_eff)           # for G_w
    w_time_ret_base = _make_time_weights(L)            # base for F_w
    w_time_ret = _mask_and_norm_weights(
        w_time_ret_base, retention_k_min, retention_k_max, retention_normalize_after_mask
    )

    def _ensure_csr_rowstochastic(P_dense: 'np.ndarray') -> sp.csr_matrix:
        P = sp.csr_matrix(P_dense, dtype=np.float64)
        rs = np.asarray(P.sum(axis=1)).ravel()
        safe = rs > 0
        Dinv = sp.diags(1.0 / np.where(safe, rs, 1.0))
        return (Dinv @ P).tocsr()

    # first step used as base RW matrix for retention
    P_rw = _ensure_csr_rowstochastic(np.asarray(S_list_all[0], dtype=np.float64))

    def _retention_score_weighted(P: sp.csr_matrix, U_nodes: Iterable[Any],
                                  S_nodes: Iterable[Any], Lh: int, w: 'np.ndarray') -> float:
        """Mass retained inside U across steps with start on S∩U (uniform)."""
        U_list_nodes = list(U_nodes)
        if not U_list_nodes:
            return 0.0
        U_idx = _to_indices(U_list_nodes)
        local_pos = {u: i for i, u in enumerate(U_list_nodes)}
        S_in_local = [local_pos[u] for u in S_nodes if u in local_pos]
        if len(S_in_local) == 0:
            return 0.0

        Q = P[U_idx, :][:, U_idx].tocsr()
        y = np.zeros(len(U_idx), dtype=np.float64)
        y[S_in_local] = 1.0 / len(S_in_local)

        total = 0.0
        # supports Lh==1 (single iteration)
        for t in range(Lh):
            total += w[t] * float(y.sum())
            if t < Lh - 1:
                y = y @ Q
                if y.sum() <= 1e-15:
                    break
        return total

    _score_cache: Dict[frozenset, float] = {}

    def _G_w_for_set(U_nodes: Iterable[Any]) -> float:
        """Aggregate hyperedge score across steps with chosen aggregator."""
        key = frozenset(U_nodes)
        if key in _score_cache:
            return _score_cache[key]

        edge_list = [list(U_nodes)]
        if score_agg == "uniform_mean":
            vals = []
            for k in range(L_eff):
                res = compute_hyperedge_scores(edge_list, S_list_all[k], node_map, methods=[method_score])
                vals.append(float(np.asarray(res[method_score], float).ravel()[0]))
            out = float(np.mean(vals)) if vals else 0.0

        elif score_agg == "min":
            mn = math.inf
            for k in range(L_eff):
                res = compute_hyperedge_scores(edge_list, S_list_all[k], node_map, methods=[method_score])
                v = float(np.asarray(res[method_score], float).ravel()[0])
                if v < mn:
                    mn = v
            out = 0.0 if mn is math.inf else float(mn)

        else:  # weighted_mean (default)
            s = 0.0
            wsum = 0.0
            for k in range(L_eff):
                res = compute_hyperedge_scores(edge_list, S_list_all[k], node_map, methods=[method_score])
                v = float(np.asarray(res[method_score], float).ravel()[0])
                s += w_time_score[k] * v
                wsum += w_time_score[k]
            out = float(s if wsum > 0 else 0.0)  # (wsum==0 should never happen due to guards)

        _score_cache[key] = out
        return out

    def _J_for_set(U_nodes: Iterable[Any], S_nodes: Iterable[Any]) -> Tuple[float, float, float]:
        """Return (J, F_w, G_w) for diagnostics & ranking."""
        f = _retention_score_weighted(P_rw, U_nodes, S_nodes, L, w_time_ret)
        g = _G_w_for_set(U_nodes)
        J = lambda_retention * f + (1.0 - lambda_retention) * g
        return float(J), float(f), float(g)

    # -------- sampling utilities ----------
    def _rand_guess(rng: random.Random, V_cand: List[Any], k: int) -> List[Any]:
        """Sample a k-set uniformly from V_cand."""
        if k <= 0:
            return []
        if k >= len(V_cand):
            return list(V_cand)
        return rng.sample(V_cand, k)

    def _cand_key(preserved_list, g):
        return (
            (frozenset(preserved_list), frozenset(g))
            if dedupe_by == "set" else
            (tuple(preserved_list), tuple(g))
        )

    # -------- inputs & setup ----------
    Em_list = list(Em)
    V_pool  = sorted(set(Vpool))
    m = len(Em_list)
    if m == 0:
        return [], 0

    rng = random.Random(seed)
    np_rng = np.random.default_rng(seed)

    # sanity on node_map
    _ = node_to_idx(Em_list[0])

    num_preserve = max(1, int(alpha * m))
    num_missing  = m - num_preserve
    if num_missing <= 0:
        raise ValueError("alpha too high; nothing left to guess.")

    S_last = S_list_all[-1]  # only for legacy last-K reporting

    trials_out: List[Dict[str, Any]] = []
    seen_global = set()
    num_duplicates_skipped = 0

    for trial_idx in range(trial):
        # split preserved vs missing
        preserved_list = np_rng.choice(Em_list, size=num_preserve, replace=False).tolist()
        target_missing = [x for x in Em_list if x not in preserved_list]
        V_cand = [v for v in V_pool if v not in preserved_list]

        # ---------- 1) initial random pool ----------
        local_cands = {}  # key -> guessed list
        attempts = 0
        max_attempts = max(n_init * 10, 1000)
        while len(local_cands) < n_init and attempts < max_attempts:
            g = _rand_guess(rng, V_cand, num_missing)
            if dedupe_by == "set" and len(set(g)) < len(g):
                attempts += 1
                continue
            kkey = _cand_key(preserved_list, g)
            if kkey not in local_cands:
                local_cands[kkey] = list(g)
            attempts += 1

        # score initial pool
        scored = []
        for g in local_cands.values():
            U = list(preserved_list) + list(g)
            J, Fw, Gw = _J_for_set(U, preserved_list)
            scored.append((g, tuple(U), J, Fw, Gw))
        scored.sort(key=lambda z: z[2], reverse=True)

        # keep leaders to explore
        top_keep = max(topN, expand_factor * topN)
        leaders = scored[:top_keep]

        # ---------- 2) refinement passes: 1-swap neighbors ----------
        for _pass in range(n_passes):
            if not leaders:
                break

            new_added = 0
            # generate neighbors around current leaders
            for (g_lead, _, _, _, _) in leaders:
                if new_added >= neighbors_per_pass:
                    break
                positions = list(range(len(g_lead)))
                rng.shuffle(positions)
                swaps_done = 0

                base_set = set(g_lead)
                swap_pool = [u for u in V_cand if u not in base_set]
                if not swap_pool:
                    continue
                rng.shuffle(swap_pool)

                for pos in positions:
                    if swaps_done >= per_leader_swaps or new_added >= neighbors_per_pass:
                        break
                    for u in swap_pool:
                        g1 = list(g_lead)
                        g1[pos] = u
                        if dedupe_by == "set" and len(set(g1)) < len(g1):
                            continue
                        k1 = _cand_key(preserved_list, g1)
                        if k1 in local_cands:
                            continue
                        local_cands[k1] = list(g1)
                        U1 = list(preserved_list) + list(g1)
                        J1, F1, G1 = _J_for_set(U1, preserved_list)
                        scored.append((g1, tuple(U1), J1, F1, G1))
                        new_added += 1
                        swaps_done += 1
                        if swaps_done >= per_leader_swaps or new_added >= neighbors_per_pass:
                            break

            # re-rank & keep leaders
            scored.sort(key=lambda z: z[2], reverse=True)
            leaders = scored[:top_keep]

        # ---------- 3) finalize Top-N ----------
        final = scored[:max(1, topN)]
        topN_candidates = [
            {'guessed': list(g), 'completed': comp, 'J': float(J), 'F_w': float(Fw), 'G_w': float(Gw)}
            for (g, comp, J, Fw, Gw) in final
        ]
        topN_completed = [comp for (_, comp, _, _, _) in final]
        topN_J = [float(J) for (_, _, J, _, _) in final]

        # top-1 alias for backward compatibility
        g_best, U_best, J_best, F_best, G_best = final[0]

        # legacy last-K score for the top-1 (optional)
        res_last = compute_hyperedge_scores([list(U_best)], S_last, node_map, methods=[method_score])
        score_lastK_best = float(np.asarray(res_last[method_score], float).ravel()[0])

        # correctness vs this trial's truth
        true_missing_set = set(target_missing)
        correct = tuple(x for x in g_best if x in true_missing_set)
        correct_count = len(correct)
        denom = len(true_missing_set) if true_missing_set else 1
        correct_ratio = correct_count / denom

        # global de-dup on top-1 (optional)
        if dedupe_by == "set":
            key_global = (frozenset(preserved_list), frozenset(g_best))
        else:
            key_global = (tuple(preserved_list), tuple(g_best))
        if key_global in seen_global:
            num_duplicates_skipped += 1
            continue
        seen_global.add(key_global)

        out = {
            'trial_number': trial_idx,
            'preserved': tuple(preserved_list),

            # Top-1 alias (best by J among random+neighbors)
            'guessed': list(g_best),
            'completed': tuple(U_best),

            # Scores
            'score_J_best': float(J_best),
            'score_lastK_best': float(score_lastK_best),

            # Truth alignment
            'target_missing': tuple(target_missing),
            'correct':   correct,
            'correct_count': int(correct_count),
            'correct_ratio': float(correct_ratio),

            # Meta for retention
            'retention_k_min': int(retention_k_min),
            'retention_k_max': None if retention_k_max is None else int(retention_k_max),
            'lambda_retention': float(lambda_retention),

            # Full Top-N proposals ranked by J(U)
            'topN_candidates': topN_candidates,
            'topN_completed': topN_completed,
            'topN_J': topN_J,
        }

        if report_trace:
            out['trace'] = [
                {'stage': 'init_pool', 'n_unique': len(local_cands)},
                {'stage': 'refine', 'passes': int(n_passes), 'neighbors_per_pass': int(neighbors_per_pass)},
            ]

        trials_out.append(out)

    return trials_out, num_duplicates_skipped