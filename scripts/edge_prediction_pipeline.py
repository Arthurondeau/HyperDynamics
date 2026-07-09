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
    score_walk_matrix_sparse,
    score_walk_matrix_sparse_old,
    score_walk_matrix_sparse_original,
    score_walk_k_matrix_sparse,
    check_markov_chain_convergence,
    generate_connected_Em_Eo_split_from_H,
    generate_connected_Em_Eo_split_from_H_old,
    random_walk_P_from_hyperedges,
    compute_projected_transition_matrix,
    compute_weighted_adjacency_simple,
    compute_pairwise_transition_matrix,
    compare_matrices,
    compare_rows,
    compute_hyperedge_lrw_scores,
    compute_hyperedge_lrw_scores_geom,
    compute_hyperedge_lrw_scores_sum_norm,
    compute_gh_transition_matrix,
    compute_clique_P,
    
)
from src.utils.MC_utils import (
    compute_stationary_distribution,
)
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

def compute_precision_at_L(scores_em_classic, scores_ef_classic, L=100):
    """
    Computes precision@L: the fraction of correctly ranked Em edges among top-L predictions.

    Parameters:
    -----------
    scores_em_classic : list of float
        Scores of true missing edges (Em)
    scores_ef_classic : list of float
        Scores of fake (negative) edges (Ef)
    L : int
        Number of top-ranked candidates to evaluate precision over

    Returns:
    --------
    precision : float
        Precision at L (correct Em edges in top L / L)
    """
    # Label edges: 1 for Em (true), 0 for Ef (fake)
    all_scores = [(score, 1) for score in scores_em_classic] + [(score, 0) for score in scores_ef_classic]

    # Sort all edges by score in descending order
    all_scores_sorted = sorted(all_scores, key=lambda x: x[0], reverse=True)

    # Take top L and count how many are true (Em)
    top_L = all_scores_sorted[:L]
    num_true_in_top_L = sum(label for _, label in top_L)

    # Compute precision
    precision = num_true_in_top_L / L
    return precision


def power_converge(P, max_iter=100, tol=1e-6):
    Pk = P.copy()
    for k in range(1, max_iter + 1):
        Pk = Pk @ P
        zero_count = np.sum(np.isclose(Pk, 0))
        print(f"P^{k}: {zero_count} zeros out of {Pk.size} entries")
        if zero_count != 0:
            print(f"Fully dense at power {k}")
            break
    return Pk




def run_random_walk_score_v2(H, R, W, edge_role_mapping, node_map, cfg,
                                     alpha_values=[0.2, 0.5, 0.8], num_trials=1,
                                     lam=1, K=10, num_auc_samples=103):
    all_results = []
    all_edges = [list(H.edges.members(e)) for e in H.edges if len(H.edges.members(e)) > 1]
    V = set(H.nodes)

    #splits = generate_connected_Em_Eo_split(all_edges, num_trials=num_trials, ratio=0.1)
    splits, isolated_nodes = generate_connected_Em_Eo_split_from_H(H, num_trials=num_trials, ratio=0.1)
    for alpha in alpha_values:
        print(f"\nRunning experiments for alpha = {alpha}")
        for trial_id, (Eo, Em) in enumerate(splits):
            print(f"Trial {trial_id + 1}: computing scores...")
            Ef = generate_negative_samples(Em, V, all_edges, isolated_nodes, alpha=alpha, lam=lam)
            Ec = Em + Ef
            Heo = xgi.Hypergraph()
            Heo.add_edges_from(Eo)
            n = len(Heo.nodes)
            node_map = {node: i for i, node in enumerate(Heo.nodes)}
            S = score_walk_matrix(random_walk_P_from_hyperedges(Eo, V, edge_role_mapping, node_map, cfg), K=K)

            scores_dict = compute_hyperedge_scores(Ec, S, node_map, methods=cfg.edge_prediction.score_methods)

            for method, score_array in scores_dict.items():
                scores_em = np.array(score_array[:len(Em)])
                scores_ef = np.array(score_array[len(Em):])

                if len(scores_em) == 0 or len(scores_ef) == 0:
                    continue

                size = min(num_auc_samples, len(scores_em), len(scores_ef))
                sample_em = np.random.choice(scores_em, size=size, replace=False)
                sample_ef = np.random.choice(scores_ef, size=size, replace=False)
                auc = compute_sampled_auc(sample_em, sample_ef)

                print(f"Trial {trial_id + 1}, Method {method}: Sampled AUC = {auc:.4f}")

                all_results.append({
                    'trial': trial_id,
                    'alpha': alpha,
                    'method': method,
                    'auc': auc,
                    'f1': None
                })

    return pd.DataFrame(all_results)

def run_random_walk_score_v2_pairwise(H, R, W, edge_role_mapping, node_map, cfg,
                                     alpha_values=[0.2, 0.5, 0.8], num_trials=2,
                                     lam=1, K=1000, num_auc_samples=103):
    all_results = []
    all_edges = [list(H.edges.members(e)) for e in H.edges if len(H.edges.members(e)) > 1]
    V = set(H.nodes)

    #splits = generate_connected_Em_Eo_split(all_edges, num_trials=num_trials, ratio=0.1)
    splits, isolated_nodes = generate_connected_Em_Eo_split_from_H(H, num_trials=num_trials, ratio=0.1)
    for alpha in alpha_values:
        print(f"\nRunning experiments for alpha = {alpha}")
        for trial_id, (Eo, Em) in enumerate(splits):
            print(f"Trial {trial_id + 1}: computing scores...")
            Ef = generate_negative_samples(Em, V, all_edges, isolated_nodes, alpha=alpha, lam=lam)
            Ec = Em + Ef
            Heo = xgi.Hypergraph()
            Heo.add_edges_from(Eo)
            #check if Heo is connected
            if not xgi.is_connected(Heo):
                print(f"Warning: Heo is not connected in trial {trial_id + 1}. Skipping trial.")
                
            else:
                print(f"Heo is connected in trial {trial_id + 1}.")
            
            n = len(Heo.nodes)
            node_map = {node: i for i, node in enumerate(Heo.nodes)}

            # Compute pairwise scores

            # Compute transition matrix and scores
            pairwise_edge_role_mapping, Eo = build_pairwise_role_mapping_with_edge_list(Eo, edge_role_mapping)

            S = score_walk_matrix_sparse(random_walk_P_from_pairwise_hyperedges(Eo, V, pairwise_edge_role_mapping, node_map, cfg), K=K)
            # Compute pairwise hyperedge scores
            scores_dict = compute_pairwise_hyperedge_scores(Ec, S, node_map, methods='js')

            for method, score_array in scores_dict.items():
                scores_em = np.array(score_array[:len(Em)])
                scores_ef = np.array(score_array[len(Em):])
                # check if scores_em and scores_ef are not empty and scores_em and scores_ef have the same length
                if len(scores_em) == 0 or len(scores_ef) == 0:
                    print(f"Warning: No scores computed for Em or Ef in trial {trial_id + 1}, method {method}. Skipping.")
                    continue
                if len(scores_em) != len(scores_ef):
                    print(f"Warning: Scores for Em and Ef have different lengths in trial {trial_id + 1}, method {method}. Skipping.")
                    continue
                # Sample AUC computation
                size = len(scores_em)
                sample_em = np.random.choice(scores_em, size=size, replace=False)
                sample_ef = np.random.choice(scores_ef, size=size, replace=False)
                auc = compute_sampled_auc(sample_em, sample_ef)

                print(f"Trial {trial_id + 1}, Pairwise Method {method}: Sampled AUC = {auc:.4f}")

                all_results.append({
                    'trial': trial_id,
                    'alpha': alpha,
                    'method': method,
                    'auc': auc,
                    'f1': None
                })

    return pd.DataFrame(all_results)

def run_random_walk_score_comparison(H, R, W, edge_role_mapping, node_map, edge_ID_mapping, cfg,
                                     alpha_values=[0.2,0.30,0.4,0.5],
                                     num_trials=10, lam=1, K=35):
    all_augmented_results = []
    all_edges = [list(H.edges.members(e)) for e in H.edges if len(H.edges.members(e)) > 1]
    V = set(H.nodes)
    splits, isolated_nodes = generate_connected_Em_Eo_split_from_H(H, num_trials=num_trials, ratio=0.1)
    #splits, isolated_nodes = generate_kfold_connected_Em_Eo_splits(H, k=num_trials)
    for alpha in alpha_values:
        print(f"\nRunning experiments for alpha = {alpha}")
        for trial_id, (Eo_raw, Em) in enumerate(splits):
            print(f"Trial {trial_id + 1}: computing scores...")

            Ef = generate_negative_samples(Em, V, all_edges, isolated_nodes, alpha=alpha, lam=lam)
            Ec = Em + Ef

            # --- Classic scoring ---
            Heo = xgi.Hypergraph()
            Heo.add_edges_from(Eo_raw)
            # print number of components in Heo
            components = list(xgi.connected_components(Heo))
            print(f"Trial {trial_id + 1}: Heo has {len(components)} components.")
            if not xgi.is_connected(Heo):
                print(f"Warning: Heo is not connected in trial {trial_id + 1}. Skipping pairwise scoring.")
                continue
            node_map = {node: i for i, node in enumerate(Heo.nodes)}
            S_classic, k_cv_hypergraph = score_walk_matrix_sparse(
                random_walk_P_from_hyperedges(Eo_raw, edge_role_mapping, node_map, edge_ID_mapping, cfg), K=K)
            scores_classic = compute_hyperedge_scores(Ec, S_classic, node_map, methods=cfg.edge_prediction.score_methods)

            for method, score_array in scores_classic.items():
                scores_em = np.array(score_array[:len(Em)])
                scores_ef = np.array(score_array[len(Em):])
                if len(scores_em) == 0 or len(scores_ef) == 0:
                    continue
                size = min(len(scores_em), len(scores_ef))
                sample_ef = np.random.choice(scores_ef, size=size, replace=False)
                auc_sampled = compute_sampled_auc(scores_em, sample_ef)
                #auc_topk = compute_topk_auc(scores_em, scores_ef)
                top_metrics = compute_topk_metrics(scores_em, scores_ef)
                precision = compute_precision(scores_em, scores_ef)
                all_augmented_results.append({
                    'trial': trial_id,
                    'alpha': alpha,
                    'method': f"hypergraph_{method}",  # or f"pairwise_{method}" depending on block
                    'auc': auc_sampled,
                    'auc_type': 'sampled',
                    'topk_auc': top_metrics['topk_auc'],
                    'precision_at_k': top_metrics['precision_at_k'],
                    'recall_at_k': top_metrics['recall_at_k'],
                    'ndcg_at_k': top_metrics['ndcg_at_k'],
                    'average_precision': top_metrics['average_precision']
                })

            # --- Pairwise scoring ---


            pairwise_edge_role_mapping, Eo_pairwise = build_pairwise_role_mapping_with_edge_list(Eo_raw, edge_role_mapping, cfg)


            S_pairwise, k_cv_pairwise = score_walk_matrix_sparse(
                random_walk_P_from_pairwise_hyperedges(Eo_pairwise, pairwise_edge_role_mapping, node_map, cfg), K=K)
            scores_pairwise = compute_hyperedge_scores(Ec, S_pairwise, node_map, methods=['js'])
            print(f"Pairwise scores computed for trial {trial_id + 1} with {len(Ec)} hyperedges.")
            print(f"scores_pairwise statsics: {len(scores_pairwise)}, {scores_pairwise.keys()}")
            # Compute AUC and Precision for pairwise scores
            for method, score_array in scores_pairwise.items():
                scores_em = np.array(score_array[:len(Em)])
                scores_ef = np.array(score_array[len(Em):])
                if len(scores_em) == 0 or len(scores_ef) == 0:
                    continue
                size = min(len(scores_em), len(scores_ef))
                sample_ef = np.random.choice(scores_ef, size=size, replace=False)
                auc_sampled = compute_sampled_auc(scores_em, sample_ef)
                #auc_topk = compute_topk_auc(scores_em, scores_ef)
                top_metrics = compute_topk_metrics(scores_em, scores_ef)

                precision = compute_precision(scores_em, scores_ef)
                all_augmented_results.append({
                    'trial': trial_id,
                    'alpha': alpha,
                    'method': f"pairwise_{method}",  # or f"pairwise_{method}" depending on block
                    'auc': auc_sampled,
                    'auc_type': 'sampled',
                    'topk_auc': top_metrics['topk_auc'],
                    'precision_at_k': top_metrics['precision_at_k'],
                    'recall_at_k': top_metrics['recall_at_k'],
                    'ndcg_at_k': top_metrics['ndcg_at_k'],
                    'average_precision': top_metrics['average_precision']
                })

    # Convert to DataFrame and plot
    results_df = pd.DataFrame(all_augmented_results)
    # save results to CSV
    path_folder = cfg.edge_prediction.output_dir
    #check if path_folder exists, if not create it
    if not os.path.exists(path_folder):
        os.makedirs(path_folder)
    results_df.to_csv(os.path.join(path_folder, f"edge_prediction_results_{cfg.networks.dataset_name}.csv"), index=False)
    return compare_auc_metrics(results_df,cfg.networks.dataset_name)


def inspect_dataset(H, R, W, edge_role_mapping, node_map, edge_ID_mapping, cfg,
                    alpha_values=[0.2, 0.3, 0.4, 0.5],
                    num_trials=10, lam=1, K=6):

    V = set(H.nodes)
    splits, isolated_nodes = generate_connected_Em_Eo_split_from_H(H, num_trials=num_trials, ratio=0.1)

    # --- Count hyperedge sizes from Eo and Em across all trials ---
    size_counter = Counter()

    for trial_id, (Eo, Em) in enumerate(splits):
        for edge_set in [Eo, Em]:
            for edge in edge_set:
                size = len(edge)
                if size > 1:
                    size_counter[size] += 1

    # --- Convert to DataFrame ---
    total = sum(size_counter.values())
    data = []
    for size in sorted(size_counter.keys()):
        count = size_counter[size]
        proportion = count / total
        data.append({'hyperedge_size': size, 'count': count, 'proportion': proportion})
    results_df = pd.DataFrame(data)

    # --- Save to CSV ---
    path_folder = cfg.edge_prediction.output_dir
    if not os.path.exists(path_folder):
        os.makedirs(path_folder)
    
    csv_path = os.path.join(path_folder, f"edge_size_distribution_{cfg.networks.dataset_name}.csv")
    results_df.to_csv(csv_path, index=False)
    print(f"Saved results to: {csv_path}")

    # --- Plotting ---
    plt.figure(figsize=(8, 5))
    plt.bar(results_df['hyperedge_size'], results_df['proportion'], edgecolor='black')
    plt.xlabel("Hyperedge Size")
    plt.ylabel("Proportion")
    plt.title("Distribution of Hyperedge Sizes in Eo and Em (All Trials)")
    plt.grid(axis='y', linestyle='--', alpha=0.6)
    plt.xticks(results_df['hyperedge_size'])
    plt.tight_layout()
    plt.show()

    return None

def plot_auc_difference_phase_portrait(H, R, W, edge_role_mapping, node_map, edge_ID_mapping, cfg,
                                       alpha_value=0.5, k_range=(2, 50), k_step=2,
                                       num_trials=1, lam=1):
    """
    Computes AUC for hypergraph and pairwise random walk scores for varying K,
    and plots both AUC values and their difference.

    Returns:
    - DataFrame with K, AUC_hypergraph, AUC_pairwise, and Delta AUC
    """
    import xgi
    import numpy as np
    import pandas as pd
    import matplotlib.pyplot as plt

    all_edges = [list(H.edges.members(e)) for e in H.edges if len(H.edges.members(e)) > 1]
    V = set(H.nodes)
    splits, isolated_nodes = generate_connected_Em_Eo_split_from_H(H, num_trials=num_trials, ratio=0.1)

    k_values = list(range(k_range[0], k_range[1] + 1, k_step))
    delta_auc_by_k = []
    auc_hypergraph_by_k = []
    auc_pairwise_by_k = []

    for K in k_values:
        print(f"\nRunning for K = {K} and alpha = {alpha_value}")
        auc_h_list, auc_p_list = [], []

        for trial_id, (Eo_raw, Em) in enumerate(splits):
            Ef = generate_negative_samples(Em, V, all_edges, isolated_nodes, alpha=alpha_value, lam=lam)
            Ec = Em + Ef

            Heo = xgi.Hypergraph()
            Heo.add_edges_from(Eo_raw)
            if not xgi.is_connected(Heo):
                continue

            node_map = {node: i for i, node in enumerate(Heo.nodes)}

            print('Hypergraph scoring...')
            # --- Hypergraph scoring ---
            S_classic, k_convergence_hypergraph = score_walk_matrix_sparse(
                random_walk_P_from_hyperedges(Eo_raw, edge_role_mapping, node_map, edge_ID_mapping, cfg), K=K)
            scores_classic = compute_hyperedge_scores(Ec, S_classic, node_map, methods=['js_generalized'])

            print('Pairwise scoring...')
            # --- Pairwise scoring ---
            pairwise_edge_role_mapping, Eo_pairwise = build_pairwise_role_mapping_with_edge_list(Eo_raw, edge_role_mapping, cfg)
            S_pairwise, k_convergence_pairwise = score_walk_matrix_sparse(
                random_walk_P_from_pairwise_hyperedges(Eo_pairwise, pairwise_edge_role_mapping, node_map, cfg), K=K)
            scores_pairwise = compute_hyperedge_scores(Ec, S_pairwise, node_map, methods=['js'])
            if 'js_generalized' not in scores_classic or 'js' not in scores_pairwise:
                continue

            scores_em_classic = np.array(scores_classic['js_generalized'][:len(Em)])
            scores_ef_classic = np.array(scores_classic['js_generalized'][len(Em):])
            scores_em_pairwise = np.array(scores_pairwise['js'][:len(Em)])
            scores_ef_pairwise = np.array(scores_pairwise['js'][len(Em):])

            if min(len(scores_em_classic), len(scores_ef_classic), len(scores_em_pairwise), len(scores_ef_pairwise)) == 0:
                continue

            sample_size = min(len(scores_em_classic), len(scores_ef_classic), len(scores_em_pairwise), len(scores_ef_pairwise))

            sample_ef_classic = np.random.choice(scores_ef_classic, size=sample_size, replace=False)
            auc_classic = compute_sampled_auc(scores_em_classic, sample_ef_classic)

            sample_ef_pairwise = np.random.choice(scores_ef_pairwise, size=sample_size, replace=False)
            auc_pairwise = compute_sampled_auc(scores_em_pairwise, sample_ef_pairwise)

            auc_h_list.append(auc_classic)
            auc_p_list.append(auc_pairwise)

        if auc_h_list and auc_p_list:
            auc_h_avg = np.mean(auc_h_list)
            auc_p_avg = np.mean(auc_p_list)
            delta_auc = auc_h_avg - auc_p_avg
        else:
            auc_h_avg = auc_p_avg = delta_auc = 0

        auc_hypergraph_by_k.append(auc_h_avg)
        auc_pairwise_by_k.append(auc_p_avg)
        delta_auc_by_k.append(delta_auc)

    # Plotting
    fig, axs = plt.subplots(2, 1, figsize=(12, 10), sharex=True)

    # --- Plot 1: AUC Difference
    axs[0].plot(k_values, delta_auc_by_k, marker='o', label='Δ AUC (Hypergraph - Pairwise)', color='black')
    axs[0].axhline(0, color='grey', linestyle='--')

    # Vertical lines for convergence thresholds
    if k_convergence_hypergraph is not None:
        axs[0].axvline(x=k_convergence_hypergraph, color='blue', linestyle='--', label='Hypergraph Converged')
    if k_convergence_pairwise is not None:
        axs[0].axvline(x=k_convergence_pairwise, color='red', linestyle='--', label='Pairwise Converged')

    axs[0].set_title(f'AUC Difference vs K (α = {alpha_value})')
    axs[0].set_ylabel('Δ AUC')
    axs[0].grid(True)
    axs[0].legend()

    # --- Plot 2: AUC Scores
    axs[1].plot(k_values, auc_hypergraph_by_k, marker='o', color='blue', label='Hypergraph AUC')
    axs[1].plot(k_values, auc_pairwise_by_k, marker='s', color='red', label='Pairwise AUC')

    if k_convergence_hypergraph is not None:
        axs[1].axvline(x=k_convergence_hypergraph, color='blue', linestyle='--')
    if k_convergence_pairwise is not None:
        axs[1].axvline(x=k_convergence_pairwise, color='red', linestyle='--')

    axs[1].set_title(f'Hypergraph vs Pairwise AUC vs K (α = {alpha_value})')
    axs[1].set_xlabel('K')
    axs[1].set_ylabel('AUC')
    axs[1].grid(True)
    axs[1].legend()

    plt.tight_layout()
    plt.show()

from concurrent.futures import ProcessPoolExecutor, as_completed
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

def single_trial_auc_old(Eo, Em, edge_role_mapping, edge_ID_mapping, cfg,
                     alpha_value=0.5, lam=1, K=10):
    import xgi
    from src.utils.utils import (
        compute_hyperedge_scores,
        score_walk_matrix_sparse,
    )
    # Check that the hypergraph Eo is connected (no isolated nodes)
    Heo = xgi.Hypergraph()
    Heo.add_edges_from(Eo)
    if not xgi.is_connected(Heo):
        return None
    
    # Compute the hypergraph E=Eo+Em
    H = xgi.Hypergraph()
    H.add_edges_from(Eo + Em)
    V = set(H.nodes)
    all_edges = [list(H.edges.members(e)) for e in H.edges]

    experiment_type = cfg['experiments']['experiment_type']
    negative_sampling_method = cfg['experiments'][experiment_type]['negative_sampling_method']

    if negative_sampling_method is None:
        print(f"No negative sampling method found for experiment type '{experiment_type}'. Skipping trial.")
        return None
    elif negative_sampling_method == 'degree_method':
        Ef = generate_degree_negative_samples(Em, set(H.nodes), all_edges, H.nodes.degree.asdict(), lam=lam)
    elif negative_sampling_method == 'alpha_method':
        Ef = generate_alpha_negative_samples(Em, set(H.nodes), all_edges, alpha=alpha_value, lam=lam)
    elif negative_sampling_method == 'k_replace_method':
        k_replace_value = cfg['experiments'][experiment_type]['k_replace_value']
        Ef = generate_negative_samples_k_replace(Em, set(H.nodes), all_edges, k_nodes=k_replace_value, lam=lam)
    Ec = Em + Ef



    node_map = {node: i for i, node in enumerate(H.nodes)}

    experiment_type = cfg['experiments']['experiment_type']
    method_classic, method_pairwise = cfg.experiments[experiment_type]['score_methods']
    try:
        P_hyper, R, W = random_walk_P_from_hyperedges(Eo, edge_role_mapping, node_map, edge_ID_mapping, cfg)
        P_pair = compute_pairwise_transition_matrix(R,W)

        result = compare_matrices(P_pair,P_hyper,tol=1e-6)
        result_row = compare_rows(P_pair, P_hyper, tol=1e-6)
        print(f"Pairwise and Hypergraph transition matrices are equal: {result}")
        print(f"Pairwise and Hypergraph transition matrices have equal rows: {result_row}")
        # Hypergraph random walk score
        P_hyper, R, W = random_walk_P_from_hyperedges(Eo, edge_role_mapping, node_map, edge_ID_mapping, cfg)
        S_classic, _ = score_walk_matrix_sparse(
            P_hyper, K=K)
        scores_classic = compute_hyperedge_scores(Ec, S_classic, node_map, methods = [method_classic])
        # Pairwise random walk score

        S_pairwise, _ = score_walk_matrix_sparse(
            compute_pairwise_transition_matrix(R,W), K=K)
        scores_pairwise = compute_hyperedge_scores(Ec, S_pairwise, node_map, methods = [method_pairwise])
        result = compare_matrices(S_pairwise,S_classic,tol=1e-5)
        result_row = compare_rows(S_pairwise, S_classic, tol=1e-5)
        print(f"Pairwise and Hypergraph scores matrices are equal: {result}")
        print(f"Pairwise and Hypergraph scores matrices have equal rows: {result_row}") 
    except Exception as e:
        print(f"Error during scoring: {e}")
        return None


    try:
        scores_em_classic = np.array(scores_classic[method_classic][:len(Em)])
        scores_ef_classic = np.array(scores_classic[method_classic][len(Em):])
        scores_em_pairwise = np.array(scores_pairwise[method_pairwise][:len(Em)])
        scores_ef_pairwise = np.array(scores_pairwise[method_pairwise][len(Em):])
    
    except Exception as e:
        print(f"Error during summary scoring: {e}")

        return None

    if min(len(scores_em_classic), len(scores_ef_classic), len(scores_em_pairwise), len(scores_ef_pairwise)) == 0:
        return None

    sample_size = min(len(scores_em_classic), len(scores_ef_classic), len(scores_em_pairwise), len(scores_ef_pairwise))
    sample_ef_classic = np.random.choice(scores_ef_classic, size=sample_size, replace=False)
    sample_ef_pairwise = np.random.choice(scores_ef_pairwise, size=sample_size, replace=False)

    # Compute AUC for both hypergraph and pairwise scores
    num_auc_samples = cfg['experiments'][experiment_type]['params']['num_auc_samples']
    auc_classic = compute_sampled_auc(scores_em_classic, sample_ef_classic,n=num_auc_samples)
    auc_pairwise = compute_sampled_auc(scores_em_pairwise, sample_ef_pairwise, n=num_auc_samples)
    print(f"Trial: AUC Hypergraph = {auc_classic:.4f}, AUC Pairwise = {auc_pairwise:.4f}")

    # Compute Precision for both hypergraph and pairwise scores
    L = cfg['experiments'][experiment_type]['params']['precision_candidates']
    precision_classic = compute_precision_at_L(scores_em_classic, scores_ef_classic, L=L)
    precision_pairwise = compute_precision_at_L(scores_em_pairwise, scores_ef_pairwise, L=L)
    print(f"Trial: Precision Hypergraph = {precision_classic:.4f}, Precision Pairwise = {precision_pairwise:.4f}")

    return auc_classic, auc_pairwise, precision_classic, precision_pairwise

def single_trial_auc(Eo, Em, edge_role_mapping, edge_ID_mapping, cfg, lam=1, K=10):
    import xgi
    from src.utils.utils import (
        compute_hyperedge_scores,
        score_walk_matrix_sparse,
    )

    Heo = xgi.Hypergraph()
    Heo.add_edges_from(Eo)

    
    ##### Sanity checks ##### 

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



    experiment_type = cfg['experiments']['experiment_type']
    negative_sampling_method = cfg['experiments'][experiment_type]['negative_sampling_method']
    param_negative_sampling = cfg['experiments'][experiment_type][negative_sampling_method]['param']
    # Generate Ef (negative samples)
    if negative_sampling_method is None:
        print(f"No negative sampling method found for experiment type '{experiment_type}'. Skipping trial.")
        return None
    elif negative_sampling_method == 'degree_method':
        Ef = generate_degree_negative_samples_k_replace(
            Em, set(Heo.nodes), all_edges, Heo.nodes.degree.asdict(), k_nodes=param_negative_sampling, lam=lam
        )
    elif negative_sampling_method == 'alpha_method':
        Ef = generate_alpha_negative_samples(
            Em, set(Heo.nodes), all_edges, alpha=param_negative_sampling, lam=lam
        )
    elif negative_sampling_method == 'k_replace_method':
        Ef = generate_negative_samples_k_replace(
            Em, set(Heo.nodes), all_edges, k_nodes=param_negative_sampling, lam=lam
        )
    # Candidate pool for scoring
    Ec = Em + Ef


    method_classic, method_pairwise = cfg.experiments[experiment_type]['score_methods']

    try:
        # Transition matrices
        P_hyper, R, W  = random_walk_P_from_hyperedges(Eo, edge_role_mapping, node_map, edge_map, cfg)
        #P_pair = compute_pairwise_transition_matrix(R, W)
        P_clique = compute_clique_P(R,W)

        # Score matrices
        """
        S_classic, _ = score_walk_matrix_sparse(P_hyper, K=K)
        scores_classic = compute_hyperedge_scores(Ec, S_classic, node_map, methods=[method_classic])
        
        S_pairwise, _ = score_walk_matrix_sparse(P_clique, K=K)
        scores_pairwise = compute_hyperedge_scores(Ec, S_pairwise, node_map, methods=[method_pairwise])
        """
        # Compute scores for hypergraph and pairwise methods
        scores_classic = compute_hyperedge_lrw_scores(Ec,node_map,P_hyper,R, W, K, type='hypergraph')
        scores_pairwise = compute_hyperedge_lrw_scores(Ec,node_map,P_clique,R, W, K, type='clique')

    except Exception as e:
        print(f"Error during scoring: {e}")
        return None

    try:
        # Extract Em and Ef scores for both methods
        scores_em_classic = np.array(scores_classic[method_classic][:len(Em)])
        scores_ef_classic = np.array(scores_classic[method_classic][len(Em):])
        scores_em_pairwise = np.array(scores_pairwise[method_pairwise][:len(Em)])
        scores_ef_pairwise = np.array(scores_pairwise[method_pairwise][len(Em):])
        print('first 5 true scores hyper',scores_em_classic[:5])
        print('first 5 fakes scores hyper',scores_ef_classic[:5])
        print('first 5 true scores pairwise',scores_em_pairwise[:5])
        print('first 5 fakes scores pairwise',scores_ef_pairwise[:5])
    except Exception as e:
        print(f"Error during summary scoring: {e}")
        return None

    if min(len(scores_em_classic), len(scores_ef_classic),
           len(scores_em_pairwise), len(scores_ef_pairwise)) == 0:
        return None

    # Make Em/Ef sampling identical across methods
    sample_size = min(len(scores_em_classic), len(scores_ef_classic),
                      len(scores_em_pairwise), len(scores_ef_pairwise))

    em_indices = np.random.choice(len(scores_em_classic), size=sample_size, replace=False)
    ef_indices = np.random.choice(len(scores_ef_classic), size=sample_size, replace=False)

    sample_em_classic = scores_em_classic[em_indices]
    sample_em_pairwise = scores_em_pairwise[em_indices]
    sample_ef_classic = scores_ef_classic[ef_indices]
    sample_ef_pairwise = scores_ef_pairwise[ef_indices]

    # Compute AUC
    num_auc_samples = cfg['experiments'][experiment_type]['params']['num_auc_samples']
    auc_classic = compute_sampled_auc(sample_em_classic,sample_ef_classic , n=num_auc_samples)
    auc_pairwise = compute_sampled_auc(sample_em_pairwise, sample_ef_pairwise, n=num_auc_samples)
    print(f"Trial: AUC Hypergraph = {auc_classic:.4f}, AUC Pairwise = {auc_pairwise:.4f}")

    # Compute Precision@L
    L = cfg['experiments'][experiment_type]['params']['precision_candidates']
    precision_classic = compute_precision_at_L(scores_em_classic, scores_ef_classic, L=L)
    precision_pairwise = compute_precision_at_L(scores_em_pairwise, scores_ef_pairwise, L=L)
    print(f"Trial: Precision Hypergraph = {precision_classic:.4f}, Precision Pairwise = {precision_pairwise:.4f}")

    return auc_classic, auc_pairwise, precision_classic, precision_pairwise

def plot_auc_difference_phase_portrait_parallel(H, edge_role_mapping, edge_ID_mapping, cfg,
                                       k_range=(2, 50), k_step=2,
                                       num_trials=1, lam=1):

    #all_edges = [list(H.edges.members(e)) for e in H.edges if len(H.edges.members(e)) > 1]
    #V = set(H.nodes)
    splits, _ = generate_connected_Em_Eo_split_from_H_old(H, num_trials=num_trials, ratio=0.1)

    if isinstance(k_range, (list, tuple, ListConfig)) and len(k_range) == 2:
        k_values = list(range(k_range[0], k_range[1] + 1, k_step))
    elif isinstance(k_range, (list, tuple, ListConfig)) and len(k_range) == 1:
        k_values = [k_range[0]]
    else:
        raise ValueError("k_range must be a list or tuple with one or two values.")
    auc_results = []

    for K in k_values:
        print(f"\nRunning for K = {K}")
        auc_hypergraph_list = []
        auc_pairwise_list = []
        precision_hypergraph_list = []
        precision_pairwise_list = []

        with ProcessPoolExecutor() as executor:
            futures = [
                executor.submit(
                    single_trial_auc, Eo, Em,
                    edge_role_mapping, edge_ID_mapping, cfg, lam, K
                )
                for Eo, Em in splits
            ]

            for future in as_completed(futures):
                result = future.result()
                if result is not None:
                    auc_h, auc_p, precision_h, precision_p = result
                    auc_hypergraph_list.append(auc_h)
                    auc_pairwise_list.append(auc_p)
                    precision_hypergraph_list.append(precision_h)
                    precision_pairwise_list.append(precision_p)


        if auc_hypergraph_list and auc_pairwise_list:
            auc_h_mean = np.mean(auc_hypergraph_list)
            auc_p_mean = np.mean(auc_pairwise_list)
            pre_h_mean = np.mean(precision_hypergraph_list)
            pre_p_mean = np.mean(precision_pairwise_list)
            delta_auc = auc_h_mean - auc_p_mean
        else:
            auc_h_mean = auc_p_mean = delta_auc = np.nan
            pre_h_mean = pre_p_mean = np.nan

        auc_results.append((K, auc_h_mean, auc_p_mean, delta_auc, pre_h_mean, pre_p_mean))

    # Prepare results for plotting
    k_vals, auc_h, auc_p, delta, prec_h, prec_p = zip(*auc_results)

    negative_samp_method = cfg['experiments'][cfg['experiments']['experiment_type']]['negative_sampling_method']
    results_df = pd.DataFrame({
        'experiment_type': [cfg['experiments']['experiment_type']],
        'negative_sampling_method': [negative_samp_method],
        'params_negative_sampling': cfg['experiments'][cfg['experiments']['experiment_type']][negative_samp_method]['param'],
        'Number_of_trials': num_trials,
        'lambda': lam,
        'k_step': k_step,
        'k_range': [k_range],
        'score_methods': [cfg['experiments'][cfg['experiments']['experiment_type']]['score_methods']],
        'AUC_hypergraph': [auc_h],
        'AUC_pairwise': [auc_p],
        'Precision_hypergraph': [prec_h],
        'Precision_pairwise': [prec_p],
        'Delta_AUC': [delta]
    })
    # Save results to CSV
    experiment_type = cfg['experiments']['experiment_type']
    output_dir = cfg['experiments'][experiment_type]['output_dir']
    os.makedirs(output_dir, exist_ok=True)

    base_filename = "edge_prediction_summary.csv"
    csv_path = os.path.join(output_dir, base_filename)

    # If file exists, append a number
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

    # Save DataFrame to CSV
    results_df.to_csv(csv_path, index=False)
    print(f"\nSaved detailed results to {csv_path}")

    print(f"Results saved to {csv_path}")
    fig, axs = plt.subplots(2, 1, figsize=(12, 10), sharex=True)

    axs[0].plot(k_vals, delta, marker='o', color='black', label='Δ AUC (Hypergraph - Pairwise)')
    axs[0].axhline(0, linestyle='--', color='gray')
    axs[0].set_title(f'AUC Difference vs K (α = {alpha_value})')
    axs[0].set_ylabel('Δ AUC')
    axs[0].legend()
    axs[0].grid(True)

    axs[1].plot(k_vals, auc_h, marker='o', color='blue', label='Hypergraph AUC')
    axs[1].plot(k_vals, auc_p, marker='s', color='red', label='Pairwise AUC')
    axs[1].set_title('AUC Scores')
    axs[1].set_xlabel('K')
    axs[1].set_ylabel('AUC')
    axs[1].legend()
    axs[1].grid(True)

    plt.tight_layout()
    plt.show()


    return results_df 



def single_trial_auc_by_size(Eo_raw, Em, all_edges, V, edge_role_mapping, edge_ID_mapping, cfg,
                             alpha_value=0.5, lam=1, K=10, size_range=(2, 5)):
    import xgi
    from src.utils.utils import (
        compute_hyperedge_scores,
        score_walk_matrix_sparse,
    )

    Ef = generate_negative_samples(Em, V, all_edges, set(), alpha=alpha_value, lam=lam)
    Ec = Em + Ef
    Ec_filtered = [e for e in Ec if size_range[0] <= len(e) <= size_range[1]]

    if len(Ec_filtered) < 2:
        return None

    Heo = xgi.Hypergraph()
    Heo.add_edges_from(Eo_raw)
    if not xgi.is_connected(Heo):
        return None

    node_map = {node: i for i, node in enumerate(Heo.nodes)}
    try:
        S_classic, _ = score_walk_k_matrix_sparse(
            random_walk_P_from_hyperedges(Eo_raw, edge_role_mapping, node_map, edge_ID_mapping, cfg), K=K)
        scores_classic = compute_hyperedge_scores(Ec_filtered, S_classic, node_map, methods=['js_generalized'])

        pairwise_edge_role_mapping, Eo_pairwise = build_pairwise_role_mapping_with_edge_list(
            Eo_raw, edge_role_mapping, cfg)
        S_pairwise, _ = score_walk_k_matrix_sparse(
            random_walk_P_from_pairwise_hyperedges(Eo_pairwise, pairwise_edge_role_mapping, node_map, cfg), K=K)
        scores_pairwise = compute_hyperedge_scores(Ec_filtered, S_pairwise, node_map, methods=['js'])
    except Exception as e:
        print(f"Error during scoring: {e}")
        return None

    if 'js_generalized' not in scores_classic or 'js' not in scores_pairwise:
        return None

    try:
        len_em = len([e for e in Em if size_range[0] <= len(e) <= size_range[1]])
        scores_em_classic = np.array(scores_classic['js_generalized'][:len_em])
        scores_ef_classic = np.array(scores_classic['js_generalized'][len_em:])
        scores_em_pairwise = np.array(scores_pairwise['js'][:len_em])
        scores_ef_pairwise = np.array(scores_pairwise['js'][len_em:])
    except:
        return None

    if min(len(scores_em_classic), len(scores_ef_classic), len(scores_em_pairwise), len(scores_ef_pairwise)) == 0:
        return None

    sample_size = min(len(scores_em_classic), len(scores_ef_classic), len(scores_em_pairwise), len(scores_ef_pairwise))
    sample_ef_classic = np.random.choice(scores_ef_classic, size=sample_size, replace=False)
    sample_ef_pairwise = np.random.choice(scores_ef_pairwise, size=sample_size, replace=False)

    auc_classic = compute_sampled_auc(scores_em_classic, sample_ef_classic)
    auc_pairwise = compute_sampled_auc(scores_em_pairwise, sample_ef_pairwise)

    return auc_classic, auc_pairwise


def plot_auc_difference_phase_portrait_parallel_by_size_old(H, R, W, edge_role_mapping, node_map, edge_ID_mapping, cfg,
                                                        alpha_value=0.5, k_range=(2, 50), k_step=2,
                                                        num_trials=1, lam=1,
                                                        size_bins=[(2, 2), (3, 5), (6, 9), (10, float('inf'))]):
    import matplotlib.pyplot as plt
    import numpy as np
    from collections import defaultdict
    from concurrent.futures import ProcessPoolExecutor, as_completed

    all_edges = [list(H.edges.members(e)) for e in H.edges if len(H.edges.members(e)) > 1]
    V = set(H.nodes)
    splits, _ = generate_connected_Em_Eo_split_from_H(H, num_trials=num_trials, ratio=0.1)
    k_values = list(range(k_range[0], k_range[1] + 1, k_step))

    results_by_bin = defaultdict(list)

    for size_range in size_bins:
        label = f"{int(size_range[0])}–{int(size_range[1])}" if size_range[1] != float('inf') else f"{int(size_range[0])}–∞"
        print(f"\n### Size bin: {label}")

        for K in k_values:
            print(f"  -> K = {K}")
            auc_hypergraph_list = []
            auc_pairwise_list = []

            with ProcessPoolExecutor() as executor:
                futures = [
                    executor.submit(
                        single_trial_auc_by_size, Eo_raw, Em, all_edges, V,
                        edge_role_mapping, edge_ID_mapping, cfg, alpha_value, lam, K, size_range
                    )
                    for Eo_raw, Em in splits
                ]

                for future in as_completed(futures):
                    result = future.result()
                    if result is not None:
                        auc_h, auc_p = result
                        auc_hypergraph_list.append(auc_h)
                        auc_pairwise_list.append(auc_p)

            if auc_hypergraph_list and auc_pairwise_list:
                auc_h_mean = np.mean(auc_hypergraph_list)
                auc_p_mean = np.mean(auc_pairwise_list)
                delta_auc = auc_h_mean - auc_p_mean
            else:
                auc_h_mean = auc_p_mean = delta_auc = np.nan

            results_by_bin[label].append((K, auc_h_mean, auc_p_mean, delta_auc))

    # --- Plotting ---
    fig, axs = plt.subplots(2, 1, figsize=(14, 12), sharex=True)

    for label, result_list in results_by_bin.items():
        ks, auc_hs, auc_ps, deltas = zip(*result_list)
        axs[0].plot(ks, deltas, marker='o', label=f"Δ AUC ({label})")
        axs[1].plot(ks, auc_hs, marker='o', label=f"Hypergraph AUC ({label})")
        axs[1].plot(ks, auc_ps, marker='s', label=f"Pairwise AUC ({label})")

    axs[0].axhline(0, linestyle='--', color='gray')
    axs[0].set_ylabel('Δ AUC (Hyper - Pairwise)')
    axs[0].set_title('AUC Difference by Hyperedge Size')
    axs[0].legend()
    axs[0].grid(True)

    axs[1].set_title('AUC Scores by Hyperedge Size')
    axs[1].set_xlabel('K')
    axs[1].set_ylabel('AUC')
    axs[1].legend()
    axs[1].grid(True)

    plt.tight_layout()
    plt.show()

    return results_by_bin

def plot_auc_difference_phase_portrait_parallel_by_size(H, edge_role_mapping, edge_ID_mapping, cfg,
                                                        k_range=(2, 50), k_step=2,
                                                        num_trials=1, lam=1,
                                                        size_bins=[(2, 2), (3, 5), (6, 9), (10, float('inf'))]):
    import matplotlib.pyplot as plt
    import numpy as np
    from collections import defaultdict
    from concurrent.futures import ProcessPoolExecutor, as_completed


    splits, _ = generate_connected_Em_Eo_split_from_H_old(H, num_trials=num_trials, ratio=0.1)

    if isinstance(k_range, (list, tuple, ListConfig)) and len(k_range) == 2:
        k_values = list(range(k_range[0], k_range[1] + 1, k_step))
    elif isinstance(k_range, (list, tuple, ListConfig)) and len(k_range) == 1:
        k_values = [k_range[0]]
    else:
        raise ValueError("k_range must be a list or tuple with one or two values.")
    results_by_bin = defaultdict(list)
    all_results = []

    for size_range in size_bins:
        label = f"{int(size_range[0])}–{int(size_range[1])}" if size_range[1] != float('inf') else f"{int(size_range[0])}–∞"
        print(f"\n### Size bin: {label}")

        for K in k_values:
            print(f"  -> K = {K}")
            auc_hypergraph_list = []
            auc_pairwise_list = []
            precision_hypergraph_list = []
            precision_pairwise_list = []

            with ProcessPoolExecutor() as executor:
                futures = [
                    executor.submit(
                        single_trial_auc, Eo, Em,
                        edge_role_mapping, edge_ID_mapping, cfg, lam, K
                    )
                    for Eo, Em in splits
                ]

                for future in as_completed(futures):
                    result = future.result()
                    if result is not None:
                        auc_h, auc_p, precision_h, precision_p = result
                        auc_hypergraph_list.append(auc_h)
                        auc_pairwise_list.append(auc_p)
                        precision_hypergraph_list.append(precision_h)
                        precision_pairwise_list.append(precision_p)


            if auc_hypergraph_list and auc_pairwise_list:
                auc_h_mean = np.mean(auc_hypergraph_list)
                auc_p_mean = np.mean(auc_pairwise_list)
                delta_auc = auc_h_mean - auc_p_mean
                pre_h_mean = np.mean(precision_hypergraph_list)
                pre_p_mean = np.mean(precision_pairwise_list)

            else:
                auc_h_mean = auc_p_mean = delta_auc = np.nan
                pre_h_mean = pre_p_mean = np.nan

            results_by_bin[label].append((K, auc_h_mean, auc_p_mean, delta_auc, pre_h_mean, pre_p_mean))

            negative_samp_method = cfg['experiments'][cfg['experiments']['experiment_type']]['negative_sampling_method']
            all_results.append({
                'experiment_type': cfg['experiments']['experiment_type'],
                'dataset_name': cfg['networks']['dataset_name'],
                'negative_sampling_method': [negative_samp_method],
                'params_negative_sampling': cfg['experiments'][cfg['experiments']['experiment_type']][negative_samp_method]['param'],
                'Number_of_trials': num_trials,
                'lambda': lam,
                'k_step': k_step,
                'k_range': str(k_range),
                'size_bin': label,
                'K': K,
                'score_methods': [cfg['experiments'][cfg['experiments']['experiment_type']]['score_methods']],
                'AUC_hypergraph': auc_h_mean,
                'AUC_pairwise': auc_p_mean,
                'Precision_hypergraph': pre_h_mean,
                'Precision_pairwise': pre_p_mean,
                'Delta_AUC': delta_auc
            })

    # Save results to CSV
    experiment_type = cfg['experiments']['experiment_type']
    output_dir = cfg['experiments'][experiment_type]['output_dir']
    os.makedirs(output_dir, exist_ok=True)

    base_filename = "edge_prediction_summary.csv"
    csv_path = os.path.join(output_dir, base_filename)

    # If file exists, append a number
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

    # Save DataFrame to CSV
    pd.DataFrame(all_results).to_csv(csv_path, index=False)
    print(f"\nSaved detailed results to {csv_path}")

    # --- Plotting ---
    fig, axs = plt.subplots(2, 1, figsize=(14, 12), sharex=True)

    for label, result_list in results_by_bin.items():
        ks, auc_hs, auc_ps, deltas, precision_h, precision_p = zip(*result_list)
        axs[0].plot(ks, deltas, marker='o', label=f"Δ AUC ({label})")
        axs[1].plot(ks, auc_hs, marker='o', label=f"Hypergraph AUC ({label})")
        axs[1].plot(ks, auc_ps, marker='s', label=f"Pairwise AUC ({label})")

    axs[0].axhline(0, linestyle='--', color='gray')
    axs[0].set_ylabel('Δ AUC (Hyper - Pairwise)')
    axs[0].set_title('AUC Difference by Hyperedge Size')
    axs[0].legend()
    axs[0].grid(True)

    axs[1].set_title('AUC Scores by Hyperedge Size')
    axs[1].set_xlabel('K')
    axs[1].set_ylabel('AUC')
    axs[1].legend()
    axs[1].grid(True)

    plt.tight_layout()
    plt.show()



    return results_by_bin

def test_convergence_LRW(H, R, W, edge_role_mapping, node_map, edge_ID_mapping, cfg,
                                       alpha_value=0.5, K=10,
                                       num_trials=1, lam=1):
    """
    Computes AUC for hypergraph and pairwise random walk scores for varying K,
    and plots both AUC values and their difference.

    Returns:
    - DataFrame with K, AUC_hypergraph, AUC_pairwise, and Delta AUC
    """
    import xgi
    import numpy as np
    import pandas as pd
    import matplotlib.pyplot as plt

    all_edges = [list(H.edges.members(e)) for e in H.edges if len(H.edges.members(e)) > 1]
    V = set(H.nodes)
    splits, isolated_nodes = generate_connected_Em_Eo_split_from_H(H, num_trials=num_trials, ratio=0.1)



    print(f"\nRunning for K = {K} and alpha = {alpha_value}")
    print('number of splits',len(splits))
    k_cv_hypergraph_list = []
    k_cv_pairwise_list = []
    results = {}

    for trial_id, (Eo_raw, Em) in enumerate(splits):
        Ef = generate_negative_samples(Em, V, all_edges, isolated_nodes, alpha=alpha_value, lam=lam)
        Ec = Em + Ef

        Heo = xgi.Hypergraph()
        Heo.add_edges_from(Eo_raw)
        if not xgi.is_connected(Heo):
            continue

        node_map = {node: i for i, node in enumerate(Heo.nodes)}

        print("Hypergraph Convergence...")
        # --- Hypergraph scoring ---
        k_cv_hypergraph = check_markov_chain_convergence(
            random_walk_P_from_hyperedges(Eo_raw, edge_role_mapping, node_map, edge_ID_mapping, cfg), K=K)

        print("Pairwise Convergence...")
        # --- Pairwise scoring ---
        pairwise_edge_role_mapping, Eo_pairwise = build_pairwise_role_mapping_with_edge_list(Eo_raw, edge_role_mapping, cfg)
        k_cv_pairwise = check_markov_chain_convergence(
            random_walk_P_from_pairwise_hyperedges(Eo_pairwise, pairwise_edge_role_mapping, node_map, cfg), K=K)

        k_cv_hypergraph_list.append(k_cv_hypergraph)
        k_cv_pairwise_list.append(k_cv_pairwise)
    
    k_cv_hypergraph = np.mean(k_cv_hypergraph_list)
    k_cv_pairwise = np.mean(k_cv_pairwise_list)
    results['K_max'] = K
    results['alpha'] = alpha_value
    results['num_trials'] = num_trials
    results['hypergraph'] = k_cv_hypergraph
    results['pairwise'] = k_cv_pairwise
    results_df = pd.DataFrame([results])

    # --- Save to CSV ---
    path_folder = cfg.edge_prediction.output_dir
    if not os.path.exists(path_folder):
        os.makedirs(path_folder)
    
    csv_path = os.path.join(path_folder, f"Convergence_LRW_{cfg.networks.dataset_name}.csv")
    results_df.to_csv(csv_path, index=False)
    print(f"Saved results to: {csv_path}")


def single_trial_convergence(Eo_raw, Em, all_edges, V, edge_role_mapping, edge_ID_mapping, cfg, alpha_value, lam, K):
    import xgi  # required for multiprocessing
    from src.utils.utils import (
        check_markov_chain_convergence,
    )

    Ef = generate_negative_samples(Em, V, all_edges, set(), alpha=alpha_value, lam=lam)
    Heo = xgi.Hypergraph()
    Heo.add_edges_from(Eo_raw)
    if not xgi.is_connected(Heo):
        return None  # Skip disconnected subgraphs

    node_map = {node: i for i, node in enumerate(Heo.nodes)}

    try:
        k_cv_hypergraph = check_markov_chain_convergence(
            random_walk_P_from_hyperedges(Eo_raw, edge_role_mapping, node_map, edge_ID_mapping, cfg), K=K)

        pairwise_edge_role_mapping, Eo_pairwise = build_pairwise_role_mapping_with_edge_list(
            Eo_raw, edge_role_mapping, cfg)
        k_cv_pairwise = check_markov_chain_convergence(
            random_walk_P_from_pairwise_hyperedges(Eo_pairwise, pairwise_edge_role_mapping, node_map, cfg), K=K)

        return k_cv_hypergraph, k_cv_pairwise

    except Exception as e:
        print(f"Trial failed due to error: {e}")
        return None

def test_convergence_LRW_parallelized(H, R, W, edge_role_mapping, node_map, edge_ID_mapping, cfg,
                         alpha_value=0.5, K=10, num_trials=1, lam=1):

    all_edges = [list(H.edges.members(e)) for e in H.edges if len(H.edges.members(e)) > 1]
    V = set(H.nodes)
    splits, isolated_nodes = generate_connected_Em_Eo_split_from_H(H, num_trials=num_trials, ratio=0.1)

    print(f"\nRunning for K = {K} and alpha = {alpha_value}")
    print('Number of splits:', len(splits))

    results = {'K_max': K, 'alpha': alpha_value, 'num_trials': num_trials}
    k_cv_hypergraph_list = []
    k_cv_pairwise_list = []

    with ProcessPoolExecutor() as executor:
        futures = [
            executor.submit(
                single_trial_convergence, Eo_raw, Em, all_edges, V,
                edge_role_mapping, edge_ID_mapping, cfg, alpha_value, lam, K
            )
            for Eo_raw, Em in splits
        ]

        for future in as_completed(futures):
            result = future.result()
            if result is not None:
                k_h, k_p = result
                k_cv_hypergraph_list.append(k_h)
                k_cv_pairwise_list.append(k_p)

    if k_cv_hypergraph_list:
        results['hypergraph'] = np.mean(k_cv_hypergraph_list)
    else:
        results['hypergraph'] = None

    if k_cv_pairwise_list:
        results['pairwise'] = np.mean(k_cv_pairwise_list)
    else:
        results['pairwise'] = None

    results_df = pd.DataFrame([results])

    path_folder = cfg.edge_prediction.output_dir
    os.makedirs(path_folder, exist_ok=True)
    csv_path = os.path.join(path_folder, f"Convergence_LRW_{cfg.networks.dataset_name}.csv")
    results_df.to_csv(csv_path, index=False)
    print(f"Saved results to: {csv_path}")


def build_pairwise_role_mapping_with_edge_list_old(all_edges, edge_role_mapping,cfg):
    pairwise_role_mapping = defaultdict(lambda: defaultdict(set))
    edge_list = set()  # Use set to avoid duplicates

    for hyperedge in all_edges:
        he_set = frozenset(hyperedge)
        role_map = edge_role_mapping.get(he_set, {})
        for i in range(len(hyperedge)):
            for j in range(i + 1, len(hyperedge)):
                e1 = list(hyperedge)[i]
                e2 = list(hyperedge)[j]
                pair = frozenset([e1, e2])
                edge_list.add(pair)
                # Initialize roles for this pair if not already done

                if e1 in role_map:
                    pairwise_role_mapping[pair][e1].update(role_map[e1])
                if e2 in role_map:
                    pairwise_role_mapping[pair][e2].update(role_map[e2])

    # Convert sets to lists for cleaner output
    cleaned_role_mapping = {
        pair: {entity: sorted(list(roles)) for entity, roles in role_dict.items()}
        for pair, role_dict in pairwise_role_mapping.items()
    }

    # Convert frozensets to sorted tuples for the edge list
    cleaned_edge_list = [tuple(sorted(list(pair))) for pair in edge_list]
    print("Pairwise edge list size:", len(cleaned_edge_list))
    print('show 10 first edges:', cleaned_edge_list[:10])


    return cleaned_role_mapping, cleaned_edge_list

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

def random_walk_P_from_pairwise_hyperedges(hyperedges, edge_role_mapping, node_map, cfg):
    """
    Constructs incidence matrix R and weights W from a pairwise edge list with role-aware weighting.
    """
    m = len(hyperedges)  # Number of hyperedges (pairs)
    n = len(node_map)    # Number of nodes

    R = np.zeros((m, n))
    W = np.zeros((n, m))

    if cfg.networks.EDVW_params.EDVW:
        for i, pair in enumerate(hyperedges):
            edge_key = frozenset(pair)
            role_dict = edge_role_mapping.get(edge_key, {})

            for entity in pair:
                if entity not in node_map:
                    continue
                node_idx = node_map[entity]
                roles = role_dict.get(entity, [])
                # Convert roles to numeric values
                role_values = []
                for r in roles:
                    if r == 'From':
                        role_values.append(2)
                    elif r == 'To':
                        role_values.append(1)
                if role_values:
                    mean_role_value = np.mean(role_values)
                else:
                    mean_role_value = 1  # default if no known roles

                R[i, node_idx] = mean_role_value
                if cfg.networks.EDVW_params.W_type == 'random_uniform':
                    W[node_idx,i] = np.random.uniform(0, 1)
                elif cfg.networks.EDVW_params.W_type == 'uniform':
                    W[node_idx,i] = 1
    return random_walk_P(R, W)


def compute_topk_auc(em_scores, ef_scores):
    """
    Compute AUC on the top-|Em| highest-scored items (from Em ∪ Ef).
    Within these top-k items, measure how well Em scores are ranked above Ef.
    """
    all_scores = np.concatenate([em_scores, ef_scores])
    all_labels = np.concatenate([np.ones(len(em_scores)), np.zeros(len(ef_scores))])

    topk = len(em_scores)
    topk_indices = np.argsort(all_scores)[-topk:]

    topk_labels = all_labels[topk_indices]
    topk_scores = all_scores[topk_indices]

    if len(np.unique(topk_labels)) < 2:
        return np.nan  # AUC undefined if only one class

    return roc_auc_score(topk_labels, topk_scores)


def compute_topk_metrics(em_scores, ef_scores):
    """
    Compute ranking-based metrics on the top-|Em| scored items from Em ∪ Ef.
    
    Returns:
        dict with:
            - topk_auc: AUROC on top-K items
            - precision_at_k
            - recall_at_k
            - ndcg_at_k
            - average_precision
    """
    # Combine scores and labels
    all_scores = np.concatenate([em_scores, ef_scores])
    all_labels = np.concatenate([np.ones(len(em_scores)), np.zeros(len(ef_scores))])

    # Determine K = len(Em)
    K = len(em_scores)

    # Get top-K indices
    topk_indices = np.argsort(all_scores)[-K:][::-1]  # descending order
    topk_labels = all_labels[topk_indices]

    # --- AUC on Top-K ---
    if len(np.unique(topk_labels)) < 2:
        topk_auc = np.nan  # AUC undefined with 1 class
    else:
        topk_auc = roc_auc_score(topk_labels, all_scores[topk_indices])

    # --- Precision@K ---
    tp = np.sum(topk_labels)
    precision_at_k = tp / K

    # --- Recall@K ---
    recall_at_k = tp / len(em_scores)

    # --- NDCG@K ---
    dcg = 0.0
    for i, rel in enumerate(topk_labels):
        dcg += rel / np.log2(i + 2)  # i + 2 because index starts at 0

    # Ideal DCG (sorted top-K with all Em labels first)
    ideal_labels = np.sort(topk_labels)[::-1]
    idcg = 0.0
    for i, rel in enumerate(ideal_labels):
        idcg += rel / np.log2(i + 2)

    ndcg_at_k = dcg / idcg if idcg > 0 else 0.0

    # --- Average Precision (AP@K) ---
    precisions = []
    relevant_count = 0
    for i, rel in enumerate(topk_labels):
        if rel == 1:
            relevant_count += 1
            precisions.append(relevant_count / (i + 1))
    average_precision = np.mean(precisions) if precisions else 0.0

    return {
        'topk_auc': topk_auc,
        'precision_at_k': precision_at_k,
        'recall_at_k': recall_at_k,
        'ndcg_at_k': ndcg_at_k,
        'average_precision': average_precision
    }
def compute_precision(em_scores, ef_scores):
    """
    Custom AUC by selecting top-|Em| scored hyperlinks from Em + Ef,
    and computing proportion of Em items in top-|Em| predictions.
    """
    all_scores = np.concatenate([em_scores, ef_scores])
    labels = np.concatenate([np.ones(len(em_scores)), np.zeros(len(ef_scores))])
    
    topk = len(em_scores)
    topk_indices = np.argsort(all_scores)[-topk:]  # Top-|Em| indices

    true_positives = np.sum(labels[topk_indices])
    return true_positives / topk 

def compare_auc_metrics(results_df, dataset_name):
    """
    Plot mean AUC, Precision@K, Recall@K, NDCG@K, and Average Precision over trials
    as a function of alpha for each method:
    - hypergraph_js
    - hypergraph_js_generalized
    - pairwise_js

    Saves the plot to disk and returns grouped results.
    """
    # Explicitly extract method variants
    def extract_method_type(method):
        if method.startswith('hypergraph_js_generalized'):
            return 'hypergraph_generalized'
        elif method.startswith('hypergraph_js'):
            return 'hypergraph_js'
        elif method.startswith('pairwise'):
            return 'pairwise'
        else:
            return 'other'

    results_df['method_type'] = results_df['method'].apply(extract_method_type)

    metrics = ['auc', 'topk_auc', 'precision_at_k', 'recall_at_k', 'ndcg_at_k', 'average_precision']
    grouped = results_df.groupby(['alpha', 'method_type'])[metrics].mean().reset_index()

    # Define methods to plot
    method_labels = {
        'hypergraph_js': 'Hypergraph JS',
        'hypergraph_generalized': 'Hypergraph JS (Generalized)',
        'pairwise': 'Pairwise JS'
    }

    fig, axs = plt.subplots(2, 3, figsize=(20, 10))
    axs = axs.flatten()
    titles = [
        'Sampled AUC vs Alpha',
        'Top-K AUC vs Alpha',
        'Precision@K vs Alpha',
        'Recall@K vs Alpha',
        'NDCG@K vs Alpha',
        'Average Precision vs Alpha'
    ]
    ylabels = [
        'Mean Sampled AUC',
        'Mean Top-K AUC',
        'Mean Precision@K',
        'Mean Recall@K',
        'Mean NDCG@K',
        'Mean Average Precision'
    ]

    for i, metric in enumerate(metrics):
        pivot = grouped.pivot(index='alpha', columns='method_type', values=metric)
        for method_key, method_label in method_labels.items():
            if method_key in pivot.columns:
                axs[i].plot(
                    pivot.index, pivot[method_key],
                    marker='o', label=method_label
                )
        axs[i].set_title(titles[i])
        axs[i].set_xlabel('Alpha')
        axs[i].set_ylabel(ylabels[i])
        axs[i].legend()
        axs[i].grid(True)

    plt.tight_layout()
    save_path = f"/Users/arthurrondeau/Documents/Academic/Workspace/PhD Research/Hyper-Dynamics/experiments/Edge_Prediction_{dataset_name}.png"
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path)
    plt.show()

    return grouped



def random_walk_P_pairwise(P):
    """
    Constructs transition matrix for pairwise formulation from the transition matrix of EDVW Hypergraph.

    Args:
        P (sp.csr_matrix): Transition matrix of the hypergraph (n x n), row-stochastic

    Returns:
        P_pairwise (sp.csr_matrix): Transition matrix for pairwise random walk (n x n), row-stochastic
    """

    # Compute stationary distribution and ignore the limit matrix
    stationary, _ = compute_stationary_distribution(P, tol=1e-10)

    # Convert stationary distribution into a diagonal sparse matrix
    D_pi = sp.diags(stationary)

    # Compute W = diag(pi) @ P  (still sparse)
    W = D_pi.dot(P)

    # Normalize rows: W[i, j] = pi_i * P[i, j], then row-normalize
    row_sums = np.array(W.sum(axis=1)).flatten()
    inv_row_sums = np.reciprocal(row_sums, where=row_sums != 0)

    # Create diagonal matrix for inverse row sums
    D_inv = sp.diags(inv_row_sums)

    # Final normalized transition matrix
    P_pairwise = D_inv.dot(W)

    return P_pairwise

