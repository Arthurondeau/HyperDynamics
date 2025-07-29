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


def generate_connected_Em_Eo_split_from_H(H: xgi.Hypergraph, num_trials=10, ratio=0.2, seed=42, max_attempts=1000):
    """
    Generate Em and Eo sets from a hypergraph by removing a portion of hyperedges to form Em,
    and retaining the rest in Eo, ensuring Eo is fully connected.

    Args:
        H (xgi.Hypergraph): Original hypergraph
        num_trials (int): Number of valid splits to return
        ratio (float): Proportion of hyperedges to remove for Em
        seed (int): Random seed for reproducibility
        max_attempts (int): Maximum number of attempts to find valid splits

    Returns:
        all_splits (list of tuples): List of (Eo_edges, Em_edges) where each edge list contains node sets
    """
    random.seed(seed)
    np.random.seed(seed)

    edge_ids = list(H.edges)
    all_splits = []
    attempts = 0

    while len(all_splits) < num_trials and attempts < max_attempts:
        attempts += 1
        print(f"Attempt {attempts}: Trying to generate valid split...")

        # Sample Em edges by ID
        num_to_remove = int(len(edge_ids) * ratio)
        Em_ids = set(random.sample(edge_ids, num_to_remove))

        # Create Eo as a copy of H and remove Em
        H_Eo = H.copy()
        H_Eo.remove_edges_from(Em_ids)

        components = list(xgi.connected_components(H_Eo))
        if len(components) == 1:
            Em_edges = [H.edges.members(eid) for eid in Em_ids]
            Eo_edges = [H_Eo.edges.members(eid) for eid in H_Eo.edges]

            print(f"✅ Valid split #{len(all_splits)+1}: Eo has {len(Eo_edges)} edges, Em has {len(Em_edges)} edges.")
            all_splits.append((Eo_edges, Em_edges))
        else:
            print(f"❌ Eo not connected after removal. Found {len(components)} components. Trying again...")

    if len(all_splits) < num_trials:
        print(f"⚠️ Only {len(all_splits)} valid splits generated after {attempts} attempts.")

    return all_splits



def generate_negative_samples(Em, V, original_set, alpha=0.5, lam=1):
    """
    Generate Ef such that each fake hyperedge is not in the original set.
    """
    Ef = []
    V_list = list(V)
    existing = {frozenset(e) for e in original_set}

    for e in Em:
        size = len(e)
        num_replace = int((1 - alpha) * size)
        count = 0
        attempts = 0
        while count < lam and attempts < 50:
            preserved = random.sample(e, size - num_replace)
            replaced = random.sample(list(set(V_list) - set(e)), num_replace)
            fake_edge = preserved + replaced
            if frozenset(fake_edge) not in existing:
                Ef.append(fake_edge)
                existing.add(frozenset(fake_edge))
                count += 1
            attempts += 1

    print(f"Generated {len(Ef)} fake hyperedges (Ef) from {len(Em)} Em.")
    return Ef


def compute_sampled_auc(R1, R0, num_samples=103):
    R1 = np.array(R1)
    R0 = np.array(R0)
    assert len(R1) == len(R0)
    gt = np.sum(R1 > R0)
    eq = np.sum(R1 == R0)
    auc = (gt + 0.5 * eq) / len(R1)
    return auc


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


def random_walk_P_from_hyperedges(hyperedges, node_set, edge_role_mapping, node_map, cfg):
    m = len(hyperedges)
    n = len(node_set)
    R = np.zeros([m, n])
    W = np.zeros([n, m])

    for i, hyperedge in enumerate(hyperedges):
        for entity in hyperedge:
            if entity not in node_map:
                continue
            direction = edge_role_mapping[frozenset(hyperedge)].get(entity, 'From')
            idx = node_map[entity]
            R[i, idx] = 2 if 'To' in direction else 1
            W[idx, i] = 1

    P = random_walk_P(R, W)
    print(f"Random walk transition matrix P has shape {P.shape} and {np.sum(P == 0)} zero entries.")
    return power_converge(P, max_iter=100, tol=1e-6)


def run_random_walk_score(H, R, W, edge_role_mapping, node_map, cfg,
                                     alpha_values=[0.2, 0.5, 0.8], num_trials=1,
                                     lam=1, K=10, num_auc_samples=103):
    all_results = []
    all_edges = [list(H.edges.members(e)) for e in H.edges if len(H.edges.members(e)) > 1]
    V = set(H.nodes)

    #splits = generate_connected_Em_Eo_split(all_edges, num_trials=num_trials, ratio=0.1)
    splits = generate_connected_Em_Eo_split_from_H(H, num_trials=num_trials, ratio=0.1)
    for alpha in alpha_values:
        print(f"\nRunning experiments for alpha = {alpha}")
        for trial_id, (Eo, Em) in enumerate(splits):
            print(f"Trial {trial_id + 1}: computing scores...")
            Ef = generate_negative_samples(Em, V, all_edges, alpha=alpha, lam=lam)
            Ec = Em + Ef

            S = score_walk_matrix(random_walk_P_from_hyperedges(all_edges, V, edge_role_mapping, node_map, cfg), K=K)
            scores_dict = compute_hyperedge_scores(Ec, S, node_map, methods=cfg.edge_prediction.score_methods)

            for method, score_array in scores_dict.items():
                scores_em = np.array(score_array[:len(Em)])
                scores_ef = np.array(score_array[len(Em):])
                #remove Zero scores
                scores_em = scores_em[scores_em != 0]
                scores_ef = scores_ef[scores_ef != 0]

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
