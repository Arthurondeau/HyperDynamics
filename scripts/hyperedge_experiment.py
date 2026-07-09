# --- Utility Functions for Hyperedge Prediction Experiment ---
import random
import numpy as np
import torch
from itertools import combinations
from sklearn.metrics import roc_auc_score, f1_score
from src.utils.utils import score_walk_matrix, compute_hyperedge_scores, compute_AUC_U_test, random_walk_P, compute_pairwise_hyperedge_scores
import pandas as pd


def generate_observed_missing_splits(hyperedges, num_trials=10, ratio=0.9, seed=42):
    """
    Generate observed and missing splits from the original hyperedges.
    """
    random.seed(seed)
    np.random.seed(seed)
    splits = []

    for trial in range(num_trials):
        indices = np.arange(len(hyperedges))
        np.random.shuffle(indices)
        cutoff = int(ratio * len(hyperedges))
        Eo_indices = indices[:cutoff]
        Em_indices = indices[cutoff:]

        Eo = [hyperedges[i] for i in Eo_indices]
        Em = [hyperedges[i] for i in Em_indices]
        splits.append((Eo, Em))

    return splits


def generate_negative_samples_from_missing(Em, V, alpha=0.5, lam=3):
    """
    Generate negative samples Ef from missing hyperedges Em.
    """
    Ef = []
    V_list = list(V)

    for e in Em:
        size = len(e)
        num_replace = int((1 - alpha) * size)
        for _ in range(lam):
            preserved = random.sample(e, size - num_replace)
            replaced = random.sample(list(set(V_list) - set(e)), num_replace)
            fake_edge = preserved + replaced
            Ef.append(fake_edge)

    return Ef


def filter_hyperedges_without_Eo_nodes_old(Em, Eo):
    """
    Filter out Em hyperedges that contain nodes not present in any Eo hyperedge.
    """
    print('len raw Em:', len(Em))
    Eo_nodes = set()
    for edge in Eo:
        Eo_nodes.update(edge)

    filtered_Em = [e for e in Em if set(e).issubset(Eo_nodes)]
    print('len filtered Em:', len(filtered_Em))
    return filtered_Em

import xgi

def filter_hyperedges_without_Eo_nodes(Em, Eo):
    """
    Filter out Em hyperedges that contain nodes not connected to any nodes in Eo.
    That is, exclude hyperedges where any node is not in the largest connected component of Eo.
    """
    print('len raw Em:', len(Em))

    # Build a hypergraph from Eo
    H_Eo = xgi.Hypergraph()
    H_Eo.add_edges_from(Eo)

    # Identify connected components
    components = list(xgi.connected_components(H_Eo))
    if not components:
        print("⚠️ No connected components found in Eo!")
        return []

    # Keep only the largest connected component
    largest_cc = max(components, key=len)
    connected_nodes = set(largest_cc)

    # Filter Em: keep only those where all nodes are in the connected component
    filtered_Em = [e for e in Em if set(e).issubset(connected_nodes)]

    print('len filtered Em:', len(filtered_Em))
    return filtered_Em


import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score, f1_score

# --- Main Experiment Function ---
def run_random_walk_score_experiment_AUC_kscores(H, R, W, edge_role_mapping, node_map, cfg, alpha_values=[0.2,0.3,0.4, 0.5, 0.8], num_trials=10, lam=3, K=50):
    """
    Run full experiment using random walk based scoring over multiple trials and alpha values.
    """
    all_results = []

    all_edges = [list(H.edges.members(e)) for e in H.edges if len(H.edges.members(e)) > 1]
    V = set(H.nodes)

    for alpha in alpha_values:
        print(f"\nRunning experiments for \u03b1 = {alpha}")
        splits = generate_observed_missing_splits(all_edges, num_trials=num_trials)

        for trial_id, (Eo, Em_raw) in enumerate(splits):
            Em = filter_hyperedges_without_Eo_nodes(Em_raw, Eo)
            Ef = generate_negative_samples_from_missing(Em, V, alpha=alpha, lam=lam)

            Ec = Em + Ef
            labels = np.array([1] * len(Em) + [0] * len(Ef))
            topk = len(Em)

            # Compute score matrix via random walk
            P = score_walk_matrix(random_walk_P_from_hyperedges(Eo, V, edge_role_mapping, node_map, cfg), K=K)
            # Compute scores for candidate hyperedges using selected methods
            scores_dict = compute_hyperedge_scores(Ec, P, node_map, methods=cfg.edge_prediction.score_methods)
            print(f"[Trial {trial_id+1}/10] \u03b1 = {alpha}, Eo: {len(Eo)}, Em: {len(Em)}, Ef: {len(Ef)}")
            print(('scores_dict:', scores_dict))
            for method, score_array in scores_dict.items():
                if len(score_array) == 0:
                    print(f"[Trial {trial_id+1}/10] Method: {method} — No valid scores")
                    continue

                top_indices = torch.topk(torch.tensor(score_array), k=topk).indices.numpy()
                pred_labels = np.zeros_like(score_array)
                pred_labels[top_indices] = 1

                auc = roc_auc_score(labels, score_array)
                f1 = f1_score(labels, pred_labels)

                print(f"[Trial {trial_id+1}/10] Method: {method} — AUC: {auc:.4f}, F1: {f1:.4f}")
                all_results.append({
                    'trial': trial_id,
                    'alpha': alpha,
                    'method': method,
                    'auc': auc,
                    'f1': f1
                })

    results_df = pd.DataFrame(all_results)
    return results_df


def compute_sampled_auc(R1, R0, num_samples=103):
    """Approximate AUC from pairwise comparisons between R1 and R0."""
    R1 = np.array(R1)
    R0 = np.array(R0)
    assert len(R1) == len(R0)

    gt = np.sum(R1 > R0)
    eq = np.sum(R1 == R0)
    auc = (gt + 0.5 * eq) / len(R1)
    return auc




def run_random_walk_score_experiment(H, R, W, edge_role_mapping, node_map, cfg, alpha_values=[0.2, 0.5, 0.8], num_trials=50, lam=3, K=10, num_auc_samples=103):
    """
    Run experiment using sampled pairwise AUC as defined in Eq. 11 of your reference.
    """
    all_results = []

    all_edges = [list(H.edges.members(e)) for e in H.edges if len(H.edges.members(e)) > 1]
    V = set(H.nodes)
    P = random_walk_P_from_hyperedges(all_edges, V, edge_role_mapping, node_map, cfg)

    Pk = power_converge(P, max_iter=100, tol=1e-6)

    for alpha in alpha_values:
        print(f"\nRunning experiments for \u03b1 = {alpha}")
        splits = generate_observed_missing_splits(all_edges, num_trials=num_trials)

        for trial_id, (Eo, Em_raw) in enumerate(splits):
            Em = filter_hyperedges_without_Eo_nodes(Em_raw, Eo)
            Ef = generate_negative_samples_from_missing(Em, V, alpha=alpha, lam=lam)

            Ec = Em + Ef
            labels = np.array([1] * len(Em) + [0] * len(Ef))

            # Compute transition matrix and scores
            S = score_walk_matrix(random_walk_P_from_hyperedges(all_edges, V, edge_role_mapping, node_map, cfg), K=K)
            #S = score_walk_matrix(P, K=K)
            print("P stats:", np.min(S), np.max(S), np.mean(S), np.std(S))

            scores_dict = compute_hyperedge_scores(Ec, S, node_map, methods=cfg.edge_prediction.score_methods)

            # Separate scores for Em and Ef
            for method, score_array in scores_dict.items():
                score_array = np.array(score_array)
                scores_em = score_array[:len(Em)]
                scores_ef = score_array[len(Em):]

                if len(scores_em) == 0 or len(scores_ef) == 0:
                    print(f"[Trial {trial_id+1}/10] Method: {method} — Empty Em or Ef scores")
                    continue

                # Sample 103 from each side
                print('scores_em:', scores_em)
                print('scores_ef:', scores_ef)
                size_em = len(scores_em)
                size_ef = len(scores_ef)
                sample_size = min(num_auc_samples, size_em, size_ef)

                sample_em = np.random.choice(scores_em, size=sample_size, replace=False)
                sample_ef = np.random.choice(scores_ef, size=sample_size, replace=False)

                auc = compute_sampled_auc(sample_em, sample_ef)

                print(f"[Trial {trial_id+1}/10] Method: {method} — Sampled AUC: {auc:.4f}")
                all_results.append({
                    'trial': trial_id,
                    'alpha': alpha,
                    'method': method,
                    'auc': auc,
                    'f1': None  # not applicable in sampled setting
                })

    results_df = pd.DataFrame(all_results)
    return results_df

def run_random_walk_pairwise_experiment(H, R, W, edge_role_mapping, node_map, cfg, alpha_values=[0.2, 0.5, 0.8], num_trials=50, lam=3, K=50, num_auc_samples=103):
    """
    Run experiment using sampled pairwise AUC as defined in Eq. 11 of your reference.
    """
    all_results = []

    all_edges = [list(H.edges.members(e)) for e in H.edges if len(H.edges.members(e)) > 1]
    V = set(H.nodes)
    for alpha in alpha_values:
        print(f"\nRunning experiments for \u03b1 = {alpha}")
        splits = generate_observed_missing_splits(all_edges, num_trials=num_trials)

        for trial_id, (Eo, Em_raw) in enumerate(splits):
            Em = filter_hyperedges_without_Eo_nodes(Em_raw, Eo)
            Ef = generate_negative_samples_from_missing(Em, V, alpha=alpha, lam=lam)

            Ec = Em + Ef
            labels = np.array([1] * len(Em) + [0] * len(Ef))

            # Compute transition matrix and scores
            pairwise_edge_role_mapping, Eo = build_pairwise_role_mapping_with_edge_list(Eo, edge_role_mapping)

            P = score_walk_matrix(random_walk_P_from_pairwise_hyperedges(Eo, V, edge_role_mapping, node_map, cfg), K=K)
            print("P stats:", np.min(P), np.max(P), np.mean(P), np.std(P))

            scores_dict = compute_pairwise_hyperedge_scores(Ec, P, pairwise_edge_role_mapping, methods='js')
            # Separate scores for Em and Ef
            for method, score_array in scores_dict.items():
                score_array = np.array(score_array)
                scores_em = score_array[:len(Em)]
                scores_ef = score_array[len(Em):]

                if len(scores_em) == 0 or len(scores_ef) == 0:
                    print(f"[Trial {trial_id+1}/10] Method: {method} — Empty Em or Ef scores")
                    continue

                # Sample 103 from each side
                size_em = len(scores_em)
                size_ef = len(scores_ef)
                sample_size = min(num_auc_samples, size_em, size_ef)

                sample_em = np.random.choice(scores_em, size=sample_size, replace=False)
                sample_ef = np.random.choice(scores_ef, size=sample_size, replace=False)

                auc = compute_sampled_auc(sample_em, sample_ef)

                print(f"[Trial {trial_id+1}/10] Method: {method} — Sampled AUC: {auc:.4f}")
                all_results.append({
                    'trial': trial_id,
                    'alpha': alpha,
                    'method': method,
                    'auc': auc,
                    'f1': None  # not applicable in sampled setting
                })

    results_df = pd.DataFrame(all_results)
    return results_df


# You need to define this method properly based on your incidence construction pipeline
def random_walk_P_from_hyperedges(hyperedges, node_set, edge_role_mapping, node_map, cfg):
    """
    Placeholder: constructs incidence matrix R and weights W from edge list.
    Replace with your full incidence matrix construction.
    """
    # Compute Transition Matrix for Random Walk on EDVW Hypergraph
    m = len(hyperedges)  # Number of hyperedges
    n = len(node_set)  # Number of nodes

    if cfg.networks.EDVW_params.EDVW == True:
        R = np.zeros([m, n])
        W = np.zeros([n, m]) 
        for i, hyperedge in enumerate(hyperedges):
            for j, entity in enumerate(hyperedge):
                direction = edge_role_mapping[frozenset(hyperedge)][entity]
                if entity in node_set:
                    node_index = node_map[entity]
                    if 'To' in direction:
                        R[i, node_index] = 2
                    else:
                        R[i, node_index] = 1
                if cfg.networks.EDVW_params.W_type == 'random_uniform':
                    W[node_index,i] = np.random.uniform(0, 1)
                elif cfg.networks.EDVW_params.W_type == 'uniform':
                    W[node_index,i] = 1
    P = random_walk_P(R, W)
    Pk = power_converge(P, max_iter=100, tol=1e-6)
    print("Converged transition matrix Pk stats:", np.min(Pk), np.max(Pk), np.mean(Pk), np.std(Pk))
    print("Number of zeros in Pk:", np.sum(Pk == 0))
    print("Number of non-zeros in Pk:", np.sum(Pk != 0))
    return P

import numpy as np

def random_walk_P_from_pairwise_hyperedges(hyperedges, node_set, edge_role_mapping, node_map, cfg):
    """
    Constructs incidence matrix R and weights W from a pairwise edge list with role-aware weighting.
    """
    m = len(hyperedges)  # Number of hyperedges (pairs)
    n = len(node_set)    # Number of nodes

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
                        role_values.append(1)
                    elif r == 'To':
                        role_values.append(2)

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


from collections import defaultdict

def build_pairwise_role_mapping_with_edge_list(all_edges, edge_role_mapping):
    pairwise_role_mapping = defaultdict(lambda: defaultdict(set))
    edge_list = set()  # Use set to avoid duplicates

    for hyperedge in all_edges:
        he_set = frozenset(hyperedge)
        role_map = edge_role_mapping.get(he_set, {})

        for i in range(len(hyperedge)):
            for j in range(i + 1, len(hyperedge)):
                e1 = hyperedge[i]
                e2 = hyperedge[j]
                pair = frozenset([e1, e2])
                edge_list.add(pair)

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

    return cleaned_role_mapping, cleaned_edge_list




import numpy as np

def compute_nonadjacency_matrix(hyperedges, node_list):
    """
    Compute NxN matrix with:
    - 0 if node_i and node_j are connected via at least one hyperedge,
    - 1 otherwise.

    Parameters:
    -----------
    hyperedges : list of list
        Each inner list contains the nodes in a hyperedge.
    node_list : list
        List of all nodes in the graph (defines the order of rows/columns).

    Returns:
    --------
    numpy.ndarray
        NxN matrix with 0s for connected node pairs, 1s for unconnected.
    """
    N = len(node_list)
    node_index = {node: i for i, node in enumerate(node_list)}
    
    adj = np.ones((N, N), dtype=int)  # Start with all 1s (unconnected)
    np.fill_diagonal(adj, 0)  # Optional: nodes are not disconnected from themselves
    
    for hyperedge in hyperedges:
        indices = [node_index[node] for node in hyperedge if node in node_index]
        for i in indices:
            for j in indices:
                if i != j:
                    adj[i, j] = 0  # Mark as connected

    return adj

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