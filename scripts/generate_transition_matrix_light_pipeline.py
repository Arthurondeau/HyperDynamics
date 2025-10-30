import random
import numpy as np
from src.utils.utils import (
    random_walk_P,
    generate_connected_Em_Eo_split_from_H,
    generate_connected_Em_Eo_split_from_H_old,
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
    build_pairwise_role_mapping_with_edge_list,
)
from concurrent.futures import ProcessPoolExecutor, as_completed

from src.utils.MC_utils import (
    compute_stationary_distribution,
    check_detailed_balance,
    analyze_detailed_balance,
    analyze_detailed_balance_results_set,
    check_irreducible,
    has_self_loop,
    is_row_stochastic,
)
from src.utils.NMC_utils import (
    simulate_random_walks_hyperwalk,
    step_distributions_from_paths,
    plot_zero_evolution,
    aggregate_P_steps_no_start_with_progress,
)
from collections import defaultdict
import xgi
from omegaconf import DictConfig
import scipy.sparse as sp
from collections import Counter
import matplotlib.pyplot as plt
import os
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import numpy as np
import gc


def compute_transition_matrix(
    H: xgi.hypergraph,
    edge_role_mapping: dict,
    edge_ID_mapping: dict,
    cfg: DictConfig,
    num_trials: int = 10,
    seeds: list = None,
):
    import os, gc
    from pathlib import Path
    from concurrent.futures import ProcessPoolExecutor, as_completed

    experiment_type = cfg.experiments.experiment_type
    splits, _ = generate_connected_Em_Eo_split_from_H_old(
        H,
        num_trials=num_trials,
        ratio=cfg["experiments"][experiment_type]["params"]["ratio_split"],
        seeds=seeds,
    )

    base_dir = Path(cfg["experiments"][experiment_type]["output_dir"])
    base_dir.mkdir(parents=True, exist_ok=True)

    max_workers = max(1, (os.cpu_count() or 2) - 1)
    max_inflight = max_workers * 2

    trial_counter = 0
    inflight = set()

    with ProcessPoolExecutor(max_workers=max_workers) as executor:
        for Eo_raw, _ in splits:
            fut = executor.submit(
                single_trial_check,
                Eo_raw,
                edge_role_mapping,
                edge_ID_mapping,
                cfg,
                trial_counter,
                base_dir / f"trial_{trial_counter:03d}",
            )
            fut._trial_idx = trial_counter
            inflight.add(fut)
            trial_counter += 1

            if len(inflight) >= max_inflight:
                done = next(as_completed(inflight))
                inflight.remove(done)
                _ = done.result()
                gc.collect()

        for done in as_completed(inflight):
            _ = done.result()
            gc.collect()

    print(f"Saved {trial_counter} matrices under: {base_dir}")


def single_trial_check_olds(Eo_raw, edge_role_mapping, edge_ID_mapping, cfg, trial_idx, trial_dir
):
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

    experiment_type = cfg.experiments.experiment_type
    trial_dir = Path(trial_dir)
    trial_dir.mkdir(parents=True, exist_ok=True)
    # Check that the subset Eo_raw is connected

    Heo = xgi.Hypergraph()
    Heo.add_edges_from(Eo_raw)

    ##### Sanity checks #####

    # Print number of components of the hypergraph
    components = list(xgi.connected_components(Heo))
    if len(components) > 1:
        raise ValueError(
            f"Hypergraph Eo is not connected. Number of components: {len(components)}"
        )
    all_edges = [list(Heo.edges.members(e)) for e in Heo.edges]

    duplicates = [
        item for item, count in Counter(map(frozenset, all_edges)).items() if count > 1
    ]
    if duplicates:
        raise ValueError(
            f"Hypergraph Eo contains duplicate hyperedges: {duplicates}. "
            "This is not allowed."
        )
    # check that non edge is empty
    if any(len(e) == 0 for e in all_edges):
        raise ValueError("Eo_raw contains empty hyperedges. This is not allowed.")

    """ DEPRECATED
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

    if cfg["experiments"][experiment_type]["walk_type"] == "markov":
        # EDVW Hypergraph
        P_hyper, R, W = random_walk_P_from_hyperedges(
            Eo_raw, edge_role_mapping, node_map, edge_map, cfg
        )

        # Clique Graph
        P_clique = compute_clique_P(R, W)
        # Check if the transition matrices are equal
        result = compare_matrices(P_clique, P_hyper, tol=1e-10)
        print(f"Pairwise and Hypergraph transition matrices are equal: {result}")
    else:
        V = len(node_map)
        # HyperWalk

        R, W = compute_R_W_EDVW(
            Eo_raw, edge_role_mapping, node_map, edge_map, cfg, normalized=False
        )
        # Parameters
        K = cfg["experiments"][experiment_type]["params"]["walk_length"]
        N_walks = cfg["experiments"][experiment_type]["params"]["N_walks"]
        # Keep lists of paths per start node
        vertex_paths_by_start_hyperwalk = defaultdict(list)
        edge_paths_by_start_hyperwalk = defaultdict(list)

        # Use ≤ CPU-count workers, give each worker many walks
        max_workers = max(1, os.cpu_count() or 1)
        n_workers = min(max_workers, N_walks)

        # Distribute N_walks across workers as evenly as possible
        per_worker = [N_walks // n_workers] * n_workers
        for i in range(N_walks % n_workers):
            per_worker[i] += 1
        per_worker = [n for n in per_worker if n > 0]

        base_seed = 42  # set None if you don't care about reproducibility

        with ProcessPoolExecutor(max_workers=n_workers) as executor:
            futures = [
                executor.submit(
                    simulate_random_walks_hyperwalk,
                    W,
                    R,
                    node_map,
                    K=K,
                    N=n_i,  # << many walks per worker
                    seed=(None if base_seed is None else base_seed + 9973 * i),
                    # progress should be False inside simulate to avoid TQDM contention
                )
                for i, n_i in enumerate(per_worker)
            ]

            for future in as_completed(futures):
                try:
                    paths_vertex, paths_edge = future.result()
                except Exception as e:
                    print(f"[WARN] A trial failed: {e}")
                    continue

                # Merge results
                for k, paths in paths_vertex.items():
                    vertex_paths_by_start_hyperwalk[k].extend(paths)
                for k, paths in paths_edge.items():
                    edge_paths_by_start_hyperwalk[k].extend(paths)

        P_hyper = step_distributions_from_paths(
            vertex_paths_by_start_hyperwalk,
            V,
            cfg["experiments"][experiment_type]["params"]["walk_length"],
        )

    if cfg["experiments"][experiment_type]["architecture"] == "hypergraph":
        P = P_hyper
    else:
        P = P_clique

    # save the matrix P
    # save only the results (no paths)
    np.save(trial_dir / "P.npy", P)   # (K, V, V)
    np.save(trial_dir / "R.npy", R)
    np.save(trial_dir / "W.npy", W)
    return {"trial_idx": trial_idx, "ok": True}


from math import ceil
from tqdm import tqdm
import numpy as np
import xgi
from pathlib import Path
from collections import Counter
from math import ceil
from pathlib import Path
from collections import Counter
import numpy as np
import xgi
from tqdm import tqdm
from math import ceil
from pathlib import Path
from collections import Counter
import numpy as np
import xgi
from tqdm import tqdm
from math import ceil
from pathlib import Path
from collections import Counter
import numpy as np
import xgi
from tqdm import tqdm
from math import ceil
from pathlib import Path
from collections import Counter
import numpy as np
import xgi
from tqdm import tqdm

def single_trial_check(Eo_raw, edge_role_mapping, edge_ID_mapping, cfg, trial_idx, trial_dir):
    """Check the reversibility / build step-wise P for each trial without keeping paths."""
    import os
    import numpy as np
    from collections import Counter, defaultdict
    from concurrent.futures import ProcessPoolExecutor, as_completed
    import xgi

    experiment_type = cfg.experiments.experiment_type
    trial_dir = Path(trial_dir)
    trial_dir.mkdir(parents=True, exist_ok=True)
    # --- Heo + sanity checks ---
    Heo = xgi.Hypergraph()
    Heo.add_edges_from(Eo_raw)

    components = list(xgi.connected_components(Heo))
    if len(components) > 1:
        raise ValueError(f"Hypergraph Eo is not connected. Number of components: {len(components)}")

    all_edges = [list(Heo.edges.members(e)) for e in Heo.edges]
    duplicates = [it for it, c in Counter(map(frozenset, all_edges)).items() if c > 1]
    if duplicates:
        raise ValueError(f"Hypergraph Eo contains duplicate hyperedges: {duplicates}. This is not allowed.")
    if any(len(e) == 0 for e in all_edges):
        raise ValueError("Eo_raw contains empty hyperedges. This is not allowed.")

    # --- stable maps ---
    def stable_key_edge(x): return (len(x), tuple(sorted(map(str, x))))
    edges_sorted = sorted(all_edges, key=stable_key_edge)
    edge_map = {frozenset(edge): i for i, edge in enumerate(edges_sorted)}

    def stable_key_node(x): return (type(x).__name__, str(x))
    nodes_sorted = sorted(list(Heo.nodes), key=stable_key_node)
    node_map = {node: i for i, node in enumerate(nodes_sorted)}

    # --- walk branches ---
    if cfg['experiments'][experiment_type]['walk_type'] == 'markov':
        # EDVW Hypergraph
        P_hyper, R, W = random_walk_P_from_hyperedges(
            Eo_raw, edge_role_mapping, node_map, edge_map, cfg
        )
        # Clique Graph
        P_clique = compute_clique_P(R, W)
        # Check if the transition matrices are equal
        result = compare_matrices(P_clique, P_hyper, tol=1e-10)
        print(f"Pairwise and Hypergraph transition matrices are equal: {result}")

    else:
        # -------- NON-MARKOV: stream paths into (K,V,V) counts; don't keep paths --------
        V = len(node_map)
        R, W = compute_R_W_EDVW(
            Eo_raw, edge_role_mapping, node_map, edge_map, cfg, normalized=False
        )

        K = cfg['experiments'][experiment_type]['params']['walk_length']
        N_walks = cfg['experiments'][experiment_type]['params']['N_walks']

        # Step-wise transition COUNTS tensor: counts_steps[t, i, j]
        counts_steps = np.zeros((K, V, V), dtype=np.int64)

        # Parallel walks, give each worker many walks
        max_workers = max(1, os.cpu_count() or 1)
        n_workers = min(max_workers, N_walks)
        per_worker = [N_walks // n_workers] * n_workers
        for i in range(N_walks % n_workers):
            per_worker[i] += 1
        per_worker = [n for n in per_worker if n > 0]

        base_seed = 42  # set None if you don't need reproducibility

        with ProcessPoolExecutor(max_workers=n_workers) as executor:
            futures = [
                executor.submit(
                    simulate_random_walks_hyperwalk,
                    W, R, node_map,
                    K=K, N=n_i,
                    seed=(None if base_seed is None else base_seed + 9973*i),
                )
                for i, n_i in enumerate(per_worker)
            ]

            for future in as_completed(futures):
                try:
                    paths_vertex, paths_edge = future.result()
                except Exception as e:
                    print(f"[WARN] A trial failed: {e}")
                    continue

                # --- stream: update counts and DROP path data immediately ---
                for _start, path_list in paths_vertex.items():
                    for path in path_list:
                        # add i->j to counts at step t
                        # t runs 0..len(path)-2; cap at K-1
                        for t, (a, b) in enumerate(zip(path[:-1], path[1:])):
                            if t >= K:
                                break
                            counts_steps[t, a, b] += 1
                del paths_vertex, paths_edge  # free asap

        # Normalize per step to row-stochastic P (shape K,V,V)
        P_hyper = np.empty_like(counts_steps, dtype=np.float64)
        for t in range(K):
            row_sums = counts_steps[t].sum(axis=1, keepdims=True)
            P_hyper[t] = counts_steps[t]
            nz = (row_sums[:, 0] > 0)
            P_hyper[t][nz] = P_hyper[t][nz] / row_sums[nz]
            P_hyper[t][~nz] = 0.0

        # If you want a single (V,V) matrix for the last step, you can use:
        # P_hyper_last = P_hyper[K-1]

    # --- choose architecture output ---
    if cfg['experiments'][experiment_type]['architecture'] == 'hypergraph':
        P = P_hyper
    else:
        # if markov branch ran, P_clique exists; for non-markov you likely keep P_hyper
        try:
            P = P_clique
        except NameError:
            P = P_hyper  # fallback

    # save the matrix P
    # save only the results (no paths)
    np.save(trial_dir / "P.npy", P)   # (K, V, V)
    np.save(trial_dir / "R.npy", R)
    np.save(trial_dir / "W.npy", W)
    return {"trial_idx": trial_idx, "ok": True}
#######
# UTILS#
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
            replaced = random.sample(
                [v for v in V_pool if v not in preserved], num_replace
            )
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
            homogeneous = dem_count == total or rep_count == total
            ratio = (dem_count - rep_count) / total if not homogeneous else 0

        for i in range(len(hyperedge)):
            for j in range(i + 1, len(hyperedge)):
                e1 = list(hyperedge)[i]
                e2 = list(hyperedge)[j]
                pair = frozenset([e1, e2])
                edge_list.add(pair)

                if cfg.networks.dataset_name == "senate-bills":
                    for e in (e1, e2):
                        party = party_roles.get(e)
                        if not party:
                            continue
                        sign = 1 if party == "Democrat" else -1
                        weight = (
                            1
                            if total == 0 or homogeneous
                            else round(1 + sign * ratio, 4)
                        )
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
    non_neg = np.all(
        P >= -tol
    )  # allow tiny negative values due to floating point errors

    # Condition 2: Rows sum to 1
    row_sums = P.sum(axis=1)
    rows_sum_to_1 = np.all(np.abs(row_sums - 1.0) <= tol)

    diagnostics = {
        "shape": P.shape,
        "non_negative": non_neg,
        "rows_sum_to_1": rows_sum_to_1,
        "min_value": P.min(),
        "max_value": P.max(),
        "max_row_sum_error": np.max(np.abs(row_sums - 1.0)),
    }

    return non_neg and rows_sum_to_1, diagnostics
