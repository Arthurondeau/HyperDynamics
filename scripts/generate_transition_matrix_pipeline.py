import random
import numpy as np
from src.utils.utils import (
    generate_connected_Em_Eo_split_from_H_old,
    random_walk_P_from_hyperedges,
    compare_matrices,
    compute_clique_P,
    clear_gpu_memory,
)
from concurrent.futures import ProcessPoolExecutor, as_completed

from src.utils.MC_utils import compute_stationary_distribution, check_detailed_balance, analyze_detailed_balance, analyze_detailed_balance_results_set, check_irreducible, has_self_loop, is_row_stochastic
from src.utils.NMC_utils import simulate_random_walks_hyperwalk_fast,simulate_random_walks_hyperwalk_NL_fast, step_distributions_from_paths, plot_zero_evolution, aggregate_P_steps_no_start_with_progress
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
from src.utils.edvw_canon import build_maps, canonicalize_edge_list
import torch
import torch.multiprocessing as mp
from collections import defaultdict
from concurrent.futures import as_completed


def compute_transition_matrix(H: xgi.hypergraph, edge_role_mapping: dict, cfg: DictConfig, num_folds: int = 10, seeds: list = None):
    """
    Check if the hypergraph random walk can be reduced to a random walk on an undirected graph.
    This function generates Em and Eo sets from the hypergraph, check if the random walk on the hypergraph is reversible for each Eo set.
    Compute the transtion matrix for each trial and saves it to disk.
    Important note, for the non-markovian, the number of 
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

    # --- config & splits ---
    experiment_type = cfg.experiments.experiment_type
    walk_type = cfg['experiments'][experiment_type]['walk_type']
    splits = generate_connected_Em_Eo_split_from_H_old(
        H,
        num_folds=num_folds,
        ratio=cfg['experiments'][experiment_type]['params']['ratio_split'],
        seeds=seeds,cfg=cfg
    )

    # --- output dir ---
    directory = cfg['experiments'][experiment_type]['output_dir']
    base_dir = Path(directory)
    base_dir.mkdir(parents=True, exist_ok=True)

    # --- helper: save one matrix ---
    def _save_trial_matrix(trial_idx, result, base_dir: Path):
        mat, Eo, R, W, edge_role_mapping, node_map, edge_map = result
        if not isinstance(mat, np.ndarray):
            raise TypeError(f"Trial {trial_idx}: expected np.ndarray, got {type(mat)}")

        trial_dir = base_dir / f"trial_{trial_idx:03d}"
        trial_dir.mkdir(parents=True, exist_ok=True)

        out_path = trial_dir / f"matrix_{walk_type}.npy"
        Eo_path = trial_dir / "Eo.npy"
        R_path = trial_dir / "R.npy"
        W_path = trial_dir / "W.npy"
        edge_role_mapping_path = trial_dir / "edge_role_mapping.npy"
        node_map_path = trial_dir / "node_map.npy"
        edge_map_path = trial_dir / "edge_map.npy"

        out_path_parameters = trial_dir / "parameters.txt"
        # Save parameters
        with open(out_path_parameters, 'w') as f:
            f.write(f"Experiment type: {experiment_type}\n")
            f.write(f"Trial index: {trial_idx}\n")
            f.write(f"Matrix shape: {mat.shape}\n")
            f.write(f"Matrix dtype: {mat.dtype}\n")
            f.write("N_walks: {}\n".format(cfg['experiments'][experiment_type]['params']['N_walks']))
            f.write("K: {}\n".format(cfg['experiments'][experiment_type]['params']['walk_length']))
            f.write("Base seed: {}\n".format(cfg['experiments'][experiment_type]['params']['base_seed']))
            f.write("trial seed: {}\n".format(cfg['experiments'][experiment_type]['params']['folds_seeds']))
            f.write("ratio split: {}\n".format(cfg['experiments'][experiment_type]['params']['ratio_split']))
        np.save(out_path, mat)
        np.save(Eo_path,Eo)
        np.save(R_path,R)
        np.save(W_path,W)
        np.save(edge_role_mapping_path,edge_role_mapping)
        np.save(edge_map_path,edge_map)
        np.save(node_map_path,node_map)

    # --- run in bounded parallel & stream-save ---
    max_workers = max(1, (os.cpu_count() or 2) - 1)  # leave 1 core free
    max_inflight = max_workers * 2                    # small queue to bound memory

    trial_counter = 0
    inflight = set()

    with ProcessPoolExecutor(max_workers=max_workers) as executor:
        # submit with a rolling window
        for Eo, _ in splits:
            fut = executor.submit(single_trial_check, Eo, edge_role_mapping, cfg)
            fut._trial_idx = trial_counter  # attach index for saving
            inflight.add(fut)
            trial_counter += 1

            # keep the number of inflight futures bounded
            if len(inflight) >= max_inflight:
                done = next(as_completed(inflight))  # take just one to free memory
                inflight.remove(done)
                result = done.result()
                if result is not None:
                    _save_trial_matrix(done._trial_idx, result, base_dir)
                    # aggressively free memory for large arrays
                    del result
                    gc.collect()

        # drain the remainder
        for done in as_completed(inflight):
            result = done.result()
            if result is not None:
                _save_trial_matrix(done._trial_idx, result, base_dir)
                del result
                gc.collect()

    print(f"Saved {trial_counter} matrices under: {base_dir}")






def single_trial_check(Eo_raw, edge_role_mapping, cfg):
    """Check the reversibility of the MC for each trial (set of Eo)

    Args:
        Eo_raw (_type_): Set of observables hyperedges to check for reversibility.
        all_edges (_type_): _description_
        V (_type_): _description_
        edge_role_mapping (_type_): _description_
        cfg (_type_): _description_
        alpha_value (float, optional): _description_. Defaults to 0.5.
        lam (int, optional): _description_. Defaults to 1.

    Returns:
        _type_: _description_
    """
    import xgi
    #experiment_type = cfg.experiments.experiment_type
    experiment_type = 'Transition_Matrix_Generation'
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
        
    duplicates = [item for item, count in Counter(map(frozenset, all_edges)).items() if count > 1]
    if duplicates:
        raise ValueError(
            f"Hypergraph Eo contains duplicate hyperedges: {duplicates}. "
            "This is not allowed."
        )
    #check that non edge is empty
    if any(len(e) == 0 for e in all_edges):
        raise ValueError("Eo_raw contains empty hyperedges. This is not allowed.")
    if any(len(e) == 1 for e in all_edges):
        raise ValueError("Eo_raw contains singleton hyperedges. This is not allowed.")    
    ###############
    # Building maps:
    Eo_raw = canonicalize_edge_list(Eo_raw)    
    edge_map, node_map = build_maps(Eo_raw)

    if cfg['experiments'][experiment_type]['walk_type'] == 'markov':
        # EDVW Hypergraph
        P_hyper, R, W  = random_walk_P_from_hyperedges(Eo_raw, edge_role_mapping, node_map, edge_map, cfg)         ## R and W are needed for the clique projection as well. Here they are un-normalized.

        # Clique Graph 
        P_clique = compute_clique_P(R,W)

        # Check if the transition matrices are equal
        result = compare_matrices(P_clique,P_hyper,tol=1e-10)
        print(f"Pairwise and Hypergraph transition matrices are equal: {result}")

    else : 
        _, R, W  = random_walk_P_from_hyperedges(Eo_raw, edge_role_mapping, node_map, edge_map, cfg)         ## R and W are here un-normalized.

        V = len(node_map)
        # HyperWalk
        # Parameters
        K = cfg['experiments'][experiment_type]['params']['walk_length']
        N_walks = cfg['experiments'][experiment_type]['params']['N_walks']
        # Keep lists of paths per start node
        vertex_paths_by_start_hyperwalk = defaultdict(list)
        edge_paths_by_start_hyperwalk   = defaultdict(list)

        # Use ≤ CPU-count workers, give each worker many walks
        max_workers  = max(1, os.cpu_count() or 1)
        n_workers    = min(max_workers, N_walks)

        # Distribute N_walks across workers as evenly as possible
        per_worker = [N_walks // n_workers] * n_workers
        for i in range(N_walks % n_workers):
            per_worker[i] += 1
        per_worker = [n for n in per_worker if n > 0]

        base_seed = 42  # set None if you don't care about reproducibility

        walk_type = cfg['experiments'][experiment_type]['walk_type']
        if walk_type == 'non_markov_NL':
            with ProcessPoolExecutor(max_workers=n_workers) as executor:
                futures = [
                    executor.submit(
                        simulate_random_walks_hyperwalk_NL,
                        W, R, node_map,
                        K=K,
                        N=n_i,                         # << many walks per worker
                        seed=(None if base_seed is None else base_seed + 9973*i),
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
                            
        elif walk_type == 'non_markov_L':
            with ProcessPoolExecutor(max_workers=n_workers) as executor:
                futures = [
                    executor.submit(
                        simulate_random_walks_hyperwalk,
                        W, R, node_map,
                        K=K,
                        N=n_i,                         # << many walks per worker
                        seed=(None if base_seed is None else base_seed + 9973*i),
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
            cfg['experiments'][experiment_type]['params']['walk_length']
        )
        
    if cfg['experiments'][experiment_type]['architecture'] == 'hypergraph':
        P = P_hyper
    else:
        P = P_clique

    # save the matrix P 


    #return P, Eo_raw, R, W, edge_role_mapping, node_map, edge_map
    return P, None, R, W, None, node_map, edge_map



def generate_P_steps(W, R, node_map, cfg, walk_type: str):
    """
    Generates transition matrices (P_steps) for hypergraph random walks.
    Optimized for CPU via Shared Memory and Device-Agnostic cleanup.
    """
    experiment_type = 'Transition_Matrix_Generation'
    V = len(node_map)
    
    # 1. Device Setup (Ensures cleanup is ready for CUDA/MPS later)
    device = torch.device("cuda" if torch.cuda.is_available() else 
                          "mps" if torch.backends.mps.is_available() else "cpu")
    
    try:
        K = cfg['experiments'][experiment_type]['params']['walk_length']
        N_walks = cfg['experiments'][experiment_type]['params']['N_walks']
    except KeyError as e:
        raise KeyError(f"Missing required configuration key: {e}")

    # 2. Convert W and R to Shared Tensors
    W_tensor = torch.from_numpy(W).share_memory_() if not torch.is_tensor(W) else W.share_memory_()
    R_tensor = torch.from_numpy(R).share_memory_() if not torch.is_tensor(R) else R.share_memory_()

    if walk_type == 'NL':
        target_func = simulate_random_walks_hyperwalk_NL_fast
    elif walk_type == 'L':
        target_func = simulate_random_walks_hyperwalk_fast
    else:
        raise ValueError(f"Invalid walk_type '{walk_type}'. Must be 'NL' or 'L'.")

    # 3. Dynamic Load Balancing
    n_workers = max(1, os.cpu_count() or 1)
    n_tasks = n_workers * 4 
    
    walks_per_task = [N_walks // n_tasks] * n_tasks
    for i in range(N_walks % n_tasks):
        walks_per_task[i] += 1
    walks_per_task = [n for n in walks_per_task if n > 0]

    base_seed = 42
    vertex_paths_by_start_hyperwalk = defaultdict(list)
    edge_paths_by_start_hyperwalk = defaultdict(list)
    successful_trials = 0


    
    with ProcessPoolExecutor(max_workers=n_workers) as executor:
        futures = []
        for i, n_i in enumerate(walks_per_task):
            seed = None if base_seed is None else base_seed + 9973 * i
            
            futures.append(
                executor.submit(
                    target_func,
                    W_tensor, R_tensor, node_map, 
                    K=K,
                    N=n_i,
                    seed=seed
                )
            )

        for future in as_completed(futures):
            try:
                paths_vertex, paths_edge = future.result()
                successful_trials += 1
                
                # Merge results efficiently
                for k, paths in paths_vertex.items():
                    vertex_paths_by_start_hyperwalk[k].extend(paths)
                for k, paths in paths_edge.items():
                    edge_paths_by_start_hyperwalk[k].extend(paths)
                    
            except Exception as e:
                print(f"[ERROR] Worker failed during {walk_type} simulation: {e}")

    if successful_trials == 0:
        raise RuntimeError(f"All workers failed for walk_type '{walk_type}'.")

    # 5. Final Step Distribution (CPU fallback but structure allows GPU transition)
    P_hyper = step_distributions_from_paths(
        vertex_paths_by_start_hyperwalk,
        V,
        K
    )
    
    clear_gpu_memory()
        
    return P_hyper




def generate_P_steps_old_PoolExecutor(W, R, node_map, cfg, walk_type: str):
    """
    Generates transition matrices (P_steps) for hypergraph random walks.
    """
    experiment_type = 'Transition_Matrix_Generation'
    V = len(node_map)
    
    # Extract parameters
    try:
        K = cfg['experiments'][experiment_type]['params']['walk_length']
        N_walks = cfg['experiments'][experiment_type]['params']['N_walks']
    except KeyError as e:
        raise KeyError(f"Missing required configuration key: {e}")

    # Route the function based on walk_type
    if walk_type == 'NL':
        target_func = simulate_random_walks_hyperwalk_NL
    elif walk_type == 'L':
        target_func = simulate_random_walks_hyperwalk
    else:
        raise ValueError(f"Invalid walk_type '{walk_type}'. Must be 'NL' or 'L'.")

    # Worker distribution
    max_workers = max(1, os.cpu_count() or 1)
    n_workers = min(max_workers, N_walks)

    per_worker = [N_walks // n_workers] * n_workers
    for i in range(N_walks % n_workers):
        per_worker[i] += 1
    per_worker = [n for n in per_worker if n > 0]

    base_seed = 42

    vertex_paths_by_start_hyperwalk = defaultdict(list)
    edge_paths_by_start_hyperwalk = defaultdict(list)
    
    successful_trials = 0

    # Single executor block - DRY principle applied
    with ProcessPoolExecutor(max_workers=n_workers) as executor:
        futures = []
        for i, n_i in enumerate(per_worker):
            seed = None if base_seed is None else base_seed + 9973 * i
            
            # CRITICAL FIX: Ensure these positional arguments match the target_func exactly!
            futures.append(
                executor.submit(
                    target_func,
                    W, R, node_map,  # Check your parameter order here!
                    K=K,
                    N=n_i,
                    seed=seed
                )
            )

        for future in as_completed(futures):
            try:
                paths_vertex, paths_edge = future.result()
                successful_trials += 1
                
                # Merge results
                for k, paths in paths_vertex.items():
                    vertex_paths_by_start_hyperwalk[k].extend(paths)
                for k, paths in paths_edge.items():
                    edge_paths_by_start_hyperwalk[k].extend(paths)
                    
            except Exception as e:
                # Do not silently swallow. Log it aggressively.
                print(f"[ERROR] Worker failed during {walk_type} simulation. Exception: {e}")

    # Hard stop if all workers failed
    if successful_trials == 0:
        raise RuntimeError(f"All workers failed for walk_type '{walk_type}'. Aborting.")

    P_hyper = step_distributions_from_paths(
        vertex_paths_by_start_hyperwalk,
        V,
        K
    )
        
    return P_hyper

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