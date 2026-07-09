import random
import numpy as np
from src.utils.utils import (
    generate_connected_Em_Eo_split_from_H_list,
    random_walk_P_from_hyperedges,
    compute_EDVW_Hyper_P,
    compute_clique_P,
    )
from src.utils.MC_utils import compute_stationary_distribution, check_sequence_convergence, min_steps_to_convergence, compute_mixing_time
from generate_transition_matrix_pipeline import single_trial_check
from collections import defaultdict
import xgi 
from omegaconf import DictConfig
import scipy.sparse as sp
from typing import List, Tuple, Optional
from src.utils.edvw_canon import build_maps, canonicalize_edge_list
from collections import Counter
from tqdm import tqdm
import traceback
import  os
import pandas as pd

def check_MC_hypergraph_graph_convergence(H, 
    edge_role_mapping, 
    cfg,
    num_folds,
    ratio_split,
    seeds: Optional[List[int]] = None
    ):
    """
    Determine the minimal number of steps for the random walk on hypergraph and graph to converge toward the stationnary distribution.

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

    splits = generate_connected_Em_Eo_split_from_H_list(H, num_folds=num_folds, ratio=ratio_split,seeds=seeds,cfg=cfg)
    
    # RESET per-bin trials
    min_steps_list = []
    size_range = None

    with ProcessPoolExecutor() as executor:
        futures = [
            executor.submit(
                single_trial_check_splits, split,
                edge_role_mapping, cfg,
                size_range,           
                trial=trial           
            )
            for trial, split in enumerate(splits)
        ]
        for future in as_completed(futures):
            try:
                result = future.result()
            except Exception as e:
                print(f"[WARN] A trial failed: {e}")
                tqdm.write("".join(traceback.format_exc()))
                continue
            if result is not None:
                min_steps_list.append(result)






def single_trial_check_splits(split_list, edge_role_mapping, cfg, size_range, trial):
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
    dataset_name = cfg['networks']['dataset_name']
    experiment_type = cfg.experiments.experiment_type
    save_dir = cfg['experiments'][experiment_type]['output_dir'] + '/trial_00' + str(trial) + '/'
    os.makedirs(save_dir, exist_ok=True)
    # Iterate over the list of splits
    for split_idx, split in enumerate(split_list):
        print(f"\n=== Processing Trial {trial} | Split {split_idx} ===")
        
        Eo, Em = split

        ##### Sanity checks ##### 
        Heo = xgi.Hypergraph()
        Heo.add_edges_from(Eo)

        ## Check connectivity of Eo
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

        ## Check for duplicate edges in Eo
        all_edges = [list(Heo.edges.members(e)) for e in Heo.edges]
        duplicates = [item for item, count in Counter(map(frozenset, all_edges)).items() if count > 1]
        if duplicates:
            raise ValueError(
                f"Hypergraph Eo contains duplicate hyperedges: {duplicates}. "
                "This is not allowed."
            )
        ## Check that non edge is empty
        if any(len(e) == 0 for e in all_edges):
            raise ValueError("Eo_raw contains empty hyperedges. This is not allowed.")
        
        
        ### Build the edge map and node map #### 
        Eo = canonicalize_edge_list(Eo)    
        edge_map, node_map = build_maps(Eo)
        Em = canonicalize_edge_list(Em)

        if not Em:
            print(f"Warning: No edges in Em for Split {split_idx} match size range. Skipping.")
            continue

        print('Generating Random Walk Matrices R and W')
        ### HYPERWALK ###
        
        # Note: Recalculating R, W on the fly for the clique projection if needed
        _ , R, W  = random_walk_P_from_hyperedges(Eo, edge_role_mapping, node_map, edge_map, cfg)

        if cfg.experiments[experiment_type]['loading_NMC_RW']:
            print('Loading Non-Markovian transition matrix for Hyperwalk')    
            # Load P_steps_hyper (Fixed path)
            P_steps_hyper = np.load(os.path.join(cfg['experiments'][experiment_type]['non_markov_P_Path'], 'trial_00' + str(trial) + '/' + 'matrix.npy'))
        else: 
            print('Generating Non-Markovian transition matrix for Hyperwalk')
            P, _, _, _, _, _, _ = single_trial_check(Eo_raw=Eo, edge_role_mapping=edge_role_mapping,cfg=cfg)
            P_steps_hyper = P

        print('Computing EDVW transition matrices')
        ### EDVW HYPERGRAPH ### 
        P_EDVW_Hyper = compute_EDVW_Hyper_P(R,W)
        P_EDVW_Hyper = sp.csr_matrix(P_EDVW_Hyper)

        print('Computing EDVW CLIQUE transition matrices')
        ### EDVW CLIQUE GRAPH ###
        P_EDVW_clique = compute_clique_P(R,W)
        P_EDVW_clique = sp.csr_matrix(P_EDVW_clique)

        # Compute the stationary distribution
        print('Computing stationary distribution for EDVW Hypergraph MC')
        pi_clique, Pn = compute_stationary_distribution(P_EDVW_clique, tol=cfg['experiments'][experiment_type]['params']['tol'])
        print('Computing stationary distribution for EDVW Clique MC')
        pi_hyper, Pn = compute_stationary_distribution(P_EDVW_Hyper, tol=cfg['experiments'][experiment_type]['params']['tol'])
        # Check Convergence of the Markov Chain
        print('Checking convergence for EDVW Clique MC')
        MC_Clique_min_step = min_steps_to_convergence(P_EDVW_clique, pi_clique, tolerance=cfg['experiments'][experiment_type]['params']['tol'])
        print('Checking convergence for EDVW Hypergraph MC')
        MC_Hyper_min_step = min_steps_to_convergence(P_EDVW_Hyper, pi_hyper, tolerance=cfg['experiments'][experiment_type]['params']['tol'])
        print('Checking convergence for Non-Markovian Hypergraph MC')
        NMC_convergence_step, diff_history = check_sequence_convergence(P_steps_hyper, tolerance=cfg['experiments'][experiment_type]['params']['tol'])


        ## Checking mixing time
        mixing_time_clique = compute_mixing_time(P_EDVW_clique, pi_clique)
        mixing_time_hyper = compute_mixing_time(P_EDVW_Hyper, pi_hyper)
        
        results = {
            'trial': trial,
            'split_idx': split_idx,
            'MC_Clique_min_step': MC_Clique_min_step,
            'MC_Hyper_min_step': MC_Hyper_min_step,
            'NMC_convergence_step': NMC_convergence_step, 
            'mixing_time_clique': mixing_time_clique,
            'mixing_time_hyper': mixing_time_hyper,       
            }
        ## Save results as csv
        save_path = os.path.join(save_dir, f'split_{split_idx}_convergence_results.csv')
        df = pd.DataFrame([results])
        df.to_csv(save_path, index=False)
    return 

