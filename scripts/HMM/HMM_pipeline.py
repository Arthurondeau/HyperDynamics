# Full implementation of the corrected and complete EDVW-based random walk prediction pipeline
# Includes strict connectivity-preserving Em sampling and Ef validity checks

from concurrent.futures import ProcessPoolExecutor
from src.utils.NMC_utils import true_params_from_RW, generate_trajectories_from_STB, generate_trajectories_fast
from src.utils.edvw_canon import build_maps, canonicalize_edge_list
from src.utils.statsbomb.statsbomb_faster_HMM_SB import train_and_visualize_hmm, train_and_visualize_hmm_gt,build_raw_traj_per_formation, get_team_trajectories
from src.utils.utils import random_walk_P_from_hyperedges
import numpy as np
from pathlib import Path
from collections import Counter
import json
from omegaconf import OmegaConf

def run_HMM_MLE(H, edge_role_mapping, cfg, experiment_type, seeds=None):
    """
    Orchestrates the parallel execution of HMM trials.
    Unpacks the configuration here to prevent pickling complex DictConfigs.
    """

    raw_params = cfg.experiments[experiment_type]['params']
    params = OmegaConf.to_container(raw_params, resolve=True)
    
    K_states   = params.get('K')
    K_range    = params.get('K_range')
    K_step     = params.get('K_step')
    n_iter_hmm = params.get('n_iter_hmm')
    n_iter_sb  = params.get('n_iter_sb')
    lr_T       = params.get('lr_T')
    lr_S       = params.get('lr_S')
    lam_S      = params.get('lam_S')
    lam_T      = params.get('lam_T')
    walk_len   = params.get('walk_length')
    walk_type  = params.get('walk_type')
    p_stay     = params.get('p_stay')
    N_walks    = params['N_walks']
    val_ratio  = params.get('val_ratio')
    test_ratio = params.get('test_ratio')
    n_folds    = params.get('n_folds')
    hmm_eval_every = params.get('hmm_eval_every')
    hmm_patience = params.get('hmm_patience')
    hmm_val_tol = params.get('hmm_val_tol')
    sb_eval_every = params.get('sb_eval_every')
    sb_patience = params.get('sb_patience')
    sb_val_tol = params.get('sb_val_tol')


    raw_save_path = Path(cfg.experiments[experiment_type]['output_path'])
    if raw_save_path.name.isdigit():
        base_save_path = raw_save_path.parent
    else:
        base_save_path = raw_save_path

    all_results = []
    
    with ProcessPoolExecutor() as executor:
        futures = []
        for seed in seeds:
            seed_save_path = base_save_path / str(seed)
            seed_save_path.mkdir(parents=True, exist_ok=True)
            
            trial_params = {
                "seed": seed,
                "K_states": K_states,
                "K_range": K_range,
                "K_step": K_step,
                "n_iter_hmm": n_iter_hmm,
                "n_iter_sb": n_iter_sb,
                "lr_T": lr_T,
                "lr_S": lr_S,
                "lam_S": lam_S,
                "lam_T": lam_T,
                "val_ratio": val_ratio,
                "test_ratio": test_ratio,
                "n_folds": n_folds,
                "walk_type": walk_type,
                "p_stay": p_stay,
                "walk_length": walk_len,
                "N_walks": N_walks,
                "hmm_eval_every": hmm_eval_every,
                "hmm_patience": hmm_patience,
                "hmm_val_tol": hmm_val_tol,
                "sb_eval_every": sb_eval_every,
                "sb_patience": sb_patience,
                "sb_val_tol": sb_val_tol,


            }

            # Save parameters logs 
            param_file_path = seed_save_path / "experiment_parameters.json"
            with open(param_file_path, "w") as f:
                json.dump(trial_params, f, indent=4)
            

            future = executor.submit(
                single_trial_HMM_MLE__splits, 
                H=H,
                edge_role_mapping=edge_role_mapping, 
                seed=seed, 
                K=K_states,
                K_range=K_range,
                K_step=K_step,
                n_iter_hmm=n_iter_hmm,
                n_iter_sb=n_iter_sb,
                lr_T=lr_T,
                lr_S=lr_S,
                lam_S=lam_S,
                lam_T=lam_T,
                val_ratio=val_ratio,
                n_folds=n_folds,
                walk_type=walk_type,
                p_stay=p_stay,
                walk_length=walk_len,
                N_walks=N_walks,
                hmm_eval_every=hmm_eval_every,
                hmm_patience=hmm_patience,
                hmm_val_tol=hmm_val_tol,
                sb_eval_every=sb_eval_every,
                sb_patience=sb_patience,
                sb_val_tol=sb_val_tol,
                save_path=str(seed_save_path),
                cfg=cfg,
            )
            futures.append(future)
        
        for future in futures:
            try:
                result = future.result() 
                all_results.append(result)
            except Exception as e:
                print(f"Process failed with error: {e}")


def run_HMM_MLE_Emp(cfg, experiment_type, seeds=None):
    """
    Orchestrates the parallel execution of HMM trials.
    Unpacks the configuration here to prevent pickling complex DictConfigs.
    """


    raw_params = cfg.experiments[experiment_type]['params']
    params = OmegaConf.to_container(raw_params, resolve=True)
    min_length = params.get('min_length')
    max_length = params.get('max_length')
    K_states   = params.get('K')
    K_range    = params.get('K_range')
    K_step     = params.get('K_step')
    n_iter_hmm = params.get('n_iter_hmm')
    n_iter_sb  = params.get('n_iter_sb')
    lr_T       = params.get('lr_T')
    lr_S       = params.get('lr_S')
    lam_S      = params.get('lam_S')
    lam_T      = params.get('lam_T')
    val_ratio  = params.get('val_ratio')
    test_ratio = params.get('test_ratio')
    n_folds    = params.get('n_folds')
    hmm_eval_every = params.get('hmm_eval_every')
    hmm_patience = params.get('hmm_patience')
    hmm_val_tol = params.get('hmm_val_tol')
    sb_eval_every = params.get('sb_eval_every')
    sb_patience = params.get('sb_patience')
    sb_val_tol = params.get('sb_val_tol')
    target_formation = params.get('target_formation')
    use_roles = params.get('use_roles')
    max_matches = params.get('max_matches')
    target_team_name = params.get('target_team_name')
    events_folder_path = params.get('events_folder_path')



    raw_save_path = Path(cfg.experiments[experiment_type]['output_path'])
    if raw_save_path.name.isdigit():
        base_save_path = raw_save_path.parent
    else:
        base_save_path = raw_save_path

    all_results = []
    
    with ProcessPoolExecutor() as executor:
        futures = []
        for seed in seeds:
            seed_save_path = base_save_path / str(seed)
            
            seed_save_path.mkdir(parents=True, exist_ok=True)
            
            trial_params = {
                "seed": seed,
                "K_states": K_states,
                "K_range": K_range,
                "K_step": K_step,
                "n_iter_hmm": n_iter_hmm,
                "n_iter_sb": n_iter_sb,
                "lr_T": lr_T,
                "lr_S": lr_S,
                "lam_S": lam_S,
                "lam_T": lam_T,
                "val_ratio": val_ratio,
                "test_ratio": test_ratio,
                "n_folds": n_folds,
                "hmm_eval_every": hmm_eval_every,
                "hmm_patience": hmm_patience,
                "hmm_val_tol": hmm_val_tol,
                "sb_eval_every": sb_eval_every,
                "sb_patience": sb_patience,
                "sb_val_tol": sb_val_tol,
                "min_length": min_length,
                "max_length": max_length,
                "target_formation": target_formation,
                "use_roles": use_roles,
                "max_matches": max_matches,
                "target_team_name": target_team_name,
                "events_folder_path": events_folder_path,






            }

            
            param_file_path = seed_save_path / "experiment_parameters.json"
            with open(param_file_path, "w") as f:
                json.dump(trial_params, f, indent=4)
            

            future = executor.submit(
                run_football_HMM, 
                seed=seed,
                K=K_states,
                K_range=K_range,
                K_step=K_step,
                n_iter_hmm=n_iter_hmm,
                n_iter_sb=n_iter_sb,
                lr_T=lr_T,
                lr_S=lr_S,
                lam_S=lam_S,
                lam_T=lam_T,
                val_ratio=val_ratio,
                n_folds=n_folds,
                hmm_eval_every=hmm_eval_every,
                hmm_patience=hmm_patience,
                hmm_val_tol=hmm_val_tol,
                sb_eval_every=sb_eval_every,
                sb_patience=sb_patience,
                sb_val_tol=sb_val_tol,
                min_length=min_length,
                max_length=max_length,
                target_formation=target_formation,
                use_roles=use_roles,
                max_matches=max_matches,
                target_team_name=target_team_name,
                events_folder_path=events_folder_path,
                save_path=str(seed_save_path),
            )
            futures.append(future)
        
        # Collect results
        for future in futures:
            try:
                result = future.result() 
                all_results.append(result)
            except Exception as e:
                print(f"Process failed with error: {e}")




### SYNTHETIC PROCESSES AND HYPERGRAPH 

def single_trial_HMM_MLE__splits(
    H, edge_role_mapping, seed,
    K, K_range, K_step, n_iter_hmm, n_iter_sb, lr_T, lr_S, lam_S, lam_T, 
    val_ratio, n_folds, sb_eval_every, sb_patience,
    sb_val_tol, hmm_eval_every, hmm_patience, hmm_val_tol,
    walk_type, p_stay, walk_length, N_walks, save_path, cfg,
):
    """
    Worker function executed in parallel for each seed.
    Receives only explicit, primitive parameters.
    """
    import os # Import here to handle jobslist
    import xgi
    from pathlib import Path
    
    save_path = Path(save_path)
    save_path.mkdir(parents=True, exist_ok=True)

    for split_idx, H_split in enumerate(H):
        if split_idx == 0:
            print(f"\n=== Processing Split {split_idx} | Seed {seed} ===")

            Eo = H_split.edges.members()
            ##### Sanity checks ##### 
            Heo = xgi.Hypergraph()
            Heo.add_edges_from(Eo)
            N = len(Heo.nodes)
            
            components = list(xgi.connected_components(Heo))
            if len(components) > 1:
                raise ValueError(f"Hypergraph Eo is not connected. Components: {len(components)}")

            all_edges = [list(Heo.edges.members(e)) for e in Heo.edges]
            duplicates = [item for item, count in Counter(map(frozenset, all_edges)).items() if count > 1]
            if duplicates:
                raise ValueError(f"Eo contains duplicate hyperedges: {duplicates}.")
            if any(len(e) == 0 for e in all_edges):
                raise ValueError("Eo contains empty hyperedges.")
            if any(len(e) == 1 for e in all_edges):
                raise ValueError("Eo contains singleton hyperedges.")
            
            ### Build the edge map and node map #### 
            Eo = canonicalize_edge_list(Eo)    
            edge_map, node_map = build_maps(Eo)

            print("Generating Random Walk Matrices R and W...")
            # Assuming cfg was only used to pass ratio_split or similar inside this function previously.
            # If random_walk_P_from_hyperedges requires a cfg, you must refactor it to accept primitives too.
            _ , R, W  = random_walk_P_from_hyperedges(Eo, edge_role_mapping, node_map, edge_map, cfg)

            V = len(node_map)

            if walk_type == "NMC":
                S, B, T = true_params_from_RW(W, R, p_stay)
                raw_traj = generate_trajectories_from_STB(S,B,T,V,K=walk_length,N=N_walks)
        
            if walk_type =="mc2":
                raw_traj = generate_trajectories_fast(W, R, N_walks, K, node_map, cfg, walk_type, p_stay, seed)
            
            #S,B,T = make_fake_hmm_gt(n_vertices=15)

            np.save(os.path.join(save_path, "S.npy"), S)
            np.save(os.path.join(save_path, "B.npy"), B)
            np.save(os.path.join(save_path, "T.npy"), T)
            

            # 1. Execute Visualization using the explicitly passed parameters
            train_and_visualize_hmm_gt(
                R=R, 
                hmm_gt = (S,B,T),
                trajectories=raw_traj,
                node_map=node_map, 
                val_ratio=val_ratio,
                n_folds=n_folds,  
                n_iter_hmm=n_iter_hmm,
                n_iter_sb=n_iter_sb, 
                lr_T=lr_T,
                lr_S=lr_S,
                lam_S=lam_S, 
                lam_T=lam_T,
                K=np.sort(np.append(np.arange(K_range[0],K_range[1],K_step),2)), 
                seed=seed, 
                save_path=str(save_path),
                sb_eval_every=sb_eval_every,
                sb_patience=sb_patience,
                sb_val_tol=sb_val_tol,
                hmm_eval_every=hmm_eval_every,
                hmm_patience=hmm_patience,
                hmm_val_tol=hmm_val_tol,

            )

    return {"seed": seed, "status": "completed"}



    
### EMPIRICAL FOOTBALL TRAJECTORIES ### 

def run_football_HMM(
    seed: int,
    K: int,
    K_range: list,        
    K_step: int,
    n_iter_hmm: int,
    n_iter_sb: int,
    lr_T: float,
    lr_S: float,
    lam_S: float,
    lam_T: float,
    val_ratio: float,
    n_folds: int,
    hmm_eval_every: int,
    hmm_patience: int,
    hmm_val_tol: float,
    sb_eval_every: int,
    sb_patience: int,
    sb_val_tol: float,
    min_length: int,
    max_length: int,
    target_team_name: None,
    events_folder_path: str,
    use_roles: bool,
    target_formation: int,
    max_matches: int,
    save_path: str,
    ):


    save_path = Path(save_path)
    save_path.mkdir(parents=True, exist_ok=True)

    passes_trajectories, node_map, _ = get_team_trajectories(
        target_team_name=target_team_name,
        events_folder_path=events_folder_path,
        use_roles=use_roles,
        target_formation=target_formation,
        max_matches=max_matches,
        min_length=min_length,
        max_length=max_length
    )
    print(f"Total unique players found: {len(node_map)}")
    # Extract unique formations and convert to a standard Python list
    unique_formations = passes_trajectories['formation'].unique().tolist()

    print("Unique formations scraped:", unique_formations)
    for i, trajectory in enumerate(passes_trajectories['player_trajectory'].head(5)):
        print(f"Trajectory {i+1}:")
        print(trajectory)
        print("-" * 40)


    
    # 1. Generate the raw count tensors (propagators) up to lag K=5
    raw_traj, _  = build_raw_traj_per_formation(
        trajectory_df=passes_trajectories,
        node_map=node_map,
        target_team=target_team_name
    )
    

    ## DEPRECATED 
    #full_markovian_validation_pipeline(raw_traj=raw_traj,N=N,K_max=K_max, max_n=11,save_path=save_path,chosen_tau=[1])
    print("Observed Trajectories computed")
    
    
    print("saving node map dictionnary")

    with open(str(save_path) + "node_map.json", "w") as file:
        # Use json.dump() to write the dictionary to the file
        json.dump(node_map, file, indent=4)
    
    K = np.sort(np.append(np.arange(K_range[0],K_range[1],K_step),[4,2,6]))
    # 1. Execute Visualization using the explicitly passed parameters
    train_and_visualize_hmm(
        R=None, 
        trajectories=raw_traj,
        node_map=node_map, 
        val_ratio=val_ratio,
        n_folds=n_folds,  
        n_iter_hmm=n_iter_hmm,
        n_iter_sb=n_iter_sb, 
        lr_T=lr_T,
        lr_S=lr_S,
        lam_S=lam_S, 
        lam_T=lam_T,
        K=K,
        seed=seed, 
        save_path=str(save_path),
        sb_eval_every=sb_eval_every,
        sb_patience=sb_patience,
        sb_val_tol=sb_val_tol,
        hmm_eval_every=hmm_eval_every,
        hmm_patience=hmm_patience,
        hmm_val_tol=hmm_val_tol,

    )
    





def make_fake_hmm_gt(n_vertices, K_fake=1, seed=42):
    """
    Builds placeholder (S, B, T) matrices to pass as hmm_gt when there is
    no real ground truth available (e.g. empirical data). Shapes match
    what a real fitted HMM would produce, so downstream code (BIC
    computation, log-likelihood evaluation, param counting) runs without
    special-casing -- but the values themselves are meaningless (uniform),
    so any resulting "GT" row's log-likelihood/BIC should be treated as
    a placeholder, not a real result.

    S: (n_vertices, K_fake), rows sum to 1 (uniform over K_fake states)
    B: (K_fake, n_vertices), rows sum to 1 (uniform over n_vertices)
    T: (K_fake, K_fake), rows sum to 1

    Default K_fake=1 collapses the "model" to a single trivial state,
    which also makes n_params_gt as small as possible (1 state -> no real
    transition structure), keeping its BIC contribution minimal/inert
    rather than competitive-looking.
    """
    rng = np.random.default_rng(seed)

    S = np.full((n_vertices, K_fake), 1.0 / K_fake)
    B = np.full((K_fake, n_vertices), 1.0 / n_vertices)
    T = np.full((K_fake, K_fake), 1.0 / K_fake)

    return (S, B, T)