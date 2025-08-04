import hydra
from omegaconf import DictConfig
from src.dataset_generation import generate_dataset
from src.hypergraph_generation import generate_hypergraph
from src.utils.utils import random_walk_P
from hyperedge_experiment import run_random_walk_score_experiment,run_random_walk_score_experiment_AUC_kscores, run_random_walk_pairwise_experiment
import xgi
from run_hyperedge_prediction import run_random_walk_score
from edge_prediction_pipeline import run_random_walk_score_v2, run_random_walk_score_v2_pairwise, run_random_walk_score_comparison, inspect_dataset, plot_auc_difference_phase_portrait,test_convergence_LRW, test_convergence_LRW_parallelized, plot_auc_difference_phase_portrait_parallel,plot_auc_difference_phase_portrait_parallel_by_size

from src.utils.hypergraph_utils import extract_subgraph, extract_subgraph_from_nodes


@hydra.main(config_path="../conf", config_name="defaults", version_base="1.1")
def main(cfg: DictConfig):
    """
    Entry point for the full hyperedge prediction evaluation pipeline.
    This executes the random-walk based link prediction evaluation as described.
    """
    print("=" * 60)
    print("HYPEREDGE PREDICTION PIPELINE - RANDOM WALK EXPERIMENT")
    print("=" * 60)

    # 1. Load or generate hypergraph from dataset
    H, R, W, edge_role_mapping, node_map, edge_ID_mapping = generate_hypergraph(cfg)
    print(f"Loaded hypergraph with {len(H.nodes)} nodes and {len(H.edges)} hyperedges.")

    # Print number of components of the hypergraph
    components = list(xgi.connected_components(H))
    print(f"Number of components in the hypergraph: {len(components)}")

    """
    # 2. Generate Subgraph if needed
    if cfg.networks.subgraph:
        H, edge_role_mapping, node_map = extract_subgraph_from_nodes(H,edge_roles_mapping=edge_role_mapping,ratio=cfg.networks.subgraph_size)
        print(f"Extracted subgraph with {len(H.nodes)} nodes and {len(H.edges)} hyperedges.")
    """
    # 2. Run random walk hyperedge prediction evaluation
        # Sets parameters
    experiment_type = cfg.experiments.experiment_type


    if experiment_type == 'Edge_Prediction':
        results_df = plot_auc_difference_phase_portrait_parallel(H, edge_role_mapping, edge_ID_mapping, cfg,
        alpha_value=cfg['experiments'][experiment_type]['params']['alpha'], k_range=cfg['experiments'][experiment_type]['params']['k_range'], k_step=cfg['experiments'][experiment_type]['params']['k_step'],
        num_trials=cfg['experiments'][experiment_type]['params']['num_trials'], lam=cfg['experiments'][experiment_type]['params']['lambda'])
    
    elif experiment_type == 'Edge_Prediction_intervals':
    
        intervals = []
        for low, high in cfg['experiments'][experiment_type]['params']['hyperedges_intervals']:
            if isinstance(high, str) and high.lower() == 'inf':
                high = float('inf')
            intervals.append((low, high))

        plot_auc_difference_phase_portrait_parallel_by_size(
        H, edge_role_mapping, edge_ID_mapping, cfg,
        alpha_value=cfg['experiments'][experiment_type]['params']['alpha'], k_range=cfg['experiments'][experiment_type]['params']['k_range'], k_step=cfg['experiments'][experiment_type]['params']['k_step'],
        num_trials=cfg['experiments'][experiment_type]['params']['num_trials'], lam=cfg['experiments'][experiment_type]['params']['lambda'],
        size_bins=intervals
    )
    



if __name__ == "__main__":
    main()