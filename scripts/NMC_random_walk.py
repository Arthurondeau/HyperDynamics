import hydra
from omegaconf import DictConfig
from src.hypergraph_generation import generate_hypergraph
import xgi
from NMC_random_walk_pipeline import plot_auc_difference_phase_portrait_parallel_by_size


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
    
    if experiment_type == 'Non_MC_RW_edge_prediction_intervals':
    
        intervals = []
        for low, high in cfg['experiments'][experiment_type]['params']['hyperedges_intervals']:
            if isinstance(high, str) and high.lower() == 'inf':
                high = float('inf')
            intervals.append((low, high))

        plot_auc_difference_phase_portrait_parallel_by_size(
        H, edge_role_mapping, edge_ID_mapping, cfg,
        k_range=cfg['experiments'][experiment_type]['params']['K_max_range'], k_step=cfg['experiments'][experiment_type]['params']['k_step'],
        num_trials=cfg['experiments'][experiment_type]['params']['num_trials'], lam=cfg['experiments'][experiment_type]['params']['lambda'],
        size_bins=intervals, N_walks = cfg['experiments'][experiment_type]['params']['N_walks'],seeds=cfg['experiments'][experiment_type]['params']['trials_seeds'],
        ratio_split=cfg['experiments'][experiment_type]['params']['ratio_split'],
    )
    else:
        raise ValueError(f"Experiment type '{experiment_type}' is not recognized or not implemented.")



if __name__ == "__main__":
    main()