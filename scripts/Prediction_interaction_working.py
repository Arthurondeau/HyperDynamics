import hydra
from omegaconf import DictConfig
from src.hypergraph_generation import generate_hypergraph
import xgi
from Prediction_interactions_pipeline_working import run_hyperedge_prediction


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

    # 2. Run random walk hyperedge prediction evaluation
    # Sets parameters
    experiment_type = cfg.experiments.experiment_type
    
    if experiment_type == 'prediction_interactions_intervals':
    
        intervals = []
        if cfg['experiments'][experiment_type]['params']['hyperedges_intervals'] is not None:
            for low, high in cfg['experiments'][experiment_type]['params']['hyperedges_intervals']:
                if isinstance(high, str) and high.lower() == 'inf':
                    high = float('inf')
                intervals.append((low, high))
        else :
            intervals = None

        run_hyperedge_prediction(
        H, edge_role_mapping, edge_ID_mapping, cfg,
        k_range=cfg['experiments'][experiment_type]['params']['K_max_range'], k_step=cfg['experiments'][experiment_type]['params']['k_step'],
        num_trials=cfg['experiments'][experiment_type]['params']['num_trials'], ratio_split=cfg['experiments'][experiment_type]['params']['ratio_split'],
        size_bins=intervals, seeds=cfg['experiments'][experiment_type]['params']['trials_seeds'],
    )
    else:
        raise ValueError(f"Experiment type '{experiment_type}' is not recognized or not implemented.")



if __name__ == "__main__":
    main()