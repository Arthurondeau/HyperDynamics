import hydra
from omegaconf import DictConfig
from src.hypergraph_generation import generate_hypergraph
import xgi
from scripts.markov_models.markov_models_pipeline import run_MSM


@hydra.main(config_path="../../conf", config_name="defaults", version_base="1.1")
def main(cfg: DictConfig):
    """
    Entry point for the full hyperedge prediction evaluation pipeline.
    This executes the random-walk based link prediction evaluation as described.
    """
    print("=" * 60)
    print("SYNTHETIC HYPERGRAPH OVERVIEW PIPELINE")
    print("=" * 60)

    # 1. Load or generate hypergraph from dataset
    Hlist, R, W, edge_role_mapping, _, _ = generate_hypergraph(cfg)
    if len(Hlist)==1:
        H = Hlist[0]
        print(f"Loaded hypergraph with {len(H.nodes)} nodes and {len(H.edges)} hyperedges.")
        # Print number of components of the hypergraph
        components = list(xgi.connected_components(H))
        print(f"Number of components in the hypergraph: {len(components)}")

    # 2. Run random walk hyperedge prediction evaluation
    # Sets parameters
    experiment_type = cfg.experiments.experiment_type
    if experiment_type == 'markov_models':
        run_MSM(
        Hlist, edge_role_mapping, cfg,
        num_folds=cfg['experiments'][experiment_type]['params']['num_folds'], ratio_split=cfg['experiments'][experiment_type]['params']['ratio_split'],
        walk_type=cfg.experiments[experiment_type]['params']['walk_type'],
        experiment_type = experiment_type,
        seeds=cfg['experiments'][experiment_type]['params']['folds_seeds'],
    )
    else:
        raise ValueError(f"Experiment type '{experiment_type}' is not recognized or not implemented.")



if __name__ == "__main__":
    main()