import hydra
from omegaconf import DictConfig
from src.hypergraph_generation import generate_hypergraph
from MC_cut_off_pipeline import inspect_cut_off
import xgi

@hydra.main(config_path="../../conf", config_name="defaults", version_base="1.1")
def main(cfg: DictConfig):
    """
    Check weither the hypergraph random walk can be reduced to a random walk on an undirected graph. 
    """
    print("=" * 60)
    print("HYPERGRAPH MARKOV CHAIN CUT OFF PIPELINE")
    print("=" * 60)

    # 1. Load or generate hypergraph from dataset
    Hlist, R, W, edge_role_mapping, _, _ = generate_hypergraph(cfg)
    if len(Hlist)==1:
        H = Hlist[0]
        print(f"Loaded hypergraph with {len(H.nodes)} nodes and {len(H.edges)} hyperedges.")
        # Print number of components of the hypergraph
        components = list(xgi.connected_components(H))
        print(f"Number of components in the hypergraph: {len(components)}")

    # 2. Run Check of MC hypergraph reversibility
    
    experiment_type = cfg.experiments.experiment_type
    if experiment_type != 'MC_cut_off':
        raise ValueError(f"Experiment type '{experiment_type}' is not recognized or not implemented.")
    
    dt_history_all_splits = inspect_cut_off(
        Hlist, edge_role_mapping, cfg,
        num_folds=cfg['experiments'][experiment_type]['params']['num_folds'], ratio_split=cfg['experiments'][experiment_type]['params']['ratio_split'],
        seeds=cfg['experiments'][experiment_type]['params']['folds_seeds'],
    )
    
    
if __name__ == "__main__":
    main()