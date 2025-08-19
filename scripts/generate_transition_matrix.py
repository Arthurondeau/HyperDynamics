import hydra
from omegaconf import DictConfig
from src.hypergraph_generation import generate_hypergraph
from generate_transition_matrix_pipeline import compute_transition_matrix
import xgi

@hydra.main(config_path="../conf", config_name="defaults", version_base="1.1")
def main(cfg: DictConfig):
    """
    Check weither the hypergraph random walk can be reduced to a random walk on an undirected graph. 
    """
    print("=" * 60)
    print("HYPERGRAPH MARKOV CHAIN REVERSIBILITY CHECKING PIPELINE")
    print("=" * 60)

    # 1. Load or generate hypergraph from dataset
    H, R, W, edge_role_mapping, node_map, edge_ID_mapping = generate_hypergraph(cfg)
    print(f"Loaded hypergraph with {len(H.nodes)} nodes and {len(H.edges)} hyperedges.")
    print(H.nodes)
    # Print number of components of the hypergraph
    components = list(xgi.connected_components(H))
    print(f"Number of components in the hypergraph: {len(components)}")
    
    # 2. Run Check of MC hypergraph reversibility
    
    experiment_type = cfg.experiments.experiment_type


    compute_transition_matrix(
    H, edge_role_mapping, edge_ID_mapping, cfg, num_trials=cfg['experiments'][experiment_type]['params']['num_trials'],seeds = cfg['experiments'][experiment_type]['params']['trials_seeds'],
    )
    
if __name__ == "__main__":
    main()