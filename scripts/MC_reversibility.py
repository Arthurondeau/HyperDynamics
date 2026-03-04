import hydra
from omegaconf import DictConfig
from src.hypergraph_generation import generate_hypergraph
from MC_reversibility_pipeline import check_MC_hypergraph_reversibility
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
    Hlist, R, W, edge_role_mapping, node_map, edge_ID_mapping = generate_hypergraph(cfg)
   
    # 2. Run Check of MC hypergraph reversibility 
    experiment_type = cfg.experiments.experiment_type


    check_MC_hypergraph_reversibility(
    Hlist, edge_role_mapping, edge_ID_mapping, cfg, num_trials=cfg['experiments'][experiment_type]['params']['num_folds'],seeds = cfg['experiments'][experiment_type]['params']['folds_seeds']
    )
    
if __name__ == "__main__":
    main()