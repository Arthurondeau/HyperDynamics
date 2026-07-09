import hydra
from omegaconf import DictConfig
from src.hypergraph_generation import generate_hypergraph
import xgi
import numpy as np
from scripts.HMM.HMM_pipeline import run_HMM_MLE, run_cables_HMM, run_HMM_MLE_Emp


@hydra.main(config_path="../../conf", config_name="defaults", version_base="1.1")
def main(cfg: DictConfig):
    experiment_type = cfg.experiments.experiment_type
    rng = np.random.default_rng()
    if experiment_type == 'HMM_MLE':
        Hlist, R, W, edge_role_mapping, _, _ = generate_hypergraph(cfg)

        run_HMM_MLE(
            Hlist, 
            edge_role_mapping, 
            cfg,
            experiment_type = experiment_type,
            seeds = rng.integers(1,100,1).tolist()
        )

    elif experiment_type == 'Empirical_HMM_MLE':
        if cfg['experiments'][experiment_type]['type'] == 'football':
            run_HMM_MLE_Emp(
            cfg,
            experiment_type = experiment_type,
            seeds = rng.integers(1,100,5).tolist()

        )
        elif cfg['experiments'][experiment_type]['type'] == 'cables':
            run_cables_HMM(
            cfg,
            experiment_type = experiment_type,
        )       
          
    else:
        raise ValueError(f"Experiment type '{experiment_type}' is not recognized or not implemented.")



if __name__ == "__main__":
    main()