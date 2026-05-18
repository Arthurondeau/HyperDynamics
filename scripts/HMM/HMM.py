import hydra
from omegaconf import DictConfig
from src.hypergraph_generation import generate_hypergraph
import xgi
from scripts.HMM.HMM_pipeline import run_HMM_MLE, run_Emp_HMM_MLE, run_Emp_Messaging_HMM_MLE, HMM_KEGG, run_football_HMM, run_cables_HMM


@hydra.main(config_path="../../conf", config_name="defaults", version_base="1.1")
def main(cfg: DictConfig):
    experiment_type = cfg.experiments.experiment_type
    hmm_params = cfg['experiments'][experiment_type]['params']

    if experiment_type == 'HMM_MLE':
        Hlist, R, W, edge_role_mapping, _, _ = generate_hypergraph(cfg)
        
        # Validation: Check components for the first hypergraph in the list
        if len(Hlist) >= 1:
            H = Hlist[0]
            print(f"Loaded hypergraph with {len(H.nodes)} nodes and {len(H.edges)} hyperedges.")
            components = list(xgi.connected_components(H))
            print(f"Number of components: {len(components)}")

        run_HMM_MLE(
            Hlist, 
            edge_role_mapping, 
            cfg,
            experiment_type = experiment_type,
            seeds        = hmm_params['folds_seeds']
        )

    elif experiment_type == 'Empirical_HMM_MLE':
        if cfg['experiments'][experiment_type]['type'] == 'football':
            run_football_HMM(
            cfg,
            experiment_type = experiment_type,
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