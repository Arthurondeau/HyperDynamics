import hydra
from omegaconf import DictConfig
from src.hypergraph_generation import generate_hypergraph
import xgi
from diagnostic_TASK2_pipeline import run_diagnostic_TASK_2, run_diagnostic_phase_diagram, run_size_influence, run_coherence_length, run_compare_datasets


@hydra.main(config_path="../../conf", config_name="defaults", version_base="1.1")
def main(cfg: DictConfig):
    """
    Entry point for the full hyperedge prediction evaluation pipeline.
    This executes the random-walk based link prediction evaluation as described.
    """

    diagnostics_type = cfg.diagnostics.diagnostics_type
    print("=" * 60)
    print("HYPEREDGE PREDICTION DIAGNOSTIC")
    print("=" * 60)
    print(f"DIAGNOSTIC TYPE: {diagnostics_type}")
    print("=" * 60)
    print(f"Datasets: {cfg['diagnostics'][diagnostics_type]['datasets']}")
    # 2. Run random walk hyperedge prediction diagnostic
    
    if diagnostics_type == 'TASK_2':
        run_diagnostic_TASK_2(cfg)

    elif diagnostics_type == 'Phase_diagram':
        run_diagnostic_phase_diagram(cfg)

    elif diagnostics_type == 'size_influence':
        run_size_influence(cfg)
    
    elif diagnostics_type == 'coherence_length':
        run_coherence_length(cfg)

    elif diagnostics_type == 'compare_datasets':
        run_compare_datasets(cfg)

    else:
        raise ValueError(f"Diagnostics type '{diagnostics_type}' is not recognized or not implemented.")
        


if __name__ == "__main__":
    main()