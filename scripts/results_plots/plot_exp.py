import hydra
from omegaconf import DictConfig
from plot_exp_pipeline import process_msm_timescales_and_gaps

@hydra.main(config_path="../../conf", config_name="defaults", version_base="1.1")
def main(cfg: DictConfig):
    """
    Entry point for the full hyperedge prediction evaluation pipeline.
    This executes the random-walk based link prediction evaluation as described.
    """

    plot_type = cfg.results_viz.PLOT_TYPE
    print("=" * 60)
    print("PLOTS OF THE RESULTS")
    print("=" * 60)
    print(f"PLOT TYPE: {plot_type}")
    print("=" * 60)
    # 2. Run random walk hyperedge prediction diagnostic
    
    if plot_type == 'markov_models':
        process_msm_timescales_and_gaps(input_csv_path=cfg['results_viz'][plot_type]['markov_data_path'],fig_path_gap=cfg['results_viz'][plot_type]['Figure4']['fig_path'],fig_path_split_vs_gap=cfg['results_viz'][plot_type]['Figure4']['fig_path_split_vs_gap'],
                                        converged_csv_out=cfg["results_viz"][plot_type]['Figure4']['logs_path'],splits_map=cfg['results_viz'][plot_type]['Figure5']['splits_map'], specific_splits_csv_out=cfg['results_viz'][plot_type]['Figure5']['logs_path'],
                                        fig_path_specific=cfg['results_viz'][plot_type]['Figure5']['fig_path'],
                                        cv_threshold=cfg['results_viz'][plot_type]['Figure4']['cv_threshold'], window_size=cfg['results_viz'][plot_type]['Figure4']['window_size'])
        


if __name__ == "__main__":
    main()