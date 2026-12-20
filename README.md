# HyperDynamics

Code for

> A. Rondeau, A. Barrat, R. Bouffanais, *Uncovering higher-order interactions from memory in observed dynamics*, arXiv:2610.20095.

Given sequences of visited vertices, the pipeline tests whether higher-order (group) interactions are needed to describe them, and recovers those groups if they are. It has three steps:

1. **Markovianity test.** A debiased conditional mutual information test of first-order Markovianity.
2. **Hyperedge-latent HMM.** A hidden Markov model whose hidden states are hyperedges, defined by three row-stochastic matrices:

   | Matrix | Name | Role |
   |---|---|---|
   | **S** ($\|V\| \times K$) | acceptance | probability of selecting hyperedge $e_{t+1}$ given the current vertex $v_t$ |
   | **B** ($K \times \|V\|$) | emission | probability of emitting vertex $v$ from hyperedge $e$ |
   | **T** ($K \times K$) | affinity | vertex-independent affinity between successive hyperedges (the carrier of latent memory) |

3. **Model comparison.** The HMM is compared with three pairwise baselines, using held-out log-likelihood (10-fold cross-validation, Nadeau–Bengio corrected *t*-test) and the BIC (single fit to the full dataset):
   - **SB**, the same model with a uniform T (no latent memory; a first-order chain on V);
   - **MC1** and **MC2**, first- and second-order Markov chains on V, with Laplace smoothing.

The code also fits a third-order chain (MC3). It is written to the result files but not used in the paper; see §7 to leave it out of the tables.

Two kinds of experiment are provided:

* **synthetic**: random walks sampled exactly from a known hypergraph and known (S, B, T);
* **empirical**: football event data (StatsBomb open data). Vertices are tactical roles, and each trajectory is the sequence of roles interacting with the ball during one possession.

---

## 1. Repository layout

```
conf/
  defaults.yaml                         composes the three blocks below (Hydra)
  experiments/defaults.yaml             HMM_MLE (synthetic) and Empirical_HMM_MLE (football) parameters
  networks/defaults.yaml                synthetic hypergraph generators and EDVW weights
  results_visualisation/defaults.yaml   settings of the figure/table script
scripts/HMM/
  HMM.py                                entry point of a run (Hydra)
  HMM_pipeline.py                       run_HMM_MLE (synthetic), run_HMM_MLE_Emp (football)
  generate_vec_plot.py                  figures and LaTeX tables from finished runs (never re-fits)
src/
  hypergraph_generation.py              synthetic hypergraph generation
  utils/NMC_utils.py                    trajectory generation (HMM walk, second-order walk)
  utils/statsbomb/statsbomb_faster_HMM_SB.py
                                        models, fitting (EM + Adam), cross-validation, BIC, CMI test,
                                        StatsBomb trajectory extraction
  utils/{edvw_canon,hypergraph_utils,plots_utils,utils}.py   helpers
```

## 2. Installation

```bash
git clone -b HyperDN https://github.com/Arthurondeau/HyperDynamics.git
cd HyperDynamics
conda env create -f environment.yml
conda activate HyperDN
```

* **Run every command from the repository root.** Paths in the configuration are written relative to it through `${hydra:runtime.cwd}`.
* **No GPU is needed.** Fitting uses `numba` on the CPU. `torch` is used only by the second-order walk generator (`walk_type=mc2`), which picks CUDA, MPS or the CPU automatically.
* **Seeds of one run are processed in parallel** (`ProcessPoolExecutor`), so cores and memory matter for long runs.

## 3. Data (football only)

The synthetic experiments need no data. The football experiments read the StatsBomb open data:

```bash
mkdir -p data/statsbomb
git clone --depth 1 https://github.com/statsbomb/open-data.git data/statsbomb/open-data
git -C data/statsbomb/open-data rev-parse HEAD   # record this hash with your results
```

`conf/experiments/defaults.yaml` points `events_folder_path` to the authors' server. On your machine, pass it on the command line as an absolute path, since Hydra changes the working directory of a run (§6 does this for you):

```bash
experiments.Empirical_HMM_MLE.params.events_folder_path=$PWD/data/statsbomb/open-data/data/events/
```

StatsBomb keeps adding and correcting matches, so the match and trajectory counts depend on the snapshot. Compare yours with the table in §6 before comparing any results.

## 4. How a run works

A run is one call to `scripts/HMM/HMM.py`. Every setting is a Hydra override, and the defaults are in `conf/experiments/defaults.yaml`:

* `experiments.experiment_type=HMM_MLE` runs a synthetic experiment, with parameters under `experiments.HMM_MLE.params`;
* `experiments.experiment_type=Empirical_HMM_MLE` runs a football experiment, with parameters under `experiments.Empirical_HMM_MLE.params`.

Quote list-valued overrides in the shell, e.g. `'…params.K_range=[1,36]'`.

**Seeds.** `seeds` is a list, and each seed gives one complete run in its own process and its own sub-folder `<output_path>/<seed>/`. The seed sets the trajectory sampling (synthetic runs), the fold partition and the initialisation of the fits; it is recorded in `experiment_parameters.json`. If the last folder of `output_path` is a number, that folder is ignored. The seeds used in the paper are given in the commands below.

**Grid of K.** Each run fits every K of a grid:

| Run | Grid of K |
|---|---|
| synthetic | `arange(K_range[0], K_range[1], K_step)` ∪ {1}, without 0 |
| football | `arange(K_range[0], K_range[1], K_step)` ∪ {2, 4, 6} |

The parameter `K` is written to `experiment_parameters.json` but is **not** added to the grid. Choose `K_range` and `K_step` so that the grid contains the K you want to analyse (the true K for synthetic runs, the expected K for football).

**Main parameters**

| Parameter | Meaning |
|---|---|
| `output_path` | run folder; one sub-folder per seed is created below it |
| `seeds` | list of seeds, one run each |
| `K_range`, `K_step` | grid of K (see above) |
| `n_folds` | cross-validation folds (10) |
| `n_iter_hmm`, `n_iter_sb` | maximum number of optimisation steps. Full-dataset fits (used for the BIC) always run all of them; cross-validation fits stop early on a validation split (`*_eval_every`, `*_patience`, `*_val_tol`) |
| `lr_T`, `lr_S` | Adam learning rates of T and S |
| `alpha` | Laplace smoothing of the Markov chains (0.5) |
| `N_walks` (synthetic) | trajectories per starting vertex |
| `walk_length` (synthetic) | number of transitions per trajectory (30, i.e. 31 vertices) |
| `walk_type` (synthetic) | `NMC` (exact HMM walk) or `mc2` (second-order walk, no ground-truth HMM) |
| `p_stay` (synthetic) | persistence of the latent hyperedge in the ground-truth T (0.35) |
| `target_team_name`, `target_formation` (football) | team and announced starting formation (§6) |
| `min_length`, `max_length` (football) | trajectories with fewer than 3 or more than 30 vertices are discarded |
| `own_possession_only` (football) | `False` (paper): all possessions; `True`: only the team's own possessions |

**Synthetic hypergraph.** It is selected with `networks.dataset_name`:

* `synthetic_heterogeneous_watts_strogatz_hypergraph_homogeneous`: 15 vertices and 15 hyperedges of size 4. This one is used in the main text and most of the supplement.
* `synthetic_heterogeneous_watts_strogatz_hypergraph_heterogeneous`: 15 vertices, hyperedges of sizes 2 and 3.

Their generator parameters (`n`, `min_order`, `max_order`, `k`, `l`, `p`, `seed`) can be overridden as `networks.<dataset_name>.<parameter>=…`. The hypergraph seed is 42 and does not change with the run seed.

The within-hyperedge emission weights R are set by `networks.EDVW_params.R_synth_type`:
* `normal`: main text;
* `indep`: R = 1, the "uniform R" of the supplement;
* `uniform`: R drawn from U(1, 2), which is **not** the R = 1 case;
* `bimodal`.

## 5. Synthetic experiments

Define once in your shell:

```bash
HOMO=synthetic_heterogeneous_watts_strogatz_hypergraph_homogeneous
HET=synthetic_heterogeneous_watts_strogatz_hypergraph_heterogeneous
H=experiments.HMM_MLE
RUNS='${hydra:runtime.cwd}/experiments/HMM/paper_experiments/synthetic'

run_synth () {   # run_synth <dataset> <sub-folder> [extra overrides...]
  ds=$1; out=$2; shift 2
  python scripts/HMM/HMM.py experiments.experiment_type=HMM_MLE \
    networks.dataset_name=$ds "$H.output_path=$RUNS/$out" "$@"
}
# common settings of the homogeneous experiments: seed 31, 200 walks per vertex, K grid {1, 3, ..., 23}
COMMON="$H.params.seeds=[31] $H.params.N_walks=200 $H.params.K=15 $H.params.K_range=[1,24] $H.params.K_step=2"
```

The default grid of K in the configuration (`K_range=[1,25]`, `K_step=5`) does not contain K = 15, hence the explicit grid in `COMMON`.


| Experiment (paper section) | Command |
|---|---|
| Main text, R normal | `run_synth $HOMO WS_homogeneous_R_normal/p_0.35/NMC $COMMON` |
| R = 1 (Suppl. Note 1) | `run_synth $HOMO WS_homogeneous_R_uniform/p_0.35/NMC $COMMON networks.EDVW_params.R_synth_type=indep` |
| Heterogeneous hypergraph (Suppl. Note 2) | `run_synth $HET WS_heterogeneous_R_normal/NMC $H.params.seeds=[55] $H.params.N_walks=4000 $H.params.K=30 $H.params.K_range=[1,36] $H.params.K_step=1` |
| Power analysis (Suppl. Note 3) | `run_synth $HOMO WS_homogeneous_R_normal/p_0.2/NMC $COMMON $H.params.p_stay=0.2` |
| Negative control, first order (Suppl. Note 5) | `run_synth $HOMO WS_homogeneous_R_normal/p_0/NMC $COMMON $H.params.p_stay=0` |
| Negative control, second order (Suppl. Note 5) | `run_synth $HOMO WS_homogeneous_R_normal/mc2/NMC $COMMON $H.params.walk_type=mc2 $H.params.N_walks=1000` (and once with `N_walks=200`) |

Sweeps (Suppl. Note 4):

```bash
for d in 2 3 6 10; do      # hyperedge size
  run_synth $HOMO WS_homogeneous_R_normal_size_$d/NMC $COMMON \
    networks.$HOMO.min_order=$d networks.$HOMO.max_order=$d
done
for p in 0.01 0.1 0.2 0.7 1.0; do      # rewiring probability
  run_synth $HOMO WS_homogeneous_R_normal_p$p/NMC $COMMON networks.$HOMO.p=$p
done
```

Two features of the hypergraph generator (seed 42) matter for the rewiring sweep:
* p = 0.001 (the default) and p = 0.01 give the same hypergraph.
* From p = 0.2 upwards, rewiring also shortens some hyperedges to size 3.

## 6. Football experiments

```bash
E=experiments.Empirical_HMM_MLE
FOOT='${hydra:runtime.cwd}/experiments/HMM/paper_experiments'
EVENTS=$PWD/data/statsbomb/open-data/data/events/   # absolute: Hydra changes the working directory

run_foot () {   # run_foot <team> <formation> <sub-folder> <seeds> <expected K> <n_iter> [extra overrides...]
  team=$1; form=$2; out=$3; seeds=$4; K=$5; n_iter=$6; shift 6
  python scripts/HMM/HMM.py experiments.experiment_type=Empirical_HMM_MLE \
    "$E.params.events_folder_path=$EVENTS" \
    "$E.params.target_team_name=\"$team\"" "$E.params.target_formation=$form" \
    "$E.output_path=$FOOT/$out" "$E.params.seeds=$seeds" "$E.params.K=$K" \
    "$E.params.n_iter_hmm=$n_iter" "$E.params.n_iter_sb=$n_iter" "$@"
}
```

| Dataset | Command | The run log should print |
|---|---|---|
| Bayern Munich, 3-4-2-1 / 3-5-1-1 | `run_foot "Bayern Munich" '[3421,3511]' bayern_munich/formation_3421_3511 '[69]' 4 10000 "$E.params.K_range=[1,35]"` | 7 matches, 713 trajectories, V = 23 |
| Atlético Madrid, 4-4-2 | `run_foot "Atlético Madrid" 442 atletico_madrid/formation_442 '[96]' 3 10000` | 46 matches, 5002 trajectories, V = 21 |
| Chelsea FCW, 4-1-2-2-1 / 4-2-2-1-1 / 4-1-2-1-2 | `run_foot "Chelsea FCW" '[41221,42211,41212]' chelsea_fcw/formation_41221_42211_41212 '[5]' 5 1000` | 12 matches, 1332 trajectories, V = 18 |
| Bayern Munich, all 3-line formations | `run_foot "Bayern Munich" 3 bayern_munich/formation_size_3 '[69]' 3 1000` | 9 matches, 940 trajectories, V = 21 |
| Chelsea FCW, all 3-line formations | `run_foot "Chelsea FCW" 3 chelsea_fcw/formation_size_3 '[5]' 3 1000` | 20 matches, 2235 trajectories, V = 21 |

For the multi-seed analysis of Bayern Munich (Suppl. Note 8), run the first command with the nine seeds `'[76,70,16,67,34,24,57,49,3]'` instead of `'[69]'`; they run in parallel.

The counts in the last column come from the log lines `Matches loaded`, `Total trajectories` and `Unique nodes (V)`. If yours differ, your StatsBomb snapshot differs from the paper's.

**How the trajectories are built** (`get_team_trajectories`):

* **Formation.** `target_formation` is matched against the team's announced *starting* formation:
  - a list means any of these formations;
  - an integer above 10 means exactly that formation (`442`);
  - a single digit means any formation with that many lines (`3`: 3-5-2, 4-3-3, 3-4-3, …).
* **Possessions.** Events are grouped by StatsBomb possession. With `own_possession_only=False` (the paper's setting), possessions of both teams are kept.
* **Within a possession.** The target team's events are mapped to the roles of the players performing them, and consecutive events by the same role are merged. The trajectory is the resulting sequence of roles interacting with the ball.
* **Length.** Trajectories with fewer than `min_length` or more than `max_length` vertices are discarded, not truncated.

Team names must be spelled as in StatsBomb (`Bayern Munich`, `Atlético Madrid`, `Chelsea FCW`, …).

## 7. Figures and tables

`scripts/HMM/generate_vec_plot.py` reads finished runs and writes the figures and LaTeX tables. It never re-fits anything.

Its settings are in `conf/results_visualisation/defaults.yaml`. That file holds the settings of the authors' last use: absolute paths on their server, the K values of a given run, and the labels of the Atlético Madrid cluster-evolution figure. On another machine, give the run on the command line and override what does not apply, as below. Anything in the yaml can be overridden as `key=value` after the options.

### 7.1 One synthetic run

```bash
python scripts/HMM/generate_vec_plot.py \
  --root experiments/HMM/paper_experiments/synthetic/WS_homogeneous_R_normal/p_0.35/NMC \
  --seed 31 --out figures/panels --mode synth \
  synth.K_true=null synth.K_fit=null synth.bic_zoom_k_min=null \
  synth.coherence.K_small=15 synth.coherence.K_large=23 \
  synth.plots.B_and_S=true synth.plots.coherence=true synth.plots.gt_boxes=true \
  tables.target_k=null tables.use_mc3=false sweeps=null
```

* `--root` is the folder that **contains** the `<seed>/` sub-folders. Output goes to `<out>/<last two folders of --root>/<seed>/`; without `--out`, to `<root>/<seed>/figures/`.
* With `null`, the true K is read from `T.npy`, and B, S and T are averaged over the folds at that K. Synthetic figures need the true K in the run's grid of K.
* The model-comparison table is written next to the figures as `model_comparison_K<K>.tex`, with a `.csv` of the numbers. `tables.use_mc3=false` leaves out MC3, as in the paper.
* The values actually used are written to `config_used.yaml` next to the figures.
* For a second-order (`mc2`) run there is no ground truth, so only the table is written (`--only tables`).

### 7.2 One football run

```bash
python scripts/HMM/generate_vec_plot.py \
  --root experiments/HMM/paper_experiments/bayern_munich/formation_3421_3511 \
  --seed 69 --out figures/panels --mode emp --target-k 4 \
  emp.K_true=4 emp.K_fit=4 tables.use_mc3=false sweeps=null
```

* `--target-k` and `emp.K_true` give the expected K, i.e. the number of lines of the announced formation.
* The run writes:
  - `panel_clean.pdf`, the main-text panel (a, b, c);
  - `panel_clean_full.pdf`, which adds S (supplement);
  - `tactical_heatmap_S.pdf` and `tactical_heatmap_T.pdf`;
  - `cluster_evolution.pdf`.
* `emp.cluster_evolution.Ks` lists the K values of the cluster-evolution figure. The hand-written labels in the yaml (`manual_labels`, `manual_colors`) describe one specific Atlético Madrid run. For any other run, set them to null: `emp.cluster_evolution.manual_labels=null emp.cluster_evolution.manual_colors=null`.

### 7.3 Several seeds (multi-seed table)

```bash
python scripts/HMM/generate_vec_plot.py \
  --root experiments/HMM/paper_experiments/bayern_munich/formation_3421_3511 \
  --seeds 76 70 16 67 34 24 57 49 3 --only tables --mode emp --target-k 4 tables.use_mc3=false sweeps=null
```

This writes `model_comparison_multiseed_K4.tex` to `<root>/multi_seed/` (or under `--out`). It reports:
* means ± s.d. over seeds;
* seed-paired one-sided Wilcoxon tests (`tables.sig_test=ttest` for a *t*-test);
* a ΔBIC column.

### 7.4 Sweep tables (hyperedge size, rewiring probability)

Under `sweeps:` in the yaml, set `runs:` of each section to your own run folders, one per swept value. Then run:

```bash
python scripts/HMM/generate_vec_plot.py --only sweeps
```

For each section, this writes `<name>_sweep_K15.tex` (HMM − SB) and `<name>_sweep_models_K15.tex` (all models, with BIC), with `.csv` files, to `<out>/sweeps/`. A section whose `runs:` is empty is skipped. For every other command, pass `sweeps=null` unless the sweep folders exist on your machine.

## 8. What a run writes

Each `<output_path>/<seed>/` folder contains:

| File | Content |
|---|---|
| `experiment_parameters.json` | all parameters of the run, including the seed and the grid of K |
| `BIC_statistics.csv` | BIC of every model for every K and smoothing α, from fits on the full dataset |
| `report_statistics.csv` | cross-validated test log-likelihoods per K and model (fold values), paired tests, CMI test |
| `report.png`, `report_bic.png` | quick-look summaries |
| `<fold>/K_<K>/hmm_res.pkl`, `sb_res.pkl` | fitted HMM and SB for each fold and K |
| `S.npy`, `B.npy`, `T.npy` | ground truth (synthetic `NMC` runs only) |

Football runs also write `<output_path>/<seed>node_map.json`, next to the seed folder: the role name of each vertex.

## 9. Quick check of the installation

This run takes about half a minute on a laptop CPU. It checks the installation and the output layout; it does **not** reproduce any result.

```bash
python scripts/HMM/HMM.py experiments.experiment_type=HMM_MLE \
  networks.dataset_name=synthetic_heterogeneous_watts_strogatz_hypergraph_homogeneous \
  'experiments.HMM_MLE.output_path=${hydra:runtime.cwd}/experiments/smoke/synth' \
  'experiments.HMM_MLE.params.seeds=[1]' \
  'experiments.HMM_MLE.params.K_range=[15,16]' experiments.HMM_MLE.params.K_step=1 \
  experiments.HMM_MLE.params.N_walks=20 experiments.HMM_MLE.params.n_folds=3 \
  experiments.HMM_MLE.params.n_iter_hmm=15 experiments.HMM_MLE.params.n_iter_sb=15

python scripts/HMM/generate_vec_plot.py --root experiments/smoke/synth --seed 1 \
  --out experiments/smoke/plots --mode synth \
  synth.K_true=null synth.K_fit=null synth.bic_zoom_k_min=null \
  synth.coherence.K_small=null synth.coherence.K_large=null \
  tables.target_k=null tables.use_mc3=false sweeps=null
```

You should get `panel.pdf` and `model_comparison_K15.tex` in `experiments/smoke/plots/smoke/synth/1/`.

## 10. Caveats

* **Exact numbers.** Fitting is floating-point and parallel, so results can differ in the last digits across machines and library versions. The conclusions (which model wins, where the BIC is lowest) should not change.
* **Iteration budget.** Short budgets (1,000 steps) can leave the HMM under-converged on small datasets. The paper uses 10,000 for Bayern Munich and Atlético Madrid.
* **Hydra logs.** Hydra writes its own `outputs/<date>/<time>/` folder for each call. It is git-ignored and can be deleted.

## 11. Citation

```bibtex
@article{rondeau2026hyperdynamics,
  title   = {Uncovering higher-order interactions from memory in observed dynamics},
  author  = {Rondeau, Arthur and Barrat, Alain and Bouffanais, Roland},
  journal = {arXiv preprint arXiv:2610.20095},
  year    = {2026}
}
```