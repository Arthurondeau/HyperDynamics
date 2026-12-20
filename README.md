# HyperDynamics — code for *Uncovering higher-order interactions from memory in observed dynamics*

Code to reproduce the experiments of

> A. Rondeau, A. Barrat, R. Bouffanais, *Uncovering higher-order interactions from memory in observed dynamics*, arXiv:2610.20095.

The method fits a hidden Markov model whose hidden states are **latent hyperedges** to sequences of visited vertices. It has three learnable matrices: **S** (start distribution over hyperedges), **B** (vertex emissions per hyperedge) and **T** (hyperedge-to-hyperedge transitions). It is compared with these baselines:

| Name | Model |
|---|---|
| **HMM** | the full model (S, B, T) |
| **SB** | same S and B, with T uniform (no memory of the previous hyperedge) |
| **MC1 / MC2 / MC3** | pairwise Markov chains of order 1, 2 and 3 |

The repository covers two kinds of experiments:

1. **Synthetic** trajectories sampled exactly from a known hypergraph and a known (S, B, T), so the recovered structure can be compared with the ground truth.
2. **Football possessions** from the StatsBomb open data (vertices are position roles, one trajectory per possession).

This README is written for someone who wants to re-run everything from a fresh machine.

---

## Contents

1. [Repository layout](#1-repository-layout)
2. [Installation](#2-installation)
3. [Data (football only)](#3-data-football-only)
4. [Five-minute smoke test](#4-five-minute-smoke-test)
5. [How a run is configured](#5-how-a-run-is-configured)
6. [Reproducing the synthetic experiments](#6-reproducing-the-synthetic-experiments)
7. [Reproducing the football experiments](#7-reproducing-the-football-experiments)
8. [Figures and tables](#8-figures-and-tables)
9. [What a run writes](#9-what-a-run-writes)
10. [Known caveats](#10-known-caveats)
11. [Citation](#11-citation)

---

## 1. Repository layout

```
conf/                                  Hydra configuration
  defaults.yaml                        composes everything below
  experiments/defaults.yaml            HMM_MLE (synthetic) and Empirical_HMM_MLE (football) blocks
  networks/defaults.yaml               hypergraph generators and trajectory settings
  results_visualisation/defaults.yaml  settings of the plotting / table script
scripts/HMM/
  HMM.py                               entry point (Hydra)
  HMM_pipeline.py                      run_HMM_MLE (synthetic), run_HMM_MLE_Emp (football)
  generate_vec_plot.py                 figures and LaTeX tables from finished runs
src/utils/
  statsbomb/statsbomb_faster_HMM_SB.py HMM, SB and Markov-chain models, cross-validation, BIC
  NMC_utils.py                         trajectory generation (exact sampling from S, B, T)
  hypergraph_utils.py, utils.py        hypergraph generation, helpers (incl. build_K_grid)
```

Everything under `scripts/HMM/` and `src/utils/` that is **not** listed above (`generate_vec_plot_old.py`, `generate_tables_model_comparison*.py`, `generate_plots*.py`, `statsbomb_faster_HMM_SB8_old.py`) is legacy and is not used by any command in this README. The other blocks of `conf/experiments/defaults.yaml` (edge prediction, convergence, …) belong to earlier projects and are not needed here.

## 2. Installation

```bash
git clone -b HyperDN https://github.com/Arthurondeau/HyperDynamics.git
cd HyperDynamics
conda env create -f environment.yml
conda activate HyperDN
```

* **Run every command from the repository root.** Hydra changes the working directory of a job, so all paths in the configuration are written relative to the root through `${hydra:runtime.cwd}`.
* **CPU only.** The fits use `numba`; no GPU is needed. `torch` is only used for a few helpers, and by the second-order walk generator (`walk_type=mc2`, §6.4), which can use CUDA, MPS or the CPU.
* `numba` and `seaborn` are required and listed in `environment.yml`; if you built the environment from an older copy of that file, run `pip install numba seaborn`.
* Seeds of one experiment run in parallel (one process per seed, `ProcessPoolExecutor`), so the number of cores and the memory matter when several seeds are requested.

## 3. Data (football only)

The synthetic experiments need no data. The football experiments read the StatsBomb open data:

```bash
mkdir -p data/statsbomb
git clone --depth 1 https://github.com/statsbomb/open-data.git data/statsbomb/open-data
git -C data/statsbomb/open-data rev-parse HEAD     # record this hash next to your results
```

`data/` is git-ignored. The default `events_folder_path` is `data/statsbomb/open-data/data/events/`; override it with `experiments.Empirical_HMM_MLE.params.events_folder_path=...` if you keep the data elsewhere.

<!-- TODO(Arthur): insert here the commit hash of statsbomb/open-data used for the paper, and a `git checkout <hash>` line. StatsBomb keeps adding and correcting matches, so the match and trajectory counts below depend on the snapshot. -->

Team names must be spelled as in StatsBomb: `Bayern Munich`, `Atlético Madrid`, `Chelsea FCW`, `Barcelona`, …

## 4. Five-minute smoke test

These two runs use tiny settings (few trajectories, 15 optimisation steps). They check the installation and the output layout; they do **not** reproduce any result.

```bash
HOMO=synthetic_heterogeneous_watts_strogatz_hypergraph_homogeneous

# synthetic (about half a minute on a laptop CPU)
python scripts/HMM/HMM.py experiments.experiment_type=HMM_MLE \
  networks.dataset_name=$HOMO \
  'experiments.HMM_MLE.output_path=${hydra:runtime.cwd}/experiments/smoke/synth' \
  'experiments.HMM_MLE.params.seeds=[1]' \
  'experiments.HMM_MLE.params.K_range=[1,2]' \
  experiments.HMM_MLE.params.N_walks=20 \
  experiments.HMM_MLE.params.n_folds=3 \
  experiments.HMM_MLE.params.n_iter_hmm=15 experiments.HMM_MLE.params.n_iter_sb=15

# figures and table from that run
python scripts/HMM/generate_vec_plot.py --root experiments/smoke/synth --seed 1 \
  --out experiments/smoke/plots synth.plots.panel=true synth.plots.B_and_S=true
```

Football (needs §3):

```bash
python scripts/HMM/HMM.py experiments.experiment_type=Empirical_HMM_MLE \
  'experiments.Empirical_HMM_MLE.output_path=${hydra:runtime.cwd}/experiments/smoke/foot' \
  'experiments.Empirical_HMM_MLE.params.target_team_name="Barcelona"' \
  experiments.Empirical_HMM_MLE.params.target_formation=433 \
  experiments.Empirical_HMM_MLE.params.max_matches=8 \
  'experiments.Empirical_HMM_MLE.params.seeds=[1]' \
  experiments.Empirical_HMM_MLE.params.K=3 \
  'experiments.Empirical_HMM_MLE.params.K_range=[1,4]' experiments.Empirical_HMM_MLE.params.K_step=1 \
  'experiments.Empirical_HMM_MLE.params.K_extra=[5]' \
  experiments.Empirical_HMM_MLE.params.n_folds=3 \
  experiments.Empirical_HMM_MLE.params.n_iter_hmm=15 experiments.Empirical_HMM_MLE.params.n_iter_sb=15
```

Expected: the log prints `Matches loaded`, `Total trajectories` and `Unique nodes (V)`, and `experiments/smoke/<name>/1/` contains the files listed in §9.

## 5. How a run is configured

Everything is a Hydra override on `scripts/HMM/HMM.py`; defaults live in `conf/experiments/defaults.yaml`. Two blocks matter:

* `experiments.experiment_type=HMM_MLE` — synthetic. Parameters under `experiments.HMM_MLE.params`.
* `experiments.experiment_type=Empirical_HMM_MLE` — football. Parameters under `experiments.Empirical_HMM_MLE.params`.

**Quote list-valued overrides** in the shell (`'…params.seeds=[31]'`), otherwise the shell may expand the brackets.

| Parameter | Meaning |
|---|---|
| `output_path` | run folder. One sub-folder per seed is created below it (`<output_path>/<seed>/`); a trailing numeric folder name is ignored. Always give it as `'${hydra:runtime.cwd}/…'` so it lands in the repository, not in Hydra's `outputs/` folder. |
| `seeds` | list of seeds; **one run and one output sub-folder per seed**. Synthetic: the seed drives the trajectory sampling (the hypergraph and R are fixed by the `networks` block, hypergraph seed 42 and R seed 50, so all seeds share them). Football: one run per seed on the same trajectories. |
| `K` | the true (synthetic) or expected (football, from the announced formation) number of hyperedges; always part of the K grid. |
| `K_range`, `K_step`, `K_extra` | the K grid is `arange(K_range[0], K_range[1], K_step)` ∪ `{K}` ∪ `K_extra`. Defaults: synthetic `[1,36]`, step 3; football `[1,20]`, step 2, extra `[2,4,6]`. |
| `n_folds` | cross-validation folds (default 10). |
| `n_iter_hmm`, `n_iter_sb` | optimisation steps of the HMM and SB fits (default 1000). |
| `run_cv` (synthetic) | `true`: full-data fits for the BIC **and** `n_folds`-fold CV (writes `BIC_statistics.csv` and `report_statistics.csv`). `false`: BIC fits only. |
| `N_walks`, `walk_length`, `walk_type`, `p_stay` (synthetic) | trajectories per start vertex (default 2000), length (30), generator (`NMC` or `mc2`), and persistence of the hidden hyperedge (0.35). |
| `target_team_name`, `target_formation`, `max_matches`, `min_length`, `max_length` (football) | see §7. |

The synthetic hypergraph is chosen with `networks.dataset_name`. The two used in the paper are

* `synthetic_heterogeneous_watts_strogatz_hypergraph_homogeneous` — 15 vertices, 15 hyperedges of size 4 (main text and most supplementary experiments);
* `synthetic_heterogeneous_watts_strogatz_hypergraph_heterogeneous` (the default) — 30 hyperedges of sizes 2 and 3.

Their generator parameters (`n`, `min_order`, `max_order`, `k`, `l`, `p`, `seed`) can be overridden as `networks.<dataset_name>.<parameter>=…`. The weights of the vertices inside hyperedges (the matrix R) are set by `networks.EDVW_params.R_synth_type`: `normal` (main text), `indep` (R = 1, the "uniform R" of the supplement), `uniform` (R drawn from U(1, 2), **not** the R = 1 case) or `bimodal`.

## 6. Reproducing the synthetic experiments

Define once, in your shell:

```bash
HOMO=synthetic_heterogeneous_watts_strogatz_hypergraph_homogeneous
HET=synthetic_heterogeneous_watts_strogatz_hypergraph_heterogeneous
RUNS='${hydra:runtime.cwd}/experiments/HMM/paper_experiments/synthetic'

run_synth () {   # usage: run_synth <dataset> <sub-folder of $RUNS> [extra overrides...]
  ds=$1; out=$2; shift 2
  python scripts/HMM/HMM.py experiments.experiment_type=HMM_MLE \
    networks.dataset_name=$ds "experiments.HMM_MLE.output_path=$RUNS/$out" "$@"
}
```

<!-- TODO(Arthur): the commands below were reconstructed from the paper's Run Parameters table. Check them against the experiment_parameters.json of your original run folders (every run writes one) — in particular K_range / K_step / K_extra, which fix the K grid. -->

### 6.1 Main text: homogeneous hypergraph, K = 15

```bash
run_synth $HOMO WS_homogeneous_R_normal/p_0.35/NMC \
  'experiments.HMM_MLE.params.seeds=[31]' \
  experiments.HMM_MLE.params.N_walks=200 \
  experiments.HMM_MLE.params.K=15 'experiments.HMM_MLE.params.K_range=[1,36]' experiments.HMM_MLE.params.K_step=2 \
  experiments.HMM_MLE.params.p_stay=0.35 \
  experiments.HMM_MLE.params.n_iter_hmm=1000 experiments.HMM_MLE.params.n_iter_sb=1000
```

The grid {1, 3, …, 35} contains the true K = 15 and the larger K = 23 used for the coherence figure. To add more fits, put them in `K_extra`.

**R = 1 variant** (supplement): add `networks.EDVW_params.R_synth_type=indep` and use another folder, e.g. `WS_homogeneous_R_uniform/p_0.35/NMC`.

**More data** (supplement, N = 2000): drop the `N_walks=200` override (the default is 2000) and use another folder, e.g. `WS_homogeneous_R_normal_N2000/p_0.35/NMC`.

### 6.2 Sweeps (seed 31, K = 15)

Hyperedge size d ∈ {2, 3, 6, 10} — all four hypergraphs have 15 hyperedges:

```bash
for d in 2 3 6 10; do
  run_synth $HOMO WS_homogeneous_R_normal_size_$d/NMC \
    'experiments.HMM_MLE.params.seeds=[31]' experiments.HMM_MLE.params.N_walks=200 \
    experiments.HMM_MLE.params.K=15 'experiments.HMM_MLE.params.K_range=[1,36]' experiments.HMM_MLE.params.K_step=2 \
    networks.$HOMO.min_order=$d networks.$HOMO.max_order=$d
done
```

Rewiring probability p ∈ {0.01, 0.1, 0.2, 0.7, 1.0}:

```bash
for p in 0.01 0.1 0.2 0.7 1.0; do
  run_synth $HOMO WS_homogeneous_R_normal_p$p/NMC \
    'experiments.HMM_MLE.params.seeds=[31]' experiments.HMM_MLE.params.N_walks=200 \
    experiments.HMM_MLE.params.K=15 'experiments.HMM_MLE.params.K_range=[1,36]' experiments.HMM_MLE.params.K_step=2 \
    networks.$HOMO.p=$p
done
```

What the generator produces for these values (hypergraph seed 42, checked with the repository's code):

| p | hyperedges | sizes |
|---|---|---|
| 0.001 (default) and 0.01 | 15 | 15 × size 4 — **the same hypergraph** |
| 0.1 | 15 | 15 × size 4, but different hyperedges |
| 0.2 | 15 | 2 × size 3, 13 × size 4 |
| 0.7 | 15 | 5 × size 3, 10 × size 4 |
| 1.0 | 15 | 7 × size 3, 8 × size 4 |

So rewiring also shortens some hyperedges at large p; keep this in mind when reading the rewiring sweep. The sweep *tables* are produced by `generate_vec_plot.py` (§8.3).

### 6.3 Power analysis and negative controls

```bash
# weaker memory: hidden hyperedge changes more often (p_stay = 0.2)
run_synth $HOMO WS_homogeneous_R_normal/p_0.2/NMC \
  'experiments.HMM_MLE.params.seeds=[31]' experiments.HMM_MLE.params.N_walks=200 \
  experiments.HMM_MLE.params.K=15 'experiments.HMM_MLE.params.K_range=[1,36]' experiments.HMM_MLE.params.K_step=2 \
  experiments.HMM_MLE.params.p_stay=0.2

# negative control 1: no persistence (p_stay = 0) -> no memory beyond the pairwise null
run_synth $HOMO WS_homogeneous_R_normal/p_0/NMC \
  'experiments.HMM_MLE.params.seeds=[31]' experiments.HMM_MLE.params.N_walks=200 \
  experiments.HMM_MLE.params.K=15 'experiments.HMM_MLE.params.K_range=[1,36]' experiments.HMM_MLE.params.K_step=2 \
  experiments.HMM_MLE.params.p_stay=0
```

### 6.4 Second-order random walk (negative control 2)

Trajectories from a second-order Markov walk on the hypergraph, with **no** ground-truth HMM:

```bash
run_synth $HOMO WS_homogeneous_R_normal/mc2/NMC \
  'experiments.HMM_MLE.params.seeds=[31]' experiments.HMM_MLE.params.N_walks=200 \
  experiments.HMM_MLE.params.K=15 'experiments.HMM_MLE.params.K_range=[1,36]' experiments.HMM_MLE.params.K_step=2 \
  experiments.HMM_MLE.params.walk_type=mc2
```

The generator uses `torch` and picks CUDA, MPS or the CPU automatically. Since there is no ground-truth (S, B, T), plots that compare with the ground truth are not available for this run; use the tables.

### 6.5 Heterogeneous hypergraph (hyperedge sizes 2 and 3, 30 hyperedges)

```bash
run_synth $HET WS_heterogeneous_R_normal/NMC \
  'experiments.HMM_MLE.params.seeds=[87]' \
  experiments.HMM_MLE.params.K=30 'experiments.HMM_MLE.params.K_range=[1,46]' experiments.HMM_MLE.params.K_step=3
```

<!-- TODO(Arthur): confirm N_walks, K grid and output folder of the heterogeneous run(s) (200 vs 2000 walks; the SI has a 2000-sample variant). -->

## 7. Reproducing the football experiments

```bash
FOOT='${hydra:runtime.cwd}/experiments/HMM/paper_experiments'
E=experiments.Empirical_HMM_MLE

run_foot () {   # usage: run_foot <team> <formation or [list]> <sub-folder> <seed(s)> <K> <n_iter> [extra overrides...]
  team=$1; form=$2; out=$3; seeds=$4; K=$5; n_iter=$6; shift 6
  python scripts/HMM/HMM.py experiments.experiment_type=Empirical_HMM_MLE \
    "$E.params.target_team_name=\"$team\"" "$E.params.target_formation=$form" \
    "$E.output_path=$FOOT/$out" "$E.params.seeds=$seeds" "$E.params.K=$K" \
    "$E.params.n_iter_hmm=$n_iter" "$E.params.n_iter_sb=$n_iter" "$@"
}
```

| Dataset | Command | Run-log sanity check |
|---|---|---|
| Bayern, 3-4-2-1 and 3-5-1-1 | `run_foot "Bayern Munich" '[3421,3511]' bayern_munich/formation_3421_3511 '[69]' 4 10000` | 7 matches, 713 trajectories, V = 23 |
| Atlético, 4-4-2 | `run_foot "Atlético Madrid" 442 atletico_madrid/formation_442 '[96]' 3 10000` | 46 matches, 5002 trajectories, V = 21 |
| Chelsea FCW, 4-1-2-2-1 / 4-2-2-1-1 / 4-1-2-1-2 | `run_foot "Chelsea FCW" '[41221,42211,41212]' chelsea_fcw/formation_41221_42211_41212 '[5]' 5 1000` | 12 matches, 1332 trajectories, V = 18 |
| Bayern, any 3-line formation | `run_foot "Bayern Munich" 3 bayern_munich/formation_size_3 '[69]' 3 1000` | 9 matches, 940 trajectories, V = 21 |
| Chelsea FCW, any 3-line formation | `run_foot "Chelsea FCW" 3 chelsea_fcw/formation_size_3 '[5]' 3 1000` | 20 matches, 2235 trajectories, V = 21 |
| Bayern, multi-seed table | `run_foot "Bayern Munich" '[3421,3511]' bayern_munich/formation_3421_3511 '[76,70,16,67,34,24,57,49,3]' 4 10000` | same data as row 1 |

The last column is what the run log prints (`Matches loaded`, `Total trajectories`, `Unique nodes (V)`). **If these differ, your StatsBomb snapshot differs from the one used for the paper** (§3) and the numbers will differ too.

How the data are built:

* `target_formation` is matched against the *announced starting* formation of the team: a list means "any of these", an integer above 10 means exactly that formation (`442`), and a single digit (`3`) means "any formation with that many lines" (e.g. 3-5-2, 4-3-3, 3-4-3 for `3`).
* Vertices are position roles; every event of a possession is kept, consecutive duplicates are collapsed, and possessions with fewer than `min_length` = 3 or more than `max_length` = 30 steps are discarded.
* `K` is the expected number of hyperedges, i.e. the number of lines of the announced formation (4 for 3-4-2-1, 3 for 4-4-2, …). The K grid defaults to `arange(1,20,2)` ∪ `{K}` ∪ `{2,4,6}`.

## 8. Figures and tables

`scripts/HMM/generate_vec_plot.py` reads finished run folders and writes figures and LaTeX tables. It never re-fits anything. Settings live in `conf/results_visualisation/defaults.yaml` (heavily commented); anything can be overridden as `key=value` after the options.

### 8.1 One run (synthetic or football)

```bash
python scripts/HMM/generate_vec_plot.py \
  --root experiments/HMM/paper_experiments/synthetic/WS_homogeneous_R_normal/p_0.35/NMC \
  --seed 31 --out figures/panels
```

* `--root` is the folder that **contains** the `<seed>/` sub-folders. Figures go to `<out>/<last two folders of --root>/<seed>/`; without `--out`, to `<root>/<seed>/figures`.
* Synthetic vs football is detected from `B.npy`/`T.npy` in the seed folder (force it with `--mode synth|emp`).
* The model-comparison table (model, test log-likelihood, BIC, Δ) is written next to the figures as `model_comparison_K<K>.tex` with a `.csv` of the numbers.
* Which figures are drawn is controlled by `synth.plots.*` and `emp.plots.*`. **Synthetic figures are mostly switched off by default**; switch on what you need, e.g.

```bash
  synth.plots.panel=true synth.plots.B_and_S=true synth.plots.coherence=true synth.plots.gt_boxes=true synth.plots.B_avg=true
```

Output names (set under `synth.files` / `emp.files`): `panel.pdf`, `B_and_S_stacked.pdf`, `B_coherence_K<small>_vs_K<large>.pdf`, `synth_heatmap_B_<K_large>.pdf`, `Homo_B_avg_with_ground_truth_rows_clustered.pdf` (synthetic); `panel_clean.pdf` (main-text panel), `panel_clean_full.pdf` (with S, supplement), `tactical_heatmap_S.pdf`, `tactical_heatmap_T.pdf`, `cluster_evolution.pdf` (football). The paper's figure folders use some of these under hand-chosen names. The values actually used are written to `config_used.yaml` next to the figures.

**Football** runs additionally need the expected K, because the football tables and panels are anchored on it:

```bash
python scripts/HMM/generate_vec_plot.py \
  --root experiments/HMM/paper_experiments/bayern_munich/formation_3421_3511 --seed 69 \
  --target-k 4 --out figures/panels emp.K_true=4
```

`emp.cluster_evolution.Ks` lists the K values shown in the cluster-evolution figure (they must be in the K grid of the run). Vertex labels and colours of the clusters are derived from the data unless you set `emp.cluster_evolution.manual_labels` / `manual_colors` (the labels used for Chelsea FCW are kept, commented, in the yaml).

### 8.2 Several seeds

```bash
python scripts/HMM/generate_vec_plot.py --root experiments/HMM/paper_experiments/bayern_munich/formation_3421_3511 \
  --seeds 76 70 16 67 34 24 57 49 3 --only tables --target-k 4 emp.K_true=4
```

writes `model_comparison_multiseed_K4.tex` (into `<root>/multi_seed/`, or `<out>/<last two folders of --root>/` with `--out`): means ± s.d. over seeds, seed-paired Wilcoxon tests (`tables.sig_test=ttest` for a t-test) and a ΔBIC column.

### 8.3 Sweep tables (hyperedge size, rewiring)

Fill in `runs:` of the section under `sweeps:` in `conf/results_visualisation/defaults.yaml` (the paper's folders are provided as a commented block — delete the `runs: {}` line and remove the `#` of the block), then

```bash
python scripts/HMM/generate_vec_plot.py --only sweeps
```

This writes, for each section, `<name>_sweep_K15.tex` (HMM − SB) and `<name>_sweep_models_K15.tex` (all models, with BIC), plus a `.csv` of the numbers, into `<out>/sweeps/` (`--out`, or `out_dir` in the yaml; without either, a `sweeps/` folder next to the first run). Every swept value is shown. MC3 is left out of the all-models tables; add `models_mc3: true` to a sweep section to include it. Add `seeds: [31, 32, 33]` to a section to average over several seeds (cell = mean ± s.d. over seeds).

## 9. What a run writes

Each `<output_path>/<seed>/` folder contains

| File | Content |
|---|---|
| `BIC_statistics.csv` | BIC of every model (HMM, SB, MC1–MC3) for every K, from fits on all trajectories |
| `report_statistics.csv` | cross-validated test log-likelihoods per K and model, with fold statistics |
| `experiment_parameters.json` | every parameter of the run, including the K grid |
| `report.png`, `report_bic.png` | quick-look summaries |
| `<fold>/K_<K>/hmm_res.pkl`, `sb_res.pkl` | fitted HMM and SB for each fold and K |
| `S.npy`, `B.npy`, `T.npy` | ground truth (synthetic runs only) |
| `<seed>node_map.json` | **next to** the seed folder (`<output_path>/<seed>node_map.json`): role names of the vertices (football only) |

## 10. Known caveats

* **Seeds and exactness.** Every run is seeded, but optimisation is floating-point and parallel: results can differ in the last digits across machines or library versions. Conclusions (which model wins, where the BIC is lowest) should not.
* **StatsBomb snapshots drift** (§3). Compare the match / trajectory counts with the table in §7 before comparing results.
* **Iteration budget.** The full-data fits used for the BIC always run for `n_iter_hmm` / `n_iter_sb` steps; the cross-validation folds use early stopping on a validation split (`*_eval_every`, `*_patience`, `*_val_tol`). Short runs (e.g. 1000 steps) can be under-converged; the paper uses 10,000 for Bayern and Atlético.
* **Rewiring sweep.** `p = 0.001` and `p = 0.01` generate the same hypergraph, and `p ≥ 0.2` also shortens some hyperedges (§6.2).
* **R "uniform".** In the code, the paper's "R uniform" (R = 1) is `R_synth_type=indep`; `uniform` is a different thing (§5).
* **Hydra output folder.** Hydra also writes its own `outputs/<date>/<time>/` log folder for each job; it is git-ignored and can be deleted.

<!-- TODO(Arthur): add typical run times / memory (machine, number of cores) for: smoke test, main-text synthetic run (1 seed), a size/rewiring sweep, Bayern 10,000 iterations (1 seed and 9 seeds), Atlético 10,000 iterations. -->

## 11. Citation

```bibtex
@article{rondeau2026hyperdynamics,
  title   = {Uncovering higher-order interactions from memory in observed dynamics},
  author  = {Rondeau, Arthur and Barrat, Alain and Bouffanais, Roland},
  journal = {arXiv preprint arXiv:2610.20095},
  year    = {2026}
}
```

Questions: open an issue on GitHub or contact Arthur Rondeau (University of Geneva).