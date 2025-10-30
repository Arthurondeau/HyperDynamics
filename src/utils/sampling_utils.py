
def compute_hyperedge_scores_steps(hyperedges, S_step, node_map, methods):
    """
    Compute hyperlink scores for a list of hyperedges using the specified divergence methods.
    
    Parameters:
    - hyperedges: List of hyperedges (each is a list of node IDs)
    - S_step: np.ndarray of shape (K, n_nodes, n_features), each row is a probability distribution
    - node_map: dict mapping node IDs to row indices in S
    - methods: list of method names: ['js', 'generalized_js']
    
    Returns:
    - scores: dict from method name to array of scores
    """
    scores_step = {}
    for step in range(S_step.shape[0]):
        scores = {}
        S = S_step[step]  # Get the S matrix for this step
        for method in methods:
            method_scores = []

            for hyperedge in hyperedges:
                #nodes = [node_map[n] for n in hyperedge if n in node_map]
                nodes = [node_map[n] for n in hyperedge]
                if len(nodes) <= 1:
                    method_scores.append(0.0)
                    continue

                if method == 'js':  # LRW-JS
                    total_js = 0.0
                    pair_count = 0
                    for i, j in combinations(nodes, 2):
                        Si = S[i]
                        Sj = S[j]
                        js = jensen_shannon_divergence(Si, Sj)
                        total_js += js
                        pair_count += 1
                    avg_js = total_js / pair_count if pair_count > 0 else 0.0
                    score = 1 - avg_js
                    method_scores.append(score)

                elif method == 'js_generalized':  # LRW-GJS
                    t = len(nodes)
                    distributions = S[nodes]
                    gjs = generalized_js_divergence(distributions)
                    score = 1 - gjs / np.log2(t)
                    method_scores.append(score)


                elif method == 'similarity':
                    total_sim = []
                    for i, j in combinations(nodes, 2):
                        Sij = S[i][j]
                        Sji = S[j][i]
                        total_sim.append(Sij + Sji)
                    
                    n = len(nodes)
                    if n > 1:
                        score = gmean(np.array(total_sim))

                    else:
                        score = 0.0

                    method_scores.append(score)
            scores[method] = np.array(method_scores)
        scores_step[str(step + 1)] = scores

    return scores_step



import numpy as np
import matplotlib.pyplot as plt

def plot_avg_gap_per_step(
    Se_steps_EDVW_clique_true,
    Se_steps_EDVW_clique_fake,
    Se_steps_EDVW_hyper_true,
    Se_steps_EDVW_hyper_fake,
    Se_steps_EDVW_hyperwalk_true,
    Se_steps_EDVW_hyperwalk_fake,
    *,
    method="js_generalized",
    step_keys=None,
    ax=None,
    show=True,
):
    """
    Compute and plot the average elementwise gap (true - fake) per step for three models.

    Inputs
    ------
    Se_steps_* : dict
        Mapping: step_key -> {method_name: array-like-of-scores}
        E.g., Se_steps_EDVW_clique_true[step]['js_generalized'] -> [scores...]
    method : str
        The score key to extract within each step dict (default: 'js_generalized').
    step_keys : list or None
        Steps to evaluate. If None, inferred from clique_true keys and sorted.
    ax : matplotlib Axes or None
        Optional axes to draw on.
    show : bool
        If True, calls plt.show() at the end.

    Returns
    -------
    gaps : dict
        {
          'steps': [step1, step2, ...],
          'clique': [avg_gap_per_step, ...],
          'hyper':  [...],
          'hyperwalk': [...]
        }
    """

    def _avg_gap_at_step(d_true, d_fake, step, method):
        # Convert to arrays; align by min length to ensure elementwise comparison
        t = np.asarray(d_true.get(step, {}).get(method, []), dtype=float)
        f = np.asarray(d_fake.get(step, {}).get(method, []), dtype=float)
        n = min(len(t), len(f))
        if n == 0:
            return np.nan
        return np.nanmean(t[:n] - f[:n])

    # Infer and order steps
    if step_keys is None:
        step_keys = Se_steps_EDVW_clique_true.keys()

    clique_gaps = []
    hyper_gaps = []
    hyperwalk_gaps = []

    for step in step_keys:
        clique_gaps.append(_avg_gap_at_step(Se_steps_EDVW_clique_true, Se_steps_EDVW_clique_fake, step, method))
        hyper_gaps.append(_avg_gap_at_step(Se_steps_EDVW_hyper_true,  Se_steps_EDVW_hyper_fake,  step, method))
        hyperwalk_gaps.append(_avg_gap_at_step(Se_steps_EDVW_hyperwalk_true, Se_steps_EDVW_hyperwalk_fake, step, method))

    gaps = {
        "steps": list(step_keys),
        "clique": clique_gaps,
        "hyper": hyper_gaps,
        "hyperwalk": hyperwalk_gaps,
    }

    # Plot
    if ax is None:
        fig, ax = plt.subplots(figsize=(7.5, 4.5))

    x = np.arange(len(step_keys))
    ax.plot(x, clique_gaps, marker="o", label="EDVW Clique")
    ax.plot(x, hyper_gaps, marker="o", label="EDVW Hypergraph")
    ax.plot(x, hyperwalk_gaps, marker="o", label="EDVW Hyperwalk")

    ax.set_xticks(x)
    ax.set_xticklabels(step_keys, rotation=0)
    ax.set_xlabel("Step")
    ax.set_ylabel(f"Average gap (true - fake) — {method}")
    ax.set_title("Average score gap per step")
    ax.axhline(0.0, linestyle="--", linewidth=1)
    ax.legend(frameon=False)
    ax.grid(True, linewidth=0.5, alpha=0.4)

    if show:
        plt.tight_layout()
        plt.show()

    return gaps




import numpy as np
import random
from itertools import combinations
from tqdm import tqdm

_EPS = 1e-12

# --------------------- Partition scoring utils --------------------- #

def _to_indices(nodes, node_map):
    return [node_map[n] for n in nodes]

def _mixture_rows(S, idxs):
    if len(idxs) == 0:
        return np.zeros(S.shape[1], dtype=float)
    return np.mean(S[np.asarray(idxs, dtype=int)], axis=0)

def _js_divergence(p, q):
    p = np.asarray(p, dtype=float); p = np.clip(p, _EPS, None); p /= p.sum() if p.sum() > 0 else 1.0
    q = np.asarray(q, dtype=float); q = np.clip(q, _EPS, None); q /= q.sum() if q.sum() > 0 else 1.0
    m = 0.5 * (p + q)
    def _kl(a, b):  # natural log; divide by log(2) -> bits
        return np.sum(a * (np.log(a) - np.log(b))) / np.log(2.0)
    return 0.5 * _kl(p, m) + 0.5 * _kl(q, m)

def _cosine_mean(A, B):
    if A.size == 0 or B.size == 0:
        return 0.0
    A = A / (np.linalg.norm(A, axis=1, keepdims=True) + _EPS)
    B = B / (np.linalg.norm(B, axis=1, keepdims=True) + _EPS)
    return float((A @ B.T).mean())

def partition_score_single_step(
    S_step, chosen_nodes, V_pool, node_map, *, method="contrast_js", beta=0.5
):
    chosen_set = set(chosen_nodes)
    A_idx = _to_indices(chosen_set, node_map)
    B_idx = _to_indices([v for v in V_pool if v not in chosen_set], node_map)

    mix_A = _mixture_rows(S_step, A_idx)
    mix_B = _mixture_rows(S_step, B_idx)
    contrast_js = _js_divergence(mix_A, mix_B)

    A_rows = S_step[np.asarray(A_idx, dtype=int)] if len(A_idx) else np.zeros((0, S_step.shape[1]))
    B_rows = S_step[np.asarray(B_idx, dtype=int)] if len(B_idx) else np.zeros((0, S_step.shape[1]))

    if A_rows.shape[0] <= 1:
        within_A = 1.0
    else:
        sims = []
        for i, j in combinations(range(A_rows.shape[0]), 2):
            sims.append(_cosine_mean(A_rows[i:i+1], A_rows[j:j+1]))
        within_A = float(np.mean(sims)) if sims else 1.0

    cross_AB = _cosine_mean(A_rows, B_rows)
    margin_sim = within_A - cross_AB

    if method == "contrast_js":
        return float(contrast_js)
    if method == "margin_sim":
        return float(margin_sim)
    if method == "combo":
        return float(beta * contrast_js + (1.0 - beta) * margin_sim)
    raise ValueError(f"Unknown method '{method}'")

def partition_score_over_steps(
    S_steps, chosen_nodes, V_pool, node_map, *, method="contrast_js", beta=0.5, reduce="mean"
):
    step_scores = [
        partition_score_single_step(Sk, chosen_nodes, V_pool, node_map, method=method, beta=beta)
        for Sk in S_steps
    ]
    if reduce == "mean":
        return float(np.mean(step_scores))
    if reduce == "last":
        return float(step_scores[-1])
    if reduce == "max":
        return float(np.max(step_scores))
    raise ValueError(f"Unknown reduce '{reduce}'")

# --------------------- Greedy neighbor guessing (partition-based) --------------------- #
def guess_neighbors_partition(
    em, S_steps, V_pool, node_map, *,
    alpha=0.5, seed=42,
    method="combo", beta=0.6, reduce="mean",
    n_trials=1
):
    """
    Partition-based greedy guessing:
      - Preserve floor(alpha * |em|) nodes chosen uniformly at random.
      - Greedily add the remaining nodes by maximizing a partition score
        computed against the complement (V_pool \\ chosen_nodes).

    Returns: list of trials, each dict with:
      {
        'preserved': tuple,            # preserved true nodes
        'guessed': list,               # guessed nodes (order of selection)
        'completed': tuple,            # preserved + guessed
        'score': float,                # final partition score
        'target_missing': tuple,       # ground-truth nodes that were missing
        'correct': tuple,              # correctly guessed nodes
        'correct_count': int,          # |correct|
        'correct_ratio': float         # |correct| / |target_missing| (1.0 if no target_missing)
      }
    """
    import random

    rng = random.Random(seed)
    em_list = list(em)
    m = len(em_list)
    if m == 0:
        return []

    num_preserve = max(1, int(alpha * m))
    num_missing  = m - num_preserve

    trials = []

    for t in range(n_trials):
        preserved_list = rng.sample(em_list, num_preserve)
        target_missing = [x for x in em_list if x not in preserved_list]

        guessed = []
        used = set(preserved_list)

        for k in range(num_missing):
            best_j, best_score = None, float("-inf")

            for j in V_pool:
                if j in used:
                    continue
                cand_nodes = preserved_list + guessed + [j]
                score_j = partition_score_over_steps(
                    S_steps=S_steps,
                    chosen_nodes=cand_nodes,
                    V_pool=V_pool,
                    node_map=node_map,
                    method=method,
                    beta=beta,
                    reduce=reduce
                )
                if score_j > best_score:
                    best_score, best_j = score_j, j

            if best_j is None:
                # Fallback: pick any unused node (should be rare)
                remaining = [x for x in V_pool if x not in used]
                if not remaining:
                    break
                best_j = remaining[0]
                best_score = float("nan")

            guessed.append(best_j)
            used.add(best_j)

        final_nodes = tuple(list(preserved_list) + guessed)
        final_score = partition_score_over_steps(
            S_steps=S_steps,
            chosen_nodes=final_nodes,
            V_pool=V_pool,
            node_map=node_map,
            method=method,
            beta=beta,
            reduce=reduce
        )

        correct = tuple(g for g in guessed if g in target_missing)
        correct_count = len(correct)
        denom = len(target_missing)
        correct_ratio = (correct_count / denom) if denom > 0 else 1.0  # define empty-missing as perfect

        trials.append({
            "preserved": tuple(preserved_list),
            "guessed":   list(guessed),
            "completed": final_nodes,
            "score":     float(final_score),
            "target_missing": tuple(target_missing),
            "correct":   correct,
            "correct_count": int(correct_count),
            "correct_ratio": float(correct_ratio),
        })

    return trials



# --------------------- Helper for safe dict keys --------------------- #

def edge_key(edge, *, ordered=False):
    if isinstance(edge, set):
        return frozenset(edge) if not ordered else tuple(sorted(edge))
    if isinstance(edge, (list, tuple)):
        return tuple(edge) if ordered else frozenset(edge)
    return edge

# --------------------- Example outer loop with progress + storage --------------------- #

# hyperwalk_guesses = {}
# for em in tqdm(Em, desc="Guessing neighbors", unit="edge"):
#     key = edge_key(em, ordered=False)  # hashable key (frozenset)
#     trials = guess_neighbors_partition(
#         em=em,
#         S_steps=S_steps_hyperwalk,
#         V_pool=list(node_map.keys()),
#         node_map=node_map,
#         alpha=0.5,
#         seed=seed,
#         method="combo",   # or "contrast_js"/"margin_sim"
#         beta=0.6,
#         reduce="mean",
#         n_trials=3        # e.g., run 3 trials per edge
#     )
#     # Store list of trials for this edge
#     hyperwalk_guesses[key] = trials




def mean_correct_ratio_from_Ems(hyperwalk_guesses, edge_key, Em):
    """
    Compute mean correct_ratio for guesses in hyperwalk_guesses
    corresponding to edges in Em.

    Parameters
    ----------
    hyperwalk_guesses : dict
        Mapping from edge_key -> list of guess dicts.
    edge_key : callable
        Function that takes an edge (iterable) and ordered=False,
        and returns the key used in hyperwalk_guesses.
    Em : list
        List of edges (iterables) for which we want to compute the mean.

    Returns
    -------
    float
        Mean of all correct_ratio values across given Em edges.
    """
    total, count = 0.0, 0
    for e in Em:
        key = edge_key(e, ordered=False)
        guesses = hyperwalk_guesses.get(key, [])
        for g in guesses:
            if "correct_ratio" in g:
                total += g["correct_ratio"]
                count += 1
    return total / count if count else 0.0

def correct_ratios_from_Ems(hyperwalk_guesses, edge_key, Em):
    """
    Extract list of correct_ratio values for guesses in hyperwalk_guesses
    corresponding to edges in Em.

    Parameters
    ----------
    hyperwalk_guesses : dict
        Mapping from edge_key -> list of guess dicts.
    edge_key : callable
        Function that takes an edge (iterable) and ordered=False,
        and returns the key used in hyperwalk_guesses.
    Em : list
        List of edges (iterables) for which we want to extract correct ratios.

    Returns
    -------
    list of float
        List of correct_ratio values across given Em edges.
    """
    ratios = []
    for e in Em:
        key = edge_key(e, ordered=False)
        guesses = hyperwalk_guesses.get(key, [])

        for g in guesses:
            if "correct_ratio" in g:
                ratios.append(g["correct_ratio"])                    
    return ratios

def all_correct_ratios_from_Ems(hyperwalk_guesses, edge_key, Em):
    """
    Method 1 (micro-averaging):
      Treat each missing-node prediction as one binary trial.
      Return overall accuracy = total_correct / total_missing across all edges/trials.

    Parameters
    ----------
    hyperwalk_guesses : dict
        Mapping from edge_key -> list of trial dicts (each 'g' has the fields you showed).
    edge_key : callable
        Function that takes an edge (iterable) and ordered=False,
        and returns the key used in hyperwalk_guesses.
    Em : list
        List of edges (iterables) to evaluate.

    Returns
    -------
    acc_micro : float
        Micro-averaged accuracy over all missing nodes across all trials.
    totals : dict
        {
          'total_correct': int,
          'total_missing': int,
          'num_trials_used': int,   # number of g dicts considered
          'num_edges_with_trials': int
        }
    """
    total_correct = 0
    total_missing = 0
    num_trials_used = 0
    edges_with_trials = 0

    for e in Em:
        key = edge_key(e, ordered=False)
        guesses = hyperwalk_guesses.get(key, [])
        if guesses:
            edges_with_trials += 1

        for g in guesses:
            # Each g corresponds to one trial outcome for this edge
            correct_count = int(g.get("correct_count", 0))
            target_missing = g.get("target_missing", ())
            denom = len(target_missing)

            # Accumulate counts (micro-averaging)
            total_correct += correct_count
            total_missing += denom
            num_trials_used += 1

    acc_micro = (total_correct / total_missing) if total_missing > 0 else 0.0
    totals = {
        'total_correct': total_correct,
        'total_missing': total_missing,
        'num_trials_used': num_trials_used,
        'num_edges_with_trials': edges_with_trials
    }
    return acc_micro, totals