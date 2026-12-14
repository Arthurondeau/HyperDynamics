"""
Hyperedge refinement / redundancy analysis across K.

Pipeline:
  1. _significance_mask            -- per-state boolean support (which vertices
                                       are statistically above chance baseline)
  2. compute_hyperedge_subset_fraction[_from_masks] / _subset_fraction_from_masks
                                    -- for a SINGLE (K_small, K_large) pair: is each
                                       K_large hyperedge a subset of some K_small one?
  3. load_B_matrices_across_K      -- load B, B_std, k_folds for a range of K
  4. compute_subset_fraction_across_K -- run step 2 over consecutive (K, K+1) pairs
  5. compute_within_K_redundancy[_across_K] -- WITHIN a single K, are hyperedges
                                       duplicating each other rather than being distinct?
  6. plot_subset_fraction_across_K / plot_within_K_redundancy / plot_clustree
  7. print_subset_fraction_latex_table / print_within_K_redundancy_latex_table /
     print_combined_refinement_table -- LaTeX table output
  8. compute_primary_assignments_from_mask / plot_hyperedge_evolution
                                    -- alluvial (Sankey-style) diagram of hyperedge
                                       lineage across K, using the SAME significance
                                       mask as everywhere else in this file (each
                                       vertex: primary state if significant for
                                       exactly one state, "Ambiguous" if significant
                                       for >1, "Fail" if significant for 0)
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.path import Path as MplPath
from matplotlib.colors import to_rgb

# Border color used around alluvial boxes / ribbon edges. Replace this with
# your existing style constant (e.g. from your plotting-style module) if you
# already define C_SPINE elsewhere -- this is just a local default so the
# function runs standalone.
C_SPINE = "#444444"


def _lighten(rgb, factor=0.2):
    """Blend an RGB tuple toward white by `factor` (0 = unchanged, 1 = white)."""
    r, g, b = rgb
    return (r + (1 - r) * factor, g + (1 - g) * factor, b + (1 - b) * factor)


# ---------------------------------------------------------------------------
# 1. Significance mask
# ---------------------------------------------------------------------------

def _significance_mask(B_mean, B_std, k_folds, alpha=0.05):
    """
    Same chance-baseline delta-method logit test used throughout this
    pipeline (plot_robust_data_driven_clusters step 1): a vertex is
    "significant" for a given state if its emission probability is
    statistically distinguishable from the uniform chance baseline 1/V,
    using ordinary fold-to-fold SEM (not NB-corrected -- consistent with
    the earlier decision to keep this specific test as standard,
    uncorrected descriptive statistics, reserving NB correction for the
    paired model-comparison tables elsewhere in the paper).

    Returns
    -------
    (n_E, n_V) boolean array. True = vertex v is a significant member of
    state e's support (i.e. above chance baseline at the given alpha).
    """
    n_E, n_V = B_mean.shape
    epsilon = 1e-5
    t_critical = 2.26  # one-tailed ~95% critical value, df ~ k_folds-1

    p = np.clip(B_mean, epsilon, 1 - epsilon)
    chance_baseline = 1.0 / n_V
    logit_p = np.log(p / (1 - p))
    logit_baseline = np.log(chance_baseline / (1 - chance_baseline))
    std_logit = B_std / (p * (1 - p))
    se_logit = (std_logit / np.sqrt(k_folds)) + 1e-9
    t_matrix = (logit_p - logit_baseline) / se_logit

    return t_matrix >= t_critical  # (n_E, n_V) boolean


# ---------------------------------------------------------------------------
# 2. Single-pair subset test (K_small vs K_large)
# ---------------------------------------------------------------------------

def compute_hyperedge_subset_fraction(B_small, B_std_small, B_large, B_std_large,
                                      k_folds, alpha=0.05, tolerance=0,
                                      verbose=True):
    """
    For each hyperedge (state) at the LARGER K, checks whether its set of
    significant vertices is a SUBSET of the significant vertex set of some
    hyperedge at the SMALLER K -- i.e. whether K_large's hyperedges are
    genuine refinements (subdivisions) of K_small's hyperedges, rather
    than unrelated groupings. This is a direct, literal test of the
    refinement claim, complementary to the continuous Jensen-Shannon
    similarity heatmap: a hyperedge either IS a subset of some coarser
    hyperedge, or it is not.

    tolerance: number of "extra" vertices (present in the K_large
    hyperedge's support but absent from the candidate K_small hyperedge's
    support) still permitted for the match to count as a subset. 0 means
    a strict subset is required; use a small positive value (e.g. 1) to
    allow for minor estimation noise at the boundary.

    B_std_small/B_std_large and k_folds are required to compute the
    significance masks (see _significance_mask); if B_small/B_large were
    fit with a different number of folds, call this function separately
    per matrix with the correct k_folds and pass in the resulting masks
    directly instead (see compute_hyperedge_subset_fraction_from_masks
    below).

    Returns
    -------
    See _subset_fraction_from_masks docstring for the full field list
    (fraction, n_subset, n_total_nonempty, matches, plus the added
    unique/orphan/jaccard/support diagnostics).
    """
    mask_small = _significance_mask(B_small, B_std_small, k_folds, alpha=alpha)
    mask_large = _significance_mask(B_large, B_std_large, k_folds, alpha=alpha)
    return _subset_fraction_from_masks(mask_small, mask_large, tolerance=tolerance,
                                       verbose=verbose)


def compute_hyperedge_subset_fraction_from_masks(mask_small, mask_large,
                                                  tolerance=0, verbose=True):
    """
    Same as compute_hyperedge_subset_fraction, but takes precomputed
    boolean significance masks directly -- use this if B_small and
    B_large were fit with different k_folds (and therefore need separate
    _significance_mask calls with their own correct k_folds before
    calling this function).
    """
    return _subset_fraction_from_masks(mask_small, mask_large, tolerance=tolerance,
                                       verbose=verbose)


def _subset_fraction_from_masks(mask_small, mask_large, tolerance=0, verbose=True):
    """
    Core subset test between two masks, PLUS consistency diagnostics:

      - fraction / n_subset / n_total_nonempty / matches:
            the original literal subset test (K_large hyperedge subset of
            >=1 K_small hyperedge).
      - n_unique_match / n_ambiguous_match / unique_fraction:
            among states that pass, how many matched EXACTLY one K_small
            parent vs. more than one (ambiguous correspondence).
      - n_small_orphaned / n_small_nonempty / orphan_fraction:
            non-empty K_small states that were never matched by ANY
            K_large state (i.e. vanished going up in K) -- the original
            test is blind to this since it only looks large->small.
      - avg_support_small / avg_support_large:
            mean support size (n significant vertices) at each K --
            descriptive context for whether refinement is "specializing".
      - avg_jaccard:
            mean, over non-empty K_large states, of each state's BEST
            Jaccard overlap with any K_small state -- a continuous
            magnitude on top of the binary subset pass/fail (subset can
            hold trivially if the K_small support is much larger; Jaccard
            penalizes that).
    """
    n_small = mask_small.shape[0]
    n_large = mask_large.shape[0]

    n_subset = 0
    n_total_nonempty = 0
    n_unique_match = 0
    n_ambiguous_match = 0
    matches = {}
    jaccard_best = []
    small_used = set()

    for j in range(n_large):
        large_support = mask_large[j]
        support_size = large_support.sum()
        if support_size == 0:
            continue  # empty support -- exclude from denominator
        n_total_nonempty += 1

        matching_small_states = []
        best_jaccard = 0.0
        for i in range(n_small):
            small_support = mask_small[i]
            n_extra = (large_support & ~small_support).sum()
            union = (large_support | small_support).sum()
            inter = (large_support & small_support).sum()
            jaccard = inter / union if union > 0 else 0.0
            best_jaccard = max(best_jaccard, jaccard)
            if n_extra <= tolerance:
                matching_small_states.append(i)

        jaccard_best.append(best_jaccard)

        if matching_small_states:
            n_subset += 1
            matches[j] = matching_small_states
            small_used.update(matching_small_states)
            if len(matching_small_states) == 1:
                n_unique_match += 1
            else:
                n_ambiguous_match += 1

        if verbose:
            status = (f"subset of {matching_small_states}" if matching_small_states
                      else "NOT a subset of any K_small state")
            print(f"  K_large state {j} (support size {support_size}): {status}")

    fraction = n_subset / n_total_nonempty if n_total_nonempty > 0 else float('nan')
    unique_fraction = n_unique_match / n_subset if n_subset > 0 else float('nan')

    small_nonempty_idx = set(np.where(mask_small.sum(axis=1) > 0)[0])
    n_small_nonempty = len(small_nonempty_idx)
    n_small_orphaned = n_small_nonempty - len(small_used & small_nonempty_idx)
    orphan_fraction = n_small_orphaned / n_small_nonempty if n_small_nonempty > 0 else float('nan')

    avg_support_small = mask_small.sum(axis=1).mean()
    avg_support_large = mask_large.sum(axis=1).mean()
    avg_jaccard = float(np.mean(jaccard_best)) if jaccard_best else float('nan')

    if verbose:
        print(f"\n{n_subset}/{n_total_nonempty} non-empty K_large hyperedges "
             f"are subsets of at least one K_small hyperedge "
             f"(tolerance={tolerance}): {fraction:.1%}")
        print(f"  of which unique-parent: {n_unique_match} ({unique_fraction:.1%}), "
             f"ambiguous (>1 parent): {n_ambiguous_match}")
        print(f"  orphaned K_small states (never matched): {n_small_orphaned}/{n_small_nonempty} "
             f"({orphan_fraction:.1%})")
        print(f"  avg support size: small={avg_support_small:.2f}, large={avg_support_large:.2f}")
        print(f"  avg best-match Jaccard overlap: {avg_jaccard:.3f}")

    return {
        'fraction': fraction,
        'n_subset': n_subset,
        'n_total_nonempty': n_total_nonempty,
        'matches': matches,
        'n_unique_match': n_unique_match,
        'n_ambiguous_match': n_ambiguous_match,
        'unique_fraction': unique_fraction,
        'orphan_fraction': orphan_fraction,
        'n_small_orphaned': n_small_orphaned,
        'n_small_nonempty': n_small_nonempty,
        'avg_support_small': avg_support_small,
        'avg_support_large': avg_support_large,
        'avg_jaccard': avg_jaccard,
    }


# ---------------------------------------------------------------------------
# 3. Loading B matrices across a range of K
# ---------------------------------------------------------------------------

def load_B_matrices_across_K(SEED_DIR, K_values, R=None, loader="aligned"):
    """
    Loads B, B_std, and k_folds for each K in K_values, ready to feed
    directly into compute_subset_fraction_across_K / plot_subset_fraction_across_K
    / compute_within_K_redundancy_across_K.

    loader="aligned" (default): uses aggregate_B_matrices_aligned(SEED_DIR, K, return_stack=True)
    loader="folds": uses average_B_across_folds(SEED_DIR, K, R, return_stack=True)
        -- requires R.

    Returns
    -------
    B_list, B_std_list, k_folds_list, K_list
        All aligned 1:1, in the same order as K_values.
    """
    B_list, B_std_list, k_folds_list = [], [], []
    for K in K_values:
        if loader == "aligned":
            B, B_std, n_folds, _, _ = aggregate_B_matrices_aligned(SEED_DIR, K, return_stack=True)
        elif loader == "folds":
            if R is None:
                raise ValueError("R is required when loader='folds'")
            B, B_std, n_folds, _ = average_B_across_folds(SEED_DIR, K, R, return_stack=True)
        else:
            raise ValueError(f"Unknown loader: {loader!r}")

        # catch shape mismatches immediately instead of silently
        assert B.shape[0] == K, (
            f"loaded B for K={K} has {B.shape[0]} rows -- shape mismatch, "
            f"check the loader/path for this K before proceeding"
        )
        B_list.append(B)
        B_std_list.append(B_std)
        k_folds_list.append(n_folds)
    return B_list, B_std_list, k_folds_list, list(K_values)


# ---------------------------------------------------------------------------
# 4. Cross-K subset fraction (consecutive K pairs)
# ---------------------------------------------------------------------------

def compute_subset_fraction_across_K(B_list, B_std_list, K_list, k_folds,
                                      alpha=0.05, tolerance=0, verbose=False):
    """
    Given B matrices fit at a sequence of increasing K values, computes,
    for each consecutive pair (K_list[i-1] -> K_list[i]), the fraction of
    K_list[i]'s hyperedges that are a subset of at least one hyperedge at
    K_list[i-1] -- i.e. each matrix is tested as a refinement of ONLY the
    matrix immediately before it in the sequence, not of every smaller K.

    Parameters
    ----------
    B_list, B_std_list : list of ndarray
        B_list[i], B_std_list[i] are the mean/std emission matrices for
        K_list[i]. Must be given in the same increasing-K order as K_list.
    K_list : list of int
        Sorted ascending, 1:1 with B_list/B_std_list.
    k_folds : int or list of int
        Folds used to fit each B. A single int is broadcast to all K's;
        a list must match len(K_list).
    verbose : bool
        Print per-K subset details as each pair is processed.

    Returns
    -------
    dict with:
      'K_pairs': list of (K_small, K_large) tuples, one per consecutive step
      'fractions': list of float, subset fraction per step
      'n_subset', 'n_total_nonempty': lists of int, per step
      'results': list of the full per-step dict from
                 _subset_fraction_from_masks (includes unique/orphan/
                 jaccard/support diagnostics)
    """
    n = len(B_list)
    assert len(B_std_list) == n and len(K_list) == n, \
        "B_list, B_std_list, K_list must all be the same length"
    assert list(K_list) == sorted(K_list), "K_list must be sorted ascending"

    if isinstance(k_folds, (int, np.integer)):
        k_folds_list = [k_folds] * n
    else:
        k_folds_list = list(k_folds)
        assert len(k_folds_list) == n, "k_folds list must match len(K_list)"

    # Compute each significance mask once (not once per pair)
    masks = [_significance_mask(B_list[i], B_std_list[i], k_folds_list[i], alpha=alpha)
             for i in range(n)]

    K_pairs, fractions, n_subset_list, n_total_list, results = [], [], [], [], []

    for i in range(1, n):
        K_small, K_large = K_list[i - 1], K_list[i]
        if verbose:
            print(f"\n=== K={K_small} -> K={K_large} ===")
        res = _subset_fraction_from_masks(masks[i - 1], masks[i],
                                          tolerance=tolerance, verbose=verbose)
        K_pairs.append((K_small, K_large))
        fractions.append(res['fraction'])
        n_subset_list.append(res['n_subset'])
        n_total_list.append(res['n_total_nonempty'])
        results.append(res)

    return {
        'K_pairs': K_pairs,
        'fractions': fractions,
        'n_subset': n_subset_list,
        'n_total_nonempty': n_total_list,
        'results': results,
    }


# ---------------------------------------------------------------------------
# 5. Within-K redundancy (do new states at higher K duplicate existing ones?)
# ---------------------------------------------------------------------------

def compute_within_K_redundancy(mask, jaccard_threshold=0.8):
    """
    Measures redundancy AMONG hyperedges at a single K -- i.e. whether
    increasing K is producing genuinely distinct new states, or just
    near-copies of existing ones.

    For each non-empty state, finds its best Jaccard overlap against any
    OTHER state at the same K (self excluded). Also counts unique pairs
    of states whose overlap exceeds jaccard_threshold -- "near-duplicates".

    jaccard_threshold: overlap above which two states are considered
    near-duplicates (0.8 default, i.e. 80% of their combined support
    is shared).

    Returns
    -------
    dict with:
      'avg_best_other_jaccard': float, mean (over non-empty states) of
          each state's best overlap with any other state -- high values
          mean states are, on average, redundant with something else
      'best_other_jaccard': per-state array (nan for empty-support states)
      'n_duplicate_pairs': int, count of unique (i, j) pairs with
          jaccard >= jaccard_threshold
      'duplicate_pairs': list of (i, j, jaccard) for those pairs
      'frac_states_with_duplicate': fraction of non-empty states that
          have AT LEAST ONE near-duplicate partner
      'n_nonempty': int
      'avg_support': float, mean support size
    """
    n_E = mask.shape[0]
    support_sizes = mask.sum(axis=1)
    nonempty = support_sizes > 0
    n_nonempty = int(nonempty.sum())

    best_other_jaccard = np.full(n_E, np.nan)
    has_duplicate = np.zeros(n_E, dtype=bool)
    duplicate_pairs = []

    for i in range(n_E):
        if not nonempty[i]:
            continue
        best = 0.0
        for j in range(n_E):
            if i == j or not nonempty[j]:
                continue
            inter = (mask[i] & mask[j]).sum()
            union = (mask[i] | mask[j]).sum()
            jacc = inter / union if union > 0 else 0.0
            best = max(best, jacc)
            if j > i and jacc >= jaccard_threshold:
                duplicate_pairs.append((i, j, jacc))
                has_duplicate[i] = True
                has_duplicate[j] = True
        best_other_jaccard[i] = best

    avg_best_other_jaccard = float(np.nanmean(best_other_jaccard)) if n_nonempty > 0 else float('nan')
    frac_states_with_duplicate = float(has_duplicate[nonempty].mean()) if n_nonempty > 0 else float('nan')

    return {
        'avg_best_other_jaccard': avg_best_other_jaccard,
        'best_other_jaccard': best_other_jaccard,
        'n_duplicate_pairs': len(duplicate_pairs),
        'duplicate_pairs': duplicate_pairs,
        'frac_states_with_duplicate': frac_states_with_duplicate,
        'n_nonempty': n_nonempty,
        'avg_support': float(support_sizes.mean()),
    }


def compute_within_K_redundancy_across_K(B_list, B_std_list, K_list, k_folds,
                                         alpha=0.05, jaccard_threshold=0.8):
    """
    Computes within-K redundancy (compute_within_K_redundancy) separately
    for each K in K_list, to see whether redundancy grows as K increases
    -- i.e. whether new states added at higher K are genuinely novel or
    are duplicating existing ones.

    Returns
    -------
    dict with per-K lists: K_list, avg_best_other_jaccard,
    frac_states_with_duplicate, n_duplicate_pairs, avg_support,
    n_nonempty, plus 'results' (full per-K dicts).
    """
    n = len(K_list)
    if isinstance(k_folds, (int, np.integer)):
        k_folds_list = [k_folds] * n
    else:
        k_folds_list = list(k_folds)

    results = []
    for i in range(n):
        mask = _significance_mask(B_list[i], B_std_list[i], k_folds_list[i], alpha=alpha)
        res = compute_within_K_redundancy(mask, jaccard_threshold=jaccard_threshold)
        results.append(res)

    return {
        'K_list': list(K_list),
        'avg_best_other_jaccard': [r['avg_best_other_jaccard'] for r in results],
        'frac_states_with_duplicate': [r['frac_states_with_duplicate'] for r in results],
        'n_duplicate_pairs': [r['n_duplicate_pairs'] for r in results],
        'avg_support': [r['avg_support'] for r in results],
        'n_nonempty': [r['n_nonempty'] for r in results],
        'results': results,
    }


# ---------------------------------------------------------------------------
# 6. Plots
# ---------------------------------------------------------------------------

def plot_subset_fraction_across_K(B_list, B_std_list, K_list, k_folds,
                                  alpha=0.05, tolerance=0, ax=None,
                                  title="Refinement consistency across K",
                                  out_path=None, verbose=False):
    """
    Computes (via compute_subset_fraction_across_K) and plots the fraction
    of hyperedges at each K that are a subset of at least one hyperedge at
    the immediately preceding (smaller) K in the sequence.

    Returns
    -------
    ax, result  (result is the dict from compute_subset_fraction_across_K)
    """
    result = compute_subset_fraction_across_K(B_list, B_std_list, K_list, k_folds,
                                              alpha=alpha, tolerance=tolerance,
                                              verbose=verbose)

    standalone = ax is None
    if standalone:
        fig, ax = plt.subplots(figsize=(6, 4), layout="constrained")
    else:
        fig = ax.figure

    x = [K_large for (_, K_large) in result['K_pairs']]
    y = result['fractions']

    ax.plot(x, y, marker='o', color='#0072B2', linewidth=1.5)
    ax.set_ylim(-0.05, 1.05)
    ax.set_xticks(x)
    ax.set_xlabel(r"$K_{\mathrm{large}}$ (each step vs. its immediate predecessor)", labelpad=8)
    ax.set_ylabel("Fraction of subset hyperedges", labelpad=8)
    ax.set_title(title, fontweight="bold", pad=14)

    for xi, yi, ns, nt in zip(x, y, result['n_subset'], result['n_total_nonempty']):
        ax.annotate(f"{ns}/{nt}", (xi, yi), textcoords="offset points",
                   xytext=(0, 8), ha='center', fontsize=8)

    if standalone and out_path:
        fig.savefig(out_path, bbox_inches='tight')
        plt.close(fig)
        print(f"saved → {out_path}")

    return ax, result


def plot_within_K_redundancy(redundancy_result, ax=None, out_path=None,
                             title="Within-K redundancy across K"):
    """
    Plots avg best-other Jaccard and fraction of states with a near-
    duplicate, across K, from compute_within_K_redundancy_across_K's output.
    """
    standalone = ax is None
    if standalone:
        fig, ax = plt.subplots(figsize=(6, 4), layout="constrained")
    else:
        fig = ax.figure

    K = redundancy_result['K_list']
    ax.plot(K, redundancy_result['avg_best_other_jaccard'], marker='o',
            color='#D55E00', label='Avg. best-other Jaccard')
    ax.plot(K, redundancy_result['frac_states_with_duplicate'], marker='s',
            color='#0072B2', label='Frac. states w/ near-duplicate')
    ax.set_ylim(-0.05, 1.05)
    ax.set_xticks(K)
    ax.set_xlabel("K", labelpad=8)
    ax.set_ylabel("Redundancy", labelpad=8)
    ax.set_title(title, fontweight="bold", pad=14)
    ax.legend(fontsize=9)

    if standalone and out_path:
        fig.savefig(out_path, bbox_inches='tight')
        plt.close(fig)
        print(f"saved → {out_path}")

    return ax


# ---------------------------------------------------------------------------
# 7. LaTeX tables
# ---------------------------------------------------------------------------

def compute_primary_assignments_from_mask(mask):
    """
    Converts a (n_E, n_V) significance mask (see _significance_mask) into a
    per-vertex label, for use as the "assignments" dict expected by an
    alluvial/Sankey-style evolution plot. This is a drop-in replacement
    for a separate "dominant state assignment" rule: instead of forcing
    every vertex into exactly one state via some other criterion (e.g.
    argmax emission probability), it reuses the SAME significance test
    already used throughout this file, and only differs on how many
    states pass that test for a given vertex:

      - significant for EXACTLY ONE state e  -> label = e (that state is
        this vertex's unambiguous primary group)
      - significant for ZERO states          -> label = "Fail"
                                                 (no group membership)
      - significant for TWO OR MORE states   -> label = "Ambiguous"
                                                 (has group membership,
                                                 but no single primary group
                                                 -- this is exactly what
                                                 multi-significance means
                                                 under the mask test, so no
                                                 separate ambiguity rule is
                                                 needed)

    Returns
    -------
    dict {vertex_index: state_index | "Fail" | "Ambiguous"}
    """
    n_E, n_V = mask.shape
    assignments = {}
    for v in range(n_V):
        sig_states = np.where(mask[:, v])[0]
        if len(sig_states) == 0:
            assignments[v] = "Fail"
        elif len(sig_states) == 1:
            assignments[v] = int(sig_states[0])
        else:
            assignments[v] = "Ambiguous"
    return assignments


def plot_hyperedge_evolution(data_by_k, out_path, alpha=0.05,
                             title="", figsize=(15, 12),
                             column_gap=1.2, outer_gap_mult=1.1, box_width=0.78,
                             min_ribbon_alpha=0.28, max_ribbon_alpha=0.88,
                             manual_labels=None, manual_colors=None,
                             fail_height_scale=0.3,
                             ambiguous_height_scale=0.5,
                             n_barycenter_passes=4):
    """
    Alluvial (Sankey-style) diagram of hyperedge lineage across K, adapted
    from a dominant-assignment version of this plot to instead use the
    SAME significance mask used everywhere else in this file
    (_significance_mask), via compute_primary_assignments_from_mask.
    Every vertex still gets exactly one label per K for drawing purposes
    (this plot draws a partition, not an overlapping structure -- for the
    overlapping picture, i.e. seeing ALL significant memberships rather
    than a single primary one, use plot_clustree instead), but that label
    is now derived directly from the significance test rather than a
    separate dominance rule: "Fail" = significant for no state, a state
    index = significant for exactly one, "Ambiguous" = significant for
    more than one simultaneously.

    Parameters
    ----------
    data_by_k : dict {K: (B_mean, B_std, k_folds)}
        One entry per K to plot, in the order you want them drawn
        left-to-right (dict insertion order is preserved). k_folds may
        differ per K (e.g. K=15 fit with 10 folds, K=23 with a different
        count) -- each K's mask is computed with its own k_folds.
    alpha : passed through for API symmetry with the rest of this file;
        the underlying t_critical=2.26 in _significance_mask is currently
        fixed rather than derived from alpha (see _significance_mask).
    out_path : where to save the figure.
    manual_labels : optional dict {K: {state_id: "label text"}} to
        override the default "S{state_id}" box label.
    manual_colors : optional dict {K: {state_id: "#hexcolor"}} to override
        the automatic lineage-based color for a specific (K, state) box --
        useful for states mostly populated by former Fail/Ambiguous
        vertices, which shouldn't inherit an arbitrary leftover palette
        color.
    Remaining parameters control layout/height-scaling/ribbon-opacity and
    match the original alluvial plot's parameters directly.
    """
    manual_labels = manual_labels or {}
    manual_colors = manual_colors or {}
    k_values = list(data_by_k.keys())
    n_cols = len(k_values)

    # 1. Compute PRIMARY assignments (mask-based) for every K
    assignments_by_k = {}
    for K in k_values:
        B_mean, B_std, k_folds = data_by_k[K]
        mask = _significance_mask(B_mean, B_std, k_folds, alpha=alpha)
        assignments_by_k[K] = compute_primary_assignments_from_mask(mask)

    def _count_for_state(assignments_dict, s):
        return sum(1 for label in assignments_dict.values() if label == s)

    def raw_states(assignments):
        all_states = set()
        for label in assignments.values():
            if isinstance(label, int):
                all_states.add(label)
        return sorted(all_states)
    col_states_raw = {K: raw_states(assignments_by_k[K]) for K in k_values}

    def flow_between(K0, K1, s0, s1):
        a0, a1 = assignments_by_k[K0], assignments_by_k[K1]
        shared = set(a0.keys()) & set(a1.keys())
        return sum(1 for v in shared if a0[v] == s0 and a1[v] == s1)

    def total_outflow(K0, K1, s0):
        """All flow leaving s0 (K0) into ANY state at K1, incl. Fail/Ambiguous."""
        return sum(flow_between(K0, K1, s0, s1) for s1 in col_states_raw.get(K1, []) + ["Fail", "Ambiguous"])

    # ------------------------------------------------------------------
    # 2. Ordering: barycenter heuristic to reduce ribbon crossings.
    # ------------------------------------------------------------------
    order = {}
    order[k_values[0]] = sorted(
        col_states_raw[k_values[0]],
        key=lambda s: -sum(1 for v in assignments_by_k[k_values[0]].values() if v == s)
    )

    for i in range(1, n_cols):
        K0, K1 = k_values[i - 1], k_values[i]
        pos0 = {s: idx for idx, s in enumerate(order[K0])}
        states1 = col_states_raw[K1]

        def barycenter(s1):
            weights = [(flow_between(K0, K1, s0, s1), pos0[s0]) for s0 in order[K0]]
            total = sum(w for w, _ in weights)
            if total == 0:
                return len(order[K0]) / 2
            return sum(w * p for w, p in weights) / total

        order[K1] = sorted(states1, key=barycenter)

    for _ in range(n_barycenter_passes):
        for i in range(1, n_cols):
            K0, K1 = k_values[i - 1], k_values[i]
            pos0 = {s: idx for idx, s in enumerate(order[K0])}

            def barycenter(s1):
                weights = [(flow_between(K0, K1, s0, s1), pos0[s0]) for s0 in order[K0]]
                total = sum(w for w, _ in weights)
                if total == 0:
                    return order[K1].index(s1)
                return sum(w * p for w, p in weights) / total

            order[K1] = sorted(order[K1], key=barycenter)

    for K in k_values:
        labels = set(assignments_by_k[K].values())
        if "Ambiguous" in labels:
            order[K] = order[K] + ["Ambiguous"]
        if "Fail" in labels:
            order[K] = order[K] + ["Fail"]

    col_states = order

    # ------------------------------------------------------------------
    # 3. Lineage-based coloring with pure-carryover detection + blending.
    # ------------------------------------------------------------------
    BASE_PALETTE = ["#1f77b4", "#009E73", "#ff7f0e", "#9467bd", "#8c564b",
                    "#e377c2", "#17becf", "#bcbd22", "#7f7f7f", "#D55E00"]
    FAIL_COLOR = "#999999"
    AMBIGUOUS_COLOR = "#CC79A7"  # soft pink

    def _blend(colors_weights):
        """Weighted average of RGB colors. colors_weights: list of (rgb, weight)."""
        total = sum(w for _, w in colors_weights)
        r = sum(c[0] * w for c, w in colors_weights) / total
        g = sum(c[1] * w for c, w in colors_weights) / total
        b = sum(c[2] * w for c, w in colors_weights) / total
        return (r, g, b)

    color_of = {}
    for idx, s in enumerate(col_states[k_values[0]]):
        if s in ("Fail", "Ambiguous"):
            continue
        color_of[(k_values[0], s)] = to_rgb(BASE_PALETTE[idx % len(BASE_PALETTE)])
    if "Ambiguous" in col_states[k_values[0]]:
        color_of[(k_values[0], "Ambiguous")] = to_rgb(AMBIGUOUS_COLOR)
    if "Fail" in col_states[k_values[0]]:
        color_of[(k_values[0], "Fail")] = to_rgb(FAIL_COLOR)

    for i in range(1, n_cols):
        K0, K1 = k_values[i - 1], k_values[i]
        for s1 in col_states[K1]:
            if s1 == "Fail":
                color_of[(K1, s1)] = to_rgb(FAIL_COLOR)
                continue
            if s1 == "Ambiguous":
                color_of[(K1, s1)] = to_rgb(AMBIGUOUS_COLOR)
                continue

            flows = [(flow_between(K0, K1, s0, s1), s0) for s0 in col_states[K0]
                     if s0 not in ("Fail", "Ambiguous")]
            flows = [(f, s0) for f, s0 in flows if f > 0]
            flows.sort(reverse=True)

            if not flows:
                used = {tuple(np.round(c, 3)) for (kk, ss), c in color_of.items() if kk == K1}
                for cand in BASE_PALETTE:
                    rgb = to_rgb(cand)
                    if tuple(np.round(rgb, 3)) not in used:
                        color_of[(K1, s1)] = rgb
                        break

            elif len(flows) == 1:
                f, parent = flows[0]
                child_count = _count_for_state(assignments_by_k[K1], s1)
                parent_count = _count_for_state(assignments_by_k[K0], parent)
                parent_total_out = total_outflow(K0, K1, parent)
                if f == child_count == parent_count == parent_total_out:
                    color_of[(K1, s1)] = color_of[(K0, parent)]
                else:
                    color_of[(K1, s1)] = _lighten(color_of[(K0, parent)], 0.18)

            else:
                weighted = [(color_of[(K0, p)], f) for f, p in flows]
                blended = _blend(weighted)
                color_of[(K1, s1)] = _lighten(blended, 0.10)

    for K, state_colors in manual_colors.items():
        for s, hexcolor in state_colors.items():
            color_of[(K, s)] = to_rgb(hexcolor)
            print(f"Override applied: K={K}, state={s} -> {hexcolor}")

    # ------------------------------------------------------------------
    # 4. Layout + drawing
    # ------------------------------------------------------------------
    fig, ax = plt.subplots(figsize=figsize)
    x_positions = {}
    cursor = 0.0
    for i, K in enumerate(k_values):
        x_positions[K] = cursor
        if i < n_cols - 1:
            is_outer_gap = (i == 0) or (i == n_cols - 2)
            gap = column_gap * outer_gap_mult if is_outer_gap else column_gap
            cursor += gap

    def _h_mult(s):
        if s == "Fail":
            return fail_height_scale
        if s == "Ambiguous":
            return ambiguous_height_scale
        return 1.0

    node_boxes = {}
    for K in k_values:
        states = col_states[K]
        counts = [_count_for_state(assignments_by_k[K], s) for s in states]
        total = sum(c * _h_mult(s) for s, c in zip(states, counts))
        gap = 0.03 * total
        y = 0.0
        for s, c in zip(states, counts):
            h = c * _h_mult(s)
            color = color_of[(K, s)]
            x = x_positions[K]
            rect = patches.FancyBboxPatch(
                (x - box_width / 2, y), box_width, h,
                boxstyle="round,pad=0.01", linewidth=plt.rcParams["axes.linewidth"],
                edgecolor=C_SPINE, facecolor=color, zorder=3,
                clip_on=False)
            ax.add_patch(rect)
            default_label = "Fail" if s == "Fail" else ("Ambiguous" if s == "Ambiguous" else f"S{s}")
            label = manual_labels.get(K, {}).get(s, default_label)
            ax.text(x, y + h / 2, label, ha="center", va="center",
                   fontsize=plt.rcParams["legend.fontsize"], fontweight="normal",
                   zorder=4, color="black")
            node_boxes[(K, s)] = (x, y, y + h)
            y += h + gap

    max_top = max(top for (_, _, top) in node_boxes.values())
    ax.set_xlim(-box_width / 2 - 0.05, x_positions[k_values[-1]] + box_width / 2 + 0.05)
    ax.set_ylim(-max_top * 0.02, max_top * 1.05)

    def _darken(rgb, factor=0.35):
        r, g, b = rgb
        return (r * (1 - factor), g * (1 - factor), b * (1 - factor))

    def bezier_ribbon(x0, y0_lo, y0_hi, x1, y1_lo, y1_hi, color, alpha_):
        cx = (x0 + x1) / 2
        verts = [
            (x0, y0_lo), (cx, y0_lo), (cx, y1_lo), (x1, y1_lo),
            (x1, y1_hi), (cx, y1_hi), (cx, y0_hi), (x0, y0_hi),
            (x0, y0_lo),
        ]
        codes = [MplPath.MOVETO, MplPath.CURVE4, MplPath.CURVE4, MplPath.CURVE4,
                MplPath.LINETO, MplPath.CURVE4, MplPath.CURVE4, MplPath.CURVE4,
                MplPath.CLOSEPOLY]
        path = MplPath(verts, codes)
        edge_color = _darken(color, 0.35)
        ax.add_patch(patches.PathPatch(path, facecolor=color, edgecolor=edge_color,
                                       linewidth=0.4, alpha=alpha_, zorder=1,
                                       clip_on=False))

    all_flows = []
    for i in range(n_cols - 1):
        K0, K1 = k_values[i], k_values[i + 1]
        for s0 in col_states[K0]:
            for s1 in col_states[K1]:
                f = flow_between(K0, K1, s0, s1)
                if f > 0:
                    all_flows.append(f)
    max_flow = max(all_flows) if all_flows else 1

    for i in range(n_cols - 1):
        K0, K1 = k_values[i], k_values[i + 1]
        cursor0 = {s: node_boxes[(K0, s)][1] for s in col_states[K0]}
        cursor1 = {s: node_boxes[(K1, s)][1] for s in col_states[K1]}

        for s0 in col_states[K0]:
            for s1 in col_states[K1]:
                flow = flow_between(K0, K1, s0, s1)
                if flow == 0:
                    continue
                x0, _, _ = node_boxes[(K0, s0)]
                x1, _, _ = node_boxes[(K1, s1)]

                flow0 = flow * _h_mult(s0)
                flow1 = flow * _h_mult(s1)

                y0_lo = cursor0[s0]; y0_hi = y0_lo + flow0; cursor0[s0] = y0_hi
                y1_lo = cursor1[s1]; y1_hi = y1_lo + flow1; cursor1[s1] = y1_hi

                color = color_of[(K0, s0)]
                ribbon_alpha = min_ribbon_alpha + (max_ribbon_alpha - min_ribbon_alpha) * (flow / max_flow)
                bezier_ribbon(x0 + box_width / 2, y0_lo, y0_hi,
                             x1 - box_width / 2, y1_lo, y1_hi, color, ribbon_alpha)

    ax.set_xticks(list(x_positions.values()))
    ax.set_xticklabels([f"$K={K}$" for K in k_values], fontsize=24)
    ax.set_yticks([])
    for spine in ["top", "right", "left"]:
        ax.spines[spine].set_visible(False)
    ax.spines["bottom"].set_linewidth(plt.rcParams["axes.linewidth"])
    ax.spines["bottom"].set_color(C_SPINE)
    if title:
        ax.set_title(title, pad=14)

    legend_handles = [
        patches.Patch(facecolor=to_rgb(AMBIGUOUS_COLOR), edgecolor=C_SPINE,
                     label="Ambiguous: significant for >1 state (membership, no single primary group)"),
        patches.Patch(facecolor=to_rgb(FAIL_COLOR), edgecolor=C_SPINE,
                     label="Fail: significant for 0 states (no group membership)"),
    ]
    ax.legend(handles=legend_handles, loc="upper center",
             bbox_to_anchor=(0.5, -0.08), bbox_transform=ax.transAxes,
             ncol=2, frameon=False,
             fontsize=plt.rcParams["xtick.labelsize"],
             handlelength=1.4, handletextpad=0.6, columnspacing=1.5)

    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight", dpi=300)
    plt.close(fig)
    print(f"saved -> {out_path}")


def _generate_palette(n):
    """
    Generates n visually distinct colors by sampling matplotlib's tab20 /
    tab20b / tab20c colormaps in sequence (20 distinct colors each --
    concatenated to support reference K's with more than 20 states
    without repeating). Returns a list of RGB tuples, length n.
    """
    cmaps = ["tab20", "tab20b", "tab20c"]
    colors = []
    for name in cmaps:
        cmap = plt.get_cmap(name)
        colors.extend([cmap(i) for i in range(cmap.N)])
    if n > len(colors):
        # fall back to a continuous colormap if we somehow need more than 60
        extra_cmap = plt.get_cmap("hsv")
        colors.extend([extra_cmap(i / n) for i in range(n)])
    return [tuple(c[:3]) for c in colors[:n]]


def plot_hyperedge_evolution_overlapping(data_by_k, out_path, alpha=0.05,
                                         tolerance=0,
                                         title="", figsize=(15, 12),
                                         column_gap=1.2, outer_gap_mult=1.1,
                                         box_width=0.78,
                                         min_ribbon_alpha=0.28, max_ribbon_alpha=0.88,
                                         manual_labels=None, manual_colors=None,
                                         fail_height_scale=0.3,
                                         n_barycenter_passes=4):
    """
    Alluvial-style diagram tracking hyperedges from a FIXED REFERENCE K
    (the first key in data_by_k -- e.g. your ground-truth-validated K=15)
    across increasing K, WITHOUT forcing an exclusive vertex->state
    assignment. Since the ground truth is a hypergraph with genuinely
    overlapping hyperedges, a vertex can (and generally will) be
    significant for several states at once -- so unlike
    plot_hyperedge_evolution, there is no "Ambiguous" category here:
    multi-membership is the expected, normal case, and every ribbon is
    computed directly from mask overlaps (mask_a & mask_b), meaning a
    single vertex correctly contributes flow into MULTIPLE destination
    states simultaneously rather than being forced to pick one.

    "Fail" is still kept as a category, since "significant for zero
    states" remains a meaningful, real condition even when overlap is
    allowed elsewhere.

    Because flows are overlap-based rather than partition-based, flow
    volumes are NOT conserved across a column the way they would be in a
    classic Sankey diagram: the total outflow from a single reference
    state can exceed its own support size, if that support is shared
    across several children. This is intentional -- it IS the signal
    you're looking for (a K=15 hyperedge whose vertices scatter into
    several overlapping K=23 hyperedges simultaneously, rather than
    cleanly refining into one lineage).

    Parameters
    ----------
    data_by_k : dict {K: (B_mean, B_std, k_folds)}
        Insertion order matters: the FIRST entry is the reference K whose
        hyperedges get fixed, distinct base colors; every later K's boxes
        are colored by blending from whichever reference-lineage
        states they overlap with.
    tolerance : passed to the "identical support" check used to decide
        whether a child box should inherit its parent's color EXACTLY
        (no lightening) -- 0 means the two supports must match exactly
        (symmetric difference size 0) to count as a pure carryover.
    Remaining parameters match plot_hyperedge_evolution directly
    (layout, ribbon opacity, height scaling, manual overrides).
    """
    manual_labels = manual_labels or {}
    manual_colors = manual_colors or {}
    k_values = list(data_by_k.keys())
    n_cols = len(k_values)

    # ------------------------------------------------------------------
    # 1. Masks per K, plus a synthetic "Fail" row (vertices significant
    #    for NO state at that K) folded into the same array so it can be
    #    treated symmetrically in every overlap computation below.
    # ------------------------------------------------------------------
    masks_by_k = {}
    state_ids_by_k = {}
    for K in k_values:
        B_mean, B_std, k_folds = data_by_k[K]
        mask = _significance_mask(B_mean, B_std, k_folds, alpha=alpha)
        n_E, n_V = mask.shape
        fail_row = ~mask.any(axis=0)  # vertex significant for zero states
        masks_by_k[K] = {i: mask[i] for i in range(n_E)}
        masks_by_k[K]["Fail"] = fail_row
        state_ids_by_k[K] = list(range(n_E)) + (["Fail"] if fail_row.any() else [])

    def support_size(K, s):
        return int(masks_by_k[K][s].sum())

    def flow_between(K0, K1, s0, s1):
        """Number of vertices significant in BOTH s0 (at K0) and s1 (at K1)."""
        return int((masks_by_k[K0][s0] & masks_by_k[K1][s1]).sum())

    def total_outflow(K0, K1, s0):
        return sum(flow_between(K0, K1, s0, s1) for s1 in state_ids_by_k[K1])

    # ------------------------------------------------------------------
    # 2. Ordering: barycenter heuristic to reduce ribbon crossings.
    # ------------------------------------------------------------------
    order = {}
    order[k_values[0]] = sorted(
        state_ids_by_k[k_values[0]],
        key=lambda s: -support_size(k_values[0], s)
    )

    for i in range(1, n_cols):
        K0, K1 = k_values[i - 1], k_values[i]
        pos0 = {s: idx for idx, s in enumerate(order[K0])}
        states1 = state_ids_by_k[K1]

        def barycenter(s1):
            weights = [(flow_between(K0, K1, s0, s1), pos0[s0]) for s0 in order[K0]]
            total = sum(w for w, _ in weights)
            if total == 0:
                return len(order[K0]) / 2
            return sum(w * p for w, p in weights) / total

        order[K1] = sorted(states1, key=barycenter)

    for _ in range(n_barycenter_passes):
        for i in range(1, n_cols):
            K0, K1 = k_values[i - 1], k_values[i]
            pos0 = {s: idx for idx, s in enumerate(order[K0])}

            def barycenter(s1):
                weights = [(flow_between(K0, K1, s0, s1), pos0[s0]) for s0 in order[K0]]
                total = sum(w for w, _ in weights)
                if total == 0:
                    return order[K1].index(s1)
                return sum(w * p for w, p in weights) / total

            order[K1] = sorted(order[K1], key=barycenter)

    col_states = order

    # ------------------------------------------------------------------
    # 3. Lineage-based coloring. Reference K gets a fixed distinct
    #    palette; every later K blends from whichever reference-lineage
    #    states it overlaps with (weighted by overlap size), with an
    #    EXACT identical-support check to preserve color unchanged for a
    #    clean 1:1 carryover.
    # ------------------------------------------------------------------
    ref_K = k_values[0]
    ref_states = [s for s in col_states[ref_K] if s != "Fail"]
    palette = _generate_palette(len(ref_states))
    FAIL_COLOR = "#999999"

    def _blend(colors_weights):
        total = sum(w for _, w in colors_weights)
        r = sum(c[0] * w for c, w in colors_weights) / total
        g = sum(c[1] * w for c, w in colors_weights) / total
        b = sum(c[2] * w for c, w in colors_weights) / total
        return (r, g, b)

    color_of = {}
    for idx, s in enumerate(ref_states):
        color_of[(ref_K, s)] = palette[idx]
    if "Fail" in col_states[ref_K]:
        color_of[(ref_K, "Fail")] = to_rgb(FAIL_COLOR)

    for i in range(1, n_cols):
        K0, K1 = k_values[i - 1], k_values[i]
        for s1 in col_states[K1]:
            if s1 == "Fail":
                color_of[(K1, s1)] = to_rgb(FAIL_COLOR)
                continue

            flows = [(flow_between(K0, K1, s0, s1), s0) for s0 in col_states[K0]
                     if s0 != "Fail"]
            flows = [(f, s0) for f, s0 in flows if f > 0]
            flows.sort(reverse=True)

            if not flows:
                # genuinely novel state w.r.t. the previous column -- assign
                # an unused color so it doesn't silently inherit nothing
                used = {tuple(np.round(c, 3)) for (kk, ss), c in color_of.items() if kk == K1}
                for cand in palette:
                    if tuple(np.round(cand, 3)) not in used:
                        color_of[(K1, s1)] = cand
                        break

            elif len(flows) == 1:
                f, parent = flows[0]
                n_extra_in_child = int((masks_by_k[K1][s1] & ~masks_by_k[K0][parent]).sum())
                n_extra_in_parent = int((masks_by_k[K0][parent] & ~masks_by_k[K1][s1]).sum())
                if n_extra_in_child <= tolerance and n_extra_in_parent <= tolerance:
                    color_of[(K1, s1)] = color_of[(K0, parent)]  # exact carryover
                else:
                    color_of[(K1, s1)] = _lighten(color_of[(K0, parent)], 0.18)

            else:
                weighted = [(color_of[(K0, p)], f) for f, p in flows]
                blended = _blend(weighted)
                color_of[(K1, s1)] = _lighten(blended, 0.10)

    for K, state_colors in manual_colors.items():
        for s, hexcolor in state_colors.items():
            color_of[(K, s)] = to_rgb(hexcolor)
            print(f"Override applied: K={K}, state={s} -> {hexcolor}")

    # ------------------------------------------------------------------
    # 4. Layout + drawing (identical mechanics to plot_hyperedge_evolution)
    # ------------------------------------------------------------------
    fig, ax = plt.subplots(figsize=figsize)
    x_positions = {}
    cursor = 0.0
    for i, K in enumerate(k_values):
        x_positions[K] = cursor
        if i < n_cols - 1:
            is_outer_gap = (i == 0) or (i == n_cols - 2)
            gap = column_gap * outer_gap_mult if is_outer_gap else column_gap
            cursor += gap

    def _h_mult(s):
        return fail_height_scale if s == "Fail" else 1.0

    node_boxes = {}
    for K in k_values:
        states = col_states[K]
        counts = [support_size(K, s) for s in states]
        total = sum(c * _h_mult(s) for s, c in zip(states, counts))
        gap = 0.03 * total if total > 0 else 0.03
        y = 0.0
        for s, c in zip(states, counts):
            h = c * _h_mult(s)
            color = color_of[(K, s)]
            x = x_positions[K]
            rect = patches.FancyBboxPatch(
                (x - box_width / 2, y), box_width, h,
                boxstyle="round,pad=0.01", linewidth=plt.rcParams["axes.linewidth"],
                edgecolor=C_SPINE, facecolor=color, zorder=3,
                clip_on=False)
            ax.add_patch(rect)
            default_label = "Fail" if s == "Fail" else f"S{s}"
            label = manual_labels.get(K, {}).get(s, default_label)
            ax.text(x, y + h / 2, label, ha="center", va="center",
                   fontsize=plt.rcParams["legend.fontsize"], fontweight="normal",
                   zorder=4, color="black")
            node_boxes[(K, s)] = (x, y, y + h)
            y += h + gap

    max_top = max(top for (_, _, top) in node_boxes.values())
    ax.set_xlim(-box_width / 2 - 0.05, x_positions[k_values[-1]] + box_width / 2 + 0.05)
    ax.set_ylim(-max_top * 0.02, max_top * 1.05)

    def _darken(rgb, factor=0.35):
        r, g, b = rgb
        return (r * (1 - factor), g * (1 - factor), b * (1 - factor))

    def bezier_ribbon(x0, y0_lo, y0_hi, x1, y1_lo, y1_hi, color, alpha_):
        cx = (x0 + x1) / 2
        verts = [
            (x0, y0_lo), (cx, y0_lo), (cx, y1_lo), (x1, y1_lo),
            (x1, y1_hi), (cx, y1_hi), (cx, y0_hi), (x0, y0_hi),
            (x0, y0_lo),
        ]
        codes = [MplPath.MOVETO, MplPath.CURVE4, MplPath.CURVE4, MplPath.CURVE4,
                MplPath.LINETO, MplPath.CURVE4, MplPath.CURVE4, MplPath.CURVE4,
                MplPath.CLOSEPOLY]
        path = MplPath(verts, codes)
        edge_color = _darken(color, 0.35)
        ax.add_patch(patches.PathPatch(path, facecolor=color, edgecolor=edge_color,
                                       linewidth=0.4, alpha=alpha_, zorder=1,
                                       clip_on=False))

    all_flows = []
    for i in range(n_cols - 1):
        K0, K1 = k_values[i], k_values[i + 1]
        for s0 in col_states[K0]:
            for s1 in col_states[K1]:
                f = flow_between(K0, K1, s0, s1)
                if f > 0:
                    all_flows.append(f)
    max_flow = max(all_flows) if all_flows else 1

    for i in range(n_cols - 1):
        K0, K1 = k_values[i], k_values[i + 1]
        cursor0 = {s: node_boxes[(K0, s)][1] for s in col_states[K0]}
        cursor1 = {s: node_boxes[(K1, s)][1] for s in col_states[K1]}

        for s0 in col_states[K0]:
            for s1 in col_states[K1]:
                flow = flow_between(K0, K1, s0, s1)
                if flow == 0:
                    continue
                x0, _, _ = node_boxes[(K0, s0)]
                x1, _, _ = node_boxes[(K1, s1)]

                flow0 = flow * _h_mult(s0)
                flow1 = flow * _h_mult(s1)

                y0_lo = cursor0[s0]; y0_hi = y0_lo + flow0; cursor0[s0] = y0_hi
                y1_lo = cursor1[s1]; y1_hi = y1_lo + flow1; cursor1[s1] = y1_hi

                color = color_of[(K0, s0)]
                ribbon_alpha = min_ribbon_alpha + (max_ribbon_alpha - min_ribbon_alpha) * (flow / max_flow)
                bezier_ribbon(x0 + box_width / 2, y0_lo, y0_hi,
                             x1 - box_width / 2, y1_lo, y1_hi, color, ribbon_alpha)

    ax.set_xticks(list(x_positions.values()))
    ax.set_xticklabels([f"$K={K}$" for K in k_values], fontsize=24)
    ax.set_yticks([])
    for spine in ["top", "right", "left"]:
        ax.spines[spine].set_visible(False)
    ax.spines["bottom"].set_linewidth(plt.rcParams["axes.linewidth"])
    ax.spines["bottom"].set_color(C_SPINE)
    if title:
        ax.set_title(title, pad=14)

    legend_handles = [
        patches.Patch(facecolor=to_rgb(FAIL_COLOR), edgecolor=C_SPINE,
                     label="Fail: significant for 0 states (no group membership)"),
    ]
    ax.legend(handles=legend_handles, loc="upper center",
             bbox_to_anchor=(0.5, -0.08), bbox_transform=ax.transAxes,
             ncol=1, frameon=False,
             fontsize=plt.rcParams["xtick.labelsize"],
             handlelength=1.4, handletextpad=0.6, columnspacing=1.5)

    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight", dpi=300)
    plt.close(fig)
    print(f"saved -> {out_path}")


def print_subset_fraction_latex_table(result, caption="Consistency of hyperedge refinement across K.",
                                      label="tab:subset_fraction_across_K"):
    """
    LaTeX table from compute_subset_fraction_across_K's output.
    Columns: K_small -> K_large, Subset, Unique parent, Orphaned, Jaccard, Support.
    """
    K_pairs = result['K_pairs']
    rows = result['results']

    lines = []
    lines.append(r"\begin{table}[h]")
    lines.append(r"\centering")
    lines.append(r"\begin{tabular}{c c c c c c}")
    lines.append(r"\toprule")
    lines.append(r"$K_{\mathrm{small}} \to K_{\mathrm{large}}$ & Subset & Unique parent & "
                r"Orphaned & Jaccard & Support ($e \to e'$) \\")
    lines.append(r"\midrule")

    for (K_small, K_large), r in zip(K_pairs, rows):
        frac_str = f"{r['fraction']*100:.1f}\\%" if not np.isnan(r['fraction']) else "--"
        uniq_str = f"{r['unique_fraction']*100:.1f}\\%" if not np.isnan(r['unique_fraction']) else "--"
        orph_str = f"{r['orphan_fraction']*100:.1f}\\%" if not np.isnan(r['orphan_fraction']) else "--"
        jacc_str = f"{r['avg_jaccard']:.3f}" if not np.isnan(r['avg_jaccard']) else "--"
        support_str = f"{r['avg_support_small']:.1f} $\\to$ {r['avg_support_large']:.1f}"
        lines.append(f"${K_small} \\to {K_large}$ & {frac_str} & {uniq_str} & {orph_str} & "
                     f"{jacc_str} & {support_str} \\\\")

    lines.append(r"\bottomrule")
    lines.append(r"\end{tabular}")
    lines.append(rf"\caption{{{caption}}}")
    lines.append(rf"\label{{{label}}}")
    lines.append(r"\end{table}")

    table_str = "\n".join(lines)
    print(table_str)
    return table_str


def print_within_K_redundancy_latex_table(redundancy_result,
                                          caption="Within-K redundancy across K: do new states "
                                                  "at higher K duplicate existing ones rather "
                                                  "than refine them?",
                                          label="tab:within_K_redundancy",
                                          jaccard_threshold=0.8):
    """
    LaTeX table from compute_within_K_redundancy_across_K's output.
    Columns: K, n_nonempty, avg support, avg best-other Jaccard,
    frac. w/ duplicate, n duplicate pairs.
    """
    K_list = redundancy_result['K_list']
    avg_support = redundancy_result['avg_support']
    n_nonempty = redundancy_result['n_nonempty']
    avg_jacc = redundancy_result['avg_best_other_jaccard']
    frac_dup = redundancy_result['frac_states_with_duplicate']
    n_dup_pairs = redundancy_result['n_duplicate_pairs']

    lines = []
    lines.append(r"\begin{table}[h]")
    lines.append(r"\centering")
    lines.append(r"\begin{tabular}{c c c c c c}")
    lines.append(r"\toprule")
    lines.append(r"$K$ & $n_{\mathrm{nonempty}}$ & Avg. support & "
                r"Avg. best-other Jaccard & Frac. w/ duplicate & $n_{\mathrm{dup. pairs}}$ \\")
    lines.append(r"\midrule")

    for K, ne, sup, jacc, fd, ndp in zip(K_list, n_nonempty, avg_support, avg_jacc, frac_dup, n_dup_pairs):
        sup_str = f"{sup:.2f}" if not np.isnan(sup) else "--"
        jacc_str = f"{jacc:.3f}" if not np.isnan(jacc) else "--"
        fd_str = f"{fd*100:.1f}\\%" if not np.isnan(fd) else "--"
        lines.append(f"${K}$ & {ne} & {sup_str} & {jacc_str} & {fd_str} & {ndp} \\\\")

    lines.append(r"\bottomrule")
    lines.append(r"\end{tabular}")
    lines.append(rf"\caption{{{caption} (near-duplicate threshold: Jaccard $\geq {jaccard_threshold}$).}}")
    lines.append(rf"\label{{{label}}}")
    lines.append(r"\end{table}")

    table_str = "\n".join(lines)
    print(table_str)
    return table_str


def compute_clustree_edges(masks, K_list, min_overlap=1):
    """
    Builds the edge list for a clustree-style plot (Zappia & Oshlack 2018,
    "Clustree"): for each CONSECUTIVE pair of K's, connects every K_large
    hyperedge to every K_small hyperedge it overlaps with (not just its
    best match -- clustree shows ALL overlaps above min_overlap, so a
    genuinely ambiguous/split/merged/duplicated state is visible as
    multiple edges rather than being collapsed to one).

    Parameters
    ----------
    masks : list of (n_E_k, n_V) boolean arrays, one per K in K_list
            (output of _significance_mask for each K's B matrix).
    K_list : list of int, same order/length as masks.
    min_overlap : int, minimum number of shared significant vertices for
                  an edge to be drawn at all (filters out negligible
                  overlaps; 1 = any shared vertex counts).

    Returns
    -------
    list of dicts, one per edge:
      {'k_small_idx': column index of parent K in K_list,
       'k_large_idx': column index of child K in K_list,
       'small_state': parent state index,
       'large_state': child state index,
       'overlap': int, number of shared significant vertices,
       'frac_of_large': float, overlap / |child support| -- "how much of
            this child came from this parent" (clustree's in-proportion)
       'frac_of_small': float, overlap / |parent support| -- "how much of
            this parent's mass carried into this child"}
    """
    edges = []
    for k in range(1, len(K_list)):
        mask_small = masks[k - 1]
        mask_large = masks[k]
        n_small = mask_small.shape[0]
        n_large = mask_large.shape[0]

        for j in range(n_large):
            large_support = mask_large[j]
            large_size = large_support.sum()
            if large_size == 0:
                continue
            for i in range(n_small):
                small_support = mask_small[i]
                small_size = small_support.sum()
                if small_size == 0:
                    continue
                inter = int((large_support & small_support).sum())
                if inter < min_overlap:
                    continue
                edges.append({
                    'k_small_idx': k - 1,
                    'k_large_idx': k,
                    'small_state': i,
                    'large_state': j,
                    'overlap': inter,
                    'frac_of_large': inter / large_size,
                    'frac_of_small': inter / small_size,
                })
    return edges


def _clustree_layout(masks, K_list, edges):
    """
    Assigns a vertical y-position to every (K_idx, state) node, ordered to
    minimize edge crossings: the first column keeps natural index order;
    every subsequent column is ordered by the overlap-weighted average
    y-position of its parents (falls back to natural index order for
    states with no parent edges, e.g. genuinely novel states).

    Returns
    -------
    dict {(k_idx, state_idx): y_position}, y increasing top-to-bottom
    starting at 0, evenly spaced within each column.
    """
    n_cols = len(K_list)
    y_pos = {}

    # first column: natural order
    n0 = masks[0].shape[0]
    for i in range(n0):
        y_pos[(0, i)] = float(i)

    # group edges by (k_large_idx) for quick lookup
    edges_by_col = {}
    for e in edges:
        edges_by_col.setdefault(e['k_large_idx'], []).append(e)

    for k in range(1, n_cols):
        n_k = masks[k].shape[0]
        col_edges = edges_by_col.get(k, [])
        weighted_y = {j: [] for j in range(n_k)}
        for e in col_edges:
            parent_y = y_pos.get((k - 1, e['small_state']))
            if parent_y is not None:
                weighted_y[e['large_state']].append((parent_y, e['overlap']))

        provisional = {}
        for j in range(n_k):
            pairs = weighted_y[j]
            if pairs:
                ys = np.array([p[0] for p in pairs])
                ws = np.array([p[1] for p in pairs])
                provisional[j] = float(np.average(ys, weights=ws))
            else:
                provisional[j] = float(j) + n_k  # push unmatched/new states to the bottom

        # rank states by provisional y to get final evenly-spaced positions
        order = sorted(range(n_k), key=lambda j: provisional[j])
        for rank, j in enumerate(order):
            y_pos[(k, j)] = float(rank)

    return y_pos


def plot_clustree(B_list, B_std_list, K_list, k_folds, alpha=0.05, min_overlap=1,
                  ax=None, title="Hyperedge lineage across K (clustree)",
                  out_path=None, node_scale=300.0, edge_width_scale=4.0,
                  min_edge_frac_to_draw=0.05):
    """
    Draws a clustree-style plot: one column of nodes per K, node size
    proportional to hyperedge support size, curved edges between
    consecutive K's proportional to overlap and colored by "in-proportion"
    (frac_of_large -- how much of the child's support is explained by this
    one parent). Nodes are relabeled with their state index within that K.

    Reading it:
      - A parent with ONE thick edge to ONE child, both similar size ->
        clean 1:1 persistence (or refinement, if child is smaller).
      - A parent with edges FANNING OUT to several children of similar
        size, each edge carrying a large frac_of_large -> classic split /
        refinement.
      - A parent with edges to MULTIPLE children that are themselves
        near-identical in size/support and each get most of their mass
        from that one parent -> duplication (the pattern you're chasing):
        the new K isn't refining, it's cloning.
      - A child with edges from MULTIPLE parents, none dominant -> merge
        or an ambiguous/unstable state (matches the 'ambiguous' cases
        surfaced by unique_fraction elsewhere in this file).
      - An isolated node with no incoming edges -> a genuinely novel state
        with no ancestor; an isolated node with no outgoing edges -> an
        orphaned state that didn't survive to the next K (matches
        orphan_fraction elsewhere in this file).

    min_edge_frac_to_draw: drop edges below this frac_of_large purely for
        visual decluttering (does not affect any of the numeric metrics
        computed elsewhere in this file -- display-only).
    """
    n = len(K_list)
    if isinstance(k_folds, (int, np.integer)):
        k_folds_list = [k_folds] * n
    else:
        k_folds_list = list(k_folds)

    masks = [_significance_mask(B_list[i], B_std_list[i], k_folds_list[i], alpha=alpha)
             for i in range(n)]
    support_sizes = [m.sum(axis=1) for m in masks]

    edges = compute_clustree_edges(masks, K_list, min_overlap=min_overlap)
    y_pos = _clustree_layout(masks, K_list, edges)

    standalone = ax is None
    if standalone:
        fig, ax = plt.subplots(figsize=(max(8, n * 1.8), 8), layout="constrained")
    else:
        fig = ax.figure

    cmap = plt.get_cmap("Blues")

    # draw edges first (so nodes sit on top)
    for e in edges:
        if e['frac_of_large'] < min_edge_frac_to_draw:
            continue
        x0, x1 = e['k_small_idx'], e['k_large_idx']
        y0, y1 = y_pos[(x0, e['small_state'])], y_pos[(x1, e['large_state'])]
        color = cmap(0.3 + 0.7 * e['frac_of_large'])
        lw = 0.5 + edge_width_scale * e['frac_of_large']
        ax.annotate("", xy=(x1, y1), xytext=(x0, y0),
                   arrowprops=dict(arrowstyle="-", color=color, lw=lw,
                                  connectionstyle="arc3,rad=0.15",
                                  alpha=0.85, shrinkA=8, shrinkB=8))

    # draw nodes
    for k in range(n):
        n_k = masks[k].shape[0]
        for j in range(n_k):
            x, y = k, y_pos[(k, j)]
            size = support_sizes[k][j]
            ax.scatter([x], [y], s=max(30, node_scale * size / max(1, support_sizes[k].max())),
                      color="#333333", edgecolor="white", linewidth=1.0, zorder=5)
            ax.annotate(str(j), (x, y), ha='center', va='center',
                       fontsize=7, color='white', zorder=6, fontweight='bold')

    ax.set_xticks(range(n))
    ax.set_xticklabels([f"K={K}" for K in K_list])
    ax.set_yticks([])
    ax.set_ylabel("Hyperedges (reordered per column to reduce crossings)", labelpad=8)
    ax.set_title(title, fontweight="bold", pad=14)
    ax.invert_yaxis()

    sm = plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(0, 1))
    cbar = fig.colorbar(sm, ax=ax, fraction=0.025, pad=0.02)
    cbar.set_label("Frac. of child's support from this parent", fontsize=9)

    if standalone and out_path:
        fig.savefig(out_path, bbox_inches='tight')
        plt.close(fig)
        print(f"saved → {out_path}")

    return ax, edges


def print_combined_refinement_table(subset_result, redundancy_result,
                                    caption="Consistency of hyperedge refinement across K, "
                                            "combined with within-K redundancy at each "
                                            "$K_{\\mathrm{large}}$.",
                                    label="tab:combined_refinement",
                                    jaccard_dup_threshold=0.8):
    """
    Merges compute_subset_fraction_across_K (per-transition, K_small->K_large)
    with compute_within_K_redundancy_across_K (per-K) into a single LaTeX
    table, one row per transition. Cross-K columns show whether K_large
    refines K_small; within-K columns (looked up AT K_large) show whether
    K_large's own hyperedges are internally redundant.

    subset_result: dict from compute_subset_fraction_across_K
        (K_pairs has len(K_list)-1 entries)
    redundancy_result: dict from compute_within_K_redundancy_across_K
        (K_list has len(K_list) entries -- MUST be the same K_list used
        to build subset_result)

    Requires \\usepackage{multirow} and \\usepackage{graphicx} in your
    LaTeX preamble (for \\multirow and \\resizebox). Delete the two
    resizebox lines below if you don't want the table auto-shrunk to
    \\textwidth.
    """
    K_pairs = subset_result['K_pairs']
    rows = subset_result['results']
    redund_by_K = {K: i for i, K in enumerate(redundancy_result['K_list'])}

    lines = []
    lines.append(r"\begin{table}[h]")
    lines.append(r"\centering")
    lines.append(r"\resizebox{\textwidth}{!}{%")
    lines.append(r"\begin{tabular}{c c c c c c c c}")
    lines.append(r"\toprule")
    lines.append(r"\multirow{2}{*}{$K_{\mathrm{small}} \to K_{\mathrm{large}}$} & "
                r"\multicolumn{4}{c}{Cross-$K$ refinement} & "
                r"\multicolumn{3}{c}{Within-$K$ redundancy (at $K_{\mathrm{large}}$)} \\")
    lines.append(r"\cmidrule(lr){2-5} \cmidrule(lr){6-8}")
    lines.append(r" & Subset & Unique & Orphaned & Support ($e \to e'$) & "
                r"Avg. Jaccard & Frac. dup. & Support \\")
    lines.append(r"\midrule")

    for (K_small, K_large), r in zip(K_pairs, rows):
        subset_str = f"{r['fraction']*100:.1f}\\%" if not np.isnan(r['fraction']) else "--"
        uniq_str = f"{r['unique_fraction']*100:.1f}\\%" if not np.isnan(r['unique_fraction']) else "--"
        orph_str = f"{r['orphan_fraction']*100:.1f}\\%" if not np.isnan(r['orphan_fraction']) else "--"
        support_str = f"{r['avg_support_small']:.1f} $\\to$ {r['avg_support_large']:.1f}"

        idx = redund_by_K.get(K_large)
        if idx is not None:
            rj = redundancy_result['avg_best_other_jaccard'][idx]
            rf_ = redundancy_result['frac_states_with_duplicate'][idx]
            rs = redundancy_result['avg_support'][idx]
            rj_str = f"{rj:.3f}" if not np.isnan(rj) else "--"
            rf_str = f"{rf_*100:.1f}\\%" if not np.isnan(rf_) else "--"
            rs_str = f"{rs:.2f}"
        else:
            rj_str = rf_str = rs_str = "--"

        lines.append(f"${K_small} \\to {K_large}$ & {subset_str} & {uniq_str} & {orph_str} & "
                     f"{support_str} & {rj_str} & {rf_str} & {rs_str} \\\\")

    lines.append(r"\bottomrule")
    lines.append(r"\end{tabular}")
    lines.append(r"}")
    lines.append(rf"\caption{{{caption} (near-duplicate threshold: Jaccard $\geq {jaccard_dup_threshold}$).}}")
    lines.append(rf"\label{{{label}}}")
    lines.append(r"\end{table}")

    table_str = "\n".join(lines)
    print(table_str)
    return table_str