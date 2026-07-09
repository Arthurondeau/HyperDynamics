import pandas as pd
import numpy as np
from src.utils.NMC_utils import (simulate_random_walks_hyperwalk, simulate_random_walks_EDVW_hypergraph, step_distributions_from_paths,score_steps_matrixes_NMC_RW,score_steps_matrixes_NMC_RW_propflow,check_row_stochastic_3d)
import os
import networkx as nx
from src.utils.hypergraph_utils import create_hypergraph
import xgi
from itertools import permutations
from scipy.stats import linregress, skew, kurtosis
import scipy.stats as stats
import csv
from scipy import stats
from collections import defaultdict
#from statsmodels.stats.proportion import proportion_confint, proportions_ztest
#from statsmodels.stats.power import TTestIndPower
from tqdm import tqdm
from pathlib import Path
from scipy.interpolate import griddata
from matplotlib.colors import ListedColormap, BoundaryNorm
from scipy.interpolate import Rbf, CloughTocher2DInterpolator, NearestNDInterpolator
import torch


def edge_participation_diversity_diagnostic(
    res,
    Eo,
):
    """
    Diagnostic 4 — Edge participation diversity (single function, self-contained).

    Cohorts:
      - Group A: |H_Ks| > 1 and |C_Ks| = 1
      - Group B: |H_Ks| = 1 and |C_Ks| = 1

    For each Em, compute diversity of Eo-participation counts across its MISSING nodes,
    where a node's participation = # of Eo hyperedges it appears in.

    Parameters
    ----------
    res : dict or (dict, ...)
        Output from summarize_best_K_combo_over_edges (directly or wrapped in a tuple).
    Eo : iterable of iterables
        Observed/training hyperedges.

    Returns
    -------
    dict
        {
          "groupA_Hmulti_Csingle": {"summary": {...}, "rows": [...]},
          "groupB_both_single":    {"summary": {...}, "rows": [...]},
        }
    """
    # -------- local imports (kept inside to make function self-contained) --------
    from typing import Any, Dict, Iterable, List, Mapping, Sequence, Tuple
    from collections import Counter
    import numpy as np

    Key = Tuple[Any, ...]

    # -------- helpers (scoped inside) --------
    def _unwrap_res(_res: Dict[str, Any]) -> Dict[str, Any]:
        return _res[0] if isinstance(_res, tuple) else _res

    def _split_key(key) -> Tuple[Tuple[Any, ...], Tuple[Any, ...]]:
        """
        key format: ("em",) + em_sorted + ("pres",) + preserved_sorted
        -> returns (Em_nodes, preserved_nodes)
        """
        assert key and key[0] == "em", f"Malformed key (must start with 'em'): {key}"
        try:
            i_pres = key.index("pres")
        except ValueError:
            raise ValueError(f"Malformed key (no 'pres'): {key}")
        em_nodes = tuple(key[1:i_pres])
        preserved = tuple(key[i_pres + 1 :])
        return em_nodes, preserved

    def _build_participation_counts(_Eo: Iterable[Iterable[Any]]) -> Mapping[Any, int]:
        cnt = Counter()
        for e in _Eo:
            for v in set(e):  # avoid double-counting duplicates within an edge
                cnt[v] += 1
        return cnt

    def _gini(x: np.ndarray) -> float:
        if x.size == 0 or np.all(x == 0):
            return 0.0
        x = np.sort(x.astype(float))
        n = x.size
        # Gini = 1 - 2 * sum_{i=1}^n (n+1-i) x_i / (n * sum x)
        return 1.0 - 2.0 * np.sum((n + 1 - np.arange(1, n + 1)) * x) / (n * np.sum(x))

    def _herfindahl(x: np.ndarray) -> float:
        if x.size == 0:
            return 0.0
        tot = float(x.sum())
        if tot <= 0:
            return 0.0
        p = x.astype(float) / tot
        return float(np.sum(p * p))

    def _diversity_stats(vals: List[int]) -> Dict[str, float]:
        if not vals:
            return dict(mean=0.0, std=0.0, cv=0.0, gini=0.0, hhi=0.0,
                        min=0.0, q25=0.0, median=0.0, q75=0.0, max=0.0)
        arr = np.array(vals, dtype=float)
        mean = float(np.mean(arr))
        std = float(np.std(arr))
        cv = float(std / mean) if mean > 0 else 0.0
        gini = float(_gini(arr))
        hhi = float(_herfindahl(arr))
        q25, q50, q75 = np.percentile(arr, [25, 50, 75])
        return dict(mean=mean, std=std, cv=cv, gini=gini, hhi=hhi,
                    min=float(arr.min()), q25=float(q25), median=float(q50),
                    q75=float(q75), max=float(arr.max()))

    def _avg_stats(rows: List[Dict[str, Any]]) -> Dict[str, float]:
        if not rows:
            return {k: 0.0 for k in ["n","mean","std","cv","gini","hhi","min","q25","median","q75","max","missing_size_mean"]}
        def m(k): return float(np.mean([r[k] for r in rows]))
        return dict(
            n=len(rows),
            mean=m("mean"),
            std=m("std"),
            cv=m("cv"),
            gini=m("gini"),
            hhi=m("hhi"),
            min=m("min"),
            q25=m("q25"),
            median=m("median"),
            q75=m("q75"),
            max=m("max"),
            missing_size_mean=float(np.mean([r["missing_size"] for r in rows])),
        )

    # -------- core logic --------
    res = _unwrap_res(res)
    per_edge: Sequence[Dict[str, Any]] = res["per_edge"]
    part_counts = _build_participation_counts(Eo)

    groupA_rows, groupB_rows = [], []

    for row in per_edge:
        H_Ks = tuple(row.get("H_Ks", ()))
        C_Ks = tuple(row.get("C_Ks", ()))
        h_sz, c_sz = len(H_Ks), len(C_Ks)

        # Keep only the two regimes of interest
        if not ((h_sz > 1 and c_sz == 1) or (h_sz == 1 and c_sz == 1)):
            continue

        em_nodes, preserved = _split_key(row["edge"])
        missing = sorted(set(em_nodes) - set(preserved), key=str)

        counts_missing = [part_counts.get(v, 0) for v in missing]
        stats = _diversity_stats(counts_missing)

        rec = dict(
            edge_key=row["edge"],
            Em_size=len(em_nodes),
            missing_size=len(missing),
            H_Ks=H_Ks, C_Ks=C_Ks,
            counts_missing=counts_missing,
            **stats,
        )

        if (h_sz > 1 and c_sz == 1):
            groupA_rows.append(rec)
        else:  # (h_sz == 1 and c_sz == 1)
            groupB_rows.append(rec)

    return {
        "groupA_Hmulti_Csingle": {
            "summary": _avg_stats(groupA_rows),
            "rows": groupA_rows,
        },
        "groupB_both_single": {
            "summary": _avg_stats(groupB_rows),
            "rows": groupB_rows,
        },
    }


from collections import defaultdict, Counter
from typing import Any, Dict, Iterable, List, Mapping, Sequence, Tuple
import math
import numpy as np

Key = Tuple[Any, ...]

def overlap_depth_diagnostic(
    summary: Dict[str, Any],
    Eo: Iterable[Iterable[Any]],
    *,
    min_overlap: int = 1,       # set to 2 if you want stricter hyperedge-overlap
    clip_depth_at: int = 6      # for hist bins (>=clip goes to the last bin)
) -> Dict[str, Any]:
    """
    Structural diagnostic:
      For each row (Em + preserved subset), compute for each missing node v the
      *overlap depth* between any Eo-hyperedge touching v and any Eo-hyperedge
      touching the preserved set, where distance is measured on the hyperedge–
      hyperedge overlap graph GE (nodes = Eo edges; edges when |e_i ∩ e_j| >= min_overlap).

      depth=0  -> missing node shares an Eo hyperedge with preserved (same hyperedge)
      depth=1  -> reach missing via one overlapping hyperedge
      depth=2+ -> overlap-of-overlap layers
      inf      -> disconnected in GE from *all* preserved-touching hyperedges

      Groups compared:
        - Group A: |H_Ks| > 1 and |C_Ks| = 1
        - Group B: |H_Ks| = 1 and |C_Ks| = 1

    Returns per-group summaries and per-row records.
    """

    # --- unwrap ---
    if isinstance(summary, tuple):
        summary = summary[0]
    rows: Sequence[Dict[str, Any]] = summary["per_edge"]

    # --- canonicalize Eo and index it ---
    Eo_canon: List[Tuple[Any, ...]] = [tuple(sorted(set(e), key=str)) for e in Eo]
    M = len(Eo_canon)
    edge_idx: Dict[Tuple[Any, ...], int] = {e: i for i, e in enumerate(Eo_canon)}

    # node -> list of Eo edge indices
    node2edges: Dict[Any, List[int]] = defaultdict(list)
    for i, e in enumerate(Eo_canon):
        for v in e:
            node2edges[v].append(i)

    # --- build hyperedge–hyperedge overlap graph (adjacency lists) ---
    # connect e_i ~ e_j if they share >= min_overlap nodes
    # Efficiently: per node, connect all incident edges as a clique, then (if min_overlap>1)
    # down-filter using pairwise counts.
    if min_overlap <= 1:
        adj = [set() for _ in range(M)]
        for v, inc in node2edges.items():
            L = inc
            for a in range(len(L)):
                ia = L[a]
                for b in range(a + 1, len(L)):
                    ib = L[b]
                    adj[ia].add(ib); adj[ib].add(ia)
    else:
        # count shared nodes per pair
        pair_count: Dict[Tuple[int, int], int] = defaultdict(int)
        for v, inc in node2edges.items():
            L = inc
            for a in range(len(L)):
                ia = L[a]
                for b in range(a + 1, len(L)):
                    ib = L[b]
                    if ia > ib: ia, ib = ib, ia
                    pair_count[(ia, ib)] += 1
        adj = [set() for _ in range(M)]
        for (ia, ib), c in pair_count.items():
            if c >= min_overlap:
                adj[ia].add(ib); adj[ib].add(ia)

    # --- helpers ---
    def _split_key(key) -> Tuple[Tuple[Any, ...], Tuple[Any, ...]]:
        assert key and key[0] == "em", f"Malformed key (must start with 'em'): {key}"
        i_pres = key.index("pres")
        em_nodes = tuple(key[1:i_pres])
        preserved = tuple(key[i_pres + 1 :])
        return em_nodes, preserved

    def _bfs_multi_source(sources: List[int]) -> List[int]:
        """Unweighted shortest-path on GE from multi-sources; returns dist per edge (∞ as large int)."""
        INF = 10**9
        dist = [INF] * M
        from collections import deque
        dq = deque()
        for s in sources:
            if 0 <= s < M and dist[s] == INF:
                dist[s] = 0
                dq.append(s)
        while dq:
            u = dq.popleft()
            du = dist[u]
            for w in adj[u]:
                if dist[w] == INF:
                    dist[w] = du + 1
                    dq.append(w)
        return dist

    def _stats(depths: List[int]) -> Dict[str, float]:
        if not depths:
            return dict(n=0, mean=0.0, std=0.0, q25=0.0, median=0.0, q75=0.0,
                        dmin=math.inf, dmax=-math.inf, rng=0.0, entropy=0.0)
        arr = np.array(depths, dtype=float)
        finite = arr[np.isfinite(arr)]
        if finite.size == 0:
            return dict(n=len(depths), mean=math.inf, std=math.inf, q25=math.inf,
                        median=math.inf, q75=math.inf, dmin=math.inf, dmax=math.inf,
                        rng=math.inf, entropy=0.0)
        q25, q50, q75 = np.percentile(finite, [25, 50, 75])
        # histogram for entropy (clip large depths to last bin)
        clipped = np.minimum(finite, clip_depth_at).astype(int)
        counts = np.bincount(clipped, minlength=clip_depth_at + 1)
        probs = counts[counts > 0] / counts.sum()
        ent = float(-(probs * np.log(probs)).sum())  # nats
        return dict(
            n=len(depths),
            mean=float(finite.mean()),
            std=float(finite.std()),
            q25=float(q25),
            median=float(q50),
            q75=float(q75),
            dmin=float(finite.min()),
            dmax=float(finite.max()),
            rng=float(finite.max() - finite.min()),
            entropy=ent,
        )

    def _depth_profile(depths: List[int]) -> Dict[str, float]:
        """Convenient categorical breakdown for reporting."""
        if not depths:
            return {"p0": 0.0, "p1": 0.0, "p2": 0.0, f"p{clip_depth_at}+": 0.0, "p_inf": 0.0}
        n = len(depths)
        finite = [d for d in depths if math.isfinite(d)]
        n_fin = len(finite)
        c0 = sum(d == 0 for d in finite)
        c1 = sum(d == 1 for d in finite)
        c2 = sum(d == 2 for d in finite)
        cK = sum(d >= clip_depth_at for d in finite)
        cinf = n - n_fin
        return {
            "p0": c0 / n, "p1": c1 / n, "p2": c2 / n,
            f"p{clip_depth_at}+": cK / n, "p_inf": cinf / n
        }

    # --- per-row computation ---
    groupA_rows, groupB_rows = [], []

    for row in rows:
        H_Ks = tuple(row.get("H_Ks", ()))
        C_Ks = tuple(row.get("C_Ks", ()))
        hsz, csz = len(H_Ks), len(C_Ks)
        is_A = (hsz > 1 and csz == 1)
        is_B = (hsz == 1 and csz == 1)
        if not (is_A or is_B):
            continue

        # preserved / missing nodes for *this* row
        preserved_nodes = set(row["preserved"])
        missing_nodes = list(row["missing"])

        # hyperedges touching preserved nodes: union over node2edges
        E_pres = set()
        for u in preserved_nodes:
            E_pres.update(node2edges.get(u, []))
        if not E_pres:
            # preserved not in Eo (shouldn't happen if Eo is the universe)
            depths = [math.inf] * len(missing_nodes)
        else:
            # one BFS from all preserved-touching hyperedges
            dist_GE = _bfs_multi_source(sorted(E_pres))

            depths = []
            for v in missing_nodes:
                Ev = node2edges.get(v, [])
                if not Ev:
                    depths.append(math.inf)
                else:
                    dmin = min(dist_GE[eid] for eid in Ev)
                    depths.append(float(dmin))

        rec = {
            "edge_key": row["edge"],
            "Em_size": len(missing_nodes) + len(preserved_nodes),
            "missing_size": len(missing_nodes),
            "H_Ks": H_Ks,
            "C_Ks": C_Ks,
            "depths": depths,
            "stats": _stats(depths),
            "profile": _depth_profile(depths),
        }
        (groupA_rows if is_A else groupB_rows).append(rec)

    # --- group summaries ---
    def _aggregate(group_rows: List[Dict[str, Any]]) -> Dict[str, Any]:
        # pool all depths (finite only) for overall stats
        pooled = []
        for r in group_rows:
            pooled.extend([d for d in r["depths"] if math.isfinite(d)])
        pooled_stats = _stats(pooled)
        # average per-row stats
        def mean_of(k: str) -> float:
            vals = [r["stats"][k] for r in group_rows if np.isfinite(r["stats"][k])]
            return float(np.mean(vals)) if vals else float("nan")
        # average categorical profile
        prof_keys = set().union(*(r["profile"].keys() for r in group_rows)) if group_rows else set()
        avg_profile = {k: float(np.mean([r["profile"][k] for r in group_rows])) for k in prof_keys} if group_rows else {}

        return {
            "n_rows": len(group_rows),
            "pooled": pooled_stats,
            "avg_row_std": mean_of("std"),
            "avg_row_range": mean_of("rng"),
            "avg_row_entropy": mean_of("entropy"),
            "avg_profile": avg_profile,
        }

    return {
        "groupA_Hmulti_Csingle": {"summary": _aggregate(groupA_rows), "rows": groupA_rows},
        "groupB_both_single":    {"summary": _aggregate(groupB_rows), "rows": groupB_rows},
        "meta": {
            "min_overlap": min_overlap,
            "clip_depth_at": clip_depth_at,
            "Eo_edges": M,
        }
    }


from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple, Set
from collections import defaultdict, Counter, deque
import math
import numpy as np

def linegraph_distance_diagnostic(
    summary: Dict[str, Any],
    Eo: Iterable[Iterable[Any]],
    *,
    mode: str = "unweighted",   # "unweighted" or "jaccard"
    clip_at: int = 12           # cap for reporting/profile bins
) -> Dict[str, Any]:
    """
    Structural diagnostic via the Eo line graph:
      - Nodes = Eo hyperedges (canonicalized)
      - Undirected edge between Ei, Ej if Ei ∩ Ej ≠ ∅
      - Distance = shortest path length in this line graph from
        any Ei that touches a preserved node to any Ej that touches a missing node.

    mode:
      - "unweighted": hop count
      - "jaccard"   : Dijkstra with weight w(Ei,Ej)=1 - Jaccard(Ei,Ej)

    Expects summary['per_edge'] rows with keys:
      - 'em_nodes' (tuple/list), 'preserved' (list), 'missing' (list)
      - 'H_Ks', 'C_Ks' to split groups.
    """
    # ---------- canonicalize Eo and index ----------
    def _canon_edge(e):
        return tuple(sorted(set(e), key=str))
    Eo_list = [ _canon_edge(e) for e in Eo ]
    m = len(Eo_list)
    node2edges: Dict[Any, Set[int]] = defaultdict(set)
    for ei, e in enumerate(Eo_list):
        for v in e:
            node2edges[v].add(ei)

    # ---------- build line graph adjacency ----------
    # adjacency list; optionally store weights (for Jaccard)
    adj: List[List[int]] = [[] for _ in range(m)]
    wts: Dict[Tuple[int,int], float] = {}

    # Build via node->edges stars
    # For each original node u, all incident Eo-edges form a clique in L(Eo)
    for edges_here in node2edges.values():
        idxs = list(edges_here)
        L = len(idxs)
        for a in range(L):
            i = idxs[a]
            for b in range(a+1, L):
                j = idxs[b]
                # add both directions once
                adj[i].append(j); adj[j].append(i)
                if mode == "jaccard":
                    Ei = set(Eo_list[i]); Ej = set(Eo_list[j])
                    inter = len(Ei & Ej)
                    union = len(Ei | Ej)
                    jacc = (inter / union) if union > 0 else 0.0
                    w = 1.0 - jacc
                    wts[(i,j)] = w
                    wts[(j,i)] = w

    # ---------- shortest distance helpers ----------
    def _bfs_multi_source(sources: Set[int]) -> List[Optional[int]]:
        dist = [None] * m
        q = deque()
        for s in sources:
            if 0 <= s < m and dist[s] is None:
                dist[s] = 0
                q.append(s)
        while q:
            u = q.popleft()
            du = dist[u]
            for v in adj[u]:
                if dist[v] is None:
                    dist[v] = du + 1
                    q.append(v)
        return dist

    def _dijkstra_multi_source(sources: Set[int]) -> List[float]:
        import heapq
        dist = [math.inf] * m
        h: List[Tuple[float,int]] = []
        for s in sources:
            if 0 <= s < m:
                dist[s] = 0.0
                heapq.heappush(h, (0.0, s))
        while h:
            d, u = heapq.heappop(h)
            if d > dist[u]:
                continue
            for v in adj[u]:
                w = wts.get((u,v), 1.0)
                nd = d + w
                if nd < dist[v]:
                    dist[v] = nd
                    heapq.heappush(h, (nd, v))
        return dist

    # ---------- per-row computation ----------
    rows = summary.get("per_edge", [])
    groupA_rows: List[Dict[str, Any]] = []
    groupB_rows: List[Dict[str, Any]] = []

    for row in rows:
        H_Ks = tuple(row.get("H_Ks", ()))
        C_Ks = tuple(row.get("C_Ks", ()))
        h_sz, c_sz = len(H_Ks), len(C_Ks)
        if not ((h_sz > 1 and c_sz == 1) or (h_sz == 1 and c_sz == 1)):
            continue

        preserved = set(row.get("preserved", []))
        missing = set(row.get("missing", []))
        # Eo-edges touching preserved vs missing nodes
        src_edges: Set[int] = set()
        tgt_edges: Set[int] = set()
        for v in preserved:
            src_edges |= node2edges.get(v, set())
        for v in missing:
            tgt_edges |= node2edges.get(v, set())

        if len(src_edges) == 0 or len(tgt_edges) == 0:
            # unreachable in line graph if either side is empty
            dmin = math.inf
        else:
            if mode == "unweighted":
                dist = _bfs_multi_source(src_edges)
                dmin = min((dist[e] for e in tgt_edges if dist[e] is not None), default=None)
                if dmin is None:
                    dmin = math.inf
            else:
                dist = _dijkstra_multi_source(src_edges)
                dvals = [dist[e] for e in tgt_edges]
                dmin = min(dvals) if dvals else math.inf

        rec = dict(
            edge_key=row.get("edge"),
            Em_size=len(tuple(row.get("em_nodes", ()))),
            missing_size=len(missing),
            preserved_size=len(preserved),
            H_Ks=H_Ks, C_Ks=C_Ks,
            line_dist=float(dmin if math.isfinite(dmin) else float("inf")),
        )

        if h_sz > 1 and c_sz == 1:
            groupA_rows.append(rec)
        else:
            groupB_rows.append(rec)

    # ---------- summarization ----------
    def _stats(vals: List[float]) -> Dict[str, float]:
        if not vals:
            return dict(n=0, mean=0.0, std=0.0, q25=0.0, median=0.0, q75=0.0, dmin=0.0, dmax=0.0, rng=0.0)
        arr = np.array(vals, float)
        finite = np.isfinite(arr)
        if not finite.any():
            return dict(n=len(vals), mean=float("inf"), std=float("inf"),
                        q25=float("inf"), median=float("inf"), q75=float("inf"),
                        dmin=float("inf"), dmax=float("inf"), rng=0.0)
        a = arr[finite]
        q25, med, q75 = np.percentile(a, [25, 50, 75])
        return dict(
            n=len(vals),
            mean=float(a.mean()),
            std=float(a.std()),
            q25=float(q25), median=float(med), q75=float(q75),
            dmin=float(a.min()), dmax=float(a.max()), rng=float(a.max()-a.min()),
        )

    def _profile(vals: List[float]) -> Dict[str, float]:
        if not vals:
            return dict(p0_1=0.0, p2_3=0.0, p4_5=0.0, p6p=0.0, p_inf=0.0)
        finite = [v for v in vals if math.isfinite(v)]
        n = len(vals)
        c01 = sum(1 for v in finite if v <= 1)
        c23 = sum(1 for v in finite if 2 <= v <= 3)
        c45 = sum(1 for v in finite if 4 <= v <= 5)
        c6p = sum(1 for v in finite if v >= 6)
        cinf = n - len(finite)
        return dict(
            p0_1=c01/n, p2_3=c23/n, p4_5=c45/n, p6p=c6p/n, p_inf=cinf/n
        )

    def _summarize_group(recs: List[Dict[str, Any]]) -> Dict[str, Any]:
        dvals = [r["line_dist"] for r in recs]
        return dict(
            n_edges=len(recs),
            pooled=_stats(dvals),
            profile=_profile(dvals),
            mean_Em_size=float(np.mean([r["Em_size"] for r in recs])) if recs else 0.0,
            mean_missing=float(np.mean([r["missing_size"] for r in recs])) if recs else 0.0,
            mean_preserved=float(np.mean([r["preserved_size"] for r in recs])) if recs else 0.0,
        )

    return {
        "params": {"mode": mode, "clip_at": int(clip_at)},
        "groupA_Hmulti_Csingle": {"summary": _summarize_group(groupA_rows), "rows": groupA_rows},
        "groupB_both_single": {"summary": _summarize_group(groupB_rows), "rows": groupB_rows},
        "meta": {"Eo_edges": m}
    }


from typing import Any, Dict, List, Tuple, Optional
import random

def show_example_Em_with_sets(summary: Dict[str, Any],
                              *,
                              nA: int = 3,
                              nB: int = 3,
                              max_nodes: int = 20,
                              sample: bool = False,
                              seed: int = 42,
                              max_scan: Optional[int] = None,
                              show_full: bool = True) -> Dict[str, List[Dict[str, Any]]]:
    """
    Print a few Em from:
      - Group A: |H_Ks| > 1 and |C_Ks| = 1
      - Group B: |H_Ks| = 1 and |C_Ks| = 1
    Also prints the actual 'preserved' and 'missing' node sets per picked row.

    Fast: single pass over per_edge, early-exit when both groups are filled.
    Optional randomness via reservoir sampling without shuffling the full list.

    Args
    ----
    summary : dict with 'per_edge' rows (must contain 'em_nodes','missing','preserved','H_Ks','C_Ks','H_f1','C_f1').
    nA, nB   : how many to show per group.
    max_nodes: truncate printed lists to this length (ignored if show_full=True).
    sample   : if True, use reservoir sampling per group (uniform over the whole stream).
    seed     : RNG seed for reservoir sampling.
    max_scan : hard cap on rows to scan (None = no cap).
    show_full: if True, print full Em/preserved/missing sets (no truncation).

    Returns
    -------
    {'A': [rows...], 'B': [rows...]}
    """
    def _ellipsize(xs, k):
        xs = list(xs)
        return xs if (show_full or len(xs) <= k) else xs[:k] + ["..."]

    rows = summary.get("per_edge", [])
    rng = random.Random(seed)

    A: List[Dict[str, Any]] = []
    B: List[Dict[str, Any]] = []
    seenA = seenB = 0

    def _maybe_add(reservoir: List[Dict[str, Any]], item: Dict[str, Any], k: int, seen: int):
        seen += 1
        if len(reservoir) < k:
            reservoir.append(item)
        else:
            j = rng.randint(1, seen)
            if j <= k:
                reservoir[j - 1] = item
        return reservoir, seen

    scanned = 0
    for r in rows:
        H_Ks = tuple(r.get("H_Ks", ()))
        C_Ks = tuple(r.get("C_Ks", ()))
        h_sz, c_sz = len(H_Ks), len(C_Ks)

        if h_sz > 1 and c_sz == 1:
            if sample:
                A, seenA = _maybe_add(A, r, nA, seenA)
            elif len(A) < nA:
                A.append(r)

        elif h_sz == 1 and c_sz == 1:
            if sample:
                B, seenB = _maybe_add(B, r, nB, seenB)
            elif len(B) < nB:
                B.append(r)

        if (not sample) and (len(A) >= nA) and (len(B) >= nB):
            break

        scanned += 1
        if (max_scan is not None) and (scanned >= max_scan):
            break

    def _print_group(name: str, picked: List[Dict[str, Any]]):
        print(f"\n=== {name}: showing {len(picked)} example(s) ===")
        for i, r in enumerate(picked, 1):
            em_nodes  = tuple(r.get("em_nodes", ()))
            missing   = tuple(r.get("missing", ()))
            preserved = tuple(r.get("preserved", ()))
            H_corrects_nodes = tuple(r.get("H_corrects_nodes", ()))
            C_corrects_nodes = tuple(r.get("C_corrects_nodes", ()))
            H_Ks      = tuple(r.get("H_Ks", ()))
            C_Ks      = tuple(r.get("C_Ks", ()))
            H_f1      = float(r.get("H_f1", 0.0))
            C_f1      = float(r.get("C_f1", 0.0))
            d_f1      = H_f1 - C_f1

            print(f"- [{i}] Em size={len(em_nodes)} | H_Ks={H_Ks} | C_Ks={C_Ks} | ΔF1={d_f1:.3f}")
            print(f"      Em:        {_ellipsize(em_nodes, max_nodes)}")
            print(f"      preserved: {_ellipsize(preserved, max_nodes)}  (|pres|={len(preserved)})")
            print(f"      missing:   {_ellipsize(missing, max_nodes)}    (|miss|={len(missing)})")
            print(f"      H_corrects_nodes: {_ellipsize(H_corrects_nodes, max_nodes)}")
            print(f"      C_corrects_nodes: {_ellipsize(C_corrects_nodes, max_nodes)}")


    _print_group("Group A (Hyperwalk multi-K, Clique single-K)", A)
    _print_group("Group B (both single-K)", B)

    return {"A": A, "B": B}
from collections import defaultdict, Counter
import numpy as np

def pair_cooccurrence_missing_preserved_by_group(
    summary: dict,
    Eo,
    *,
    top_pairs: int = 30,
    undirected: bool = True,          # collapse (m,p) and (p,m)
    norm: str = "jaccard",             # {"raw","jaccard","cosine"}
    hub_filter_quantile: float = 0.95,# e.g. 0.99 to drop top 1% degree nodes; None disables
    hub_filter_explicit: set = None,  # e.g. {"Secretary of State"}; None disables
):
    """
    Like your previous function, but returns normalized co-occurrence and
    optionally removes hubs; can collapse to undirected pairs.

    norm:
      - raw    : |E(u) ∩ E(v)|
      - jaccard: |∩| / |∪|
      - cosine : |∩| / sqrt(|E(u)||E(v)|)
    """

    # ---- iterate edges in Eo (xgi Hypergraph or list) ----
    def _iter_Eo_edges(Eo_obj):
        if hasattr(Eo_obj, "edges") and hasattr(Eo_obj.edges, "members"):
            for eid in Eo_obj.edges:
                yield tuple(Eo_obj.edges.members(eid))
        else:
            for e in Eo_obj:
                yield tuple(e)

    # ---- node -> set(edge_ids) ----
    node2eids = defaultdict(set)
    for eid, e in enumerate(_iter_Eo_edges(Eo)):
        fe = frozenset(e)
        for v in fe:
            node2eids[v].add(eid)

    # degrees in "edge-incidence" sense
    deg = {v: len(eids) for v, eids in node2eids.items()}

    # ---- hub set ----
    hub_set = set()
    if hub_filter_explicit:
        hub_set |= set(hub_filter_explicit)

    if hub_filter_quantile is not None and len(deg) > 0:
        dvals = np.array(list(deg.values()), dtype=float)
        thr = float(np.quantile(dvals, hub_filter_quantile))
        hub_set |= {v for v, dv in deg.items() if dv >= thr}

    def _pair_score(u, v):
        Eu = node2eids.get(u, set())
        Ev = node2eids.get(v, set())
        inter = len(Eu & Ev)
        if norm == "raw":
            return float(inter)
        union = len(Eu | Ev)
        if norm == "jaccard":
            return float(inter / union) if union > 0 else 0.0
        if norm == "cosine":
            du, dv = len(Eu), len(Ev)
            den = (du * dv) ** 0.5
            return float(inter / den) if den > 0 else 0.0
        raise ValueError("norm must be one of {'raw','jaccard','cosine'}")

    def _group_of_row(r):
        Hs = r.get("H_Ks", ()) or ()
        Cs = r.get("C_Ks", ()) or ()
        if (len(Hs) > 1) and (len(Cs) == 1):
            return "groupA"
        if (len(Hs) == 1) and (len(Cs) == 1):
            return "groupB"
        return None

    out = {
        "groupA": {"vals": [], "pair_counter": Counter()},
        "groupB": {"vals": [], "pair_counter": Counter()},
    }

    for r in summary.get("per_edge", []):
        g = _group_of_row(r)
        if g is None:
            continue
        P = list(r.get("preserved", []))
        M = list(r.get("missing", []))
        for m in M:
            for p in P:
                if (m in hub_set) or (p in hub_set):
                    continue

                a, b = (m, p)
                if undirected:
                    a, b = tuple(sorted((m, p), key=str))

                s = _pair_score(a, b) if undirected else _pair_score(m, p)
                out[g]["vals"].append(s)
                out[g]["pair_counter"][(a, b)] += s

    def _summ(vals):
        vals = np.asarray(vals, float)
        if vals.size == 0:
            return {"n_pairs": 0}
        return {
            "n_pairs": int(vals.size),
            "mean": float(vals.mean()),
            "median": float(np.median(vals)),
            "q25": float(np.quantile(vals, 0.25)),
            "q75": float(np.quantile(vals, 0.75)),
            "p_zero": float((vals == 0).mean()),
            "max": float(vals.max()),
        }

    for g in ("groupA", "groupB"):
        out[g]["summary"] = _summ(out[g]["vals"])
        out[g]["top_pairs"] = [
            {"u": u, "v": v, "score": float(sc)}
            for (u, v), sc in out[g]["pair_counter"].most_common(top_pairs)
        ]
        out[g].pop("vals", None)

    out["meta"] = {
        "norm": norm,
        "undirected": undirected,
        "hub_filter_quantile": hub_filter_quantile,
        "hub_filter_explicit": sorted(hub_set) if hub_set else [],
    }
    return out


def compare_degree_h_only_corrects_vs_others_W(
    summary,
    W1,
    node_map: Mapping[Any, int],
    *,
    better_metric: str = "f1",         # {"f1","hits","precision","recall"}
    min_delta: float = 1e-12,          # require H_metric > C_metric + min_delta
    others_mode: str = "shared",       # {"shared","hyperwalk_all","union_all","clique_only"}
    missing_degree: str = "drop",      # {"drop","error"}
    plot: bool = False,
    bins: int = 50,
) -> Dict[str, Any]:
    """
    Compare degree (row-sum of W1) of nodes that ONLY Hyperwalk correctly recovered
    vs degrees of "other" correct nodes, restricted to edges where Hyperwalk beats Clique.

    Degree definition:
        d(v) = Σ_e W1[v, e]  (row-sum), consistent with degree_dist_preserved_plus_correct.

    H-only correct nodes per edge:
        H_only = set(row["H_corrects_nodes"]) \ set(row["C_corrects_nodes"])

    "Other" correct nodes:
        others_mode="shared"       -> shared = H ∩ C
        others_mode="hyperwalk_all"-> H_all = H
        others_mode="union_all"    -> union = H ∪ C
        others_mode="clique_only"  -> C_only = C \ H

    Returns
    -------
    dict with:
      - counts, summary stats, degree lists, and top nodes by frequency.
    """
    import numpy as np
    try:
        import scipy.sparse as sp
    except Exception:
        sp = None

    # -------- unwrap summarize_best_K_combo_over_edges output --------
    res = summary[0] if isinstance(summary, tuple) else summary
    per_edge = res["per_edge"]

    # -------- compute degrees from W1 row-sum --------
    if sp is not None and sp.isspmatrix(W1):
        deg_v = np.asarray(W1.sum(axis=1)).ravel().astype(float)
    else:
        deg_v = np.asarray(W1.sum(axis=1), dtype=float).ravel()

    def deg_of(node: Any) -> Optional[float]:
        idx = node_map.get(node, None)
        if idx is None:
            if missing_degree == "drop":
                return None
            raise KeyError(f"Node {node!r} not found in node_map.")
        return float(deg_v[idx])

    # -------- filter condition --------
    H_key = f"H_{better_metric}"
    C_key = f"C_{better_metric}"

    degs_H_only: List[float] = []
    degs_other: List[float] = []
    top_H_only = Counter()
    top_other = Counter()

    n_edges = len(per_edge)
    n_better = 0
    n_better_with_H_only = 0

    for row in per_edge:
        Hm = float(row.get(H_key, 0.0))
        Cm = float(row.get(C_key, 0.0))
        if not (Hm > Cm + min_delta):
            continue

        n_better += 1

        Hc = set(row.get("H_corrects_nodes", ()) or ())
        Cc = set(row.get("C_corrects_nodes", ()) or ())

        H_only = Hc - Cc
        shared = Hc & Cc
        C_only = Cc - Hc
        union = Hc | Cc

        if H_only:
            n_better_with_H_only += 1

        if others_mode == "shared":
            other = shared
        elif others_mode == "hyperwalk_all":
            other = Hc
        elif others_mode == "union_all":
            other = union
        elif others_mode == "clique_only":
            other = C_only
        else:
            raise ValueError("others_mode must be one of: shared, hyperwalk_all, union_all, clique_only")

        for v in H_only:
            d = deg_of(v)
            if d is not None:
                degs_H_only.append(d)
                top_H_only[v] += 1

        for v in other:
            d = deg_of(v)
            if d is not None:
                degs_other.append(d)
                top_other[v] += 1

    def summarize(xs: Sequence[float]) -> Dict[str, Any]:
        if not xs:
            return {"n": 0, "mean": float("nan"), "median": float("nan"),
                    "q25": float("nan"), "q75": float("nan"),
                    "min": None, "max": None}
        arr = np.asarray(xs, dtype=float)
        return {
            "n": int(arr.size),
            "mean": float(arr.mean()),
            "median": float(np.median(arr)),
            "q25": float(np.quantile(arr, 0.25)),
            "q75": float(np.quantile(arr, 0.75)),
            "min": float(arr.min()),
            "max": float(arr.max()),
        }

    out = {
        "filter": {
            "better_metric": better_metric,
            "min_delta": min_delta,
            "others_mode": others_mode,
            "missing_degree": missing_degree,
        },
        "counts": {
            "n_edges_total": n_edges,
            "n_edges_hyperwalk_better": n_better,
            "n_edges_better_with_H_only_nonempty": n_better_with_H_only,
        },
        "degrees": {
            "H_only_corrects": degs_H_only,
            "other_corrects": degs_other,
        },
        "summary": {
            "H_only_corrects": summarize(degs_H_only),
            "other_corrects": summarize(degs_other),
            "mean_diff": (summarize(degs_H_only)["mean"] - summarize(degs_other)["mean"])
                         if (degs_H_only and degs_other) else float("nan"),
        },
        "top_nodes_by_frequency": {
            "H_only_corrects": top_H_only.most_common(20),
            "other_corrects": top_other.most_common(20),
        },
    }

    if plot:
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots()
        ax.hist(degs_H_only, bins=bins, density=True, alpha=0.6, label="H-only corrects")
        ax.hist(degs_other,  bins=bins, density=True, alpha=0.6, label=f"Other corrects ({others_mode})")
        ax.set_xlabel("degree d(v)=Σ_e W1(v,e)")
        ax.set_ylabel("density")
        ax.set_title(f"Degrees in edges where H > C by {better_metric}")
        ax.legend()
        plt.show()

    return out



from typing import Any, Dict, Iterable, List, Mapping, Optional, Tuple
from collections import defaultdict


def find_edges_whose_permutations_flip_group_full(
    summary,
    *,
    require_seen_in_both: bool = True,     # must have ≥1 A and ≥1 B
    keep_other: bool = True,               # keep rows_OTHER in output
    max_examples_per_group: int = 3,       # for quick preview
) -> Dict[str, Any]:
    """
    Like find_edges_whose_permutations_flip_group(), but stores *all* rows from the
    summary for each flipping base edge.

    Base edge is identified by row["em_nodes"] (sorted tuple).

    Groups:
      A: |H_Ks| > 1 and |C_Ks| == 1
      B: |H_Ks| == 1 and |C_Ks| == 1
      OTHER: everything else
    """
    # unwrap
    res = summary[0] if isinstance(summary, tuple) else summary
    per_edge = res.get("per_edge", [])
    if not isinstance(per_edge, list):
        raise ValueError("summary['per_edge'] must be a list of per-edge rows.")

    def label_group(row: Dict[str, Any]) -> str:
        H_Ks = tuple(row.get("H_Ks", ()) or ())
        C_Ks = tuple(row.get("C_Ks", ()) or ())
        h_sz, c_sz = len(H_Ks), len(C_Ks)
        if (h_sz > 1) and (c_sz == 1):
            return "A"
        if (h_sz == 1) and (c_sz == 1):
            return "B"
        return "OTHER"

    # group by base edge
    by_base: Dict[Tuple[Any, ...], List[Dict[str, Any]]] = defaultdict(list)
    for row in per_edge:
        em_nodes = tuple(row.get("em_nodes", ()) or ())
        if em_nodes:
            by_base[em_nodes].append(row)

    flips: List[Dict[str, Any]] = []

    for em_nodes, rows in by_base.items():
        rows_A, rows_B, rows_O = [], [], []
        for r in rows:
            g = label_group(r)
            if g == "A":
                rows_A.append(r)
            elif g == "B":
                rows_B.append(r)
            else:
                rows_O.append(r)

        if require_seen_in_both and (len(rows_A) == 0 or len(rows_B) == 0):
            continue

        # small helper for lightweight example payloads (full rows are stored separately)
        def _example_payload(r: Dict[str, Any]) -> Dict[str, Any]:
            return {
                "preserved": r.get("preserved", []),
                "missing": r.get("missing", []),
                "H_Ks": tuple(r.get("H_Ks", ()) or ()),
                "C_Ks": tuple(r.get("C_Ks", ()) or ()),
                "H_f1": float(r.get("H_f1", 0.0)),
                "C_f1": float(r.get("C_f1", 0.0)),
                "delta_f1": float(r.get("H_f1", 0.0)) - float(r.get("C_f1", 0.0)),
                "H_corrects_nodes": r.get("H_corrects_nodes", []),
                "C_corrects_nodes": r.get("C_corrects_nodes", []),
                "combo_key": r.get("edge", None),
            }

        item = {
            "em_nodes": em_nodes,
            "edge_size": len(em_nodes),
            "n_permutations": len(rows),
            "counts": {"A": len(rows_A), "B": len(rows_B), "OTHER": len(rows_O)},
            # store ALL rows
            "rows_A": rows_A,
            "rows_B": rows_B,
        }
        if keep_other:
            item["rows_OTHER"] = rows_O

        # keep a few examples for printing convenience
        item["examples"] = {
            "A": [_example_payload(r) for r in rows_A[:max_examples_per_group]],
            "B": [_example_payload(r) for r in rows_B[:max_examples_per_group]],
        }

        flips.append(item)

    # sort: most permutations first, then most “balanced” (more interesting flips)
    flips.sort(key=lambda d: (-(d["counts"]["A"] + d["counts"]["B"]),
                              -min(d["counts"]["A"], d["counts"]["B"])))

    return {
        "n_base_edges_total": len(by_base),
        "n_flipping_edges": len(flips),
        "flips": flips,
    }


from typing import Any, Dict, Mapping, List, Tuple, Optional
import numpy as np
from collections import Counter

def analyze_flipping_edges_by_preserved_anchors(
    flips: List[Dict[str, Any]],
    W1,
    node_map: Mapping[Any, int],
    *,
    anchor_nodes: Optional[List[Any]] = None,
    missing_degree: str = "drop",   # {"drop","error"}
) -> List[Dict[str, Any]]:
    """
    Given 'flips' output from find_edges_whose_permutations_flip_group(),
    compute diagnostics explaining flips in terms of preserved composition.

    Degree uses: d(v)=sum_e W1[v,e] (row-sum), consistent with your W-matrix usage.
    """
    try:
        import scipy.sparse as sp
    except Exception:
        sp = None

    # degrees
    if sp is not None and sp.isspmatrix(W1):
        deg_v = np.asarray(W1.sum(axis=1)).ravel().astype(float)
    else:
        deg_v = np.asarray(W1.sum(axis=1), dtype=float).ravel()

    def deg_of(n: Any) -> Optional[float]:
        idx = node_map.get(n, None)
        if idx is None:
            if missing_degree == "drop":
                return None
            raise KeyError(f"Node {n!r} not found in node_map.")
        return float(deg_v[idx])

    def summarize_degs(nodes: List[Any]) -> Dict[str, float]:
        ds = [deg_of(x) for x in nodes]
        ds = [d for d in ds if d is not None]
        if not ds:
            return {"n": 0, "mean": float("nan"), "median": float("nan")}
        arr = np.asarray(ds, float)
        return {"n": int(arr.size), "mean": float(arr.mean()), "median": float(np.median(arr))}

    # default anchors (edit as you like)
    if anchor_nodes is None:
        anchor_nodes = [
            "Secretary of State",
            "Secretary of Defense",
            "Central Intelligence Agency",
            "White House",
            "Department of Defense",
            "Department of Homeland Security",
        ]

    reports = []
    for f in flips:
        exA = f["examples"]["A"]
        exB = f["examples"]["B"]

        # pool preserved nodes across example rows (you can change to use all rows if you store them)
        presA = [n for r in exA for n in (r.get("preserved") or [])]
        presB = [n for r in exB for n in (r.get("preserved") or [])]

        # degree summaries
        degA = summarize_degs(presA)
        degB = summarize_degs(presB)

        # anchor presence
        cntA = Counter(presA)
        cntB = Counter(presB)
        anchor_table = []
        for a in anchor_nodes:
            anchor_table.append({
                "anchor": a,
                "in_preserved_A": int(cntA.get(a, 0) > 0),
                "in_preserved_B": int(cntB.get(a, 0) > 0),
                "count_in_A": int(cntA.get(a, 0)),
                "count_in_B": int(cntB.get(a, 0)),
            })

        reports.append({
            "em_nodes": f["em_nodes"],
            "counts": f["counts"],
            "preserved_degree": {
                "A_examples": degA,
                "B_examples": degB,
                "mean_diff_B_minus_A": (degB["mean"] - degA["mean"])
                                       if np.isfinite(degA["mean"]) and np.isfinite(degB["mean"])
                                       else float("nan"),
            },
            "anchors_in_preserved_examples": anchor_table,
            "example_rows": f["examples"],
        })

    return reports


def render_flip_report_text(
    flip_res_full: Dict[str, Any],
    *,
    show_max_rows_per_group: Optional[int] = None,  # None = show ALL rows
    show_nodes: bool = True,
    show_preserved: bool = True,
    show_missing: bool = False,
    show_metrics: bool = True,
    show_corrects: bool = True,
    # optional degree summaries for preserved (W1 row-sum)
    W1=None,
    node_map: Optional[Mapping[Any, int]] = None,
    degree_on: str = "preserved",  # {"preserved","preserved_plus_H_corrects","preserved_plus_C_corrects"}
) -> str:
    """
    Build a big readable text report for ALL flipping base-edges.

    If W1 and node_map are provided, adds degree summary of the chosen node pool.
    Degree = row-sum of W1 (d(v)=Σ_e W1[v,e]).
    """
    try:
        import scipy.sparse as sp
    except Exception:
        sp = None

    # degree precompute (optional)
    deg_v = None
    if (W1 is not None) and (node_map is not None):
        if sp is not None and sp.isspmatrix(W1):
            deg_v = np.asarray(W1.sum(axis=1)).ravel().astype(float)
        else:
            deg_v = np.asarray(W1.sum(axis=1), dtype=float).ravel()

        def deg_of(n: Any) -> Optional[float]:
            idx = node_map.get(n, None)
            return None if idx is None else float(deg_v[idx])

        def deg_summary(nodes: List[Any]) -> str:
            ds = [deg_of(x) for x in nodes]
            ds = [d for d in ds if d is not None]
            if not ds:
                return "deg(n=0)"
            arr = np.asarray(ds, float)
            return f"deg(n={arr.size}, mean={arr.mean():.2f}, med={np.median(arr):.2f}, min={arr.min():.2f}, max={arr.max():.2f})"
    else:
        deg_of = None
        deg_summary = None

    def row_line(r: Dict[str, Any]) -> str:
        bits = []
        if show_preserved:
            bits.append(f"pres={r.get('preserved', [])}")
        if show_missing:
            bits.append(f"miss={r.get('missing', [])}")

        if show_metrics:
            bits.append(f"H_Ks={tuple(r.get('H_Ks', ()) or ())} C_Ks={tuple(r.get('C_Ks', ()) or ())}"
                        f" | H_f1={float(r.get('H_f1',0.0)):.3f} C_f1={float(r.get('C_f1',0.0)):.3f}"
                        f" ΔF1={(float(r.get('H_f1',0.0))-float(r.get('C_f1',0.0))):.3f}")
        if show_corrects:
            bits.append(f"H_corr={r.get('H_corrects_nodes', [])} | C_corr={r.get('C_corrects_nodes', [])}")

        # optional degree summary
        if deg_summary is not None:
            if degree_on == "preserved":
                pool = list(r.get("preserved", []) or [])
            elif degree_on == "preserved_plus_H_corrects":
                pool = list(set(r.get("preserved", []) or []) | set(r.get("H_corrects_nodes", []) or []))
            elif degree_on == "preserved_plus_C_corrects":
                pool = list(set(r.get("preserved", []) or []) | set(r.get("C_corrects_nodes", []) or []))
            else:
                raise ValueError("degree_on must be one of: preserved, preserved_plus_H_corrects, preserved_plus_C_corrects")
            bits.append(deg_summary(pool))

        return " ; ".join(bits)

    lines = []
    lines.append(f"=== FLIP REPORT ===")
    lines.append(f"Base edges total: {flip_res_full.get('n_base_edges_total')}")
    lines.append(f"Flipping edges:   {flip_res_full.get('n_flipping_edges')}")
    lines.append("")

    flips = flip_res_full.get("flips", [])
    for i, f in enumerate(flips, start=1):
        em_nodes = f["em_nodes"]
        counts = f["counts"]
        lines.append(f"--- [{i}] edge_size={f['edge_size']} perms={f['n_permutations']} counts={counts} ---")
        if show_nodes:
            lines.append(f"em_nodes: {list(em_nodes)}")

        rows_A = f.get("rows_A", [])
        rows_B = f.get("rows_B", [])
        rows_O = f.get("rows_OTHER", [])

        def take(rows):
            return rows if show_max_rows_per_group is None else rows[:show_max_rows_per_group]

        if rows_A:
            lines.append(f"  Group A rows: {len(rows_A)}")
            for j, r in enumerate(take(rows_A), start=1):
                lines.append(f"    A[{j}] {row_line(r)}")
        if rows_B:
            lines.append(f"  Group B rows: {len(rows_B)}")
            for j, r in enumerate(take(rows_B), start=1):
                lines.append(f"    B[{j}] {row_line(r)}")
        if rows_O:
            lines.append(f"  Group OTHER rows: {len(rows_O)}")
            for j, r in enumerate(take(rows_O), start=1):
                lines.append(f"    O[{j}] {row_line(r)}")

        lines.append("")

    return "\n".join(lines)



import json

def export_flip_reports_jsonl(flip_res_full: Dict[str, Any], path: str) -> None:
    """
    Write one flipping base-edge per line as JSON (JSONL).
    Easy to grep / load / filter later.
    """
    flips = flip_res_full.get("flips", [])
    with open(path, "w", encoding="utf-8") as f:
        for item in flips:
            # em_nodes is a tuple; convert to list for JSON
            clean = dict(item)
            clean["em_nodes"] = list(clean["em_nodes"])
            f.write(json.dumps(clean, ensure_ascii=False) + "\n")


from typing import Any, Dict, Iterable, Mapping, Optional, Sequence, Tuple, List
import numpy as np

def separation_metrics_A_vs_B(
    summary: Dict[str, Any],
    W1,
    node_map: Mapping[Any, int],
    *,
    eps: float = 1e-12,
    grid_points: int = 200,
    return_rows: bool = True,
) -> Dict[str, Any]:
    """
    Compute degree-based metrics on preserved sets to separate Group A vs Group B.

    Group A: |H_Ks|>1 and |C_Ks|==1
    Group B: |H_Ks|==1 and |C_Ks|==1

    Degrees use d(v) = sum_e W(v,e) (row-sum), consistent with your other functions.

    Returns:
      - summary stats for A/B
      - best threshold for PDI and for CV (by max F1)
      - optionally per-row metric table (python list of dicts)
    """
    try:
        import scipy.sparse as sp
    except Exception:
        sp = None

    def _deg_rowsum(W):
        if sp is not None and sp.isspmatrix(W):
            return np.asarray(W.sum(axis=1)).ravel().astype(float)
        return np.asarray(W.sum(axis=1), dtype=float).ravel()

    def _unwrap(res):
        return res[0] if isinstance(res, tuple) else res

    def _label(row) -> str:
        h_sz = len(tuple(row.get("H_Ks", ())))
        c_sz = len(tuple(row.get("C_Ks", ())))
        if (h_sz > 1) and (c_sz == 1):
            return "A"
        if (h_sz == 1) and (c_sz == 1):
            return "B"
        return "OTHER"

    def _lookup_degs(nodes, deg_v):
        out = []
        for n in nodes:
            idx = node_map.get(n, None)
            if idx is None:
                continue
            out.append(float(deg_v[idx]))
        return np.asarray(out, dtype=float)

    def _pdi(degs):
        s = float(degs.sum())
        if degs.size == 0 or s <= 0:
            return float("nan")
        return float(degs.max() / (s + eps))

    def _cv(degs):
        if degs.size == 0:
            return float("nan")
        mu = float(degs.mean())
        if mu <= 0:
            return float("nan")
        return float(degs.std(ddof=0) / (mu + eps))

    def _f1_from_preds(y_true, y_pred):
        # positive class = A (you can flip if you want)
        tp = np.sum((y_true == 1) & (y_pred == 1))
        fp = np.sum((y_true == 0) & (y_pred == 1))
        fn = np.sum((y_true == 1) & (y_pred == 0))
        prec = tp / (tp + fp) if (tp + fp) else 0.0
        rec  = tp / (tp + fn) if (tp + fn) else 0.0
        f1   = 2*prec*rec/(prec+rec) if (prec+rec) else 0.0
        return prec, rec, f1

    res = _unwrap(summary)
    per_edge = res["per_edge"]
    deg_v = _deg_rowsum(W1)

    rows_out: List[Dict[str, Any]] = []
    A_pdi, B_pdi = [], []
    A_cv,  B_cv  = [], []

    for row in per_edge:
        g = _label(row)
        if g not in ("A", "B"):
            continue

        preserved = row.get("preserved", ())
        degs = _lookup_degs(preserved, deg_v)

        pdi = _pdi(degs)
        cv  = _cv(degs)

        if g == "A":
            A_pdi.append(pdi); A_cv.append(cv)
        else:
            B_pdi.append(pdi); B_cv.append(cv)

        if return_rows:
            rows_out.append({
                "em_nodes": tuple(row.get("em_nodes", ())),
                "preserved": tuple(preserved),
                "group": g,
                "PDI": pdi,
                "CV": cv,
                "H_Ks": tuple(row.get("H_Ks", ())),
                "C_Ks": tuple(row.get("C_Ks", ())),
                "delta_f1": float(row.get("H_f1", 0.0) - row.get("C_f1", 0.0)),
            })

    def _best_threshold(values_A, values_B, rule: str):
        # rule:
        #   "A_if_low"  => predict A when metric <= t  (e.g., PDI, CV)
        #   "A_if_high" => predict A when metric >= t
        A = np.asarray([v for v in values_A if np.isfinite(v)], float)
        B = np.asarray([v for v in values_B if np.isfinite(v)], float)
        allv = np.concatenate([A, B]) if (A.size and B.size) else np.asarray([], float)
        if allv.size == 0:
            return {"t": float("nan"), "prec": float("nan"), "rec": float("nan"), "f1": float("nan")}

        lo, hi = float(np.nanmin(allv)), float(np.nanmax(allv))
        grid = np.linspace(lo, hi, grid_points)

        y_true = np.concatenate([np.ones_like(A, dtype=int), np.zeros_like(B, dtype=int)])
        best = (-1.0, None, None, None)  # f1, t, prec, rec

        for t in grid:
            if rule == "A_if_low":
                y_pred = np.concatenate([(A <= t).astype(int), (B <= t).astype(int)])
            else:
                y_pred = np.concatenate([(A >= t).astype(int), (B >= t).astype(int)])
            prec, rec, f1 = _f1_from_preds(y_true, y_pred)
            if f1 > best[0]:
                best = (f1, t, prec, rec)

        return {"t": float(best[1]), "prec": float(best[2]), "rec": float(best[3]), "f1": float(best[0])}

    out = {
        "nA": int(len(A_pdi)),
        "nB": int(len(B_pdi)),
        "PDI": {
            "A_mean": float(np.nanmean(A_pdi)) if A_pdi else float("nan"),
            "B_mean": float(np.nanmean(B_pdi)) if B_pdi else float("nan"),
            "best_threshold_A_if_low": _best_threshold(A_pdi, B_pdi, rule="A_if_low"),
        },
        "CV": {
            "A_mean": float(np.nanmean(A_cv)) if A_cv else float("nan"),
            "B_mean": float(np.nanmean(B_cv)) if B_cv else float("nan"),
            "best_threshold_A_if_low": _best_threshold(A_cv, B_cv, rule="A_if_low"),
        },
    }
    if return_rows:
        out["rows"] = rows_out
    return out


from typing import Any, Dict, Mapping, Optional, Iterable, Sequence, Tuple, List

import json
import numpy as np

try:
    import scipy.sparse as sp
except Exception:
    sp = None


# ---------------------------
# 1) Save summary as JSON
# ---------------------------

class _NumpyJSONEncoder(json.JSONEncoder):
    def default(self, obj):
        import numpy as _np
        if isinstance(obj, (_np.integer,)):
            return int(obj)
        if isinstance(obj, (_np.floating,)):
            return float(obj)
        if isinstance(obj, (_np.ndarray,)):
            return obj.tolist()
        if isinstance(obj, (set,)):
            return sorted(list(obj), key=str)
        if isinstance(obj, (tuple,)):
            return list(obj)
        return super().default(obj)


def save_summary_as_json(
    summary_obj: Any,
    json_path: str,
    *,
    indent: int = 2,
    ensure_ascii: bool = False,
) -> str:
    """
    Save the output of summarize_best_K_combo_over_edges to JSON.

    Accepts:
      - dict (the summary)
      - tuple (summary, ...) -> saves the first element (summary dict)

    Returns the written path.
    """
    summary = summary_obj[0] if isinstance(summary_obj, tuple) else summary_obj
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, cls=_NumpyJSONEncoder, indent=indent, ensure_ascii=ensure_ascii)
    return json_path


# ---------------------------
# 2) Run diagnostics from a JSON summary
# ---------------------------

def _deg_rowsum(W1) -> np.ndarray:
    """Vertex degree d(v)=Σ_e W(v,e) as row-sum of W1 (dense or sparse)."""
    if sp is not None and sp.isspmatrix(W1):
        return np.asarray(W1.sum(axis=1)).ravel().astype(float)
    return np.asarray(W1.sum(axis=1), dtype=float).ravel()


def _group_label(row: Dict[str, Any]) -> str:
    H_Ks = tuple(row.get("H_Ks", ()))
    C_Ks = tuple(row.get("C_Ks", ()))
    h_sz, c_sz = len(H_Ks), len(C_Ks)
    if (h_sz > 1) and (c_sz == 1):
        return "A"
    if (h_sz == 1) and (c_sz == 1):
        return "B"
    return "OTHER"


def _lookup_degs(nodes: Iterable[Any], deg_v: np.ndarray, node_map: Mapping[Any, int]) -> List[float]:
    out = []
    for n in nodes:
        idx = node_map.get(n, None)
        if idx is None:
            continue
        out.append(float(deg_v[idx]))
    return out


def _entropy_from_degrees(deg: Sequence[float], eps: float = 1e-12) -> float:
    """H = -Σ p log p with p_i = d_i/sum(d). Natural log. Returns nan if empty/zero-sum."""
    if not deg:
        return float("nan")
    x = np.asarray(deg, float)
    s = float(x.sum())
    if s <= eps:
        return float("nan")
    p = x / s
    p = p[p > 0]
    return float(-(p * np.log(p)).sum())


def _preserved_dominance(deg_pres: Sequence[float], eps: float = 1e-12) -> float:
    """PDI = max(d(P)) / sum(d(P)) in [0,1]."""
    if not deg_pres:
        return float("nan")
    s = float(np.sum(deg_pres))
    if s <= eps:
        return float("nan")
    return float(np.max(deg_pres) / s)


def _preserved_missing_ratio(deg_pres: Sequence[float], deg_miss: Sequence[float], eps: float = 1e-12) -> float:
    """Ratio = max_{P} d / (max_{M} d + eps)."""
    if (not deg_pres) or (not deg_miss):
        return float("nan")
    return float(np.max(deg_pres) / (np.max(deg_miss) + eps))


def diagnostic_from_summary_json(
    json_path: str,
    W1,
    node_map: Mapping[Any, int],
    *,
    include_other: bool = True,
    eps: float = 1e-12,
) -> Dict[str, Any]:
    """
    Load a saved summary JSON and compute diagnostics (A/B/OTHER split) using W1-degrees.

    Outputs:
      {
        "rows": [ {group, em_nodes, combo_key, pdi_preserved, ratio_pres_max_over_miss_max, entropy_missing, ...}, ...],
        "by_group": { "A": {...means...}, "B": {...}, "OTHER": {...} },
        "meta": {...}
      }
    """
    with open(json_path, "r", encoding="utf-8") as f:
        summary = json.load(f)

    per_edge = summary.get("per_edge", [])
    deg_v = _deg_rowsum(W1)

    rows_out: List[Dict[str, Any]] = []

    for row in per_edge:
        g = _group_label(row)
        if (not include_other) and (g == "OTHER"):
            continue

        preserved = row.get("preserved", [])
        missing = row.get("missing", [])
        em_nodes = tuple(row.get("em_nodes", ()))

        deg_pres = _lookup_degs(preserved, deg_v, node_map)
        deg_miss = _lookup_degs(missing, deg_v, node_map)

        rows_out.append({
            "group": g,
            "edge_size": int(len(em_nodes)),
            "em_nodes": em_nodes,
            "combo_key": row.get("edge", None),

            # diagnostics
            "pdi_preserved": _preserved_dominance(deg_pres, eps=eps),
            "ratio_pres_max_over_miss_max": _preserved_missing_ratio(deg_pres, deg_miss, eps=eps),
            "entropy_missing": _entropy_from_degrees(deg_miss, eps=eps),

            # keep useful perf fields
            "H_Ks": tuple(row.get("H_Ks", ())),
            "C_Ks": tuple(row.get("C_Ks", ())),
            "H_f1": float(row.get("H_f1", float("nan"))),
            "C_f1": float(row.get("C_f1", float("nan"))),
            "delta_f1": float(row.get("H_f1", 0.0) - row.get("C_f1", 0.0)),
        })

    def _nanmean(vals: Sequence[float]) -> float:
        x = np.asarray(vals, float)
        x = x[np.isfinite(x)]
        return float(x.mean()) if x.size else float("nan")

    by_group: Dict[str, Dict[str, Any]] = {}
    for g in ("A", "B", "OTHER"):
        gg = [r for r in rows_out if r["group"] == g]
        if not gg:
            continue
        by_group[g] = {
            "n": int(len(gg)),
            "pdi_mean": _nanmean([r["pdi_preserved"] for r in gg]),
            "ratio_mean": _nanmean([r["ratio_pres_max_over_miss_max"] for r in gg]),
            "entropy_missing_mean": _nanmean([r["entropy_missing"] for r in gg]),
            "delta_f1_mean": _nanmean([r["delta_f1"] for r in gg]),
        }

    return {
        "rows": rows_out,
        "by_group": by_group,
        "meta": {
            "json_path": json_path,
            "include_other": include_other,
            "n_rows": int(len(rows_out)),
        },
    }



def load_summary_json(path: str) -> Dict[str, Any]:
    """
    Load a summary saved as JSON.

    Supports either:
      - a dict with keys {"per_edge", "summary", ...}
      - a wrapper dict that contains that dict under some key (rare)
      - a tuple-like saved structure is NOT supported by JSON, so you should save the dict only.
    """
    with open(path, "r", encoding="utf-8") as f:
        obj = json.load(f)

    # If user accidentally saved {"out": {...}} etc., try to unwrap.
    if isinstance(obj, dict) and "per_edge" in obj:
        return obj
    if isinstance(obj, dict):
        for k, v in obj.items():
            if isinstance(v, dict) and "per_edge" in v:
                return v

    raise ValueError(f"Could not find 'per_edge' in JSON at: {path}")


from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple, Union, Callable

# ---------------------------
# 2) diagnostics
# ---------------------------
def run_group_diagnostics(
    summary: Union[Dict[str, Any], Tuple[Any, ...]],
    *,
    # for degree/hubs (optional)
    W1: Optional[Any] = None,
    node_map: Optional[Mapping[Any, int]] = None,
    hub_quantile: float = 0.95,          # top 5% degrees are hubs
    # for overlap with Eo (optional but recommended)
    Eo: Optional[Iterable[Iterable[Any]]] = None,
    # settings
    casefold_nodes: bool = False,        # set True if you want 'Istanbul' == 'istanbul'
    min_intersection: int = 1,           # overlap flags
) -> Dict[str, Any]:
    """
    Run a battery of tests for EACH grouping family:
      (i) "multi_vs_single": groups defined by Ks sizes (A/B/OTHER)
      (ii) "H_better_than_C": groups defined by H_f1 > C_f1 (H_gt_C / H_le_C)

    Tests include:
      - degree stats (mean/median) for preserved / correct / union (if W1 provided)
      - hub prevalence in preserved / correct / union (if W1 provided)
      - overlap with Eo for union and correct only:
            * intersection size
            * jaccard
            * fraction of rows with intersection >= min_intersection
        (if Eo provided)

    Returns a nested dict with results per grouping family and group label.

    Notes
    -----
    - Degree is computed exactly as d(v)=sum_e W1[v,e] (row-sum).
    - "Correct" uses row["H_corrects_nodes"] or row["C_corrects_nodes"] depending on context.
      For overlap tests we typically evaluate union using BOTH models separately; we report both.
    """

    def _unwrap(res):
        return res[0] if isinstance(res, tuple) else res

    res = _unwrap(summary)
    per_edge: List[Dict[str, Any]] = list(res.get("per_edge", []))
    if not per_edge:
        raise ValueError("summary['per_edge'] is empty.")

    # ---- normalization helpers ----
    def _norm_node(x: Any) -> Any:
        if not casefold_nodes:
            return x
        return x.casefold() if isinstance(x, str) else x

    def _norm_list(xs: Iterable[Any]) -> List[Any]:
        return [_norm_node(x) for x in xs]

    # ---- degree + hub helpers ----
    deg_v = None
    hub_mask = None  # boolean array of length |V|
    hub_set = None   # set of node indices in hub mask

    if W1 is not None:
        if node_map is None:
            raise ValueError("If W1 is provided, node_map must be provided too.")

        # row-sums
        if sp is not None and sp.isspmatrix(W1):
            deg_v = np.asarray(W1.sum(axis=1)).ravel().astype(float)
        else:
            deg_v = np.asarray(W1.sum(axis=1), dtype=float).ravel()

        # hubs by quantile
        q = float(np.quantile(deg_v, hub_quantile))
        hub_mask = (deg_v >= q)
        hub_set = set(np.flatnonzero(hub_mask).tolist())

    def _degrees(nodes: Iterable[Any]) -> List[float]:
        if deg_v is None:
            return []
        out: List[float] = []
        for n in nodes:
            idx = node_map.get(n, None)
            if idx is None:
                continue
            out.append(float(deg_v[idx]))
        return out

    def _is_hub(nodes: Iterable[Any]) -> List[int]:
        """Return 1/0 per node for hub membership."""
        if hub_set is None:
            return []
        out: List[int] = []
        for n in nodes:
            idx = node_map.get(n, None)
            if idx is None:
                continue
            out.append(1 if idx in hub_set else 0)
        return out

    # ---- Eo overlap helpers ----
    Eo_sets = None
    if Eo is not None:
        Eo_sets = [frozenset(_norm_list(e)) for e in Eo]

    def _best_overlap_stats(S: Iterable[Any]) -> Dict[str, float]:
        """
        Compare a set S to all Eo edges and return:
          - max_intersection
          - max_jaccard
        """
        if Eo_sets is None:
            return {}
        S = frozenset(_norm_list(S))
        if not S:
            return {"max_intersection": 0.0, "max_jaccard": 0.0}
        best_i = 0
        best_j = 0.0
        for e in Eo_sets:
            inter = len(S & e)
            if inter > best_i:
                best_i = inter
            union = len(S | e)
            j = (inter / union) if union else 0.0
            if j > best_j:
                best_j = j
        return {"max_intersection": float(best_i), "max_jaccard": float(best_j)}

    # ---- aggregation helpers ----
    def _summarize_numeric(vals: List[float]) -> Dict[str, float]:
        if not vals:
            return {"n": 0, "mean": float("nan"), "median": float("nan")}
        a = np.asarray(vals, float)
        return {"n": int(a.size), "mean": float(a.mean()), "median": float(np.median(a))}

    def _summarize_rate(vals01: List[int]) -> Dict[str, float]:
        if not vals01:
            return {"n": 0, "rate": float("nan")}
        a = np.asarray(vals01, int)
        return {"n": int(a.size), "rate": float(a.mean())}

    # ---- group definitions ----
    def _group_multi_vs_single(row: Dict[str, Any]) -> str:
        H_Ks = tuple(row.get("H_Ks", ()))
        C_Ks = tuple(row.get("C_Ks", ()))
        h_sz, c_sz = len(H_Ks), len(C_Ks)
        if (h_sz > 1) and (c_sz == 1):
            return "A_multiH_singleC"
        if (h_sz == 1) and (c_sz == 1):
            return "B_singleH_singleC"
        return "OTHER"

    def _group_H_better_than_C(row: Dict[str, Any]) -> str:
        h = float(row.get("H_f1", 0.0))
        c = float(row.get("C_f1", 0.0))
        return "H_gt_C" if h > c else "H_le_C"

    grouping_families = {
        "multi_vs_single": _group_multi_vs_single,
        "H_better_than_C": _group_H_better_than_C,
    }

    # ---- run battery ----
    out: Dict[str, Any] = {"meta": {}, "groupings": {}}
    out["meta"] = {
        "n_rows": len(per_edge),
        "degree_enabled": (W1 is not None),
        "Eo_overlap_enabled": (Eo is not None),
        "hub_quantile": hub_quantile,
        "casefold_nodes": casefold_nodes,
        "min_intersection": min_intersection,
    }

    for fam_name, fam_func in grouping_families.items():
        buckets: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        for row in per_edge:
            g = fam_func(row)
            buckets[g].append(row)

        fam_res: Dict[str, Any] = {"groups": {}, "n_groups": len(buckets)}
        for gname, rows in buckets.items():
            # For each row, compute metrics for:
            #   preserved
            #   H_corrects, C_corrects
            #   union(preserved, H_corrects), union(preserved, C_corrects)
            deg_pres_all: List[float] = []
            deg_Hcorr_all: List[float] = []
            deg_Ccorr_all: List[float] = []
            deg_unionH_all: List[float] = []
            deg_unionC_all: List[float] = []

            hub_pres_all: List[int] = []
            hub_Hcorr_all: List[int] = []
            hub_Ccorr_all: List[int] = []
            hub_unionH_all: List[int] = []
            hub_unionC_all: List[int] = []

            ov_unionH_inter: List[float] = []
            ov_unionH_jacc: List[float] = []
            ov_unionC_inter: List[float] = []
            ov_unionC_jacc: List[float] = []
            ov_Hcorr_inter: List[float] = []
            ov_Hcorr_jacc: List[float] = []
            ov_Ccorr_inter: List[float] = []
            ov_Ccorr_jacc: List[float] = []

            for row in rows:
                preserved = set(_norm_list(row.get("preserved", ())))
                Hcorr = set(_norm_list(row.get("H_corrects_nodes", ())))
                Ccorr = set(_norm_list(row.get("C_corrects_nodes", ())))

                unionH = preserved | Hcorr
                unionC = preserved | Ccorr

                # degree/hubs
                if deg_v is not None:
                    deg_pres_all.extend(_degrees(preserved))
                    deg_Hcorr_all.extend(_degrees(Hcorr))
                    deg_Ccorr_all.extend(_degrees(Ccorr))
                    deg_unionH_all.extend(_degrees(unionH))
                    deg_unionC_all.extend(_degrees(unionC))

                    hub_pres_all.extend(_is_hub(preserved))
                    hub_Hcorr_all.extend(_is_hub(Hcorr))
                    hub_Ccorr_all.extend(_is_hub(Ccorr))
                    hub_unionH_all.extend(_is_hub(unionH))
                    hub_unionC_all.extend(_is_hub(unionC))

                # Eo overlap
                if Eo_sets is not None:
                    s = _best_overlap_stats(unionH)
                    ov_unionH_inter.append(s["max_intersection"])
                    ov_unionH_jacc.append(s["max_jaccard"])

                    s = _best_overlap_stats(unionC)
                    ov_unionC_inter.append(s["max_intersection"])
                    ov_unionC_jacc.append(s["max_jaccard"])

                    s = _best_overlap_stats(Hcorr)
                    ov_Hcorr_inter.append(s["max_intersection"])
                    ov_Hcorr_jacc.append(s["max_jaccard"])

                    s = _best_overlap_stats(Ccorr)
                    ov_Ccorr_inter.append(s["max_intersection"])
                    ov_Ccorr_jacc.append(s["max_jaccard"])

            # “fraction with intersection >= min_intersection”
            def _frac_ge(vals: List[float], thr: float) -> float:
                if not vals:
                    return float("nan")
                return float(np.mean([v >= thr for v in vals]))

            group_report: Dict[str, Any] = {
                "n_rows": len(rows),
                "degree": {},
                "hubs": {},
                "Eo_overlap": {},
            }

            if deg_v is not None:
                group_report["degree"] = {
                    "preserved": _summarize_numeric(deg_pres_all),
                    "H_corrects": _summarize_numeric(deg_Hcorr_all),
                    "C_corrects": _summarize_numeric(deg_Ccorr_all),
                    "preserved_union_Hcorrects": _summarize_numeric(deg_unionH_all),
                    "preserved_union_Ccorrects": _summarize_numeric(deg_unionC_all),
                }
                group_report["hubs"] = {
                    "preserved": _summarize_rate(hub_pres_all),
                    "H_corrects": _summarize_rate(hub_Hcorr_all),
                    "C_corrects": _summarize_rate(hub_Ccorr_all),
                    "preserved_union_Hcorrects": _summarize_rate(hub_unionH_all),
                    "preserved_union_Ccorrects": _summarize_rate(hub_unionC_all),
                }

            if Eo_sets is not None:
                group_report["Eo_overlap"] = {
                    "union_H": {
                        "max_intersection": _summarize_numeric(ov_unionH_inter),
                        "max_jaccard": _summarize_numeric(ov_unionH_jacc),
                        "frac_intersection_ge_min": _frac_ge(ov_unionH_inter, float(min_intersection)),
                    },
                    "union_C": {
                        "max_intersection": _summarize_numeric(ov_unionC_inter),
                        "max_jaccard": _summarize_numeric(ov_unionC_jacc),
                        "frac_intersection_ge_min": _frac_ge(ov_unionC_inter, float(min_intersection)),
                    },
                    "H_corrects_only": {
                        "max_intersection": _summarize_numeric(ov_Hcorr_inter),
                        "max_jaccard": _summarize_numeric(ov_Hcorr_jacc),
                        "frac_intersection_ge_min": _frac_ge(ov_Hcorr_inter, float(min_intersection)),
                    },
                    "C_corrects_only": {
                        "max_intersection": _summarize_numeric(ov_Ccorr_inter),
                        "max_jaccard": _summarize_numeric(ov_Ccorr_jacc),
                        "frac_intersection_ge_min": _frac_ge(ov_Ccorr_inter, float(min_intersection)),
                    },
                }

            fam_res["groups"][gname] = group_report

        out["groupings"][fam_name] = fam_res

    return out




def show_example_Em_with_sets_by_grouping(
    summary: Dict[str, Any],
    *,
    grouping: str = "MULTI_vs_SINGLE",   # {"MULTI_vs_SINGLE","F1_H_gt_C"}
    group_defs: Optional[Dict[str, Callable[[Dict[str, Any]], bool]]] = None,
    n_per_group: int = 3,                # default K per group
    n_map: Optional[Dict[str, int]] = None,  # override per group: {"A":5,"B":5,...}
    max_nodes: int = 20,
    sample: bool = False,
    seed: int = 42,
    max_scan: Optional[int] = None,
    show_full: bool = True,
    require_fields: bool = False,
    print_report: bool = True,
) -> Dict[str, List[Dict[str, Any]]]:
    """
    Generalized version of show_example_Em_with_sets that can show examples
    for *any* grouping scheme.

    Built-ins:
      1) grouping="MULTI_vs_SINGLE"
         - A: |H_Ks| > 1 and |C_Ks| = 1
         - B: |H_Ks| = 1 and |C_Ks| = 1
         - OTHER: everything else (optional, via n_map)

      2) grouping="F1_H_gt_C"
         - H_gt_C: H_f1 > C_f1
         - H_eq_C: H_f1 == C_f1
         - H_lt_C: H_f1 < C_f1

    You can also pass group_defs explicitly:
      group_defs={"A": lambda r: ..., "B": lambda r: ...}

    Reservoir sampling per group is supported (sample=True), without shuffling.

    Returns
    -------
    dict[group_name] -> list of picked rows (original row dicts).
    """

    def _ellipsize(xs: Iterable[Any], k: int) -> List[Any]:
        xs = list(xs)
        return xs if (show_full or len(xs) <= k) else xs[:k] + ["..."]

    def _get_tuple(r: Dict[str, Any], key: str) -> Tuple[Any, ...]:
        v = r.get(key, ())
        if v is None:
            return ()
        if isinstance(v, tuple):
            return v
        if isinstance(v, list):
            return tuple(v)
        return tuple(v) if isinstance(v, (set,)) else (v,)

    def _get_float(r: Dict[str, Any], key: str, default: float = 0.0) -> float:
        try:
            return float(r.get(key, default))
        except Exception:
            return default

    def _maybe_add(reservoir: List[Dict[str, Any]], item: Dict[str, Any], k: int, seen: int, rng: random.Random):
        """Classic reservoir sampling: keep k items uniformly from a stream."""
        seen += 1
        if len(reservoir) < k:
            reservoir.append(item)
        else:
            j = rng.randint(1, seen)
            if j <= k:
                reservoir[j - 1] = item
        return reservoir, seen

    # --- resolve rows ---
    rows = summary.get("per_edge", [])
    if not isinstance(rows, list):
        rows = list(rows) if rows is not None else []

    # --- built-in group definitions ---
    grouping = (grouping or "").strip()

    if group_defs is None:
        if grouping == "MULTI_vs_SINGLE":
            def is_A(r: Dict[str, Any]) -> bool:
                h_sz = len(_get_tuple(r, "H_Ks"))
                c_sz = len(_get_tuple(r, "C_Ks"))
                return (h_sz > 1) and (c_sz == 1)

            def is_B(r: Dict[str, Any]) -> bool:
                h_sz = len(_get_tuple(r, "H_Ks"))
                c_sz = len(_get_tuple(r, "C_Ks"))
                return (h_sz == 1) and (c_sz == 1)

            def is_OTHER(r: Dict[str, Any]) -> bool:
                return not (is_A(r) or is_B(r))

            group_defs = {"A": is_A, "B": is_B, "OTHER": is_OTHER}

        elif grouping == "F1_H_gt_C":
            def h_gt(r: Dict[str, Any]) -> bool:
                return _get_float(r, "H_f1") > _get_float(r, "C_f1")

            def h_eq(r: Dict[str, Any]) -> bool:
                return _get_float(r, "H_f1") == _get_float(r, "C_f1")

            def h_lt(r: Dict[str, Any]) -> bool:
                return _get_float(r, "H_f1") < _get_float(r, "C_f1")

            group_defs = {"H_gt_C": h_gt, "H_eq_C": h_eq, "H_lt_C": h_lt}

        else:
            raise ValueError(
                f"Unknown grouping={grouping!r}. "
                f"Use 'MULTI_vs_SINGLE', 'F1_H_gt_C', or pass group_defs."
            )

    # --- per-group target counts ---
    if n_map is None:
        n_map = {g: n_per_group for g in group_defs.keys()}
    else:
        # ensure all groups exist; default to n_per_group where missing
        n_map = dict(n_map)
        for g in group_defs.keys():
            n_map.setdefault(g, n_per_group)

    # --- initialize reservoirs and counters ---
    rng = random.Random(seed)
    picked: Dict[str, List[Dict[str, Any]]] = {g: [] for g in group_defs.keys()}
    seen: Dict[str, int] = {g: 0 for g in group_defs.keys()}

    def _want_more() -> bool:
        return any(len(picked[g]) < int(n_map.get(g, 0)) for g in group_defs.keys())

    # --- scan rows ---
    scanned = 0
    for r in rows:
        # optional strictness: skip rows lacking keys
        if require_fields:
            needed = {"em_nodes", "missing", "preserved", "H_Ks", "C_Ks", "H_f1", "C_f1"}
            if any(k not in r for k in needed):
                continue

        # assign to first matching group (order matters if predicates overlap)
        assigned = None
        for g, pred in group_defs.items():
            try:
                if pred(r):
                    assigned = g
                    break
            except Exception:
                continue

        if assigned is not None:
            k_target = int(n_map.get(assigned, 0))
            if k_target > 0:
                if sample:
                    picked[assigned], seen[assigned] = _maybe_add(
                        picked[assigned], r, k_target, seen[assigned], rng
                    )
                else:
                    if len(picked[assigned]) < k_target:
                        picked[assigned].append(r)

        if (not sample) and (not _want_more()):
            break

        scanned += 1
        if (max_scan is not None) and (scanned >= max_scan):
            break

    # --- printing ---
    def _print_one_group(title: str, rows_g: List[Dict[str, Any]]):
        print(f"\n=== {title}: showing {len(rows_g)} example(s) ===")
        for i, r in enumerate(rows_g, 1):
            em_nodes  = _get_tuple(r, "em_nodes")
            missing   = _get_tuple(r, "missing")
            preserved = _get_tuple(r, "preserved")
            H_corr    = _get_tuple(r, "H_corrects_nodes")
            C_corr    = _get_tuple(r, "C_corrects_nodes")
            H_Ks      = _get_tuple(r, "H_Ks")
            C_Ks      = _get_tuple(r, "C_Ks")
            H_f1      = _get_float(r, "H_f1")
            C_f1      = _get_float(r, "C_f1")
            d_f1      = H_f1 - C_f1

            print(f"- [{i}] Em size={len(em_nodes)} | H_Ks={H_Ks} | C_Ks={C_Ks} | ΔF1={d_f1:.3f}")
            print(f"      Em:        {_ellipsize(em_nodes, max_nodes)}")
            print(f"      preserved: {_ellipsize(preserved, max_nodes)}  (|pres|={len(preserved)})")
            print(f"      missing:   {_ellipsize(missing, max_nodes)}    (|miss|={len(missing)})")
            print(f"      H_corrects_nodes: {_ellipsize(H_corr, max_nodes)}")
            print(f"      C_corrects_nodes: {_ellipsize(C_corr, max_nodes)}")

    if print_report:
        if grouping == "MULTI_vs_SINGLE":
            pretty = {
                "A": "Group A (Hyperwalk multi-K, Clique single-K)",
                "B": "Group B (both single-K)",
                "OTHER": "Group OTHER (everything else)",
            }
        elif grouping == "F1_H_gt_C":
            pretty = {
                "H_gt_C": "Group (H_f1 > C_f1)",
                "H_eq_C": "Group (H_f1 = C_f1)",
                "H_lt_C": "Group (H_f1 < C_f1)",
            }
        else:
            pretty = {g: f"Group {g}" for g in group_defs.keys()}

        for g in group_defs.keys():
            if int(n_map.get(g, 0)) <= 0:
                continue
            _print_one_group(pretty.get(g, g), picked[g])

    return picked



def analyze_flip_reasons_by_preserved(
    summary: Dict[str, Any],
    *,
    # Grouping definition (matches your earlier A/B)
    group_mode: str = "multi_vs_single",  # {"multi_vs_single", "f1_H_gt_C"}
    # Report controls
    top_k_nodes: int = 8,
    min_permutations: int = 2,
    verbose: bool = True,
    # Optional node typing
    node_type_fn: Optional[Callable[[Any], str]] = None,
) -> Dict[str, Any]:
    """
    For each *base* edge that appears multiple times (different preserved sets),
    detect flips between groups and explain flips via differences in PRESERVED nodes.

    Groups:
      - group_mode="multi_vs_single":
          A: |H_Ks|>1 and |C_Ks|==1
          B: |H_Ks|==1 and |C_Ks|==1
      - group_mode="f1_H_gt_C":
          A: H_f1 > C_f1
          B: H_f1 <= C_f1

    The function compares, for each flipping base edge:
      - preservation rate of each node in A vs B rows
      - nodes with largest Δ(rate)
      - type breakdown (via node_type_fn, optional)

    Returns a dict with one entry per flipping base edge.
    """

    def _unwrap(res):
        return res[0] if isinstance(res, tuple) else res

    def _default_type(n: Any) -> str:
        s = str(n)
        # Very lightweight heuristics (override with node_type_fn for your real taxonomy)
        if "Secretary of" in s or "White House" in s:
            return "US_office"
        if "Department of" in s:
            return "US_department"
        if "Agency" in s or "Intelligence" in s:
            return "organization"
        if "," in s:
            return "place_detail"
        return "place_or_entity"

    type_fn = node_type_fn or _default_type

    def _group_label(row: Dict[str, Any]) -> str:
        if group_mode == "multi_vs_single":
            H_Ks = tuple(row.get("H_Ks", ()))
            C_Ks = tuple(row.get("C_Ks", ()))
            h_sz, c_sz = len(H_Ks), len(C_Ks)
            if h_sz > 1 and c_sz == 1:
                return "A"
            if h_sz == 1 and c_sz == 1:
                return "B"
            return "OTHER"
        elif group_mode == "f1_H_gt_C":
            H_f1 = float(row.get("H_f1", 0.0))
            C_f1 = float(row.get("C_f1", 0.0))
            return "A" if (H_f1 > C_f1) else "B"
        else:
            raise ValueError(f"Unknown group_mode={group_mode!r}")

    res = _unwrap(summary)
    rows = list(res.get("per_edge", []))

    # ---- index rows by base edge (em_nodes) ----
    by_edge: Dict[Tuple[Any, ...], List[Dict[str, Any]]] = defaultdict(list)
    for r in rows:
        em_nodes = tuple(r.get("em_nodes", ()))
        if not em_nodes:
            continue
        by_edge[em_nodes].append(r)

    flips: List[Tuple[Any, ...]] = []
    for em_nodes, rr in by_edge.items():
        labels = {_group_label(x) for x in rr}
        if ("A" in labels) and ("B" in labels):
            # require at least min_permutations total rows for stability
            if len(rr) >= min_permutations:
                flips.append(em_nodes)

    report: Dict[str, Any] = {
        "group_mode": group_mode,
        "n_edges_total": len(by_edge),
        "n_flipping_edges": len(flips),
        "flips": [],
    }

    # ---- per flipping base edge: compare preserved patterns ----
    for em_nodes in flips:
        rr = by_edge[em_nodes]

        A_rows = [r for r in rr if _group_label(r) == "A"]
        B_rows = [r for r in rr if _group_label(r) == "B"]

        # preservation counts: how often each node is preserved in each group
        A_count = Counter()
        B_count = Counter()
        for r in A_rows:
            A_count.update(set(r.get("preserved", ())))
        for r in B_rows:
            B_count.update(set(r.get("preserved", ())))

        nA = max(1, len(A_rows))
        nB = max(1, len(B_rows))

        # rates over the universe of nodes in the base edge
        deltas = []
        for v in em_nodes:
            pA = A_count[v] / nA
            pB = B_count[v] / nB
            deltas.append((v, pA, pB, pA - pB, abs(pA - pB)))

        # sort by |Δ| (most discriminative preserved-status differences)
        deltas.sort(key=lambda t: (t[4], t[3]), reverse=True)

        top = deltas[:max(1, top_k_nodes)]

        # type breakdown among the most discriminative nodes
        type_break = Counter(type_fn(v) for (v, pA, pB, d, ad) in top)

        # helpful “always preserved” vs “never preserved” signals
        always_in_A = sorted([v for (v, pA, pB, d, ad) in deltas if pA == 1.0 and pB < 1.0], key=str)
        always_in_B = sorted([v for (v, pA, pB, d, ad) in deltas if pB == 1.0 and pA < 1.0], key=str)

        # examples (keep one row each, for inspection)
        exA = None
        exB = None
        if A_rows:
            r = max(A_rows, key=lambda x: float(x.get("H_f1", 0.0) - x.get("C_f1", 0.0)))
            exA = {
                "preserved": list(r.get("preserved", ())),
                "missing": list(r.get("missing", ())),
                "H_Ks": tuple(r.get("H_Ks", ())),
                "C_Ks": tuple(r.get("C_Ks", ())),
                "H_f1": float(r.get("H_f1", 0.0)),
                "C_f1": float(r.get("C_f1", 0.0)),
                "delta_f1": float(r.get("H_f1", 0.0) - r.get("C_f1", 0.0)),
                "H_corrects_nodes": list(r.get("H_corrects_nodes", ())),
                "C_corrects_nodes": list(r.get("C_corrects_nodes", ())),
                "combo_key": r.get("edge", None),
            }
        if B_rows:
            r = max(B_rows, key=lambda x: float(x.get("H_f1", 0.0) - x.get("C_f1", 0.0)))
            exB = {
                "preserved": list(r.get("preserved", ())),
                "missing": list(r.get("missing", ())),
                "H_Ks": tuple(r.get("H_Ks", ())),
                "C_Ks": tuple(r.get("C_Ks", ())),
                "H_f1": float(r.get("H_f1", 0.0)),
                "C_f1": float(r.get("C_f1", 0.0)),
                "delta_f1": float(r.get("H_f1", 0.0) - r.get("C_f1", 0.0)),
                "H_corrects_nodes": list(r.get("H_corrects_nodes", ())),
                "C_corrects_nodes": list(r.get("C_corrects_nodes", ())),
                "combo_key": r.get("edge", None),
            }

        flip_entry = {
            "em_nodes": em_nodes,
            "edge_size": len(em_nodes),
            "n_permutations": len(rr),
            "counts": {"A": len(A_rows), "B": len(B_rows), "OTHER": len(rr) - len(A_rows) - len(B_rows)},
            # main “reason” object: node-wise preservation shift
            "preserved_shift": [
                {"node": v, "pA": pA, "pB": pB, "delta": d, "abs_delta": ad, "type": type_fn(v)}
                for (v, pA, pB, d, ad) in top
            ],
            "always_preserved_in_A_not_B": always_in_A,
            "always_preserved_in_B_not_A": always_in_B,
            "type_breakdown_top": dict(type_break),
            "examples": {"A": exA, "B": exB},
        }

        report["flips"].append(flip_entry)

        if verbose:
            print("\n" + "=" * 80)
            print(f"FLIP EDGE | size={len(em_nodes)} | perms={len(rr)} | A={len(A_rows)} B={len(B_rows)}")
            print(f"em_nodes: {list(em_nodes)}")
            print("Top preserved-shift nodes (pA, pB, Δ=pA-pB):")
            for x in flip_entry["preserved_shift"]:
                print(f"  - {x['node']}: pA={x['pA']:.2f}  pB={x['pB']:.2f}  Δ={x['delta']:+.2f}  type={x['type']}")
            if always_in_A:
                print(f"Always preserved in A (not always in B): {always_in_A}")
            if always_in_B:
                print(f"Always preserved in B (not always in A): {always_in_B}")
            print(f"Type breakdown (top nodes): {flip_entry['type_breakdown_top']}")

    # sort flips by how “clean” the flip is (largest top abs_delta)
    def _score_flip(entry):
        shifts = entry.get("preserved_shift", [])
        return shifts[0]["abs_delta"] if shifts else 0.0

    report["flips"].sort(key=_score_flip, reverse=True)
    return report


from typing import Any, Dict, Mapping, Optional, Tuple, List, Iterable
import numpy as np

def metric_separate_A_vs_B_by_hub_fraction(
    summary: Dict[str, Any],
    deg_v: np.ndarray,
    node_map: Mapping[Any, int],
    *,
    hub_quantile: float = 0.95,
    use_union: str = "preserved_union_Hcorrects",  # or "preserved_union_Ccorrects"
    grouping: str = "multi_vs_single",             # or "H_better_than_C"
    direction: str = "A_if_high",                  # {"A_if_high","A_if_low"}
) -> Dict[str, Any]:
    """
    Metric: fraction of hubs in a node-set per row, then threshold to separate groups.

    grouping="multi_vs_single":
      A: |H_Ks|>1 and |C_Ks|=1
      B: |H_Ks|=1 and |C_Ks|=1

    grouping="H_better_than_C":
      A: H_f1 > C_f1
      B: H_f1 <= C_f1
    """

    rows = summary.get("per_edge", [])

    # hub threshold on degrees
    deg_v = np.asarray(deg_v, float).ravel()
    thr = float(np.quantile(deg_v, hub_quantile))
    def is_hub(node):
        i = node_map.get(node, None)
        if i is None:
            return False
        return float(deg_v[i]) >= thr

    def label_row(r: Dict[str, Any]) -> Optional[str]:
        if grouping == "multi_vs_single":
            H_Ks = tuple(r.get("H_Ks", ()))
            C_Ks = tuple(r.get("C_Ks", ()))
            if (len(H_Ks) > 1) and (len(C_Ks) == 1):
                return "A"
            if (len(H_Ks) == 1) and (len(C_Ks) == 1):
                return "B"
            return None
        elif grouping == "H_better_than_C":
            return "A" if float(r.get("H_f1", 0.0)) > float(r.get("C_f1", 0.0)) else "B"
        else:
            raise ValueError("unknown grouping")

    def nodeset(r: Dict[str, Any]) -> List[Any]:
        pres = set(r.get("preserved", ()))
        if use_union == "preserved_union_Hcorrects":
            corr = set(r.get("H_corrects_nodes", ()))
        elif use_union == "preserved_union_Ccorrects":
            corr = set(r.get("C_corrects_nodes", ()))
        else:
            raise ValueError("use_union must be preserved_union_Hcorrects or preserved_union_Ccorrects")
        return list(pres | corr)

    # compute metric per row
    data = []  # (metric, true_label)
    for r in rows:
        y = label_row(r)
        if y is None:
            continue
        U = nodeset(r)
        if not U:
            continue
        hub_frac = sum(1 for v in U if is_hub(v)) / len(U)
        data.append((hub_frac, y))

    if not data:
        return {"error": "no labeled rows found for this grouping"}

    vals = np.array([x for x, _ in data], float)
    labs = [y for _, y in data]

    # sweep thresholds
    candidates = np.unique(vals)
    best = None
    for t in candidates:
        if direction == "A_if_high":
            predA = vals >= t
        else:
            predA = vals <= t

        tp = sum((p and y == "A") for p, y in zip(predA, labs))
        fp = sum((p and y == "B") for p, y in zip(predA, labs))
        fn = sum(((not p) and y == "A") for p, y in zip(predA, labs))

        prec = tp / (tp + fp) if (tp + fp) else 0.0
        rec  = tp / (tp + fn) if (tp + fn) else 0.0
        f1   = (2*prec*rec/(prec+rec)) if (prec+rec) else 0.0

        if (best is None) or (f1 > best["f1"]):
            best = {"t": float(t), "prec": float(prec), "rec": float(rec), "f1": float(f1)}

    A_mean = float(np.mean([v for v, y in data if y == "A"]))
    B_mean = float(np.mean([v for v, y in data if y == "B"]))

    return {
        "metric": f"hub_fraction({use_union})",
        "hub_quantile": hub_quantile,
        "hub_degree_threshold": thr,
        "grouping": grouping,
        "direction": direction,
        "A_mean": A_mean,
        "B_mean": B_mean,
        "best_threshold": best,
        "n_rows_used": len(data),
    }

def degree_from_W1(W1):
    if sp.isspmatrix(W1):
        return np.asarray(W1.sum(axis=1)).ravel().astype(float)
    return np.asarray(W1.sum(axis=1), dtype=float).ravel()






from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple
import json
import math


def _safe_mean(xs: Sequence[float]) -> float:
    xs = [x for x in xs if x is not None and not (isinstance(x, float) and math.isnan(x))]
    return float(sum(xs) / len(xs)) if xs else float("nan")


def _safe_median(xs: Sequence[float]) -> float:
    xs = sorted([x for x in xs if x is not None and not (isinstance(x, float) and math.isnan(x))])
    if not xs:
        return float("nan")
    n = len(xs)
    mid = n // 2
    return float(xs[mid]) if (n % 2 == 1) else float(0.5 * (xs[mid - 1] + xs[mid]))


def _quantile(values: Sequence[float], q: float) -> float:
    """Simple quantile with linear interpolation, q in [0,1]."""
    xs = sorted(values)
    if not xs:
        return float("nan")
    if q <= 0:
        return float(xs[0])
    if q >= 1:
        return float(xs[-1])
    pos = (len(xs) - 1) * q
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return float(xs[lo])
    w = pos - lo
    return float((1 - w) * xs[lo] + w * xs[hi])


def _f1(p: float, r: float) -> float:
    return 0.0 if (p <= 0 or r <= 0) else float(2 * p * r / (p + r))


def save_summary_json(summary: Dict[str, Any], path: str) -> None:
    """Save a summary dict (your 'summary' object) to JSON."""
    with open(path, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)


def load_summary_json(path: str) -> Dict[str, Any]:
    """Load a summary dict (your 'summary' object) from JSON."""
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def summarize_flip_findings(
    summary: Dict[str, Any],
    *,
    degree_map: Optional[Mapping[str, float]] = None,
    hub_quantile: float = 0.95,
    casefold_nodes: bool = False,
    # groupings to report
    include_multi_vs_single: bool = True,
    include_H_better_than_C: bool = True,
) -> Dict[str, Any]:
    """
    Summarize the "flip" findings into a compact, interpretable report.

    What it computes
    ----------------
    For each grouping (multi_vs_single, H_better_than_C), it reports:
      - counts per group
      - mean/median of hub fraction in:
          preserved
          H_corrects
          C_corrects
          preserved ∪ H_corrects
          preserved ∪ C_corrects
          H_only := H_corrects \ C_corrects  (CRITICAL for your question)
          C_only := C_corrects \ H_corrects
      - answer to: "Are Hyperwalk-only corrects ONLY hubs?"
          -> hub_fraction(H_only) close to 1?
      - also reports degree stats if degree_map is provided:
          mean/median degree for the same sets

    Requirements
    ------------
    summary must be the object that contains:
      summary["per_edge"] rows with keys:
        - "H_Ks", "C_Ks"
        - "H_f1", "C_f1"
        - "preserved" (list of nodes)
        - "missing"   (list of nodes)
        - "H_corrects_nodes" (list)
        - "C_corrects_nodes" (list)

    Returns
    -------
    report : dict (JSON-serializable)
    """

    rows = summary.get("per_edge", [])
    if not isinstance(rows, list):
        raise TypeError("summary['per_edge'] must be a list of rows.")

    def norm_node(x: Any) -> str:
        s = str(x)
        return s.casefold() if casefold_nodes else s

    # ---- build degrees + hub threshold ----
    degree_enabled = degree_map is not None
    deg = { (k.casefold() if casefold_nodes else k): float(v) for k, v in (degree_map or {}).items() }

    hub_degree_threshold = None
    if degree_enabled:
        deg_vals = [float(v) for v in deg.values() if v is not None and not math.isnan(float(v))]
        hub_degree_threshold = _quantile(deg_vals, hub_quantile) if deg_vals else float("nan")

    def is_hub(node: str) -> bool:
        if not degree_enabled:
            return False
        d = deg.get(node, None)
        if d is None:
            return False
        return bool(d >= hub_degree_threshold)

    def hub_fraction(nodes: Sequence[str]) -> float:
        nodes = list(nodes)
        if not nodes:
            return float("nan")
        if not degree_enabled:
            return float("nan")
        return float(sum(1 for n in nodes if is_hub(n)) / len(nodes))

    def degree_stats(nodes: Sequence[str]) -> Dict[str, Any]:
        if not degree_enabled:
            return {"n": len(nodes), "mean": float("nan"), "median": float("nan")}
        vals = [deg.get(n) for n in nodes]
        vals = [float(v) for v in vals if v is not None and not math.isnan(float(v))]
        return {"n": len(nodes), "mean": _safe_mean(vals), "median": _safe_median(vals)}

    # ---- groupers ----
    def group_multi_vs_single(r: Dict[str, Any]) -> str:
        h = len(tuple(r.get("H_Ks", ())))
        c = len(tuple(r.get("C_Ks", ())))
        if h > 1 and c == 1:
            return "A_multiH_singleC"
        if h == 1 and c == 1:
            return "B_singleH_singleC"
        return "OTHER"

    def group_H_better_than_C(r: Dict[str, Any]) -> str:
        hf = float(r.get("H_f1", 0.0))
        cf = float(r.get("C_f1", 0.0))
        return "H_gt_C" if hf > cf else "H_le_C"

    # ---- per-row feature extraction ----
    def row_sets(r: Dict[str, Any]) -> Dict[str, List[str]]:
        preserved = [norm_node(x) for x in r.get("preserved", [])]
        Hc = [norm_node(x) for x in r.get("H_corrects_nodes", [])]
        Cc = [norm_node(x) for x in r.get("C_corrects_nodes", [])]
        sp = set(preserved)
        sH = set(Hc)
        sC = set(Cc)
        union_H = sorted(sp | sH)
        union_C = sorted(sp | sC)
        H_only = sorted(sH - sC)
        C_only = sorted(sC - sH)
        both = sorted(sH & sC)
        return {
            "preserved": sorted(sp),
            "H_corrects": sorted(sH),
            "C_corrects": sorted(sC),
            "preserved_union_Hcorrects": union_H,
            "preserved_union_Ccorrects": union_C,
            "H_only": H_only,
            "C_only": C_only,
            "H_and_C": both,
        }

    def summarize_group(group_rows: List[Dict[str, Any]]) -> Dict[str, Any]:
        # pool node-sets across rows (node-level distribution)
        pooled: Dict[str, List[str]] = {
            "preserved": [],
            "H_corrects": [],
            "C_corrects": [],
            "preserved_union_Hcorrects": [],
            "preserved_union_Ccorrects": [],
            "H_only": [],
            "C_only": [],
            "H_and_C": [],
        }

        # per-row hub fractions for each set (edge-level distribution)
        per_row_hf: Dict[str, List[float]] = {k: [] for k in pooled.keys()}

        # per-row degrees (edge-level distribution)
        per_row_deg_mean: Dict[str, List[float]] = {k: [] for k in pooled.keys()}

        for r in group_rows:
            ss = row_sets(r)
            for k in pooled.keys():
                nodes = ss[k]
                pooled[k].extend(nodes)

                hf = hub_fraction(nodes)
                per_row_hf[k].append(hf)

                if degree_enabled:
                    ds = degree_stats(nodes)
                    per_row_deg_mean[k].append(float(ds["mean"]))

        out = {
            "n_rows": len(group_rows),
            "hub_fraction": {},
            "degree": {},
            "core_questions": {},
        }

        for k, nodes in pooled.items():
            out["hub_fraction"][k] = {
                "node_level": {
                    "n_nodes": len(nodes),
                    "rate": hub_fraction(nodes),
                },
                "edge_level": {
                    "n_rows": len(per_row_hf[k]),
                    "mean": _safe_mean(per_row_hf[k]),
                    "median": _safe_median(per_row_hf[k]),
                },
            }

            out["degree"][k] = {
                "node_level": degree_stats(nodes),
                "edge_level": {
                    "n_rows": len(per_row_deg_mean[k]),
                    "mean": _safe_mean(per_row_deg_mean[k]) if degree_enabled else float("nan"),
                    "median": _safe_median(per_row_deg_mean[k]) if degree_enabled else float("nan"),
                },
            }

        # --- interpretive answers ---
        # 1) Are H-only corrects "only hubs"?
        h_only_node_rate = out["hub_fraction"]["H_only"]["node_level"]["rate"]
        # Heuristic interpretation (you can change thresholds)
        if not degree_enabled or (h_only_node_rate != h_only_node_rate):
            verdict = "unknown (degree_map not provided)"
        else:
            if h_only_node_rate >= 0.95:
                verdict = "YES: almost only hubs"
            elif h_only_node_rate >= 0.70:
                verdict = "hub-biased, but not only hubs"
            else:
                verdict = "NO: not restricted to hubs"

        out["core_questions"]["H_only_only_hubs?"] = {
            "hub_fraction(H_only)": h_only_node_rate,
            "interpretation": verdict,
        }

        # 2) Compare H-only vs preserved hub-ness (is H-only more hubby than preserved?)
        pres_rate = out["hub_fraction"]["preserved"]["node_level"]["rate"]
        if degree_enabled and pres_rate == pres_rate and h_only_node_rate == h_only_node_rate:
            out["core_questions"]["H_only_vs_preserved_hub_bias"] = {
                "hub_fraction(preserved)": pres_rate,
                "hub_fraction(H_only)": h_only_node_rate,
                "delta": float(h_only_node_rate - pres_rate),
            }
        else:
            out["core_questions"]["H_only_vs_preserved_hub_bias"] = {
                "hub_fraction(preserved)": pres_rate,
                "hub_fraction(H_only)": h_only_node_rate,
                "delta": float("nan"),
            }

        return out

    # ---- run groupings ----
    report: Dict[str, Any] = {
        "meta": {
            "n_rows": len(rows),
            "degree_enabled": degree_enabled,
            "hub_quantile": hub_quantile,
            "hub_degree_threshold": hub_degree_threshold,
            "casefold_nodes": casefold_nodes,
        },
        "groupings": {},
    }

    if include_multi_vs_single:
        buckets: Dict[str, List[Dict[str, Any]]] = {}
        for r in rows:
            g = group_multi_vs_single(r)
            buckets.setdefault(g, []).append(r)
        report["groupings"]["multi_vs_single"] = {
            "groups": {g: summarize_group(rs) for g, rs in buckets.items()},
            "n_groups": len(buckets),
        }

    if include_H_better_than_C:
        buckets2: Dict[str, List[Dict[str, Any]]] = {}
        for r in rows:
            g = group_H_better_than_C(r)
            buckets2.setdefault(g, []).append(r)
        report["groupings"]["H_better_than_C"] = {
            "groups": {g: summarize_group(rs) for g, rs in buckets2.items()},
            "n_groups": len(buckets2),
        }

    return report






def _safe_mean(xs: Sequence[float]) -> float:
    xs = [x for x in xs if x is not None and not (isinstance(x, float) and math.isnan(x))]
    return float(sum(xs) / len(xs)) if xs else float("nan")


def _safe_median(xs: Sequence[float]) -> float:
    xs = sorted([x for x in xs if x is not None and not (isinstance(x, float) and math.isnan(x))])
    if not xs:
        return float("nan")
    n = len(xs)
    mid = n // 2
    return float(xs[mid]) if (n % 2 == 1) else float(0.5 * (xs[mid - 1] + xs[mid]))


def _quantile(values: Sequence[float], q: float) -> float:
    xs = sorted(values)
    if not xs:
        return float("nan")
    if q <= 0:
        return float(xs[0])
    if q >= 1:
        return float(xs[-1])
    pos = (len(xs) - 1) * q
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return float(xs[lo])
    w = pos - lo
    return float((1 - w) * xs[lo] + w * xs[hi])


def save_json(obj: Dict[str, Any], path: str) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def load_json(path: str) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def summarize_flip_findings_from_W1(
    summary: Dict[str, Any],
    *,
    W1,  # degree vector or diagonal/degree matrix (numpy/scipy/torch supported via duck-typing)
    node_map: Mapping[Any, int],
    hub_quantile: float = 0.95,
    casefold_nodes: bool = False,
    include_multi_vs_single: bool = True,
    include_H_better_than_C: bool = True,
) -> Dict[str, Any]:
    """
    Same idea as summarize_flip_findings(), but degrees are taken from (W1, node_map).

    Parameters
    ----------
    summary : dict
        Must contain summary["per_edge"] list of rows with:
          preserved, H_corrects_nodes, C_corrects_nodes, H_Ks, C_Ks, H_f1, C_f1 (as in your pipeline).
    W1 :
        Either:
          - a 1D degree vector (len = |V|), OR
          - a 2D matrix from which degrees can be extracted.
        Supported by duck-typing:
          - numpy arrays
          - scipy sparse matrices
          - torch tensors
    node_map : dict
        node -> index mapping used by W1.
    hub_quantile : float
        e.g. 0.95 defines hubs as nodes with degree >= q_0.95(degree).
    casefold_nodes : bool
        If True, nodes in summary are casefolded before lookup in node_map.
    """

    rows = summary.get("per_edge", [])
    if not isinstance(rows, list):
        raise TypeError("summary['per_edge'] must be a list of rows.")

    # ---- node normalization for lookup ----
    if casefold_nodes:
        # build a casefolded view of node_map
        node_map_norm: Dict[str, int] = {str(k).casefold(): int(v) for k, v in node_map.items()}
        def norm_node(x: Any) -> str:
            return str(x).casefold()
    else:
        node_map_norm = {str(k): int(v) for k, v in node_map.items()}
        def norm_node(x: Any) -> str:
            return str(x)

    # ---- degree extraction from W1 (vector OR matrix) ----
    def _is_1d(obj) -> bool:
        shp = getattr(obj, "shape", None)
        return shp is not None and len(shp) == 1

    def _is_2d(obj) -> bool:
        shp = getattr(obj, "shape", None)
        return shp is not None and len(shp) == 2

    def _to_float(x) -> float:
        try:
            # torch scalar / numpy scalar / python number
            return float(x.item()) if hasattr(x, "item") else float(x)
        except Exception:
            return float("nan")

    def degree_of_index(i: int) -> float:
        # W1 is degree vector
        if _is_1d(W1):
            return _to_float(W1[i])

        # W1 is matrix: try diag first; else row-sum
        if _is_2d(W1):
            # diag path (works for numpy/torch; scipy sparse may not support direct diag indexing cheaply)
            try:
                return _to_float(W1[i, i])
            except Exception:
                pass

            # row-sum path
            try:
                row = W1[i]
                # scipy sparse: row.sum() works; numpy/torch: sum() works
                s = row.sum()
                return _to_float(s)
            except Exception:
                return float("nan")

        raise TypeError("W1 must be 1D (degree vector) or 2D (matrix).")

    # compute degrees for all indices that appear in node_map
    # (avoid assuming node_map covers 0..n-1 perfectly)
    all_deg_vals: List[float] = []
    for _, idx in node_map_norm.items():
        d = degree_of_index(int(idx))
        if d == d:  # not nan
            all_deg_vals.append(float(d))

    hub_degree_threshold = _quantile(all_deg_vals, hub_quantile) if all_deg_vals else float("nan")

    def degree_of_node(node_str: str) -> float:
        idx = node_map_norm.get(node_str, None)
        if idx is None:
            return float("nan")
        return float(degree_of_index(int(idx)))

    def is_hub(node_str: str) -> bool:
        d = degree_of_node(node_str)
        if d != d or hub_degree_threshold != hub_degree_threshold:
            return False
        return bool(d >= hub_degree_threshold)

    def hub_fraction(nodes: Sequence[str]) -> float:
        nodes = list(nodes)
        if not nodes:
            return float("nan")
        return float(sum(1 for n in nodes if is_hub(n)) / len(nodes))

    def degree_stats(nodes: Sequence[str]) -> Dict[str, Any]:
        vals = [degree_of_node(n) for n in nodes]
        vals = [v for v in vals if v == v]
        return {"n": len(nodes), "mean": _safe_mean(vals), "median": _safe_median(vals)}

    # ---- groupers ----
    def group_multi_vs_single(r: Dict[str, Any]) -> str:
        h = len(tuple(r.get("H_Ks", ())))
        c = len(tuple(r.get("C_Ks", ())))
        if h > 1 and c == 1:
            return "A_multiH_singleC"
        if h == 1 and c == 1:
            return "B_singleH_singleC"
        return "OTHER"

    def group_H_better_than_C(r: Dict[str, Any]) -> str:
        hf = float(r.get("H_f1", 0.0))
        cf = float(r.get("C_f1", 0.0))
        return "H_gt_C" if hf > cf else "H_le_C"

    # ---- per-row set construction ----
    def row_sets(r: Dict[str, Any]) -> Dict[str, List[str]]:
        preserved = [norm_node(x) for x in r.get("preserved", [])]
        Hc = [norm_node(x) for x in r.get("H_corrects_nodes", [])]
        Cc = [norm_node(x) for x in r.get("C_corrects_nodes", [])]
        sp, sH, sC = set(preserved), set(Hc), set(Cc)
        return {
            "preserved": sorted(sp),
            "H_corrects": sorted(sH),
            "C_corrects": sorted(sC),
            "preserved_union_Hcorrects": sorted(sp | sH),
            "preserved_union_Ccorrects": sorted(sp | sC),
            "H_only": sorted(sH - sC),
            "C_only": sorted(sC - sH),
            "H_and_C": sorted(sH & sC),
        }

    def summarize_group(group_rows: List[Dict[str, Any]]) -> Dict[str, Any]:
        pooled: Dict[str, List[str]] = {k: [] for k in [
            "preserved", "H_corrects", "C_corrects",
            "preserved_union_Hcorrects", "preserved_union_Ccorrects",
            "H_only", "C_only", "H_and_C"
        ]}
        per_row_hf: Dict[str, List[float]] = {k: [] for k in pooled}
        per_row_deg_mean: Dict[str, List[float]] = {k: [] for k in pooled}

        for r in group_rows:
            ss = row_sets(r)
            for k in pooled:
                nodes = ss[k]
                pooled[k].extend(nodes)
                per_row_hf[k].append(hub_fraction(nodes))
                per_row_deg_mean[k].append(float(degree_stats(nodes)["mean"]))

        out: Dict[str, Any] = {"n_rows": len(group_rows), "degree": {}, "hubs": {}, "core_questions": {}}

        for k, nodes in pooled.items():
            out["degree"][k] = {
                "node_level": degree_stats(nodes),
                "edge_level": {
                    "n_rows": len(per_row_deg_mean[k]),
                    "mean": _safe_mean(per_row_deg_mean[k]),
                    "median": _safe_median(per_row_deg_mean[k]),
                },
            }
            out["hubs"][k] = {
                "node_level": {"n": len(nodes), "rate": hub_fraction(nodes)},
                "edge_level": {
                    "n_rows": len(per_row_hf[k]),
                    "mean": _safe_mean(per_row_hf[k]),
                    "median": _safe_median(per_row_hf[k]),
                },
            }

        # --- YOUR central question: are Hyperwalk-only corrects ONLY hubs? ---
        h_only_rate = out["hubs"]["H_only"]["node_level"]["rate"]
        pres_rate = out["hubs"]["preserved"]["node_level"]["rate"]

        if h_only_rate != h_only_rate:  # nan
            verdict = "unknown"
        else:
            if h_only_rate >= 0.95:
                verdict = "YES: almost only hubs"
            elif h_only_rate >= 0.70:
                verdict = "hub-biased, but not only hubs"
            else:
                verdict = "NO: not restricted to hubs"

        out["core_questions"]["H_only_only_hubs?"] = {
            "hub_fraction(H_only)": h_only_rate,
            "interpretation": verdict,
        }
        out["core_questions"]["H_only_vs_preserved_hub_bias"] = {
            "hub_fraction(preserved)": pres_rate,
            "hub_fraction(H_only)": h_only_rate,
            "delta": float(h_only_rate - pres_rate) if (pres_rate == pres_rate and h_only_rate == h_only_rate) else float("nan"),
        }

        return out

    report: Dict[str, Any] = {
        "meta": {
            "n_rows": len(rows),
            "hub_quantile": hub_quantile,
            "hub_degree_threshold": hub_degree_threshold,
            "casefold_nodes": casefold_nodes,
        },
        "groupings": {},
    }

    if include_multi_vs_single:
        buckets: Dict[str, List[Dict[str, Any]]] = {}
        for r in rows:
            g = group_multi_vs_single(r)
            buckets.setdefault(g, []).append(r)
        report["groupings"]["multi_vs_single"] = {
            "groups": {g: summarize_group(rs) for g, rs in buckets.items()},
            "n_groups": len(buckets),
        }

    if include_H_better_than_C:
        buckets2: Dict[str, List[Dict[str, Any]]] = {}
        for r in rows:
            g = group_H_better_than_C(r)
            buckets2.setdefault(g, []).append(r)
        report["groupings"]["H_better_than_C"] = {
            "groups": {g: summarize_group(rs) for g, rs in buckets2.items()},
            "n_groups": len(buckets2),
        }

    return report




import json
import math
from collections import defaultdict, Counter
from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple, Union, Set

import numpy as np


def compute_group_report_from_summary(
    summary: Dict[str, Any],
    *,
    grouping: str = "multi_vs_single",   # {"multi_vs_single","H_better_than_C"}
    # --- degree / hubs (optional) ---
    W1: Optional[Any] = None,
    node_map: Optional[Mapping[Any, int]] = None,
    hub_quantile: float = 0.95,
    casefold_nodes: bool = False,
    # --- set-diff knobs ---
    core_frac: float = 0.60,
    topk_node_diffs: int = 25,
    # --- overlap with observed edges (optional) ---
    Eo: Optional[Iterable[Iterable[Any]]] = None,
    min_intersection: int = 2,
    # --- paired-within-edge mode (within one summary) ---
    paired_within_edge: bool = True,
) -> Dict[str, Any]:
    """
    Analyze ONE loaded summary dict and compare groups A vs B.

    If `paired_within_edge=True`, we additionally compute *within-edge* deltas
    for edges that have >=1 A-row and >=1 B-row *inside this same summary*.
    This matches your current data layout where each em_nodes can appear many times
    (different preserved combos).

    Returns a JSON-serializable report.
    """

    # ---------------- helpers ----------------

    def _norm_node(x: Any) -> Any:
        if casefold_nodes and isinstance(x, str):
            return x.casefold()
        return x

    def _as_set(xs: Any) -> Set[Any]:
        if xs is None:
            return set()
        if isinstance(xs, (set, frozenset)):
            return set(_norm_node(x) for x in xs)
        if isinstance(xs, (list, tuple)):
            return set(_norm_node(x) for x in xs)
        return set()

    def _edge_id(r: Dict[str, Any]) -> Tuple[Any, ...]:
        return tuple(sorted((_norm_node(x) for x in r.get("em_nodes", ())), key=str))

    def _label_row(r: Dict[str, Any]) -> str:
        if grouping == "multi_vs_single":
            H_Ks = tuple(r.get("H_Ks", ()))
            C_Ks = tuple(r.get("C_Ks", ()))
            h_sz, c_sz = len(H_Ks), len(C_Ks)
            if (h_sz > 1) and (c_sz == 1):
                return "A"
            if (h_sz == 1) and (c_sz == 1):
                return "B"
            return "OTHER"
        elif grouping == "H_better_than_C":
            H_f1 = float(r.get("H_f1", 0.0))
            C_f1 = float(r.get("C_f1", 0.0))
            return "A" if (H_f1 > C_f1) else "B"
        else:
            raise ValueError(f"Unknown grouping={grouping!r}")

    # --- degree / hubs (optional) ---
    deg = None
    hub_threshold = None

    def _compute_degrees(W):
        s = W.sum(axis=1)
        if hasattr(s, "A1"):  # scipy sparse
            return np.asarray(s.A1, dtype=float)
        return np.asarray(s).reshape(-1).astype(float)

    if (W1 is not None) and (node_map is not None):
        deg = _compute_degrees(W1)
        hub_threshold = float(np.quantile(deg, hub_quantile))

    def _deg_of_node(n: Any) -> Optional[float]:
        if deg is None or node_map is None:
            return None
        j = node_map.get(n, None)
        if j is None:
            return None
        return float(deg[j])

    def _mean_degree(nodes: Set[Any]) -> Optional[float]:
        if deg is None:
            return None
        vals = []
        for n in nodes:
            d = _deg_of_node(n)
            if d is not None:
                vals.append(d)
        return float(np.mean(vals)) if vals else None

    def _hub_fraction(nodes: Set[Any]) -> Optional[float]:
        if hub_threshold is None:
            return None
        flags = []
        for n in nodes:
            d = _deg_of_node(n)
            if d is not None:
                flags.append(1.0 if d >= hub_threshold else 0.0)
        return float(np.mean(flags)) if flags else None

    # --- Eo overlap (optional) ---
    Eo_sets = None
    if Eo is not None:
        Eo_sets = [set(_norm_node(x) for x in e) for e in Eo]

    def _max_eo_overlap(target: Set[Any]) -> Optional[Dict[str, Any]]:
        if Eo_sets is None:
            return None
        if not target:
            return {"max_intersection": 0, "max_jaccard": 0.0, "hit_ge_min": False}

        best_i = 0
        best_j = 0.0
        for eo in Eo_sets:
            inter = len(target & eo)
            best_i = max(best_i, inter)
            union = len(target | eo)
            jacc = (inter / union) if union > 0 else 0.0
            best_j = max(best_j, jacc)

        return {
            "max_intersection": int(best_i),
            "max_jaccard": float(best_j),
            "hit_ge_min": bool(best_i >= min_intersection),
        }

    # --- set frequency utilities ---
    def _freq_counter(list_of_sets: List[Set[Any]]) -> Counter:
        c = Counter()
        for s in list_of_sets:
            for x in s:
                c[x] += 1
        return c

    def _core_nodes(list_of_sets: List[Set[Any]], frac: float) -> Set[Any]:
        if not list_of_sets:
            return set()
        c = _freq_counter(list_of_sets)
        n = len(list_of_sets)
        thr = math.ceil(frac * n)
        return {x for x, k in c.items() if k >= thr}

    def _top_diff_nodes(cA: Counter, nA: int, cB: Counter, nB: int, k: int) -> List[Tuple[Any, float]]:
        keys = set(cA.keys()) | set(cB.keys())
        out = []
        for x in keys:
            fA = (cA.get(x, 0) / nA) if nA > 0 else 0.0
            fB = (cB.get(x, 0) / nB) if nB > 0 else 0.0
            out.append((x, fA - fB))
        out.sort(key=lambda t: t[1], reverse=True)
        return out[:k]

    def _row_sets(rr: Dict[str, Any]) -> Dict[str, Set[Any]]:
        preserved = _as_set(rr.get("preserved"))
        Hc = _as_set(rr.get("H_corrects_nodes"))
        Cc = _as_set(rr.get("C_corrects_nodes"))
        return {
            "preserved": preserved,
            "H_corrects": Hc,
            "C_corrects": Cc,
            "H_only": (Hc - Cc),
            "C_only": (Cc - Hc),
            "union_H": (preserved | Hc),
            "union_C": (preserved | Cc),
        }

    def _safe_mean(vals: List[float]) -> float:
        return float(np.mean(vals)) if vals else float("nan")

    # ---------------- main pass ----------------

    rows = summary.get("per_edge", [])
    norm_rows: List[Dict[str, Any]] = []
    for r in rows:
        rr = dict(r)
        rr["_group"] = _label_row(rr)

        rr["em_nodes"] = tuple(sorted((_norm_node(x) for x in rr.get("em_nodes", ())), key=str))
        rr["preserved"] = list(sorted((_norm_node(x) for x in rr.get("preserved", ())), key=str))
        rr["missing"] = list(sorted((_norm_node(x) for x in rr.get("missing", ())), key=str))
        rr["H_corrects_nodes"] = list(sorted((_norm_node(x) for x in rr.get("H_corrects_nodes", ())), key=str))
        rr["C_corrects_nodes"] = list(sorted((_norm_node(x) for x in rr.get("C_corrects_nodes", ())), key=str))

        norm_rows.append(rr)

    A_rows = [r for r in norm_rows if r["_group"] == "A"]
    B_rows = [r for r in norm_rows if r["_group"] == "B"]
    O_rows = [r for r in norm_rows if r["_group"] == "OTHER"]

    # group-level set stats (A vs B)
    A_sets = [_row_sets(r) for r in A_rows]
    B_sets = [_row_sets(r) for r in B_rows]

    A_pres = [s["preserved"] for s in A_sets]
    B_pres = [s["preserved"] for s in B_sets]
    A_Honly = [s["H_only"] for s in A_sets]
    B_Honly = [s["H_only"] for s in B_sets]
    A_unionH = [s["union_H"] for s in A_sets]
    B_unionH = [s["union_H"] for s in B_sets]

    cA_pres = _freq_counter(A_pres); cB_pres = _freq_counter(B_pres)
    cA_Honly = _freq_counter(A_Honly); cB_Honly = _freq_counter(B_Honly)
    cA_unionH = _freq_counter(A_unionH); cB_unionH = _freq_counter(B_unionH)

    group_summary = {
        "counts": {"A": len(A_rows), "B": len(B_rows), "OTHER": len(O_rows), "total": len(norm_rows)},
        "core_sets": {
            "A_preserved_core": sorted(_core_nodes(A_pres, core_frac), key=str),
            "B_preserved_core": sorted(_core_nodes(B_pres, core_frac), key=str),
            "A_Honly_core": sorted(_core_nodes(A_Honly, core_frac), key=str),
            "B_Honly_core": sorted(_core_nodes(B_Honly, core_frac), key=str),
            "A_unionH_core": sorted(_core_nodes(A_unionH, core_frac), key=str),
            "B_unionH_core": sorted(_core_nodes(B_unionH, core_frac), key=str),
        },
        "top_node_diffs_A_minus_B": {
            "preserved": [(str(x), float(d)) for x, d in _top_diff_nodes(cA_pres, len(A_pres), cB_pres, len(B_pres), topk_node_diffs)],
            "H_only": [(str(x), float(d)) for x, d in _top_diff_nodes(cA_Honly, len(A_Honly), cB_Honly, len(B_Honly), topk_node_diffs)],
            "union_H": [(str(x), float(d)) for x, d in _top_diff_nodes(cA_unionH, len(A_unionH), cB_unionH, len(B_unionH), topk_node_diffs)],
        },
    }

    # degree/hub summaries for core sets
    if deg is not None:
        cs = group_summary["core_sets"]
        group_summary["degree"] = {
            "hub_threshold": hub_threshold,
            "hub_quantile": hub_quantile,
            "A_preserved_core_mean_degree": _mean_degree(set(cs["A_preserved_core"])),
            "B_preserved_core_mean_degree": _mean_degree(set(cs["B_preserved_core"])),
            "A_Honly_core_mean_degree": _mean_degree(set(cs["A_Honly_core"])),
            "B_Honly_core_mean_degree": _mean_degree(set(cs["B_Honly_core"])),
            "A_unionH_core_mean_degree": _mean_degree(set(cs["A_unionH_core"])),
            "B_unionH_core_mean_degree": _mean_degree(set(cs["B_unionH_core"])),
        }
        group_summary["hubs"] = {
            "A_preserved_core_hub_fraction": _hub_fraction(set(cs["A_preserved_core"])),
            "B_preserved_core_hub_fraction": _hub_fraction(set(cs["B_preserved_core"])),
            "A_Honly_core_hub_fraction": _hub_fraction(set(cs["A_Honly_core"])),
            "B_Honly_core_hub_fraction": _hub_fraction(set(cs["B_Honly_core"])),
            "A_unionH_core_hub_fraction": _hub_fraction(set(cs["A_unionH_core"])),
            "B_unionH_core_hub_fraction": _hub_fraction(set(cs["B_unionH_core"])),
        }

    # Eo overlap summaries for core union_H
    if Eo_sets is not None:
        cs = group_summary["core_sets"]
        group_summary["Eo_overlap"] = {
            "A_unionH_core": _max_eo_overlap(set(cs["A_unionH_core"])),
            "B_unionH_core": _max_eo_overlap(set(cs["B_unionH_core"])),
        }

    # ---------------- paired-within-edge flips (within summary) ----------------
    per_edge_paired: List[Dict[str, Any]] = []
    if paired_within_edge:
        by_edge: Dict[Tuple[Any, ...], List[Dict[str, Any]]] = defaultdict(list)
        for r in norm_rows:
            by_edge[_edge_id(r)].append(r)

        for eid, rs in by_edge.items():
            As = [r for r in rs if r["_group"] == "A"]
            Bs = [r for r in rs if r["_group"] == "B"]
            if not As or not Bs:
                continue

            # compare cores within this edge
            A_sets_e = [_row_sets(r) for r in As]
            B_sets_e = [_row_sets(r) for r in Bs]

            A_unionH_e = [s["union_H"] for s in A_sets_e]
            B_unionH_e = [s["union_H"] for s in B_sets_e]
            A_pres_e = [s["preserved"] for s in A_sets_e]
            B_pres_e = [s["preserved"] for s in B_sets_e]
            A_Honly_e = [s["H_only"] for s in A_sets_e]
            B_Honly_e = [s["H_only"] for s in B_sets_e]

            # core sets per edge+group
            A_unionH_core = _core_nodes(A_unionH_e, core_frac)
            B_unionH_core = _core_nodes(B_unionH_e, core_frac)
            A_pres_core = _core_nodes(A_pres_e, core_frac)
            B_pres_core = _core_nodes(B_pres_e, core_frac)
            A_Honly_core = _core_nodes(A_Honly_e, core_frac)
            B_Honly_core = _core_nodes(B_Honly_e, core_frac)

            # node diffs (A-B) within this edge
            cA = _freq_counter(A_unionH_e); cB = _freq_counter(B_unionH_e)
            top_unionH = _top_diff_nodes(cA, len(A_unionH_e), cB, len(B_unionH_e), topk_node_diffs)

            per_edge_paired.append({
                "edge_id": eid,
                "nA_rows": len(As),
                "nB_rows": len(Bs),
                "core_sets": {
                    "A_preserved_core": sorted(A_pres_core, key=str),
                    "B_preserved_core": sorted(B_pres_core, key=str),
                    "A_Honly_core": sorted(A_Honly_core, key=str),
                    "B_Honly_core": sorted(B_Honly_core, key=str),
                    "A_unionH_core": sorted(A_unionH_core, key=str),
                    "B_unionH_core": sorted(B_unionH_core, key=str),
                },
                "top_unionH_nodes_A_minus_B": [(str(x), float(d)) for x, d in top_unionH],
            })

            if deg is not None:
                per_edge_paired[-1]["hubs"] = {
                    "A_unionH_core_hub_fraction": _hub_fraction(A_unionH_core),
                    "B_unionH_core_hub_fraction": _hub_fraction(B_unionH_core),
                    "A_Honly_core_hub_fraction": _hub_fraction(A_Honly_core),
                    "B_Honly_core_hub_fraction": _hub_fraction(B_Honly_core),
                }
                per_edge_paired[-1]["degree"] = {
                    "A_unionH_core_mean_degree": _mean_degree(A_unionH_core),
                    "B_unionH_core_mean_degree": _mean_degree(B_unionH_core),
                }

            if Eo_sets is not None:
                per_edge_paired[-1]["Eo_overlap"] = {
                    "A_unionH_core": _max_eo_overlap(A_unionH_core),
                    "B_unionH_core": _max_eo_overlap(B_unionH_core),
                }

    report = {
        "meta": {
            "grouping": grouping,
            "casefold_nodes": casefold_nodes,
            "core_frac": core_frac,
            "topk_node_diffs": topk_node_diffs,
            "degree_enabled": (deg is not None),
            "Eo_overlap_enabled": (Eo_sets is not None),
            "min_intersection": min_intersection,
            "hub_quantile": hub_quantile,
            "hub_threshold": hub_threshold,
            "paired_within_edge": paired_within_edge,
        },
        "group_summary_A_vs_B": group_summary,
        "paired_within_edge_examples": per_edge_paired,  # edges that have A & B rows within this same summary
    }
    return report






from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple, Union
import json
import math
import numpy as np

# sklearn is usually available; if not, tell me and I’ll provide a pure-numpy fallback.
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score


# ---------------------------
# I/O helpers
# ---------------------------

def load_summary_json(path: str) -> Dict[str, Any]:
    """Load a summary dict saved by json.dump (your summarize_best_K_combo_over_edges output)."""
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def save_summary_json(summary: Dict[str, Any], path: str, *, indent: int = 2) -> None:
    """Save a summary dict to disk."""
    with open(path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=indent, ensure_ascii=False)


# ---------------------------
# Degree + hub utilities
# ---------------------------

def degree_from_W1(W1: Any) -> np.ndarray:
    """
    Derive node degrees from a "degree matrix" W1.
    Assumes W1 is (n,n) with nonnegative weights; degree = row-sum.
    Works for numpy arrays and scipy sparse matrices.
    """
    if hasattr(W1, "sum"):
        deg = W1.sum(axis=1)
        # scipy sparse returns matrix; numpy returns ndarray
        deg = np.asarray(deg).reshape(-1)
        return deg.astype(float)
    raise TypeError("W1 must support .sum(axis=1).")


def hub_threshold_from_degrees(deg: np.ndarray, hub_quantile: float = 0.95) -> float:
    """Hub threshold = quantile of degrees (e.g., 0.95)."""
    if deg.size == 0:
        return float("nan")
    return float(np.quantile(deg, hub_quantile))


def node_degree(node: Any, deg: np.ndarray, node_map: Mapping[Any, int], *, casefold: bool = False) -> float:
    """Return degree of node, or nan if missing from node_map."""
    if casefold and isinstance(node, str):
        node = node.casefold()
    idx = node_map.get(node, None)
    if idx is None:
        return float("nan")
    if idx < 0 or idx >= len(deg):
        return float("nan")
    return float(deg[idx])


def hub_fraction(nodes: Iterable[Any], deg: np.ndarray, node_map: Mapping[Any, int],
                 hub_thr: float, *, casefold: bool = False) -> float:
    """
    Fraction of nodes in `nodes` whose degree >= hub_thr.
    Ignores nodes missing from node_map in denominator? -> NO: we count them in denom as well by default?
    Here: denominator counts only nodes that have a valid degree to avoid bias from missing mapping.
    """
    xs = list(nodes)
    if not xs:
        return float("nan")
    vals = []
    for u in xs:
        d = node_degree(u, deg, node_map, casefold=casefold)
        if not math.isnan(d):
            vals.append(d)
    if not vals:
        return float("nan")
    vals = np.asarray(vals, float)
    return float(np.mean(vals >= hub_thr))


def degree_stats(nodes: Iterable[Any], deg: np.ndarray, node_map: Mapping[Any, int], *, casefold: bool = False) -> Dict[str, float]:
    """Basic degree statistics for a node set: mean/median/std/q90; returns nan if no mapped nodes."""
    vals = []
    for u in nodes:
        d = node_degree(u, deg, node_map, casefold=casefold)
        if not math.isnan(d):
            vals.append(d)
    if not vals:
        return {"mean": float("nan"), "median": float("nan"), "std": float("nan"), "q90": float("nan")}
    arr = np.asarray(vals, float)
    return {
        "mean": float(np.mean(arr)),
        "median": float(np.median(arr)),
        "std": float(np.std(arr)),
        "q90": float(np.quantile(arr, 0.90)),
    }


# ---------------------------
# Eo overlap utilities (fast via inverted index)
# ---------------------------

@dataclass
class EoIndex:
    eo_sets: List[frozenset]
    node_to_edges: Dict[Any, List[int]]  # node -> list of indices into eo_sets


def build_Eo_index(Eo: Iterable[Iterable[Any]], *, casefold: bool = False) -> EoIndex:
    eo_sets: List[frozenset] = []
    node_to_edges: Dict[Any, List[int]] = {}

    for i, e in enumerate(Eo):
        if casefold:
            s = frozenset((x.casefold() if isinstance(x, str) else x) for x in e)
        else:
            s = frozenset(e)
        eo_sets.append(s)
        for u in s:
            node_to_edges.setdefault(u, []).append(i)

    return EoIndex(eo_sets=eo_sets, node_to_edges=node_to_edges)


def max_overlap_against_Eo(S: Iterable[Any], eo_index: EoIndex, *,
                           min_intersection: int = 2,
                           casefold: bool = False) -> Dict[str, float]:
    """
    For a query set S, compute:
      - max_intersection with any Eo edge
      - max_jaccard with any Eo edge
    We only consider Eo edges that share at least one node with S (via inverted index).
    """
    if casefold:
        Sset = set((x.casefold() if isinstance(x, str) else x) for x in S)
    else:
        Sset = set(S)

    if not Sset:
        return {"max_intersection": 0.0, "max_jaccard": 0.0, "has_ge_min": 0.0}

    cand_ids = set()
    for u in Sset:
        lst = eo_index.node_to_edges.get(u, None)
        if lst:
            cand_ids.update(lst)

    # If no candidates share nodes, overlap is 0
    if not cand_ids:
        return {"max_intersection": 0.0, "max_jaccard": 0.0, "has_ge_min": 0.0}

    best_int = 0
    best_jac = 0.0
    for idx in cand_ids:
        E = eo_index.eo_sets[idx]
        inter = len(Sset.intersection(E))
        if inter > best_int:
            best_int = inter
        # Jaccard only meaningful if inter>0 anyway
        uni = len(Sset) + len(E) - inter
        jac = (inter / uni) if uni > 0 else 0.0
        if jac > best_jac:
            best_jac = jac

    return {
        "max_intersection": float(best_int),
        "max_jaccard": float(best_jac),
        "has_ge_min": float(best_int >= min_intersection),
    }


# ---------------------------
# Group labeling
# ---------------------------

def label_row_A_B(row: Dict[str, Any], grouping: str) -> Optional[int]:
    """
    Return y in {0,1} or None if row is not in A/B for the chosen grouping.

    grouping="multi_vs_single":
        A: len(H_Ks)>1 and len(C_Ks)==1
        B: len(H_Ks)==1 and len(C_Ks)==1
        OTHER: ignored (None)
    grouping="H_better_C":
        A: H_f1 > C_f1  (or >=? we use strict > like your earlier report H_gt_C)
        B: H_f1 <= C_f1
    """
    grouping = grouping.strip()

    if grouping == "multi_vs_single":
        H_Ks = tuple(row.get("H_Ks", ()))
        C_Ks = tuple(row.get("C_Ks", ()))
        h_sz, c_sz = len(H_Ks), len(C_Ks)
        if (h_sz > 1) and (c_sz == 1):
            return 1  # A
        if (h_sz == 1) and (c_sz == 1):
            return 0  # B
        return None

    if grouping == "H_better_C":
        H_f1 = float(row.get("H_f1", 0.0))
        C_f1 = float(row.get("C_f1", 0.0))
        return 1 if (H_f1 > C_f1) else 0

    raise ValueError(f"Unknown grouping={grouping!r}. Use 'multi_vs_single' or 'H_better_C'.")


# ---------------------------
# Feature extraction per row
# ---------------------------

def _as_set(row: Dict[str, Any], key: str, *, casefold: bool = False) -> set:
    xs = row.get(key, [])
    if xs is None:
        xs = []
    if casefold:
        return set((x.casefold() if isinstance(x, str) else x) for x in xs)
    return set(xs)


def build_feature_row(
    row: Dict[str, Any],
    *,
    deg: np.ndarray,
    node_map: Mapping[Any, int],
    hub_thr: float,
    eo_index: Optional[EoIndex],
    min_intersection: int = 2,
    casefold: bool = False,
) -> Dict[str, float]:
    """
    Build a numeric feature dict for one row in summary['per_edge'].
    Uses only: preserved, H_corrects_nodes, C_corrects_nodes + optional Eo overlap.
    """
    preserved = _as_set(row, "preserved", casefold=casefold)
    Hc = _as_set(row, "H_corrects_nodes", casefold=casefold)
    Cc = _as_set(row, "C_corrects_nodes", casefold=casefold)

    union_H = preserved.union(Hc)
    union_C = preserved.union(Cc)

    H_only = Hc.difference(Cc)
    C_only = Cc.difference(Hc)
    symdiff = Hc.symmetric_difference(Cc)

    feats: Dict[str, float] = {}

    # sizes
    feats["sz_preserved"] = float(len(preserved))
    feats["sz_Hc"] = float(len(Hc))
    feats["sz_Cc"] = float(len(Cc))
    feats["sz_union_H"] = float(len(union_H))
    feats["sz_union_C"] = float(len(union_C))
    feats["sz_H_only"] = float(len(H_only))
    feats["sz_C_only"] = float(len(C_only))
    feats["sz_symdiff"] = float(len(symdiff))

    # hub fractions
    feats["hubfrac_preserved"] = hub_fraction(preserved, deg, node_map, hub_thr, casefold=casefold)
    feats["hubfrac_Hc"] = hub_fraction(Hc, deg, node_map, hub_thr, casefold=casefold)
    feats["hubfrac_Cc"] = hub_fraction(Cc, deg, node_map, hub_thr, casefold=casefold)
    feats["hubfrac_union_H"] = hub_fraction(union_H, deg, node_map, hub_thr, casefold=casefold)
    feats["hubfrac_union_C"] = hub_fraction(union_C, deg, node_map, hub_thr, casefold=casefold)
    feats["hubfrac_H_only"] = hub_fraction(H_only, deg, node_map, hub_thr, casefold=casefold)
    feats["hubfrac_C_only"] = hub_fraction(C_only, deg, node_map, hub_thr, casefold=casefold)

    # degree dispersion (often more informative than mean)
    ds_p = degree_stats(preserved, deg, node_map, casefold=casefold)
    ds_uH = degree_stats(union_H, deg, node_map, casefold=casefold)
    ds_uC = degree_stats(union_C, deg, node_map, casefold=casefold)
    feats["degstd_preserved"] = ds_p["std"]
    feats["degstd_union_H"] = ds_uH["std"]
    feats["degstd_union_C"] = ds_uC["std"]
    feats["degq90_union_H"] = ds_uH["q90"]
    feats["degq90_union_C"] = ds_uC["q90"]

    # model outcome context (allowed: summary already contains them; no node identities)
    feats["delta_f1"] = float(row.get("H_f1", 0.0)) - float(row.get("C_f1", 0.0))
    feats["delta_hits"] = float(row.get("H_hits", 0.0)) - float(row.get("C_hits", 0.0))
    feats["delta_rec"] = float(row.get("H_rec", 0.0)) - float(row.get("C_rec", 0.0))
    feats["delta_prec"] = float(row.get("H_prec", 0.0)) - float(row.get("C_prec", 0.0))

    # Eo overlap features
    if eo_index is not None:
        o_uH = max_overlap_against_Eo(union_H, eo_index, min_intersection=min_intersection, casefold=False)
        o_uC = max_overlap_against_Eo(union_C, eo_index, min_intersection=min_intersection, casefold=False)
        o_Hc = max_overlap_against_Eo(Hc, eo_index, min_intersection=min_intersection, casefold=False)
        o_Cc = max_overlap_against_Eo(Cc, eo_index, min_intersection=min_intersection, casefold=False)

        feats["Eo_maxint_union_H"] = o_uH["max_intersection"]
        feats["Eo_maxjac_union_H"] = o_uH["max_jaccard"]
        feats["Eo_hasmin_union_H"] = o_uH["has_ge_min"]

        feats["Eo_maxint_union_C"] = o_uC["max_intersection"]
        feats["Eo_maxjac_union_C"] = o_uC["max_jaccard"]
        feats["Eo_hasmin_union_C"] = o_uC["has_ge_min"]

        feats["Eo_maxint_Hc"] = o_Hc["max_intersection"]
        feats["Eo_maxjac_Hc"] = o_Hc["max_jaccard"]
        feats["Eo_maxint_Cc"] = o_Cc["max_intersection"]
        feats["Eo_maxjac_Cc"] = o_Cc["max_jaccard"]

        # asymmetries can help
        feats["Eo_delta_maxjac_union"] = feats["Eo_maxjac_union_H"] - feats["Eo_maxjac_union_C"]
        feats["Eo_delta_maxint_union"] = feats["Eo_maxint_union_H"] - feats["Eo_maxint_union_C"]

    return feats


# ---------------------------
# Dataset build + within-edge demeaning
# ---------------------------

def build_dataset_from_summary(
    summary: Dict[str, Any],
    *,
    Eo: Optional[Iterable[Iterable[Any]]] = None,
    W1: Any,
    node_map: Mapping[Any, int],
    grouping: str = "multi_vs_single",
    hub_quantile: float = 0.95,
    min_intersection: int = 2,
    casefold_nodes: bool = False,
    drop_na_features: bool = True,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, List[str], Dict[str, Any]]:
    """
    Returns:
      X: (n,d) feature matrix (within-edge demeaned)
      y: (n,) labels (A=1, B=0)
      edge_ids: (n,) integer id for edge group
      feat_names: list of d names
      meta: dict with thresholds, counts, etc.
    """
    rows = summary.get("per_edge", [])
    if not isinstance(rows, list):
        raise TypeError("summary['per_edge'] must be a list of dict rows.")

    deg = degree_from_W1(W1)
    hub_thr = hub_threshold_from_degrees(deg, hub_quantile)

    eo_index = build_Eo_index(Eo, casefold=casefold_nodes) if (Eo is not None) else None

    # Collect raw feature dicts
    feats_list: List[Dict[str, float]] = []
    ys: List[int] = []
    edge_key_list: List[Tuple[Any, ...]] = []

    for r in rows:
        y = label_row_A_B(r, grouping=grouping)
        if y is None:
            continue

        # stable edge identifier (same edge across preserved subsets)
        em_nodes = r.get("em_nodes", None)
        if em_nodes is None:
            # fallback: key field sometimes contains full ("em", ... "pres", ...)
            em_nodes = r.get("edge", None)
        if em_nodes is None:
            continue

        # normalize edge key to a tuple for grouping
        if isinstance(em_nodes, (list, tuple)):
            edge_key = tuple(em_nodes)
        else:
            edge_key = (em_nodes,)

        fr = build_feature_row(
            r,
            deg=deg,
            node_map=node_map,
            hub_thr=hub_thr,
            eo_index=eo_index,
            min_intersection=min_intersection,
            casefold=casefold_nodes,
        )

        feats_list.append(fr)
        ys.append(int(y))
        edge_key_list.append(edge_key)

    if not feats_list:
        raise ValueError("No rows matched the grouping; dataset is empty.")

    # align feature names
    feat_names = sorted(feats_list[0].keys())
    X_raw = np.array([[fd.get(k, float("nan")) for k in feat_names] for fd in feats_list], dtype=float)
    y = np.array(ys, dtype=int)

    # map edge keys -> integer edge id
    edge_key_to_id: Dict[Tuple[Any, ...], int] = {}
    edge_ids = np.empty(len(edge_key_list), dtype=int)
    for i, ek in enumerate(edge_key_list):
        if ek not in edge_key_to_id:
            edge_key_to_id[ek] = len(edge_key_to_id)
        edge_ids[i] = edge_key_to_id[ek]

    # Optional: drop rows with NaNs (or keep and impute later)
    if drop_na_features:
        mask = np.isfinite(X_raw).all(axis=1)
        X_raw = X_raw[mask]
        y = y[mask]
        edge_ids = edge_ids[mask]

    # Within-edge demeaning to remove edge fixed effects (prevents “edge identity” confounding)
    X = X_raw.copy()
    for eid in np.unique(edge_ids):
        idx = np.where(edge_ids == eid)[0]
        if len(idx) <= 1:
            continue
        mu = np.mean(X[idx, :], axis=0)
        X[idx, :] = X[idx, :] - mu

    meta = {
        "n_rows_used": int(X.shape[0]),
        "n_features": int(X.shape[1]),
        "n_edges": int(len(np.unique(edge_ids))),
        "grouping": grouping,
        "hub_quantile": hub_quantile,
        "hub_degree_threshold": hub_thr,
        "Eo_enabled": (Eo is not None),
        "min_intersection": min_intersection,
        "casefold_nodes": casefold_nodes,
        "dropped_na_rows": bool(drop_na_features),
    }
    return X, y, edge_ids, feat_names, meta


# ---------------------------
# Classifier training / evaluation
# ---------------------------

def train_within_edge_cv(
    X: np.ndarray,
    y: np.ndarray,
    *,
    n_splits: int = 5,
    seed: int = 0,
    C: float = 1.0,
    max_iter: int = 2000,
) -> Dict[str, Any]:
    """
    Train a global classifier on within-edge demeaned features.
    We do standard stratified CV over rows (edge confounding already removed by demeaning).

    Returns AUC distribution + mean/std.
    """
    if X.shape[0] < 10:
        raise ValueError("Not enough rows to train a classifier.")

    # Guard: need both classes
    if len(np.unique(y)) < 2:
        raise ValueError("Only one class present in y; cannot train classifier.")

    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)

    model = Pipeline([
        ("scaler", StandardScaler(with_mean=True, with_std=True)),
        ("clf", LogisticRegression(
            C=C,
            penalty="l2",
            solver="liblinear",
            max_iter=max_iter,
            class_weight="balanced",
            random_state=seed,
        ))
    ])

    aucs: List[float] = []
    for tr, te in cv.split(X, y):
        model.fit(X[tr], y[tr])
        proba = model.predict_proba(X[te])[:, 1]
        aucs.append(float(roc_auc_score(y[te], proba)))

    return {
        "n_splits": n_splits,
        "AUCs": aucs,
        "AUC_mean": float(np.mean(aucs)),
        "AUC_std": float(np.std(aucs)),
    }


def fit_full_model(
    X: np.ndarray,
    y: np.ndarray,
    *,
    seed: int = 0,
    C: float = 1.0,
    max_iter: int = 2000,
) -> Pipeline:
    """Fit a final model on all rows (for coefficients / feature importance)."""
    model = Pipeline([
        ("scaler", StandardScaler(with_mean=True, with_std=True)),
        ("clf", LogisticRegression(
            C=C,
            penalty="l2",
            solver="liblinear",
            max_iter=max_iter,
            class_weight="balanced",
            random_state=seed,
        ))
    ])
    model.fit(X, y)
    return model


def summarize_coefficients(model: Pipeline, feat_names: List[str], top_k: int = 15) -> Dict[str, Any]:
    """
    Return top positive/negative coefficients (log-odds).
    Useful to see which metrics drive A vs B.
    """
    clf = model.named_steps["clf"]
    coef = clf.coef_.reshape(-1)  # (d,)
    order = np.argsort(coef)

    neg = [(feat_names[i], float(coef[i])) for i in order[:top_k]]
    pos = [(feat_names[i], float(coef[i])) for i in order[-top_k:][::-1]]
    return {"top_negative": neg, "top_positive": pos}


# ---------------------------
# One-stop “run everything” function
# ---------------------------

def run_AB_aggregator_classifier(
    summary: Dict[str, Any],
    *,
    Eo: Optional[Iterable[Iterable[Any]]] = None,
    W1: Any,
    node_map: Mapping[Any, int],
    grouping: str = "multi_vs_single",
    hub_quantile: float = 0.95,
    min_intersection: int = 2,
    casefold_nodes: bool = False,
    n_splits: int = 5,
    seed: int = 0,
    C: float = 1.0,
) -> Dict[str, Any]:
    """
    End-to-end:
      - build features from summary/Eo/deg
      - within-edge demean
      - CV AUC
      - fit full model + coefficient summary
    """
    X, y, edge_ids, feat_names, meta = build_dataset_from_summary(
        summary,
        Eo=Eo,
        W1=W1,
        node_map=node_map,
        grouping=grouping,
        hub_quantile=hub_quantile,
        min_intersection=min_intersection,
        casefold_nodes=casefold_nodes,
        drop_na_features=True,
    )

    cv_report = train_within_edge_cv(X, y, n_splits=n_splits, seed=seed, C=C)
    model = fit_full_model(X, y, seed=seed, C=C)
    coef_report = summarize_coefficients(model, feat_names, top_k=12)

    # quick class balance
    pA = float(np.mean(y == 1))
    out = {
        "meta": meta,
        "class_balance": {"P(A)": pA, "P(B)": 1.0 - pA, "n": int(len(y))},
        "cv": cv_report,
        "coef": coef_report,
    }
    return out


def compute_structural_diagnostics(V_pres, node_map, edge_map, R, W, Eo_list):
    pres_indices = [node_map[v] for v in V_pres if v in node_map]
    if not pres_indices:
        return {"edf": 0, "rsnr": 0, "n_incident": 0}

    incident_edge_indices = set()
    for idx in pres_indices:
        # Check if W is sparse or dense
        if sp.issparse(W):
            _, cols = W[idx, :].nonzero()
            print('cols',cols)
        else:
            # W[idx, :] is a 1D slice of a numpy array
            cols = W[idx, :].nonzero()[0]
            print('cols',cols)
        incident_edge_indices.update(cols)
    
    n_incident = len(incident_edge_indices)
    if n_incident == 0:
        return {"edf": 0, "rsnr": 0, "n_incident": 0}

    total_volume = 0 
    signal_volume = 0 
    
    for e_idx in incident_edge_indices:
        edge_size = len(Eo_list[e_idx])
        total_volume += edge_size
        
        # Check if R is sparse or dense
        e_row = R[e_idx, :]
        if sp.issparse(e_row):
            # For sparse R, find columns where value is 2
            _, cols_with_2 = (e_row == 2).nonzero()
            sender_indices = cols_with_2
        else:
            # For dense R, find indices where value is 2
            sender_indices = np.where(e_row == 2)[0]

        if any(s_idx in pres_indices for s_idx in sender_indices):
            signal_volume += edge_size

    edf = total_volume / n_incident
    rsnr = signal_volume / total_volume
    
    return {"edf": edf, "rsnr": rsnr, "n_incident": n_incident}


from scipy.stats import mannwhitneyu

def global_structural_summary(per_edge_data, node_map, edge_map, R, W, Eo_list):
    """
    Analyzes how well EDF and RSNR discriminate between performance groups.
    """
    rows = []
    
    for row in per_edge_data:
        # 1. Compute structural metrics for this edge
        stats = compute_structural_diagnostics(row['preserved'], node_map, edge_map, R, W, Eo_list)
        
        # 2. Categorize the performance outcome
        # Group A: Hyperwalk is strictly better
        # Group B: Hyperwalk and Clique perform the same (usually tied)
        # Group C: Clique is better (rare in your data, but for completeness)
        diff = row['H_f1'] - row['C_f1']
        if diff > 0:
            outcome = 'Hyperwalk_Wins'
        elif diff == 0:
            outcome = 'Tied'
        else:
            outcome = 'Clique_Wins'
            
        rows.append({
            'outcome': outcome,
            'f1_diff': diff,
            'edf': stats['edf'],
            'rsnr': stats['rsnr'],
            'n_incident': stats['n_incident']
        })
    
    df = pd.DataFrame(rows)
    
    # --- Statistical Grouping ---
    summary_stats = df.groupby('outcome').agg({
        'edf': ['mean', 'std', 'median'],
        'rsnr': ['mean', 'std', 'median'],
        'outcome': 'count'
    })
    
    print("\n" + "="*50)
    print("GLOBAL STRUCTURAL DISCRIMINATION SUMMARY")
    print("="*50)
    print(summary_stats)
    
    # --- The Discriminator Test (Mann-Whitney U) ---
    # We test if the EDF/RSNR values for 'Hyperwalk_Wins' are stochastically 
    # different from 'Tied'
    h_wins = df[df['outcome'] == 'Hyperwalk_Wins']
    tied = df[df['outcome'] == 'Tied']
    
    if len(h_wins) > 0 and len(tied) > 0:
        u_edf, p_edf = mannwhitneyu(h_wins['edf'], tied['edf'])
        u_rsnr, p_rsnr = mannwhitneyu(h_wins['rsnr'], tied['rsnr'])
        
        print("\n--- Statistical Significance (Discriminatory Power) ---")
        print(f"EDF  as Discriminator: p-value = {p_edf:.5f} ({'Strong' if p_edf < 0.05 else 'Weak'} discriminator)")
        print(f"RSNR as Discriminator: p-value = {p_rsnr:.5f} ({'Strong' if p_rsnr < 0.05 else 'Weak'} discriminator)")
        
        # --- Threshold Logic ---
        print("\n--- Heuristic Thresholds ---")
        avg_edf_win = h_wins['edf'].mean()
        avg_edf_tie = tied['edf'].mean()
        print(f"If EDF > {(avg_edf_win + avg_edf_tie)/2:.2f}, Hyperwalk is likely to win via Multi-K combos.")
        
        avg_rsnr_win = h_wins['rsnr'].mean()
        avg_rsnr_tie = tied['rsnr'].mean()
        print(f"If RSNR > {(avg_rsnr_win + avg_rsnr_tie)/2:.2f}, models are likely to tie with Single-K.")
    
    return df, summary_stats



import re
import pandas as pd
import numpy as np
import scipy.sparse as sp
from scipy.stats import mannwhitneyu
from tqdm import tqdm

def analyze_full_corpus_diagnostics(summary_folder, splits, cfg):
    """
    Agglomerates all summary_run_#.json files and matches them with their 
    corresponding Eo (training) and Em (testing) splits.
    
    Parameters:
    -----------
    summary_folder : str
        Path to the folder containing 'summary_run_#.json' files.
    splits : list of tuples
        The original data splits: [(Eo_0, Em_0), (Eo_1, Em_1), ...]
    cfg : dict
        The config dict used to locate R.npy and W.npy.
    """
    all_rows = []
    
    experiment_type = cfg['experiments']['experiment_type']
    base_path = cfg['experiments'][experiment_type]['non_markov_P_Path']

    # 1. Iterate through splits (index matches the trial number in filename)
    for trial_idx, (Eo, Em) in enumerate(splits):
        filename = f"summary_run_{trial_idx}.json"
        summary_path = os.path.join(summary_folder, filename)
        
        if not os.path.exists(summary_path):
            print(f"Skipping trial {trial_idx}: {filename} not found.")
            continue
            
        # 2. Load the summary JSON
        summary = load_summary_json(summary_path) 
        
        # 3. Load Trial-Specific R and W matrices + Maps
        trial_dir = os.path.join(base_path, f"trial_00{trial_idx}")
        try:
            R = np.load(os.path.join(trial_dir, "R.npy"))
            W = np.load(os.path.join(trial_dir, "W.npy"))
            node_map = np.load(os.path.join(trial_dir, "node_map.npy"), allow_pickle=True).item()
            edge_map = np.load(os.path.join(trial_dir, "edge_map.npy"), allow_pickle=True).item()
        except FileNotFoundError:
            print(f"Skipping trial {trial_idx}: Matrix files missing in {trial_dir}")
            continue

        # 4. Calculate metrics for every edge in this trial
        for edge_entry in summary['per_edge']:
            # Calculate EDF and RSNR using the Eo from THIS split
            stats = compute_structural_diagnostics(
                edge_entry['preserved'], 
                node_map, 
                edge_map, 
                R, W, 
                Eo
            )
            
            # Identify performance category
            h_f1 = edge_entry['H_f1']
            c_f1 = edge_entry['C_f1']
            
            if h_f1 > c_f1:
                outcome = 'Hyperwalk_Wins'
            elif h_f1 == c_f1:
                outcome = 'Tied'
            else:
                outcome = 'Clique_Wins'
                
            all_rows.append({
                'trial': trial_idx,
                'outcome': outcome,
                'h_f1': h_f1,
                'c_f1': c_f1,
                'f1_diff': h_f1 - c_f1,
                'edf': stats['edf'],
                'rsnr': stats['rsnr'],
                'n_incident': stats['n_incident']
            })

    # 5. Build Global DataFrame
    corpus_df = pd.DataFrame(all_rows)
    
    # 6. Global Statistical Analysis
    agg_summary = corpus_df.groupby('outcome').agg({
        'edf': ['mean', 'std', 'median'],
        'rsnr': ['mean', 'std', 'median'],
        'f1_diff': ['mean'],
        'trial': 'count'
    }).rename(columns={'trial': 'count'})

    print("\n" + "="*70)
    print(f"CORPUS ANALYSIS SUMMARY ({len(corpus_df)} total hyperedge samples)")
    print("="*70)
    print(agg_summary)

    # 7. Corpus-Wide Significance Test
    h_wins = corpus_df[corpus_df['outcome'] == 'Hyperwalk_Wins']
    tied = corpus_df[corpus_df['outcome'] == 'Tied']

    if len(h_wins) > 0 and len(tied) > 0:
        _, p_edf = mannwhitneyu(h_wins['edf'], tied['edf'], alternative='two-sided')
        _, p_rsnr = mannwhitneyu(h_wins['rsnr'], tied['rsnr'], alternative='two-sided')
        
        print("\n--- Corpus-Wide Discriminatory Power (Mann-Whitney U) ---")
        print(f"EDF  p-value: {p_edf:.2e} ({'Strong' if p_edf < 0.05 else 'Weak'})")
        print(f"RSNR p-value: {p_rsnr:.2e} ({'Strong' if p_rsnr < 0.05 else 'Weak'})")

        # Global Heuristic Thresholds (Medians are safer for EDF)
        t_edf = (h_wins['edf'].median() + tied['edf'].median()) / 2
        t_rsnr = (h_wins['rsnr'].median() + tied['rsnr'].median()) / 2
        print(f"\n--- Global Structural Rules for Email-EU ---")
        print(f"1. Hyperwalk usually wins when EDF is below {t_edf:.2f} (more specific clusters).")
        print(f"2. Models usually tie when RSNR is above {t_rsnr:.2f} (Sender is known).")

    return corpus_df, agg_summary



def analyze_k_strategy_corpus(summary_folder, splits, cfg):
    """
    Analyzes structural metrics based on Hyperwalk's strategy: 
    Single-K (Simple scale) vs Multi-K (Multi-scale inference).
    """
    all_rows = []
    experiment_type = cfg['experiments']['experiment_type']
    base_path = cfg['experiments'][experiment_type]['non_markov_P_Path']

    for trial_idx, (Eo, Em) in enumerate(splits):
        filename = f"summary_run_{trial_idx}.json"
        summary_path = os.path.join(summary_folder, filename)
        if not os.path.exists(summary_path): continue
            
        summary = load_summary_json(summary_path) 
        trial_dir = os.path.join(base_path, f"trial_00{trial_idx}")
        
        try:
            R = np.load(os.path.join(trial_dir, "R.npy"))
            W = np.load(os.path.join(trial_dir, "W.npy"))
            node_map = np.load(os.path.join(trial_dir, "node_map.npy"), allow_pickle=True).item()
            edge_map = np.load(os.path.join(trial_dir, "edge_map.npy"), allow_pickle=True).item()
        except FileNotFoundError: continue

        for edge_entry in summary['per_edge']:
            stats = compute_structural_diagnostics(
                edge_entry['preserved'], node_map, edge_map, R, W, Eo
            )
            
            # --- THE NEW GROUPING LOGIC ---
            h_ks = edge_entry['H_Ks']
            strategy = 'Multi-K' if len(h_ks) > 1 else 'Single-K'
            
            all_rows.append({
                'strategy': strategy,
                'combo_size': len(h_ks),
                'h_f1': edge_entry['H_f1'],
                'c_f1': edge_entry['C_f1'],
                'f1_gain': edge_entry['H_f1'] - edge_entry['C_f1'],
                'edf': stats['edf'],
                'rsnr': stats['rsnr']
            })

    corpus_df = pd.DataFrame(all_rows)
    
    # Aggregation
    agg_summary = corpus_df.groupby('strategy').agg({
        'edf': ['mean', 'median'],
        'rsnr': ['mean', 'median'],
        'f1_gain': ['mean'], # How much better than clique it is when using this strategy
        'h_f1': ['mean'],    # Absolute performance
        'strategy': 'count'
    })

    print("\n" + "="*75)
    print(f"HYPERWALK STRATEGY ANALYSIS: SINGLE-K VS MULTI-K")
    print("="*75)
    print(agg_summary)

    # Statistical Test: Does structure drive the need for Multi-K?
    m_k = corpus_df[corpus_df['strategy'] == 'Multi-K']
    s_k = corpus_df[corpus_df['strategy'] == 'Single-K']

    if len(m_k) > 0 and len(s_k) > 0:
        _, p_edf = mannwhitneyu(m_k['edf'], s_k['edf'])
        _, p_rsnr = mannwhitneyu(m_k['rsnr'], s_k['rsnr'])
        
        print("\n--- Structural Drivers for Multi-Scale Inference ---")
        print(f"EDF  p-value: {p_edf:.2e} ({'Significant' if p_edf < 0.05 else 'Not Significant'})")
        print(f"RSNR p-value: {p_rsnr:.2e} ({'Significant' if p_rsnr < 0.05 else 'Not Significant'})")

    return corpus_df, agg_summary



def analyze_k_strategy_per_trial(summary_folder, splits, cfg):
    """
    Analyzes structural metrics (EDF, RSNR) per trial to detect consistency 
    in the Multi-K vs Single-K behavior.
    """
    trial_summaries = []
    all_raw_rows = []
    
    experiment_type = cfg['experiments']['experiment_type']
    base_path = cfg['experiments'][experiment_type]['non_markov_P_Path']

    for trial_idx, (Eo, Em) in enumerate(splits):
        filename = f"summary_run_{trial_idx}.json"
        summary_path = os.path.join(summary_folder, filename)
        if not os.path.exists(summary_path): continue
            
        summary = load_summary_json(summary_path) 
        trial_dir = os.path.join(base_path, f"trial_00{trial_idx}")
        
        try:
            R = np.load(os.path.join(trial_dir, "R.npy"))
            W = np.load(os.path.join(trial_dir, "W.npy"))
            node_map = np.load(os.path.join(trial_dir, "node_map.npy"), allow_pickle=True).item()
            edge_map = np.load(os.path.join(trial_dir, "edge_map.npy"), allow_pickle=True).item()
        except FileNotFoundError: continue

        trial_rows = []
        for edge_entry in summary['per_edge']:
            stats = compute_structural_diagnostics(edge_entry['preserved'], node_map, edge_map, R, W, Eo)
            
            h_ks = edge_entry['H_Ks']
            strategy = 'Multi-K' if len(h_ks) > 1 else 'Single-K'
            
            row = {
                'trial': trial_idx,
                'strategy': strategy,
                'edf': stats['edf'],
                'rsnr': stats['rsnr'],
                'f1_gain': edge_entry['H_f1'] - edge_entry['C_f1']
            }
            trial_rows.append(row)
            all_raw_rows.append(row)

        # --- Aggregate THIS specific trial ---
        tdf = pd.DataFrame(trial_rows)
        m_k = tdf[tdf['strategy'] == 'Multi-K']
        s_k = tdf[tdf['strategy'] == 'Single-K']

        # Stat check for this trial
        p_edf, p_rsnr = 1.0, 1.0
        if len(m_k) > 1 and len(s_k) > 1:
            _, p_edf = mannwhitneyu(m_k['edf'], s_k['edf'])
            _, p_rsnr = mannwhitneyu(m_k['rsnr'], s_k['rsnr'])

        trial_summaries.append({
            'trial': trial_idx,
            'n_multi': len(m_k),
            'n_single': len(s_k),
            'edf_multi_med': m_k['edf'].median() if not m_k.empty else 0,
            'edf_single_med': s_k['edf'].median() if not s_k.empty else 0,
            'p_edf': p_edf,
            'rsnr_multi_med': m_k['rsnr'].median() if not m_k.empty else 0,
            'rsnr_single_med': s_k['rsnr'].median() if not s_k.empty else 0,
            'p_rsnr': p_rsnr,
            'avg_f1_gain_multi': m_k['f1_gain'].mean() if not m_k.empty else 0
        })

    # 1. Create Per-Trial Report
    report_df = pd.DataFrame(trial_summaries).set_index('trial')
    
    print("\n" + "="*90)
    print("PER-TRIAL STRATEGY COMPARISON (MULTI-K vs SINGLE-K)")
    print("="*90)
    # Highlight significant p-values for readability
    print(report_df.to_string(formatters={
        'p_edf': lambda x: f"{x:.4f}*" if x < 0.05 else f"{x:.4f}",
        'p_rsnr': lambda x: f"{x:.4f}*" if x < 0.05 else f"{x:.4f}"
    }))

    # 2. Pooled Strategy Check (To see if the "Global" effect holds)
    all_df = pd.DataFrame(all_raw_rows)
    pooled_summary = all_df.groupby('strategy').agg({
        'edf': ['median'],
        'rsnr': ['median'],
        'f1_gain': ['mean'],
        'strategy': 'count'
    })
    
    print("\n" + "="*90)
    print("POOLED STRATEGY SUMMARY")
    print("="*90)
    print(pooled_summary)

    return all_df, report_df


def analyze_strategy_interaction_corpus(summary_folder, splits, cfg):
    all_rows = []
    experiment_type = cfg['experiments']['experiment_type']
    base_path = cfg['experiments'][experiment_type]['non_markov_P_Path']

    for trial_idx, (Eo, Em) in enumerate(splits):
        filename = f"summary_run_{trial_idx}.json"
        summary_path = os.path.join(summary_folder, filename)
        if not os.path.exists(summary_path): continue
            
        summary = load_summary_json(summary_path) 
        trial_dir = os.path.join(base_path, f"trial_00{trial_idx}")
        
        try:
            R = np.load(os.path.join(trial_dir, "R.npy"))
            W = np.load(os.path.join(trial_dir, "W.npy"))
            node_map = np.load(os.path.join(trial_dir, "node_map.npy"), allow_pickle=True).item()
            edge_map = np.load(os.path.join(trial_dir, "edge_map.npy"), allow_pickle=True).item()
        except FileNotFoundError: continue

        for edge_entry in summary['per_edge']:
            stats = compute_structural_diagnostics_combined(
                edge_entry['preserved'], node_map, R, W, Eo
            )
            
            h_ks = edge_entry['H_Ks']
            strategy = 'Multi-K' if len(h_ks) > 1 else 'Single-K'
            
            all_rows.append({
                'trial': trial_idx,
                'strategy': strategy,
                'edf': stats['edf'],
                'rsnr': stats['rsnr'],
                'sci': stats['sci'],
                'info_density': stats['info_density'],
                'f1_gain': edge_entry['H_f1'] - edge_entry['C_f1']
            })

    corpus_df = pd.DataFrame(all_rows)
    
    # --- Aggregation ---
    agg_summary = corpus_df.groupby('strategy').agg({
        'sci': ['mean', 'median', 'std'],
        'info_density': ['mean', 'median'],
        'f1_gain': ['mean'],
        'strategy': 'count'
    })

    print("\n" + "="*80)
    print("INTERACTION ANALYSIS: STRUCTURAL COMPLEXITY INDEX (SCI)")
    print("="*80)
    print(agg_summary)

    # --- Significance Test ---
    m_k = corpus_df[corpus_df['strategy'] == 'Multi-K']
    s_k = corpus_df[corpus_df['strategy'] == 'Single-K']

    if not m_k.empty and not s_k.empty:
        _, p_sci = mannwhitneyu(m_k['sci'], s_k['sci'])
        _, p_id = mannwhitneyu(m_k['info_density'], s_k['info_density'])
        
        print("\n--- Interaction Discriminatory Power ---")
        print(f"SCI (EDF/(1+RSNR)) p-value: {p_sci:.2e}")
        print(f"Info Density (EDF*RSNR) p-value: {p_id:.2e}")
        
    return corpus_df, agg_summary


def compute_structural_diagnostics_combined(V_pres, node_map, R, W, Eo_list):
    """
    Computes structural metrics for a hyperedge sample based on the training set Eo.
    
    Metrics:
    - EDF: Expansion Dilution Factor (Average size of incident hyperedges)
    - RSNR: Role-weighted Signal-to-Noise Ratio (Concentration of 'Sender' roles)
    - SCI: Structural Complexity Index (EDF normalized by role signal)
    - InfoDensity: Information Density (Total 'Sender' volume in the neighborhood)
    """
    
    # 1. Robust Node Mapping (Handles int/str mismatch from JSON)
    pres_indices = []
    for v in V_pres:
        if v in node_map:
            pres_indices.append(node_map[v])
        elif str(v) in node_map:
            pres_indices.append(node_map[str(v)])
        elif isinstance(v, str) and v.isdigit() and int(v) in node_map:
            pres_indices.append(node_map[int(v)])

    if not pres_indices:
        return {"edf": 0.0, "rsnr": 0.0, "sci": 0.0, "info_density": 0.0, "n_incident": 0}

    # 2. Identify Incident Hyperedges using W (|V| x |E|)
    # These are the hyperedges in the training set Eo that contain our preserved nodes.
    incident_edge_indices = set()
    for idx in pres_indices:
        row_data = W[idx, :]
        if sp.issparse(W):
            # Sparse matrix: returns (rows, cols)
            _, cols = row_data.nonzero()
        else:
            # Dense numpy array: flatten the slice and get indices
            cols = np.flatnonzero(row_data)
        incident_edge_indices.update(cols)
    
    n_incident = len(incident_edge_indices)
    if n_incident == 0:
        return {"edf": 0.0, "rsnr": 0.0, "sci": 0.0, "info_density": 0.0, "n_incident": 0}

    # 3. Calculate Structural Volumes
    total_volume = 0   # Total neighborhood size (The 'Noise' for Clique model)
    signal_volume = 0  # Volume where a known node is the 'Sender' (The 'Signal')
    
    for e_idx in incident_edge_indices:
        # Use actual length from the edge list Eo
        edge_size = len(Eo_list[e_idx])
        total_volume += edge_size
        
        # Identify Senders using R (|E| x |V|)
        # Entries where R == 2 are Senders (Gamma=2)
        if sp.issparse(R):
            row_slice = R[e_idx, :]
            _, node_cols = (row_slice == 2).nonzero()
            senders_in_edge = node_cols
        else:
            senders_in_edge = np.where(R[e_idx, :] == 2)[0]

        # If any node we ALREADY KNOW is a sender in this training edge:
        if any(s_idx in pres_indices for s_idx in senders_in_edge):
            signal_volume += edge_size

    # 4. Final Metric Math
    edf = total_volume / n_incident
    rsnr = signal_volume / total_volume if total_volume > 0 else 0.0
    
    # Combined Metrics (Interactions)
    # SCI: High if the edge is large AND we don't have a sender (High Diffusion)
    sci = edf / (1.0 + rsnr)
    
    # InfoDensity: High if the neighborhood is both large and highly role-informative
    info_density = edf * rsnr
    
    return {
        "edf": edf,
        "rsnr": rsnr,
        "sci": sci,
        "info_density": info_density,
        "n_incident": n_incident
    }


import re
import pandas as pd
import numpy as np
import scipy.sparse as sp
from sklearn.ensemble import RandomForestClassifier
from tqdm import tqdm
def extract_hybrid_features(V_pres, node_map, R, W, Eo_list):
    # (Reuse the robust node mapping from previous steps)
    pres_indices = []
    for v in V_pres:
        for fmt in [v, str(v), int(v) if str(v).isdigit() else None]:
            if fmt in node_map:
                pres_indices.append(node_map[fmt]); break
    if not pres_indices: return None

    # Identify Neighborhood
    incident_edge_indices = []
    for idx in pres_indices:
        row_data = W[idx, :]
        cols = row_data.nonzero()[1] if sp.issparse(row_data) else np.flatnonzero(row_data)
        incident_edge_indices.extend(list(cols))
    
    unique_edges = list(set(incident_edge_indices))
    if not unique_edges: return None
    
    edge_sets = [set(Eo_list[i]) for i in unique_edges]
    sizes = [len(s) for s in edge_sets]

    # Role Signal (RSNR calculation)
    senders_found = 0
    for e_idx in unique_edges:
        e_row = R[e_idx, :]
        senders = e_row.nonzero()[1] if sp.issparse(e_row) else np.where(e_row == 2)[0]
        if any(s_idx in pres_indices for s_idx in senders): senders_found += 1

    # Overlap logic (NOI)
    import random
    overlaps = []
    sample_sets = random.sample(edge_sets, min(len(edge_sets), 20))
    for i in range(len(sample_sets)):
        for j in range(i + 1, len(sample_sets)):
            u = len(sample_sets[i].union(sample_sets[j]))
            overlaps.append(len(sample_sets[i].intersection(sample_sets[j])) / u if u > 0 else 0)
    
    avg_overlap = np.mean(overlaps) if overlaps else 0

    return {
        # The "Success" Duo
        'edf': np.mean(sizes),
        'rsnr': senders_found / len(unique_edges),
        'edge_size_cv': np.std(sizes) / np.mean(sizes) if np.mean(sizes) > 0 else 0,
        
        # The "Strategy" Duo
        'centrality': len(unique_edges),
        'noi': 1.0 - avg_overlap,
        'unique_neighbor_count': len(set().union(*edge_sets))
    }


import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.stats import mannwhitneyu
from itertools import combinations
import random
from tqdm import tqdm

def calculate_jaccard_redundancy(V_pres, node_map, W, Eo_list, max_pairs=100):
    """
    Calculates the average Jaccard similarity between all pairs of 
    training hyperedges incident to the preserved nodes.
    """
    # 1. Map nodes to indices
    pres_indices = []
    for v in V_pres:
        for fmt in [v, str(v), int(v) if str(v).isdigit() else None]:
            if fmt in node_map:
                pres_indices.append(node_map[fmt])
                break
    if not pres_indices:
        return None

    # 2. Identify unique incident hyperedges in training set Eo
    incident_edge_indices = set()
    for idx in pres_indices:
        row_data = W[idx, :]
        if sp.issparse(W):
            _, cols = row_data.nonzero()
        else:
            cols = np.flatnonzero(row_data)
        incident_edge_indices.update(cols)
    
    unique_e = list(incident_edge_indices)
    if len(unique_e) < 2:
        return 1.0 # If only one edge exists, it is perfectly redundant with itself

    # 3. Calculate Pairwise Jaccard
    edge_sets = [set(Eo_list[i]) for i in unique_e]
    overlaps = []
    
    # If neighborhood is massive, sample pairs to maintain speed
    if len(edge_sets) > 25:
        # Randomly sample pairs
        for _ in range(max_pairs):
            s1, s2 = random.sample(edge_sets, 2)
            intersection = len(s1.intersection(s2))
            union = len(s1.union(s2))
            overlaps.append(intersection / union if union > 0 else 0)
    else:
        # Compute all combinations for smaller neighborhoods
        for s1, s2 in combinations(edge_sets, 2):
            intersection = len(s1.intersection(s2))
            union = len(s1.union(s2))
            overlaps.append(intersection / union if union > 0 else 0)

    return np.mean(overlaps) if overlaps else 1.0

import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.stats import mannwhitneyu
from tqdm import tqdm

def calculate_isd(V_pres, node_map, S_k_local, S_k_global):
    """
    Measures the Jensen-Shannon Divergence between the local (K=1) 
    and global (K=max) probability distributions.
    """
    # 1. Map nodes to indices
    pres_indices = []
    for v in V_pres:
        for fmt in [v, str(v), int(v) if str(v).isdigit() else None]:
            if fmt in node_map:
                pres_indices.append(node_map[fmt])
                break
    if not pres_indices:
        return None

    # 2. Extract and Normalize Local Distribution (K=1)
    # Average the similarities of all preserved nodes
    p_local_raw = S_k_local[pres_indices, :].mean(axis=0)
    p_local = p_local_raw / (np.sum(p_local_raw) + 1e-12)
    
    # 3. Extract and Normalize Global Distribution (K=max)
    p_global_raw = S_k_global[pres_indices, :].mean(axis=0)
    p_global = p_global_raw / (np.sum(p_global_raw) + 1e-12)
    
    # 4. Compute Jensen-Shannon Divergence
    # JSD(P || Q) = 0.5 * KL(P || M) + 0.5 * KL(Q || M) where M = 0.5*(P+Q)
    epsilon = 1e-12
    m = 0.5 * (p_local + p_global)
    
    kl_pm = np.sum(p_local * np.log((p_local + epsilon) / (m + epsilon)))
    kl_qm = np.sum(p_global * np.log((p_global + epsilon) / (m + epsilon)))
    
    jsd = 0.5 * kl_pm + 0.5 * kl_qm
    return float(jsd)



def plot_exclusive_hits_degree_distribution(summary_folder, splits, cfg):
    """
    Plots the degree distribution of nodes correctly guessed by Hyperwalk 
    but missed by Clique, deriving the missing set from em_nodes and preserved.
    """
    h_only_degrees = []
    c_only_degrees = []
    all_target_degrees = [] # Baseline: All true missing nodes

    experiment_type = cfg['experiments']['experiment_type']
    base_path = cfg['experiments'][experiment_type]['non_markov_P_Path']

    print("Analyzing degree distributions for exclusive hits...")

    for trial_idx, (Eo, Em) in enumerate(splits):
        filename = f"summary_run_{trial_idx}.json"
        summary_path = os.path.join(summary_folder, filename)
        if not os.path.exists(summary_path): continue
        
        # Load JSON summary for this trial
        summary = load_summary_json(summary_path) 
        
        # Load structural data for this trial
        trial_dir = os.path.join(base_path, f"trial_00{trial_idx}")
        try:
            W = np.load(os.path.join(trial_dir, "W.npy"))
            node_map = np.load(os.path.join(trial_dir, "node_map.npy"), allow_pickle=True).item()
            # Calculate node degrees: W is |V| x |E|, sum over axis 1
            deg_v = np.asarray(W.sum(axis=1), dtype=float).ravel()
        except Exception as e:
            print(f"Skipping trial {trial_idx} due to load error: {e}")
            continue

        for edge in summary['per_edge']:
            # 1. Derive the ground truth missing set
            em_nodes = set(edge['em_nodes'])
            preserved = set(edge['preserved'])
            missing_true = em_nodes - preserved # The actual targets

            # 2. Get correct guesses
            h_correct = set(edge['H_corrects_nodes'])
            c_correct = set(edge['C_corrects_nodes'])

            # 3. Filter for EXCLUSIVE hits
            h_only_nodes = h_correct - c_correct
            c_only_nodes = c_correct - h_correct
            
            # 4. Lookup degrees for these nodes
            def get_degs(node_list):
                res = []
                for node in node_list:
                    # Check if node exists in map (robust to type mismatches)
                    idx = None
                    if node in node_map: idx = node_map[node]
                    elif str(node) in node_map: idx = node_map[str(node)]
                    
                    if idx is not None:
                        res.append(deg_v[idx])
                return res

            h_only_degrees.extend(get_degs(h_only_nodes))
            c_only_degrees.extend(get_degs(c_only_nodes))
            all_target_degrees.extend(get_degs(missing_true))

    # --- 5. Visualization ---
    plt.figure(figsize=(12, 6))
    sns.set_context("paper", font_scale=1.4)
    
    # Use log scale if degrees are very skewed (common in email-eu)
    plot_data = []
    if h_only_degrees:
        for d in h_only_degrees: plot_data.append({'Degree': d, 'Model': 'Hyperwalk Exclusive'})
    if c_only_degrees:
        for d in c_only_degrees: plot_data.append({'Degree': d, 'Model': 'Clique Exclusive'})
    
    if not plot_data:
        print("No exclusive hits found to plot.")
        return

    df_plot = pd.DataFrame(plot_data)

    # Main Plot
    ax = sns.kdeplot(data=df_plot, x='Degree', hue='Model', fill=True, common_norm=False, palette=['blue', 'red'], alpha=0.4, linewidth=2)
    
    # Overlay the baseline (All missing nodes) as a dashed line
    if all_target_degrees:
        sns.kdeplot(all_target_degrees, color='black', label='All Targets (Baseline)', linestyle='--', ax=ax)

    plt.title("Degree Distribution of Exclusive Correct Guesses", fontsize=16)
    plt.xlabel("Node Degree in Training Data ($E_o$)", fontsize=14)
    plt.ylabel("Density", fontsize=14)
    
    # Stats for the Ph.D. report
    print("\n" + "="*50)
    print("STRUCTURAL PROFILE OF EXCLUSIVE HITS")
    print("="*50)
    print(f"HW-Only Hits: {len(h_only_degrees)} | Median Degree: {np.median(h_only_degrees):.1f}")
    print(f"CQ-Only Hits: {len(c_only_degrees)}  | Median Degree: {np.median(c_only_degrees):.1f}")
    print(f"All Targets:  {len(all_target_degrees)} | Median Degree: {np.median(all_target_degrees):.1f}")
    
    # Statistical check: Kolmogorov-Smirnov test (Do the distributions differ?)
    from scipy.stats import ks_2samp
    if h_only_degrees and c_only_degrees:
        stat, p_ks = ks_2samp(h_only_degrees, c_only_degrees)
        print(f"\nK-S Test (Distribution Difference): p={p_ks:.2e}")
        if p_ks < 0.05:
            print("The structural 'Preference' of the two models is statistically DIFFERENT.")
    
    plt.legend()
    plt.show()

    return df_plot





def analyze_hub_contribution_to_advantage(summary_folder: str, cfg: dict):
    """
    1. Aggregates Edge Results across the corpus.
    2. Computes Strict Symmetric Hub Ablation metrics.
    3. Returns the DataFrame without generating any plots.
    """
    
    # --- Configuration & Paths ---
    experiment_type = cfg['experiments']['experiment_type']
    base_path = cfg['experiments'][experiment_type]['non_markov_P_Path']
    
    if not os.path.exists(base_path):
        print(f"CRITICAL ERROR: Base path for matrices does not exist: {base_path}")
        return None

    # --- Step 1: File Discovery ---
    files = [f for f in os.listdir(summary_folder) if f.startswith("summary_run_") and f.endswith(".json")]
    
    def extract_trial_idx(fname):
        match = re.search(r"summary_run_(\d)", fname)
        return int(match.group(1)) if match else -1

    files.sort(key=extract_trial_idx)
    print(f"Found {len(files)} summary files. Starting Statistical Analysis...")

    global_raw_edges = []
    
    # --- Step 2: Global Data Collection ---
    with tqdm(files, desc="Aggregating Corpus") as pbar:
        for filename in pbar:
            trial_idx = extract_trial_idx(filename)
            if trial_idx == -1: continue

            # Robust Path Resolution
            possible_names = [f"trial_{trial_idx:03d}", f"trial_00{trial_idx}", f"trial_{trial_idx}"]
            trial_dir = None
            for name in possible_names:
                candidate = os.path.join(base_path, name)
                if os.path.exists(candidate):
                    trial_dir = candidate
                    break
            
            if trial_dir is None: continue

            # Load Data
            try:
                W = np.load(os.path.join(trial_dir, "W.npy"))
                node_map = np.load(os.path.join(trial_dir, "node_map.npy"), allow_pickle=True).item()
                with open(os.path.join(summary_folder, filename), 'r') as f:
                    summary_data = json.load(f)
            except Exception:
                continue

            # --- DEGREE CALCULATION ---
            deg_v = np.asarray(W.sum(axis=1), dtype=float).ravel()
            if len(deg_v) == 0: continue
            
            # Define Hubs (Top 5% for this specific trial)
            d_95 = np.percentile(deg_v, 96.5)
            hub_nodes_trial = {node for node, idx in node_map.items() if deg_v[idx] >= d_95}

            if 'per_edge' not in summary_data: continue

            # --- PROCESS EDGES ---
            for edge in summary_data['per_edge']:
                m_true = edge['m_true']
                if m_true == 0: continue

                h_correct = set(edge['H_corrects_nodes'])
                c_correct = set(edge['C_corrects_nodes'])

                # Identify Hub Hits
                h_hub_hits = h_correct.intersection(hub_nodes_trial)
                c_hub_hits = c_correct.intersection(hub_nodes_trial)

                # Identify Exclusive Hits
                h_excl = h_correct - c_correct
                h_excl_hubs = h_excl.intersection(hub_nodes_trial)
                
                c_excl = c_correct - h_correct
                c_excl_hubs = c_excl.intersection(hub_nodes_trial)

                global_raw_edges.append({
                    'trial_idx': trial_idx,
                    'm_true': m_true,
                    'h_hits': len(h_correct),
                    'c_hits': len(c_correct),
                    'h_hub_hits': len(h_hub_hits),
                    'c_hub_hits': len(c_hub_hits),
                    'h_excl': len(h_excl),
                    'h_excl_hubs': len(h_excl_hubs),
                    'c_excl': len(c_excl),
                    'c_excl_hubs': len(c_excl_hubs)
                })
            
            pbar.set_postfix({"edges": len(global_raw_edges)})

    # --- Step 3: Global Statistics ---
    print("\nProcessing Global Statistics...")
    
    df = pd.DataFrame(global_raw_edges)
    if df.empty:
        print("No valid edges found.")
        return None

    # --- METRICS CALCULATION ---
    # 1. Original F1 (Recall @ m_true)
    df['h_f1'] = df['h_hits'] / df['m_true']
    df['c_f1'] = df['c_hits'] / df['m_true']

    # 2. Strict Ablated F1 (Hits - HubHits) / m_true
    df['h_abl_f1'] = (df['h_hits'] - df['h_hub_hits']) / df['m_true']
    df['c_abl_f1'] = (df['c_hits'] - df['c_hub_hits']) / df['m_true']

    # Aggregation
    mean_h_f1 = df['h_f1'].mean()
    mean_c_f1 = df['c_f1'].mean()
    mean_h_abl_f1 = df['h_abl_f1'].mean()
    mean_c_abl_f1 = df['c_abl_f1'].mean()

    # Gap Analysis
    original_gap = mean_h_f1 - mean_c_f1
    ablated_gap = mean_h_abl_f1 - mean_c_abl_f1
    lead_retention = ablated_gap / original_gap if original_gap > 0 else 0.0

    # 3. Exclusive Profiles
    total_h_excl = df['h_excl'].sum()
    total_h_excl_hubs = df['h_excl_hubs'].sum()
    h_excl_hub_ratio = (total_h_excl_hubs / total_h_excl) if total_h_excl > 0 else 0.0
    
    total_c_excl = df['c_excl'].sum()
    total_c_excl_hubs = df['c_excl_hubs'].sum()
    c_excl_hub_ratio = (total_c_excl_hubs / total_c_excl) if total_c_excl > 0 else 0.0

    # --- FINAL REPORT ---
    print("\n" + "="*70)
    print(f"STRICT HUB ABLATION REPORT (No Plot)")
    print("="*70)
    print(f"{'Metric':<25} | {'Hyperwalk':<10} | {'Clique':<10} | {'Gap (H-C)':<10}")
    print("-" * 65)
    print(f"{'Original F1':<25} | {mean_h_f1:.4f}     | {mean_c_f1:.4f}     | {original_gap:+.4f}")
    print(f"{'Strict Non-Hub Contr.':<25} | {mean_h_abl_f1:.4f}     | {mean_c_abl_f1:.4f}     | {ablated_gap:+.4f}")
    print("-" * 65)
    print(f"Advantage Retained (Non-Hubs): {lead_retention:.2%}")

    print("\n" + "="*70)
    print(f"EXCLUSIVE WINS PROFILE")
    print("="*70)
    print(f"Hyperwalk Exclusive Hits: {total_h_excl}")
    print(f"  > Hubs involved:        {total_h_excl_hubs} ({h_excl_hub_ratio:.2%})")
    print(f"\nClique Exclusive Hits:    {total_c_excl}")
    print(f"  > Hubs involved:        {total_c_excl_hubs} ({c_excl_hub_ratio:.2%})")

    return df

def run_isd_significance_check(summary_folder, splits, cfg):
    """
    Tests if the divergence between local and global scales (ISD)
    is the driver for Multi-K strategy selection.
    """
    isd_results = []
    
    experiment_type = cfg['experiments']['experiment_type']
    base_path = cfg['experiments'][experiment_type]['non_markov_P_Path']
    sim_method = cfg['experiments'][experiment_type]['similarity_method']
    
    # Identify the K candidates from config
    k_cand_cfg = cfg['experiments'][experiment_type]['params']['Combo_K_search']['K_candidates']
    k_min, k_max = k_cand_cfg[0], k_cand_cfg[1]

    print(f"Analyzing Inter-Scale Divergence (K={k_min} vs K={k_max-1})...")

    for trial_idx, (Eo, Em) in enumerate(splits):
        trial_dir = os.path.join(base_path, f"trial_00{trial_idx}")
        summary_path = os.path.join(summary_folder, f"summary_run_{trial_idx}.json")
        
        if not os.path.exists(summary_path): continue
            
        try:
            # Load the Pre-calculated non-Markovian matrix
            P_steps_hyper = np.load(os.path.join(trial_dir, 'matrix.npy'))
            node_map = np.load(os.path.join(trial_dir, "node_map.npy"), allow_pickle=True).item()
            
            # Compute S for the two extreme scales
            # K_range is 1-indexed. S_steps is 0-indexed.
            S_k_local = score_steps_matrixes_NMC_RW(P_steps_hyper, method=sim_method, K_range=k_min)[0]
            S_k_global = score_steps_matrixes_NMC_RW(P_steps_hyper, method=sim_method, K_range=k_max-1)[0]
            
            if sp.issparse(S_k_local): S_k_local = S_k_local.toarray()
            if sp.issparse(S_k_global): S_k_global = S_k_global.toarray()
            
            summary = load_summary_json(summary_path) 
        except Exception as e:
            print(f"Skipping trial {trial_idx} due to error: {e}")
            continue

        for edge_entry in summary['per_edge']:
            # Calculate Divergence
            isd_val = calculate_isd(edge_entry['preserved'], node_map, S_k_local, S_k_global)
            
            if isd_val is not None:
                is_multi = 1 if len(edge_entry['H_Ks']) > 1 else 0
                isd_results.append({
                    'isd': isd_val,
                    'is_multi_k': is_multi,
                    'h_f1': edge_entry['H_f1'],
                    'f1_gain': edge_entry['H_f1'] - edge_entry['C_f1']
                })

    df = pd.DataFrame(isd_results)
    if df.empty: return None, 1.0

    # Grouping
    multi_isd = df[df['is_multi_k'] == 1]['isd']
    single_isd = df[df['is_multi_k'] == 0]['isd']
    
    # Statistical Test
    u_stat, p_val = mannwhitneyu(multi_isd, single_isd, alternative='two-sided')
    n1, n2 = len(multi_isd), len(single_isd)
    rank_biserial = 1 - (2 * u_stat) / (n1 * n2)

    print("\n" + "="*60)
    print("INTER-SCALE DIVERGENCE (ISD) REPORT")
    print("="*60)
    print(f"Mean ISD (Multi-K):  {multi_isd.mean():.6f}")
    print(f"Mean ISD (Single-K): {single_isd.mean():.6f}")
    print("-" * 30)
    print(f"P-Value:             {p_val:.2e}")
    print(f"Effect Size (Corr):  {rank_biserial:.4f}")

    if p_val < 0.05:
        direction = "higher" if multi_isd.mean() > single_isd.mean() else "lower"
        print(f"\nRESULT: STATISTICALLY SIGNIFICANT.")
        print(f"Multi-K is triggered when the local and global walk distributions are {direction}.")
    else:
        print("\nRESULT: NOT SIGNIFICANT.")
        
    return df, p_val

def run_automated_structural_discovery(summary_folder, splits, cfg):
    all_data = []
    
    experiment_type = cfg['experiments']['experiment_type']
    base_path = cfg['experiments'][experiment_type]['non_markov_P_Path']

    for trial_idx, (Eo, Em) in enumerate(splits):
        filename = f"summary_run_{trial_idx}.json"
        summary_path = os.path.join(summary_folder, filename)
        if not os.path.exists(summary_path): continue
            
        summary = load_summary_json(summary_path) 
        trial_dir = os.path.join(base_path, f"trial_00{trial_idx}")
        
        try:
            R = np.load(os.path.join(trial_dir, "R.npy"))
            W = np.load(os.path.join(trial_dir, "W.npy"))
            node_map = np.load(os.path.join(trial_dir, "node_map.npy"), allow_pickle=True).item()
        except: continue

        for edge_entry in summary['per_edge']:
            # Use the feature extractor we built earlier
            feats = extract_hybrid_features(
                edge_entry['preserved'], node_map, R, W, Eo
            )
            if feats is None: continue
            
            # --- MANDATORY COLUMNS FOR DIAGNOSTICS ---
            feats['is_multi_k'] = 1 if len(edge_entry['H_Ks']) > 1 else 0
            feats['h_beats_c'] = 1 if edge_entry['H_f1'] > edge_entry['C_f1'] else 0
            feats['f1_gain'] = edge_entry['H_f1'] - edge_entry['C_f1'] # CRITICAL ADDITION
            feats['trial_id'] = trial_idx
            
            all_data.append(feats)

    df = pd.DataFrame(all_data)
    return df


def evaluate_structural_signal(df, gain_threshold=0.01): # Lowered threshold to get more data
    df = df.copy()
    
    # 1. Define Target: Significant Gain
    df['target'] = ((df['is_multi_k'] == 1) & (df['f1_gain'] > gain_threshold)).astype(int)
    
    # 2. Filter & Balance
    df_0 = df[df['target'] == 0]
    df_1 = df[df['target'] == 1]
    n_samples = min(len(df_0), len(df_1))
    
    print(f"Analyzing {n_samples*2} balanced samples (Target: Gain > {gain_threshold})")
    
    df_b = pd.concat([df_0.sample(n_samples), df_1.sample(n_samples)])
    
    X = df_b.drop(columns=['target', 'is_multi_k', 'h_beats_c', 'f1_gain', 'trial_id', 'f1_diff'], errors='ignore')
    y = df_b['target']

    # 3. Standardize (Crucial for comparing RSNR vs Centrality)
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # 4. Logistic Regression (The 'Weight' of the evidence)
    model = LogisticRegression(class_weight='balanced')
    model.fit(X_scaled, y)
    
    # 5. Extract Coefficients
    importance = pd.DataFrame({
        'Feature': X.columns,
        'Coefficient (Importance)': model.coef_[0]
    }).sort_values(by='Coefficient (Importance)', ascending=False)

    print("\n" + "="*60)
    print("STRUCTURAL SIGNAL WEIGHTS (Positive = Drives the Win)")
    print("="*60)
    print(importance.to_string(index=False))
    
    # 6. Accuracy Check
    from sklearn.model_selection import cross_val_score
    scores = cross_val_score(model, X_scaled, y, cv=5)
    print(f"\nModel Robustness (CV Accuracy): {scores.mean():.2%} (+/- {scores.std()*2:.2%})")

    return importance







import pandas as pd
import numpy as np
import scipy.sparse as sp
from tqdm import tqdm

def extract_intra_edge_features(V_pres, V_miss, node_map, R, W, Eo_list):
    """
    Calculates the 'Structural Bridge' from the known nodes (V_pres) 
    to the target nodes (V_miss) using only training data (Eo).
    """
    # 1. Map to indices
    pres_idx = [node_map[v] for v in V_pres if v in node_map]
    miss_idx = set([node_map[v] for v in V_miss if v in node_map])
    
    if not pres_idx or not miss_idx:
        return None

    # 2. Find all training hyperedges incident to our preserved nodes
    incident_e_indices = set()
    for idx in pres_idx:
        row = W[idx, :]
        cols = row.nonzero()[1] if sp.issparse(row) else np.flatnonzero(row)
        incident_e_indices.update(cols)
    
    if not incident_e_indices:
        return None

    # 3. Analyze the quality of the 'Bridge' to the targets
    bridges = 0
    sender_led_bridges = 0
    total_neighbor_pool = set()
    
    for e_idx in incident_e_indices:
        # Get the full membership of this training hyperedge
        # (Assuming Eo_list stores raw node names, map them to indices)
        edge_members = set([node_map[v] for v in Eo_list[e_idx] if v in node_map])
        total_neighbor_pool.update(edge_members)
        
        # Check if this training edge contains any of our targets
        overlap = edge_members.intersection(miss_idx)
        if overlap:
            bridges += 1
            
            # Check if the Sender (Gamma=2) is one of our preserved nodes
            if sp.issparse(R):
                _, sender_nodes = (R[e_idx, :] == 2).nonzero()
            else:
                sender_nodes = np.where(R[e_idx, :] == 2)[0]
                
            if any(s in pres_idx for s in sender_nodes):
                sender_led_bridges += 1

    # Remove the preserved nodes from the neighbor pool to see 'Distractors'
    external_neighbors = total_neighbor_pool - set(pres_idx)
    
    return {
        'bridge_count': float(bridges),
        'sender_signal': float(sender_led_bridges),
        'bridge_purity': bridges / len(incident_e_indices) if incident_e_indices else 0,
        'distractor_count': float(len(external_neighbors - miss_idx)),
        'target_accessibility': len(external_neighbors.intersection(miss_idx)) / len(miss_idx)
    }
from scipy.stats import fisher_exact
from scipy.stats import fisher_exact, pearsonr

def run_intra_edge_strategy_diagnostic(summary_folder, splits, cfg):
    """
    Analyzes what makes the model switch to Multi-K for the SAME hyperedge.
    Focuses on relative EDF and RSNR.
    """
    all_rows = []
    experiment_type = cfg['experiments']['experiment_type']
    base_path = cfg['experiments'][experiment_type]['non_markov_P_Path']

    for trial_idx, (Eo, Em) in enumerate(splits):
        summary_path = os.path.join(summary_folder, f"summary_run_{trial_idx}.json")
        if not os.path.exists(summary_path): continue
        summary = load_summary_json(summary_path) 
        
        trial_dir = os.path.join(base_path, f"trial_00{trial_idx}")
        R = np.load(os.path.join(trial_dir, "R.npy"))
        W = np.load(os.path.join(trial_dir, "W.npy"))
        node_map = np.load(os.path.join(trial_dir, "node_map.npy"), allow_pickle=True).item()

        for edge_entry in summary['per_edge']:
            # Base ID for the hyperedge
            em_id = tuple(sorted(edge_entry['em_nodes']))
            
            # Use our existing diagnostic function to get raw EDF/RSNR
            # This looks at ALL training history (Intensity), not just this one cable.
            stats = compute_structural_diagnostics_combined(
                edge_entry['preserved'], node_map, R, W, Eo
            )
            
            all_rows.append({
                'em_id': em_id,
                'is_multi_k': 1 if len(edge_entry['H_Ks']) > 1 else 0,
                'edf': stats['edf'],
                'rsnr': stats['rsnr'],
                'h_f1': edge_entry['H_f1']
            })

    df = pd.DataFrame(all_rows)

    # --- THE INTRA-EDGE "RELATIVE" LOGIC ---
    # For every combo, subtract the mean of all combos for that SAME hyperedge (em_id)
    # This isolates the effect of the specific nodes chosen.
    for col in ['edf', 'rsnr']:
        df[f'{col}_rel'] = df.groupby('em_id')[col].transform(lambda x: x - x.mean())

    # --- 1. Correlation Matrix: Strategy vs Relative Metrics ---
    # This answer: 'If EDF is higher than average for this edge, does it correlate with Multi-K?'
    strategy_correlation = df[['is_multi_k', 'edf_rel', 'rsnr_rel']].corr()['is_multi_k'].sort_values(ascending=False)

    # --- 2. Mean Profile per Strategy ---
    # Shows the 'Structural Signature' of a Multi-K decision
    strategy_profile = df.groupby('is_multi_k')[['edf_rel', 'rsnr_rel', 'h_f1']].mean()

    print("\n" + "="*80)
    print("INTRA-EDGE STRATEGY ACTIVATION REPORT")
    print("How relative node structure triggers Multi-K vs Single-K")
    print("="*80)
    print("\nCorrelation with Strategy (is_multi_k):")
    print(strategy_correlation)
    
    print("\nRelative Structural Profile per Strategy:")
    print(strategy_profile)

    # --- 3. The 'Intensity' Significance Test ---
    multi_df = df[df['is_multi_k'] == 1]
    single_df = df[df['is_multi_k'] == 0]
    
    from scipy.stats import mannwhitneyu
    _, p_edf = mannwhitneyu(multi_df['edf_rel'], single_df['edf_rel'])
    _, p_rsnr = mannwhitneyu(multi_df['rsnr_rel'], single_df['rsnr_rel'])
    
    print(f"\nSignificance of Strategy Triggers:")
    print(f"Rel. EDF (Size Intensity) p-value:  {p_edf:.2e}")
    print(f"Rel. RSNR (Role Intensity) p-value: {p_rsnr:.2e}")

    return df


def explore_structural_possibility_space(V_pres, node_map, R, W, Eo_list):
    """
    Calculates a wide range of structural complexity metrics to find
    what triggers the 'Multi-K' strategy.
    """
    pres_idx = [node_map[v] for v in V_pres if v in node_map]
    if not pres_idx: return None

    # Identify all incident edges
    incident_e = []
    for idx in pres_idx:
        row = W[idx, :]
        cols = row.nonzero()[1] if sp.issparse(row) else np.flatnonzero(row)
        incident_e.extend(list(cols))
    
    unique_e = list(set(incident_e))
    if not unique_e: return None

    sizes = [len(Eo_list[i]) for i in unique_e]
    
    # Calculate Sender Roles (Gamma=2) for all known nodes
    # How many times was each preserved node a sender in the past?
    sender_counts = []
    for idx in pres_idx:
        col = R[:, idx]
        count = (col == 2).sum() if not sp.issparse(col) else (col == 2).nnz
        sender_counts.append(count)

    # --- THE PARAMETER SPACE ---
    return {
        # 1. Size Heterogeneity (Does a mix of big and small edges force Multi-K?)
        'size_cv': np.std(sizes) / np.mean(sizes) if np.mean(sizes) > 0 else 0,
        'size_range': np.max(sizes) - np.min(sizes),
        
        # 2. Role Concentration (Is there one clear 'Boss' or many equal nodes?)
        'role_gini': np.std(sender_counts) / (np.mean(sender_counts) + 1e-6),
        'max_role_weight': np.max(sender_counts),
        
        # 3. Neighborhood Diffusion (How many 'new' people does each node introduce?)
        'expansion_rate': len(set().union(*[Eo_list[i] for i in unique_e])) / len(pres_idx),
        
        # 4. Overlap Conflict (Jaccard-based logic)
        # (Using a simplified version for speed)
        'edge_per_node': len(unique_e) / len(pres_idx),
        
        # 5. Density
        'total_neighborhood_vol': np.sum(sizes)
    }

def run_parameter_exploration_corpus(summary_folder, splits, cfg):
    all_results = []
    experiment_type = cfg['experiments']['experiment_type']
    base_path = cfg['experiments'][experiment_type]['non_markov_P_Path']

    for trial_idx, (Eo, Em) in enumerate(splits):
        summary_path = os.path.join(summary_folder, f"summary_run_{trial_idx}.json")
        if not os.path.exists(summary_path): continue
        summary = load_summary_json(summary_path) 
        
        trial_dir = os.path.join(base_path, f"trial_00{trial_idx}")
        R = np.load(os.path.join(trial_dir, "R.npy"))
        W = np.load(os.path.join(trial_dir, "W.npy"))
        node_map = np.load(os.path.join(trial_dir, "node_map.npy"), allow_pickle=True).item()

        for edge_entry in summary['per_edge']:
            feats = explore_structural_possibility_space(
                edge_entry['preserved'], node_map, R, W, Eo
            )
            if feats:
                feats['h_beats_c'] = 1 if len(edge_entry['H_Ks']) > 1 else 0
                feats['em_id'] = tuple(sorted(edge_entry['em_nodes']))
                all_results.append(feats)

    df = pd.DataFrame(all_results)
    
    # 1. RELATIVIZE the entire space
    # For every metric, we see if the combo is 'High' or 'Low' for THAT edge
    metrics = [c for c in df.columns if c not in ['h_beats_c', 'em_id']]
    for m in metrics:
        df[f'{m}_rel'] = df.groupby('em_id')[m].transform(lambda x: x - x.mean())

    # 2. RANK POSSIBILITIES by Effect Size (Difference in Means / Std)
    ranking = []
    multi = df[df['h_beats_c'] == 1]
    single = df[df['h_beats_c'] == 0]
    
    for m in metrics:
        col = f'{m}_rel'
        diff = multi[col].mean() - single[col].mean()
        # Cohen's d (Standardized difference)
        pooled_std = np.sqrt((multi[col].std()**2 + single[col].std()**2) / 2)
        d = diff / pooled_std if pooled_std > 0 else 0
        ranking.append({'metric': m, 'effect_size_d': d, 'abs_d': abs(d)})

    rank_df = pd.DataFrame(ranking).sort_values('abs_d', ascending=False)
    
    print("\n" + "="*60)
    print("STRUCTURAL SPACE EXPLORATION: WHAT DRIVES MULTI-K?")
    print("Ranked by Effect Size (Cohen's d)")
    print("="*60)
    print(rank_df[['metric', 'effect_size_d']].to_string(index=False))
    
    return df, rank_df


def analyze_strategy_utility_correlation(df):
    """
    Analyzes the correlation between the choice of Multi-K strategy 
    and the success of Hyperwalk over the Clique model.
    """
    # 1. Ensure binary flags
    # strategy_flag: 1 if Multi-K, 0 if Single-K
    # success_flag: 1 if H_F1 > C_F1, 0 otherwise
    df['strategy_flag'] = df['is_multi_k'].astype(int)
    df['success_flag'] = (df['h_beats_c']).astype(int)

    # 2. Build Contingency Table
    # Rows: Was it a Combo?
    # Cols: Did it beat Clique?
    contingency = pd.crosstab(df['strategy_flag'], df['success_flag'])
    contingency = contingency.reindex(index=[0, 1], columns=[0, 1], fill_value=0)

    # 3. Statistical Metrics
    # Phi Coefficient (Correlation for two binary variables)
    phi_corr, _ = pearsonr(df['strategy_flag'], df['success_flag'])
    
    # Fisher's Exact Test (Significance of the association)
    odds_ratio, p_val = fisher_exact(contingency.values)

    # 4. Performance Gain Analysis
    # How much better is the gain when we use Multi-K?
    gain_stats = df.groupby('strategy_flag')['f1_gain'].agg(['mean', 'std', 'median'])

    print("\n" + "="*70)
    print("STRATEGY-UTILITY CORRELATION REPORT")
    print("Does choosing a Multi-K combo lead to beating the Clique model?")
    print("="*70)
    print("Contingency Table (Counts):")
    print("Rows: 0=Single-K, 1=Multi-K | Cols: 0=Tie/Loss, 1=H Wins")
    print(contingency)
    
    print(f"\nPhi Correlation: {phi_corr:.4f}")
    print(f"Odds Ratio:      {odds_ratio:.2f}")
    print(f"P-Value:         {p_val:.2e}")
    
    print("\nF1 Gain Over Clique (H_F1 - C_F1):")
    print(gain_stats)

    # 5. The "Causal Interpretation"
    win_rate_multi = contingency.iloc[1, 1] / contingency.iloc[1, :].sum()
    win_rate_single = contingency.iloc[0, 1] / contingency.iloc[0, :].sum()
    
    print("\n--- Summary of Evidence ---")
    print(f"Win Rate with Multi-K:  {win_rate_multi:.2%}")
    print(f"Win Rate with Single-K: {win_rate_single:.2%}")
    
    if p_val < 0.05 and win_rate_multi > win_rate_single:
        print(f"\nCONCLUSION: STRATEGIC JUSTIFICATION PROVEN.")
        print(f"Using a Multi-K combo increases the probability of beating Clique by {win_rate_multi - win_rate_single:.1%}.")
    else:
        print("\nCONCLUSION: NO STRATEGIC JUSTIFICATION.")
        print("The decision to use Multi-K does not improve the odds of beating the Clique model.")

    return contingency, phi_corr





import json
import numpy as np
from collections import Counter
from tqdm import tqdm
from typing import List, Dict, Any

# ==============================================================================
# 1. STATISTICAL ENGINE (Re-implementing the internal logic)
# ==============================================================================

def _bootstrap_ci_mean(data, alpha=0.05, n_boot=3000, seed=42):
    if len(data) == 0: return np.nan, np.nan
    rng = np.random.default_rng(seed)
    boot_means = [np.mean(rng.choice(data, size=len(data), replace=True)) for _ in range(n_boot)]
    return float(np.quantile(boot_means, alpha / 2)), float(np.quantile(boot_means, 1 - alpha / 2))

def _wilson_ci_for_rate(k, n):
    if n == 0: return (np.nan, np.nan)
    z = 1.96
    p = k / n
    denom = 1 + z**2 / n
    center = (p + z**2 / (2 * n)) / denom
    half = (z / denom) * np.sqrt((p * (1 - p) / n) + (z**2 / (4 * n**2)))
    return max(0.0, center - half), min(1.0, center + half)

def _estimate_size_or_power(D, ci_func, B=3000, alpha_nominal=0.05, seed_local=42, shift=0.0):
    n = len(D)
    if n == 0: return {"rate": np.nan}
    D_arr = np.asarray(D, dtype=float)
    rng = np.random.default_rng(seed_local)
    rejections = 0
    for _ in range(B):
        idx = rng.integers(0, n, size=n)
        sample = D_arr[idx]
        signs = rng.choice([-1.0, 1.0], size=n)
        draw = signs * sample + shift
        lo, hi = ci_func(draw, alpha=alpha_nominal)
        if not (lo <= 0.0 <= hi):
            rejections += 1
    return {"rate": rejections / B, "rate_CI_95": _wilson_ci_for_rate(rejections, B)}

# ==============================================================================
# 2. LOAD AND AGGREGATE FUNCTION
# ==============================================================================

import json
import numpy as np
from collections import Counter
from tqdm import tqdm # Ensure tqdm is imported

def compute_corpus_summary(summary_folder: str, stats_mode="full"):
    """
    Loads all summary_run_#.json files and computes a global statistical summary.
    """
    all_per_edge = []
    
    # List files
    files = [f for f in os.listdir(summary_folder) if f.startswith("summary_run_") and f.endswith(".json")]
    print(f"Found {len(files)} summary files in {summary_folder}")

    # --- MODIFICATION 1: Enhanced Loading Progress ---
    # We assign the tqdm object to a variable 'pbar' so we can update the description/postfix
    with tqdm(files, desc="Loading Summaries") as pbar:
        for filename in pbar:
            with open(os.path.join(summary_folder, filename), 'r') as f:
                data = json.load(f)
                all_per_edge.extend(data['per_edge'])
            
            # Update the progress bar to show how many samples have been accumulated so far
            pbar.set_postfix({"total_samples": len(all_per_edge)})

    print(f"Total hyperedge samples in corpus: {len(all_per_edge)}")

    # ---------------- 3. Metrics Aggregation ----------------
    print("Aggregating metrics...") # Progress indicator
    
    def _safe_mean(xs):
        return float(np.mean(xs)) if len(xs) > 0 else 0.0
    
    # Extract metric lists
    H_f1 = [r["H_f1"] for r in all_per_edge]
    C_f1 = [r["C_f1"] for r in all_per_edge]
    D_f1 = [h - c for h, c in zip(H_f1, C_f1)]
    
    H_hits = [r["H_hits"] for r in all_per_edge]
    C_hits = [r["C_hits"] for r in all_per_edge]
    
    # K usage histograms
    H_K_list = [k for r in all_per_edge for k in r["H_Ks"]]
    C_K_list = [k for r in all_per_edge for k in r["C_Ks"]]
    H_K_hist = dict(sorted(Counter(H_K_list).items()))
    C_K_hist = dict(sorted(Counter(C_K_list).items()))

    # Global Calculations
    h_macro_f1 = _safe_mean(H_f1)
    c_macro_f1 = _safe_mean(C_f1)
    
    total_m_true = sum(r["m_true"] for r in all_per_edge)
    h_micro_f1 = sum(H_hits) / total_m_true if total_m_true > 0 else 0.0
    c_micro_f1 = sum(C_hits) / total_m_true if total_m_true > 0 else 0.0

    summary = {
        "n_samples": len(all_per_edge),
        "Hyperwalk": {
            "macro_f1": h_macro_f1,
            "micro_f1": h_micro_f1,
            "hits_total": int(sum(H_hits)),
            "best_K_hist": H_K_hist
        },
        "Clique": {
            "macro_f1": c_macro_f1,
            "micro_f1": c_micro_f1,
            "hits_total": int(sum(C_hits)),
            "best_K_hist": C_K_hist
        },
        "Difference (H - C)": {
            "mean_f1_diff": float(np.mean(D_f1)),
            "win_rate_f1": sum(h > c for h, c in zip(H_f1, C_f1)) / len(all_per_edge)
        }
    }

    # ---------------- 4. Statistical Suite ----------------
    if stats_mode == "full":
        print("-" * 30)
        print("Starting Statistical Suite...")
        
        # Note: Since _bootstrap_ci_mean is likely a single function call, 
        # we can't add a progress bar *inside* it without modifying that function directly.
        # We print immediately before it runs.
        print(">> [1/3] Running Bootstrap Confidence Interval (n=3000)...")
        summary["Difference (H - C)"]["f1_ci_95"] = _bootstrap_ci_mean(D_f1)
        """
        print(">> [2/3] Running Size Check (Calibration)...")
        summary["size_check"] = _estimate_size_or_power(D_f1, _bootstrap_ci_mean, shift=0.0)

        print(">> [3/3] Running Power Probes (Effect Sensitivity)...")
        power_results = {}
        
        
        # --- MODIFICATION 2: Progress Bar for Power Probes ---
        effects = [0.02, 0.05, 0.10]
        # We wrap the loop in tqdm to see progress through the 3 probes
        for effect in tqdm(effects, desc="Power Probes"):
            power_results[str(effect)] = _estimate_size_or_power(D_f1, _bootstrap_ci_mean, shift=effect)
            
        summary["power_probe"] = power_results
        """
    # ---------------- 5. Print Results ----------------
    print("\n" + "="*60)
    print("CORPUS GLOBAL SUMMARY REPORT")
    print("="*60)
    print(f"Hyperwalk Macro F1: {h_macro_f1:.4f}")
    print(f"Clique    Macro F1: {c_macro_f1:.4f}")
    print(f"Mean Difference:    {summary['Difference (H - C)']['mean_f1_diff']:.4f}")
    if "f1_ci_95" in summary["Difference (H - C)"]:
        ci = summary["Difference (H - C)"]["f1_ci_95"]
        print(f"95% Bootstrap CI:   [{ci[0]:.4f}, {ci[1]:.4f}]")
    
    print(f"Win Rate (H > C):   {summary['Difference (H - C)']['win_rate_f1']:.2%}")
    
    if "size_check" in summary:
        sc = summary["size_check"]
        print(f"Size Check Alpha:   {sc['rate']:.4f} (Expected ~0.05)")

    return summary




def plot_corpus_degree_distribution(cfg: dict, dataset_name: str, input_dir: str):
    """
    Plots the raw degree distribution of ALL nodes across the corpus based on W.
    - Linear Scale.
    - Shows the 95th Percentile (Top 5% Hub Threshold).
    - Forces a window pop-up (GUI) to display the plot.
    """
    # 1. Load the Hypergraph using your custom loader
    # Note: We use the function argument 'dataset_name' instead of cfg to ensure loop compatibility
    try:
        hypergraph_data, R, W, edge_role_mapping, node_map, edge_ID_mapping = create_hypergraph(
            input_dir, dataset_name, cfg
        )
        # Unpack based on your structure (H, R, W, mappings...)
        H = hypergraph_data[0]  # Assuming H is the first element
        print('H',H)
        print(f"   -> Hypergraph loaded with {H.num_nodes} nodes and {H.num_edges} hyperedges.") 
    except Exception as e:
        print(f"CRITICAL ERROR: Could not load hypergraph. {e}")
        return None
    
    # 2. Calculate Degrees
    # xgi/networkx degree returns a Dict or Dict-like object
    degrees = np.array(list(H.degree().values()))
    
    if len(degrees) == 0:
        print("Error: Hypergraph has no nodes/degrees.")
        return

    # 3. Calculate Statistics
    mean_deg = np.mean(degrees)
    median_deg = np.median(degrees)
    hub_threshold = np.percentile(degrees, 95)
    max_deg = np.max(degrees)

    print(f"   -> Mean: {mean_deg:.2f}, Median: {median_deg}, 95th%: {hub_threshold}, Max: {max_deg}")

    # 4. Plotting
    plt.figure(figsize=(10, 6))
    
    # Histogram/KDE
    sns.histplot(degrees, bins=50, kde=True, color='blue', alpha=0.6, label='Node Degrees')
    
    # Mark Thresholds
    plt.axvline(x=hub_threshold, color='red', linestyle='--', linewidth=2, label=f'95th Percentile ({int(hub_threshold)})')
    plt.axvline(x=mean_deg, color='green', linestyle=':', linewidth=2, label=f'Mean ({mean_deg:.1f})')

    # Formatting
    plt.title(f"Degree Distribution: {dataset_name}", fontsize=14, fontweight='bold')
    plt.xlabel("Node Degree (k)")
    plt.ylabel("Count / Density")
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # Optional: Log-Log Inset for Power Law visualization
    # This helps see if it's scale-free
    plt.xlabel("Node Degree")
    plt.ylabel("Count (Log Scale)")
    plt.title(f"Degree Distribution (Log-Log): {dataset_name}")

    plt.tight_layout()
    plt.show()  # Force GUI window pop-up
from scipy.stats import pearsonr
from collections import defaultdict
from tqdm import tqdm

def analyze_k_selection_vs_hub_density(summary_folder: str, cfg: dict, dataset_name: str, base_path= str, size_bins: List[List]=None):
    """
    Analyzes if the selection of 'K' (Diffusion Steps) is correlated with 
    the presence of Hubs in the target missing set, broken down by Edge Size bins.
    
    ROBUST FIX: Correctly parses trial IDs (0-9) from filenames like 'summary_run_615_...'.
    """
    
    # --- Configuration & Paths ---
    base_path = os.path.join(base_path, dataset_name)

    # Define Size Bins (Min inclusive, Max exclusive)
    if size_bins is None:
        size_bins = [(0,999)]
    
    if not os.path.exists(base_path):
        print(f"CRITICAL ERROR: Base path for matrices does not exist: {base_path}")
        return None

    # --- Step 1: Robust File Grouping ---
    files_by_trial = defaultdict(list)
    all_files = [f for f in os.listdir(summary_folder) if f.startswith("summary_run_") and f.endswith(".json")]
    
    # REGEX UPDATE: Capture exactly ONE digit (the trial ID 0-9)
    # This ignores any subsequent digits (like start/end sizes) that might be attached.
    name_pattern = re.compile(r"summary_run_(\d)")

    print(f"Found {len(all_files)} summary files. Grouping by Trial (0-9)...")
    
    for fname in all_files:
        match = name_pattern.search(fname)
        if match:
            t_idx = int(match.group(1))
            files_by_trial[t_idx].append(fname)
        else:
            print(f"Skipping malformed filename: {fname}")
            
    # Container: bin_label -> list of records
    binned_data = {f"{b[0]}-{b[1]}": [] for b in size_bins}

    # --- Step 2: Data Collection ---
    sorted_trials = sorted(files_by_trial.keys())
    
    with tqdm(sorted_trials, desc="Mining K-Hub Correlations") as pbar:
        for trial_idx in pbar:
            trial_files = files_by_trial[trial_idx]

            # A. Load Trial Matrices (Once per trial)
            possible_names = [f"trial_{trial_idx:03d}", f"trial_00{trial_idx}", f"trial_{trial_idx}"]
            trial_dir = None
            for name in possible_names:
                candidate = os.path.join(base_path, name)
                if os.path.exists(candidate):
                    trial_dir = candidate
                    break
            
            if trial_dir is None:
                print(f"Warning: Matrix folder for Trial {trial_idx} not found. Skipping files.")
                continue

            try:
                W = np.load(os.path.join(trial_dir, "W.npy"))
                node_map = np.load(os.path.join(trial_dir, "node_map.npy"), allow_pickle=True).item()
            except Exception as e:
                print(f"Error loading matrices for Trial {trial_idx}: {e}")
                continue

            # B. Define Hubs for this Trial
            # Calculate degrees
            deg_v = np.asarray(W.sum(axis=1), dtype=float).ravel()
            if len(deg_v) == 0: continue
            
            # Use 95th Percentile as Hub Definition
            d_95 = np.percentile(deg_v, 95)
            hub_ids_trial = {idx for node, idx in node_map.items() if deg_v[idx] >= d_95}

            # C. Process Files
            for filename in trial_files:
                fpath = os.path.join(summary_folder, filename)
                try:
                    with open(fpath, 'r') as f:
                        summary_data = json.load(f)
                except Exception:
                    continue

                if 'per_edge' not in summary_data: continue

                # D. Process Edges
                for edge in summary_data['per_edge']:
                    if 'em_nodes' not in edge: continue
                    
                    # 1. Determine Bin
                    edge_size = len(edge['em_nodes'])
                    target_bin = None
                    for (low, high) in size_bins:
                        if low <= edge_size < high:
                            target_bin = f"{low}-{high}"
                            break
                    if not target_bin: continue

                    # 2. Identify Target Nodes (Missing Set)
                    targets = []
                    if 'missing' in edge:
                        targets = edge['missing']
                    elif 'preserved' in edge:
                        targets = list(set(edge['em_nodes']) - set(edge['preserved']))
                    
                    if not targets: continue

                    # 3. Calculate Hub Density in Target Set
                    hub_count = 0
                    for t_node in targets:
                        tid = node_map.get(t_node)
                        if tid is None and str(t_node) in node_map:
                            tid = node_map[str(t_node)]
                        
                        if tid in hub_ids_trial:
                            hub_count += 1
                    
                    hub_density = hub_count / len(targets)

                    # 4. Analyze K Selection
                    ks = edge.get('H_Ks', [])
                    if not ks: continue
                    
                    min_k = min(ks)
                    max_k = max(ks)
                    
                    uses_short = any(k <= 2 for k in ks)
                    uses_long = any(k >= 10 for k in ks)

                    binned_data[target_bin].append({
                        "hub_density": hub_density,
                        "min_k": min_k,
                        "max_k": max_k,
                        "uses_short": uses_short,
                        "uses_long": uses_long,
                        "is_multi": len(ks) > 1
                    })

    # --- Step 3: Reporting per Bin ---
    print("\n" + "="*80)
    print("MULTI-K vs. HUB DENSITY: ANALYSIS BY EDGE SIZE")
    print("="*80)

    for bin_label, data in binned_data.items():
        if not data:
            print(f"\nBin [{bin_label}]: No data found.")
            continue

        df = pd.DataFrame(data)
        
        # Categorize
        def categorize(density):
            if density == 0.0: return "Pure Structural (0% Hubs)"
            if density < 0.5:  return "Mixed (<50% Hubs)"
            return "Hub-Dominant (>50% Hubs)"

        df['category'] = df['hub_density'].apply(categorize)

        print(f"\n>>> SIZE BIN [{bin_label}] (N={len(df)})")
        print("-" * 80)

        # Group Statistics
        grouped = df.groupby('category').agg({
            'min_k': 'mean',
            'max_k': 'mean',
            'uses_short': 'mean',
            'uses_long': 'mean',
            'is_multi': 'count'
        }).rename(columns={'is_multi': 'count'})

        # Print Table
        print(f"{'Target Category':<25} | {'Count':<6} | {'AvgMinK':<7} | {'AvgMaxK':<7} | {'Short%':<6} | {'Long%':<6}")
        print("-" * 80)
        
        order = ["Hub-Dominant (>50% Hubs)", "Mixed (<50% Hubs)", "Pure Structural (0% Hubs)"]
        for cat in order:
            if cat in grouped.index:
                row = grouped.loc[cat]
                print(f"{cat:<25} | {int(row['count']):<6} | {row['min_k']:<7.2f} | {row['max_k']:<7.2f} | {row['uses_short']:.0%}   | {row['uses_long']:.0%}")

        # Correlation
        if len(df) > 5 and df['hub_density'].std() > 0:
            corr_min, p_min = pearsonr(df['hub_density'], df['min_k'])
            corr_max, p_max = pearsonr(df['hub_density'], df['max_k'])
            
            print("-" * 80)
            print(f"Correlation (Hub Density vs Min K): r={corr_min:+.3f} (p={p_min:.1e})")
            
            if corr_min < -0.1 and p_min < 0.05:
                print(">> INTERPRETATION: More Hubs -> Shorter Walks (As Expected)")
            elif corr_min > 0.1 and p_min < 0.05:
                print(">> INTERPRETATION: More Hubs -> Longer Walks (Unexpected)")
            else:
                print(">> INTERPRETATION: No significant linear correlation.")
        else:
            print("\n(Insufficient variance for correlation analysis)")

    print("\n" + "="*80)
    return binned_data
from scipy.stats import ttest_ind
from collections import defaultdict
from tqdm import tqdm

def analyze_single_vs_multi_k_impact(summary_folder: str, cfg: dict):
    """
    Splits edges into 'Single-K' and 'Multi-K' strategies within specific Size Bins.
    Compares F1, Target Hub Density, and Single-K choices.
    
    ROBUST FIX: Correctly parses trial IDs (0-9) from filenames like 'summary_run_615_...'.
    """
    
    # --- Configuration & Paths ---
    experiment_type = cfg['experiments']['experiment_type']
    base_path = cfg['experiments'][experiment_type]['non_markov_P_Path']
    
    # Define Size Bins
    size_bins = [
        (3, 10),
        (10, 20),
        (20, 31)
    ]
    
    if not os.path.exists(base_path):
        print(f"CRITICAL ERROR: Base path for matrices does not exist: {base_path}")
        return None

    # --- Step 1: Robust File Grouping ---
    files_by_trial = defaultdict(list)
    all_files = [f for f in os.listdir(summary_folder) if f.startswith("summary_run_") and f.endswith(".json")]
    
    # REGEX UPDATE: Capture exactly ONE digit (the trial ID 0-9)
    # This ignores any subsequent digits that might be part of the size limit (e.g., '15' in '615')
    name_pattern = re.compile(r"summary_run_(\d)")
    
    print(f"Found {len(all_files)} summary files. Grouping by Trial (0-9)...")
    
    for fname in all_files:
        match = name_pattern.search(fname)
        if match:
            t_idx = int(match.group(1))
            files_by_trial[t_idx].append(fname)
        else:
            print(f"Skipping malformed filename: {fname}")
            
    # Container: bin_label -> list of records
    binned_data = {f"{b[0]}-{b[1]}": [] for b in size_bins}

    # --- Step 2: Data Collection ---
    sorted_trials = sorted(files_by_trial.keys())
    
    with tqdm(sorted_trials, desc="Analyzing Strategies") as pbar:
        for trial_idx in pbar:
            trial_files = files_by_trial[trial_idx]
            
            # A. Load Trial Matrices (Once per trial)
            possible_names = [f"trial_{trial_idx:03d}", f"trial_00{trial_idx}", f"trial_{trial_idx}"]
            trial_dir = None
            for name in possible_names:
                candidate = os.path.join(base_path, name)
                if os.path.exists(candidate):
                    trial_dir = candidate
                    break
            
            if trial_dir is None:
                print(f"Warning: Matrix folder for Trial {trial_idx} not found. Skipping files.")
                continue

            try:
                W = np.load(os.path.join(trial_dir, "W.npy"))
                node_map = np.load(os.path.join(trial_dir, "node_map.npy"), allow_pickle=True).item()
            except Exception as e:
                print(f"Error loading matrices for Trial {trial_idx}: {e}")
                continue

            # B. Define Hubs
            deg_v = np.asarray(W.sum(axis=1), dtype=float).ravel()
            if len(deg_v) == 0: continue
            d_95 = np.percentile(deg_v, 95)
            hub_ids = {idx for node, idx in node_map.items() if deg_v[idx] >= d_95}

            # C. Process Files
            for filename in trial_files:
                fpath = os.path.join(summary_folder, filename)
                try:
                    with open(fpath, 'r') as f:
                        summary_data = json.load(f)
                except Exception:
                    continue

                if 'per_edge' not in summary_data: continue

                # D. Process Edges
                for edge in summary_data['per_edge']:
                    if 'H_Ks' not in edge: continue
                    if 'em_nodes' not in edge: continue
                    
                    # 1. Determine Bin
                    edge_size = len(edge['em_nodes'])
                    target_bin = None
                    for (low, high) in size_bins:
                        if low <= edge_size < high:
                            target_bin = f"{low}-{high}"
                            break
                    if not target_bin: continue

                    ks = edge['H_Ks']
                    strategy = "Single-K" if len(ks) == 1 else "Multi-K"
                    f1 = edge.get('H_f1', 0.0)
                    
                    # 2. Hub Density of Targets
                    targets = []
                    if 'missing' in edge: targets = edge['missing']
                    elif 'preserved' in edge:
                        targets = list(set(edge['em_nodes']) - set(edge['preserved']))
                    
                    hub_density = 0.0
                    if targets:
                        hub_count = 0
                        for t_node in targets:
                            tid = node_map.get(t_node)
                            if tid is None and str(t_node) in node_map:
                                tid = node_map[str(t_node)]
                            if tid in hub_ids:
                                hub_count += 1
                        hub_density = hub_count / len(targets)

                    # Store
                    binned_data[target_bin].append({
                        "strategy": strategy,
                        "num_k": len(ks),
                        "ks": tuple(ks),
                        "f1": f1,
                        "hub_density": hub_density
                    })

    # --- Step 3: Reporting per Bin ---
    print("\n" + "="*80)
    print("SINGLE-K vs. MULTI-K IMPACT: ANALYSIS BY EDGE SIZE")
    print("="*80)

    for bin_label, data in binned_data.items():
        if not data:
            print(f"\nBin [{bin_label}]: No data found.")
            continue
            
        df = pd.DataFrame(data)
        single = df[df['strategy'] == "Single-K"]
        multi = df[df['strategy'] == "Multi-K"]
        
        n_single = len(single)
        n_multi = len(multi)
        total = len(df)
        
        print(f"\n>>> SIZE BIN [{bin_label}] (Total Edges: {total})")
        print("-" * 80)
        
        if n_single == 0 or n_multi == 0:
            print(f"   Insufficient data split: Single={n_single}, Multi={n_multi}")
            continue

        # 1. Prevalence
        print(f"   Prevalence: Single-K: {n_single/total:.1%} | Multi-K: {n_multi/total:.1%}")

        # 2. Performance (F1)
        m_f1_s = single['f1'].mean()
        m_f1_m = multi['f1'].mean()
        t_f1, p_f1 = ttest_ind(single['f1'], multi['f1'], equal_var=False)
        sig_f1 = "**" if p_f1 < 0.01 else ("*" if p_f1 < 0.05 else "")
        
        print(f"   Mean F1:    Single: {m_f1_s:.4f}  | Multi: {m_f1_m:.4f}  | p={p_f1:.1e} {sig_f1}")
        
        # 3. Hub Density
        m_hub_s = single['hub_density'].mean()
        m_hub_m = multi['hub_density'].mean()
        t_hub, p_hub = ttest_ind(single['hub_density'], multi['hub_density'], equal_var=False)
        sig_hub = "**" if p_hub < 0.01 else ("*" if p_hub < 0.05 else "")
        
        print(f"   Hub Dens:   Single: {m_hub_s:.1%}     | Multi: {m_hub_m:.1%}     | p={p_hub:.1e} {sig_hub}")

        # 4. Single-K Breakdown (Short vs Long)
        single_values = single['ks'].apply(lambda x: x[0])
        short_use = (single_values <= 5).sum()
        long_use = (single_values > 5).sum()
        pct_short = short_use / len(single) if len(single) > 0 else 0
        
        print(f"   Single-K Split: {pct_short:.0%} Short (<=5) vs {1-pct_short:.0%} Long (>5)")
        
        # Interpretation Snippet
        if p_f1 < 0.05 and m_f1_m > m_f1_s:
            print("   >> RESULT: Multi-K significantly improves F1 for this size.")
        elif p_f1 < 0.05 and m_f1_s > m_f1_m:
            print("   >> RESULT: Single-K is actually better here (Overfitting risk in Multi?)")
            
        if p_hub < 0.05 and m_hub_s > m_hub_m:
            print("   >> DRIVER: Single-K correlates with higher Hub density (Easy targets).")

    print("\n" + "="*80)
    return binned_data

import os
import re
import json
import numpy as np
import pandas as pd
from scipy.stats import ttest_ind
from collections import defaultdict
from tqdm import tqdm

def analyze_structural_drivers_of_multi_k(summary_folder: str, cfg: dict, dataset_name: str, base_path: str, size_bins: List[List]=None):
    """
    Investigates structural differences (Context Heterogeneity) driving Multi-K vs Single-K.
    Includes robust diagnostic counters and fallback node mapping to prevent data loss.
    """
    

    # Define Size Bins (Min inclusive, Max exclusive)
    if size_bins is None:
        size_bins = [(0,999)]
    if not os.path.exists(base_path):
        print(f"CRITICAL ERROR: Base path for matrices does not exist: {base_path}")
        return None

    # --- Step 1: Robust File Grouping ---
    files_by_trial = defaultdict(list)
    all_files = [f for f in os.listdir(summary_folder) if f.startswith("summary_run_") and f.endswith(".json")]
    
    # Regex to capture exactly ONE digit (the trial ID 0-9) immediately after summary_run_
    name_pattern = re.compile(r"summary_run_(\d)")

    for fname in all_files:
        match = name_pattern.search(fname)
        if match:
            t_idx = int(match.group(1))
            files_by_trial[t_idx].append(fname)

    # Container: bin_label -> list of records
    binned_data = {f"{b[0]}-{b[1]}": [] for b in size_bins}

    # --- DIAGNOSTIC COUNTERS ---
    debug_counts = {
        "total_edges": 0,
        "skipped_no_hks": 0,
        "skipped_bin_mismatch": 0,
        "skipped_empty_preserved": 0,
        "skipped_map_failure": 0,
        "success": 0
    }

    print(f"Processing {len(all_files)} files across {len(files_by_trial)} trials...")
    
    sorted_trials = sorted(files_by_trial.keys())
    
    with tqdm(sorted_trials, desc="Processing Trials") as pbar:
        for trial_idx in pbar:
            trial_files = files_by_trial[trial_idx]
            
            # A. Load Trial Matrices (Once per trial)
            # We look for folders like 'trial_006', 'trial_6', 'trial_06'
            possible_names = [f"trial_{trial_idx:03d}", f"trial_00{trial_idx}", f"trial_{trial_idx}"]
            
            # Find the first valid directory path
            trial_dir = next((os.path.join(base_path, n) for n in possible_names if os.path.exists(os.path.join(base_path, n))), None)
            
            if not trial_dir:
                continue

            try:
                W = np.load(os.path.join(trial_dir, "W.npy"))
                all_degs = np.asarray(W.sum(axis=1), dtype=float).ravel()
                node_map = np.load(os.path.join(trial_dir, "node_map.npy"), allow_pickle=True).item()
            except Exception:
                continue

            # B. Process all summaries for this trial
            for filename in trial_files:
                fpath = os.path.join(summary_folder, filename)
                try:
                    with open(fpath, 'r') as f:
                        summary_data = json.load(f)
                except Exception:
                    continue

                if 'per_edge' not in summary_data: continue

                # C. Analyze Each Edge
                for edge in summary_data['per_edge']:
                    debug_counts["total_edges"] += 1

                    if 'H_Ks' not in edge: 
                        debug_counts["skipped_no_hks"] += 1
                        continue
                    if 'em_nodes' not in edge: continue

                    # 1. Determine Edge Size & Bin
                    edge_size = len(edge['em_nodes'])
                    
                    target_bin = None
                    for (low, high) in size_bins:
                        if low <= edge_size < high:
                            target_bin = f"{low}-{high}"
                            break
                    
                    if not target_bin: 
                        debug_counts["skipped_bin_mismatch"] += 1
                        continue

                    # 2. Strategy
                    ks = edge['H_Ks']
                    strategy = "Single-K" if len(ks) == 1 else "Multi-K"

                    # 3. Context Nodes Check
                    context_nodes = edge.get('preserved', [])
                    if not context_nodes: 
                        debug_counts["skipped_empty_preserved"] += 1
                        continue

                    # 4. Context Degrees with Robust Mapping
                    context_degs = []
                    for node in context_nodes:
                        # Robust Lookup: Try raw, try str, try int
                        tid = node_map.get(node)
                        if tid is None: tid = node_map.get(str(node))
                        if tid is None: tid = node_map.get(int(node)) if str(node).isdigit() else None
                        
                        if tid is not None:
                            context_degs.append(all_degs[tid])

                    if not context_degs: 
                        debug_counts["skipped_map_failure"] += 1
                        continue

                    # 5. Calculate Metrics & Save
                    c_mean = np.mean(context_degs)
                    c_std = np.std(context_degs)
                    c_cv = (c_std / c_mean) if c_mean > 0 else 0.0

                    binned_data[target_bin].append({
                        "strategy": strategy,
                        "ctx_mean": c_mean,
                        "ctx_std": c_std,
                        "ctx_cv": c_cv
                    })
                    debug_counts["success"] += 1

    # --- REPORTING ---
    print("\n" + "="*80)
    print("DIAGNOSTIC REPORT")
    print("="*80)
    print(f"Total Edges Seen:      {debug_counts['total_edges']}")
    print(f"Skipped (No H_Ks):     {debug_counts['skipped_no_hks']}")
    print(f"Skipped (Size Bin):    {debug_counts['skipped_bin_mismatch']}")
    print(f"Skipped (Empty Pres):  {debug_counts['skipped_empty_preserved']}  <-- If High, masking is too aggressive")
    print(f"Skipped (Map Fail):    {debug_counts['skipped_map_failure']}      <-- If High, node IDs mismatch")
    print(f"Successfully Added:    {debug_counts['success']}")
    print("="*80)

    print("\n" + "="*80)
    print("STRUCTURAL DRIVERS OF MULTI-K: ANALYSIS BY EDGE SIZE")
    print("="*80)

    for bin_label, data in binned_data.items():
        if not data:
            print(f"\nBin [{bin_label}]: No data found.")
            continue
            
        df = pd.DataFrame(data)
        single = df[df['strategy'] == "Single-K"]
        multi = df[df['strategy'] == "Multi-K"]
        
        n_single = len(single)
        n_multi = len(multi)
        
        print(f"\n>>> SIZE BIN [{bin_label}] (N={len(df)} | S={n_single}, M={n_multi})")
        print("-" * 80)
        
        if n_single < 2 or n_multi < 2:
            print("   Not enough samples for T-Test.")
            continue

        def report_metric(col, title):
            m_s = single[col].mean()
            m_m = multi[col].mean()
            
            # Welch's t-test (equal_var=False)
            t, p = ttest_ind(single[col], multi[col], equal_var=False)
            
            sig = "**" if p < 0.01 else ("*" if p < 0.05 else "")
            
            diff = m_m - m_s
            note = ""
            if p < 0.05:
                if diff > 0: note = "(Multi is higher)"
                else:        note = "(Single is higher)"
            
            print(f"{title:<20} | S: {m_s:<8.2f} | M: {m_m:<8.2f} | p={p:.1e} {sig:<3} {note}")

        report_metric("ctx_mean", "Mean Degree")
        report_metric("ctx_std", "Heterogeneity (Std)")
        report_metric("ctx_cv", "Coeff. Variation")

    print("\n" + "="*80)
    return binned_data



from datetime import datetime

def write_comprehensive_report(struct_data, hub_data, impact_data, output_file="Multi_K_Report.txt"):
    """
    Synthesizes results from Structure, Hub, and Impact analyses into a single 
    scientific report grouped by edge size.
    
    Args:
        struct_data (dict): Result from analyze_structural_drivers_of_multi_k
        hub_data (dict): Result from analyze_k_selection_vs_hub_density
        impact_data (dict): Result from analyze_single_vs_multi_k_impact
        output_file (str): Path to save the report.
    """
    
    # Define the bins we expect
    bins = ["3-10", "10-20", "20-31"]
    
    lines = []
    lines.append("=" * 80)
    lines.append(f"HYPER-DYNAMICS: MULTI-K STRATEGY COMPREHENSIVE REPORT")
    lines.append(f"Generated on: {datetime.now().strftime('%Y-%m-%d %H:%M')}")
    lines.append("=" * 80)
    lines.append("\n")

    # --- HELPER: Safe Stats ---
    def get_stats(data_list, group_col, target_col, group_a="Single-K", group_b="Multi-K"):
        """Returns mean_a, mean_b, p_value, and significance string."""
        if not data_list: return 0, 0, 1.0, "N/A"
        df = pd.DataFrame(data_list)
        if df.empty or group_col not in df.columns: return 0, 0, 1.0, "N/A"
        
        a = df[df[group_col] == group_a][target_col]
        b = df[df[group_col] == group_b][target_col]
        
        if len(a) < 2 or len(b) < 2: return a.mean(), b.mean(), 1.0, "ns"
        
        t, p = ttest_ind(a, b, equal_var=False)
        sig = "**" if p < 0.01 else ("*" if p < 0.05 else "ns")
        return a.mean(), b.mean(), p, sig

    # --- SECTION 1: GLOBAL PREVALENCE ---
    lines.append("1. GLOBAL STRATEGY PREVALENCE")
    lines.append("-" * 80)
    total_edges = 0
    total_multi = 0
    
    # Aggregate from impact_data as it contains the basic split
    for bin_label in bins:
        data = impact_data.get(bin_label, [])
        if not data: continue
        n = len(data)
        n_multi = sum(1 for d in data if d['strategy'] == "Multi-K")
        total_edges += n
        total_multi += n_multi
        lines.append(f"   Bin {bin_label:<6}: {n_multi}/{n} edges used Multi-K ({n_multi/n:.1%})")
    
    if total_edges > 0:
        lines.append(f"\n   OVERALL: {total_multi}/{total_edges} edges ({total_multi/total_edges:.1%}) required Multi-K.")
    lines.append("\n")

    # --- SECTION 2: BIN-WISE DEEP DIVE ---
    lines.append("2. DETAILED ANALYSIS BY SIZE BIN")
    lines.append("=" * 80)

    for bin_label in bins:
        lines.append(f"\n>>> SIZE BIN [{bin_label}]")
        lines.append("-" * 40)
        
        # 1. Structural Drivers (Context Heterogeneity)
        s_data = struct_data.get(bin_label, [])
        lines.append("   A. STRUCTURAL DRIVERS (Context Heterogeneity):")
        if s_data:
            m_s, m_m, p, sig = get_stats(s_data, 'strategy', 'ctx_cv')
            lines.append(f"      - CV (Single): {m_s:.3f} | CV (Multi): {m_m:.3f}")
            lines.append(f"      - Diff Sig:    p={p:.1e} ({sig})")
            if p < 0.05 and m_m > m_s:
                lines.append("      -> INTERP: Multi-K is driven by HETEROGENEOUS contexts (mix of Hubs/Leaves).")
            elif p < 0.05 and m_s > m_m:
                lines.append("      -> INTERP: Single-K works for heterogeneous contexts; Multi needed for uniform ones.")
            else:
                lines.append("      -> INTERP: No structural difference detected.")
        else:
            lines.append("      (No Data)")

        # 2. Hub Correlation (When do we select K?)
        h_data = hub_data.get(bin_label, [])
        lines.append("\n   B. HUB DENSITY & K-SELECTION:")
        if h_data:
            df_h = pd.DataFrame(h_data)
            if len(df_h) > 5 and df_h['hub_density'].std() > 0:
                r, p_corr = pearsonr(df_h['hub_density'], df_h['min_k'])
                sig_corr = "**" if p_corr < 0.01 else ("*" if p_corr < 0.05 else "ns")
                lines.append(f"      - Corr(Hubs, Min_K): r={r:+.3f} (p={p_corr:.1e} {sig_corr})")
                
                if r < -0.1 and p_corr < 0.05:
                    lines.append("      -> INTERP: More Hubs = Shorter Walks (Efficient detection).")
                elif r > 0.1 and p_corr < 0.05:
                    lines.append("      -> INTERP: More Hubs = Longer Walks (Unexpected).")
                else:
                    lines.append("      -> INTERP: K-selection is independent of Hub presence.")
            else:
                lines.append("      (Insufficient variance for correlation)")
        else:
             lines.append("      (No Data)")

        # 3. Impact & Performance
        i_data = impact_data.get(bin_label, [])
        lines.append("\n   C. STRATEGY IMPACT (F1 Score):")
        if i_data:
            m_s, m_m, p, sig = get_stats(i_data, 'strategy', 'f1')
            lines.append(f"      - F1 (Single): {m_s:.4f} | F1 (Multi): {m_m:.4f}")
            lines.append(f"      - Diff Sig:    p={p:.1e} ({sig})")
            
            if p < 0.05 and m_m > m_s:
                lines.append("      -> VERDICT: COMPLEXITY PAYS OFF. Multi-K significantly improves recovery.")
            elif p < 0.05 and m_s > m_m:
                lines.append("      -> VERDICT: OVERKILL. Single-K outperformed Multi-K (possible overfitting).")
            else:
                lines.append("      -> VERDICT: NEUTRAL. No significant gain from Multi-K.")
        else:
            lines.append("      (No Data)")
        
        lines.append("\n")

    # --- SECTION 3: EXECUTIVE SUMMARY ---
    lines.append("3. SCIENTIFIC SYNTHESIS")
    lines.append("=" * 80)
    
    # Logic to aggregate findings for the summary
    # Check if Multi-K generally wins on F1
    wins = 0
    total_bins = 0
    for bin_label in bins:
        i_data = impact_data.get(bin_label, [])
        if i_data:
            m_s, m_m, p, _ = get_stats(i_data, 'strategy', 'f1')
            if p < 0.05 and m_m > m_s: wins += 1
            if len(i_data) > 0: total_bins += 1
            
    lines.append(f"Summary: Multi-K provided a statistically significant benefit in {wins}/{total_bins} size regimes.")
    
    if wins == total_bins and total_bins > 0:
        lines.append("CONCLUSION: The Multi-K strategy is universally beneficial across all scales.")
    elif wins == 0 and total_bins > 0:
        lines.append("CONCLUSION: The Multi-K strategy did not provide significant gains. Single-K is sufficient.")
    else:
        lines.append("CONCLUSION: The benefit of Multi-K is SCALE-DEPENDENT. Check detailed sections above.")

    # Write file
    try:
        with open(output_file, "w") as f:
            f.write("\n".join(lines))
        print(f"\n[Success] Comprehensive report written to: {output_file}")
    except Exception as e:
        print(f"[Error] Could not write report: {e}")

    # Return the text for immediate viewing if needed
    return "\n".join(lines)





def analyze_single_vs_multi_k_impact(summary_folder: str, cfg: dict, dataset_name: str, base_path: str, size_bins: List[List]=None):
    """
    Splits edges into 'Single-K' and 'Multi-K' strategies within specific Size Bins.
    Compares F1, Target Hub Density, and Single-K choices.
    
    ROBUST FIX: Correctly parses trial IDs (0-9) from filenames like 'summary_run_615_...'.
    """
    
    # --- Configuration & Paths ---
    base_path = os.path.join(base_path, dataset_name)
    # Define Size Bins (Min inclusive, Max exclusive)
    if size_bins is None:
        size_bins = [(0,999)]
    
    if not os.path.exists(base_path):
        print(f"CRITICAL ERROR: Base path for matrices does not exist: {base_path}")
        return None

    # --- Step 1: Robust File Grouping ---
    files_by_trial = defaultdict(list)
    all_files = [f for f in os.listdir(summary_folder) if f.startswith("summary_run_") and f.endswith(".json")]
    
    # REGEX UPDATE: Capture exactly ONE digit (the trial ID 0-9)
    # This ignores any subsequent digits that might be part of the size limit (e.g., '15' in '615')
    name_pattern = re.compile(r"summary_run_(\d)")
    
    print(f"Found {len(all_files)} summary files. Grouping by Trial (0-9)...")
    
    for fname in all_files:
        match = name_pattern.search(fname)
        if match:
            t_idx = int(match.group(1))
            files_by_trial[t_idx].append(fname)
        else:
            print(f"Skipping malformed filename: {fname}")
            
    # Container: bin_label -> list of records
    binned_data = {f"{b[0]}-{b[1]}": [] for b in size_bins}

    # --- Step 2: Data Collection ---
    sorted_trials = sorted(files_by_trial.keys())
    
    with tqdm(sorted_trials, desc="Analyzing Strategies") as pbar:
        for trial_idx in pbar:
            trial_files = files_by_trial[trial_idx]
            
            # A. Load Trial Matrices (Once per trial)
            possible_names = [f"trial_{trial_idx:03d}", f"trial_00{trial_idx}", f"trial_{trial_idx}"]
            trial_dir = None
            for name in possible_names:
                candidate = os.path.join(base_path, name)
                if os.path.exists(candidate):
                    trial_dir = candidate
                    break
            
            if trial_dir is None:
                print(f"Warning: Matrix folder for Trial {trial_idx} not found. Skipping files.")
                continue

            try:
                W = np.load(os.path.join(trial_dir, "W.npy"))
                node_map = np.load(os.path.join(trial_dir, "node_map.npy"), allow_pickle=True).item()
            except Exception as e:
                print(f"Error loading matrices for Trial {trial_idx}: {e}")
                continue

            # B. Define Hubs
            deg_v = np.asarray(W.sum(axis=1), dtype=float).ravel()
            if len(deg_v) == 0: continue
            d_95 = np.percentile(deg_v, 95)
            hub_ids = {idx for node, idx in node_map.items() if deg_v[idx] >= d_95}

            # C. Process Files
            for filename in trial_files:
                fpath = os.path.join(summary_folder, filename)
                try:
                    with open(fpath, 'r') as f:
                        summary_data = json.load(f)
                except Exception:
                    continue

                if 'per_edge' not in summary_data: continue

                # D. Process Edges
                for edge in summary_data['per_edge']:
                    if 'H_Ks' not in edge: continue
                    if 'em_nodes' not in edge: continue
                    
                    # 1. Determine Bin
                    edge_size = len(edge['em_nodes'])
                    target_bin = None
                    for (low, high) in size_bins:
                        if low <= edge_size < high:
                            target_bin = f"{low}-{high}"
                            break
                    if not target_bin: continue

                    ks = edge['C_Ks']
                    strategy = "Single-K" if len(ks) == 1 else "Multi-K"
                    f1 = edge.get('C_f1', 0.0)
                    
                    # 2. Hub Density of Targets
                    targets = []
                    if 'missing' in edge: targets = edge['missing']
                    elif 'preserved' in edge:
                        targets = list(set(edge['em_nodes']) - set(edge['preserved']))
                    
                    hub_density = 0.0
                    if targets:
                        hub_count = 0
                        for t_node in targets:
                            tid = node_map.get(t_node)
                            if tid is None and str(t_node) in node_map:
                                tid = node_map[str(t_node)]
                            if tid in hub_ids:
                                hub_count += 1
                        hub_density = hub_count / len(targets)

                    # Store
                    binned_data[target_bin].append({
                        "strategy": strategy,
                        "num_k": len(ks),
                        "ks": tuple(ks),
                        "f1": f1,
                        "hub_density": hub_density
                    })

    # --- Step 3: Reporting per Bin ---
    print("\n" + "="*80)
    print("SINGLE-K vs. MULTI-K IMPACT: ANALYSIS BY EDGE SIZE")
    print("="*80)

    for bin_label, data in binned_data.items():
        if not data:
            print(f"\nBin [{bin_label}]: No data found.")
            continue
            
        df = pd.DataFrame(data)
        single = df[df['strategy'] == "Single-K"]
        multi = df[df['strategy'] == "Multi-K"]
        
        n_single = len(single)
        n_multi = len(multi)
        total = len(df)
        
        print(f"\n>>> SIZE BIN [{bin_label}] (Total Edges: {total})")
        print("-" * 80)
        
        if n_single == 0 or n_multi == 0:
            print(f"   Insufficient data split: Single={n_single}, Multi={n_multi}")
            continue

        # 1. Prevalence
        print(f"   Prevalence: Single-K: {n_single/total:.1%} | Multi-K: {n_multi/total:.1%}")

        # 2. Performance (F1)
        m_f1_s = single['f1'].mean()
        m_f1_m = multi['f1'].mean()
        t_f1, p_f1 = ttest_ind(single['f1'], multi['f1'], equal_var=False)
        sig_f1 = "**" if p_f1 < 0.01 else ("*" if p_f1 < 0.05 else "")
        
        print(f"   Mean F1:    Single: {m_f1_s:.4f}  | Multi: {m_f1_m:.4f}  | p={p_f1:.1e} {sig_f1}")
        
        # 3. Hub Density
        m_hub_s = single['hub_density'].mean()
        m_hub_m = multi['hub_density'].mean()
        t_hub, p_hub = ttest_ind(single['hub_density'], multi['hub_density'], equal_var=False)
        sig_hub = "**" if p_hub < 0.01 else ("*" if p_hub < 0.05 else "")
        
        print(f"   Hub Dens:   Single: {m_hub_s:.1%}     | Multi: {m_hub_m:.1%}     | p={p_hub:.1e} {sig_hub}")

        # 4. Single-K Breakdown (Short vs Long)
        single_values = single['ks'].apply(lambda x: x[0])
        short_use = (single_values <= 5).sum()
        long_use = (single_values > 5).sum()
        pct_short = short_use / len(single) if len(single) > 0 else 0
        
        print(f"   Single-K Split: {pct_short:.0%} Short (<=5) vs {1-pct_short:.0%} Long (>5)")
        
        # Interpretation Snippet
        if p_f1 < 0.05 and m_f1_m > m_f1_s:
            print("   >> RESULT: Multi-K significantly improves F1 for this size.")
        elif p_f1 < 0.05 and m_f1_s > m_f1_m:
            print("   >> RESULT: Single-K is actually better here (Overfitting risk in Multi?)")
            
        if p_hub < 0.05 and m_hub_s > m_hub_m:
            print("   >> DRIVER: Single-K correlates with higher Hub density (Easy targets).")

    print("\n" + "="*80)
    return binned_data


def get_sig_symbol(p_val):
    """Returns significance symbol based on p-value."""
    if np.isnan(p_val): return "-"
    if p_val < 0.001: return "***"
    if p_val < 0.01:  return "**"
    if p_val < 0.05:  return "*"
    return "ns"

def summarize_performances(summary_folder: str):
    """
    Parses single-folder summary files where EACH JSON file contains 
    results for Hyperwalk (H), Clique (C), and EDVW (E).
    """
    
    # Define Size Bins
    size_bins = [(3, 10), (10, 20), (20, 31)]
    
    # Storage structure
    binned_data = {f"{b[0]}-{b[1]}": {'H': [], 'C': [], 'EDVW': []} for b in size_bins}

    # --- 1. Collect Files ---
    all_files = [f for f in os.listdir(summary_folder) if f.startswith("summary_run_") and f.endswith(".json")]
    
    print(f"Processing {len(all_files)} combined summary files...")
    
    for fname in tqdm(all_files, desc="Reading Logs"):
        fpath = os.path.join(summary_folder, fname)
        try:
            with open(fpath, 'r') as f:
                data = json.load(f)
        except Exception:
            continue
            
        if 'per_edge' not in data: continue
        
        for edge in data['per_edge']:
            # We need the edge size to bin it
            if 'em_nodes' not in edge: continue
            size = len(edge['em_nodes'])
            
            # Find the right bin
            target_bin = None
            for (low, high) in size_bins:
                if low <= size < high:
                    target_bin = f"{low}-{high}"
                    break
            
            if not target_bin: continue
            
            # Collect metrics for ALL 3 models from the SAME edge object
            # (Defaults to 0.0 if missing, strictly handles float conversion)
            binned_data[target_bin]['H'].append(float(edge.get('H_f1', 0.0)))
            binned_data[target_bin]['C'].append(float(edge.get('C_f1', 0.0)))
            binned_data[target_bin]['EDVW'].append(float(edge.get('EDVW_H_f1', 0.0)))

    # --- 2. Generate Report ---
    print("\n" + "="*110)
    print(f"{'PERFORMANCE SUMMARY (All Models in One File)':^110}")
    print("="*110)
    print(f"{'Size Bin':<10} | {'N':<6} | {'Mean H':<8} {'Mean C':<8} {'Mean E':<8} | {'H vs C':<8} {'H vs E':<8} {'C vs E':<8}")
    print("-" * 110)
    
    results = []

    for bin_label, metrics in binned_data.items():
        # Convert to numpy arrays for easier stats
        h = np.array(metrics['H'])
        c = np.array(metrics['C'])
        e = np.array(metrics['EDVW'])
        
        n = len(h)
        if n < 2: continue
        
        # Means
        mu_h = np.mean(h)
        mu_c = np.mean(c)
        mu_e = np.mean(e)
        
        # --- Statistical Tests ---
        # Since these come from the SAME edge object, we use a Paired T-Test (ttest_rel)
        # This is more powerful than the independent test we used before.
        
        try:
            _, p_hc = ttest_rel(h, c)
            _, p_he = ttest_rel(h, e)
            _, p_ce = ttest_rel(c, e)
        except ValueError:
            # Handles cases where all values are identical (variance = 0)
            p_hc, p_he, p_ce = 1.0, 1.0, 1.0

        # Get symbols
        sig_hc = get_sig_symbol(p_hc)
        sig_he = get_sig_symbol(p_he)
        sig_ce = get_sig_symbol(p_ce)
        
        print(f"{bin_label:<10} | {n:<6} | {mu_h:<8.3f} {mu_c:<8.3f} {mu_e:<8.3f} | {sig_hc:<8} {sig_he:<8} {sig_ce:<8}")
        
        results.append({
            "bin": bin_label,
            "n": n,
            "mean_H": mu_h, "mean_C": mu_c, "mean_E": mu_e,
            "sig_H_vs_C": sig_hc,
            "sig_H_vs_E": sig_he,
            "sig_C_vs_E": sig_ce
        })

    print("-" * 110)
    print("Key: (***) p<0.001, (**) p<0.01, (*) p<0.05, (ns) not significant")
    print("     Note: Used Paired T-Test (ttest_rel) since models are tested on identical edges.")
    print("="*110)
    
    return pd.DataFrame(results)


def summarize_performances_two_folders(hyperwalk_folder: str, edvw_folder: str, size_bins: List[List]=None):
    """
    Produces a 3-way performance report (Hyperwalk vs Clique vs EDVW)
    with pairwise statistical significance for every combination.
    """
    
    # Define Size Bins (Min inclusive, Max exclusive)
    if size_bins is None:
        size_bins = [(0,999)]    
    # Data Storage
    binned_data = {f"{b[0]}-{b[1]}": {'H': [], 'C': [], 'EDVW': []} for b in size_bins}

    # Helper to get files sorted (ensures we process runs in order)
    def get_json_files(folder):
        return sorted([f for f in os.listdir(folder) if f.startswith("summary_run_") and f.endswith(".json")])

    hw_files = get_json_files(hyperwalk_folder)
    edvw_files = get_json_files(edvw_folder)

    print(f"Processing {len(hw_files)} files per folder...")

    # --- 1. Load Hyperwalk & Clique ---
    for fname in tqdm(hw_files, desc="Loading HW/Clique"):
        try:
            with open(os.path.join(hyperwalk_folder, fname), 'r') as f:
                data = json.load(f)
            
            if 'per_edge' not in data: continue
            
            for edge in data['per_edge']:
                if 'em_nodes' not in edge: continue
                size = len(edge['em_nodes'])
                
                # Binning
                for (low, high) in size_bins:
                    if low <= size < high:
                        target_bin = f"{low}-{high}"
                        binned_data[target_bin]['H'].append(edge.get('H_f1', 0.0))
                        binned_data[target_bin]['C'].append(edge.get('C_f1', 0.0))
                        break
        except Exception: continue

    # --- 2. Load EDVW ---
    # We iterate independently but sort ensures rough alignment if filenames match
    for fname in tqdm(edvw_files, desc="Loading EDVW"):
        try:
            with open(os.path.join(edvw_folder, fname), 'r') as f:
                data = json.load(f)

            if 'per_edge' not in data: continue
            
            for edge in data['per_edge']:
                if 'em_nodes' not in edge: continue
                size = len(edge['em_nodes'])
                
                for (low, high) in size_bins:
                    if low <= size < high:
                        target_bin = f"{low}-{high}"
                        binned_data[target_bin]['EDVW'].append(edge.get('EDVW_H_f1', 0.0))
                        break
        except Exception: continue

    # --- 3. Compute Stats & Generate Report ---
    print("\n" + "="*110)
    print(f"{'PERFORMANCE SUMMARY':^110}")
    print("="*110)
    
    # Header
    print(f"{'Size Bin':<10} | {'N':<6} | {'Mean H':<8} {'Mean C':<8} {'Mean E':<8} | {'H vs C':<8} {'H vs E':<8} {'C vs E':<8}")
    print("-" * 110)
    
    results = []

    for bin_label, metrics in binned_data.items():
        h = metrics['H']
        c = metrics['C']
        e = metrics['EDVW']
        
        n = len(h)
        
        # Skip empty bins
        if n < 2: 
            continue
            
        # Means
        mu_h = np.mean(h)
        mu_c = np.mean(c)
        mu_e = np.mean(e) if e else 0.0
        
        # --- Pairwise Statistical Tests (Welch's t-test) ---
        # Note: We use Welch's (equal_var=False) to be safe regardless of variance
        
        # 1. Hyperwalk vs Clique
        _, p_hc = ttest_ind(h, c, equal_var=False)
        
        # 2. Hyperwalk vs EDVW
        if len(e) > 1:
            _, p_he = ttest_ind(h, e, equal_var=False)
            _, p_ce = ttest_ind(c, e, equal_var=False) # 3. Clique vs EDVW
        else:
            p_he, p_ce = np.nan, np.nan

        # Formatting
        sig_hc = get_sig_symbol(p_hc)
        sig_he = get_sig_symbol(p_he)
        sig_ce = get_sig_symbol(p_ce)
        
        print(f"{bin_label:<10} | {n:<6} | {mu_h:<8.3f} {mu_c:<8.3f} {mu_e:<8.3f} | {sig_hc:<8} {sig_he:<8} {sig_ce:<8}")
        
        results.append({
            "bin": bin_label,
            "n": n,
            "mean_H": mu_h, "mean_C": mu_c, "mean_E": mu_e,
            "sig_H_vs_C": sig_hc,
            "sig_H_vs_E": sig_he,
            "sig_C_vs_E": sig_ce
        })

    print("-" * 110)
    print("Key: (***) p<0.001, (**) p<0.01, (*) p<0.05, (ns) not significant")
    print("     H = Hyperwalk, C = Clique, E = EDVW")
    print("="*110)
    
    return pd.DataFrame(results)
import os
import json
import yaml
import numpy as np
import pandas as pd
import glob
import re

def summarize_hypergraph_performance(cfg, results_folder_path, output_path=None, plot_path=None):
    """
    Summarizes and plots the performance of different models (Hyperwalk, Clique, EDVW_Hypergraph)
    across different hypergraph configurations.

    Args:
        cfg (ConfigFile): Configuration file (e.g., Hydra/OmegaConf object).
        results_folder_path (str): Path to the folder containing the JSON result files.
        output_path (str, optional): File path (or directory) to save the summary CSV. Defaults to None.
        plot_path (str, optional): File path (or directory) to save the performance plot. Defaults to None.

    Returns:
        pandas.DataFrame: A DataFrame containing the summarized performance metrics.
    """

    # --- 1. Determine experiment type (probability vs size) and generate parameter range ---
    dataset_name = cfg.networks.dataset_name 
    param_values = []
    param_name = ""
    x_label = ""

    if 'watts_strogatz_hypergraph_probability' in dataset_name:
        p_range = cfg['networks'][dataset_name]['p']
        nb_p = cfg['networks'][dataset_name]['nb_p_values']
        param_values = np.linspace(p_range[0], p_range[1], nb_p).tolist()
        param_name = "rewiring_probability_p"
        x_label = "Rewiring Probability (p)"

    elif 'watts_strogatz_hypergraph_size' in dataset_name:
        d_range = cfg['networks'][dataset_name]['d']
        nb_d = cfg['networks'][dataset_name]['nb_d_values']
        param_values = np.linspace(d_range[0], d_range[1], nb_d)
        if np.all(np.mod(param_values, 1) == 0):
            param_values = param_values.astype(int).tolist()
        else:
            param_values = param_values.tolist()
        param_name = "hyperedge_size_d"
        x_label = "Hyperedge Size (d)"
    
    elif 'watts_strogatz_hypergraph_overlap' in dataset_name:
        l_range = cfg['networks'][dataset_name]['l']
        nb_l = cfg['networks'][dataset_name]['nb_l_values']
        param_values = np.linspace(l_range[0], l_range[1], nb_l)
        if np.all(np.mod(param_values, 1) == 0):
            param_values = param_values.astype(int).tolist()
        else:
            param_values = param_values.tolist()
        param_name = "hyperedge_size_l"
        x_label = "Hyperedge Overlap (l)"
    

    else:
        print("Error: Could not determine experiment type from config file.")
        return None

    # --- 2. Process Result Files ---
    results_data = []
    file_pattern = os.path.join(results_folder_path, "summary_run_*_split_*.json")
    files = glob.glob(file_pattern)

    if not files:
        print(f"Error: No JSON files found in {results_folder_path}.")
        return None

    filename_regex = re.compile(r"summary_run_(\d+)_split_(\d+)_")

    for file_path in files:
        filename = os.path.basename(file_path)
        match = filename_regex.search(filename)
        
        if match:
            fold = int(match.group(1))
            split_index = int(match.group(2))
            
            if 0 <= split_index < len(param_values):
                current_param_value = param_values[split_index]
            else:
                continue

            try:
                with open(file_path, 'r') as f:
                    data = json.load(f)
            except json.JSONDecodeError:
                continue

            summary = data.get('summary', {})
            def get_macro_f1(model_key):
                return summary.get(model_key, {}).get('macro', {}).get('f1', np.nan)

            results_data.append({
                'fold': fold,
                'split_index': split_index,
                param_name: current_param_value,
                'Hyperwalk_F1': get_macro_f1('Hyperwalk'),
                'Clique_F1': get_macro_f1('Clique'),
                'EDVW_F1': get_macro_f1('EDVW_Hypergraph')
            })

    # --- 3. Aggregate Results ---
    if not results_data:
        print("Error: No valid data extracted.")
        return None

    df = pd.DataFrame(results_data)
    summary_df = df.groupby(param_name)[[
        'Hyperwalk_F1', 'Clique_F1', 'EDVW_F1'
    ]].agg(['mean', 'std']).reset_index()

    summary_df.columns = [
        param_name, 
        'Hyperwalk_Mean_F1', 'Hyperwalk_Std_F1',
        'Clique_Mean_F1', 'Clique_Std_F1',
        'EDVW_Mean_F1', 'EDVW_Std_F1'
    ]

    # --- 4. Save CSV Results ---
    if output_path:
        # Check if the provided path is a directory
        if os.path.isdir(output_path):
            output_path = os.path.join(output_path, "summary_performance.csv")
            
        summary_df.to_csv(output_path, index=False)
        print(f"Saved CSV summary to: {output_path}")

    # --- 5. Generate and Save Plot ---
    if plot_path:
        # Check if the provided path is a directory
        if os.path.isdir(plot_path):
            plot_path = os.path.join(plot_path, "performance_summary.png")

        plt.figure(figsize=(10, 6))
        
        # Define styles for each model
        models = [
            {'name': 'Hyperwalk', 'color': 'blue', 'marker': 'o', 'linestyle': '-'},
            {'name': 'Clique', 'color': 'red', 'marker': 's', 'linestyle': '--'},
            {'name': 'EDVW', 'color': 'green', 'marker': '^', 'linestyle': '-.'}
        ]

        x = summary_df[param_name]

        for model in models:
            mean_col = f"{model['name']}_Mean_F1"
            std_col = f"{model['name']}_Std_F1"
            
            y_mean = summary_df[mean_col]
            y_std = summary_df[std_col].fillna(0) # Handle NaN std if only 1 fold

            # Plot line
            plt.plot(x, y_mean, label=f"{model['name']}", 
                     color=model['color'], marker=model['marker'], linestyle=model['linestyle'])
            
            # Plot shaded error region (Mean +/- Std)
            plt.fill_between(x, y_mean - y_std, y_mean + y_std, 
                             color=model['color'], alpha=0.2)

        plt.title(f"Model Performance vs. {x_label}", fontsize=14)
        plt.xlabel(x_label, fontsize=12)
        plt.ylabel("Macro F1 Score", fontsize=12)
        plt.grid(True, linestyle='--', alpha=0.7)
        plt.legend(loc='best')
        
        # Save plot
        plt.tight_layout()
        plt.savefig(plot_path, dpi=300)
        print(f"Saved performance plot to: {plot_path}")
        plt.close()

    return summary_df


import os
import json
import re
import numpy as np
import pandas as pd
from collections import defaultdict
from scipy.stats import ttest_ind
from tqdm import tqdm

def investigate_model_superiority(summary_folder: str, cfg: dict):
    """
    Investigates structural reasons for model superiority.
    Head-to-Head Comparison: Clique Baseline vs. Hyperwalk.
    Ignores EDVW for winner determination.
    """
    
    # --- Configuration ---
    experiment_type = cfg['experiments']['experiment_type']
    base_path = cfg['experiments'][experiment_type]['non_markov_P_Path']
    
    if not os.path.exists(base_path):
        print(f"CRITICAL: Base path missing: {base_path}")
        return None

    # --- 1. File Grouping ---
    files_by_trial = defaultdict(list)
    all_files = [f for f in os.listdir(summary_folder) if f.startswith("summary_run_") and f.endswith(".json")]
    name_pattern = re.compile(r"summary_run_(\d)")

    for fname in all_files:
        match = name_pattern.search(fname)
        if match:
            files_by_trial[int(match.group(1))].append(fname)

    # --- 2. Metrics Containers ---
    # Tracking structural features for each "Winner" category
    results = {
        'Clique_Wins': {'density': [], 'hub_density_total': [], 'hub_density_context': [], 'size': []},
        'Hyper_Wins':  {'density': [], 'hub_density_total': [], 'hub_density_context': [], 'size': []}
    }

    print(f"Analyzing {len(all_files)} files for Structural Drivers (Clique vs Hyperwalk)...")
    
    sorted_trials = sorted(files_by_trial.keys())
    
    with tqdm(sorted_trials, desc="Analyzing Topologies") as pbar:
        for trial_idx in pbar:
            trial_files = files_by_trial[trial_idx]
            
            # A. Load Trial Matrices & Identify Hubs
            possible_names = [f"trial_{trial_idx:03d}", f"trial_00{trial_idx}", f"trial_{trial_idx}"]
            trial_dir = next((os.path.join(base_path, n) for n in possible_names if os.path.exists(os.path.join(base_path, n))), None)
            
            if not trial_dir: continue

            try:
                W = np.load(os.path.join(trial_dir, "W.npy"))
                node_map = np.load(os.path.join(trial_dir, "node_map.npy"), allow_pickle=True).item()
                
                # Calculate Global Degrees
                degrees = np.asarray(W.sum(axis=1), dtype=float).ravel()
                
                # Identify Hubs (Top 5% of nodes by degree)
                if len(degrees) > 0:
                    hub_threshold = np.percentile(degrees, 95)
                    hub_indices = {i for i, d in enumerate(degrees) if d >= hub_threshold}
                else:
                    hub_indices = set()
                    
            except Exception:
                continue

            # B. Process Files
            for filename in trial_files:
                try:
                    with open(os.path.join(summary_folder, filename), 'r') as f:
                        data = json.load(f)
                except: continue

                if 'per_edge' not in data: continue

                for edge in data['per_edge']:
                    if 'em_nodes' not in edge: continue
                    
                    # 1. Determine Winner (Margin > 0.05)
                    h_f1 = float(edge.get('H_f1', 0.0))
                    c_f1 = float(edge.get('C_f1', 0.0))
                    
                    # Strict Head-to-Head: Ignore EDVW
                    winner = None
                    if c_f1 > h_f1 + 0.05:
                        winner = 'Clique_Wins'
                    elif h_f1 > c_f1 + 0.05:
                        winner = 'Hyper_Wins'
                    
                    if not winner: continue

                    # 2. Map Nodes (Robust Lookup)
                    mapped_indices = []
                    preserved_indices = []
                    preserved_set = set(edge.get('preserved', []))
                    
                    for node in edge['em_nodes']:
                        # Try int, try str, try raw
                        tid = node_map.get(node)
                        if tid is None: tid = node_map.get(str(node))
                        if tid is None: tid = node_map.get(int(node)) if str(node).isdigit() else None
                        
                        if tid is not None:
                            mapped_indices.append(tid)
                            if node in preserved_set:
                                preserved_indices.append(tid)
                    
                    n_total = len(mapped_indices)
                    if n_total < 2: continue

                    # 3. Calculate Metrics
                    
                    # --- Metric A: Induced Subgraph Density ---
                    # Extract submatrix for ALL nodes in the hyperedge
                    subgraph = W[np.ix_(mapped_indices, mapped_indices)]
                    
                    # Count actual edges (undirected adjustment: count off-diagonals)
                    actual_links = np.count_nonzero(subgraph) - np.count_nonzero(np.diagonal(subgraph))
                    max_links = n_total * (n_total - 1) # Denominator for directed view
                    
                    density = actual_links / max_links if max_links > 0 else 0.0
                    
                    # --- Metric B: Hub Density (Total Edge) ---
                    n_hubs_total = sum(1 for idx in mapped_indices if idx in hub_indices)
                    hub_dens_total = n_hubs_total / n_total if n_total > 0 else 0.0
                    
                    # --- Metric C: Hub Density (Context Only) ---
                    n_ctx = len(preserved_indices)
                    n_hubs_ctx = sum(1 for idx in preserved_indices if idx in hub_indices)
                    hub_dens_ctx = n_hubs_ctx / n_ctx if n_ctx > 0 else 0.0

                    # 4. Store
                    results[winner]['density'].append(density)
                    results[winner]['hub_density_total'].append(hub_dens_total)
                    results[winner]['hub_density_context'].append(hub_dens_ctx)
                    results[winner]['size'].append(n_total)

    # --- 3. Statistical Report ---
    print("\n" + "="*100)
    print("WINNER PROFILING: CLIQUE vs HYPERWALK")
    print("="*100)
    
    c_data = results['Clique_Wins']
    h_data = results['Hyper_Wins']
    
    n_c = len(c_data['density'])
    n_h = len(h_data['density'])
    
    print(f"Sample Sizes: Clique Wins (N={n_c}) vs Hyperwalk Wins (N={n_h})")

    if n_c < 10 or n_h < 10:
        print("Insufficient data for statistical comparison.")
        return pd.DataFrame()

    df_c = pd.DataFrame(c_data)
    df_h = pd.DataFrame(h_data)
    
    print("-" * 100)
    print(f"{'Metric':<25} | {'Clique Wins (Mean)':<20} | {'Hyperwalk Wins (Mean)':<22} | {'p-value':<8} {'Sig'}")
    print("-" * 100)
    
    def compare(col, label):
        mu_c = df_c[col].mean()
        mu_h = df_h[col].mean()
        
        # Welch's t-test
        t, p = ttest_ind(df_c[col], df_h[col], equal_var=False)
        sig = "***" if p < 0.001 else ("**" if p < 0.01 else ("*" if p < 0.05 else "ns"))
        
        # Direction arrow
        arrow = "C > H" if mu_c > mu_h else "H > C"
        
        print(f"{label:<25} | {mu_c:<20.4f} | {mu_h:<22.4f} | {p:.1e}  {sig:<3} ({arrow})")

    compare('density', 'Edge Density (Tightness)')
    compare('hub_density_total', 'Hub % (Full Edge)')
    compare('hub_density_context', 'Hub % (Context Only)')
    compare('size', 'Hyperedge Size')
    
    print("-" * 100)
    print("INTERPRETATION GUIDE:")
    print("1. Edge Density: If C > H, Clique wins on dense subgraphs (near-cliques).")
    print("2. Hub %: If C > H, Clique wins when nodes are popular hubs (rich-club effect).")
    print("="*100)
    
    return pd.DataFrame()


def investigate_overlap_and_degree(summary_folder: str, cfg: dict):
    """
    Investigates Micro-Structural features:
    1. Neighborhood Overlap (Jaccard Similarity) between Missing & Preserved nodes.
    2. Degree Asymmetry (Target Degree vs Context Degree).
    """
    
    # --- Configuration ---
    experiment_type = cfg['experiments']['experiment_type']
    base_path = cfg['experiments'][experiment_type]['non_markov_P_Path']
    
    if not os.path.exists(base_path):
        print(f"CRITICAL: Base path missing: {base_path}")
        return None

    # --- 1. File Grouping ---
    files_by_trial = defaultdict(list)
    all_files = [f for f in os.listdir(summary_folder) if f.startswith("summary_run_") and f.endswith(".json")]
    name_pattern = re.compile(r"summary_run_(\d)")

    for fname in all_files:
        match = name_pattern.search(fname)
        if match:
            files_by_trial[int(match.group(1))].append(fname)

    # --- 2. Metrics Containers ---
    results = {
        'Clique_Wins': {'jaccard': [], 'target_deg': [], 'context_deg': [], 'deg_ratio': []},
        'Hyper_Wins':  {'jaccard': [], 'target_deg': [], 'context_deg': [], 'deg_ratio': []}
    }

    print(f"Calculating Overlap & Degree for {len(all_files)} files...")
    
    sorted_trials = sorted(files_by_trial.keys())
    
    with tqdm(sorted_trials, desc="Analyzing Micro-Structure") as pbar:
        for trial_idx in pbar:
            trial_files = files_by_trial[trial_idx]
            
            # A. Load Trial Matrices
            possible_names = [f"trial_{trial_idx:03d}", f"trial_00{trial_idx}", f"trial_{trial_idx}"]
            trial_dir = next((os.path.join(base_path, n) for n in possible_names if os.path.exists(os.path.join(base_path, n))), None)
            
            if not trial_dir: continue

            try:
                # Load Adjacency (W)
                W = np.load(os.path.join(trial_dir, "W.npy"))
                node_map = np.load(os.path.join(trial_dir, "node_map.npy"), allow_pickle=True).item()
                
                # Pre-calculate degrees
                all_degrees = np.asarray(W.sum(axis=1), dtype=float).ravel()
                
                # Convert W to boolean for fast neighbor checking
                # (Optimized for dense arrays; if sparse, use different approach)
                W_bool = (W > 0)
                
            except Exception:
                continue

            # B. Process Files
            for filename in trial_files:
                try:
                    with open(os.path.join(summary_folder, filename), 'r') as f:
                        data = json.load(f)
                except: continue

                if 'per_edge' not in data: continue

                for edge in data['per_edge']:
                    # 1. Determine Winner
                    h_f1 = float(edge.get('H_f1', 0.0))
                    c_f1 = float(edge.get('C_f1', 0.0))
                    
                    winner = None
                    if c_f1 > h_f1 + 0.05: winner = 'Clique_Wins'
                    elif h_f1 > c_f1 + 0.05: winner = 'Hyper_Wins'
                    if not winner: continue

                    # 2. Identify Nodes (Missing vs Preserved)
                    if 'missing' not in edge or 'preserved' not in edge: continue
                    
                    # Map IDs
                    def get_ids(node_list):
                        ids = []
                        for n in node_list:
                            tid = node_map.get(n)
                            if tid is None: tid = node_map.get(str(n))
                            if tid is None: tid = node_map.get(int(n)) if str(n).isdigit() else None
                            if tid is not None: ids.append(tid)
                        return ids

                    missing_ids = get_ids(edge['missing'])
                    preserved_ids = get_ids(edge['preserved'])
                    
                    if not missing_ids or not preserved_ids: continue

                    # 3. Calculate Jaccard (Neighborhood Overlap)
                    # We compute Avg Jaccard between {Missing} and {Preserved}
                    # J(A,B) = |N(A) n N(B)| / |N(A) u N(B)|
                    
                    jaccard_scores = []
                    
                    for m_idx in missing_ids:
                        for p_idx in preserved_ids:
                            # Neighbors of Missing Node (m)
                            # (Using boolean indexing on W rows)
                            n_m = W_bool[m_idx, :]
                            n_p = W_bool[p_idx, :]
                            
                            # Intersection & Union
                            intersection = np.sum(n_m & n_p)
                            union = np.sum(n_m | n_p)
                            
                            if union > 0:
                                jaccard_scores.append(intersection / union)
                            else:
                                jaccard_scores.append(0.0)
                    
                    avg_jaccard = np.mean(jaccard_scores) if jaccard_scores else 0.0
                    
                    # 4. Calculate Degree Stats
                    # Target Degree (Missing nodes)
                    t_deg = np.mean(all_degrees[missing_ids])
                    
                    # Context Degree (Preserved nodes)
                    c_deg = np.mean(all_degrees[preserved_ids])
                    
                    # Ratio (Are we predicting Hubs from Leaves?)
                    # Avoid division by zero
                    ratio = t_deg / c_deg if c_deg > 0 else 0.0

                    # 5. Store
                    results[winner]['jaccard'].append(avg_jaccard)
                    results[winner]['target_deg'].append(t_deg)
                    results[winner]['context_deg'].append(c_deg)
                    results[winner]['deg_ratio'].append(ratio)

    # --- 3. Statistical Report ---
    print("\n" + "="*110)
    print("MICRO-STRUCTURAL ANALYSIS: OVERLAP & DEGREE")
    print("="*110)
    
    c_data = results['Clique_Wins']
    h_data = results['Hyper_Wins']
    
    if len(c_data['jaccard']) < 10 or len(h_data['jaccard']) < 10:
        print("Insufficient data.")
        return pd.DataFrame()

    df_c = pd.DataFrame(c_data)
    df_h = pd.DataFrame(h_data)
    
    print(f"{'Metric':<25} | {'Clique Wins (Mean)':<20} | {'Hyperwalk Wins (Mean)':<22} | {'p-value':<8} {'Sig'}")
    print("-" * 110)
    
    def compare(col, label):
        mu_c = df_c[col].mean()
        mu_h = df_h[col].mean()
        
        t, p = ttest_ind(df_c[col], df_h[col], equal_var=False)
        sig = "***" if p < 0.001 else ("**" if p < 0.01 else ("*" if p < 0.05 else "ns"))
        
        arrow = "C > H" if mu_c > mu_h else "H > C"
        print(f"{label:<25} | {mu_c:<20.4f} | {mu_h:<22.4f} | {p:.1e}  {sig:<3} ({arrow})")

    compare('jaccard', 'Jaccard Overlap')
    compare('target_deg', 'Target Node Degree')
    compare('context_deg', 'Context Node Degree')
    compare('deg_ratio', 'Deg Ratio (Target/Ctx)')
    
    print("-" * 110)
    print("INTERPRETATION:")
    print("1. Jaccard Overlap: If C > H, Clique wins because neighbors are shared (Common Neighbors).")
    print("   [!] If this is LOW for both, the graph is structurally sparse.")
    print("2. Target Node Degree: High values = 'Popular' nodes.")
    print("   [!] Preferential Attachment (Clique) usually wins on high target degree.")
    print("3. Deg Ratio: >1.0 means predicting a Hub from Leaves.")
    print("="*110)
    
    return pd.DataFrame()


def calculate_model_gap_with_ci(summary_folder: str):
    """
    Calculates the F1 scores for Clique and Hyperwalk across trials,
    computes 95% Confidence Intervals, and returns the performance gap (H - C).
    
    Returns:
        dict: {
            'Clique_Mean': float, 'Clique_CI': float,
            'Hyperwalk_Mean': float, 'Hyperwalk_CI': float,
            'Gap_Mean': float, 'Gap_CI': float,
            'Winner': str
        }
    """
    
    # 1. FILE DISCOVERY
    # Find all summary files
    files = [f for f in os.listdir(summary_folder) if f.startswith("summary_run_") and f.endswith(".json")]
    name_pattern = re.compile(r"summary_run_(\d+)")
    
    # Dictionary to hold all raw scores per trial
    # trial_scores[trial_id] = {'C': [0.8, 0.9...], 'H': [0.85, 0.88...]}
    trial_scores = defaultdict(lambda: {'C': [], 'H': []})

    print(f"Aggregating scores from {len(files)} files...")

    # 2. DATA AGGREGATION
    for fname in tqdm(files, desc="Processing Files"):
        match = name_pattern.search(fname)
        if not match: continue
        trial_idx = int(match.group(1))
        
        try:
            with open(os.path.join(summary_folder, fname), 'r') as f:
                data = json.load(f)
        except: continue

        if 'per_edge' not in data: continue

        for edge in data['per_edge']:
            # Extract F1 scores safely
            c_f1 = float(edge.get('C_f1', np.nan))
            h_f1 = float(edge.get('H_f1', np.nan))
            
            if not np.isnan(c_f1): trial_scores[trial_idx]['C'].append(c_f1)
            if not np.isnan(h_f1): trial_scores[trial_idx]['H'].append(h_f1)

    # 3. COMPUTE TRIAL-LEVEL MEANS
    # We aggregate per trial first to avoid bias from trials with more/less edges
    trial_means_c = []
    trial_means_h = []
    trial_gaps = []

    sorted_trials = sorted(trial_scores.keys())
    if not sorted_trials:
        print("No valid data found.")
        return None

    for t in sorted_trials:
        c_vals = trial_scores[t]['C']
        h_vals = trial_scores[t]['H']
        
        if c_vals and h_vals:
            # Macro-average F1 for this trial
            mean_c = np.mean(c_vals)
            mean_h = np.mean(h_vals)
            
            trial_means_c.append(mean_c)
            trial_means_h.append(mean_h)
            
            # Calculate Gap for this specific trial
            # Positive = Hyperwalk Wins, Negative = Clique Wins
            trial_gaps.append(mean_h - mean_c)

    # 4. STATISTICAL ANALYSIS (Mean & 95% CI)
    def compute_stats(data):
        n = len(data)
        if n < 2: return np.mean(data), 0.0 # Cannot compute CI with 1 sample
        
        mean_val = np.mean(data)
        sem = stats.sem(data) # Standard Error of Mean
        
        # Calculate 95% Confidence Interval using t-distribution
        # (Suitable for N < 30, converges to Normal for large N)
        ci = sem * stats.t.ppf((1 + 0.95) / 2., n-1)
        
        return mean_val, ci

    c_mean, c_ci = compute_stats(trial_means_c)
    h_mean, h_ci = compute_stats(trial_means_h)
    gap_mean, gap_ci = compute_stats(trial_gaps)

    # 5. REPORTING
    print("\n" + "="*40)
    print("      MODEL PERFORMANCE SUMMARY      ")
    print("="*40)
    print(f"Number of Trials (N): {len(trial_gaps)}")
    print("-" * 40)
    print(f"Clique F1:    {c_mean:.4f} ± {c_ci:.4f}")
    print(f"Hyperwalk F1: {h_mean:.4f} ± {h_ci:.4f}")
    print("-" * 40)
    
    winner = "Hyperwalk" if gap_mean > 0 else "Clique"
    print(f"GAP (Hyperwalk - Clique): {gap_mean:.4f} ± {gap_ci:.4f}")
    print(f"VERDICT: {winner} wins by {abs(gap_mean*100):.2f}% points")
    print("="*40 + "\n")

    return {
        'Clique_Mean': c_mean, 'Clique_CI': c_ci,
        'Hyperwalk_Mean': h_mean, 'Hyperwalk_CI': h_ci,
        'Gap_Mean': gap_mean, 'Gap_CI': gap_ci,
        'Winner': winner
    }

def analyze_crossover_points(summary_folder: str, save_path: str = None, dataset_name: str = None, base_path: str = None):
    """
    Bins edges by Jaccard metrics and degree ratios, identifies crossover points,
    plots edge size distributions, and generates the Win Rate curve for Clique vs Hyperwalk.
    """
    
    # --- 1. Configuration & Setup ---
    if base_path is None:
        raise ValueError("base_path must be provided.")
        
    full_matrix_path = os.path.join(base_path, dataset_name)

    if not os.path.exists(full_matrix_path):
        print(f"CRITICAL: Matrix path missing: {full_matrix_path}")
        return None

    files_by_trial = defaultdict(list)
    all_files = [f for f in os.listdir(summary_folder) if f.startswith("summary_run_") and f.endswith(".json")]
    name_pattern = re.compile(r"summary_run_(\d)")

    for fname in all_files:
        match = name_pattern.search(fname)
        if match:
            files_by_trial[int(match.group(1))].append(fname)

    data_points = []
    print(f"Collecting data points for {dataset_name}...")
    
    sorted_trials = sorted(files_by_trial.keys())
    
    # --- 2. Data Collection Loop ---
    with tqdm(sorted_trials, desc="Scanning Edges") as pbar:
        for trial_idx in pbar:
            trial_files = files_by_trial[trial_idx]
            
            # Load Trial Matrices
            possible_names = [f"trial_{trial_idx:03d}", f"trial_00{trial_idx}", f"trial_{trial_idx}"]
            trial_dir = next((os.path.join(full_matrix_path, n) for n in possible_names if os.path.exists(os.path.join(full_matrix_path, n))), None)
            if not trial_dir: continue

            try:
                W = np.load(os.path.join(trial_dir, "W.npy"))
                node_map = np.load(os.path.join(trial_dir, "node_map.npy"), allow_pickle=True).item()
                W_bool = (W > 0)
                all_degrees = np.asarray(W.sum(axis=1), dtype=float).ravel()
            except Exception:
                continue

            for filename in trial_files:
                try:
                    with open(os.path.join(summary_folder, filename), 'r') as f:
                        data = json.load(f)
                except Exception:
                    continue

                if 'per_edge' not in data: continue

                for edge in data['per_edge']:
                    # Determine Winner
                    h_f1 = float(edge.get('H_f1', 0.0))
                    c_f1 = float(edge.get('C_f1', 0.0))
                    
                    winner = None
                    if c_f1 > h_f1: winner = 'Clique'
                    elif h_f1 > c_f1: winner = 'Hyperwalk'
                    
                    if not winner: continue 

                    if 'missing' not in edge or 'preserved' not in edge: continue
                    
                    # Edge Size
                    edge_size = len(edge['missing']) + len(edge['preserved'])
                    
                    def get_ids(node_list):
                        ids = []
                        for n in node_list:
                            tid = node_map.get(n) or node_map.get(str(n))
                            if tid is None and str(n).isdigit(): tid = node_map.get(int(n))
                            if tid is not None: ids.append(tid)
                        return ids

                    m_ids = get_ids(edge['missing'])
                    p_ids = get_ids(edge['preserved'])
                    if not m_ids or not p_ids: continue

                    # Compute Jaccard Overlap
                    jaccard_scores = []
                    for m_idx in m_ids:
                        for p_idx in p_ids:
                            # $J(A, B) = \frac{|A \cap B|}{|A \cup B|}$
                            inter = np.sum(W_bool[m_idx, :] & W_bool[p_idx, :])
                            union = np.sum(W_bool[m_idx, :] | W_bool[p_idx, :])
                            jaccard_scores.append(inter / union if union > 0 else 0)
                    
                    avg_jaccard = np.mean(jaccard_scores)
                    
                    # Compute Degree Ratio
                    target_deg = np.mean(all_degrees[m_ids])
                    context_deg = np.mean(all_degrees[p_ids])
                    deg_ratio = target_deg / context_deg if context_deg > 0 else 0.0

                    data_points.append({
                        'winner': winner,
                        'edge_size': edge_size,
                        'jaccard_mean': avg_jaccard,
                        'degree_ratio': deg_ratio,
                    })

    df = pd.DataFrame(data_points)
    if df.empty: return None

    # --- 3. Plotting: Edge Size Distribution ---
    df['Category'] = df['winner'].map({'Clique': 'C wins', 'Hyperwalk': 'C loses'})
    
    plt.figure(figsize=(10, 5))
    sns.set_style("whitegrid")
    sns.histplot(data=df, x='edge_size', hue='Category', kde=True, element="step",
                 palette={'C wins': '#1f77b4', 'C loses': '#ff7f0e'}, alpha=0.5)
    plt.title(f"Edge Size Distribution: Clique Wins vs Losses ({dataset_name})")
    plt.xlabel("Total Nodes in Hyperedge")
    
    if save_path:
        plt.savefig(os.path.join(save_path, "edge_size_dist.png"), bbox_inches='tight')
    plt.show()

    # --- 4. Plotting: Win Rate Curve (Jaccard) ---
    # Binning Jaccard from 0 to 1
    n_bins = 100
    bins = np.linspace(0, df['jaccard_mean'].max(), n_bins + 1)
    bin_centers = (bins[:-1] + bins[1:]) / 2
    df['jaccard_bin'] = pd.cut(df['jaccard_mean'], bins=bins, labels=bin_centers, include_lowest=True)

    # Calculate probabilities
    win_counts = df.groupby(['jaccard_bin', 'winner'], observed=False).size().unstack(fill_value=0)
    total_per_bin = win_counts.sum(axis=1)
    
    # Calculate rates
    clique_rate = (win_counts.get('Clique', 0) / total_per_bin).fillna(0)
    hyper_rate = (win_counts.get('Hyperwalk', 0) / total_per_bin).fillna(0)

    plt.figure(figsize=(10, 6))
    plt.plot(bin_centers, clique_rate, 'o-', color='#1f77b4', label='Clique Win Rate', linewidth=2)
    plt.plot(bin_centers, hyper_rate, 's-', color='#ff7f0e', label='Hyperwalk Win Rate', linewidth=2)
    plt.axhline(y=0.5, color='black', linestyle='--', alpha=0.3)
    
    plt.title(f"Model Win Rate vs Jaccard Index ({dataset_name})", fontsize=14)
    plt.xlabel("Mean Jaccard Index (Neighborhood Overlap)", fontsize=12)
    plt.ylabel("Win Probability", fontsize=12)
    plt.legend()
    plt.ylim(-0.05, 1.05)
    plt.grid(True, linestyle=':', alpha=0.6)

    

    if save_path:
        curve_out = os.path.join(save_path,"_win_rate_curve.png")
        plt.savefig(curve_out, bbox_inches='tight')
        print(f"Crossover plots and summary saved for {dataset_name}.")

    plt.show()
    return df

def analyze_shortest_paths(summary_folder: str, cfg: dict, dataset_name: str, base_path: str):
    """
    Analyzes Shortest Path Distance.
    (Fixed: Uses pd.crosstab to prevent broadcasting errors on empty bins)
    """
    
    base_path = os.path.join(base_path, dataset_name)

    
    if not os.path.exists(base_path):
        print(f"CRITICAL: Base path missing: {base_path}")
        return None

    files_by_trial = defaultdict(list)
    all_files = [f for f in os.listdir(summary_folder) if f.startswith("summary_run_") and f.endswith(".json")]
    name_pattern = re.compile(r"summary_run_(\d)")

    for fname in all_files:
        match = name_pattern.search(fname)
        if match:
            files_by_trial[int(match.group(1))].append(fname)

    # Storage
    data = []

    print(f"Calculating Shortest Paths for {dataset_name}...")
    
    sorted_trials = sorted(files_by_trial.keys())
    
    with tqdm(sorted_trials, desc=f"Path Analysis ({dataset_name})") as pbar:
        for trial_idx in pbar:
            trial_files = files_by_trial[trial_idx]
            
            # Load Matrices
            possible_names = [f"trial_{trial_idx:03d}", f"trial_00{trial_idx}", f"trial_{trial_idx}"]
            trial_dir = next((os.path.join(base_path, n) for n in possible_names if os.path.exists(os.path.join(base_path, n))), None)
            
            if not trial_dir: continue

            try:
                W = np.load(os.path.join(trial_dir, "W.npy"))
                node_map = np.load(os.path.join(trial_dir, "node_map.npy"), allow_pickle=True).item()
                
                # Optimization: Only add edges that exist
                rows, cols = np.where(W > 0)
                G = nx.Graph()
                G.add_edges_from(zip(rows, cols))
            except Exception:
                continue

            for filename in trial_files:
                try:
                    with open(os.path.join(summary_folder, filename), 'r') as f:
                        summary_data = json.load(f)
                except: continue

                if 'per_edge' not in summary_data: continue

                for edge in summary_data['per_edge']:
                    # 1. Determine Winner
                    h_f1 = float(edge.get('H_f1', 0.0))
                    c_f1 = float(edge.get('C_f1', 0.0))
                    
                    winner = None
                    if c_f1 > h_f1 + 0.05: winner = 'Clique'
                    elif h_f1 > c_f1 + 0.05: winner = 'Hyperwalk'
                    
                    if not winner: continue

                    # 2. Get IDs
                    if 'missing' not in edge or 'preserved' not in edge: continue
                    
                    def get_ids(node_list):
                        ids = []
                        for n in node_list:
                            tid = node_map.get(n)
                            if tid is None: tid = node_map.get(str(n))
                            if tid is None: tid = node_map.get(int(n)) if str(n).isdigit() else None
                            if tid is not None: ids.append(tid)
                        return ids

                    missing_ids = get_ids(edge['missing'])
                    preserved_ids = get_ids(edge['preserved'])
                    if not missing_ids or not preserved_ids: continue

                    # 3. Calculate Shortest Paths
                    dists = []
                    for m in missing_ids:
                        for p in preserved_ids:
                            try:
                                d = nx.shortest_path_length(G, source=p, target=m)
                                dists.append(d)
                            except nx.NetworkXNoPath:
                                dists.append(999) 
                    
                    if not dists: continue
                    
                    min_dist = np.min(dists)
                    avg_dist = np.mean([d for d in dists if d != 999]) if any(d != 999 for d in dists) else 999
                    
                    data.append({
                        'winner': winner,
                        'min_dist': min_dist,
                        'avg_dist': avg_dist
                    })

    # --- REPORT ---
    df = pd.DataFrame(data)
    if df.empty: 
        print(f"No valid path data found for {dataset_name}.")
        return

    print("\n" + "="*80)
    print(f"SHORTEST PATH ANALYSIS: {dataset_name.upper()}")
    print("="*80)

    # Binning
    bins = [0, 1.5, 2.5, 3.5, 4.5, 999]
    labels = ["1 Hop (Direct)", "2 Hops (Neighbor)", "3 Hops", "4+ Hops", "Disconnected"]
    
    df['dist_bin'] = pd.cut(df['min_dist'], bins=bins, labels=labels)
    
    # --- FIX IS HERE: USE PD.CROSSTAB ---
    # Crosstab safely handles frequencies and normalization even with empty bins/categories
    grouped = pd.crosstab(df['dist_bin'], df['winner'], normalize='index') * 100
    
    # Get raw counts for display
    counts = df['dist_bin'].value_counts().sort_index()
    
    print(f"{'Min Hop Dist':<20} | {'Count':<6} | {'Clique Win%':<12} | {'Hyper Win%':<12}")
    print("-" * 80)
    
    # Ensure all labels are printed even if missing in 'grouped'
    # (Reindex fills missing rows with 0.0)
    grouped = grouped.reindex(labels, fill_value=0.0)
    
    for lbl in labels:
        count = counts.get(lbl, 0)
        c_rate = grouped.loc[lbl].get('Clique', 0.0)
        h_rate = grouped.loc[lbl].get('Hyperwalk', 0.0)
        
        print(f"{lbl:<20} | {count:<6} | {c_rate:<12.1f} | {h_rate:<12.1f}")

    print("-" * 80)
    print("INTERPRETATION:")
    print("2 Hops: Clique Baseline domain (Triadic Closure).")
    print("3+ Hops: Hyperwalk domain (Long-range structural equivalence).")
    print("="*80)


def analyze_centrality_disparity(summary_folder: str, cfg: dict, dataset_name: str, save_path: str = None, base_path: str = None):
    """
    Investigates if Centrality Disparity (PageRank Ratio) discriminates between models.
    Hypothesis: Hyperwalk wins when Target Centrality >> Context Centrality.
    """
    
    base_path = os.path.join(base_path, dataset_name)
    
    if not os.path.exists(base_path):
        print(f"CRITICAL: Base path missing: {base_path}")
        return None

    # --- 1. File Grouping ---
    files_by_trial = defaultdict(list)
    all_files = [f for f in os.listdir(summary_folder) if f.startswith("summary_run_") and f.endswith(".json")]
    name_pattern = re.compile(r"summary_run_(\d)")

    for fname in all_files:
        match = name_pattern.search(fname)
        if match:
            files_by_trial[int(match.group(1))].append(fname)

    data_points = []
    
    print(f"\nAnalyzing Centrality Disparity for {dataset_name}...")
    
    sorted_trials = sorted(files_by_trial.keys())
    
    with tqdm(sorted_trials, desc=f"PageRank Analysis ({dataset_name})") as pbar:
        for trial_idx in pbar:
            trial_files = files_by_trial[trial_idx]
            
            # Locate Matrix Folder
            possible_names = [f"trial_{trial_idx:03d}", f"trial_00{trial_idx}", f"trial_{trial_idx}"]
            trial_dir = next((os.path.join(base_path, n) for n in possible_names if os.path.exists(os.path.join(base_path, n))), None)
            
            if not trial_dir: continue

            try:
                # Load W and Compute PageRank
                W = np.load(os.path.join(trial_dir, "W.npy"))
                node_map = np.load(os.path.join(trial_dir, "node_map.npy"), allow_pickle=True).item()
                
                # Create Graph for PageRank
                rows, cols = np.where(W > 0)
                G = nx.Graph()
                G.add_edges_from(zip(rows, cols))
                
                # Compute PageRank (Fast for these sizes)
                # We use alpha=0.85 (standard damping)
                pagerank = nx.pagerank(G, alpha=0.85)
                
            except Exception:
                continue

            for filename in trial_files:
                try:
                    with open(os.path.join(summary_folder, filename), 'r') as f:
                        data = json.load(f)
                except: continue

                if 'per_edge' not in data: continue

                for edge in data['per_edge']:
                    # 1. Determine Winner
                    h_f1 = float(edge.get('H_f1', 0.0))
                    c_f1 = float(edge.get('C_f1', 0.0))
                    
                    winner = None
                    if c_f1 > h_f1 + 0.05: winner = 'Clique'
                    elif h_f1 > c_f1 + 0.05: winner = 'Hyperwalk'
                    
                    if not winner: continue

                    # 2. Get IDs
                    if 'missing' not in edge or 'preserved' not in edge: continue
                    
                    def get_ids(node_list):
                        ids = []
                        for n in node_list:
                            tid = node_map.get(n)
                            if tid is None: tid = node_map.get(str(n))
                            if tid is None: tid = node_map.get(int(n)) if str(n).isdigit() else None
                            if tid is not None: ids.append(tid)
                        return ids

                    missing_ids = get_ids(edge['missing'])
                    preserved_ids = get_ids(edge['preserved'])
                    
                    if not missing_ids or not preserved_ids: continue

                    # 3. Compute Centrality Metrics
                    # Get PR for Missing (Target)
                    pr_target = [pagerank.get(n, 0) for n in missing_ids]
                    avg_pr_target = np.mean(pr_target) if pr_target else 0
                    
                    # Get PR for Context
                    pr_context = [pagerank.get(n, 0) for n in preserved_ids]
                    avg_pr_context = np.mean(pr_context) if pr_context else 0
                    
                    # Ratio: How much bigger is the Target than the Context?
                    # (Add epsilon to avoid div by zero)
                    ratio = avg_pr_target / (avg_pr_context + 1e-9)
                    
                    data_points.append({
                        'winner': winner,
                        'pr_target': avg_pr_target,
                        'pr_context': avg_pr_context,
                        'pr_ratio': ratio
                    })

    # --- ANALYSIS ---
    df = pd.DataFrame(data_points)
    if df.empty: return None

    print("\n" + "="*90)
    print(f"CENTRALITY DISPARITY REPORT: {dataset_name.upper()}")
    print("="*90)
    
    # 1. Statistical Comparison
    clique_df = df[df['winner'] == 'Clique']
    hyper_df = df[df['winner'] == 'Hyperwalk']
    
    print(f"{'Metric':<25} | {'Clique Wins (Mean)':<20} | {'Hyper Wins (Mean)':<20} | {'Sig'} {'Dir'}")
    print("-" * 90)
    
    def compare(col, name):
        if len(clique_df) < 2 or len(hyper_df) < 2: return
        mu_c = clique_df[col].mean()
        mu_h = hyper_df[col].mean()
        t, p = ttest_ind(clique_df[col], hyper_df[col], equal_var=False)
        sig = "***" if p < 0.001 else ("**" if p < 0.01 else "ns")
        direction = "(H > C)" if mu_h > mu_c else "(C > H)"
        print(f"{name:<25} | {mu_c:<20.6f} | {mu_h:<20.6f} | {sig:<3} {direction}")

    compare('pr_target', 'Target PageRank')
    compare('pr_context', 'Context PageRank')
    compare('pr_ratio', 'Ratio (Target/Ctx)')

    # 2. Binning the Ratio
    # We bin by Log Ratio because centrality scales exponentially
    # Ratio 1.0 = Peers. Ratio > 2.0 = Target is much more central.
    
    # Custom bins for ratio
    bins = [0, 0.5, 0.8, 1.2, 2.0, 5.0, 100.0]
    labels = ["Context Dominant (<0.5)", "Context Higher (0.5-0.8)", "Peers (0.8-1.2)", 
              "Target Higher (1.2-2.0)", "Target Dominant (2-5)", "Hub Target (>5)"]
    
    df['ratio_bin'] = pd.cut(df['pr_ratio'], bins=bins, labels=labels)
    
    grouped = pd.crosstab(df['ratio_bin'], df['winner'], normalize='index') * 100
    counts = df['ratio_bin'].value_counts().sort_index()
    
    print("-" * 90)
    print(f"{'Centrality Ratio':<25} | {'Count':<6} | {'Clique Win%':<12} | {'Hyper Win%':<12}")
    print("-" * 90)
    
    # Reindex to ensure all labels show
    grouped = grouped.reindex(labels, fill_value=0.0)
    
    for lbl in labels:
        count = counts.get(lbl, 0)
        c_rate = grouped.loc[lbl].get('Clique', 0.0)
        h_rate = grouped.loc[lbl].get('Hyperwalk', 0.0)
        print(f"{lbl:<25} | {count:<6} | {c_rate:<12.1f} | {h_rate:<12.1f}")
        
    print("-" * 90)
    print("INTERPRETATION:")
    print("Peers (Ratio ~1): Clique should perform best here (Homophily/Clustering).")
    print("Target Dominant (Ratio >2): Hyperwalk should win (Flow hierarchy).")
    print("="*90)
    
    if save_path:
        df.to_csv(save_path, index=False)
        print(f"Saved centrality data to {save_path}")

    return df




def analyze_degree_assortativity(cfg: dict, dataset_name: str, input_dir: str):
    """
    Calculates and displays the Global Degree Assortativity of the Hypergraph.
    
    Returns:
        rho (float): The assortativity coefficient.
    """
    
    input_dir = os.path.join(input_dir, dataset_name)
    # 1. Load the Hypergraph using your custom loader
    # Note: We use the function argument 'dataset_name' instead of cfg to ensure loop compatibility
    try:
        hypergraph_data = create_hypergraph(
            input_dir, dataset_name, cfg
        )
        # Unpack based on your structure (H, R, W, mappings...)
        H_obj = hypergraph_data[0] 
    except Exception as e:
        print(f"CRITICAL ERROR: Could not load hypergraph. {e}")
        return None

    # 2. Compute Assortativity
    # Check if it's a list (Temporal) or a single Hypergraph object
    is_temporal = isinstance(H_obj, list)
    
    if is_temporal:
        # If it's a list of snapshots, calculate mean
        rhos = []
        for h in H_obj:
            try:
                # XGI assortativity calculation
                r = xgi.degree_assortativity(h)
                if not np.isnan(r): rhos.append(r)
            except: continue
        
        rho = np.mean(rhos) if rhos else 0.0
        std_rho = np.std(rhos) if rhos else 0.0
    else:
        # Single static hypergraph
        try:
            rho = xgi.degree_assortativity(H_obj,kind='top-bottom',exact=True)
            std_rho = 0.0
        except Exception as e:
            print(f"Error calculating assortativity: {e}")
            rho = 0.0

    # 3. DISPLAY RESULTS
    print("\n" + "="*80)
    print(f"GLOBAL TOPOLOGY ANALYSIS: {dataset_name.upper()}")
    print("="*80)
    
    print(f"{'Metric':<30} | {'Value':<12}")
    print("-" * 80)
    
    if is_temporal:
        print(f"{'Assortativity (Mean)':<30} | {rho:<12.4f} (+/- {std_rho:.4f})")
    else:
        print(f"{'Assortativity (rho)':<30} | {rho:<12.4f}")

    print("-" * 80)

    # 4. INTERPRETATION
    # Assortative (>0): Hubs connect to Hubs (Rich Club) -> Clique often wins
    # Disassortative (<0): Hubs connect to Leaves (Stars) -> Hyperwalk often wins
    
    print("INTERPRETATION:")
    if rho > 0.05:
        print(f"   >> TYPE: Assortative (rho={rho:.2f})")
        print("   >> STRUCTURE: Hubs connect to other Hubs (Rich Club / Dense Cores).")
        print("   >> PREDICTION: 'Clique' baseline should perform well here.")
    elif rho < -0.05:
        print(f"   >> TYPE: Disassortative (rho={rho:.2f})")
        print("   >> STRUCTURE: Hubs connect to Leaves (Star / Hierarchy / Hub-Spoke).")
        print("   >> PREDICTION: 'Hyperwalk' should win (Flow finds bridges better than triangles).")
    else:
        print(f"   >> TYPE: Neutral / Random (rho={rho:.2f})")
        print("   >> STRUCTURE: No strong preference for mixing by degree.")

    print("="*80 + "\n")

    return rho

def analyze_assortativity_by_regime(summary_folder: str, cfg: dict, dataset_name: str, base_path: str = None):
    """
    Computes Degree Assortativity for specific structural regimes using GLOBAL node degrees.
    
    1. Loads global degrees from the full W matrix.
    2. Identifies edges where Clique wins vs Hyperwalk wins.
    3. Computes Pearson correlation of (k_u, k_v) for nodes u,v inside those specific edges.
    """
    
    # --- Configuration ---
    if base_path is None:
        experiment_type = cfg['experiments']['experiment_type']
        base_path = cfg['experiments'][experiment_type]['non_markov_P_Path']
        
    full_matrix_path = os.path.join(base_path, dataset_name)

    if not os.path.exists(full_matrix_path):
        print(f"CRITICAL: Matrix path missing: {full_matrix_path}")
        return None

    files_by_trial = defaultdict(list)
    all_files = [f for f in os.listdir(summary_folder) if f.startswith("summary_run_") and f.endswith(".json")]
    name_pattern = re.compile(r"summary_run_(\d)")

    for fname in all_files:
        match = name_pattern.search(fname)
        if match:
            files_by_trial[int(match.group(1))].append(fname)

    # 1. Collect Data & Global Degrees
    edge_cache = [] 
    
    # We need a robust way to get global degrees. 
    # Since different trials might have slightly different splits, we'll use the W from the first valid trial found
    # to serve as the "Ground Truth" for degrees.
    global_degrees = None
    
    print(f"Scanning edges to define structural regimes...")
    
    sorted_trials = sorted(files_by_trial.keys())
    
    with tqdm(sorted_trials, desc="Loading Edges") as pbar:
        for trial_idx in pbar:
            trial_files = files_by_trial[trial_idx]
            
            # Load Matrices
            possible_names = [f"trial_{trial_idx:03d}", f"trial_00{trial_idx}", f"trial_{trial_idx}"]
            trial_dir = next((os.path.join(full_matrix_path, n) for n in possible_names if os.path.exists(os.path.join(full_matrix_path, n))), None)
            if not trial_dir: continue

            try:
                W = np.load(os.path.join(trial_dir, "W.npy"))
                node_map = np.load(os.path.join(trial_dir, "node_map.npy"), allow_pickle=True).item()
                W_bool = (W > 0)
                
                # Capture Global Degrees from the first valid trial we see
                # (Assuming graph topology is relatively stable across trials or W represents the full graph)
                current_degrees = np.asarray(W.sum(axis=1), dtype=float).ravel()
                
                if global_degrees is None:
                    global_degrees = current_degrees
                    print(f"   [Info] Loaded Global Degrees from Trial {trial_idx} (N={len(global_degrees)})")
                
            except: continue

            for filename in trial_files:
                try:
                    with open(os.path.join(summary_folder, filename), 'r') as f:
                        data = json.load(f)
                except: continue

                if 'per_edge' not in data: continue

                for edge in data['per_edge']:
                    h_f1 = float(edge.get('H_f1', 0.0))
                    c_f1 = float(edge.get('C_f1', 0.0))
                    
                    winner = None
                    if c_f1 > h_f1 + 0.05: winner = 'Clique'
                    elif h_f1 > c_f1 + 0.05: winner = 'Hyperwalk'
                    
                    if not winner: continue 

                    if 'missing' not in edge or 'preserved' not in edge: continue
                    
                    def get_ids(node_list):
                        ids = []
                        for n in node_list:
                            tid = node_map.get(n)
                            if tid is None: tid = node_map.get(str(n))
                            if tid is None: tid = node_map.get(int(n)) if str(n).isdigit() else None
                            if tid is not None: ids.append(tid)
                        return ids

                    missing_ids = get_ids(edge['missing'])
                    preserved_ids = get_ids(edge['preserved'])
                    if not missing_ids or not preserved_ids: continue

                    # Jaccard
                    jaccard_scores = []
                    for m_idx in missing_ids:
                        for p_idx in preserved_ids:
                            n_m = W_bool[m_idx, :]
                            n_p = W_bool[p_idx, :]
                            inter = np.sum(n_m & n_p)
                            union = np.sum(n_m | n_p)
                            jaccard_scores.append(inter / union if union > 0 else 0)
                    
                    avg_jaccard = np.mean(jaccard_scores) if jaccard_scores else 0
                    
                    # Store indices of members for assortativity calc
                    full_edge_members = preserved_ids + missing_ids
                    
                    edge_cache.append({
                        'winner': winner,
                        'jaccard': avg_jaccard,
                        'members': full_edge_members
                    })

    if global_degrees is None:
        print("Error: Could not load any W matrix to determine global degrees.")
        return

    # --- PHASE 2: DEFINE REGIMES ---
    df = pd.DataFrame(edge_cache)
    if df.empty: return

    bins_j = [0.00, 0.02, 0.04, 0.06, 0.08, 0.10, 0.12, 0.14, 0.16, 0.18, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90, 1.00]
    labels_j = [f"{bins_j[i]:.2f}-{bins_j[i+1]:.2f}" for i in range(len(bins_j) - 1)]

    df['bin'] = pd.cut(df['jaccard'], bins=bins_j, labels=labels_j, include_lowest=True)
    grouped = pd.crosstab(df['bin'], df['winner'], normalize='index')
    
    regime_map = {}
    print("\nDefining Regimes:")
    for lbl in labels_j:
        if lbl not in grouped.index: continue
        h_rate = grouped.loc[lbl].get('Hyperwalk', 0.0)
        c_rate = grouped.loc[lbl].get('Clique', 0.0)
        regime = "Hyperwalk" if h_rate > c_rate else "Clique"
        regime_map[lbl] = regime

    # --- PHASE 3: CUSTOM ASSORTATIVITY ---
    # Logic adapted from xgi.degree_assortativity(kind="uniform")
    # But using fixed `global_degrees`
    
    edges_clique = []
    edges_hyper = []
    
    for _, row in df.iterrows():
        bin_label = row['bin']
        if bin_label not in regime_map: continue
        
        regime = regime_map[bin_label]
        members = row['members']
        
        if regime == "Clique":
            edges_clique.append(members)
        else:
            edges_hyper.append(members)

    def compute_custom_rho(edge_list, degrees):
        """
        Manual implementation of Pearson correlation of degrees for node pairs in edges.
        Matches XGI's 'uniform' method logic.
        """
        if not edge_list: return np.nan
        
        k1_list = []
        k2_list = []
        
        for members in edge_list:
            if len(members) < 2: continue
            
            # XGI logic: iterate over all permutations (u, v) in edge
            # This ensures (k_u, k_v) and (k_v, k_u) are both added
            for u, v in permutations(members, 2):
                if u >= len(degrees) or v >= len(degrees): continue
                k1_list.append(degrees[u])
                k2_list.append(degrees[v])
        
        if not k1_list: return np.nan
        
        # Compute Correlation
        rho = np.corrcoef(k1_list, k2_list)[0, 1]
        return rho

    print("\nComputing Global Assortativity for Regimes...")
    rho_c = compute_custom_rho(edges_clique, global_degrees)
    rho_h = compute_custom_rho(edges_hyper, global_degrees)

    # --- REPORT ---
    print("\n" + "="*80)
    print(f"TRUE TOPOLOGICAL ASSORTATIVITY: {dataset_name.upper()}")
    print("(Using Global Degrees on Regime-Specific Edges)")
    print("="*80)
    print(f"{'Regime':<20} | {'Edges':<8} | {'Assortativity (rho)':<20} | {'Interpretation'}")
    print("-" * 80)
    
    def interpret(r):
        if np.isnan(r): return "N/A"
        if r > 0.05: return "Assortative (Hub-Hub)"
        if r < -0.05: return "Disassortative (Hub-Leaf)"
        return "Neutral"

    print(f"{'Clique-Dominant':<20} | {len(edges_clique):<8} | {rho_c:<20.4f} | {interpret(rho_c)}")
    print(f"{'Hyperwalk-Dominant':<20} | {len(edges_hyper):<8} | {rho_h:<20.4f} | {interpret(rho_h)}")
    print("="*80)
    
    return {"rho_clique": rho_c, "rho_hyper": rho_h}

def analyze_crossover_points_summary(summary_folder: str, cfg: dict, save_path: str = None, dataset_name: str = None, base_path: str = None):
    """
    Collects granular structural data for every edge to plot a 'Phase Diagram'
    of model performance (Clique vs Hyperwalk).
    
    Captures:
    - Jaccard Similarity (Topology: Closed vs Open)
    - Degree Ratio (Topology: Star vs Peer)
    - Edge Size (Cardinality)
    """
    
    # --- Configuration ---
    if base_path is None:
        experiment_type = cfg['experiments']['experiment_type']
        base_path = cfg['experiments'][experiment_type]['non_markov_P_Path']
        
    full_matrix_path = os.path.join(base_path, dataset_name)

    if not os.path.exists(full_matrix_path):
        print(f"CRITICAL: Matrix path missing: {full_matrix_path}")
        return None

    files_by_trial = defaultdict(list)
    all_files = [f for f in os.listdir(summary_folder) if f.startswith("summary_run_") and f.endswith(".json")]
    name_pattern = re.compile(r"summary_run_(\d)")

    for fname in all_files:
        match = name_pattern.search(fname)
        if match:
            files_by_trial[int(match.group(1))].append(fname)

    # Storage
    data_points = []

    print(f"Collecting Phase Diagram data for {dataset_name}...")
    
    sorted_trials = sorted(files_by_trial.keys())
    
    with tqdm(sorted_trials, desc="Scanning Edges") as pbar:
        for trial_idx in pbar:
            trial_files = files_by_trial[trial_idx]
            
            # Load Matrices
            possible_names = [f"trial_{trial_idx:03d}", f"trial_00{trial_idx}", f"trial_{trial_idx}"]
            trial_dir = next((os.path.join(full_matrix_path, n) for n in possible_names if os.path.exists(os.path.join(full_matrix_path, n))), None)
            if not trial_dir: continue

            try:
                W = np.load(os.path.join(trial_dir, "W.npy"))
                node_map = np.load(os.path.join(trial_dir, "node_map.npy"), allow_pickle=True).item()
                W_bool = (W > 0)
                all_degrees = np.asarray(W.sum(axis=1), dtype=float).ravel()
            except: continue

            for filename in trial_files:
                try:
                    with open(os.path.join(summary_folder, filename), 'r') as f:
                        data = json.load(f)
                except: continue

                if 'per_edge' not in data: continue

                for edge in data['per_edge']:
                    # 1. Performance Data
                    h_f1 = float(edge.get('H_f1', 0.0))
                    c_f1 = float(edge.get('C_f1', 0.0))
                    margin = h_f1 - c_f1 # Positive = Hyperwalk wins, Negative = Clique wins
                    
                    winner = 'Tie'
                    if margin > 0.05: winner = 'Hyperwalk'
                    elif margin < -0.05: winner = 'Clique'
                    
                    # 2. Structure Data
                    if 'missing' not in edge or 'preserved' not in edge: continue
                    edge_size = len(edge.get('em_nodes', [])) # Total edge size
                    
                    def get_ids(node_list):
                        ids = []
                        for n in node_list:
                            tid = node_map.get(n)
                            if tid is None: tid = node_map.get(str(n))
                            if tid is None: tid = node_map.get(int(n)) if str(n).isdigit() else None
                            if tid is not None: ids.append(tid)
                        return ids

                    missing_ids = get_ids(edge['missing'])
                    preserved_ids = get_ids(edge['preserved'])
                    if not missing_ids or not preserved_ids: continue

                    # 3. Compute Metrics
                    jaccard_scores = []
                    for m_idx in missing_ids:
                        for p_idx in preserved_ids:
                            n_m = W_bool[m_idx, :]
                            n_p = W_bool[p_idx, :]
                            intersection = np.sum(n_m & n_p)
                            union = np.sum(n_m | n_p)
                            jaccard_scores.append(intersection / union if union > 0 else 0)
                    
                    avg_jaccard = np.mean(jaccard_scores) if jaccard_scores else 0
                    
                    target_deg = np.mean(all_degrees[missing_ids])
                    context_deg = np.mean(all_degrees[preserved_ids])
                    
                    # Ratio > 1: Predicting Up (Leaf -> Hub)
                    # Ratio < 1: Predicting Down (Hub -> Leaf)
                    deg_ratio = target_deg / context_deg if context_deg > 0 else 0.0

                    data_points.append({
                        'dataset': dataset_name,
                        'winner': winner,
                        'margin': margin,          # Continuous variable for color gradients
                        'edge_size': edge_size,    # As requested
                        'jaccard': avg_jaccard,    # The "Triangle" axis
                        'degree_ratio': deg_ratio, # The "Hierarchy" axis
                        'target_degree': target_deg,
                        'context_degree': context_deg
                    })

    # --- SAVE & RETURN ---
    df = pd.DataFrame(data_points)
    
    if save_path:
        df.to_csv(save_path, index=False)
        print(f"Saved Phase Diagram data ({len(df)} edges) to: {save_path}")
    
    return df


def analyze_hub_bridge_structure(summary_folder: str, cfg: dict, dataset_name: str, base_path: str = None):
    """
    Discriminates between 'Rich Club' (Senate) and 'Silo Bridge' (Email-EU) structures.
    
    Plots:
    X-Axis: Jaccard Similarity (Topology)
    Y-Axis: Edge Strength (log10(k_u * k_v)) -> Measure of 'Hub-ness' of the connection
    Color: Winner
    
    Hypothesis:
    - Senate: Points cluster in Top-Right (Hubs share neighbors).
    - Email-EU: Points cluster in Top-Left (Hubs do NOT share neighbors -> Bridges).
    """
    
    # --- Configuration ---
    if base_path is None:
        experiment_type = cfg['experiments']['experiment_type']
        base_path = cfg['experiments'][experiment_type]['non_markov_P_Path']
        
    full_matrix_path = os.path.join(base_path, dataset_name)
    if not os.path.exists(full_matrix_path): return None

    files_by_trial = defaultdict(list)
    all_files = [f for f in os.listdir(summary_folder) if f.startswith("summary_run_") and f.endswith(".json")]
    name_pattern = re.compile(r"summary_run_(\d)")
    for fname in all_files:
        match = name_pattern.search(fname)
        if match: files_by_trial[int(match.group(1))].append(fname)

    data_points = []
    print(f"Analyzing Hub-Bridge Structure for {dataset_name}...")
    
    sorted_trials = sorted(files_by_trial.keys())
    
    with tqdm(sorted_trials, desc="Scanning Edges") as pbar:
        for trial_idx in pbar:
            trial_files = files_by_trial[trial_idx]
            
            # Load Matrices
            possible_names = [f"trial_{trial_idx:03d}", f"trial_00{trial_idx}", f"trial_{trial_idx}"]
            trial_dir = next((os.path.join(full_matrix_path, n) for n in possible_names if os.path.exists(os.path.join(full_matrix_path, n))), None)
            if not trial_dir: continue

            try:
                W = np.load(os.path.join(trial_dir, "W.npy"))
                node_map = np.load(os.path.join(trial_dir, "node_map.npy"), allow_pickle=True).item()
                W_bool = (W > 0)
                all_degrees = np.asarray(W.sum(axis=1), dtype=float).ravel()
            except: continue

            for filename in trial_files:
                try:
                    with open(os.path.join(summary_folder, filename), 'r') as f:
                        data = json.load(f)
                except: continue

                if 'per_edge' not in data: continue

                for edge in data['per_edge']:
                    h_f1 = float(edge.get('H_f1', 0.0))
                    c_f1 = float(edge.get('C_f1', 0.0))
                    
                    winner = 'Tie'
                    if c_f1 > h_f1 + 0.05: winner = 'Clique'
                    elif h_f1 > c_f1 + 0.05: winner = 'Hyperwalk'
                    
                    if winner == 'Tie': continue

                    if 'missing' not in edge or 'preserved' not in edge: continue
                    
                    def get_ids(node_list):
                        ids = []
                        for n in node_list:
                            tid = node_map.get(n)
                            if tid is None: tid = node_map.get(str(n))
                            if tid is None: tid = node_map.get(int(n)) if str(n).isdigit() else None
                            if tid is not None: ids.append(tid)
                        return ids

                    missing_ids = get_ids(edge['missing'])
                    preserved_ids = get_ids(edge['preserved'])
                    if not missing_ids or not preserved_ids: continue

                    # Metrics
                    jaccard_scores = []
                    degree_products = []
                    
                    for m_idx in missing_ids:
                        for p_idx in preserved_ids:
                            # Jaccard
                            n_m = W_bool[m_idx, :]
                            n_p = W_bool[p_idx, :]
                            inter = np.sum(n_m & n_p)
                            union = np.sum(n_m | n_p)
                            jaccard_scores.append(intersection / union if union > 0 else 0)
                            
                            # Edge Strength (Product of Degrees)
                            # k_u * k_v is the standard measure for assortativity strength
                            k_m = all_degrees[m_idx]
                            k_p = all_degrees[p_idx]
                            degree_products.append(k_m * k_p)
                    
                    avg_jaccard = np.mean(jaccard_scores) if jaccard_scores else 0
                    max_edge_strength = np.max(degree_products) if degree_products else 0

                    data_points.append({
                        'dataset': dataset_name,
                        'winner': winner,
                        'jaccard': avg_jaccard,
                        'edge_strength': max_edge_strength
                    })

    # --- PLOTTING ---
    df = pd.DataFrame(data_points)
    if df.empty: return df

    # Transform Strength to Log Scale
    df['log_strength'] = np.log10(df['edge_strength'].replace(0, 1))
    
    plt.figure(figsize=(10, 6))
    
    # Scatter Plot
    sns.scatterplot(
        data=df, 
        x='jaccard', 
        y='log_strength', 
        hue='winner', 
        style='winner',
        palette={'Clique': '#d62728', 'Hyperwalk': '#1f77b4'},
        alpha=0.6,
        s=40
    )
    
    # Annotations for Regimes
    plt.title(f"Hub-Bridge Analysis: {dataset_name}\n(Why Email-EU differs from Senate)")
    plt.xlabel("Jaccard Similarity (Shared Neighbors)")
    plt.ylabel("Log Edge Strength (Hub-Hub Connection)")
    
    # Draw Quadrants
    # Top-Left: Hubs connecting without triangles (Silo Bridge) -> Hyperwalk
    # Top-Right: Hubs connecting with triangles (Rich Club) -> Clique
    # Bottom-Left: Leaves connecting to Leaves/Small Hubs (Weak Bridge) -> Hyperwalk
    
    plt.axvline(x=0.10, color='gray', linestyle='--')
    plt.axhline(y=df['log_strength'].mean(), color='gray', linestyle='--')
    
    plt.text(0.01, df['log_strength'].max()*0.9, "SILO BRIDGE\n(High Degree, Low Overlap)\nExpected: Hyperwalk", color='darkblue', fontweight='bold')
    plt.text(0.25, df['log_strength'].max()*0.9, "RICH CLUB\n(High Degree, High Overlap)\nExpected: Clique", color='darkred', fontweight='bold')
    
    plt.legend(title="Winner", loc='upper right')
    plt.grid(True, alpha=0.3)
    
    save_file = f"{dataset_name}_bridge_structure.png"
    plt.savefig(save_file, dpi=300)
    print(f"Plot saved to {save_file}")
    
    return df



import os
import json
import re
import numpy as np
import pandas as pd
import networkx as nx
from scipy.stats import ttest_ind
from collections import defaultdict
from itertools import permutations
from tqdm import tqdm
def plot_regime_distributions(summary_folder: str, cfg: dict, dataset_name: str, base_path: str = None):
    """
    Plots the full probability distributions (KDE) of structural features
    for 'Clique-Winning' vs 'Hyperwalk-Winning' edges.
    
    This resolves cases where 'Mean' values are similar but underlying structures differ.
    """
    
    # --- Configuration ---
    if base_path is None:
        experiment_type = cfg['experiments']['experiment_type']
        base_path = cfg['experiments'][experiment_type]['non_markov_P_Path']
        
    full_matrix_path = os.path.join(base_path, dataset_name)
    if not os.path.exists(full_matrix_path): return

    files_by_trial = defaultdict(list)
    all_files = [f for f in os.listdir(summary_folder) if f.startswith("summary_run_") and f.endswith(".json")]
    for fname in all_files:
        match = re.search(r"summary_run_(\d)", fname)
        if match: files_by_trial[int(match.group(1))].append(fname)

    # 1. Load Topology for Global Degrees
    print(f"Loading topology for {dataset_name}...")
    trial_dirs = [d for d in os.listdir(full_matrix_path) if d.startswith("trial_")]
    if not trial_dirs: return
    t_path = os.path.join(full_matrix_path, sorted(trial_dirs)[0])
    
    W = np.load(os.path.join(t_path, "W.npy"))
    node_map = np.load(os.path.join(t_path, "node_map.npy"), allow_pickle=True).item()
    all_degrees = np.asarray(W.sum(axis=1), dtype=float).ravel()
    W_bool = (W > 0)

    # 2. Collect Data
    data_points = []
    
    print("Collecting distribution data...")
    sorted_trials = sorted(files_by_trial.keys())
    
    # Limit to first few trials to avoid memory overload if dataset is huge
    for trial_idx in tqdm(sorted_trials[:3], desc="Scanning Trials"): 
        trial_files = files_by_trial[trial_idx]
        for filename in trial_files:
            try:
                with open(os.path.join(summary_folder, filename), 'r') as f:
                    data = json.load(f)
            except: continue
            
            if 'per_edge' not in data: continue

            for edge in data['per_edge']:
                h_f1 = float(edge.get('H_f1', 0.0))
                c_f1 = float(edge.get('C_f1', 0.0))
                
                winner = None
                if c_f1 > h_f1 + 0.05: winner = 'Clique'
                elif h_f1 > c_f1 + 0.05: winner = 'Hyperwalk'
                
                if not winner: continue

                if 'missing' not in edge or 'preserved' not in edge: continue
                
                # Get Node IDs
                def get_ids(n_list):
                    ids = []
                    for n in n_list:
                        tid = node_map.get(n)
                        if tid is None: tid = node_map.get(str(n))
                        if tid is None: tid = node_map.get(int(n)) if str(n).isdigit() else None
                        if tid is not None: ids.append(tid)
                    return ids

                missing_ids = get_ids(edge['missing'])
                preserved_ids = get_ids(edge['preserved'])
                if not missing_ids or not preserved_ids: continue

                # Compute Features
                jaccard_scores = []
                for m in missing_ids:
                    for p in preserved_ids:
                        n_m = W_bool[m, :]
                        n_p = W_bool[p, :]
                        inter = np.sum(n_m & n_p)
                        union = np.sum(n_m | n_p)
                        jaccard_scores.append(inter / union if union > 0 else 0)
                
                avg_jaccard = np.mean(jaccard_scores) if jaccard_scores else 0
                
                # Degrees
                ctx_deg = np.mean([all_degrees[i] for i in preserved_ids])
                tgt_deg = np.mean([all_degrees[i] for i in missing_ids])
                
                # Edge Strength (Hub-Hub metric)
                edge_strength = ctx_deg * tgt_deg

                data_points.append({
                    'winner': winner,
                    'jaccard': avg_jaccard,
                    'log_ctx_deg': np.log10(ctx_deg + 1),
                    'log_tgt_deg': np.log10(tgt_deg + 1),
                    'log_edge_strength': np.log10(edge_strength + 1)
                })

    df = pd.DataFrame(data_points)
    if df.empty: return

    # 3. Plot Distributions (KDE)
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle(f"Feature Distributions by Regime: {dataset_name}", fontsize=16, fontweight='bold')
    
    # Palette
    pal = {'Clique': '#D62728', 'Hyperwalk': '#1F77B4'}
    
    # A. Jaccard Distribution
    sns.kdeplot(data=df, x='jaccard', hue='winner', palette=pal, fill=True, alpha=0.3, ax=axes[0,0], common_norm=False)
    axes[0,0].set_title("1. Topological Overlap (Jaccard)")
    axes[0,0].set_xlabel("Jaccard Index")
    
    # B. Context Degree Distribution
    sns.kdeplot(data=df, x='log_ctx_deg', hue='winner', palette=pal, fill=True, alpha=0.3, ax=axes[0,1], common_norm=False)
    axes[0,1].set_title("2. Context Node Degree (Log10)")
    axes[0,1].set_xlabel("Log10 Degree")
    
    # C. Target Degree Distribution
    sns.kdeplot(data=df, x='log_tgt_deg', hue='winner', palette=pal, fill=True, alpha=0.3, ax=axes[1,0], common_norm=False)
    axes[1,0].set_title("3. Target Node Degree (Log10)")
    axes[1,0].set_xlabel("Log10 Degree")

    # D. Edge Strength Distribution
    sns.kdeplot(data=df, x='log_edge_strength', hue='winner', palette=pal, fill=True, alpha=0.3, ax=axes[1,1], common_norm=False)
    axes[1,1].set_title("4. Edge Strength (Ctx * Tgt)")
    axes[1,1].set_xlabel("Log10 (K_u * K_v)")
    
    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    
    save_file = f"{dataset_name}_regime_distributions.png"
    plt.savefig(save_file, dpi=300)
    print(f"Distributions saved to {save_file}")
    
    plt.show()




def analyze_hierarchical_scaling_hypergraph(cfg, dataset_name,input_dir):
    """
    Computes the Hierarchical Scaling Exponent (beta) using NATIVE Hypergraph Clustering.
    Formula: C_hyper(k) ~ k^(-beta)
    
    Distinguishes:
    - Rich Club (Senate): beta approx 0 (Hubs are clustered)
    - Hierarchical/Silo (Email): beta approx 1 (Hubs are bridges)
    """
    print(f"\nComputing Hypergraph Hierarchical Scaling for {dataset_name}...")
    
    input_dir = os.path.join(input_dir, dataset_name)
    # 1. Load the Hypergraph using your custom loader
    # Note: We use the function argument 'dataset_name' instead of cfg to ensure loop compatibility
    try:
        hypergraph_data, R, W, edge_role_mapping, node_map, edge_ID_mapping = create_hypergraph(
            input_dir, dataset_name, cfg
        )
        # Unpack based on your structure (H, R, W, mappings...)
        H = hypergraph_data[0]  # Assuming H is the first element
        print('H',H)
        print(f"   -> Hypergraph loaded with {H.num_nodes} nodes and {H.num_edges} hyperedges.") 
    except Exception as e:
        print(f"CRITICAL ERROR: Could not load hypergraph. {e}")
        return None


    # 2. Compute Native Hypergraph Metrics
    print("   -> Calculating Hypergraph Clustering Coefficient (this may take time)...")
    
    # XGI Clustering Coefficient
    # This measures the overlap of hyperedges at a node, not just projected triangles
    try:
        clustering_dict = xgi.clustering_coefficient(H)
    except Exception as e:
        print(f"   -> Error in xgi.clustering_coefficient: {e}")
        return None
        
    degree_dict = H.degree()
    
    # 3. Align Data
    nodes = list(H.nodes)
    data = pd.DataFrame({
        'k': [degree_dict[n] for n in nodes],
        'C': [clustering_dict[n] for n in nodes]
    })
    
    # Filter for log-log plot (k > 1 to allow for connections, C > 0 to allow log)
    data_clean = data[(data['k'] > 1) & (data['C'] > 0)].copy()
    
    if len(data_clean) < 10:
        print("   -> Not enough data points to fit scaling law.")
        return 0.0

    # 4. Fit Power Law: log(C) = A - beta * log(k)
    data_clean['log_k'] = np.log10(data_clean['k'])
    data_clean['log_C'] = np.log10(data_clean['C'])
    
    slope, intercept, r_val, p_val, std_err = linregress(
        data_clean['log_k'], data_clean['log_C']
    )
    
    beta = -slope # beta is positive decay
    
    # 5. Plotting
    plt.figure(figsize=(8, 6))
    
    # Scatter plot with low alpha to show density
    sns.scatterplot(data=data_clean, x='log_k', y='log_C', alpha=0.15, color='black', s=15, edgecolor=None)
    
    # Plot Trendline
    x_range = np.linspace(data_clean['log_k'].min(), data_clean['log_k'].max(), 100)
    y_pred = intercept + slope * x_range
    plt.plot(x_range, y_pred, color='red', lw=2.5, label=f'Scaling: $\\beta={beta:.2f}$ ($R^2={r_val**2:.2f}$)')
    
    plt.title(f"Hypergraph Hierarchical Scaling: {dataset_name}")
    plt.xlabel("Log10 Hyper-Degree (k)")
    plt.ylabel("Log10 Hypergraph Clustering C(k)")
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # Add Structural Annotation
    if beta < 0.3:
        plt.text(0.05, 0.05, "RICH CLUB\n(Hubs Clustered)", transform=plt.gca().transAxes, 
                 fontsize=12, color='purple', fontweight='bold')
    elif beta > 0.6:
        plt.text(0.05, 0.05, "HIERARCHY / SILOS\n(Hubs are Bridges)", transform=plt.gca().transAxes, 
                 fontsize=12, color='blue', fontweight='bold')
    
    save_path = f"{dataset_name}_hyper_scaling.png"
    plt.savefig(save_path, dpi=300)
    print(f"   -> Scaling plot saved to {save_path}")
    plt.show()

    # 6. Report
    print("\n" + "="*60)
    print(f"HYPERGRAPH TOPOLOGY DIAGNOSIS: {dataset_name.upper()}")
    print("="*60)
    print(f"Scaling Exponent (beta): {beta:.4f}")
    print(f"Correlation (R^2):       {r_val**2:.4f}")
    print("-" * 60)
    
    if beta < 0.3:
        print(">> INTERPRETATION: Rich Club / Assortative Core.")
        print("   High-degree nodes have HIGH clustering.")
        print("   -> Favors CLIQUE model (Triangles present at hubs).")
    elif beta > 0.6:
        print(">> INTERPRETATION: Hierarchical / Silo Bridges.")
        print("   High-degree nodes have LOW clustering (Bridges).")
        print("   -> Favors HYPERWALK model (Flow crosses holes).")
    else:
        print(">> INTERPRETATION: Mixed / Transition Regime.")
    print("="*60)

    return beta



def analyze_synthetic_structural_evolution(dataset_name, results_folder_path, graph_data_folder, output_path=None):
    """
    Aggregates ALL edges from ALL synthetic folds/splits to plot:
    X-Axis: Jaccard Index
    Y-Axis: Win Rate (%)
    
    This visualizes the 'Phase Transition' for the synthetic dataset.
    """
    
    # Correct path to graph data
    full_graph_data_folder = os.path.join(graph_data_folder, dataset_name)
    
    print(f"Generating Global Jaccard Phase Diagram for {dataset_name}...")

    # --- 1. DATA COLLECTION ---
    data_points = []
    
    # Find all result files
    files = glob.glob(os.path.join(results_folder_path, "summary_run_*_split_*.json"))
    filename_regex = re.compile(r"summary_run_(\d+)_split_(\d+)_")
    
    if not files:
        print("Error: No result files found.")
        return

    # Cache for W matrices (to avoid reloading 1000 times)
    # Key: (fold, split) -> (W, node_map)
    topology_cache = {}

    for file_path in tqdm(files, desc="Scanning Results"):
        filename = os.path.basename(file_path)
        match = filename_regex.search(filename)
        if not match: continue

        fold = int(match.group(1))
        split_idx = int(match.group(2))
        cache_key = (fold, split_idx)

        # A. Load Results
        try:
            with open(file_path, 'r') as f:
                res_json = json.load(f)
        except: continue
        
        if 'per_edge' not in res_json: continue

        # B. Load Topology (W Matrix) if not cached
        if cache_key not in topology_cache:
            # 1. Try Split-Specific W (Dynamic Graph)
            w_path = os.path.join(full_graph_data_folder, f"trial_{fold:03d}", f"split_{split_idx:03d}", "W.npy")
            
            # 2. Try Trial-Specific W (Static Graph)
            if not os.path.exists(w_path):
                w_path = os.path.join(full_graph_data_folder, f"trial_{fold:03d}", "W.npy")
            
            # 3. Try unpadded
            if not os.path.exists(w_path):
                w_path = os.path.join(full_graph_data_folder, f"trial_{fold}",f"split_{split_idx}", "W.npy")

            if os.path.exists(w_path):
                try:
                    W = np.load(w_path)
                    W_bool = (W > 0)
                    map_path = w_path.replace("W.npy", "node_map.npy")
                    node_map = np.load(map_path, allow_pickle=True).item() if os.path.exists(map_path) else {str(i): i for i in range(W.shape[0])}
                    topology_cache[cache_key] = (W_bool, node_map)
                except:
                    topology_cache[cache_key] = None
            else:
                topology_cache[cache_key] = None
        
        # Retrieve from cache
        topo_data = topology_cache[cache_key]
        if topo_data is None: continue
        W_bool, node_map = topo_data

        # C. Process Edges
        for edge in res_json['per_edge']:
            # 1. Determine Winner
            h_f1 = float(edge.get('H_f1', 0))
            c_f1 = float(edge.get('C_f1', 0))
            
            winner = None
            if c_f1 > h_f1 + 0.05: winner = 'Clique'
            elif h_f1 > c_f1 + 0.05: winner = 'Hyperwalk'
            else: continue # Tie

            # 2. Get Nodes
            if 'missing' not in edge or 'preserved' not in edge: continue
            
            def resolve(n_list):
                ids = []
                for n in n_list:
                    tid = node_map.get(n)
                    if tid is None: tid = node_map.get(str(n))
                    if tid is None: tid = node_map.get(int(n)) if str(n).isdigit() else None
                    if tid is not None: ids.append(tid)
                return ids

            m_ids = resolve(edge['missing'])
            p_ids = resolve(edge['preserved'])
            if not m_ids or not p_ids: continue

            # 3. Compute Jaccard
            j_scores = []
            for m in m_ids:
                for p in p_ids:
                    if m >= W_bool.shape[0] or p >= W_bool.shape[0]: continue
                    inter = np.sum(W_bool[m] & W_bool[p])
                    union = np.sum(W_bool[m] | W_bool[p])
                    j_scores.append(inter/union if union > 0 else 0)
            
            avg_jaccard = np.mean(j_scores) if j_scores else 0.0
            
            data_points.append({
                'winner': winner,
                'jaccard': avg_jaccard
            })

    # --- 2. AGGREGATE & PLOT ---
    if not data_points:
        print("No valid edges found.")
        return

    df = pd.DataFrame(data_points)
    
    # Define Bins for Jaccard (0.0 to 1.0)
    # Fine bins at low values, coarser at high values
    bins = [0.0, 0.02, 0.04, 0.06, 0.08, 0.10, 0.15, 0.20, 0.30, 0.50, 1.0]
    # Create labels as midpoints for plotting
    bin_labels = [(bins[i] + bins[i+1])/2 for i in range(len(bins)-1)]
    # Use string labels for the CSV/Table
    bin_str_labels = [f"{bins[i]:.2f}-{bins[i+1]:.2f}" for i in range(len(bins)-1)]

    df['bin_idx'] = pd.cut(df['jaccard'], bins=bins, labels=False, include_lowest=True)
    
    # Calculate Win Rates per Bin
    # 1. Count winners in each bin
    counts = df.groupby(['bin_idx', 'winner']).size().unstack(fill_value=0)
    # 2. Normalize to get percentages
    win_rates = counts.div(counts.sum(axis=1), axis=0) * 100
    
    # Prepare Plotting Data
    # Ensure all bins are present even if empty
    plot_x = []
    plot_y_clique = []
    plot_y_hyper = []
    
    print("\n--- Win Rate Table ---")
    print(f"{'Jaccard Range':<15} | {'Clique %':<10} | {'Hyperwalk %':<10} | {'Count':<8}")
    
    for idx, label_val in enumerate(bin_labels):
        if idx in win_rates.index:
            c_rate = win_rates.loc[idx].get('Clique', 0.0)
            h_rate = win_rates.loc[idx].get('Hyperwalk', 0.0)
            total = counts.loc[idx].sum()
            
            plot_x.append(label_val)
            plot_y_clique.append(c_rate)
            plot_y_hyper.append(h_rate)
            
            print(f"{bin_str_labels[idx]:<15} | {c_rate:<10.1f} | {h_rate:<10.1f} | {total:<8}")

    # --- PLOT ---
    plt.figure(figsize=(8, 6))
    
    # Plot curves with markers
    plt.plot(plot_x, plot_y_clique, 's--', color='red', label='Clique Baseline', markersize=8, linewidth=2)
    plt.plot(plot_x, plot_y_hyper, 'o-', color='blue', label='Hyperwalk', markersize=8, linewidth=2)
    
    plt.title(f"Synthetic Phase Transition: Win Rate vs. Jaccard\n({dataset_name})", fontsize=14, fontweight='bold')
    plt.xlabel("Jaccard Similarity (Topology)", fontsize=12)
    plt.ylabel("Win Rate (%)", fontsize=12)
    plt.grid(True, linestyle='--', alpha=0.5)
    plt.legend(fontsize=11)
    plt.ylim(-5, 105)
    plt.xlim(0, 0.4) # Focus on the transition zone (usually < 0.4)
    
    if output_path:
        if not os.path.exists(output_path): os.makedirs(output_path)
        save_file = os.path.join(output_path, f"{dataset_name}_jaccard_phase.png")
        plt.savefig(save_file, dpi=300)
        print(f"\nPlot saved to: {save_file}")
    
    plt.show()

def analyze_synthetic_global_topology(dataset_name, graph_data_folder):
    """
    Computes Global Topological Signatures for synthetic hypergraphs:
    1. Sparsity Ratio (<k>/N)
    2. Assortativity (using xgi.degree_assortativity(kind='uniform'))
    
    Verifies if the dataset matches the 'Email-EU Regime' (Sparse + Assortative).
    """
    
    # Correct path construction
    full_graph_data_folder = os.path.join(graph_data_folder, dataset_name)
    print(f"Analyzing Global Topology for {dataset_name}...")
    
    # Find W matrices (Incidence Matrices)
    w_files = glob.glob(os.path.join(full_graph_data_folder, "**", "W.npy"), recursive=True)
    
    if not w_files:
        print("Error: No W.npy files found.")
        return

    # Sample to save time if > 50 trials
    if len(w_files) > 50:
        np.random.seed(42)
        w_files = np.random.choice(w_files, 50, replace=False)
        
    stats = []

    for w_path in tqdm(w_files, desc="Computing Topology"):
        try:
            # 1. Load Matrix (Incidence: Nodes x Hyperedges)
            W = np.load(w_path)
            
            # 2. Construct Hypergraph
            # XGI assumes rows=nodes, cols=edges for incidence matrices
            H = xgi.Hypergraph(W)
            
            N = H.num_nodes
            if N == 0: continue
            
            # 3. Sparsity Ratio (<k> / N)
            # H.nodes.degree returns a Dict-like object of degrees
            degrees = np.array(list(H.nodes.degree.asdict().values()))
            avg_k = np.mean(degrees)
            sparsity_ratio = avg_k / N
            
            # 4. Assortativity (Uniform)
            # This measures correlation of degrees for nodes connected by hyperedges
            try:
                rho = xgi.degree_assortativity(H, kind="uniform")
            except:
                rho = np.nan

            stats.append({
                'N': N,
                'Avg Degree': avg_k,
                'Sparsity Ratio': sparsity_ratio,
                'Assortativity': rho
            })
            
        except Exception as e:
            # print(f"Warning: Failed on {w_path}: {e}")
            continue

    # --- AGGREGATE & REPORT ---
    if not stats:
        print("No valid statistics computed.")
        return

    df = pd.DataFrame(stats)
    mean_stats = df.mean()
    std_stats = df.std()
    
    print("\n" + "="*65)
    print(f"SYNTHETIC TOPOLOGY DIAGNOSIS: {dataset_name}")
    print("="*65)
    
    print(f"{'Metric':<25} | {'Mean':<10} | {'Std':<10} | {'Email-EU Ref'}")
    print("-" * 65)
    
    print(f"{'Nodes (N)':<25} | {int(mean_stats['N']):<10} | {std_stats['N']:<10.1f} | ~1000")
    print(f"{'Avg Degree <k>':<25} | {mean_stats['Avg Degree']:<10.2f} | {std_stats['Avg Degree']:<10.2f} | ~90")
    print(f"{'Sparsity (<k>/N)':<25} | {mean_stats['Sparsity Ratio']:<10.4f} | {std_stats['Sparsity Ratio']:<10.4f} | ~0.09 (Sparse)")
    print(f"{'Assortativity (Rho)':<25} | {mean_stats['Assortativity']:<10.4f} | {std_stats['Assortativity']:<10.4f} | ~0.13 (Assort.)")
    print("-" * 65)
    
    # Diagnosis Logic
    is_sparse = mean_stats['Sparsity Ratio'] < 0.20
    is_assortative = mean_stats['Assortativity'] > 0.02
    
    print("\nCONCLUSION:")
    if is_sparse and is_assortative:
        print(">> MATCH CONFIRMED: Dataset is SPARSE and ASSORTATIVE.")
        print("   This exactly replicates the 'Email-EU' structural regime.")
        print("   -> Explains why Hyperwalk dominates (Silo Bridge Logic).")
    elif not is_sparse:
        print(">> MISMATCH: Dataset is too DENSE (Saturated).")
        print("   Likely resembles 'Senate-Bills' (Global Gravity / Noise).")
    elif not is_assortative:
        print(">> MISMATCH: Dataset is DISASSORTATIVE (Star-like).")
        print("   Likely resembles 'US Cables' (Preferential Attachment).")
        
    print("="*65)


def analyze_synthetic_2d_regimes(cfg, dataset_name, results_folder_path, graph_data_folder, output_path=None):
    """
    Analyzes the 2D Phase Space and VERIFIES the topology of every generated graph.
    
    Outputs:
      1. A table showing the ACTUAL Mean Density and Assortativity for each regime.
      2. The Win Rate vs. Jaccard plots for the 4 regimes.
    """
    
    # --- 1. SETUP & GRID RECONSTRUCTION ---
    full_graph_data_folder = os.path.join(graph_data_folder, dataset_name)
    print(f"Analyzing 2D Regimes for: {dataset_name}")
    
    # Get Config / Grid Parameters
    try:
        net_cfg = cfg.get("networks", {}).get(dataset_name, cfg.get(dataset_name, {}))
        
        rho_range = net_cfg.get("rho_range", [-0.9, 0.9])
        nb_rho = net_cfg.get("nb_rho_values", 10)
        rholist = np.linspace(rho_range[0], rho_range[1], num=nb_rho)
        
        ratio_range = net_cfg.get("density_ratio_range", [0.1, 3.0])
        nb_ratio = net_cfg.get("nb_ratio_values", 10)
        ratiolist = np.linspace(ratio_range[0], ratio_range[1], num=nb_ratio)
        
        print(f"Grid Target: {nb_rho} Rho x {nb_ratio} Ratio = {nb_rho * nb_ratio} Splits")
    except Exception as e:
        print(f"Config Error: {e}")
        return

    # --- 2. DATA COLLECTION & METRIC CALCULATION ---
    data_points = []
    
    files = glob.glob(os.path.join(results_folder_path, "summary_run_*_split_*.json"))
    filename_regex = re.compile(r"summary_run_(\d+)_split_(\d+)_")
    
    # Storage for topological stats per regime
    # Key: Regime -> List of (Density, Assortativity)
    regime_stats = {
        'Assortative-Sparse': [], 'Assortative-Dense': [],
        'Disassortative-Sparse': [], 'Disassortative-Dense': []
    }
    
    # Cache to avoid re-calculating expensive XGI metrics for the same split
    # Key: (fold, split_idx) -> (W_bool, node_map, metrics_dict)
    topology_cache = {}

    print(f"Processing {len(files)} files...")

    for file_path in tqdm(files, desc="Analyzing Graphs"):
        match = filename_regex.search(os.path.basename(file_path))
        if not match: continue

        fold = int(match.group(1))
        split_idx = int(match.group(2))
        
        # A. Map Split -> Target Parameters
        if split_idx >= len(rholist) * len(ratiolist): continue
        
        rho_idx = split_idx // nb_ratio
        ratio_idx = split_idx % nb_ratio
        
        target_rho = rholist[rho_idx]
        target_ratio = ratiolist[ratio_idx]
        
        # B. Define Regime (Based on Targets)
        struct_label = "Assortative" if target_rho >= 0 else "Disassortative"
        dens_label = "Dense" if target_ratio >= 1.0 else "Sparse"
        regime = f"{struct_label}-{dens_label}"

        # C. Load Topology & Calculate Metrics
        cache_key = (fold, split_idx)
        
        if cache_key not in topology_cache:
            # 1. Locate W Matrix
            w_paths = [
                os.path.join(full_graph_data_folder, f"trial_{fold:03d}", f"split_{split_idx}W.npy"),
                os.path.join(full_graph_data_folder, f"trial_{fold}", f"split_{split_idx}W.npy"),
                os.path.join(full_graph_data_folder, f"split_{split_idx}W.npy")
            ]
            
            W_bool, node_map, metrics = None, None, None
            
            for p in w_paths:
                if os.path.exists(p):
                    try:
                        # Load Incidence Matrix
                        W = np.load(p)
                        W_bool = (W > 0)
                        
                        # --- TOPOLOGY METRICS ---
                        # 1. Density (<k>/N)
                        N = W.shape[0]
                        degrees = np.sum(W_bool, axis=1) # Row sum = Node Degree
                        avg_k = np.mean(degrees)
                        actual_density = avg_k / N if N > 0 else 0
                        
                        # 2. Assortativity (Using XGI)
                        try:
                            # Create Hypergraph from Incidence Matrix
                            H_temp = xgi.Hypergraph(W)
                            # Calculate uniform assortativity (Higher-order correlation)
                            actual_assort = xgi.degree_assortativity(H_temp, kind="uniform")
                            if np.isnan(actual_assort): actual_assort = 0.0
                        except:
                            actual_assort = 0.0 # Fallback
                            
                        metrics = {'density': actual_density, 'assortativity': actual_assort}
                        
                        # Load Map
                        map_p = p.replace("W.npy", "node_map.npy")
                        if not os.path.exists(map_p):
                            map_p = os.path.join(os.path.dirname(p), f"split_{split_idx}node_map.npy")
                            
                        if os.path.exists(map_p):
                            node_map = np.load(map_p, allow_pickle=True).item()
                        else:
                            node_map = {str(i): i for i in range(N)}
                        break
                    except Exception as e:
                        # print(f"Error reading graph {p}: {e}")
                        continue
            
            topology_cache[cache_key] = (W_bool, node_map, metrics)
        
        topo_data = topology_cache[cache_key]
        if topo_data is None or topo_data[0] is None: continue
        
        W_bool, node_map, metrics = topo_data
        
        # D. Store Graph Metrics for Regime Summary
        # We store once per unique graph (fold/split combination)
        # Using a set check in the outer scope or simply appending and averaging later
        # Here we append; calculating mean later will be weighted by number of edges processed if we aren't careful.
        # Better: Store unique values in a separate dict to avoid duplicates.
        # But for the print table, duplicates (same split processed twice for different edges? No, 1 file = 1 split) are fine.
        
        regime_stats[regime].append(metrics)

        # E. Process Edges (Win Rate)
        try:
            with open(file_path, 'r') as f:
                res_json = json.load(f)
        except: continue
        
        if 'per_edge' not in res_json: continue

        for edge in res_json['per_edge']:
            h_f1 = float(edge.get('H_f1', 0))
            c_f1 = float(edge.get('C_f1', 0))
            
            if c_f1 > h_f1 + 0.05: winner = 'Clique'
            elif h_f1 > c_f1 + 0.05: winner = 'Hyperwalk'
            else: continue 

            # Resolve Nodes
            def resolve(n_list):
                ids = []
                for n in n_list:
                    tid = node_map.get(n)
                    if tid is None: tid = node_map.get(str(n))
                    if tid is None and str(n).isdigit(): tid = node_map.get(int(n))
                    if tid is not None: ids.append(tid)
                return ids

            m_ids = resolve(edge.get('missing', []))
            p_ids = resolve(edge.get('preserved', []))
            if not m_ids or not p_ids: continue

            # Calc Jaccard
            j_scores = []
            for m in m_ids:
                for p in p_ids:
                    if m >= W_bool.shape[0] or p >= W_bool.shape[0]: continue
                    inter = np.sum(W_bool[m] & W_bool[p])
                    union = np.sum(W_bool[m] | W_bool[p])
                    j_scores.append(inter/union if union > 0 else 0)
            avg_jaccard = np.mean(j_scores) if j_scores else 0.0
            
            data_points.append({
                'regime': regime,
                'winner': winner,
                'jaccard': avg_jaccard
            })

    # --- 3. PRINT TOPOLOGY VERIFICATION TABLE ---
    print("\n" + "="*80)
    print("TOPOLOGY VERIFICATION: Actual Metrics per Regime")
    print("="*80)
    print(f"{'Regime':<25} | {'Count':<6} | {'Avg Density (<k>/N)':<20} | {'Avg Assortativity':<20}")
    print("-" * 80)
    
    for reg in ['Disassortative-Sparse', 'Disassortative-Dense', 'Assortative-Sparse', 'Assortative-Dense']:
        stats = regime_stats[reg]
        if not stats:
            print(f"{reg:<25} | {'0':<6} | {'N/A':<20} | {'N/A':<20}")
            continue
            
        # Calculate means
        densities = [s['density'] for s in stats]
        assorts = [s['assortativity'] for s in stats]
        
        avg_dens = np.mean(densities)
        avg_assort = np.mean(assorts)
        count = len(stats)
        
        # Validations
        dens_check = "✅" if ("Sparse" in reg and avg_dens < 1.0) or ("Dense" in reg and avg_dens >= 1.0) else "⚠️"
        assort_check = "✅" if ("Dis" in reg and avg_assort < 0) or ("Assortative" in reg and "Dis" not in reg and avg_assort > 0) else "⚠️"
        
        print(f"{reg:<25} | {count:<6} | {avg_dens:<6.3f} {dens_check:<13} | {avg_assort:<6.3f} {assort_check:<13}")
    print("="*80 + "\n")

    # --- 4. PLOT PHASE TRANSITIONS ---
    if not data_points:
        print("No valid edge data found.")
        return

    df = pd.DataFrame(data_points)
    bins = [0.0, 0.02, 0.05, 0.1, 0.2, 0.3, 0.5, 1.0]
    bin_centers = [(bins[i] + bins[i+1])/2 for i in range(len(bins)-1)]
    df['j_bin'] = pd.cut(df['jaccard'], bins=bins, labels=bin_centers, include_lowest=True)
    
    summary = df.groupby(['regime', 'j_bin'])['winner'].value_counts(normalize=True).unstack(fill_value=0) * 100
    summary = summary.reset_index()
    
    regimes_order = [
        'Disassortative-Sparse', 'Assortative-Sparse',
        'Disassortative-Dense', 'Assortative-Dense'
    ]
    
    fig, axes = plt.subplots(2, 2, figsize=(14, 10), sharex=True, sharey=True)
    axes = axes.flatten()
    
    for i, target_regime in enumerate(regimes_order):
        ax = axes[i]
        subset = summary[summary['regime'] == target_regime]
        
        ax.set_title(target_regime, fontweight='bold', fontsize=12)
        ax.grid(True, linestyle=':', alpha=0.6)
        ax.set_ylim(-5, 105)
        ax.set_xlim(0, 0.5)
        
        if subset.empty:
            ax.text(0.25, 50, "No Data", ha='center', color='gray')
            continue
            
        if 'Clique' in subset.columns:
            ax.plot(subset['j_bin'], subset['Clique'], 's--', color='#d62728', label='Clique (Gravity)', linewidth=2)
        if 'Hyperwalk' in subset.columns:
            ax.plot(subset['j_bin'], subset['Hyperwalk'], 'o-', color='#1f77b4', label='Hyperwalk (Flow)', linewidth=2)
    
    axes[0].legend(loc='lower right', fontsize=10)
    fig.text(0.5, 0.04, 'Jaccard Similarity', ha='center', fontsize=14)
    fig.text(0.04, 0.5, 'Win Rate (%)', va='center', rotation='vertical', fontsize=14)
    plt.tight_layout(rect=[0.05, 0.05, 1, 1])
    
    if output_path:
        if not os.path.exists(output_path): os.makedirs(output_path)
        plt.savefig(os.path.join(output_path, f"{dataset_name}_verified_regimes.png"), dpi=300)
        
    plt.show()


import os
import glob
import re
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from tqdm import tqdm
import xgi

def compare_synthetic_vs_real(cfg, dataset_name, results_folder_path, graph_data_folder, real_results_folder, output_path=None):
    """
    Compares the Synthetic 2D Grid against 3 Real-World Baselines.
    
    1. Reconstructs the 10x10 Synthetic Grid.
    2. Groups Synthetic Data into 4 Regimes.
    3. Overlays Real-World Curves on their matching Regime.
    """
    
    # --- 1. CONFIGURATION ---
    print(f"--- Starting Comparison: {dataset_name} vs Reality ---")
    
    # Grid Parameters (Default to 10x10 if missing)
    net_cfg = cfg.get("networks", {}).get(dataset_name, {})
    
    rho_range = net_cfg.get("rho_range", [-0.9, 0.9])
    nb_rho = net_cfg.get("nb_rho_values", 10)
    rholist = np.linspace(rho_range[0], rho_range[1], num=nb_rho)
    
    ratio_range = net_cfg.get("density_ratio_range", [0.1, 3.0])
    nb_ratio = net_cfg.get("nb_ratio_values", 10)
    ratiolist = np.linspace(ratio_range[0], ratio_range[1], num=nb_ratio)
    
    print(f"Synthetic Grid: {nb_rho} Rho x {nb_ratio} Ratio ({nb_rho * nb_ratio} splits)")

    # --- 2. LOAD SYNTHETIC DATA ---
    print("Loading Synthetic Results...")
    syn_data = []
    
    files = glob.glob(os.path.join(results_folder_path, "summary_run_*_split_*.json"))
    filename_regex = re.compile(r"summary_run_(\d+)_split_(\d+)_")
    
    # Cache for topology (W matrices) to speed up Jaccard calc
    topology_cache = {}

    for file_path in tqdm(files, desc="Processing Synthetic"):
        match = filename_regex.search(os.path.basename(file_path))
        if not match: continue
        
        fold, split_idx = int(match.group(1)), int(match.group(2))
        
        # A. Map Split -> Parameters
        if split_idx >= len(rholist) * len(ratiolist): continue
        
        rho_idx = split_idx // nb_ratio
        ratio_idx = split_idx % nb_ratio
        
        # B. Define Regime
        # Rho > 0 = Assortative, Ratio > 1.0 = Dense
        curr_rho = rholist[rho_idx]
        curr_ratio = ratiolist[ratio_idx]
        
        s_lbl = "Assortative" if curr_rho >= 0 else "Disassortative"
        d_lbl = "Dense" if curr_ratio >= 1.0 else "Sparse"
        regime = f"{s_lbl}-{d_lbl}"

        # C. Load Topology (W) for Jaccard
        cache_key = (fold, split_idx)
        if cache_key not in topology_cache:
            # Try multiple path formats
            paths = [
                os.path.join(graph_data_folder, dataset_name, f"trial_{fold:03d}", f"split_{split_idx}W.npy"),
                os.path.join(graph_data_folder, dataset_name, f"split_{split_idx}W.npy")
            ]
            W_bool, node_map = None, None
            for p in paths:
                if os.path.exists(p):
                    try:
                        W = np.load(p)
                        W_bool = (W > 0)
                        # Try map
                        mp = p.replace("W.npy", "node_map.npy")
                        if not os.path.exists(mp): mp = os.path.join(os.path.dirname(p), f"split_{split_idx}node_map.npy")
                        node_map = np.load(mp, allow_pickle=True).item() if os.path.exists(mp) else {str(i):i for i in range(W.shape[0])}
                        break
                    except: continue
            topology_cache[cache_key] = (W_bool, node_map)
        
        W_bool, node_map = topology_cache[cache_key]
        
        # D. Process Edges
        try:
            with open(file_path, 'r') as f: res = json.load(f)
        except: continue
        
        for edge in res.get('per_edge', []):
            h, c = float(edge.get('H_f1', 0)), float(edge.get('C_f1', 0))
            if c > h + 0.05: winner = 'Clique'
            elif h > c + 0.05: winner = 'Hyperwalk'
            else: continue
            
            # Jaccard Calculation
            jac = edge.get('jaccard') # Use pre-calc if available
            if jac is None and W_bool is not None:
                # Calc manually
                try:
                    def get_id(x): return node_map.get(x) or node_map.get(str(x)) or (node_map.get(int(x)) if str(x).isdigit() else None)
                    m_ids = [get_id(x) for x in edge.get('missing', []) if get_id(x) is not None]
                    p_ids = [get_id(x) for x in edge.get('preserved', []) if get_id(x) is not None]
                    
                    scores = []
                    for m in m_ids:
                        for p in p_ids:
                            if m < W_bool.shape[0] and p < W_bool.shape[0]:
                                inter = np.sum(W_bool[m] & W_bool[p])
                                union = np.sum(W_bool[m] | W_bool[p])
                                scores.append(inter/union if union > 0 else 0)
                    jac = np.mean(scores) if scores else 0
                except: jac = 0
            
            if jac is not None:
                syn_data.append({'regime': regime, 'winner': winner, 'jaccard': jac})

    # --- 3. LOAD REAL DATA ---
    print("Loading Real-World Baselines...")
    
    # Define Matches: (Real Name, Synthetic Regime, Display Label, Color)
    matches = [
        ('email-eu', 'Assortative-Sparse', 'Email-EU (Silos)', '#2ca02c'),
        ('us-cables', 'Disassortative-Dense', 'US Cables (Stars)', '#ff7f0e'),
        ('senate-bills', 'Assortative-Dense', 'Senate (Rich Club)', '#9467bd')
    ]
    
    real_curves = {}
    
    for real_name, _, _, _ in matches:
        # Search for files
        r_files = glob.glob(os.path.join(real_results_folder, real_name, "**", "*.json"), recursive=True)
        if not r_files: r_files = glob.glob(os.path.join(real_results_folder, f"*{real_name}*.json"))
        
        edges = []
        # We need W for Jaccard if not in JSON
        w_path = os.path.join(graph_data_folder, real_name, "W.npy")
        W_real = (np.load(w_path) > 0) if os.path.exists(w_path) else None
        
        for rf in r_files:
            try:
                with open(rf, 'r') as f: r_json = json.load(f)
            except: continue
            
            for edge in r_json.get('per_edge', []):
                h, c = float(edge.get('H_f1', 0)), float(edge.get('C_f1', 0))
                if c > h + 0.05: winner = 'Clique'
                elif h > c + 0.05: winner = 'Hyperwalk'
                else: continue
                
                # Jaccard (Reuse same logic or assume pre-calc)
                jac = edge.get('jaccard')
                if jac is None and W_real is not None:
                    # Simplified assumption: Indices match 0..N
                    try:
                        m, p = int(edge['missing'][0]), int(edge['preserved'][0])
                        inter = np.sum(W_real[m] & W_real[p])
                        union = np.sum(W_real[m] | W_real[p])
                        jac = inter/union if union > 0 else 0
                    except: jac = 0
                
                if jac is not None: edges.append({'winner': winner, 'jaccard': jac})
        
        if edges:
            df = pd.DataFrame(edges)
            # Binning
            bins = [0.0, 0.05, 0.1, 0.2, 0.3, 0.5, 1.0]
            df['bin'] = pd.cut(df['jaccard'], bins=bins, labels=[(bins[i]+bins[i+1])/2 for i in range(len(bins)-1)])
            curve = df.groupby('bin')['winner'].value_counts(normalize=True).unstack(fill_value=0) * 100
            real_curves[real_name] = curve.get('Hyperwalk', pd.Series(0, index=curve.index))

    # --- 4. PLOTTING ---
    print("Generating Comparison Plot...")
    syn_df = pd.DataFrame(syn_data)
    
    # Bin Synthetic
    bins = [0.0, 0.05, 0.1, 0.2, 0.3, 0.5, 1.0]
    syn_df['bin'] = pd.cut(syn_df['jaccard'], bins=bins, labels=[(bins[i]+bins[i+1])/2 for i in range(len(bins)-1)])
    
    fig, axes = plt.subplots(1, 3, figsize=(18, 5.5), sharey=True)
    
    for i, (real_name, syn_regime, label, color) in enumerate(matches):
        ax = axes[i]
        
        # A. Plot Real Curve (Solid)
        if real_name in real_curves:
            ax.plot(real_curves[real_name].index, real_curves[real_name], 
                    color=color, label=label, linewidth=3, marker='s', markersize=7)
        else:
            ax.text(0.5, 0.5, "Real Data Missing", ha='center', transform=ax.transAxes)

        # B. Plot Synthetic Curve (Dashed Black)
        sub = syn_df[syn_df['regime'] == syn_regime]
        if not sub.empty:
            s_curve = sub.groupby('bin')['winner'].value_counts(normalize=True).unstack(fill_value=0) * 100
            if 'Hyperwalk' in s_curve.columns:
                ax.plot(s_curve.index, s_curve['Hyperwalk'], 
                        color='black', linestyle='--', label=f'Sim: {syn_regime}', 
                        linewidth=2, marker='o', markersize=5, alpha=0.8)
        
        ax.set_title(f"{label}\n(Target: {syn_regime})", fontweight='bold', fontsize=11)
        ax.set_ylim(0, 105)
        ax.set_xlim(0, 0.6)
        ax.grid(True, linestyle=':', alpha=0.6)
        ax.legend(fontsize=9, loc='best')
        ax.set_xlabel("Jaccard Similarity", fontsize=11)

    axes[0].set_ylabel("Hyperwalk Win Rate (%)", fontsize=12)
    plt.tight_layout()
    
    if output_path:
        out_f = os.path.join(output_path, "Real_vs_Synthetic_Comparison.png")
        plt.savefig(out_f, dpi=300)
        print(f"Plot saved to: {out_f}")
        
    plt.show()


import os
import glob
import re
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from tqdm import tqdm


def analyze_synthetic_structural_evolution_per_split(dataset_name, results_folder_path, graph_data_folder, output_path=None):
    """
    Generates a SEPARATE plot for each split to visualize the evolution of the 
    Phase Transition curve across the synthetic parameter sweep.
    
    Output: One PNG image per split (e.g., 'Phase_Split_0.png', 'Phase_Split_1.png'...)
    """
    
    full_graph_data_folder = os.path.join(graph_data_folder, dataset_name)
    if output_path and not os.path.exists(output_path):
        os.makedirs(output_path)
    
    print(f"Generating Per-Split Phase Diagrams for {dataset_name}...")

    # Find all result files
    files = glob.glob(os.path.join(results_folder_path, "summary_run_*_split_*.json"))
    filename_regex = re.compile(r"summary_run_(\d+)_split_(\d+)_")
    
    if not files:
        print("Error: No result files found.")
        return

    # Sort files to process in order (Split 0, Split 1...)
    # We use a tuple sort key: (split_idx, fold_idx)
    def file_sort_key(f):
        m = filename_regex.search(os.path.basename(f))
        return (int(m.group(2)), int(m.group(1))) if m else (0, 0)
    
    files.sort(key=file_sort_key)

    # Cache for W matrices
    topology_cache = {}

    for file_path in tqdm(files, desc="Processing Splits"):
        print('file_path', file_path)
        if 'inf' not in file_path.lower(): 
            continue
        print(f"Processing file: {file_path}")
        filename = os.path.basename(file_path)
        match = filename_regex.search(filename)
        if not match: continue

        fold = int(match.group(1))
        split_idx = int(match.group(2))
        
        # --- 1. DATA COLLECTION FOR THIS SPLIT ---
        data_points = []
        
        try:
            with open(file_path, 'r') as f:
                res_json = json.load(f)
        except:
            print(f"Skipping corrupt file: {filename}")
            continue
        
        if 'per_edge' not in res_json: continue

        # --- 2. LOAD TOPOLOGY (W) ---
        cache_key = (fold, split_idx)
        if cache_key not in topology_cache:
            # 1. Try Split-Specific W (Dynamic Graph)
            w_path = os.path.join(full_graph_data_folder, f"trial_00{fold:03d}", f"split_{split_idx:03d}" + "W.npy")
            # 2. Try simple format
            if not os.path.exists(w_path):
                 w_path = os.path.join(full_graph_data_folder, f"trial_00{fold}", f"split_{split_idx}" + "W.npy")
            # 3. Try Trial-Specific W (Static Graph)
            if not os.path.exists(w_path):
                print('path', w_path)
                print(f"Warning: Missing W matrix for Trial {fold}, Split {split_idx}. Skipping.")

            if os.path.exists(w_path):
                try:
                    W = np.load(w_path)
                    W_bool = (W > 0)
                    map_path = w_path.replace("W.npy", "node_map.npy")
                    node_map = np.load(map_path, allow_pickle=True).item() if os.path.exists(map_path) else {str(i): i for i in range(W.shape[0])}
                    topology_cache[cache_key] = (W_bool, node_map)
                except:
                    topology_cache[cache_key] = None
            else:
                topology_cache[cache_key] = None
        
        topo_data = topology_cache[cache_key]
        if topo_data is None: 
            print(f"Warning: Missing topology for Trial {fold}, Split {split_idx}. Skipping.")
            # If we can't load W, we can't calc Jaccard, skip this split
            continue
            
        W_bool, node_map = topo_data

        # --- 3. PROCESS EDGES ---
        for edge in res_json['per_edge']:
            h_f1 = float(edge.get('H_f1', 0))
            c_f1 = float(edge.get('C_f1', 0))
            
            winner = None
            if c_f1 > h_f1 + 0.05: winner = 'Clique'
            elif h_f1 > c_f1 + 0.05: winner = 'Hyperwalk'
            else: continue # Tie

            # Resolve Nodes
            if 'missing' not in edge or 'preserved' not in edge: continue
            
            def resolve(n_list):
                ids = []
                for n in n_list:
                    tid = node_map.get(n)
                    if tid is None: tid = node_map.get(str(n))
                    if tid is None: tid = node_map.get(int(n)) if str(n).isdigit() else None
                    if tid is not None: ids.append(tid)
                return ids

            m_ids = resolve(edge['missing'])
            p_ids = resolve(edge['preserved'])
            if not m_ids or not p_ids: continue

            # Calc Jaccard
            j_scores = []
            for m in m_ids:
                for p in p_ids:
                    if m < W_bool.shape[0] and p < W_bool.shape[0]:
                        inter = np.sum(W_bool[m] & W_bool[p])
                        union = np.sum(W_bool[m] | W_bool[p])
                        j_scores.append(inter/union if union > 0 else 0)
            
            if j_scores:
                data_points.append({'winner': winner, 'jaccard': np.mean(j_scores)})


        # --- 4. PLOT FOR THIS SPLIT ---
        if not data_points: continue

        df = pd.DataFrame(data_points)
        
        # High granularity bins (step size 0.01)
        bins = np.arange(0.0, 1.02, 0.01)
        bin_labels = [(bins[i] + bins[i+1])/2 for i in range(len(bins)-1)]
        
        df['bin_idx'] = pd.cut(df['jaccard'], bins=bins, labels=False, include_lowest=True)
        counts = df.groupby(['bin_idx', 'winner']).size().unstack(fill_value=0)
        
        win_rates = counts.div(counts.sum(axis=1), axis=0) * 100
        
        plot_x, plot_y_clique, plot_y_hyper, plot_sizes = [], [], [], []
        
        for idx, label_val in enumerate(bin_labels):
            if idx in win_rates.index:
                total_in_bin = counts.loc[idx].sum()
                plot_x.append(label_val)
                plot_y_clique.append(win_rates.loc[idx].get('Clique', 0.0))
                plot_y_hyper.append(win_rates.loc[idx].get('Hyperwalk', 0.0))
                # Optional: make dots bigger if there are more samples in that bin
                plot_sizes.append(min(100, total_in_bin * 5)) 

        if not plot_x: continue

        plt.figure(figsize=(8, 5))
        
        # Using scatter instead of plot to see individual points
        # s=20 sets a constant small dot size, or use s=plot_sizes for weighted dots
        plt.scatter(plot_x, plot_y_clique, color='red', label='Clique', alpha=0.6, s=25, marker='s')
        plt.scatter(plot_x, plot_y_hyper, color='blue', label='Hyperwalk', alpha=0.6, s=25, marker='o')
        
        plt.title(f"Split {split_idx} (Trial {fold})\nWin Rate Points per Jaccard Bin", fontsize=12, fontweight='bold')
        plt.xlabel("Jaccard Similarity", fontsize=10)
        plt.ylabel("Win Rate (%)", fontsize=10)
        plt.grid(True, linestyle=':', alpha=0.4)
        plt.legend()
        plt.ylim(-5, 105)
        plt.xlim(0, max(plot_x) + 0.05) 
        
        if output_path:
            out_file = os.path.join(output_path, f"Phase_Dots_Trial{fold}_Split{split_idx}.png")
            plt.savefig(out_file, dpi=150)
            plt.close() 
        else:
            plt.show()

    print(f"\nAll dot plots generated in: {output_path}")
    


def plot_jaccard_distribution_evolution(dataset_name, graph_data_folder, output_path=None):
    """
    Directly scans the graph folder to extract Jaccard distributions per split.
    Path logic: trial_00X / split_YW.npy
    """
    full_graph_data_folder = os.path.join(graph_data_folder, dataset_name)
    
    if not os.path.exists(full_graph_data_folder):
        print(f"Error: Path not found: {full_graph_data_folder}")
        return

    # Store Jaccard values grouped by split_idx
    split_jaccards = {}
    
    # 1. Find all trial directories
    trial_dirs = sorted([d for d in os.listdir(full_graph_data_folder) 
                        if os.path.isdir(os.path.join(full_graph_data_folder, d)) and d.startswith('trial_')])

    for trial_dir in tqdm(trial_dirs, desc="Processing Trials"):
        trial_path = os.path.join(full_graph_data_folder, trial_dir)
        
        # 2. Find all split W matrices in this trial
        # We look for files matching split_*W.npy
        w_files = glob.glob(os.path.join(trial_path, "split_*W.npy"))
        
        for w_path in w_files:
            # Extract split_idx using regex from the filename (e.g., split_1W.npy -> 1)
            filename = os.path.basename(w_path)
            match = re.search(r'split_(\d+)W\.npy', filename)
            if not match: 
                print(f"Warning: Could not parse split index from filename: {filename}")
                continue
            
            split_idx = int(match.group(1))
            
            try:
                # Load and binarize the adjacency matrix
                W = np.load(w_path)
                W_bool = (W > 0)
                
                # Find all active edges (node pairs)
                rows, cols = np.where(W > 0)
                
                # Sample node pairs if the graph is very large to keep calculation fast
                if len(rows) > 5000:
                    idx = np.random.choice(len(rows), 5000, replace=False)
                    rows, cols = rows[idx], cols[idx]

                current_j_values = []
                for i, j in zip(rows, cols):
                    if i >= j:
                        print("Skipping redundant pair or self-loop")
                        continue # Avoid self-loops and double counting
                    
                    # Compute Jaccard: Intersection over Union of neighbors
                    inter = np.sum(W_bool[i] & W_bool[j])
                    union = np.sum(W_bool[i] | W_bool[j])
                    
                    if union > 0:
                        current_j_values.append(inter / union)
                
                # Aggregate results by split index across all trials
                if split_idx not in split_jaccards:
                    split_jaccards[split_idx] = []
                split_jaccards[split_idx].extend(current_j_values)
                
            except Exception as e:
                print(f"Error processing {w_path}: {e}")

    # --- PLOTTING ---
    if not split_jaccards:
        print("No Jaccard data extracted. Check your file patterns.")
        return

    plt.figure(figsize=(10, 6))
    sorted_splits = sorted(split_jaccards.keys())
    # Generate a color gradient to represent the parameter sweep progression
    colors = sns.color_palette("plasma", n_colors=len(sorted_splits))

    

    for i, s_idx in enumerate(sorted_splits):
        data = split_jaccards[s_idx]
        if len(data) < 2: continue # KDE needs at least two points
        
        sns.kdeplot(
            data, 
            label=f"Split {s_idx}", 
            color=colors[i],
            alpha=0.7,
            linewidth=2
        )

    plt.title(f"Structural Evolution: Jaccard Distribution by Split\nDataset: {dataset_name}", fontsize=14, fontweight='bold')
    plt.xlabel("Jaccard Index (Node Neighbor Similarity)", fontsize=12)
    plt.ylabel("Density", fontsize=12)
    plt.xlim(0, 1.0)
    plt.grid(True, linestyle=':', alpha=0.6)
    plt.legend(title="Split Index", bbox_to_anchor=(1.05, 1), loc='upper left')
    plt.tight_layout()

    if output_path:
        os.makedirs(output_path, exist_ok=True)
        save_name = os.path.join(output_path, f"{dataset_name}_jaccard_dist_evolution.png")
        plt.savefig(save_name, dpi=300)
        print(f"Plot saved to: {save_name}")
    
    plt.show()


def analyze_crossover_points_per_fold_split(summary_folder, dataset_name, base_path, save_path_root=None):
    """
    Analyzes model crossover points with a granular look at individual folds per split.
    Returns the topology cache and saves per-fold win-rate data.
    """
    full_graph_data_folder = os.path.join(base_path, dataset_name)
    files = glob.glob(os.path.join(summary_folder, "summary_run_*_split_*.json"))
    filename_regex = re.compile(r"summary_run_(\d+)_split_(\d+)_")
    
    split_to_files = defaultdict(list)
    for f in files:
        match = filename_regex.search(os.path.basename(f))
        if match:
            split_idx = int(match.group(2))
            split_to_files[split_idx].append(f)

    if not split_to_files:
        print("Error: No split-specific result files found.")
        return {}

    topology_cache = {}
    sorted_splits = sorted(split_to_files.keys())
    
    for split_idx in sorted_splits:
        print(f"\n{'#'*40}\n ANALYZING SPLIT: {split_idx} \n{'#'*40}")
        data_points = []
        trial_files = split_to_files[split_idx]

        for file_path in tqdm(trial_files, desc=f"Extracting Folds for Split {split_idx}"):
            match = filename_regex.search(os.path.basename(file_path))
            print('match',match)
            fold = int(match.group(1)) 
            
            try:
                with open(file_path, 'r') as f:
                    res_json = json.load(f)
            except: continue
            if 'per_edge' not in res_json: continue

            # --- Topology Logic ---
            cache_key = (fold, split_idx)
            if cache_key not in topology_cache:
                # Support multiple naming conventions
                possible_paths = [
                    os.path.join(full_graph_data_folder, f"trial_{fold:03d}", f"split_{split_idx:03d}W.npy"),
                    os.path.join(full_graph_data_folder, f"trial_00{fold}", f"split_{split_idx}W.npy"),
                    os.path.join(full_graph_data_folder, f"trial_{fold}", f"split_{split_idx}W.npy")
                ]
                w_path = next((p for p in possible_paths if os.path.exists(p)), None)
                
                if w_path:
                    try:
                        W = np.load(w_path)
                        W_bool = (W > 0)
                        all_degrees = np.asarray(W.sum(axis=1), dtype=float).ravel()
                        map_path = w_path.replace("W.npy", "node_map.npy")
                        node_map = np.load(map_path, allow_pickle=True).item() if os.path.exists(map_path) else {str(i): i for i in range(W.shape[0])}
                        topology_cache[cache_key] = (W_bool, node_map, all_degrees)
                    except: topology_cache[cache_key] = None
                else: topology_cache[cache_key] = None

            topo = topology_cache[cache_key]
            if topo is None: continue
            W_bool, node_map, _ = topo

            # --- Process Edges ---
            for edge in res_json['per_edge']:
                h_f1, c_f1 = float(edge.get('H_f1', 0)), float(edge.get('C_f1', 0))
                if c_f1 > h_f1: winner = 'Clique'
                elif h_f1 > c_f1: winner = 'Hyperwalk'
                else: continue 

                def resolve(nodes):
                    return [node_map.get(n) or node_map.get(str(n)) or (node_map.get(int(n)) if str(n).isdigit() else None) for n in nodes]
                
                m_ids = [i for i in resolve(edge.get('missing', [])) if i is not None]
                p_ids = [i for i in resolve(edge.get('preserved', [])) if i is not None]
                
                if not m_ids or not p_ids: continue

                # Efficient Jaccard Calculation
                j_scores = []
                for m in m_ids:
                    for p in p_ids:
                        if m < W_bool.shape[0] and p < W_bool.shape[0]:
                            intersection = np.sum(W_bool[m] & W_bool[p])
                            union = np.sum(W_bool[m] | W_bool[p])
                            j_scores.append(intersection / union if union > 0 else 0)
                
                if j_scores:
                    data_points.append({'trial_id': fold, 'winner': winner, 'jaccard_mean': np.mean(j_scores)})

        if not data_points: continue
        df_split = pd.DataFrame(data_points)

        # =========================================================
        # PER-FOLD AND AGGREGATED ANALYSIS
        # =========================================================
        if save_path_root:
            os.makedirs(save_path_root, exist_ok=True)
            bins = np.linspace(0.0, 1.0, num=30) 
            labels = (bins[:-1] + bins[1:]) / 2
            df_split['bin'] = pd.cut(df_split['jaccard_mean'], bins=bins, labels=labels, include_lowest=True)

            # 1. Compute Win Rates PER TRIAL
            trial_stats = df_split.groupby(['trial_id', 'bin'], observed=False)['winner'].value_counts(normalize=True).unstack(fill_value=0)
            if 'Hyperwalk' not in trial_stats.columns: trial_stats['Hyperwalk'] = 0.0
            if 'Clique' not in trial_stats.columns: trial_stats['Clique'] = 0.0
            trial_stats = trial_stats.reset_index()

            # 2. Aggregated Stats
            final_stats = trial_stats.groupby('bin', observed=False).agg({'Hyperwalk': ['mean', 'std'], 'Clique': ['mean', 'std']})
            
            # 3. Enhanced Plotting
            plt.figure(figsize=(12, 7))
            x_vals = labels.astype(float)

            # Plot individual fold lines (faint)
            for tid in trial_stats['trial_id'].unique():
                fold_data = trial_stats[trial_stats['trial_id'] == tid]
                plt.plot(fold_data['bin'], fold_data['Hyperwalk'] * 100, color='blue', alpha=1, lw=1)
                plt.plot(fold_data['bin'], fold_data['Clique'] * 100, color='red', alpha=1, lw=1)
                plt.title(f"Win Rate Curves per Fold {tid}: Split {split_idx} (Dataset: {dataset_name})", fontsize=14)
                plt.savefig(os.path.join(save_path_root, f"win_rate_analysis_fold_{tid}_split_{split_idx}.png"), dpi=300, bbox_inches='tight')
                plt.close()            # Plot Mean + Std Shading
            plt.plot(x_vals, final_stats['Hyperwalk']['mean'] * 100, label='Hyperwalk (Mean)', color='blue', lw=2.5, marker='o', markersize=4)
            plt.fill_between(x_vals, (final_stats['Hyperwalk']['mean'] - final_stats['Hyperwalk']['std']) * 100, 
                             (final_stats['Hyperwalk']['mean'] + final_stats['Hyperwalk']['std']) * 100, color='blue', alpha=0.2)

            plt.plot(x_vals, final_stats['Clique']['mean'] * 100, label='Clique (Mean)', color='red', lw=2.5, marker='s', markersize=4)
            plt.fill_between(x_vals, (final_stats['Clique']['mean'] - final_stats['Clique']['std']) * 100, 
                             (final_stats['Clique']['mean'] + final_stats['Clique']['std']) * 100, color='red', alpha=0.2)

            plt.axhline(50, color='black', linestyle='--', alpha=0.5) # Crossover baseline
            plt.title(f"Win Rate Curve: Split {split_idx} (Per-Fold Analysis)\nDataset: {dataset_name}", fontsize=14)
            plt.xlabel("Jaccard Index (Neighborhood Overlap)", fontsize=12)
            plt.ylabel("Win Rate (%)", fontsize=12)
            plt.legend(loc='upper right')
            plt.grid(True, alpha=0.2)
            
            # 

            # Save Outputs
            plt.savefig(os.path.join(save_path_root, f"win_rate_analysis_fold_split_{split_idx}.png"), dpi=300, bbox_inches='tight')
            plt.close()
            
            # Save the Fold-Level Raw Data
            trial_stats.to_csv(os.path.join(save_path_root, f"raw_fold_stats_split_{split_idx}.csv"), index=False)

    print(f"\n[Success] Analysis complete for all splits in {dataset_name}.")
    return topology_cache


def plot_performance_comparison_across_splits(summary_folder, save_path=None, dataset_name="Dataset"):
    """
    Plots F1 Score across splits and saves mean gap scores to a CSV.
    """
    # 1. ORGANIZE FILES
    files = glob.glob(os.path.join(summary_folder, "summary_run_*_split_*.json"))
    filename_regex = re.compile(r"summary_run_(\d+)_split_(\d+)_")
    
    if not files:
        print("Error: No summary JSON files found.")
        return

    records = []

    # 2. COLLECT DATA
    for file_path in tqdm(files, desc="Processing Files"):
        match = filename_regex.search(os.path.basename(file_path))
        if not match: continue
        
        trial_id, split_id = int(match.group(1)), int(match.group(2))
        
        try:
            with open(file_path, 'r') as f:
                data = json.load(f)
        except: continue

        if 'per_edge' not in data: continue
        
        c_scores, h_scores, e_scores = [], [], []
        for edge in data['per_edge']:
            if len(edge['em_nodes']) > 2:
                c_scores.append(float(edge.get('C_f1', np.nan)))
                h_scores.append(float(edge.get('H_f1', np.nan)))
                e_scores.append(float(edge.get('EDVW_H_f1', np.nan)))

        if c_scores:
            records.append({'split': split_id, 'trial': trial_id, 'Model': 'Clique', 'Score': np.nanmean(c_scores)})
        if h_scores:
            records.append({'split': split_id, 'trial': trial_id, 'Model': 'Hyperwalk', 'Score': np.nanmean(h_scores)})
        if e_scores and not np.all(np.isnan(e_scores)):
            records.append({'split': split_id, 'trial': trial_id, 'Model': 'EDVW', 'Score': np.nanmean(e_scores)})

    if not records:
        return

    df = pd.DataFrame(records)

    # 3. AGGREGATE STATS (Dynamic CI for n=2)
    def get_ci95(group):
        n = len(group)
        if n < 2: return 0.0
        return stats.sem(group) * stats.t.ppf(0.975, n - 1)

    grouped = df.groupby(['split', 'Model'])['Score'].agg(['mean', 'sem']).reset_index()
    grouped['ci95'] = df.groupby(['split', 'Model'])['Score'].transform(get_ci95)

    # 4. GAP ANALYSIS & CSV EXPORT PREP
    df_pivot = df.pivot_table(index=['split', 'trial'], columns='Model', values='Score').reset_index()
    pairs = [('Hyperwalk', 'Clique'), ('Hyperwalk', 'EDVW'), ('Clique', 'EDVW')]
    
    gap_records = [] # List to hold data for CSV

    print(f"\n{'='*20} CROSSOVER / GAP ANALYSIS {'='*20}")
    for m1, m2 in pairs:
        if m1 not in df_pivot.columns or m2 not in df_pivot.columns: continue
            
        col_name = f"Gap_{m1}_{m2}"
        df_pivot[col_name] = df_pivot[m1] - df_pivot[m2]
        
        # Calculate mean gap and CI per split
        split_gaps = df_pivot.groupby('split')[col_name].agg(['mean', 'sem']).reset_index()
        
        for _, row in split_gaps.iterrows():
            gap_records.append({
                'split': row['split'],
                'comparison': f"{m1}_vs_{m2}",
                'mean_gap': row['mean']
            })

        # Crossover logic for console output
        best_split = split_gaps['mean'].abs().idxmin()
        print(f"Comparison: {m1} - {m2} | Smallest Gap at Split {best_split}: {split_gaps.loc[best_split, 'mean']:.5f}")

    # --- NEW FEATURE: SAVE CSV ---
    if gap_records and save_path:
        gap_df = pd.DataFrame(gap_records)
        # Reshape so it's Split | Gap_H_C | Gap_H_E | Gap_C_E
        gap_csv_df = gap_df.pivot(index='split', columns='comparison', values='mean_gap').reset_index()
        
        if not os.path.exists(save_path): os.makedirs(save_path)
        csv_filename = os.path.join(save_path, f"{dataset_name}_mean_gaps.csv")
        gap_csv_df.to_csv(csv_filename, index=False)
        print(f"Gap scores saved to: {csv_filename}")

# 5. PLOTTING PERFORMANCE CURVES
    plt.figure(figsize=(12, 7))
    
    styles = {
        'Clique': {'color': '#d62728', 'marker': 's', 'label': 'Clique'},
        'Hyperwalk': {'color': '#1f77b4', 'marker': 'o', 'label': 'Hyperwalk'},
        'EDVW': {'color': '#2ca02c', 'marker': '^', 'label': 'EDVW Hyperwalk'}
    }

    unique_splits = sorted(grouped['split'].unique())

    for model_name, st in styles.items():
        # Get aggregated stats for the line
        subset = grouped[grouped['Model'] == model_name].sort_values('split')
        if subset.empty: continue
        
        # Get raw trial data for the scatter points
        raw_data = df[df['Model'] == model_name]
        
        # A. Plot individual trials (small transparent dots)
        plt.scatter(raw_data['split'], raw_data['Score'], 
                    color=st['color'], alpha=0.3, s=20, label=None, zorder=2)
        
        # B. Plot the Mean Line
        plt.plot(subset['split'], subset['mean'], 
                 label=st['label'], color=st['color'], marker=st['marker'], 
                 linewidth=2, markersize=8, zorder=3)
        
        # C. Shaded 95% CI (using the t-distribution logic from Step 3)
        plt.fill_between(subset['split'], 
                         (subset['mean'] - subset['ci95']).clip(0, 1), 
                         (subset['mean'] + subset['ci95']).clip(0, 1), 
                         color=st['color'], alpha=0.15, zorder=1)

    # Formatting
    plt.title(f"Performance Comparison: {dataset_name}\n(Mean F1 ± 95% CI & Individual Trials)", fontsize=14, fontweight='bold')
    plt.xlabel("Split Index (e.g., Edge Cardinality or Density)", fontsize=12)
    plt.ylabel("F1 Score", fontsize=12)
    
    plt.xticks(unique_splits)
    plt.ylim(0, 1.05)
    plt.grid(True, linestyle='--', alpha=0.5)
    
    # Custom Legend: handle the case where some models might be missing
    plt.legend(loc='lower right', frameon=True, shadow=True)

    # Save logic
    if save_path:
        # Ensure directory exists is handled in the previous section
        plt.savefig(os.path.join(save_path, f"{dataset_name}_performance_comparison.png"), 
                    dpi=300, bbox_inches='tight')
    plt.show()
    return grouped

def analyze_win_rates_by_jaccard(summary_folder, base_path, dataset_name, save_path=None):
    """
    Aggregates edge predictions across ALL splits and trials to determine 
    how model performance (Win Rate) correlates with Jaccard Similarity.
    
    Generates a plot: "Win Rate vs Jaccard Index" with 95% CI across trials.
    """
    
    # --- 1. SETUP & FILE DISCOVERY ---
    full_matrix_path = os.path.join(base_path, dataset_name)
    if not os.path.exists(full_matrix_path):
        print(f"CRITICAL: Matrix path missing: {full_matrix_path}")
        return

    # Find all summary files
    files = glob.glob(os.path.join(summary_folder, "summary_run_*_split_*.json"))
    filename_regex = re.compile(r"summary_run_(\d+)_split_(\d+)_")
    
    # Group files by TRIAL ID to optimize W loading
    files_by_trial = defaultdict(list)
    for f in files:
        match = filename_regex.search(os.path.basename(f))
        if match:
            files_by_trial[int(match.group(1))].append(f)
            
    sorted_trials = sorted(files_by_trial.keys())
    data_points = []
    
    print(f"Analyzing Jaccard-based Win Rates for {dataset_name}...")

    # --- 2. MAIN LOOP: PROCESS TRIALS ---
    # We process by trial so we only load W once per fold
    for trial_idx in tqdm(sorted_trials, desc="Processing Trials"):
        
        # A. Load Topology (W matrix) for this Trial
        possible_names = [f"trial_{trial_idx:03d}", f"trial_00{trial_idx}", f"trial_{trial_idx}"]
        trial_dir = next((os.path.join(full_matrix_path, n) for n in possible_names if os.path.exists(os.path.join(full_matrix_path, n))), None)
        
        if not trial_dir: continue

        try:
            W = np.load(os.path.join(trial_dir, "W.npy"))
            W_bool = (W > 0)
            
            # Load Node Map
            map_path = os.path.join(trial_dir, "node_map.npy")
            if os.path.exists(map_path):
                node_map = np.load(map_path, allow_pickle=True).item()
            else:
                node_map = {i: i for i in range(W.shape[0])}
                
        except Exception as e:
            print(f"Error loading topology for Trial {trial_idx}: {e}")
            continue

        # Helper to resolve IDs
        def resolve_ids(n_list):
            ids = []
            for n in n_list:
                tid = node_map.get(n) or node_map.get(str(n))
                if tid is None and str(n).isdigit(): tid = node_map.get(int(n))
                if tid is not None: ids.append(tid)
            return ids

        # B. Process all splits for this trial
        trial_files = files_by_trial[trial_idx]
        
        for file_path in trial_files:
            try:
                with open(file_path, 'r') as f:
                    data = json.load(f)
            except: continue

            if 'per_edge' not in data: continue

            for edge in data['per_edge']:
                # 1. Determine Winner
                c_f1 = float(edge.get('C_f1', 0.0))
                h_f1 = float(edge.get('H_f1', 0.0))
                
                winner = None
                if c_f1 > h_f1: winner = 'Clique'
                elif h_f1 > c_f1: winner = 'Hyperwalk'
                
                # Skip ties or edges with no clear winner
                if not winner: continue 
                
                # 2. Compute Jaccard Mean for this specific edge
                m_ids = resolve_ids(edge.get('missing', []))
                p_ids = resolve_ids(edge.get('preserved', []))
                
                if not m_ids or not p_ids: continue
                
                jaccard_scores = []
                for m_idx in m_ids:
                    for p_idx in p_ids:
                        if m_idx < W_bool.shape[0] and p_idx < W_bool.shape[0]:
                            inter = np.sum(W_bool[m_idx] & W_bool[p_idx])
                            union = np.sum(W_bool[m_idx] | W_bool[p_idx])
                            val = inter / union if union > 0 else 0.0
                            jaccard_scores.append(val)
                
                if not jaccard_scores: continue
                
                avg_jaccard = np.mean(jaccard_scores)
                
                # Store
                data_points.append({
                    'trial_idx': trial_idx, # Crucial for CI calculation
                    'winner': winner,
                    'jaccard_mean': avg_jaccard
                })

    df = pd.DataFrame(data_points)
    if df.empty:
        print("No valid data points found.")
        return None

    # --- 3. BINNING & AGGREGATION ---
    
    # Create Binary Columns
    df['is_clique'] = (df['winner'] == 'Clique').astype(float)
    df['is_hyper']  = (df['winner'] == 'Hyperwalk').astype(float)

    # Binning (Log-friendly linear bins, plotted on log scale)
    # We create bins from 0 to max_observed_jaccard
    max_j = df['jaccard_mean'].max()
    if max_j == 0: max_j = 1.0
    
    n_bins = 40
    bins = np.linspace(0, max_j, n_bins + 1)
    bin_centers = (bins[:-1] + bins[1:]) / 2
    
    df['jaccard_bin'] = pd.cut(df['jaccard_mean'], bins=bins, labels=bin_centers, include_lowest=True)

    # A. Calculate Mean Win Rate PER TRIAL first (to handle fold variance)
    # This averages across all splits within a single trial
    trial_stats = df.groupby(['jaccard_bin', 'trial_idx'], observed=False)[['is_clique', 'is_hyper']].mean()
    
    # B. Calculate Mean and SEM across trials
    final_stats = trial_stats.groupby('jaccard_bin', observed=False).agg(['mean', 'sem'])
    
    # C. Calculate 95% CI
    final_stats[('is_clique', 'ci95')] = 1.96 * final_stats[('is_clique', 'sem')].fillna(0)
    final_stats[('is_hyper', 'ci95')]  = 1.96 * final_stats[('is_hyper', 'sem')].fillna(0)

    # --- 4. PLOTTING ---
    plt.figure(figsize=(10, 6))
    
    x = np.array([float(v) for v in final_stats.index.values])
    
    # Clique Plot
    y_c = final_stats[('is_clique', 'mean')]
    ci_c = final_stats[('is_clique', 'ci95')]
    plt.plot(x, y_c, 's-', color='#d62728', label='Clique Win Rate', linewidth=2, markersize=5)
    plt.fill_between(x, (y_c - ci_c).clip(0, 1), (y_c + ci_c).clip(0, 1), color='#d62728', alpha=0.2)
    
    # Hyperwalk Plot
    y_h = final_stats[('is_hyper', 'mean')]
    ci_h = final_stats[('is_hyper', 'ci95')]
    plt.plot(x, y_h, 'o-', color='#1f77b4', label='Hyperwalk Win Rate', linewidth=2, markersize=5)
    plt.fill_between(x, (y_h - ci_h).clip(0, 1), (y_h + ci_h).clip(0, 1), color='#1f77b4', alpha=0.2)

    # Aesthetics
    plt.axhline(y=0.5, color='black', linestyle='--', alpha=0.5, linewidth=1)
    plt.xscale('symlog', linthresh=1e-3) # Log scale that handles 0
    
    plt.title(f"Model Win Rate vs Jaccard Overlap ({dataset_name})\n(Aggregated across {len(sorted_trials)} trials & all splits)", fontsize=14)
    plt.xlabel("Mean Jaccard Index (log scale)", fontsize=12)
    plt.ylabel("Win Probability", fontsize=12)
    plt.ylim(-0.05, 1.05)
    plt.legend()
    plt.grid(True, which="both", ls="-", alpha=0.2)

    # --- 5. SAVING ---
    if save_path:
        if not os.path.exists(save_path): os.makedirs(save_path)
        
        img_path = os.path.join(save_path, f"{dataset_name}_win_rate_vs_jaccard.png")
        plt.savefig(img_path, dpi=300, bbox_inches='tight')
        print(f"Win Rate plot saved to: {img_path}")
        
        csv_path = os.path.join(save_path, dataset_name, "_win_rate_stats.csv")
        final_stats.to_csv(csv_path)

    plt.show()
    return final_stats

def analyze_crossover_points_per_split_old(summary_folder, dataset_name, base_path, save_path_root=None):
    """
    1. Filters edges where Clique outperforms Hyperwalk (C_f1 > H_f1).
    2. Computes the Jaccard similarity for these specific edges.
    3. Plots a Histogram of Jaccard indices for Clique wins (Per Split & Global).
    """
    
    full_graph_data_folder = os.path.join(base_path, dataset_name)
    
    # 1. ORGANIZE FILES BY SPLIT
    files = glob.glob(os.path.join(summary_folder, "summary_run_*_split_*.json"))
    filename_regex = re.compile(r"summary_run_(\d+)_split_(\d+)_")
    
    split_to_files = defaultdict(list)
    for f in files:
        match = filename_regex.search(os.path.basename(f))
        if match:
            split_idx = int(match.group(2))
            split_to_files[split_idx].append(f)

    if not split_to_files:
        print("Error: No split-specific result files found.")
        return

    topology_cache = {}
    
    # --- ACCUMULATOR FOR GLOBAL PLOT ---
    global_clique_jaccards = []

    # 2. PROCESS EACH SPLIT
    sorted_splits = sorted(split_to_files.keys())
    
    for split_idx in sorted_splits:
        print(f"\n\n{'#'*30}\n ANALYZING SPLIT: {split_idx} \n{'#'*30}")
        split_clique_jaccards = []
        trial_files = split_to_files[split_idx]

        for file_path in tqdm(trial_files, desc=f"Split {split_idx} Trials"):
            match = filename_regex.search(os.path.basename(file_path))
            fold = int(match.group(1)) # Capture Trial ID
            
            try:
                with open(file_path, 'r') as f:
                    res_json = json.load(f)
            except: continue
            if 'per_edge' not in res_json: continue

            # --- Topology Caching ---
            cache_key = (fold, split_idx)
            if cache_key not in topology_cache:
                w_path = os.path.join(full_graph_data_folder, f"trial_00{fold:03d}", f"split_{split_idx:03d}W.npy")
                if not os.path.exists(w_path):
                    w_path = os.path.join(full_graph_data_folder, f"trial_00{fold}", f"split_{split_idx}W.npy")
                
                if os.path.exists(w_path):
                    try:
                        W = np.load(w_path)
                        W_bool = (W > 0)
                        # Fallback for node_map
                        map_path = w_path.replace("W.npy", "node_map.npy")
                        node_map = np.load(map_path, allow_pickle=True).item() if os.path.exists(map_path) else {str(i): i for i in range(W.shape[0])}
                        topology_cache[cache_key] = (W_bool, node_map)
                    except:
                        topology_cache[cache_key] = None
                else:
                    topology_cache[cache_key] = None

            topo = topology_cache[cache_key]
            if topo is None: continue
            W_bool, node_map = topo

            # --- Process Edges ---
            for edge in res_json['per_edge']:
                h_f1 = float(edge.get('H_hits', 0)) # Assuming H_hits/C_hits or H_f1/C_f1 keys
                c_f1 = float(edge.get('C_hits', 0))
                
                # --- FILTER: ONLY KEEP EDGES WHERE CLIQUE WINS ---
                if c_f1 <= h_f1: 
                    continue 

                # Resolve Nodes
                def resolve(n_list):
                    ids = []
                    for n in n_list:
                        tid = node_map.get(n)
                        if tid is None: tid = node_map.get(str(n))
                        if tid is None: tid = node_map.get(int(n)) if str(n).isdigit() else None
                        if tid is not None: ids.append(tid)
                    return ids

                m_ids = resolve(edge.get('missing', []))
                p_ids = resolve(edge.get('preserved', []))
                if not m_ids or not p_ids: continue

                # Metrics
                j_scores = []
                for m in m_ids:
                    for p in p_ids:
                        if m < W_bool.shape[0] and p < W_bool.shape[0]:
                            inter = np.sum(W_bool[m] & W_bool[p])
                            union = np.sum(W_bool[m] | W_bool[p])
                            j_scores.append(inter/union if union > 0 else 0)
                
                if j_scores:
                    avg_jaccard = np.mean(j_scores)
                    split_clique_jaccards.append(avg_jaccard)
                    global_clique_jaccards.append(avg_jaccard)

        # =========================================================
        # PLOT HISTOGRAM FOR THIS SPLIT
        # =========================================================
        if split_clique_jaccards and save_path_root:
            if not os.path.exists(save_path_root): os.makedirs(save_path_root)
            
            plt.figure(figsize=(10, 6))
            sns.histplot(split_clique_jaccards, kde=True, color='#d62728', bins=30, stat="density")
            
            plt.title(f"Jaccard Distribution of Clique Wins (Split {split_idx})\n(Total Wins: {len(split_clique_jaccards)})")
            plt.xlabel("Jaccard Index")
            plt.ylabel("Density")
            plt.xlim(0, 1.0) # Jaccard is always [0, 1]
            plt.grid(True, alpha=0.3)
            
            # Save
            plot_filename = os.path.join(save_path_root, f"clique_wins_jaccard_hist_split_{split_idx}.png")
            plt.savefig(plot_filename, dpi=300)
            plt.close()
            print(f"Saved split histogram to: {plot_filename}")

    # =========================================================
    # NEW SECTION: GLOBAL OVERHAUL HISTOGRAM (ALL SPLITS COMBINED)
    # =========================================================
    if global_clique_jaccards and save_path_root:
        print(f"\n{'#'*30}\n GENERATING GLOBAL CLIQUE WIN HISTOGRAM \n{'#'*30}")
        
        plt.figure(figsize=(10, 6))
        
        # Plot Histogram with KDE
        # We use 'stat="density"' to normalize the area to 1, making it comparable across datasets
        sns.histplot(global_clique_jaccards, kde=True, color='#800000', bins=50, stat="density", line_kws={'linewidth': 2})
        
        plt.title(f"Global Jaccard Distribution where Clique Wins ({dataset_name})\n(Aggregated across ALL Splits & Folds - N={len(global_clique_jaccards)})")
        plt.xlabel("Mean Jaccard Index (Structural Overlap)", fontsize=12)
        plt.ylabel("Density of Wins", fontsize=12)
        plt.xlim(0, 1.0)
        plt.grid(True, linestyle='--', alpha=0.5)
        
        # Save Global
        global_plot_path = os.path.join(save_path_root, "overhaul_clique_wins_jaccard_hist.png")
        plt.savefig(global_plot_path, dpi=300)
        plt.close()
        
        print(f"Saved global overhaul histogram to: {global_plot_path}")

    return topology_cache

def analyze_crossover_points_per_split_old(summary_folder, dataset_name, base_path, save_path_root=None):
    """
    Aggregates edge data across trials for EACH split and prints crossover tables.
    Bins by Jaccard Mean and Degree Ratio to identify structural transition points.
    """
    
    full_graph_data_folder = os.path.join(base_path, dataset_name)
    
    # 1. ORGANIZE FILES BY SPLIT
    # pattern: summary_run_{trial}_split_{split}_
    files = glob.glob(os.path.join(summary_folder, "summary_run_*_split_*.json"))
    filename_regex = re.compile(r"summary_run_(\d+)_split_(\d+)_")
    
    split_to_files = defaultdict(list)
    for f in files:
        match = filename_regex.search(os.path.basename(f))
        if match:
            split_idx = int(match.group(2))
            split_to_files[split_idx].append(f)

    if not split_to_files:
        print("Error: No split-specific result files found.")
        return

    # Cache for Topology to avoid re-loading W for every edge
    topology_cache = {}

    # 2. PROCESS EACH SPLIT
    sorted_splits = sorted(split_to_files.keys())
    
    for split_idx in sorted_splits:
        print(f"\n\n{'#'*30}\n ANALYZING SPLIT: {split_idx} \n{'#'*30}")
        data_points = []
        trial_files = split_to_files[split_idx]

        for file_path in tqdm(trial_files, desc=f"Split {split_idx} Trials"):
            match = filename_regex.search(os.path.basename(file_path))
            fold = int(match.group(1))
            
            # Load JSON
            try:
                with open(file_path, 'r') as f:
                    res_json = json.load(f)
            except: continue
            if 'per_edge' not in res_json: continue

            # Load/Cache Topology for this (Trial, Split)
            cache_key = (fold, split_idx)
            if cache_key not in topology_cache:
                # Path construction based on your provided loading logic
                w_path = os.path.join(full_graph_data_folder, f"trial_00{fold:03d}", f"split_{split_idx:03d}W.npy")
                print('original w path',w_path)
                if not os.path.exists(w_path):
                    print("Alternative Path for W")
                    w_path = os.path.join(full_graph_data_folder, f"trial_00{fold}", f"split_{split_idx}W.npy")
                    print('w path',w_path)
                if os.path.exists(w_path):
                    try:
                        W = np.load(w_path)
                        W_bool = (W > 0)
                        all_degrees = np.asarray(W.sum(axis=1), dtype=float).ravel()
                        map_path = w_path.replace("W.npy", "node_map.npy")
                        node_map = np.load(map_path, allow_pickle=True).item() if os.path.exists(map_path) else {str(i): i for i in range(W.shape[0])}
                        topology_cache[cache_key] = (W_bool, node_map, all_degrees)
                    except:
                        print('No path for W found') 
                        topology_cache[cache_key] = None
                else:
                    print('No path for W found')  
                    topology_cache[cache_key] = None

            topo = topology_cache[cache_key]
            if topo is None: continue
            W_bool, node_map, all_degrees = topo

            # Process Edges in this JSON
            for edge in res_json['per_edge']:
                h_f1 = float(edge.get('H_f1', 0))
                c_f1 = float(edge.get('C_f1', 0))
                
                winner = None
                if c_f1 > h_f1: winner = 'Clique'
                elif h_f1 > c_f1: winner = 'Hyperwalk'
                else: continue # Tie

                # Resolve Nodes
                def resolve(n_list):
                    ids = []
                    for n in n_list:
                        tid = node_map.get(n)
                        if tid is None: tid = node_map.get(str(n))
                        if tid is None: tid = node_map.get(int(n)) if str(n).isdigit() else None
                        if tid is not None: ids.append(tid)
                    return ids

                m_ids = resolve(edge.get('missing', []))
                p_ids = resolve(edge.get('preserved', []))
                if not m_ids or not p_ids: continue

                # Metrics
                j_scores = []
                for m in m_ids:
                    for p in p_ids:
                        if m < W_bool.shape[0] and p < W_bool.shape[0]:
                            inter = np.sum(W_bool[m] & W_bool[p])
                            union = np.sum(W_bool[m] | W_bool[p])
                            j_scores.append(inter/union if union > 0 else 0)
                
                if not j_scores: continue
                
                target_deg = np.mean(all_degrees[m_ids])
                context_deg = np.mean(all_degrees[p_ids])
                
                data_points.append({
                    'winner': winner,
                    'jaccard_mean': np.mean(j_scores),
                    'degree_ratio': target_deg / context_deg if context_deg > 0 else 0
                })

        # 3. GENERATE TABLES FOR THE CURRENT SPLIT
        if not data_points: 
            print(f"No valid data points for Split {split_idx}")
            continue
            
        df_split = pd.DataFrame(data_points)
        
        # Jaccard Bins
        bins_j = [0., 0.005, 0.01, 0.015, 0.02, 0.15, 0.175, 0.20, 1.0]
        labels_j = [f"{bins_j[i]}-{bins_j[i+1]}" for i in range(len(bins_j)-1)]
        df_split['j_bin'] = pd.cut(df_split['jaccard_mean'], bins=bins_j, labels=labels_j, include_lowest=True)

        # Degree Ratio Bins
        bins_deg = [0.0, 0.8, 1.2, 5.0, 1000.0]
        labels_deg = ["Down (<0.8)", "Peer (0.8-1.2)", "Up (1.2-5.0)", "High Up (>5.0)"]
        df_split['deg_bin'] = pd.cut(df_split['degree_ratio'], bins=bins_deg, labels=labels_deg)

        # Print Output
        for col, title in [('j_bin', 'JACCARD MEAN'), ('deg_bin', 'DEGREE RATIO')]:
            print(f"\n--- Split {split_idx}: {title} Crossover ---")
            counts = pd.crosstab(df_split[col], df_split['winner'])
            # Ensure both columns exist for calculation
            for w in ['Clique', 'Hyperwalk']:
                if w not in counts: counts[w] = 0
                
            rates = counts.div(counts.sum(axis=1), axis=0) * 100
            
            print(f"{'Range':<20} | {'N':<6} | {'Clique%':<8} | {'Hyper%':<8} | {'Winner'}")
            print("-" * 60)
            for lbl in rates.index:
                n_total = counts.loc[lbl].sum()
                c_p = rates.loc[lbl]['Clique']
                h_p = rates.loc[lbl]['Hyperwalk']
                win = "HYPER" if h_p > c_p else "CLIQUE"
                print(f"{str(lbl):<20} | {n_total:<6} | {c_p:<8.1f} | {h_p:<8.1f} | {win}")

        if save_path_root:
            if not os.path.exists(save_path_root):
                os.makedirs(save_path_root)
            
            df_split.to_csv(os.path.join(save_path_root, f"crossover_data_split_{split_idx}.csv"), index=False)

    return topology_cache # Optional return to reuse cache

def analyze_crossover_points_per_split(summary_folder, dataset_name, base_path, save_path_root=None):
    """
    1. Filters decisive edges (skipping ties).
    2. Computes Jaccard similarity.
    3. Plots:
       a) Histogram of Jaccard indices where Clique Wins.
       b) Win Rate Curve (Clique vs Hyperwalk) across Jaccard range (Mean +/- Std across folds).
    """
    
    full_graph_data_folder = os.path.join(base_path, dataset_name)
    
    # 1. ORGANIZE FILES BY SPLIT
    files = glob.glob(os.path.join(summary_folder, "summary_run_*_split_*.json"))
    filename_regex = re.compile(r"summary_run_(\d+)_split_(\d+)_")
    
    split_to_files = defaultdict(list)
    for f in files:
        match = filename_regex.search(os.path.basename(f))
        if match:
            split_idx = int(match.group(2))
            split_to_files[split_idx].append(f)

    if not split_to_files:
        print("Error: No split-specific result files found.")
        return

    topology_cache = {}
    
    # --- ACCUMULATOR FOR GLOBAL PLOT (Clique Wins Only) ---
    global_clique_jaccards = []

    # 2. PROCESS EACH SPLIT
    sorted_splits = sorted(split_to_files.keys())
    
    for split_idx in sorted_splits:
        print(f"\n\n{'#'*30}\n ANALYZING SPLIT: {split_idx} \n{'#'*30}")
        
        # We now store full records to calculate rates later
        split_records = [] 
        
        trial_files = split_to_files[split_idx]

        for file_path in tqdm(trial_files, desc=f"Split {split_idx} Trials"):
            match = filename_regex.search(os.path.basename(file_path))
            fold = int(match.group(1)) # Capture Trial ID
            
            try:
                with open(file_path, 'r') as f:
                    res_json = json.load(f)
            except: continue
            if 'per_edge' not in res_json: continue

            # --- Topology Caching ---
            cache_key = (fold, split_idx)
            if cache_key not in topology_cache:
                w_path = os.path.join(full_graph_data_folder, f"trial_00{fold:03d}", f"split_{split_idx:03d}W.npy")
                if not os.path.exists(w_path):
                    w_path = os.path.join(full_graph_data_folder, f"trial_00{fold}", f"split_{split_idx}W.npy")
                
                if os.path.exists(w_path):
                    try:
                        W = np.load(w_path)
                        W_bool = (W > 0)
                        map_path = w_path.replace("W.npy", "node_map.npy")
                        node_map = np.load(map_path, allow_pickle=True).item() if os.path.exists(map_path) else {str(i): i for i in range(W.shape[0])}
                        topology_cache[cache_key] = (W_bool, node_map)
                    except:
                        topology_cache[cache_key] = None
                else:
                    topology_cache[cache_key] = None

            topo = topology_cache[cache_key]
            if topo is None: continue
            W_bool, node_map = topo

            # --- Process Edges ---
            for edge in res_json['per_edge']:
                h_f1 = float(edge.get('H_hits', 0)) 
                c_f1 = float(edge.get('C_hits', 0))
                
                # --- FILTER: SKIP TIES ---
                if c_f1 == h_f1: 
                    continue 

                winner = 'Clique' if c_f1 > h_f1 else 'Hyperwalk'

                # Resolve Nodes
                def resolve(n_list):
                    ids = []
                    for n in n_list:
                        tid = node_map.get(n)
                        if tid is None: tid = node_map.get(str(n))
                        if tid is None: tid = node_map.get(int(n)) if str(n).isdigit() else None
                        if tid is not None: ids.append(tid)
                    return ids

                m_ids = resolve(edge.get('missing', []))
                p_ids = resolve(edge.get('preserved', []))
                if not m_ids or not p_ids: continue

                # Metrics
                j_scores = []
                for m in m_ids:
                    for p in p_ids:
                        if m < W_bool.shape[0] and p < W_bool.shape[0]:
                            inter = np.sum(W_bool[m] & W_bool[p])
                            union = np.sum(W_bool[m] | W_bool[p])
                            j_scores.append(inter/union if union > 0 else 0)
                
                if j_scores:
                    avg_jaccard = np.mean(j_scores)
                    
                    # Store for Split Analysis
                    split_records.append({
                        'trial_id': fold,
                        'winner': winner,
                        'jaccard': avg_jaccard
                    })
                    
                    # Accumulate for Global Histogram (Clique only)
                    if winner == 'Clique':
                        global_clique_jaccards.append(avg_jaccard)

        # =========================================================
        # ANALYZE SPLIT DATA
        # =========================================================
        if not split_records:
            print(f"No valid decisive edges found for Split {split_idx}")
            continue

        df_split = pd.DataFrame(split_records)
        
        if save_path_root:
            if not os.path.exists(save_path_root): os.makedirs(save_path_root)

            # --- PLOT 1: HISTOGRAM OF CLIQUE WINS (Legacy Feature) ---
            clique_wins = df_split[df_split['winner'] == 'Clique']['jaccard']
            if not clique_wins.empty:
                plt.figure(figsize=(10, 6))
                sns.histplot(clique_wins, kde=True, color='#d62728', bins=30, stat="density")
                plt.title(f"Jaccard Distribution of Clique Wins (Split {split_idx})\n(Total Wins: {len(clique_wins)})")
                plt.xlabel("Jaccard Index")
                plt.ylabel("Density")
                plt.xlim(0, 1.0)
                plt.grid(True, alpha=0.3)
                plt.savefig(os.path.join(save_path_root, f"clique_wins_jaccard_hist_split_{split_idx}.png"), dpi=300)
                plt.close()

            # --- PLOT 2: WIN RATE CURVE (New Feature) ---
            # 1. Bin the Jaccard Data
            # We use fixed bins 0.0 to 1.0 to ensure consistency
            bins = np.linspace(0, 0.3, 30) # 20 bins (0.05 width)
            bin_centers = (bins[:-1] + bins[1:]) / 2
            df_split['bin'] = pd.cut(df_split['jaccard'], bins=bins, labels=bin_centers, include_lowest=True)

            # 2. Calculate Win Rates PER TRIAL first (to get error bars)
            # Group by [Trial, Bin] -> Calculate % Clique vs % Hyperwalk
            # unstack(fill_value=0) ensures we have 0s where a model never won
            trial_win_rates = (
                df_split.groupby(['trial_id', 'bin'])['winner']
                .value_counts(normalize=True)
                .unstack(fill_value=0)
            )
            
            # Ensure both columns exist (if one model never won in the whole split)
            if 'Clique' not in trial_win_rates.columns: trial_win_rates['Clique'] = 0.0
            if 'Hyperwalk' not in trial_win_rates.columns: trial_win_rates['Hyperwalk'] = 0.0
            
            # 3. Aggregate across Trials (Mean & Std)
            stats = trial_win_rates.groupby('bin').agg(['mean', 'std'])
            
            # 4. Plot
            plt.figure(figsize=(10, 6))
            x_vals = [float(x) for x in stats.index] # Bin centers

            # Clique Curve
            y_c = stats['Clique']['mean']
            err_c = stats['Clique']['std']
            plt.plot(x_vals, y_c, label='Clique Win Rate', color='#d62728', marker='s')
            plt.fill_between(x_vals, (y_c - err_c).clip(0,1), (y_c + err_c).clip(0,1), color='#d62728', alpha=0.2)

            # Hyperwalk Curve
            y_h = stats['Hyperwalk']['mean']
            err_h = stats['Hyperwalk']['std']
            plt.plot(x_vals, y_h, label='Hyperwalk Win Rate', color='#1f77b4', marker='o')
            plt.fill_between(x_vals, (y_h - err_h).clip(0,1), (y_h + err_h).clip(0,1), color='#1f77b4', alpha=0.2)

            plt.axhline(0.5, color='gray', linestyle='--', alpha=0.5)
            plt.title(f"Model Win Rate vs Jaccard Index (Split {split_idx})\n(Averaged across {len(trial_files)} folds)")
            plt.xlabel("Jaccard Similarity")
            plt.ylabel("Win Probability")
            plt.ylim(0, 1.0)
            plt.xlim(0, 1.0)
            plt.legend()
            plt.grid(True, linestyle=':', alpha=0.6)
            
            # Save
            plot_file = os.path.join(save_path_root, f"win_rate_curve_split_{split_idx}.png")
            plt.savefig(plot_file, dpi=300)
            plt.close()
            print(f"Saved win rate curve to: {plot_file}")

    # =========================================================
    # GLOBAL OVERHAUL HISTOGRAM (ALL SPLITS COMBINED)
    # =========================================================
    if global_clique_jaccards and save_path_root:
        print(f"\n{'#'*30}\n GENERATING GLOBAL CLIQUE WIN HISTOGRAM \n{'#'*30}")
        
        plt.figure(figsize=(10, 6))
        sns.histplot(global_clique_jaccards, kde=True, color='#800000', bins=50, stat="density", line_kws={'linewidth': 2})
        
        plt.title(f"Global Jaccard Distribution where Clique Wins ({dataset_name})\n(Aggregated across ALL Splits & Folds - N={len(global_clique_jaccards)})")
        plt.xlabel("Mean Jaccard Index (Structural Overlap)", fontsize=12)
        plt.ylabel("Density of Wins", fontsize=12)
        plt.xlim(0, 1.0)
        plt.grid(True, linestyle='--', alpha=0.5)
        
        global_plot_path = os.path.join(save_path_root, "overhaul_clique_wins_jaccard_hist.png")
        plt.savefig(global_plot_path, dpi=300)
        plt.close()
        print(f"Saved global overhaul histogram to: {global_plot_path}")

    return topology_cache

import os
import glob
import re
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from collections import defaultdict

def plot_win_rates_panel(summary_folder, cfg, dataset_name, base_path, output_plots_path):
    """
    Generates a large panel of plots where each subplot represents a Jaccard bin (0.05 width).
    Each subplot shows the win rate of Clique vs Hyperwalk across the different splits.
    """
    full_graph_data_folder = os.path.join(base_path, dataset_name)
    if not os.path.exists(output_plots_path):
        os.makedirs(output_plots_path)

    # 1. ORGANIZE FILES
    files = glob.glob(os.path.join(summary_folder, "summary_run_*_split_*.json"))
    filename_regex = re.compile(r"summary_run_(\d+)_split_(\d+)_")
    
    # 2. DATA COLLECTION
    all_data = []
    topology_cache = {}

    print("Collecting data and calculating Jaccard scores...")
    for f_path in files:
        match = filename_regex.search(os.path.basename(f_path))
        if not match: continue
        fold, split_idx = int(match.group(1)), int(match.group(2))
        
        with open(f_path, 'r') as f:
            res_json = json.load(f)
        if 'per_edge' not in res_json: continue

        # Topology Logic
        cache_key = (fold, split_idx)
        if cache_key not in topology_cache:
            w_path = os.path.join(full_graph_data_folder, f"trial_00{fold:03d}", f"split_{split_idx:03d}W.npy")
            if not os.path.exists(w_path):
                w_path = os.path.join(full_graph_data_folder, f"trial_00{fold}", f"split_{split_idx}W.npy")
            
            if os.path.exists(w_path):
                W_bool = (np.load(w_path) > 0)
                map_path = w_path.replace("W.npy", "node_map.npy")
                node_map = np.load(map_path, allow_pickle=True).item() if os.path.exists(map_path) else {str(i): i for i in range(W_bool.shape[0])}
                topology_cache[cache_key] = (W_bool, node_map)
            else: topology_cache[cache_key] = None

        topo = topology_cache[cache_key]
        if not topo: continue
        W_bool, node_map = topo

        for edge in res_json['per_edge']:
            h_f1, c_f1 = float(edge.get('H_f1', 0)), float(edge.get('C_f1', 0))
            if h_f1 == c_f1: continue 
            winner = 'Hyperwalk' if h_f1 > c_f1 else 'Clique'

            def resolve(nl):
                return [node_map.get(n) if node_map.get(n) is not None else node_map.get(str(n)) for n in nl]
            
            m_ids, p_ids = resolve(edge.get('missing', [])), resolve(edge.get('preserved', []))
            if None in m_ids or None in p_ids or not m_ids or not p_ids: continue

            # Vectorized Jaccard calculation
            m_vec = W_bool[m_ids]
            p_vec = W_bool[p_ids]
            
            # Compute Jaccard for all pairs and take mean
            j_scores = []
            for i in range(m_vec.shape[0]):
                inter = np.sum(m_vec[i] & p_vec, axis=1)
                union = np.sum(m_vec[i] | p_vec, axis=1)
                j_scores.extend(inter / np.where(union > 0, union, 1))
            
            all_data.append({
                'split': split_idx,
                'winner': winner,
                'jaccard': np.mean(j_scores)
            })

    df = pd.DataFrame(all_data)
    
    # 3. BINNING (0.05 steps)
    bins_j = np.arange(0, 1.05, 0.05)
    labels_j = [f"{bins_j[i]:.2f}-{bins_j[i+1]:.2f}" for i in range(len(bins_j) - 1)]
    df['bin'] = pd.cut(df['jaccard'], bins=bins_j, labels=labels_j, include_lowest=True)

    # 4. GRID PLOTTING
    n_bins = len(labels_j)
    cols = 5
    rows = int(np.ceil(n_bins / cols))
    
    fig, axes = plt.subplots(rows, cols, figsize=(25, 5 * rows), sharey=True)
    axes = axes.flatten()

    all_splits = sorted(df['split'].unique())

    for i, bin_label in enumerate(labels_j):
        ax = axes[i]
        bin_df = df[df['bin'] == bin_label]
        
        if bin_df.empty:
            ax.text(0.5, 0.5, 'No Data', ha='center', va='center')
            ax.set_title(f"Bin: {bin_label}")
            continue

        # Calculate win rates per split for this specific bin
        counts = pd.crosstab(bin_df['split'], bin_df['winner'], dropna=False)
        for w in ['Clique', 'Hyperwalk']:
            if w not in counts.columns: counts[w] = 0
        
        # Ensure all splits are represented
        counts = counts.reindex(all_splits, fill_value=0)
        row_totals = counts.sum(axis=1)
        rates = counts.div(row_totals, axis=0).fillna(0) * 100

        # Subplot bars
        ax.bar(all_splits, rates['Clique'], width=0.4, label='Clique', color='#e74c3c', alpha=0.7)
        ax.bar(np.array(all_splits) + 0.4, rates['Hyperwalk'], width=0.4, label='Hyperwalk', color='#3498db', alpha=0.7)

        ax.set_title(f"Jaccard: {bin_label}", fontsize=12, fontweight='bold')
        ax.set_ylim(0, 100)
        if i % cols == 0: ax.set_ylabel("Win Rate (%)")
        if i >= (rows - 1) * cols: ax.set_xlabel("Split Index")

    # Legend for the whole figure
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='upper center', ncol=2, fontsize=16)
    
    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    plt.savefig(os.path.join(output_plots_path, "jaccard_bins_panel.png"), dpi=300)
    plt.show()


import os
import glob
import re
import json
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from collections import defaultdict

def plot_total_win_rates_across_splits(summary_folder, dataset_name, output_plots_path):
    """
    Aggregates winners across all edges for each split and plots the 
    total win rate percentage for Clique vs Hyperwalk across the split indices.
    """
    if not os.path.exists(output_plots_path):
        os.makedirs(output_plots_path)

    # 1. ORGANIZE FILES BY SPLIT
    files = glob.glob(os.path.join(summary_folder, "summary_run_*_split_*.json"))
    filename_regex = re.compile(r"summary_run_(\d+)_split_(\d+)_")
    
    split_to_files = defaultdict(list)
    for f in files:
        match = filename_regex.search(os.path.basename(f))
        if match:
            split_to_files[int(match.group(2))].append(f)

    aggregate_results = []

    # 2. PROCESS EACH SPLIT
    for split_idx in sorted(split_to_files.keys()):
        clique_wins = 0
        hyperwalk_wins = 0
        total_decisions = 0
        
        trial_files = split_to_files[split_idx]

        for file_path in trial_files:
            with open(file_path, 'r') as f:
                res_json = json.load(f)
            
            if 'per_edge' not in res_json: 
                continue

            for edge in res_json['per_edge']:
                h_f1 = float(edge.get('H_f1', 0))
                c_f1 = float(edge.get('C_f1', 0))
                
                if h_f1 == c_f1: 
                    continue  # Ignore ties
                
                total_decisions += 1
                if h_f1 > c_f1:
                    hyperwalk_wins += 1
                else:
                    clique_wins += 1

        if total_decisions > 0:
            aggregate_results.append({
                'Split': split_idx,
                'Clique Win Rate': (clique_wins / total_decisions) * 100,
                'Hyperwalk Win Rate': (hyperwalk_wins / total_decisions) * 100,
                'Total Edges': total_decisions
            })

    if not aggregate_results:
        print("No data found to plot.")
        return

    # 3. CONVERT TO DATAFRAME
    df_results = pd.DataFrame(aggregate_results)

    # 4. PLOTTING
    plt.figure(figsize=(12, 6))
    
    # Plotting both lines
    plt.plot(df_results['Split'], df_results['Clique Win Rate'], 
             marker='o', linestyle='-', color='#e74c3c', label='Clique Win Rate', linewidth=2)
    plt.plot(df_results['Split'], df_results['Hyperwalk Win Rate'], 
             marker='s', linestyle='-', color='#3498db', label='Hyperwalk Win Rate', linewidth=2)

    # Add labels for total edge count at each point (optional)
    for i, row in df_results.iterrows():
        plt.text(row['Split'], max(row['Clique Win Rate'], row['Hyperwalk Win Rate']) + 2, 
                 f"n={int(row['Total Edges'])}", ha='center', fontsize=8, alpha=0.7)

    # Formatting
    plt.title(f"Performance Comparison Across Splits: {dataset_name}", fontsize=14)
    plt.xlabel("Split Index", fontsize=12)
    plt.ylabel("Win Rate (%)", fontsize=12)
    plt.ylim(0, 105) # Extra room for text labels
    plt.grid(True, linestyle='--', alpha=0.6)
    plt.legend()
    plt.xticks(df_results['Split'])
    
    plt.tight_layout()
    
    # Save the plot
    save_path = os.path.join(output_plots_path, f"total_win_rate_across_splits.png")
    plt.savefig(save_path)
    plt.show()
    
    print(f"Total win rate plot saved to: {save_path}")



def summarize_hypergraph_splits(hypergraphs: list, dataset_name: str, output_folder: str):
    """
    Analyzes a list of hypergraphs and saves a summary of their features,
    including detailed statistics for degrees and hyperedge sizes.
    """
    target_dir = os.path.join(output_folder, dataset_name)
    os.makedirs(target_dir, exist_ok=True)
    
    summary_data = []

    for i, H in enumerate(tqdm(hypergraphs, desc=f"Analyzing {dataset_name} splits")):
        n_nodes = H.num_nodes
        n_edges = H.num_edges
        
        # --- 1. Degree Distribution Stats ---
        degrees = np.array(list(H.degree().values()))
        
        # --- 2. Hyperedge Size Distribution Stats ---
        # xgi allows accessing edge sizes directly via the size property
        edge_sizes = np.array([len(edge) for edge in H.edges.members()])
        if len(degrees) == 0:
            stats = {"split_index": i, "nodes": 0, "edges": 0}
            # Fill with 0s/NaNs if empty
        else:
            stats = {
                "split_index": i,
                "nodes": n_nodes,
                "edges": n_edges,
                
                # Degree Stats
                "deg_mean":   np.mean(degrees),
                "deg_median": np.median(degrees),
                "deg_std":    np.std(degrees),
                "deg_min":    np.min(degrees),
                "deg_max":    np.max(degrees),
                
                # Edge Size Stats
                "edge_size_mean":   np.mean(edge_sizes) if n_edges > 0 else 0,
                "edge_size_median": np.median(edge_sizes) if n_edges > 0 else 0,
                "edge_size_std":    np.std(edge_sizes) if n_edges > 0 else 0,
                "edge_size_min":    np.min(edge_sizes) if n_edges > 0 else 0,
                "edge_size_max":    np.max(edge_sizes) if n_edges > 0 else 0,

                # Original Metrics
                "density": np.mean(degrees) / n_nodes if n_nodes > 0 else 0,
                "hub_threshold_95": np.percentile(degrees, 95),
                "degree_skewness": skew(degrees),
                "degree_kurtosis": kurtosis(degrees)
            }
            
            # Assortativity
            try:
                stats["assortativity"] = xgi.degree_assortativity(
                    H, kind="uniform", exact=True, num_samples=1000
                )
            except Exception:
                stats["assortativity"] = np.nan
        
        summary_data.append(stats)

    # 3. Create DataFrame and Save
    df = pd.DataFrame(summary_data)
    
    # Organising columns logically: Basics -> Degrees -> Edge Sizes -> Advanced
    cols = [
        "split_index", "nodes", "edges", "density",
        "deg_mean", "deg_median", "deg_std", "deg_min", "deg_max",
        "edge_size_mean", "edge_size_median", "edge_size_std", "edge_size_min", "edge_size_max",
        "hub_threshold_95", "assortativity", "degree_skewness", "degree_kurtosis"
    ]
    df = df[cols]
    
    output_filename = os.path.join(target_dir, f"{dataset_name}_splits_features.csv")
    df.to_csv(output_filename, index=False)
    
    print(f"\n[Success] Detailed summary for {dataset_name} saved to: {output_filename}")
    return df




import pandas as pd
import matplotlib.pyplot as plt
import os
import numpy as np

def plot_phase_diagram(
    dataset_names, 
    models_compared, 
    path_results_template, 
    path_mt_template, 
    path_density_template, 
    save_dir=None,
    win_rate_col="Win_Rate",
    gap_mean_col="Gap_Mean",
    density_col="density_overall"
):
    """
    Generates Phase Diagrams using RBF Interpolation (Supersmooth).
    
    Fixes 'Matrix is singular' by:
    1. Averaging duplicates (same MT/Density coordinates).
    2. Adding tiny jitter if necessary.
    """

    all_records = []
    print(f"Aggregating Phase Diagram data for {len(dataset_names)} datasets...")

    # --- 1. DATA COLLECTION ---
    for dataset_name in tqdm(dataset_names, desc="Processing Datasets"):
        path_results = path_results_template.format(dataset=dataset_name)
        if not os.path.exists(path_results): continue
            
        try:
            df_res = pd.read_csv(path_results)
            if 'Comparison' in df_res.columns:
                df_res = df_res[df_res['Comparison'] == models_compared]
            if df_res.empty: continue

            for _, row in df_res.iterrows():
                split_idx = int(row['Split_Index'])
                num_folds = int(row['Num_Folds'])
                val_win_rate = row.get(win_rate_col, np.nan)
                val_gap_mean = row.get(gap_mean_col, np.nan)

                fold_mts = []
                fold_densities = []
                
                for fold in range(num_folds):
                    p_mt = path_mt_template.format(dataset=dataset_name, trial=fold)
                    p_density = path_density_template.format(dataset=dataset_name, trial=fold, split=split_idx)
                    
                    if os.path.exists(p_density):
                        try:
                            d_metrics = pd.read_csv(p_density)
                            if density_col in d_metrics.columns:
                                v = d_metrics[density_col].iloc[0]
                                if pd.notna(v): fold_densities.append(v)
                        except: pass
                    
                    if os.path.exists(p_mt):
                        try:
                            mt_data = pd.read_csv(p_mt)
                            target_mt = np.nan
                            if 'split_idx' in mt_data.columns and 'tmix_clique' in mt_data.columns:
                                m = mt_data[mt_data['split_idx'] == split_idx]
                                if not m.empty: target_mt = m['tmix_clique'].values[0]
                            elif 'tmix_clique' in mt_data.columns:
                                if split_idx < len(mt_data): target_mt = mt_data.iloc[split_idx]['tmix_clique']
                            else:
                                mt_data = pd.read_csv(p_mt, header=None)
                                if split_idx < len(mt_data): target_mt = mt_data.iloc[split_idx, 0]
                            if pd.notna(target_mt): fold_mts.append(target_mt)
                        except: pass

                if len(fold_mts) > 0 and len(fold_densities) > 0:
                    all_records.append({
                        'Dataset': dataset_name,
                        'Split_Index': split_idx,
                        'Mean_MixingTime': np.mean(fold_mts),
                        'Mean_Density': np.mean(fold_densities),
                        'Win_Rate': val_win_rate,
                        'Gap_Mean': val_gap_mean
                    })
        except Exception as e:
            print(f"Error processing {dataset_name}: {e}")

    if not all_records:
        print("Error: No valid data points found.")
        return

    master_df = pd.DataFrame(all_records)
    master_df = master_df.dropna(subset=['Mean_MixingTime', 'Mean_Density'])
    print(f"Total raw points: {len(master_df)}")

    if save_dir and not os.path.exists(save_dir): os.makedirs(save_dir)

    # --- 2. SMOOTH PLOTTING HELPER ---
    def generate_single_plot(z_col, title_suffix, fname_suffix, base_cmap='coolwarm'):
        # 1. Filter Data
        clean_df = master_df.dropna(subset=[z_col])
        if clean_df.empty: return

        # 2. CRITICAL: Handle Duplicates (The cause of Singular Matrix)
        # If two points have the exact same MixingTime and Density, RBF crashes.
        # We group by coordinates and take the mean of the Z-value.
        clean_df = clean_df.groupby(['Mean_MixingTime', 'Mean_Density'], as_index=False)[z_col].mean()
        
        x = clean_df['Mean_MixingTime'].values
        y = clean_df['Mean_Density'].values
        z = clean_df[z_col].values

        # 3. Create Grid
        # Expand slightly beyond min/max to ensure points on edge are shown
        x_range = x.max() - x.min()
        y_range = y.max() - y.min()
        buffer_x = x_range * 0.05
        buffer_y = y_range * 0.05
        
        xi = np.linspace(x.min() - buffer_x, x.max() + buffer_x, 300)
        yi = np.linspace(y.min() - buffer_y, y.max() + buffer_y, 300)
        Xi, Yi = np.meshgrid(xi, yi)

        # 4. Interpolation (Try RBF, fallback to Cubic)
        try:
            # 'linear' RBF: f(r) = r. Good general purpose, no epsilon tuning needed usually.
            rbf = Rbf(x, y, z, function='linear')
            Zi = rbf(Xi, Yi)
        except Exception as e:
            print(f"RBF failed ({e}). Attempting Cubic Interpolation...")
            try:
                # CloughTocher is piecewise cubic, very smooth, robust to singularity
                interp = CloughTocher2DInterpolator(list(zip(x, y)), z)
                Zi = interp(Xi, Yi)
                
                # Fill NaNs (outside convex hull) with Nearest Neighbor to avoid white corners
                # Only if using Cubic/LinearND
                if np.isnan(Zi).any():
                    nearest = NearestNDInterpolator(list(zip(x, y)), z)
                    Zi_near = nearest(Xi, Yi)
                    Zi[np.isnan(Zi)] = Zi_near[np.isnan(Zi)]
                    
            except Exception as e2:
                print(f"All interpolation methods failed: {e2}")
                return

        plt.figure(figsize=(10, 7))

        # --- A. Win Rate Logic ---
        if z_col == 'Win_Rate':
            # Clip to valid range
            Zi = np.clip(Zi, 0.0, 1.0)
            
            levels = [0.0, 0.5, 0.6, 0.7, 1.0]
            colors = ['#4575b4', '#ffffbf', '#fdae61', '#d73027']
            cmap_custom = ListedColormap(colors)
            norm = BoundaryNorm(levels, ncolors=cmap_custom.N, clip=True)
            
            cf = plt.contourf(Xi, Yi, Zi, levels=levels, cmap=cmap_custom, norm=norm, alpha=0.9)
            
            cbar = plt.colorbar(cf, ticks=[0.25, 0.55, 0.65, 0.85])
            cbar.ax.set_yticklabels(['< 0.5', '0.5 - 0.6', '0.6 - 0.7', '> 0.7'])
            cbar.set_label("Win Rate Regions", fontsize=12)

        # --- B. Gap Mean Logic ---
        else:
            levels = np.linspace(z.min(), z.max(), 200)
            cf = plt.contourf(Xi, Yi, Zi, levels=levels, cmap=base_cmap, extend='both', alpha=0.9)
            cbar = plt.colorbar(cf)
            cbar.set_label(z_col, fontsize=12)

        # Overlay Points
        plt.scatter(x, y, c='black', s=25, alpha=0.5, linewidth=0.5, edgecolors='white', label='Data Points')

        plt.title(f"{models_compared}\n{title_suffix}", fontsize=14)
        plt.xlabel("Mean Mixing Time", fontsize=12)
        plt.ylabel("Mean Density", fontsize=12)
        plt.grid(True, linestyle=':', alpha=0.3)

        if save_dir:
            safe_name = models_compared.replace(" ", "_").replace("/", "-")
            fname = os.path.join(save_dir, f"phase_diagram_{safe_name}_{fname_suffix}_smooth.png")
            plt.savefig(fname, dpi=300, bbox_inches='tight')
            print(f"Saved: {fname}")
        
        plt.show()

    # --- 3. EXECUTE ---
    generate_single_plot('Win_Rate', "Win Rate Regions (Smooth)", "win_rate_regions")
    generate_single_plot('Gap_Mean', "Gap Mean Landscape (Smooth)", "gap_mean_smooth", base_cmap='coolwarm')

def plot_phase_diagram_old(dataset_names, path_mt, path_gaps, path_density_template, save_path=None):
    """
    Generates a Continuous Phase Diagram using Contour interpolation.
    Scales colors from Data-Min (Blue) to Data-Max (Red) for maximum contrast.
    """
    
    base_root = "/Users/arthurrondeau/Documents/Academic/Workspace/PhD Research/Hyper-Dynamics"
    all_records = []

    print(f"Aggregating Phase Diagram data for {len(dataset_names)} datasets...")

    # --- 1. DATA COLLECTION ---
    for dataset_name in tqdm(dataset_names, desc="Processing Datasets"):
        path_mt = os.path.join(base_root, f"experiments/MC_convergence/{dataset_name}/trial_000/tmix_scaling_trial_0.csv")
        path_gaps = os.path.join(base_root, f"results/TASK_2_Diagnostic/{dataset_name}/no_hubs_removed/deterministic_beaming/{dataset_name}_mean_gaps.csv")
        path_density_template = os.path.join(base_root, f"experiments/hypergraph_overview/{dataset_name}/trial_000/split_{{}}/structural_evolution_metrics.csv")

        if not os.path.exists(path_gaps):
            print(f"Skipping {dataset_name}: Gaps file not found.")
            continue # Added continue to prevent error
        
        try:
            # 1. Load Gaps
            df = pd.read_csv(path_gaps)
            initial_count = len(df)
            
            if 'Hyperwalk_vs_Clique' not in df.columns: 
                print(f"Skipping {dataset_name}: 'Hyperwalk_vs_Clique' column missing.")
                continue
                
            df['split_idx'] = df['split'].astype(int)

            # 2. Load Mixing Times
            if os.path.exists(path_mt):
                mt_data = pd.read_csv(path_mt)

                # Check Format
                if 'tmix_clique' in mt_data.columns and 'split_idx' in mt_data.columns:
                    mt_data = mt_data[['split_idx', 'tmix_clique']]
                    mt_data = mt_data.rename(columns={'tmix_clique': 'MixingTime'})
                    # print(f"  Loaded New Format MT data for {dataset_name}")
                else:
                    mt_data = pd.read_csv(path_mt, header=None, names=['MixingTime'])
                    mt_data['split_idx'] = mt_data.index
                    # print(f"  Loaded Old Format MT data for {dataset_name}")

                # MERGE DEBUGGING
                df = pd.merge(df, mt_data, on='split_idx', how='inner')
                
                if len(df) < initial_count:
                    print(f"  [Warning] {dataset_name}: Lost {initial_count - len(df)} rows during MixingTime Merge. (Indices mismatch?)")
            else: 
                print(f"Skipping {dataset_name}: Mixing Time file not found.")
                continue

            # 3. Load Densities
            densities = []
            missing_density_count = 0
            
            for split_id in df['split_idx']:
                file_path = path_density_template.format(split_id)
                val = np.nan
                if os.path.exists(file_path):
                    try:
                        d_metrics = pd.read_csv(file_path)
                        if 'density_overall' in d_metrics.columns:
                            val = d_metrics['density_overall'].iloc[0]
                    except:
                        raise(f'no file found for the density {file_path}')
                        pass
                
                if np.isnan(val):
                    missing_density_count += 1
                densities.append(val)
            
            df['Density'] = densities

            if missing_density_count > 0:
                print(f"  [Warning] {dataset_name}: {missing_density_count} splits missing Density files.")

            # 4. Clean Data (The likely culprit)
            len_before_clean = len(df)
            df_clean = df.dropna(subset=['MixingTime', 'Density', 'Hyperwalk_vs_Clique'])
            len_after_clean = len(df_clean)
            
            if len_after_clean < len_before_clean:
                print(f"  [Data Loss] {dataset_name}: Dropped {len_before_clean - len_after_clean} rows due to NaNs.")
                # Optional: specific check
                if df['Density'].isna().sum() > 0: print(f"    - Missing Densities: {df['Density'].isna().sum()}")
                if df['MixingTime'].isna().sum() > 0: print(f"    - Missing MixingTime: {df['MixingTime'].isna().sum()}")

            all_records.extend(df_clean.to_dict('records'))

        except Exception as e:
            print(f"Skipping {dataset_name}: Error -> {e}")

    if not all_records:
        print("Error: No valid data points found.")
        return

    master_df = pd.DataFrame(all_records)
    print('-' * 30)
    print(f"Total points in final Phase Diagram: {len(master_df)}")
    print('-' * 30)
    # --- 2. SETUP DATA-DRIVEN COLOR SCALE ---
    # We ignore 0.0 as the center. We stretch the map from Min to Max.
    data_min = master_df['Hyperwalk_vs_Clique'].min()
    data_max = master_df['Hyperwalk_vs_Clique'].max()
    
    print(f"Color Scale Range: {data_min:.4f} (Blue) to {data_max:.4f} (Red)")
    
    # Create levels from exactly min to max
    levels = np.linspace(data_min, data_max, 200)

    # --- 3. PLOTTING ---
    plt.figure(figsize=(12, 8))
    
    # A. Tricontourf
    cntr = plt.tricontourf(
        master_df['MixingTime'],
        master_df['Density'],
        master_df['Hyperwalk_vs_Clique'],
        levels=levels,
        cmap='coolwarm',
        extend='both'
    )
    
    # B. Colorbar
    cbar = plt.colorbar(cntr)
    cbar.set_label('Gap: Hyperwalk - Clique (F1 Score)', fontsize=12)
    # Set tick labels to show the min, mid, and max
    cbar.set_ticks(np.linspace(data_min, data_max, 10))

    # C. Overlay Data Points
    plt.scatter(
        master_df['MixingTime'], 
        master_df['Density'], 
        c='black', 
        s=15, 
        alpha=0.3, 
        linewidth=0
    )

    plt.title(f"Continuous Phase Diagram\n(Scaled from Min {data_min:.3f} to Max {data_max:.3f})", fontsize=15)
    plt.xlabel("Mixing Time (MC Convergence)", fontsize=12)
    plt.ylabel("Overall Density", fontsize=12)
    plt.grid(True, linestyle=':', alpha=0.3, color='black')

    if save_path:
        if not os.path.exists(save_path): os.makedirs(save_path)
        filename = os.path.join(save_path, "smooth_phase_diagram_rescaled.png")
        plt.savefig(filename, dpi=300, bbox_inches='tight')
        print(f"Plot saved to {filename}")

    plt.show()



def plot_gap_analysis(dataset_names, base_root):
    plt.figure(figsize=(10, 7))
    
    for dataset in tqdm(dataset_names, desc="Processing"):
        try:
            # --- Paths ---
            path_gaps = os.path.join(base_root, f"results/TASK_2_Diagnostic/{dataset}/no_hubs_removed/deterministic_beaming/{dataset}_mean_gaps.csv")
            path_mt = os.path.join(base_root, f"experiments/MC_convergence/{dataset}/trial_000/tmix_scaling_trial_0.csv")
            path_metrics_template = os.path.join(base_root, f"experiments/hypergraph_overview/{dataset}/trial_000/split_{{}}/structural_evolution_metrics.csv")

            # --- 1. Load Gap Data ---
            if not os.path.exists(path_gaps): continue
            df = pd.read_csv(path_gaps)
            df['split_idx'] = df['split'].astype(int)

            # --- 2. Load Mixing Time ---
            if not os.path.exists(path_mt): continue
            mt_data = pd.read_csv(path_mt)
            # Handle format variations
            if 'tmix_clique' in mt_data.columns:
                mt_data = mt_data.rename(columns={'tmix_clique': 'MixingTime'})[['split_idx', 'MixingTime']]
            else:
                mt_data = pd.read_csv(path_mt, header=None, names=['MixingTime'])
                mt_data['split_idx'] = mt_data.index
            
            # Merge
            df = pd.merge(df, mt_data, on='split_idx')

            # --- 3. Get Node Count (from split 0) ---
            # Assuming node count is constant across splits for a dataset
            path_metrics_0 = path_metrics_template.format(0)
            node_count = "Unknown"
            if os.path.exists(path_metrics_0):
                d_metrics = pd.read_csv(path_metrics_0)
                if 'Number_Nodes' in d_metrics.columns:
                    node_count = d_metrics['Number_Nodes'].iloc[0]

            # --- 4. Plot Curve ---
            # Sort by mixing time for a clean line plot
            df_sorted = df.sort_values(by='MixingTime')
            
            # Calculate mean if multiple splits have same mixing time (smoothing)
            df_mean = df_sorted.groupby('MixingTime')['Hyperwalk_vs_Clique'].mean().reset_index()
            
            plt.plot(df_mean['MixingTime'], df_mean['Hyperwalk_vs_Clique'], 
                     marker='o', markersize=4, label=f"N={node_count} ({dataset})")

        except Exception as e:
            print(f"Error processing {dataset}: {e}")

    plt.xlabel("Mixing Time (MC Steps)", fontsize=12)
    plt.ylabel("Gap (Hyperwalk - Clique)", fontsize=12)
    plt.title("Performance Gap vs. Structural Mixing Time", fontsize=14)
    plt.legend(title="Dataset Size")
    plt.grid(True, linestyle='--', alpha=0.5)
    plt.show()



def plot_gap_vs_mt_per_kmax(dataset_names, base_root):
    """
    Plots the Hyperwalk_vs_Clique gap against Mixing Time for each dataset,
    labeled by the Kmax parameter extracted from the dataset name.
    """
    # Store data here to sort by Kmax before plotting
    plot_data = []

    print("Loading and processing data...")
    
    for dataset in tqdm(dataset_names, desc="Processing"):
        try:
            # --- 1. Extract Kmax from dataset name ---
            match = re.search(r"Kmax[_\-]?(\d+)", dataset, re.IGNORECASE)
            if not match:
                print(f"Skipping {dataset}: Could not find Kmax in name.")
                continue
            kmax_val = int(match.group(1))

            # --- 2. Define Paths ---
            # Path to the specific dataset's gap results
            path_gaps = os.path.join(base_root, f"results/TASK_2_Diagnostic/{dataset}/no_hubs_removed/deterministic_beaming/{dataset}_mean_gaps.csv")
            
            # Path to the reference Mixing Time file (using the reference path from your snippet)
            path_mt = os.path.join(base_root, f"experiments/MC_convergence/synthetic_heterogeneous_watts_strogatz_hypergraph_config41_Kmax60/trial_000/tmix_scaling_trial_0.csv")

            # --- 3. Load & Merge Data ---
            if not os.path.exists(path_gaps) or not os.path.exists(path_mt):
                print(f"Skipping {dataset}: Required files not found.")
                continue

            # Load Gaps
            df = pd.read_csv(path_gaps)
            df['split_idx'] = df['split'].astype(int)

            # Load Mixing Time
            mt_data = pd.read_csv(path_mt)
            print('mt_data',mt_data)
            if 'tmix_clique' in mt_data.columns:
                mt_data = mt_data.rename(columns={'tmix_clique': 'MixingTime'})[['split_idx', 'MixingTime']]
            else:
                mt_data = pd.read_csv(path_mt, header=None, names=['MixingTime'])
                mt_data['split_idx'] = mt_data.index
            
            # Merge
            df = pd.merge(df, mt_data, on='split_idx')

            # --- 4. Process Curve Data ---
            # Sort by mixing time for a clean line plot
            df_sorted = df.sort_values(by='MixingTime')
            
            # Smooth data: Average gap for identical mixing times (handles duplicates)
            df_mean = df_sorted.groupby('MixingTime')['Hyperwalk_vs_Clique'].mean().reset_index()

            # Store the processed dataframe and the kmax label
            plot_data.append({
                'kmax': kmax_val,
                'data': df_mean
            })

        except Exception as e:
            print(f"Error processing {dataset}: {e}")

    print('plot_data',plot_data)
    # --- 5. Plotting ---
    if not plot_data:
        print("No valid data found to plot.")
        return

    # Sort the data by Kmax so the legend is in order (e.g., 5, 10, 20...)
    plot_data.sort(key=lambda x: x['kmax'])

    plt.figure(figsize=(12, 8))
    
    # Iterate through the sorted data and plot
    for item in plot_data:
        kmax = item['kmax']
        df = item['data']
        
        plt.plot(
            df['MixingTime'], 
            df['Hyperwalk_vs_Clique'], 
            label=f'Kmax {kmax}', 
            linewidth=2,
            alpha=0.8
        )

    # --- 6. Formatting ---
    plt.axhline(0, color='black', linewidth=1, linestyle='-') # Zero line for reference
    plt.axhline(0.10, color='red', linestyle=':', label='10% Threshold') # Reference line for your 10% interest
    
    plt.xlabel("Mixing Time (Reference)", fontsize=12)
    plt.ylabel("Gap (Hyperwalk vs Clique)", fontsize=12)
    plt.title("Performance Gap vs Mixing Time across Kmax", fontsize=14)
    plt.legend(title="Dataset Parameter", fontsize=10)
    plt.grid(True, linestyle='--', alpha=0.5)
    
    plt.tight_layout()
    plt.show()



def plot_gap_vs_mt_per_dataset(dataset_names, data_base_root, mt_base_root):
    """
    Plots the 'WR_CI_Low' (Win Rate Confidence Interval Low) for the 
    'Hyperwalk vs Clique' comparison against Mixing Time for each dataset.
    """
    # Store data here to sort by label/kmax before plotting
    plot_data = []

    print("Loading and processing data...")
    
    # Use tqdm for a progress bar if available
    iterator = tqdm(dataset_names, desc="Processing") if 'tqdm' in globals() else dataset_names
    
    for dataset in iterator:
        # --- 1. Define Paths ---
        # Path to the specific dataset's model comparison results
        # Assuming the structure is: base_root/results/TASK_2_Diagnostic/{dataset}/model_comparison.csv
        path_comparison = os.path.join(data_base_root, f"{dataset}/model_comparison.csv")
        
        # Path to the reference Mixing Time file
        # Assuming the structure is: base_root/experiments/MC_convergence/{dataset}/trial_000/tmix_scaling_trial_0.csv
        path_mt = os.path.join(mt_base_root, f"{dataset}/trial_000/tmix_scaling_trial_0.csv")

        # --- 2. Validation ---
        if not os.path.exists(path_comparison):
            print(f"Skipping {dataset}: Comparison file not found at {path_comparison}")
            continue
        if not os.path.exists(path_mt):
            print(f"Skipping {dataset}: Mixing Time file not found at {path_mt}")
            continue

        try:
            # --- 3. Load & Filter Comparison Data ---
            df_comp = pd.read_csv(path_comparison)
            
            # Filter for the specific comparison of interest
            mask = df_comp['Comparison'] == "Hyperwalk vs Clique"
            df_filtered = df_comp[mask].copy()
            
            if df_filtered.empty:
                print(f"Warning: No 'Hyperwalk vs Clique' comparisons found in {dataset}")
                continue
                
            # Keep only relevant columns to avoid merge conflicts
            # We need Split_Index for merging and WR_CI_Low for plotting
            df_filtered = df_filtered[['Split_Index', 'WR_CI_Low']]

            # --- 4. Load Mixing Time Data ---
            # Handling different formats of mixing time files as per original code
            try:
                mt_data = pd.read_csv(path_mt)
                
                # Check if it has a header or not
                if 'tmix_clique' in mt_data.columns:
                    # Case 1: Header exists with 'tmix_clique'
                    mt_data = mt_data.rename(columns={'tmix_clique': 'MixingTime'})
                    # Assume index corresponds to Split_Index unless a column exists
                    if 'split' in mt_data.columns:
                         mt_data['Split_Index'] = mt_data['split'].astype(int)
                    else:
                         mt_data['Split_Index'] = mt_data.index
                    mt_data = mt_data[['Split_Index', 'MixingTime']]
                    
                elif 'MixingTime' in mt_data.columns:
                     # Case 2: Header exists with 'MixingTime'
                    if 'Split_Index' not in mt_data.columns:
                         mt_data['Split_Index'] = mt_data.index
                    mt_data = mt_data[['Split_Index', 'MixingTime']]
                    
                else:
                    # Case 3: No header, assume first column is MixingTime
                    # Reload with header=None to be safe
                    mt_data = pd.read_csv(path_mt, header=None)
                    mt_data.columns = ['MixingTime']
                    mt_data['Split_Index'] = mt_data.index
            except Exception as e:
                print(f"Error reading mixing time for {dataset}: {e}")
                continue
            
            # --- 5. Merge Data ---
            # Inner join on Split_Index to match the correct fold/split
            df_merged = pd.merge(df_filtered, mt_data, on='Split_Index', how='inner')

            if df_merged.empty:
                print(f"Warning: No matching splits found between comparison and mixing time for {dataset}")
                continue

            # --- 6. Process Curve Data ---
            # Sort by mixing time for a clean line plot
            df_sorted = df_merged.sort_values(by='MixingTime')
            
            # Smooth data: Average WR_CI_Low for identical mixing times (handles duplicates/multi-folds)
            df_mean = df_sorted.groupby('MixingTime')['WR_CI_Low'].mean().reset_index()

            # Store the processed dataframe
            plot_data.append({
                'label': dataset,
                'data': df_mean
            })
            
        except Exception as e:
            print(f"Error processing {dataset}: {e}")
            continue

    # --- 7. Plotting ---
    if not plot_data:
        print("No valid data found to plot.")
        return

    # Sort the data by label (dataset name) for consistent legend
    # If dataset names contain numbers (e.g. kmax=5), you might want a natural sort here
    plot_data.sort(key=lambda x: x['label'])

    plt.figure(figsize=(12, 8))
    sns.set_theme(style="whitegrid") # Optional: cleaner look
    
    # Iterate through the sorted data and plot
    for item in plot_data:
        label = item['label']
        df = item['data']
        
        plt.plot(
            df['MixingTime'], 
            df['WR_CI_Low'], 
            label=label, 
            linewidth=2,
            alpha=0.8,
            marker='o',    # Added markers to see data points clearly
            markersize=4
        )

    # --- 8. Formatting ---
    plt.axhline(0, color='black', linewidth=1, linestyle='-') 
    # Reference line for 50% Win Rate (Indistinguishable performance usually implies WR ~ 0.5 depending on metric definition)
    # If WR_CI_Low is the lower bound of win rate > 0.5 means significant win.
    plt.axhline(0.5, color='red', linestyle=':', label='50% Win Rate Threshold') 
    
    plt.xlabel("Mixing Time (Log Scale recommended if wide range)", fontsize=12)
    plt.ylabel("Win Rate (Lower CI) - Hyperwalk vs Clique", fontsize=12)
    plt.title("Lower Bound of Hyperwalk Win Rate vs Mixing Time", fontsize=14)
    plt.legend(title="Dataset", bbox_to_anchor=(1.05, 1), loc='upper left')
    plt.grid(True, linestyle='--', alpha=0.5)
    
    # Optional: Log scale for X axis if mixing times vary by orders of magnitude
    # plt.xscale('log') 
    
    plt.tight_layout()
    plt.show()

def plot_gap_vs_mt_per_dataset_old(dataset_names, base_root):
    """
    Plots the Hyperwalk_vs_Clique gap against Mixing Time for each dataset,
    labeled by their name.
    """
    # Store data here to sort by Kmax before plotting
    plot_data = []

    print("Loading and processing data...")
    
    for dataset in tqdm(dataset_names, desc="Processing"):

        # --- 1. Define Paths ---
        # Path to the specific dataset's gap results
        path_gaps = os.path.join(base_root, f"results/TASK_2_Diagnostic/{dataset}/no_hubs_removed/deterministic_beaming/{dataset}_mean_gaps.csv")
        
        # Path to the reference Mixing Time file (using the reference path from your snippet)
        path_mt = os.path.join(base_root, f"experiments/MC_convergence/{dataset}/trial_000/tmix_scaling_trial_0.csv")

        # --- 3. Load & Merge Data ---
        if not os.path.exists(path_gaps) or not os.path.exists(path_mt):
            print(f"Skipping {dataset}: Required files not found.")
            continue

        # Load Gaps
        df = pd.read_csv(path_gaps)
        df['split_idx'] = df['split'].astype(int)

        # Load Mixing Time
        mt_data = pd.read_csv(path_mt)
        if 'tmix_clique' in mt_data.columns:
            mt_data = mt_data.rename(columns={'tmix_clique': 'MixingTime'})[['split_idx', 'MixingTime']]
        else:
            mt_data = pd.read_csv(path_mt, header=None, names=['MixingTime'])
            mt_data['split_idx'] = mt_data.index
        
        # Merge
        df = pd.merge(df, mt_data, on='split_idx')

        # --- 4. Process Curve Data ---
        # Sort by mixing time for a clean line plot
        df_sorted = df.sort_values(by='MixingTime')
        
        # Smooth data: Average gap for identical mixing times (handles duplicates)
        df_mean = df_sorted.groupby('MixingTime')['Hyperwalk_vs_Clique'].mean().reset_index()

        # Store the processed dataframe and the kmax label
        plot_data.append({
            'label': dataset,
            'data': df_mean
        })
        print('data',df_mean)

    # --- 5. Plotting ---
    if not plot_data:
        print("No valid data found to plot.")
        return

    # Sort the data by Kmax so the legend is in order (e.g., 5, 10, 20...)
    plot_data.sort(key=lambda x: x['label'])

    plt.figure(figsize=(12, 8))
    
    # Iterate through the sorted data and plot
    for item in plot_data:
        label = item['label']
        df = item['data']
        
        plt.plot(
            df['MixingTime'], 
            df['Hyperwalk_vs_Clique'], 
            label=f'label {label}', 
            linewidth=2,
            alpha=0.8
        )

    # --- 6. Formatting ---
    plt.axhline(0, color='black', linewidth=1, linestyle='-') # Zero line for reference
    plt.axhline(0.10, color='red', linestyle=':', label='10% Threshold') # Reference line for your 10% interest
    
    plt.xlabel("Mixing Time (Reference)", fontsize=12)
    plt.ylabel("Gap (Hyperwalk vs Clique)", fontsize=12)
    plt.title("Performance Gap vs Mixing Time across Kmax", fontsize=14)
    plt.legend(title="Dataset Parameter", fontsize=10)
    plt.grid(True, linestyle='--', alpha=0.5)
    
    plt.tight_layout()
    plt.show()





# =========================================
# 1. STATISTICAL ENGINE (The Validator)
# =========================================
class StatisticalValidator:
    """
    Handles robust CI generation and Statistical Diagnostics (Size/Power)
    for the Pooled (Low-K) method.
    """
    def __init__(self, seed: int = 42):
        self.rng = np.random.default_rng(seed)

    def _get_wilson_ci(self, array_a, array_b, alpha=0.05):
        """Standard Wilson Interval for Win Rate (A > B)"""
        # Ensure numpy arrays
        a = np.asarray(array_a)
        b = np.asarray(array_b)
        
        wins = np.sum(a > b)
        n = len(a)
        ties = np.sum(a == b)
        if n == 0: return 0.0, 0.0
        low, high = proportion_confint(wins, n, alpha=alpha, method='wilson') ## Confidence interval for a binomial proportion
        low_tie, high_tie = proportion_confint(ties, n, alpha=alpha, method='wilson')
        return low, high, low_tie, high_tie

    def _get_bootstrap_ci(self, diffs, alpha=0.05, n_boot=2000):
        """Full Bootstrap CI for Continuous Gaps (No shortcuts, full vectorization)"""
        diffs = np.asarray(diffs)
        n = len(diffs)
        if n == 0: return 0.0, 0.0
        
        # Generate indices: (n_boot, n)
        idxs = self.rng.integers(0, n, size=(n_boot, n))
        samples = diffs[idxs] # Broadcast indexing
        means = np.mean(samples, axis=1)
        
        low = np.percentile(means, (alpha/2)*100)
        high = np.percentile(means, (1 - alpha/2)*100)
        return low, high

    def run_diagnostics(self, array_a, array_b, metric_type="continuous", B=500):
        """
        Runs SIZE (False Positive Rate) and POWER (True Positive Rate) checks via simulation.
        """
        a = np.asarray(array_a)
        b = np.asarray(array_b)
        n = len(a)
        if n == 0: return {"size_rate": 0, "power_rate": 0}

        if metric_type == "continuous":
            # Continuous Gap (F1). Null Hypothesis H0: Mean Diff = 0.
            D_obs = a - b
            null_ref = 0.0
            # Lambda to just get CIs quickly
            ci_func = lambda d: self._get_bootstrap_ci(d, n_boot=1000) 
        else:
            # Binary Win Rate. Null Hypothesis: Win Rate = 0.5.
            D_obs = np.stack((a, b), axis=1)
            # Since Hyperwalk and Clique could have a significant proportion of ties, 
            # the random baseline is NOT 0.5.
            # It is 0.5 * (1 - Tie_Rate). 
            n_ties = np.sum(a == b)
            tie_rate = n_ties / n
            null_ref = 0.5 * (1.0 - tie_rate)
            ci_func = lambda d: self._get_wilson_ci(d[:,0], d[:,1])

        # --- CHECK 1: SIZE (Type I Error) ---
        # Force Null Hypothesis (Destroy Signal)
        rejections_size = 0
        for _ in range(B):
            if metric_type == "continuous":
                # Random Sign Flip (Mean -> 0)
                signs = self.rng.choice([-1.0, 1.0], size=n)
                D_null = D_obs * signs
                low, high = ci_func(D_null)

            else:
                # Random Swap A/B (WinRate -> 0.5)
                swap_mask = self.rng.integers(0, 2, size=n).astype(bool)
                D_null = D_obs.copy()
                D_null[swap_mask, 0], D_null[swap_mask, 1] = D_null[swap_mask, 1], D_null[swap_mask, 0].copy()

                low, high, low_tie, high_tie = ci_func(D_null)
            if not (low <= null_ref <= high):
                rejections_size += 1
        
        # --- CHECK 2: POWER (Type II Error) ---
        # Keep Signal (Bootstrap Observed)
        rejections_power = 0
        for _ in range(B):
            # Bootstrap Resample
            idxs = self.rng.integers(0, n, size=n)
            D_boot = D_obs[idxs]
            low, high, *_ = ci_func(D_boot)
            if not (low <= null_ref <= high):
                rejections_power += 1

        size_rate = rejections_size / B    # Target ~0.05
        power_rate = rejections_power / B   # Target > 0.80
        if size_rate > 0.10:
            print(f"  [Warning] Size too high: {size_rate:.3f} (Expected ~0.05). CI may be too narrow.")
        if power_rate < 0.80:
            print(f"  [Warning] Power too low: {power_rate:.3f} (Expected >0.80). CI may be too wide or data too noisy.")

        return {
            "size_rate": size_rate,    # Target ~0.05
            "power_rate": power_rate,  # Target > 0.80
        }


# =========================================
# 2. MAIN ANALYSIS FUNCTION
# =========================================
def analyze_model_TASK2(summary_folder: str, size_range, output_csv: str = "adaptive_tournament_results.csv"):
    """
    Adaptive Statistical Analysis:
    1. Scans folder to find (Split, Fold) pairs.
    2. IF Folds < 5: Uses POOLED Analysis (Wilson/Bootstrap + Size/Power Checks).
    3. IF Folds >= 5: Uses FOLD-LEVEL Analysis (Paired T-Tests + Analytic Power).
    4. Saves all results to a unified CSV.
    """
    
    # --- 1. DISCOVERY PHASE ---
    files = [f for f in os.listdir(summary_folder) if f.startswith("summary_run_") and f.endswith(".json")]
    name_pattern = re.compile(r"summary_run_(\d+)_split_(\d+)_")
    
    split_map = defaultdict(list)
    file_map = {} 
    
    print(f"Scanning {len(files)} files...")
    
    for fname in files:
        match = name_pattern.search(fname)
        if not match: continue
        fold_idx = int(match.group(1))
        split_idx = int(match.group(2))
        split_map[split_idx].append(fold_idx)
        file_map[(split_idx, fold_idx)] = os.path.join(summary_folder, fname)

    # --- 2. EXECUTION PHASE ---
    all_results = []
    comparisons = [
        # Non Markovian Comparison
        ("Hyperwalk_NL", "H_NL", "Clique", "C"),
        ("Hyperwalk_L", "H_L", "Clique", "C"),

        # State of the art comparison
        ("EDVW", "EDVW_H", "Clique", "C"),
        
        # Non-Linear Hypergraph Models vs. Clique
        ("NL_alpha_0.5_hyper", "NL_alpha_0_5_hypergraph", "Clique", "C"),
        ("NL_alpha_2.0_hyper", "NL_alpha_2_hypergraph", "Clique", "C"),
        
        # Non-Linear Pairwise Models vs. Clique
        ("NL_alpha_0.5_pair", "NL_alpha_0_5_pairwise", "Clique", "C"),
        ("NL_alpha_2.0_pair", "NL_alpha_2_pairwise", "Clique", "C")
    ]
    
    sorted_splits = sorted(split_map.keys())
    
    for split_id in sorted_splits:
        folds = sorted(list(set(split_map[split_id]))) 
        num_folds = len(folds)
        
        print(f"\n" + "="*60)
        print(f">>> SPLIT {split_id} | Found {num_folds} Folds: {folds}")
        
        # Load data
        split_data = _load_split_data(split_id, folds, file_map, size_range)
        
        # --- BRANCHING LOGIC ---
        if num_folds < 5:
            print(f"    [MODE] Low K ({num_folds}). Using POOLED Analysis with Simulated Power Checks.")
            method = "Pooled_Sample_Level"
            stats_func = _analyze_pooled_low_k
        else:
            print(f"    [MODE] High K ({num_folds}). Using FOLD Aggregation with Analytic Power.")
            method = "Fold_Aggregated_Level"
            stats_func = _analyze_aggregated_high_k

        # Run comparisons
        for name_A, key_A, name_B, key_B in comparisons:
            res = stats_func(split_data, name_A, key_A, name_B, key_B)
            if res:
                res["Split_Index"] = split_id
                res["Num_Folds"] = num_folds
                res["Method"] = method
                all_results.append(res)

    # --- 3. SAVE TO CSV ---
    _save_to_csv(all_results, os.path.join(summary_folder, output_csv))


# =========================================
# 3. HELPER FUNCTIONS (Strategies)
# =========================================


import json
from collections import defaultdict

def _load_split_data(split_id, folds, file_map, size_range):
    """
    Loads data for a specific split and set of folds, filtering edges by size.
    Asserts that at least one edge meets the size criteria.
    """
    data = defaultdict(lambda: defaultdict(lambda: {'f1': [], 'hits': []}))
    total_edges_passed = 0
    
    # Unpack size range for readability
    min_size, max_size = size_range

    for fold in folds:
        path = file_map.get((split_id, fold))
        if not path:
            continue
            
        try:
            with open(path, 'r') as f:
                content = json.load(f)
            
            if 'per_edge' not in content:
                continue
            
            for edge in content['per_edge']:
                em_nodes = edge.get('em_nodes', [])
                edge_size = len(em_nodes)
                print('edge size',edge_size)
                if min_size <= edge_size <= max_size:
                    total_edges_passed += 1
                    
                    # Mapping of internal keys to their metrics
                    model_keys = {
                        # Topological Models
                        'H_NL': 'H_NL', 
                        'H_L': 'H_L', 
                        'C': 'C', 
                        'EDVW_H': 'EDVW_H', 
                        
                        # Non-Linear Variants
                        'NL_alpha_0_5_hypergraph': 'NL_alpha_0_5_hypergraph',
                        'NL_alpha_2_hypergraph': 'NL_alpha_2_hypergraph',
                        'NL_alpha_0_5_pairwise': 'NL_alpha_0_5_pairwise',
                        'NL_alpha_2_pairwise': 'NL_alpha_2_pairwise',
                        
                        # The Noise Floor
                        'RANDOM': 'RANDOM'
                    }

                    for m_name, prefix in model_keys.items():
                        f1_val = edge.get(f'{prefix}_f1')
                        hits_val = edge.get(f'{prefix}_hits')
                        
                        if f1_val is not None:
                            data[fold][m_name]['f1'].append(float(f1_val))
                        if hits_val is not None:
                            data[fold][m_name]['hits'].append(int(hits_val))
        except (json.JSONDecodeError, IOError) as e:
            # Silently passing on all exceptions is dangerous; 
            # at least catch specific IO/JSON errors.
            print(f"Warning: Failed to process {path}: {e}")
            pass

    # ASSERTION: Ensure the filtering wasn't so strict that it returned nothing
    assert total_edges_passed > 0, (
        f"Data Loading Error: Zero edges found within size range {size_range} "
        f"for split {split_id}."
    )
    print(f'Analyzed Split {split_id}: Total Edges Passed Size Filter = {total_edges_passed}')
    return data


def _analyze_pooled_low_k(fold_data, name_A, key_A, name_B, key_B):
    """
    Strategy for Low K:
    1. Pool all edges.
    2. Run Validator Diagnostics (Simulated Size/Power).
    3. Run Bootstrap/Wilson CIs.
    4. Check Stability (Fold 1 vs Fold 2).
    """
    validator = StatisticalValidator()

    # 1. Flatten Data
    pool_f1_A, pool_f1_B = [], []
    pool_hits_A, pool_hits_B = [], []
    
    # Store per-fold data for stability check
    f1_pairs_folds = [] 
    
    sorted_folds = sorted(fold_data.keys())
    for f in sorted_folds:
        f1_a = fold_data[f][key_A]['f1']
        f1_b = fold_data[f][key_B]['f1']
        hits_a = fold_data[f][key_A]['hits']
        hits_b = fold_data[f][key_B]['hits']
        
        if not f1_a: continue
        
        f1_pairs_folds.append((f1_a, f1_b))
        pool_f1_A.extend(f1_a); pool_f1_B.extend(f1_b)
        pool_hits_A.extend(hits_a); pool_hits_B.extend(hits_b)

    if not pool_f1_A: return None

    # 2. Run Diagnostics (Size/Power)
    # Note: B=500 is a good trade-off between speed and accuracy for diagnostics
    print(f"      Running Diagnostics for {name_A} vs {name_B}...")
    diag_f1 = validator.run_diagnostics(pool_f1_A, pool_f1_B, metric_type="continuous", B=500)
    diag_wr = validator.run_diagnostics(pool_hits_A, pool_hits_B, metric_type="binary", B=500)

    # 3. Calculate Actual Metrics (Production Quality)
    # Win Rate
    wr_lo, wr_hi, ti_lo, ti_hi = validator._get_wilson_ci(pool_hits_A, pool_hits_B)
    wins = np.sum(np.array(pool_hits_A) > np.array(pool_hits_B))
    tie = np.sum(np.array(pool_hits_A) == np.array(pool_hits_B))
    win_rate = wins / len(pool_hits_A)
    tie_rate = tie / len(pool_hits_A)

    # F1 Gap
    gaps = np.array(pool_f1_A) - np.array(pool_f1_B)
    mean_gap = np.mean(gaps)
    gap_lo, gap_hi = validator._get_bootstrap_ci(gaps, n_boot=5000)
    
    # 4. Stability Check (Fold Consistency)
    stable = True
    p_val_stab = 1.0
    if len(sorted_folds) >= 2:
        g0 = np.array(f1_pairs_folds[0][0]) - np.array(f1_pairs_folds[0][1])
        g1 = np.array(f1_pairs_folds[1][0]) - np.array(f1_pairs_folds[1][1])
        try:
            _, p_val_stab = stats.ttest_ind(g0, g1, equal_var=False)
            if p_val_stab < 0.05: stable = False
        except: pass

    # Verdict
    verdict = "Draw"
    if gap_lo > 0: verdict = name_A
    elif gap_hi < 0: verdict = name_B

    return {
        "Comparison": f"{name_A} vs {name_B}",
        "Model_A": name_A, "Model_B": name_B,
        
        "Win_Rate": win_rate, "WR_CI_Low": wr_lo, "WR_CI_High": wr_hi,
        "Tie_Rate": tie_rate, "Tie_CI_Low": ti_lo, "Tie_CI_High": ti_hi,
        "Gap_Mean": mean_gap, "Gap_CI_Low": gap_lo, "Gap_CI_High": gap_hi,
        
        # Simulated Diagnostics
        "Gap_TypeI_Check": diag_f1['size_rate'], 
        "Gap_Power_Check": diag_f1['power_rate'],
        "WR_TypeI_Check": diag_wr['size_rate'], 
        "WR_Power_Check": diag_wr['power_rate'],
        
        "Folds_Stability_P": p_val_stab, "Is_Stable": stable, "Verdict": verdict
    }

def _analyze_aggregated_high_k(fold_data, name_A, key_A, name_B, key_B):
    """
    Strategy for High K (e.g., 10 Folds):
    1. Aggregates metrics per fold.
    2. CHECKS for NaNs and Zero Variance (Critical Diagnostics).
    3. CHECKS Normality assumption (Shapiro-Wilk).
    4. Uses Paired T-Test for CIs.
    5. Calculates Analytic Power.
    """
    fold_win_rates = []
    fold_tie_rates = []
    fold_gaps = []
    
    sorted_folds = sorted(fold_data.keys())
    
    # --- 1. COLLECT DATA ---
    for f in sorted_folds:
        hits_a = np.array(fold_data[f][key_A]['hits'])
        hits_b = np.array(fold_data[f][key_B]['hits'])
        f1_a   = np.array(fold_data[f][key_A]['f1'])
        f1_b   = np.array(fold_data[f][key_B]['f1'])
        
        if len(hits_a) == 0: continue

        # Calculate raw metrics
        try:
            wr = np.sum(hits_a > hits_b) / len(hits_a)
            tr = np.sum(hits_a == hits_b) / len(hits_a)
            gap = np.mean(f1_a - f1_b)
            fold_win_rates.append(wr)
            fold_tie_rates.append(tr)
            fold_gaps.append(gap)
        except Exception as e:
            print(f"[WARNING] Fold {f} failed metric calc: {e}")
            continue

    if len(fold_win_rates) < 2: 
        print(f"[WARNING] Skipping {name_A} vs {name_B}: Not enough valid folds (Found {len(fold_win_rates)}).")
        return None
    
    K = len(fold_win_rates)
    
    # --- 2. DIAGNOSE ISSUES ---
    # Check for NaNs
    if np.isnan(fold_gaps).any():
        print(f"!!! [CRITICAL] NaNs detected in F1 Gaps for {name_A} vs {name_B} !!!")
        print(f"    Gaps: {fold_gaps}")
        return None # Stop here, data is corrupted

    # Check for Zero Variance (Perfect Consistency)
    std_gap = np.std(fold_gaps, ddof=1)
    if std_gap < 1e-12:
        print(f"!!! [CRITICAL] Zero Variance detected for {name_A} vs {name_B} !!!")
        print(f"    All {K} folds have identical performance gap: {fold_gaps[0]:.4f}")
        
        # Handle Zero Variance Case Manually
        mean_gap = np.mean(fold_gaps)
        mean_wr = np.mean(fold_win_rates)
        mean_tr = np.mean(fold_tie_rates)
        return {
            "Comparison": f"{name_A} vs {name_B}", "Model_A": name_A, "Model_B": name_B,
            "Win_Rate": mean_wr, "WR_CI_Low": mean_wr, "WR_CI_High": mean_wr,
            "Tie_Rate": mean_tr, "Tie_CI_Low": mean_tr, "Tie_CI_High": mean_tr,
            "Gap_Mean": mean_gap, "Gap_CI_Low": mean_gap, "Gap_CI_High": mean_gap,
            "Gap_TypeI_Check": 0.05, "Gap_Power_Check": 1.0, 
            "WR_TypeI_Check": 0.05, "WR_Power_Check": 1.0,
            "Folds_Stability_P": 0.0 if abs(mean_gap) > 1e-9 else 1.0,
            "Normality_P": 1.0, # Uniform distribution is not normal, but assumption is moot here
            "Verdict": name_A if mean_gap > 0 else name_B
        }

    # --- 3. CHECK NORMALITY ASSUMPTION (Shapiro-Wilk) ---
    # We check if the F1-scores gaps are normally distributed.
    try:
        shapiro_stat_gaps, shapiro_p_gaps = stats.shapiro(fold_gaps)
    except:
        print(f"[WARNING] Shapiro-Wilk test failed for F1 Gaps in {name_A} vs {name_B}. Assuming normality for CI calculation.")

    # We check if the wins rates are normally distributed.
    try:
        shapiro_stat_win, shapiro_p_win = stats.shapiro(fold_win_rates)
    except:
        print(f"[WARNING] Shapiro-Wilk test failed for {name_A} vs {name_B}. Assuming normality for CI calculation.")
        shapiro_p_win = 1.0 # Should not fail with N >= 3, but fallback just in case


    # --- 4. STANDARD CALCULATION (Safe path) ---
    # Win Rate
    mean_wr = np.mean(fold_win_rates)
    se_wr = stats.sem(fold_win_rates)
    wr_ci = stats.t.interval(0.95, df=K-1, loc=mean_wr, scale=se_wr)
    
    # Tie Rate
    mean_tr = np.mean(fold_tie_rates)
    se_tr = stats.sem(fold_tie_rates)
    tr_ci = stats.t.interval(0.95, df=K-1, loc=mean_tr, scale=se_tr)

    # F1 Gap
    mean_gap = np.mean(fold_gaps)
    se_gap = std_gap / np.sqrt(K)
    gap_ci = stats.t.interval(0.95, df=K-1, loc=mean_gap, scale=se_gap)
    
    # Stability P-Value (Is Gap significantly different from 0?)
    # This is redundant with checking if CI includes 0, but good for reporting evidence strength.
    t_stat, p_val = stats.ttest_1samp(fold_gaps, 0.0)
    Is_Stable = p_val >= 0.05

    # --- 5. ANALYTIC POWER ---
    # Effect Size d = Mean / Std
    cohens_d = mean_gap / std_gap
    
    try:
        from statsmodels.stats.power import TTestPower
        power_solver = TTestPower()
        analytic_power = power_solver.solve_power(
            effect_size=abs(cohens_d), 
            nobs=K, 
            alpha=0.05, 
            alternative='two-sided'
        )
    except:
        print(f"[WARNING] Failed to calculate analytic power for {name_A} vs {name_B}. Setting to 0.0.")

    # Verdict
    verdict = "Draw"
    if gap_ci[0] > 0: verdict = name_A
    elif gap_ci[1] < 0: verdict = name_B

    return {
        "Comparison": f"{name_A} vs {name_B}",
        "Model_A": name_A, "Model_B": name_B,
        
        "Win_Rate": mean_wr, "WR_CI_Low": wr_ci[0], "WR_CI_High": wr_ci[1],
        "Tie_Rate": mean_tr, "Tie_CI_Low": tr_ci[0], "Tie_CI_High": tr_ci[1],
        "Gap_Mean": mean_gap, "Gap_CI_Low": gap_ci[0], "Gap_CI_High": gap_ci[1],
        
        "Gap_TypeI_Check": 0.05,  
        "Gap_Power_Check": analytic_power, # Probability of failing to identify a true gap effect of 5% or larger
        
        "WR_TypeI_Check": 0.05,
        "WR_Power_Check": analytic_power, 
        
        "Folds_Stability_P": p_val, 
        "Is_Stable": Is_Stable,
        "Normality_Gaps_P_Val": shapiro_p_gaps, # P value shapiro test for normality
        "Normality_Wins_Rate_P_Val": shapiro_p_win, # P value shapiro test for normality
        "Verdict": verdict
    }

def _save_to_csv(results, path):
    if not results: return
    # Extended Keys
    keys = [
        "Split_Index", "Num_Folds", "Method",
        "Comparison", "Model_A", "Model_B",
        "Win_Rate", "WR_CI_Low", "WR_CI_High",
        "Tie_Rate", "Tie_CI_Low", "Tie_CI_High",
        "Gap_Mean", "Gap_CI_Low", "Gap_CI_High",
        "Folds_Stability_P", "Is_Stable", "Verdict",
        "Gap_TypeI_Check", "Gap_Power_Check", 
        "WR_TypeI_Check", "WR_Power_Check",
        "Normality_Wins_Rate_P_Val", "Normality_Gaps_P_Val"
    ]
    try:
        with open(path, 'w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=keys)
            writer.writeheader()
            for r in results:
                row = r.copy()
                for k, v in row.items():
                    if isinstance(v, float): row[k] = round(v, 4)
                writer.writerow(row)
        print(f"\n[SUCCESS] Adaptive results saved to: {path}")
    except Exception as e:
        print(f"[ERROR] CSV Save failed: {e}")



def plot_TASK2_results(summary_folder: str, csv_filename: str):
    """
    Plots Win Rates and F1 Gaps with 95% Confidence Intervals across Splits.
    
    Features:
    - Visualizes 'adaptive_tournament_results.csv'.
    - Top Chart: Win Rate (Reference line at 0.5).
    - Bottom Chart: F1 Gap (Reference line at 0.0).
    - Offsets markers slightly so error bars do not overlap.
    """
    
    file_path = os.path.join(summary_folder, csv_filename)
    if not os.path.exists(file_path):
        print(f"[ERROR] Could not find file: {file_path}")
        return

    # 1. Load Data
    try:
        df = pd.read_csv(file_path)
    except Exception as e:
        print(f"[ERROR] Failed to read CSV: {e}")
        return

    if df.empty:
        print("[WARNING] CSV is empty. Nothing to plot.")
        return

    # Ensure Split_Index is sorted
    df = df.sort_values(by="Split_Index")
    
    # Identify unique comparisons (e.g., "H vs C", "H vs EDVW")
    comparisons = df["Comparison"].unique()
    splits = df["Split_Index"].unique()
    
    # 2. Setup Plot
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 10), sharex=True)
    
    # Color map for consistency
    colors = plt.cm.tab10(np.linspace(0, 1, len(comparisons)))
    
    # Jitter logic: Offset each comparison slightly on the X-axis
    # e.g., if 3 comparisons, offsets might be [-0.1, 0, 0.1]
    width = 0.15
    offsets = np.linspace(-width * (len(comparisons)-1)/2, width * (len(comparisons)-1)/2, len(comparisons))

    # --- PLOT 1: WIN RATES ---
    for i, comp in enumerate(comparisons):
        subset = df[df["Comparison"] == comp]
        
        x = subset["Split_Index"] + offsets[i]
        y = subset["Win_Rate"]
        
        # Calculate Error bars (distance from mean)
        # Matplotlib expects shape (2, N): [[lower_errors], [upper_errors]]
        y_err_lower = y - subset["WR_CI_Low"]
        y_err_upper = subset["WR_CI_High"] - y
        y_err = [y_err_lower, y_err_upper]
        
        ax1.errorbar(x, y, yerr=y_err, fmt='o-', label=comp, capsize=5, color=colors[i], markersize=6)

    # Styling Plot 1
    ax1.axhline(0.5, color='gray', linestyle='--', linewidth=1.5, alpha=0.7, label='Random/Tie (0.5)')
    ax1.set_ylabel("Win Rate (Pr[A > B])", fontsize=12, fontweight='bold')
    ax1.set_title("Model Win Rates across Splits (with 95% CI)", fontsize=14)
    ax1.grid(True, linestyle=':', alpha=0.6)
    ax1.legend(loc='upper right', fontsize=9, frameon=True)

    # --- PLOT 2: F1 GAPS ---
    for i, comp in enumerate(comparisons):
        subset = df[df["Comparison"] == comp]
        
        x = subset["Split_Index"] + offsets[i]
        y = subset["Gap_Mean"]
        
        # Calculate Error bars
        y_err_lower = y - subset["Gap_CI_Low"]
        y_err_upper = subset["Gap_CI_High"] - y
        y_err = [y_err_lower, y_err_upper]
        
        ax2.errorbar(x, y, yerr=y_err, fmt='s-', label=comp, capsize=5, color=colors[i], markersize=6)

    # Styling Plot 2
    ax2.axhline(0.0, color='black', linestyle='-', linewidth=1, alpha=0.8, label='No Difference (0.0)')
    ax2.set_ylabel("F1 Score Gap (Model A - Model B)", fontsize=12, fontweight='bold')
    ax2.set_xlabel("Split Index (Configuration)", fontsize=12)
    ax2.set_title("F1 Performance Gap (Magnitude of Improvement)", fontsize=14)
    ax2.grid(True, linestyle=':', alpha=0.6)
    
    # Ensure X-ticks are integers (Splits)
    ax2.set_xticks(splits)
    ax2.set_xticklabels(splits)

    # --- FINAL LAYOUT & SAVE ---
    plt.tight_layout()
    
    output_path = os.path.join(summary_folder, "TASK2_results_plot.png")
    plt.savefig(output_path, dpi=300)
    print(f"[SUCCESS] Plot saved to: {output_path}")
    plt.close()



### HELPERS FILES MERGER FOR OLD EMPIRICAL ANALYSIS (NOT USED IN ADAPTIVE TOURNAMENT)
def merge_fold_files(source_folder: str, output_folder: str = None):
    """
    Scans for files like 'summary_run_03_14.json' (Fold 0) or 'summary_run_115_30.json' (Fold 1).
    Concatenates the 'per_edge' lists into a single file per fold: 'summary_run_{fold}_split_0_3_inf.json'.
    """
    if output_folder is None:
        output_folder = source_folder
    
    # Pattern: summary_run_ + ONE DIGIT (Fold) + ANYTHING ELSE + .json
    filename_pattern = re.compile(r"summary_run_(\d)(.+)\.json")
    
    fold_groups = defaultdict(list)
    
    # 1. Group Files by Fold
    print(f"--- Scanning {source_folder} ---")
    files = [f for f in os.listdir(source_folder) if f.endswith(".json")]
    
    for fname in files:
        match = filename_pattern.search(fname)
        # We skip files that look like our OUTPUT format (split_0_3_inf) to avoid recursion
        if match and "split_0_3_inf" not in fname:
            fold_idx = match.group(1) # The single digit (e.g., '0' or '1')
            fold_groups[fold_idx].append(fname)

    # 2. Process Each Fold
    for fold_idx, file_list in sorted(fold_groups.items()):
        print(f"\nProcessing Fold {fold_idx} ({len(file_list)} files found)...")
        
        # This list will hold the edge objects directly
        master_edge_list = []
        
        for fname in sorted(file_list):
            path = os.path.join(source_folder, fname)
            try:
                with open(path, 'r') as f:
                    data = json.load(f)
                    
                    # Extract ONLY the list items from "per_edge"
                    if "per_edge" in data and isinstance(data["per_edge"], list):
                        # Append the items one by one (extend)
                        master_edge_list.extend(data["per_edge"])
                        print(f"  + Added {len(data['per_edge'])} edges from {fname}")
                    else:
                        print(f"  [WARNING] Skipped {fname} (No 'per_edge' list found)")
                        
            except Exception as e:
                print(f"  [ERROR] Could not read {fname}: {e}")

        # 3. Save to the Final Structure
        output_filename = f"summary_run_{fold_idx}_split_0_3_inf.json"
        output_path = os.path.join(output_folder, output_filename)
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        # The structure remains strictly {"per_edge": [...]}
        final_structure = {
            "per_edge": master_edge_list
        }
        
        with open(output_path, 'w') as f:
            json.dump(final_structure, f, indent=2) # indent=2 makes it readable like your example
        
        print(f"  >>> SAVED: {output_filename}")
        print(f"      Total Edges: {len(master_edge_list)}")




import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm

def plot_phase_diagram_win_rate(
    dataset_names, 
    results_path_template, 
    mt_path_template, 
    density_path_template, 
    save_path=None
):
    """
    Generates a Continuous Phase Diagram for WIN RATE (Hyperwalk vs Clique).
    
    Args:
        dataset_names (list): List of dataset names to process.
        results_path_template (str): Path to results CSV with '{dataset}' placeholder.
        mt_path_template (str): Path to mixing time CSV with '{dataset}' placeholder.
        density_path_template (str): Path to density metrics CSV with '{dataset}' and '{split}' placeholders.
        save_path (str, optional): Directory to save the plot.
    """
    
    all_records = []
    print(f"Aggregating Phase Diagram (Win Rate) for {len(dataset_names)} datasets...")

    # --- 1. DATA COLLECTION ---
    for dataset_name in tqdm(dataset_names, desc="Processing Datasets"):
        
        # Resolve specific paths for this dataset
        # We use .replace() instead of .format() to preserve the '{split}' placeholder for later
        path_results = results_path_template.replace("{dataset}", dataset_name)
        path_mt = mt_path_template.replace("{dataset}", dataset_name)
        path_density_base = density_path_template.replace("{dataset}", dataset_name)

        if not os.path.exists(path_results):
            # print(f"Skipping {dataset_name}: Results file not found.")
            continue 
        
        try:
            # --- A. LOAD WIN RATES ---
            df_results = pd.read_csv(path_results)
            
            # Filter for Hyperwalk vs Clique
            # Standardizing Model Names just in case
            mask = (df_results['Model_A'] == 'Hyperwalk') & (df_results['Model_B'] == 'Clique')
            df = df_results[mask].copy()
            
            if df.empty:
                continue

            # Standardize Columns
            if 'Split_Index' in df.columns:
                df['split_idx'] = df['Split_Index'].astype(int)
            elif 'split' in df.columns:
                 df['split_idx'] = df['split'].astype(int)
            
            if 'Win_Rate' not in df.columns:
                print(f"Skipping {dataset_name}: 'Win_Rate' column missing.")
                continue
                
            initial_count = len(df)

            # --- B. LOAD MIXING TIMES ---
            if os.path.exists(path_mt):
                mt_data = pd.read_csv(path_mt)

                if 'tmix_clique' in mt_data.columns and 'split_idx' in mt_data.columns:
                    mt_data = mt_data[['split_idx', 'tmix_clique']]
                    mt_data = mt_data.rename(columns={'tmix_clique': 'MixingTime'})
                else:
                    mt_data = pd.read_csv(path_mt, header=None, names=['MixingTime'])
                    mt_data['split_idx'] = mt_data.index

                # Merge
                df = pd.merge(df, mt_data, on='split_idx', how='inner')
            else: 
                print(f"Skipping {dataset_name}: Mixing Time file not found.")
                continue

            # --- C. LOAD DENSITIES ---
            densities = []
            
            for split_id in df['split_idx']:
                # Resolve the split placeholder
                file_path = path_density_base.replace("{split}", str(split_id))
                
                val = np.nan
                if os.path.exists(file_path):
                    try:
                        d_metrics = pd.read_csv(file_path)
                        if 'density_overall' in d_metrics.columns:
                            val = d_metrics['density_overall'].iloc[0]
                    except:
                        pass
                densities.append(val)
            
            df['Density'] = densities

            # --- D. CLEANUP ---
            df_clean = df.dropna(subset=['MixingTime', 'Density', 'Win_Rate'])
            df_clean = df_clean[['MixingTime', 'Density', 'Win_Rate']]
            df_clean['Dataset'] = dataset_name 
            
            all_records.extend(df_clean.to_dict('records'))

        except Exception as e:
            print(f"Skipping {dataset_name}: Error -> {e}")

    if not all_records:
        print("Error: No valid data points found.")
        return

    master_df = pd.DataFrame(all_records)
    print('-' * 30)
    print(f"Total points in Phase Diagram: {len(master_df)}")
    print('-' * 30)

    # --- 2. SETUP COLOR SCALE ---
    data_min = master_df['Win_Rate'].min()
    data_max = master_df['Win_Rate'].max()
    
    # --- 3. PLOTTING ---
    plt.figure(figsize=(10, 8))
    
    levels = np.linspace(data_min, data_max, 200)

    try:
        cntr = plt.tricontourf(
            master_df['MixingTime'],
            master_df['Density'],
            master_df['Win_Rate'],
            levels=levels,
            cmap='viridis', 
            extend='both'
        )
    except Exception as e:
        print(f"Plotting Error (Tricontourf): {e}")
        return
    
    cbar = plt.colorbar(cntr)
    cbar.set_label('Win Rate (Hyperwalk > Clique)', fontsize=12)
    cbar.set_ticks(np.linspace(data_min, data_max, 10))

    # Scatter points for reference
    plt.scatter(
        master_df['MixingTime'], 
        master_df['Density'], 
        c='white', 
        edgecolors='black',
        s=30, 
        alpha=0.5, 
        linewidth=0.5
    )

    plt.title(f"Phase Diagram: Reliability (Win Rate)\n(N={len(master_df)} Points)", fontsize=15)
    plt.xlabel("Mixing Time (MC Convergence)", fontsize=12)
    plt.ylabel("Overall Density", fontsize=12)
    plt.grid(True, linestyle=':', alpha=0.3, color='black')

    if save_path:
        if not os.path.exists(save_path): os.makedirs(save_path)
        filename = os.path.join(save_path, "phase_diagram_win_rate.png")
        plt.savefig(filename, dpi=300, bbox_inches='tight')
        print(f"Plot saved to {filename}")

    plt.show()


def process_single_dataset(dataset_name, results_root, base_output_dir, size_range):
    try:
        # print(f"Starts: {dataset_name}") # Optional: creates clutter in parallel

        # Initialize path for TASK 2 results
        results_root = Path(results_root)

        results_dir = results_root / dataset_name / "no_hubs_removed"
        det_beaming_dir = results_dir / "deterministic_beaming" 

        dataset_output_dir = os.path.join(base_output_dir, dataset_name)
        
        # Create output dir if it doesn't exist (safety check for parallel write)
        os.makedirs(dataset_output_dir, exist_ok=True)
        # --- EXECUTE ANALYSIS ---
        # 1. Analyze
        analyze_model_TASK2(
            summary_folder=str(det_beaming_dir),
            output_csv=str(os.path.join(dataset_output_dir, "model_comparison.csv")),
            size_range = size_range,
        )

        # 2. Plot
        plot_TASK2_results(
            summary_folder=dataset_output_dir,
            csv_filename='model_comparison.csv'
        )
        
        return f"SUCCESS: {dataset_name}"

    except Exception as e:
        return f"FAILED: {dataset_name} | Error: {str(e)}"
    



def plot_shortest_path_distributions(P_HL: np.ndarray, P_C: np.ndarray, max_k: int = 15):
    """
    Computes the shortest path (reachability) distribution for two transition matrices.
    Distance d(i,j) = k is defined as the first step K where (P^K)[i,j] > 0.
    """
    print("[INFO] Computing Boolean Reachability...")
    N = P_HL.shape[0]
    
    # 1. Convert to Boolean Adjacency (True if P_ij > 0)
    # Using a tiny threshold handles float precision artifacts
    A_HL_base = torch.tensor(P_HL > 1e-8, device='cuda' if torch.cuda.is_available() else 'cpu')
    A_C_base  = torch.tensor(P_C > 1e-8, device=A_HL_base.device)
    
    A_HL = A_HL_base.clone()
    A_C = A_C_base.clone()
    
    # Distance matrices initialized to infinity
    D_HL = torch.full((N, N), float('inf'), device=A_HL.device)
    D_C = torch.full((N, N), float('inf'), device=A_C.device)
    
    # Distance to self is 0
    D_HL.fill_diagonal_(0)
    D_C.fill_diagonal_(0)

    # 2. Iterate K steps to find first arrival times
    for k in range(1, max_k + 1):
        # Find pairs that are reachable at step k, but were NOT reachable before (D == inf)
        mask_HL = (A_HL) & (torch.isinf(D_HL))
        mask_C  = (A_C) & (torch.isinf(D_C))
        
        # Assign distance k
        D_HL[mask_HL] = k
        D_C[mask_C] = k
        
        # Advance the boolean topology by 1 step (A_new = A_current @ A_base)
        if k < max_k:
            A_HL = torch.matmul(A_HL.float(), A_HL_base.float()) > 0
            A_C  = torch.matmul(A_C.float(), A_C_base.float()) > 0

    # 3. Extract finite off-diagonal distances for the distribution
    # We ignore unreachable nodes (inf) and self-loops (0)
    D_HL_cpu = D_HL.cpu().numpy()
    D_C_cpu = D_C.cpu().numpy()
    
    paths_HL = D_HL_cpu[(D_HL_cpu > 0) & (D_HL_cpu < float('inf'))]
    paths_C  = D_C_cpu[(D_C_cpu > 0) & (D_C_cpu < float('inf'))]

    print(f"H_L: Mean Path = {paths_HL.mean():.2f}, Max Path = {paths_HL.max()}")
    print(f"C:   Mean Path = {paths_C.mean():.2f}, Max Path = {paths_C.max()}")

# 4. Plot the discrete distributions side-by-side
    plt.figure(figsize=(12, 6))
    
    # Calculate exact frequencies (Probability Mass Function)
    k_values = np.arange(1, max_k + 1)
    
    counts_HL = np.array([np.sum(paths_HL == k) for k in k_values])
    counts_C = np.array([np.sum(paths_C == k) for k in k_values])
    
    # Normalize to get fractions
    pmf_HL = counts_HL / len(paths_HL) if len(paths_HL) > 0 else np.zeros_like(k_values)
    pmf_C = counts_C / len(paths_C) if len(paths_C) > 0 else np.zeros_like(k_values)

    # Set up the grouped bar chart
    bar_width = 0.35
    x_HL = k_values - bar_width/2
    x_C = k_values + bar_width/2
    
    plt.bar(x_HL, pmf_HL, width=bar_width, label='H_L (Non-Reversible)', color='royalblue', edgecolor='black')
    plt.bar(x_C, pmf_C, width=bar_width, label='C (Clique)', color='seagreen', edgecolor='black')
    
    plt.title("Shortest Path Reachability Distribution", fontsize=14)
    plt.xlabel("Shortest Path Distance ($K$ steps)", fontsize=12)
    plt.ylabel("Fraction of Node Pairs", fontsize=12)
    
    plt.xticks(k_values)
    plt.grid(axis='y', linestyle='--', alpha=0.7)
    plt.legend(fontsize=12)
    plt.tight_layout()
    plt.savefig("/home/rondeaua/PhD_AR/STAGE_1/HyperDynamics/experiments/shortest_path_distribution.png")
    print("[SUCCESS] Saved shortest_path_distribution.png")



def evaluate_signal_to_noise(
    all_batches: list,
    model_stacks: dict, 
    K_candidates: list,
    node_map: dict,
    save_path: str = "snr_evaluation.png"
):
    """
    Computes the Probability Signal-to-Noise Ratio (SNR).
    Measures if the non-reversible operator traps mass on target nodes
    rather than flooding the dense distractors.
    """
    num_total_nodes = len(node_map)
    K_cands = list(K_candidates)
    k_indices = [k - 1 for k in K_cands]

    snr_metrics = {model: np.zeros(len(K_cands)) for model in model_stacks.keys()}
    total_tasks = 0

    print("\n[INFO] Evaluating Probability Signal-to-Noise Ratio (SNR)...")

    for batch in all_batches:
        for j in range(len(batch['pres_ints'])):
            p_idx = batch['pres_ints'][j]  # Seed integers
            m_raw = batch['missing'][j]    # Target original labels
            
            # Map the raw missing labels to integers
            m_idx = [node_map[n] for n in m_raw if n in node_map]

            if len(m_idx) == 0:
                continue

            for model_name, S_stack in model_stacks.items():
                # Extract probabilities: shape -> [len(K_cands), num_total_nodes]
                p_k = S_stack[k_indices][:, p_idx, :].mean(dim=1).cpu().numpy()

                for k_idx in range(len(K_cands)):
                    probs = p_k[k_idx]

                    # 1. Target Mask (The Signal)
                    target_mask = np.zeros(num_total_nodes, dtype=bool)
                    target_mask[m_idx] = True

                    # 2. Distractor Mask (The Noise)
                    distractor_mask = np.ones(num_total_nodes, dtype=bool)
                    distractor_mask[p_idx] = False # Seeds are not noise; ignore them
                    distractor_mask[m_idx] = False # Targets are the signal; ignore them

                    # 3. Calculate Mean Probabilities
                    mean_target_prob = probs[target_mask].mean()
                    mean_distractor_prob = probs[distractor_mask].mean()

                    # 4. Compute SNR
                    # Add epsilon to prevent division by zero
                    snr = mean_target_prob / (mean_distractor_prob + 1e-10)
                    snr_metrics[model_name][k_idx] += snr

            total_tasks += 1

    if total_tasks == 0:
        print("[ERROR] No valid tasks found to compute SNR.")
        return snr_metrics

    # Average across all tasks
    for model in snr_metrics:
        snr_metrics[model] /= total_tasks

    # ---------------------------------------------------------
    # PLOTTING THE SNR DYNAMICS
    # ---------------------------------------------------------
    plt.figure(figsize=(10, 6))
    colors = {'H_L': 'royalblue', 'C': 'seagreen'}

    for model, snr_values in snr_metrics.items():
        color = colors.get(model, 'gray')
        plt.plot(K_cands, snr_values, marker='o', linewidth=2.5, label=model, color=color)

    plt.title("Signal-to-Noise Ratio (SNR) of Probability Flow", fontsize=14)
    plt.xlabel("Lag Time Step ($K$)", fontsize=12)
    plt.ylabel("SNR (Target Mean / Distractor Mean)", fontsize=12)
    
    # Log scale is strictly required to see exponential structural trapping
    plt.yscale('log')
    plt.grid(True, which="both", linestyle='--', alpha=0.5)
    plt.legend(fontsize=12)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    print(f"[SUCCESS] Saved SNR evaluation to {save_path}")

    return snr_metrics