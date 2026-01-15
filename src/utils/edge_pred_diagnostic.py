import pandas as pd
from src.utils.NMC_utils import (simulate_random_walks_hyperwalk, simulate_random_walks_EDVW_hypergraph, step_distributions_from_paths,score_steps_matrixes_NMC_RW,score_steps_matrixes_NMC_RW_propflow,check_row_stochastic_3d)
import os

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


import numpy as np
import pandas as pd

import numpy as np
import pandas as pd
import scipy.sparse as sp
from tqdm import tqdm

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm


import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm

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




import json
import re
import numpy as np
import pandas as pd
from tqdm import tqdm
from scipy.stats import skew

import json
import re
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg') # Force headless mode for servers
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm
from scipy.stats import ks_2samp

import json
import re
import numpy as np
import pandas as pd
import matplotlib
# Force headless backend to prevent "no display name" errors on servers/headless environments
matplotlib.use('Agg') 
import matplotlib.pyplot as plt
import seaborn as sns # Used for consistent styling, but basic hist is plt.hist
from tqdm import tqdm
from scipy.stats import skew

import json
import re
import numpy as np
import pandas as pd
from tqdm import tqdm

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

from sklearn.model_selection import train_test_split, cross_val_predict
from sklearn.metrics import roc_auc_score, precision_recall_curve, average_precision_score, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.tree import DecisionTreeClassifier, export_text

from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from sklearn.metrics import classification_report, accuracy_score
from sklearn.tree import DecisionTreeClassifier, export_text
from sklearn.model_selection import train_test_split
import pandas as pd
from sklearn.metrics import classification_report, accuracy_score
from sklearn.tree import DecisionTreeClassifier, export_text
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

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



import re
import numpy as np
import matplotlib
# Try to force a GUI backend to fix the "UserWarning: Matplotlib is currently using agg"
try:
    matplotlib.use('TkAgg') 
except:
    pass
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm

def plot_corpus_degree_distribution(summary_folder: str, cfg: dict):
    """
    Plots the raw degree distribution of ALL nodes across the corpus based on W.
    - Linear Scale.
    - Shows the 95th Percentile (Top 5% Hub Threshold).
    - Forces a window pop-up (GUI) to display the plot.
    """
    
    # --- Configuration & Paths ---
    experiment_type = cfg['experiments']['experiment_type']
    base_path = cfg['experiments'][experiment_type]['non_markov_P_Path']
    
    if not os.path.exists(base_path):
        print(f"CRITICAL ERROR: Base path for matrices does not exist: {base_path}")
        return

    # --- Step 1: File Discovery ---
    files = [f for f in os.listdir(summary_folder) if f.startswith("summary_run_") and f.endswith(".json")]
    
    def extract_trial_idx(fname):
        match = re.search(r"summary_run_(\d)", fname)
        return int(match.group(1)) if match else -1

    files.sort(key=extract_trial_idx)
    print(f"Found {len(files)} summaries. Loading W matrices to compute degrees...")

    all_degrees = []

    # --- Step 2: Load W and Compute Degrees ---
    with tqdm(files, desc="Reading Matrices") as pbar:
        for filename in pbar:
            trial_idx = extract_trial_idx(filename)
            if trial_idx == -1: continue

            # Resolve Path
            possible_names = [f"trial_{trial_idx:03d}", f"trial_00{trial_idx}", f"trial_{trial_idx}"]
            trial_dir = None
            for name in possible_names:
                candidate = os.path.join(base_path, name)
                if os.path.exists(candidate):
                    trial_dir = candidate
                    break
            
            if trial_dir is None: continue

            try:
                # Load W (Adjacency/Transition Matrix)
                W = np.load(os.path.join(trial_dir, "W.npy"))
                # Compute Degree (Weighted Sum of Rows)
                degrees = np.asarray(W.sum(axis=1), dtype=float).ravel()
                all_degrees.extend(degrees)
            except Exception:
                continue

    if not all_degrees:
        print("No degrees collected. Check paths.")
        return

    # --- Step 3: Calculation ---
    all_degrees = np.array(all_degrees)
    
    # Calculate the exact 95th percentile
    p95 = np.percentile(all_degrees, 95)
    mean_deg = np.mean(all_degrees)

    # --- Step 4: Plotting ---
    print(f"\nPlotting distribution for {len(all_degrees)} nodes...")
    
    # Force the backend switch just before plotting to ensure window opens
    try:
        plt.switch_backend('TkAgg')
    except ImportError:
        try:
            plt.switch_backend('MacOSX')
        except:
            print("Warning: Could not switch to GUI backend. Plot might not show.")

    plt.figure(figsize=(12, 7))
    sns.set_style("whitegrid")
    
    # Histogram + KDE
    sns.histplot(all_degrees, kde=True, color="#4c72b0", bins=50, alpha=0.6, line_kws={'linewidth': 2})
    
    # Add Threshold Lines
    plt.axvline(x=p95, color='red', linestyle='--', linewidth=2.5, 
                label=f'Top 5% Threshold (Hubs)\nDegree > {p95:.1f}')
    
    plt.axvline(x=mean_deg, color='green', linestyle=':', linewidth=2, 
                label=f'Mean Degree\n~{mean_deg:.1f}')

    # Labels
    plt.title("Aggregate Degree Distribution & Hub Threshold", fontsize=14)
    plt.xlabel("Weighted Degree (W sum)", fontsize=12)
    plt.ylabel("Count", fontsize=12)
    plt.legend(loc='upper right', frameon=True, fontsize=11)
    
    # Stats
    print("\n" + "="*40)
    print("DEGREE STATISTICS")
    print("="*40)
    print(f"Total Nodes:    {len(all_degrees)}")
    print(f"Mean Degree:    {mean_deg:.2f}")
    print(f"Median Degree:  {np.median(all_degrees):.2f}")
    print(f"Hub Threshold (Top 5%): {p95:.2f}")
    print(f"Max Degree:     {np.max(all_degrees):.2f}")

    # Show Plot
    plt.show()


from scipy.stats import pearsonr
from collections import defaultdict
from tqdm import tqdm

def analyze_k_selection_vs_hub_density(summary_folder: str, cfg: dict):
    """
    Analyzes if the selection of 'K' (Diffusion Steps) is correlated with 
    the presence of Hubs in the target missing set, broken down by Edge Size bins.
    
    ROBUST FIX: Correctly parses trial IDs (0-9) from filenames like 'summary_run_615_...'.
    """
    
    # --- Configuration & Paths ---
    experiment_type = cfg['experiments']['experiment_type']
    base_path = cfg['experiments'][experiment_type]['non_markov_P_Path']
    
    # Define Size Bins (Min inclusive, Max exclusive)
    SIZE_BINS = [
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
    binned_data = {f"{b[0]}-{b[1]}": [] for b in SIZE_BINS}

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
                    for (low, high) in SIZE_BINS:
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
    SIZE_BINS = [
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
    binned_data = {f"{b[0]}-{b[1]}": [] for b in SIZE_BINS}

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
                    for (low, high) in SIZE_BINS:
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

def analyze_structural_drivers_of_multi_k(summary_folder: str, cfg: dict):
    """
    Investigates structural differences (Context Heterogeneity) driving Multi-K vs Single-K.
    
    FILE NAMING FIX: 
    Assumes the first digit after 'summary_run_' is the Trial ID (0-9).
    Everything following that digit (underscores, size limits) is ignored for grouping.
    """
    
    # --- Configuration & Paths ---
    experiment_type = cfg['experiments']['experiment_type']
    base_path = cfg['experiments'][experiment_type]['non_markov_P_Path']
    
    # Define Size Bins (Min inclusive, Max exclusive)
    SIZE_BINS = [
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
    
    # REGEX UPDATE: capture exactly ONE digit immediately after summary_run_
    # This handles "summary_run_03..." -> 0 and "summary_run_615..." -> 6
    name_pattern = re.compile(r"summary_run_(\d)")

    print(f"Found {len(all_files)} summary files. Grouping by Trial (0-9)...")
    
    for fname in all_files:
        match = name_pattern.search(fname)
        if match:
            # We strictly take the first digit found
            t_idx = int(match.group(1))
            files_by_trial[t_idx].append(fname)
        else:
            print(f"Skipping malformed filename: {fname}")

    # Container: bin_label -> list of records
    binned_data = {f"{b[0]}-{b[1]}": [] for b in SIZE_BINS}

    # --- Step 2: Data Collection ---
    sorted_trials = sorted(files_by_trial.keys())
    
    with tqdm(sorted_trials, desc="Processing Trials") as pbar:
        for trial_idx in pbar:
            trial_files = files_by_trial[trial_idx]
            
            # A. Load Trial Matrices (Once per trial)
            # We look for folders like 'trial_006', 'trial_6', 'trial_06'
            possible_names = [f"trial_{trial_idx:03d}", f"trial_00{trial_idx}", f"trial_{trial_idx}"]
            trial_dir = None
            for name in possible_names:
                candidate = os.path.join(base_path, name)
                if os.path.exists(candidate):
                    trial_dir = candidate
                    break
            
            if trial_dir is None:
                print(f"Warning: Matrix folder for Trial {trial_idx} not found. Skipping {len(trial_files)} files.")
                continue

            try:
                W = np.load(os.path.join(trial_dir, "W.npy"))
                all_degs = np.asarray(W.sum(axis=1), dtype=float).ravel()
                node_map = np.load(os.path.join(trial_dir, "node_map.npy"), allow_pickle=True).item()
            except Exception as e:
                print(f"Error loading matrices for Trial {trial_idx}: {e}")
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
                    if 'H_Ks' not in edge: continue
                    if 'em_nodes' not in edge: continue

                    # 1. Determine Edge Size & Bin
                    edge_size = len(edge['em_nodes'])
                    
                    target_bin = None
                    for (low, high) in SIZE_BINS:
                        if low <= edge_size < high:
                            target_bin = f"{low}-{high}"
                            break
                    if not target_bin: continue

                    # 2. Strategy
                    ks = edge['H_Ks']
                    strategy = "Single-K" if len(ks) == 1 else "Multi-K"

                    # 3. Context Nodes
                    context_nodes = edge.get('preserved', [])
                    if not context_nodes: continue

                    # 4. Context Degrees
                    context_degs = []
                    for node in context_nodes:
                        tid = node_map.get(node)
                        if tid is None and str(node) in node_map:
                            tid = node_map[str(node)]
                        
                        if tid is not None:
                            context_degs.append(all_degs[tid])

                    if not context_degs: continue

                    # 5. Metrics
                    c_mean = np.mean(context_degs)
                    c_std = np.std(context_degs)
                    c_cv = (c_std / c_mean) if c_mean > 0 else 0.0

                    binned_data[target_bin].append({
                        "strategy": strategy,
                        "ctx_mean": c_mean,
                        "ctx_std": c_std,
                        "ctx_cv": c_cv
                    })

    # --- Step 3: Statistical Analysis per Bin ---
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
    SIZE_BINS = [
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
    binned_data = {f"{b[0]}-{b[1]}": [] for b in SIZE_BINS}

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
                    for (low, high) in SIZE_BINS:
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




def summarize_performances(summary_folder: str):
    """
    Parses summary files to produce a performance report comparing 
    Hyperwalk (H_f1) vs Clique Baseline (C_f1), stratified by edge size.
    """
    
    # Define Size Bins (Min inclusive, Max exclusive)
    SIZE_BINS = [
        (3, 10),
        (10, 20),
        (20, 31)
    ]
    
    # --- 1. Collect Files ---
    all_files = [f for f in os.listdir(summary_folder) if f.startswith("summary_run_") and f.endswith(".json")]
    if not all_files:
        print("No summary files found.")
        return None

    # --- 2. Data Collection ---
    binned_data = {f"{b[0]}-{b[1]}": [] for b in SIZE_BINS}
    
    print(f"Processing {len(all_files)} files for performance summary...")
    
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
            for (low, high) in SIZE_BINS:
                if low <= size < high:
                    target_bin = f"{low}-{high}"
                    break
            
            if not target_bin: continue
            
            # Collect metrics (Default to 0.0 if missing, though they should exist)
            h_f1 = edge.get('H_f1', 0.0)
            c_f1 = edge.get('C_f1', 0.0)
            
            binned_data[target_bin].append({
                'h_f1': h_f1,
                'c_f1': c_f1
            })

    # --- 3. Generate Report ---
    print("\n" + "="*80)
    print("PERFORMANCE SUMMARY: HYPERWALK vs. CLIQUE BASELINE")
    print("="*80)
    print(f"{'Size Bin':<10} | {'Count':<6} | {'Hyperwalk F1':<12} | {'Clique F1':<12} | {'Diff':<7} | {'Sig'}")
    print("-" * 80)
    
    results = []

    for bin_label, records in binned_data.items():
        if not records:
            continue
            
        df = pd.DataFrame(records)
        n = len(df)
        
        # Means
        mean_h = df['h_f1'].mean()
        mean_c = df['c_f1'].mean()
        diff = mean_h - mean_c
        
        # Statistical Test
        if n > 1:
            t_stat, p_val = ttest_ind(df['h_f1'], df['c_f1'], equal_var=False)
            sig = "**" if p_val < 0.01 else ("*" if p_val < 0.05 else "ns")
        else:
            p_val = 1.0
            sig = "na"
            
        print(f"{bin_label:<10} | {n:<6} | {mean_h:<12.4f} | {mean_c:<12.4f} | {diff:+.4f}  | {sig}")
        
        results.append({
            "bin": bin_label,
            "n": n,
            "hyperwalk_f1": mean_h,
            "clique_f1": mean_c,
            "p_value": p_val
        })

    print("-" * 80)
    print("Key: (**) p < 0.01, (*) p < 0.05, (ns) not significant")
    print("="*80)
    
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