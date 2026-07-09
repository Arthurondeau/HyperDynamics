import numpy as np
from collections import defaultdict
import random
import matplotlib.pyplot as plt
import multiprocessing as mp
from tqdm.auto import tqdm
import torch
from src.utils.utils import clear_gpu_memory
from concurrent.futures import ProcessPoolExecutor, as_completed
import warnings
from pyemma.msm import estimate_markov_model as EMM


def simulate_random_walks_hyperwalk(
    W, R, node_map, K, N, Eo=None, seed=None, *, progress=True, desc="Simulating walks"
):
    """
    Simulate the two-stage EDVW non-Markovian walk with 'sticky edge' restarts.

    Fail-fast guarantees:
      - Every vertex has ≥1 incident edge in W.
      - Every edge has ≥2 effective vertices in R.
      - On restart (or whenever we need a new edge), if no valid edge can be drawn
        or the drawn edge is invalid, we RAISE with a clear error message.
    """



    if torch.is_tensor(W):
            W = W.cpu().numpy()
    if torch.is_tensor(R):
        R = R.cpu().numpy()
        
    # Optional tqdm import with graceful fallback
    if progress:
        try:
            from tqdm.auto import tqdm as _tqdm
        except Exception:
            def _tqdm(iterable=None, **kwargs):
                return iterable if iterable is not None else None
    else:
        def _tqdm(iterable=None, **kwargs):
            return iterable if iterable is not None else None

    rng = np.random.default_rng(seed) if seed is not None else np.random.default_rng()

    V, E = W.shape[0], W.shape[1]
    assert R.shape == (E, V), "Shape mismatch: R must be (|E|, |V|), W must be (|V|, |E|)."

    # -------- Precompute incident edges for each vertex and their (locally) normalized ω --------
    incident_edges = [[] for _ in range(V)]
    p_edge_given_v = [[] for _ in range(V)]  # aligned with incident_edges[v]

    for v in range(V):
        edges_v = np.flatnonzero(W[v, :] > 0)  # edges containing v
        if edges_v.size == 0:
            raise ValueError(
                f"[W invalid] Vertex {v} has no incident edges (row sum == 0). "
                "Ensure W is constructed so every vertex participates in ≥1 edge."
            )
        incident_edges[v] = edges_v.tolist()
        weights = W[v, edges_v].astype(float)
        s = weights.sum()
        if s <= 0:
            # Shouldn't happen if weights > 0, but guard anyway
            probs = np.full(edges_v.size, 1.0 / edges_v.size)
        else:
            probs = weights / s
        p_edge_given_v[v] = probs.tolist()

    # -------- Precompute vertices per edge and their (locally) normalized γ_e --------
    vertices_in_edge = [[] for _ in range(E)]
    p_vertex_given_e = [[] for _ in range(E)]  # aligned with vertices_in_edge[e]

    for e in range(E):
        verts_e = np.flatnonzero(R[e, :] > 0)
        if verts_e.size < 2:
            raise ValueError(
                f"[R invalid] Edge {e} has < 2 incident vertices after weighting/filtering "
                f"(found {verts_e.size}). Every edge must have at least 2 vertices."
            )
        vertices_in_edge[e] = verts_e.tolist()

        gammas = R[e, verts_e].astype(float)
        s = gammas.sum()
        if s <= 0:
            # Shouldn't happen if gammas > 0, but guard anyway
            probs = np.full(verts_e.size, 1.0 / verts_e.size)
        else:
            probs = gammas / s
        p_vertex_given_e[e] = probs.tolist()

    # -------- Drawing helpers (raise if draw is impossible) --------
    def draw_edge_given_vertex(v):
        Ev = incident_edges[v]
        if not Ev:
            # Precheck should have prevented this
            raise RuntimeError(
                f"[Draw error] Vertex {v} has no incident edges at draw time. "
                "Check W construction and prechecks."
            )
        return int(rng.choice(Ev, p=p_edge_given_v[v]))

    def draw_vertex_given_edge(e):
        Ve = vertices_in_edge[e]
        if len(Ve) < 2:
            # Precheck should have prevented this
            raise RuntimeError(
                f"[Draw error] Edge {e} has < 2 vertices at draw time. "
                "Check R construction and prechecks."
            )
        return int(rng.choice(Ve, p=p_vertex_given_e[e]))

    # -------- Simulate N walks from each start vertex --------
    from collections import defaultdict
    paths_by_start = defaultdict(list)
    edge_paths_by_start = defaultdict(list)

    total_walks = V * N
    pbar = _tqdm(total=total_walks, desc=desc, unit="walk")

    for v0 in range(V):
        for _ in range(N):
            path = [v0]
            edge_path = [None]

            current_vertex = v0
            current_edge = None
            keep_edge = False  # ensures we choose an edge on the first step

            for _step in range(K):
                # (1) Choose an edge if we just restarted or we don't have one yet
                if not keep_edge or current_edge is None:
                    current_edge = draw_edge_given_vertex(current_vertex)
                    if current_edge is None:
                        # Defensive: rng.choice always returns an int; treat None as impossible
                        raise RuntimeError(
                            f"[Draw error] draw_edge_given_vertex({current_vertex}) returned None. "
                            "This indicates a logic error in the prechecks."
                        )

                    # Validate the drawn edge has ≥2 vertices (should hold by precheck)
                    if len(vertices_in_edge[current_edge]) < 2:
                        raise RuntimeError(
                            f"[Draw error] Drawn edge {current_edge} has < 2 vertices. "
                            "This should have been caught by prechecks."
                        )

                # (2) Move to a vertex inside the chosen edge
                w = draw_vertex_given_edge(current_edge)  # raises if invalid
                current_vertex = w

                # Record this step
                path.append(current_vertex)
                edge_path.append(current_edge)

                # (3) Decide whether to keep the same edge (non-Markovian “stickiness”)
                s = len(vertices_in_edge[current_edge])  # |e|
                # p_keep = (|e|-2) / |e| with s ≥ 2 by precheck: s=2 -> 0, s>2 -> (s-2)/s
                p_keep = (s - 2) / s
                #p_keep = max(0.0, min(1.0, p_keep))  # clamp for numerical safety
                p_keep = 0
                keep_edge = (rng.random() < p_keep)

                if not keep_edge:
                    # We will re-draw a new edge at the next step
                    current_edge = None

            paths_by_start[v0].append(path)
            edge_paths_by_start[v0].append(edge_path)
            if pbar is not None:
                pbar.update(1)

    if pbar is not None:
        pbar.close()

    return paths_by_start, edge_paths_by_start



def simulate_random_walks_hyperwalk_NL_fast(W, R, V, K, N, seed=None):
    """
    Highly optimized worker for STRICTLY NON-LAZY hypergraph random walks.
    - Tracks distributions directly in-place (no lists).
    - Uses Cumulative Probabilities and Binary Search for 10x faster sampling.
    - Uses Rejection Sampling to enforce the non-lazy constraint with zero dynamic allocations.
    """
    if torch.is_tensor(W):
        W = W.cpu().numpy()
    if torch.is_tensor(R):
        R = R.cpu().numpy()
        
    rng = np.random.default_rng(seed)
    E = W.shape[1]

    # Pre-allocate counting matrix
    P_counts = np.zeros((K, V, V), dtype=np.uint32)

    # -------- FAST PRECOMPUTE: Cumulative Probabilities --------
    incident_edges = [[] for _ in range(V)]
    p_edge_given_v_cumsum = [[] for _ in range(V)]

    for v in range(V):
        edges_v = np.flatnonzero(W[v, :] > 0)
        incident_edges[v] = edges_v
        
        weights = W[v, edges_v].astype(float)
        s = weights.sum()
        probs = weights / s if s > 0 else np.full(edges_v.size, 1.0 / edges_v.size)
        
        # Store cumsum for fast np.searchsorted
        p_edge_given_v_cumsum[v] = np.cumsum(probs)

    vertices_in_edge = [[] for _ in range(E)]
    p_vertex_given_e_cumsum = [[] for _ in range(E)]
    edge_sizes = np.zeros(E, dtype=np.float64) 

    for e in range(E):
        verts_e = np.flatnonzero(R[e, :] > 0)
        
        # FAIL-FAST: Non-lazy walks will infinite loop if an edge has < 2 vertices.
        if verts_e.size < 2:
            raise ValueError(
                f"[R invalid] Edge {e} has < 2 valid vertices. "
                "Non-lazy walks mathematically require >= 2 vertices per edge."
            )
            
        vertices_in_edge[e] = verts_e
        edge_sizes[e] = len(verts_e)

        gammas = R[e, verts_e].astype(float)
        s = gammas.sum()
        probs = gammas / s if s > 0 else np.full(verts_e.size, 1.0 / verts_e.size)
        
        p_vertex_given_e_cumsum[e] = np.cumsum(probs)

    # -------- FAST SIMULATION LOOP --------
    for v0 in range(V):
        for _ in range(N):
            current_vertex = v0
            current_edge = None
            keep_edge = False

            for step in range(K):
                # 1. Edge Draw
                if not keep_edge or current_edge is None:
                    Ev = incident_edges[current_vertex]
                    cum_probs = p_edge_given_v_cumsum[current_vertex]
                    
                    # O(log d) fast draw replacing rng.choice
                    idx = np.searchsorted(cum_probs, rng.random())
                    idx = min(idx, len(Ev) - 1) 
                    current_edge = Ev[idx]

                # 2. STRICTLY NON-LAZY Vertex Draw (Rejection Sampling)
                Ve = vertices_in_edge[current_edge]
                cum_probs_v = p_vertex_given_e_cumsum[current_edge]
                
                while True:
                    idx_v = np.searchsorted(cum_probs_v, rng.random())
                    idx_v = min(idx_v, len(Ve) - 1)
                    next_vertex = Ve[idx_v]
                    
                    # Reject if it's the current vertex. Accept and break otherwise.
                    if next_vertex != current_vertex:
                        current_vertex = next_vertex
                        break

                # 3. Aggregation (Directly increment matrix)
                P_counts[step, v0, current_vertex] += 1

                # 4. Sticky Logic (Non-Markovian)
                s_size = edge_sizes[current_edge]
                p_keep = (s_size - 2.0) / s_size if s_size > 2.0 else 0.0
                keep_edge = (rng.random() < p_keep)

    return P_counts

def simulate_random_walks_hyperwalk_NL(
    W, R, node_map, K, N, Eo=None, seed=None, *, progress=True, desc="Simulating non-lazy walks"
):
    """
    Simulate the two-stage EDVW non-Markovian walk with 'sticky edge' restarts.
    STRICTLY NON-LAZY: The walker is forbidden from transitioning to the node it is 
    currently standing on within the same hyperedge.

    Fail-fast guarantees:
      - Every vertex has >=1 incident edge in W.
      - Every edge has >=2 effective vertices in R.
      - On restart (or whenever we need a new edge), if no valid edge can be drawn
        or the drawn edge is invalid, we RAISE with a clear error message.
    """


    if torch.is_tensor(W):
        W = W.cpu().numpy()
    if torch.is_tensor(R):
        R = R.cpu().numpy()

    # Optional tqdm import with graceful fallback
    if progress:
        try:
            from tqdm.auto import tqdm as _tqdm
        except Exception:
            def _tqdm(iterable=None, **kwargs):
                return iterable if iterable is not None else None
    else:
        def _tqdm(iterable=None, **kwargs):
            return iterable if iterable is not None else None

    rng = np.random.default_rng(seed) if seed is not None else np.random.default_rng()

    V, E = W.shape[0], W.shape[1]
    assert R.shape == (E, V), "Shape mismatch: R must be (|E|, |V|), W must be (|V|, |E|)."

    # -------- Precompute incident edges for each vertex and their (locally) normalized ω --------
    incident_edges = [[] for _ in range(V)]
    p_edge_given_v = [[] for _ in range(V)]  # aligned with incident_edges[v]

    for v in range(V):
        edges_v = np.flatnonzero(W[v, :] > 0)  # edges containing v
        if edges_v.size == 0:
            raise ValueError(
                f"[W invalid] Vertex {v} has no incident edges (row sum == 0). "
                "Ensure W is constructed so every vertex participates in >=1 edge."
            )
        incident_edges[v] = edges_v.tolist()
        weights = W[v, edges_v].astype(float)
        s = weights.sum()
        if s <= 0:
            # Shouldn't happen if weights > 0, but guard anyway
            probs = np.full(edges_v.size, 1.0 / edges_v.size)
        else:
            probs = weights / s
        p_edge_given_v[v] = probs.tolist()

    # -------- Precompute vertices per edge and their (locally) normalized γ_e --------
    vertices_in_edge = [[] for _ in range(E)]
    p_vertex_given_e = [[] for _ in range(E)]  # aligned with vertices_in_edge[e]

    for e in range(E):
        verts_e = np.flatnonzero(R[e, :] > 0)
        if verts_e.size < 2:
            raise ValueError(
                f"[R invalid] Edge {e} has < 2 incident vertices after weighting/filtering "
                f"(found {verts_e.size}). Every edge must have at least 2 vertices."
            )
        vertices_in_edge[e] = verts_e.tolist()

        gammas = R[e, verts_e].astype(float)
        s = gammas.sum()
        if s <= 0:
            # Shouldn't happen if gammas > 0, but guard anyway
            probs = np.full(verts_e.size, 1.0 / verts_e.size)
        else:
            probs = gammas / s
        p_vertex_given_e[e] = probs.tolist()

    # -------- Drawing helpers (raise if draw is impossible) --------
    def draw_edge_given_vertex(v):
        Ev = incident_edges[v]
        if not Ev:
            raise RuntimeError(
                f"[Draw error] Vertex {v} has no incident edges at draw time. "
                "Check W construction and prechecks."
            )
        return int(rng.choice(Ev, p=p_edge_given_v[v]))

    # ---> NEW: STRICTLY NON-LAZY DRAWING <---
    def draw_vertex_given_edge_non_lazy(e, current_v):
        Ve = vertices_in_edge[e]
        base_probs = p_vertex_given_e[e]
        
        valid_targets = []
        valid_probs = []
        
        # Dynamically mask out the current vertex to prevent self-loops
        for i, v in enumerate(Ve):
            if v != current_v:
                valid_targets.append(v)
                valid_probs.append(base_probs[i])
                
        s = sum(valid_probs)
        if s <= 0:
            # Failsafe: if all remaining nodes have 0 weight, distribute uniformly
            if not valid_targets:
                # Extreme fallback: should never trigger given the >=2 vertices precheck
                return current_v 
            n_valid = len(valid_targets)
            valid_probs = [1.0 / n_valid] * n_valid
        else:
            # Renormalize the probabilities over the remaining valid targets
            valid_probs = [p / s for p in valid_probs]
            
        return int(rng.choice(valid_targets, p=valid_probs))

    # -------- Simulate N walks from each start vertex --------
    from collections import defaultdict
    paths_by_start = defaultdict(list)
    edge_paths_by_start = defaultdict(list)

    total_walks = V * N
    pbar = _tqdm(total=total_walks, desc=desc, unit="walk")

    for v0 in range(V):
        for _ in range(N):
            path = [v0]
            edge_path = [None]

            current_vertex = v0
            current_edge = None
            keep_edge = False  # ensures we choose an edge on the first step

            for _step in range(K):
                # (1) Choose an edge if we just restarted or we don't have one yet
                if not keep_edge or current_edge is None:
                    current_edge = draw_edge_given_vertex(current_vertex)
                    if current_edge is None:
                        raise RuntimeError(
                            f"[Draw error] draw_edge_given_vertex({current_vertex}) returned None. "
                            "This indicates a logic error in the prechecks."
                        )

                    if len(vertices_in_edge[current_edge]) < 2:
                        raise RuntimeError(
                            f"[Draw error] Drawn edge {current_edge} has < 2 vertices. "
                            "This should have been caught by prechecks."
                        )

                # (2) Move to a vertex inside the chosen edge (NON-LAZY)
                w = draw_vertex_given_edge_non_lazy(current_edge, current_vertex)
                current_vertex = w

                # Record this step
                path.append(current_vertex)
                edge_path.append(current_edge)

                # (3) Decide whether to keep the same edge (non-Markovian “stickiness”)
                s_size = len(vertices_in_edge[current_edge])  # |e|
                p_keep = (s_size - 2) / s_size
                p_keep = max(0.0, min(1.0, p_keep))  # clamp for numerical safety
                keep_edge = (rng.random() < p_keep)

                if not keep_edge:
                    # We will re-draw a new edge at the next step
                    current_edge = None

            paths_by_start[v0].append(path)
            edge_paths_by_start[v0].append(edge_path)
            
            if pbar is not None:
                pbar.update(1)

    if pbar is not None:
        pbar.close()

    return paths_by_start, edge_paths_by_start

def simulate_random_walks_EDVW_hypergraph(
    W, R, node_map, K, N, Eo=None, seed=None, *, progress=True, desc="Simulating walks"
):
    """
    Simulate the specified two-stage hypergraph random walk with 'sticky edge' restarts.

    Progress
    --------
    - If `progress=True`, shows a tqdm progress bar over total walks (|V| * N).
    - Falls back silently (no bar) if tqdm is not available.
    """

    if torch.is_tensor(W):
        W = W.cpu().numpy()
    if torch.is_tensor(R):
        R = R.cpu().numpy()

    # Optional tqdm import with graceful fallback
    if progress:
        try:
            from tqdm.auto import tqdm as _tqdm
        except Exception:
            def _tqdm(iterable=None, **kwargs):
                return iterable if iterable is not None else None
    else:
        def _tqdm(iterable=None, **kwargs):
            return iterable if iterable is not None else None
    if seed is not None:
        rng = np.random.default_rng(seed)
    else:
        rng = np.random.default_rng()


    V, E = W.shape[0], W.shape[1]
    assert R.shape == (E, V), "Shape mismatch: R must be (|E|, |V|), W must be (|V|, |E|)."

    # -------- Precompute incident edges for each vertex and their (locally) normalized ω --------
    incident_edges = [[] for _ in range(V)]
    p_edge_given_v = [[] for _ in range(V)]  # aligned with incident_edges[v]

    for v in range(V):
        edges_v = np.flatnonzero(W[v, :] > 0)  # edges containing v
        incident_edges[v] = edges_v.tolist()
        if edges_v.size == 0:
            p_edge_given_v[v] = []  # handled during simulation (absorbing behavior)
            continue
        weights = W[v, edges_v].astype(float)
        s = weights.sum()
        if s <= 0:
            probs = np.full(edges_v.size, 1.0 / edges_v.size)
        else:
            probs = weights / s
        p_edge_given_v[v] = probs.tolist()

    # -------- Precompute vertices per edge and their (locally) normalized γ_e --------
    vertices_in_edge = [[] for _ in range(E)]
    p_vertex_given_e = [[] for _ in range(E)]  # aligned with vertices_in_edge[e]

    for e in range(E):
        verts_e = np.flatnonzero(R[e, :] > 0)
        vertices_in_edge[e] = verts_e.tolist()
        if verts_e.size == 0:
            p_vertex_given_e[e] = []
            continue
        gammas = R[e, verts_e].astype(float)
        s = gammas.sum()
        if s <= 0:
            probs = np.full(verts_e.size, 1.0 / verts_e.size)
        else:
            probs = gammas / s
        p_vertex_given_e[e] = probs.tolist()

    # -------- Simulation helpers --------
    def draw_edge_given_vertex(v):
        Ev = incident_edges[v]
        if not Ev:
            return None
        return rng.choice(Ev, p=p_edge_given_v[v])

    def draw_vertex_given_edge(e):
        Ve = vertices_in_edge[e]
        if not Ve:
            return None
        return rng.choice(Ve, p=p_vertex_given_e[e])

    # -------- Simulate N walks from each start vertex --------
    paths_by_start = defaultdict(list)
    edge_paths_by_start = defaultdict(list)
    total_walks = V * N
    pbar = _tqdm(total=total_walks, desc=desc, unit="walk")

    for v0 in range(V):
        for _ in range(N):
            path = [v0]
            current_vertex = v0
            edge_path = [None]  # edge path starts with None (no edge)
            keep_edge = False  # next step will pick an edge (step 1)
            current_edge = None

            for _step in range(K):
                if not keep_edge or current_edge is None:
                    current_edge = draw_edge_given_vertex(current_vertex)
                if current_edge is None or not vertices_in_edge[current_edge]: # sanity check if problem with edge node stays at current vertex
                    w = current_vertex
                else:
                    w = draw_vertex_given_edge(current_edge)
                    if w is None: # sanity check if no vertex, stay at current vertex
                        w = current_vertex

                current_vertex = int(w)
                path.append(current_vertex)
                edge_path.append(current_edge)


                s_size = len(vertices_in_edge[current_edge])  # |e|
                p_keep = (s_size - 2) / s_size
                p_keep = max(0.0, min(1.0, p_keep))  # clamp for numerical safety
                keep_edge = (rng.random() < p_keep) 
                if not keep_edge:
                    current_edge = None
                
            paths_by_start[v0].append(path)
            edge_paths_by_start[v0].append(edge_path)
            if pbar is not None:
                pbar.update(1)

    if pbar is not None:
        pbar.close()

    return paths_by_start, edge_paths_by_start

def two_section_components(W, R):
    # |V| x |E| co-membership via W>0 or R>0 (either definition is fine if consistent)
    V, E = W.shape
    # adjacency: i~j if ∃e with both (i,e) and (j,e)
    A = (W > 0).astype(int)  # V x E
    B = (A @ A.T)            # V x V, counts of shared edges
    np.fill_diagonal(B, 0)
    G = (B > 0)
    # label components
    comp = -np.ones(V, dtype=int)
    cid = 0
    for v in range(V):
        if comp[v] != -1: continue
        stack = [v]; comp[v] = cid
        while stack:
            u = stack.pop()
            for w in np.flatnonzero(G[u]):
                if comp[w] == -1:
                    comp[w] = cid
                    stack.append(w)
        cid += 1
    return comp, cid  # component id per vertex, number of components

def simulate_random_walks_markov(
    P: np.ndarray,
    K: int,
    N: int,
    *,
    seed: None ,
    progress: bool = True,
    desc: str = "Simulating V→V walks",
):
    """
    Simulate N random walks of length K (K transitions, K+1 vertices) from *every* start vertex,
    on a Markov chain with transition matrix P.

    Parameters
    ----------
    P : (V, V) ndarray
        Row-stochastic transition matrix (P[i, j] = Pr[i -> j]).
        If a row has sum 0, it will be turned into an absorbing self-loop.
    K : int
        Number of steps (transitions) per walk.
    N : int
        Number of walks to start from each vertex.
    seed : int | None
        RNG seed.
    progress : bool
        If True, shows a tqdm progress bar over total walks.
    desc : str
        Progress bar description.

    Returns
    -------
    paths_by_start : dict[int, list[list[int]]]
        For each start vertex v0, a list of N paths; each path has length K+1 (including the start).
    """
    if P.ndim != 2 or P.shape[0] != P.shape[1]:
        raise ValueError("P must be a square (V, V) array.")
    V = P.shape[0]

    # Optional tqdm import with graceful fallback
    if progress:
        try:
            from tqdm.auto import tqdm as _tqdm
        except Exception:
            def _tqdm(iterable=None, **kwargs):
                return iterable if iterable is not None else None
    else:
        def _tqdm(iterable=None, **kwargs):
            return iterable if iterable is not None else None

    # Make a working copy as float
    P = np.asarray(P, dtype=float)

    # Fix numerical issues / dangling rows: if a row sums to 0 → make it an absorbing state
    row_sums = P.sum(axis=1, keepdims=True)
    dangling = (row_sums.squeeze() == 0.0)
    if np.any(dangling):
        P[dangling, :] = 0.0
        P[dangling, np.where(dangling)[0]] = 1.0
        row_sums = P.sum(axis=1, keepdims=True)

    # Normalize rows to be stochastic (tolerant to small drift)
    P = np.divide(P, row_sums, out=np.zeros_like(P), where=row_sums != 0)

    # Precompute per-row categorical distributions (indices & probs) for faster sampling
    neighbors = []
    probs = []
    for i in range(V):
        nz = np.flatnonzero(P[i] > 0)
        neighbors.append(nz if nz.size else np.array([i]))  # safety
        if nz.size:
            probs.append(P[i, nz] / P[i, nz].sum())
        else:
            probs.append(np.array([1.0]))

    rng = np.random.default_rng(seed)

    paths_by_start = defaultdict(list)
    total_walks = V * N
    pbar = _tqdm(total=total_walks, desc=desc, unit="walk")

    for v0 in range(V):
        for _ in range(N):
            path = [v0]
            v = v0
            for _step in range(K):
                nxt = rng.choice(neighbors[v], p=probs[v])
                v = int(nxt)
                path.append(v)
            paths_by_start[v0].append(path)
            if pbar is not None:
                pbar.update(1)

    if pbar is not None:
        pbar.close()

    return paths_by_start


def step_distributions_from_paths(paths_by_start, V, K):
    """
    Build empirical t-step transition probabilities for all t=1..K from saved paths.

    Parameters
    ----------
    paths_by_start : dict[int -> list[list[int]]]
        Output from the simulator. For each start i, a list of N_i paths,
        each path is length K+1: [i, v1, ..., vK].
    V : int
        Number of vertices (|V|).
    K : int
        Number of steps in each path.

    Returns
    -------
    P_steps : np.ndarray, shape (K, V, V)
        P_steps[t, i, j] = empirical Pr(v_t = j | v_0 = i).
        Row-stochastic for each (t, i). Note: P_steps[0] is the identity.
        If you only want 1..K, just slice P_steps[1:].
    """
    P_steps = np.zeros((K + 1, V, V), dtype=float)
    # t = 0: identity by definition (at step 0 you're at the start)
    P_steps[0, :, :] = np.eye(V, dtype=float)

    for i in range(V):
        paths_i = paths_by_start.get(i, [])
        if not paths_i:
            continue
        # shape: (N_i, K+1)
        arr = np.asarray(paths_i, dtype=int)
        N_i = arr.shape[0]
        for t in range(1, K + 1):
            # endpoints at step t for start i
            col = arr[:, t]
            if (col < 0).any() or (col >= V).any():
                raise ValueError("Node indices in paths must be in [0, V-1].")
            counts = np.bincount(col, minlength=V)
            P_steps[t, i, :] = counts / float(N_i)


    P_out = P_steps[1:]
    ok, info = check_row_stochastic_3d(P_out, tol=1e-10, allow_zero_rows=False)
    if not ok:
        raise ValueError(f"P_steps not row-stochastic: {info}")

    return P_out

import numpy as np
from typing import Optional

def score_steps_matrixes_NMC_RW_propflow(
    S_steps: np.ndarray,
    method: str,
    K_range: Optional[int] = None,
    beta: Optional[float] = None,   # optional; only used for method='geo'
) -> np.ndarray:
    """
    If S_steps[k-1] = P^k (classic RW powers), build a (K_range, n, n) tensor:

      method:
        - 'no_sum'  : S_K = P^K                 (exact-length K)
        - 'avg'     : S_K = (1/K) * Σ_{t=1..K} P^t
        - 'cumsum'  : S_K = Σ_{t=1..K} P^t      (≤K without damping)
        - 'geo'     : S_K = Σ_{t=1..K} β^t P^t  (≤K with geometric damping, 0<β<1)

    Note: None of these reproduce PropFlow's *restricted* expansion exactly.
    """
    if S_steps.ndim != 3:
        raise ValueError("S_steps must have shape (K, n, n).")
    K_total, n1, n2 = S_steps.shape
    if n1 != n2:
        raise ValueError("S_steps must be (K, n, n).")

    if K_range is None:
        K_range = K_total
    elif not (1 <= K_range <= K_total):
        raise ValueError(f"K_range must be in [1, {K_total}]")

    if method not in {"no_sum", "avg", "cumsum", "geo"}:
        raise ValueError("method must be one of {'no_sum','avg','cumsum','geo'}.")

    if method == "geo":
        if beta is None or not (0 < beta < 1):
            raise ValueError("For method='geo', provide 0<beta<1.")

    S_k = np.zeros((K_range, n1, n2), dtype=float)

    if method == "no_sum":
        for K in range(1, K_range + 1):
            S_k[K - 1] = S_steps[K - 1]
    elif method == "avg":
        csum = np.cumsum(S_steps[:K_range], axis=0, dtype=float)
        for K in range(1, K_range + 1):
            S_k[K - 1] = csum[K - 1] / K
    elif method == "cumsum":
        csum = np.cumsum(S_steps[:K_range], axis=0, dtype=float)
        S_k[:] = csum
    else:  # method == "geo"
        # incremental geometric sum: S_K = Σ_{t=1..K} β^t P^t
        acc = np.zeros((n1, n2), dtype=float)
        for K in range(1, K_range + 1):
            acc += (beta ** K) * S_steps[K - 1]
            S_k[K - 1] = acc

    return S_k

def score_steps_matrixes_NMC_RW(
    P_steps: np.ndarray,
    method : str,
    K_range: int,
) -> np.ndarray:
    """
    Compute score matrix

    Parameters
    ----------
    P_steps : array, shape (K, n, n)
        P_steps[k-1, i, j] = Pr{ X_{t+k} = j | X_t = i }.
    

    Returns
    -------
    scores : np.ndarray, shape (len(hyperedges),)
        One score per hyperedge.
    """

    if K_range is None:
        K_range = P_steps.shape[0]  # maximal number of steps (K in P_steps)
    V = P_steps.shape[1]
    S_k = np.zeros((K_range,V,V), dtype=float)

    for K in range(1, K_range + 1):
        if np.any(np.isnan(P_steps[K - 1, :, :])):
            raise ValueError(f"NaN values found in P_steps at step {K}. Ensure the random walk simulation is valid.")
        # Compute the score matrix S
        if method == 'sum':
            S_k[K-1,:,:] = (np.sum(P_steps[0:K, :, :], axis=0))/K  # sum over t=1..K
        elif method == 'no_sum':
            S_k[K-1,:,:] = P_steps[K-1, :, :]  # no sum over t=1..K
    return S_k



def plot_zero_evolution(tensor):
    """
    Plot the number of zeros in a (K+1, V, V) tensor over K steps.
    """
    # Count zeros per step along the two V dimensions
    zero_counts = np.sum(tensor == 0, axis=(1, 2))

    steps = np.arange(tensor.shape[0])  # 0 to K
    plt.figure(figsize=(8, 5))
    plt.plot(steps, zero_counts, marker='o')
    plt.xlabel('Step k')
    plt.ylabel('Number of zeros')
    plt.title('Evolution of Zero Counts over Steps')
    plt.grid(True)
    plt.show()





import numpy as np
import multiprocessing as mp
from tqdm.auto import tqdm

# ------- helpers (unchanged) -------
def _build_weighted_cdfs_from_rows(M):
    rows, _ = M.shape
    idxs, cdfs = [], []
    for r in range(rows):
        pos = np.flatnonzero(M[r, :] > 0)
        if pos.size == 0:
            idxs.append(np.empty(0, dtype=np.int32))
            cdfs.append(np.empty(0, dtype=np.float64))
            continue
        w = M[r, pos].astype(np.float64)
        s = w.sum()
        probs = (np.ones_like(w)/w.size) if s <= 0 else (w / s)
        cdf = np.cumsum(probs)
        cdf[-1] = 1.0
        idxs.append(pos.astype(np.int32))
        cdfs.append(cdf)
    return idxs, cdfs

def _draw_from_cdf(rng, idx_row, cdf_row):
    u = rng.random()
    j = np.searchsorted(cdf_row, u, side="left")
    if j >= cdf_row.size:
        j = cdf_row.size - 1
    return int(idx_row[j])

# ------- worker now allocates (K, B, V) uint32 -------
def _worker_sim_counts_slice_no_start(W, R, K, N_per_start, v0_range, seed, progress_q, report_every_walks=64):
    rng = np.random.default_rng(seed)
    V, E = W.shape[0], W.shape[1]
    assert R.shape == (E, V)
    v_start, v_end = v0_range
    B = v_end - v_start

    v2e_idxs, v2e_cdfs = _build_weighted_cdfs_from_rows(W)
    e2v_idxs, e2v_cdfs = _build_weighted_cdfs_from_rows(R)

    edge_sizes = np.array([e2v_idxs[e].size for e in range(E)], dtype=np.int32)
    p_keep = np.where(edge_sizes > 0, (edge_sizes - 2) / edge_sizes, 0.0)
    p_keep = np.clip(p_keep, 0.0, 1.0).astype(np.float64)

    # << ONLY my slice >>
    counts_slice = np.zeros((K, B, V), dtype=np.uint32)

    steps_since_report = 0
    for local_v, v0 in enumerate(range(v_start, v_end)):
        for _ in range(N_per_start):
            current_vertex = v0
            current_edge = None
            keep_edge = False

            for t_idx in range(K):  # t = 1..K
                # choose/keep edge
                if (not keep_edge) or (current_edge is None):
                    idxs = v2e_idxs[current_vertex]
                    if idxs.size:
                        current_edge = _draw_from_cdf(rng, idxs, v2e_cdfs[current_vertex])

                # move
                if (current_edge is None) or (e2v_idxs[current_edge].size == 0):
                    w = current_vertex
                else:
                    w = _draw_from_cdf(rng, e2v_idxs[current_edge], e2v_cdfs[current_edge])

                current_vertex = w
                counts_slice[t_idx, local_v, current_vertex] += 1

                # sticky
                if current_edge is None:
                    keep_edge = False
                else:
                    keep_edge = (rng.random() < p_keep[current_edge])
                    if not keep_edge:
                        current_edge = None

            steps_since_report += K
            if steps_since_report >= report_every_walks * K:
                try:
                    progress_q.put(steps_since_report, block=False)
                except Exception:
                    pass
                steps_since_report = 0

    if steps_since_report:
        try:
            progress_q.put(steps_since_report, block=False)
        except Exception:
            pass
    # sentinel
    try:
        progress_q.put(None, block=False)
    except Exception:
        pass

    return (v_start, v_end), counts_slice

def _worker_entrypoint(W, R, K, N_per_start, v0_range, seed, progress_q, report_every_walks, send_conn):
    try:
        meta, block = _worker_sim_counts_slice_no_start(
            W, R, K, N_per_start, v0_range, seed, progress_q, report_every_walks
        )
        send_conn.send((meta, block))
    finally:
        send_conn.close()

def aggregate_P_steps_no_start_with_progress(
    W, R, K, N_walks, max_workers=None, base_seed=12345, report_every_walks=64
):
    V = W.shape[0]
    if max_workers is None:
        max_workers = max(1, mp.cpu_count() or 1)

    # split vertices into at most max_workers chunks
    workers = min(max_workers, V)
    chunk_sizes = [V // workers] * workers
    for i in range(V % workers):
        chunk_sizes[i] += 1
    v_ranges, s = [], 0
    for c in chunk_sizes:
        if c > 0:
            v_ranges.append((s, s + c))
            s += c

    ctx = mp.get_context("spawn")
    progress_q = ctx.Queue(maxsize=len(v_ranges) * 4)

    procs, recvs = [], []
    for i, (a, b) in enumerate(v_ranges):
        seed = None if base_seed is None else base_seed + 9973 * i
        recv, send = ctx.Pipe(duplex=False)
        p = ctx.Process(
            target=_worker_entrypoint,
            args=(W, R, K, N_walks, (a, b), seed, progress_q, report_every_walks, send),
        )
        p.daemon = True
        p.start()
        procs.append(p)
        recvs.append(recv)

    # progress loop
    total_steps = V * N_walks * K
    finished = 0
    with tqdm(total=total_steps, unit="step", smoothing=0.1) as pbar:
        while finished < len(v_ranges):
            try:
                msg = progress_q.get(timeout=1.0)
            except Exception:
                # also check dead workers to avoid hanging on crash
                for p in procs:
                    if not p.is_alive() and p.exitcode not in (0, None):
                        # a worker crashed: break out to collect what we can
                        finished = len(v_ranges)
                        break
                continue
            if msg is None:
                finished += 1
            else:
                pbar.update(msg)

    # assemble counts
    total_counts = np.zeros((K, V, V), dtype=np.uint64)  # safe accumulator
    for recv in recvs:
        try:
            (a, b), block = recv.recv()  # block is (K, B, V) uint32
            total_counts[:, a:b, :] += block.astype(np.uint64, copy=False)
        except EOFError:
            # worker crashed; skip
            pass

    for p in procs:
        p.join()

    # normalize to probabilities
    P_steps = total_counts.astype(np.float64)
    row_sums = P_steps.sum(axis=2, keepdims=True)
    row_sums[row_sums == 0] = 1.0
    P_steps /= row_sums
    return P_steps




import numpy as np

def check_row_stochastic_3d(P, tol=1e-12, allow_zero_rows=True, clip_tiny_negatives=True):
    """
    Check that a 3D stack of matrices P (T, V, V) is row-stochastic per slice.

    Returns:
        ok (bool), info (dict)
        info = {
          "zero_row_count": int,
          "negative_count": int,
          "bad_sum_rows": {t: [row_idx, ...], ...},
          "max_sum_deviation": float,
          "shape": tuple,
        }
    """
    T, V, _ = P.shape
    bad_sum_rows = {}
    zero_rows = 0
    negative_count = 0
    max_dev = 0.0

    # Optionally clip tiny numerical negatives
    if clip_tiny_negatives:
        P[P < 0.0] = np.where(P[P < 0.0] > -tol, 0.0, P[P < 0.0])
    negative_count = int((P < -tol).sum())

    for t in range(T):
        M = P[t]
        row_sums = M.sum(axis=1)
        # rows we enforce (skip true zero-rows if allowed)
        if allow_zero_rows:
            mask = row_sums > tol
            zero_rows += int((~mask).sum())
        else:
            mask = np.ones(V, dtype=bool)

        dev = np.abs(row_sums[mask] - 1.0)
        if dev.size:
            max_dev = max(max_dev, float(dev.max()))
        bad_idx = np.where(dev > tol)[0]
        if bad_idx.size:
            # Map back to original row indices
            enforced_rows = np.flatnonzero(mask)
            bad_sum_rows[t] = enforced_rows[bad_idx].tolist()

    ok = (len(bad_sum_rows) == 0) and (negative_count == 0 or clip_tiny_negatives) and (allow_zero_rows or zero_rows == 0)
    info = {
        "zero_row_count": zero_rows,
        "negative_count": negative_count,
        "bad_sum_rows": bad_sum_rows,
        "max_sum_deviation": max_dev,
        "shape": P.shape,
    }
    return ok, info


import numpy as np
from itertools import combinations
from scipy import sparse as sp
from itertools import combinations
from tqdm import tqdm  # <-- IMPORT TQDM

def fast_clique_expansion_sparse(W_raw, R_raw):
    W_sparse = sp.csc_matrix(W_raw)
    V, E = W_sparse.shape
    
    new_W_row, new_W_col, new_W_data = [], [], []
    new_R_row, new_R_col, new_R_data = [], [], []
    
    new_edge_idx = 0
    
    # WRAP RANGE(E) WITH TQDM
    for e in tqdm(range(E), desc="Shattering Hyperedges into Cliques"):
        nodes_in_e = W_sparse.indices[W_sparse.indptr[e]:W_sparse.indptr[e+1]]
        
        if len(nodes_in_e) < 2:
            continue
        elif len(nodes_in_e) == 2:
            pairs = [tuple(nodes_in_e)]
        else:
            pairs = combinations(nodes_in_e, 2)
            
        for u, v in pairs:
            new_W_row.extend([u, v])
            new_W_col.extend([new_edge_idx, new_edge_idx])
            new_W_data.extend([W_raw[u, e], W_raw[v, e]]) 
            
            new_R_row.extend([new_edge_idx, new_edge_idx])
            new_R_col.extend([u, v])
            new_R_data.extend([R_raw[e, u], R_raw[e, v]])
            
            new_edge_idx += 1
            
    print("\nCompiling sparse matrices...")
    W_clique_sparse = sp.csr_matrix((new_W_data, (new_W_row, new_W_col)), shape=(V, new_edge_idx))
    R_clique_sparse = sp.csr_matrix((new_R_data, (new_R_row, new_R_col)), shape=(new_edge_idx, V))
    
    print(f"Original Hyperedges: {E} | Explicit Dyadic Pipes: {new_edge_idx}")
    
    return W_clique_sparse, R_clique_sparse

def convert_to_clique_expansion_matrices(W_raw, R_raw):
    """
    Explicitly destroys multi-body interactions by decomposing every hyperedge 
    of size > 2 into a set of independent pairwise links (hyperedges of size 2).
    
    Returns new W and R matrices that map strictly to a dyadic topology, 
    ready to be fed into the exact same broadcast algorithm.
    """
    V, E = W_raw.shape
    
    new_W_cols = []
    new_R_rows = []
    
    for e in range(E):
        # Find all nodes participating in this hyperedge
        # (Assuming non-zero weight indicates membership)
        nodes_in_e = np.where(W_raw[:, e] > 0)[0]
        
        # Ignore isolated nodes (size < 2 cannot transmit)
        if len(nodes_in_e) < 2:
            continue
            
        # If it's already a pair, keep it exactly as is
        elif len(nodes_in_e) == 2:
            u, v = nodes_in_e
            
            col_W = np.zeros(V)
            col_W[u] = W_raw[u, e]
            col_W[v] = W_raw[v, e]
            new_W_cols.append(col_W)
            
            row_R = np.zeros(V)
            row_R[u] = R_raw[e, u]
            row_R[v] = R_raw[e, v]
            new_R_rows.append(row_R)
            
        # THE DESTRUCTION OF HIGHER-ORDER PHYSICS:
        # If size > 2, rip it apart into independent pairwise dyads
        else:
            for u, v in combinations(nodes_in_e, 2):
                col_W = np.zeros(V)
                # Assign the original structural weight to the dyad
                col_W[u] = W_raw[u, e]
                col_W[v] = W_raw[v, e]
                new_W_cols.append(col_W)
                
                row_R = np.zeros(V)
                row_R[u] = R_raw[e, u]
                row_R[v] = R_raw[e, v]
                new_R_rows.append(row_R)
                
    # Stack into the new, expanded incidence matrices
    W_clique = np.column_stack(new_W_cols) if new_W_cols else np.zeros((V, 0))
    R_clique = np.vstack(new_R_rows) if new_R_rows else np.zeros((0, V))
    
    print(f"Original Hyperedges: {E} | New Pairwise Edges: {W_clique.shape[1]}")
    
    return W_clique, R_clique


def simulate_nonlinear_simultaneous_broadcast(W_raw, R_raw, K, alpha=2.0):
    V, E = W_raw.shape
    
    # (Normalization steps remain exactly the same...)
    W_sums = np.array(W_raw.sum(axis=1)).flatten()
    W_sums[W_sums == 0] = 1.0 
    W_norm = sp.diags(1.0 / W_sums) @ W_raw 
    
    R_sums = np.array(R_raw.sum(axis=1)).flatten()
    R_sums[R_sums == 0] = 1.0
    R_norm = sp.diags(1.0 / R_sums) @ R_raw

    X = np.eye(V, dtype=float)
    P_steps = np.zeros((K, V, V), dtype=float)

    # WRAP RANGE(K) WITH TQDM
    for step in tqdm(range(K), desc=f"Broadcasting (alpha={alpha})"):
        Y = X @ W_norm
        Y_nonlinear = np.power(Y, alpha)
        X_next = Y_nonlinear @ R_norm
        
        X_sums = X_next.sum(axis=1, keepdims=True)
        X_sums[X_sums == 0] = 1.0
        X = X_next / X_sums
        
        P_steps[step, :, :] = X

    return P_steps

import torch
import numpy as np
from tqdm import tqdm
import numpy as np
from tqdm import tqdm
import scipy.sparse as sp

def simulate_nonlinear_simultaneous_broadcast_gpu(W_raw, R_raw, K, alpha):
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    V = W_raw.shape[0]

    def prepare_matrix_robust(mat):
        # 1. Calculate row sums
        # Works for both scipy.sparse and numpy.ndarray
        if sp.issparse(mat):
            row_sums = np.array(mat.sum(axis=1)).flatten()
        else:
            row_sums = mat.sum(axis=1)
        
        # 2. Normalize
        with np.errstate(divide='ignore', invalid='ignore'):
            # This creates a NEW object, it does NOT modify the original 'mat'
            mat_norm = sp.diags(1.0 / row_sums) @ mat
            
        # 3. Handle conversion to dense numpy array safely
        if sp.issparse(mat_norm):
            mat_dense = mat_norm.toarray()
        else:
            mat_dense = mat_norm
            
        return torch.from_numpy(mat_dense).to(torch.float32).to(device)

    print(f"Transferring matrices to Mac GPU ({device})...")
    W_norm = prepare_matrix_robust(W_raw)
    R_norm = prepare_matrix_robust(R_raw)

    # Initialize State
    X = torch.eye(V, device=device, dtype=torch.float32)
    
    # Storage logic
    store_all = V <= 5000
    if store_all:
        P_steps = torch.zeros((K, V, V), device=device, dtype=torch.float32)

    for step in tqdm(range(K), desc=f"Broadcasting (alpha={alpha})", leave=False):
        Y = torch.mm(X, W_norm)
        Y = torch.pow(Y, alpha)
        X_next = torch.mm(Y, R_norm)
        
        # Row Normalization
        X_sums = X_next.sum(dim=1, keepdim=True)
        X = X_next / X_sums 
        
        if store_all:
            P_steps[step] = X

    final_result = P_steps.cpu().numpy() if store_all else X.cpu().numpy()
    return final_result

def simulate_nonlinear_simultaneous_broadcast_extreme(W_raw, R_raw, K, alpha, batch_size=1024):
    """
    Maximized for Mac GPU (MPS) for the FULL V x V case.
    Uses row-batching to manage memory bandwidth and in-place math.
    """
    device = torch.device(
        "cuda" if torch.cuda.is_available() else 
        "mps" if torch.backends.mps.is_available() else 
        "cpu"
    )

    print(f"Using device: {device}")

    V = W_raw.shape[0]

    def prepare_matrix(mat):
        if sp.issparse(mat):
            row_sums = np.array(mat.sum(axis=1)).flatten()
            mat_norm = sp.diags(1.0 / row_sums) @ mat
            mat_dense = mat_norm.toarray()
            
        else:
            row_sums = mat.sum(axis=1)
            mat_dense = mat / row_sums[:, np.newaxis]
                
        # Ship directly to Mac GPU (NaNs and Infs will be preserved in PyTorch)
        return torch.from_numpy(mat_dense).to(torch.float32).to(device)

    # 1. Pre-densify weights (one-time cost)
    print(f"Moving Weights to GPU...")
    W_norm = prepare_matrix(W_raw)
    R_norm = prepare_matrix(R_raw)

    # 2. Final Output Allocation (on CPU to save GPU VRAM)
    # Storing (K, V, V) is almost always a bad idea for large V.
    # We will only return the final state unless V is small.
    store_all = V <= 4000 
    if store_all:
        # Note: We allocate this on the CPU to keep GPU memory free for the 'mm' operations
        P_steps = np.zeros((K, V, V), dtype=np.float32)
    
    # 3. Current state X (Full Identity)
    # We process X in batches to avoid allocating one massive V x V block if possible,
    # but since you want the full result, we'll maintain the current state in memory.
    X = torch.eye(V, device=device, dtype=torch.float32)

    # 4. Iterative Loop
    for step in tqdm(range(K), desc=f"Extreme Broadcast (α={alpha})"):
        
        # We process in batches of rows to stay within the L3 cache/Memory bandwidth limits
        for i in range(0, V, batch_size):
            end = min(i + batch_size, V)
            
            # Step A: Linear Move (X[batch] @ W)
            # We use torch.mm on the slice
            Y_batch = torch.mm(X[i:end], W_norm)
            
            # Step B: In-place Non-linearity
            Y_batch.pow_(alpha)
            
            # Step C: Back-step (Y @ R)
            X_batch_next = torch.mm(Y_batch, R_norm)
            
            # Step D: In-place Row Normalization
            row_sums = X_batch_next.sum(dim=1, keepdim=True)
            row_sums.clamp_min_(1e-12) # Faster than the if-sum-is-zero check
            X_batch_next.div_(row_sums)
            
            # Update the main X matrix
            X[i:end] = X_batch_next
            
        if store_all:
            P_steps[step] = X.cpu().numpy()

    final_output = P_steps if store_all else X.cpu().numpy()

    # CRITICAL CLEANUP:
    # Explicitly delete the GPU-resident tensors
    del W_norm
    del R_norm
    del X
    
    clear_gpu_memory()
    
    return final_output

def simulate_nonlinear_pairwise_broadcast(W_raw, R_raw, K, alpha=2.0):
    """
    Executes a deterministic non-linear broadcast on a projected PAIRWISE graph (Clique Expansion).
    This serves as the mathematical baseline to prove hypergraph irreducibility.
    """
    V, E = W_raw.shape
    
    # 1. Normalize Incidence Matrices
    W_sums = W_raw.sum(axis=1, keepdims=True)
    W_sums[W_sums == 0] = 1.0 
    W_norm = W_raw / W_sums
    
    R_sums = R_raw.sum(axis=1, keepdims=True)
    R_sums[R_sums == 0] = 1.0
    R_norm = R_raw / R_sums

    # 2. COLLAPSE THE HYPERGRAPH INTO A PAIRWISE CLIQUE GRAPH
    # This matrix multiplication permanently deletes the hyperedge structure.
    P_pairwise = W_norm @ R_norm  # Shape: (|V|, |V|)

    # 3. Initialize the State Matrix
    X = np.eye(V, dtype=float)
    P_steps = np.zeros((K, V, V), dtype=float)

    # 4. Execute the Pairwise Broadcast
    for step in range(K):
        # Step A: Mass flows directly from node to node via pairwise links
        Y_target = X @ P_pairwise
        
        # Step B: Apply non-linearity at the TARGET NODE
        X_next_nonlinear = np.power(Y_target, alpha)
        
        # Step C: Enforce Conservation of Mass
        X_sums = X_next_nonlinear.sum(axis=1, keepdims=True)
        X_sums[X_sums == 0] = 1.0
        X = X_next_nonlinear / X_sums
        
        P_steps[step, :, :] = X

    return P_steps



from scipy.spatial.distance import jensenshannon

def plot_raw_matrix_convergence(P_tensor_C, P_tensor_H, label_C='Clique (C)', label_H='Higher-Order (H_L)', norm_type='fro', save_name="raw_convergence.png"):
    """
    Computes and plots the raw sequential convergence ||P(k) - P(k-1)|| 
    without any assumptions about stationary distributions.
    
    Parameters:
    - P_tensor_C, P_tensor_H: Tensors of shape (K, V, V)
    - norm_type: 'fro' for Frobenius norm (default), or 1, np.inf for matrix norms.
    """
    # Convert to numpy strictly for linalg operations
    if torch.is_tensor(P_tensor_C): P_tensor_C = P_tensor_C.cpu().numpy()
    if torch.is_tensor(P_tensor_H): P_tensor_H = P_tensor_H.cpu().numpy()
        
    K_steps = P_tensor_C.shape[0]
    
    if K_steps < 2:
        raise ValueError("Tensors must have at least K=2 steps to compute sequential differences.")
        
    diffs_C = np.zeros(K_steps - 1)
    diffs_H = np.zeros(K_steps - 1)
    
    print(f"Computing sequential matrix differences using '{norm_type}' norm...")
    
    for k in range(1, K_steps):
        # Calculate the norm of the difference between step k and step k-1
        diffs_C[k-1] = np.linalg.norm(P_tensor_C[k] - P_tensor_C[k-1], ord=norm_type)
        diffs_H[k-1] = np.linalg.norm(P_tensor_H[k] - P_tensor_H[k-1], ord=norm_type)
        
    # --- PLOTTING ---
    plt.figure(figsize=(10, 6))
    
    # X-axis represents the destination step (e.g., transition 1->2 is plotted at K=2)
    steps = np.arange(2, K_steps + 1)
    
    plt.plot(steps, diffs_C, marker='o', linestyle='-', linewidth=2, color='red', label=label_C)
    plt.plot(steps, diffs_H, marker='s', linestyle='--', linewidth=2, color='blue', label=label_H)
    
    plt.title(f'Raw Sequential Matrix Convergence\n$||P(k) - P(k-1)||_{{{norm_type.upper()}}}$', fontsize=14)
    plt.xlabel('Lag Time Step ($K$)', fontsize=12)
    plt.ylabel('Difference Norm', fontsize=12)
    
    # Log scale is mandatory to observe the decay floor
    plt.yscale('log') 
    plt.grid(True, which="both", ls="--", alpha=0.5)
    plt.legend(fontsize=12)
    plt.tight_layout()
    
    plt.savefig(save_name, dpi=300)
    print(f"Raw convergence plot saved to {save_name}.")
    
    return diffs_C, diffs_H

def evaluate_clique_convergence(P_clique, P_steps_list):
    """
    Evaluates how far a sequence of approximated transition matrices 
    deviates from the time-evolved Clique baseline.
    """
    if isinstance(P_steps_list, list):
        P_steps_list = np.array(P_steps_list)
        
    K = P_steps_list.shape[0]
    V = P_clique.shape[0]
    
    frobenius_distances = np.zeros(K)
    mean_tvd = np.zeros(K)
    mean_jsd = np.zeros(K)
    
    for t in range(K):
        P_t = P_steps_list[t]
        
        # 1. Correct Matrix Multiplication (t+1 aligns index 0 with Step 1)
        step_power = t + 1
        P_clique_t = np.linalg.matrix_power(P_clique, step_power)
        
        # 2. Compare Frobenius against the evolved Clique matrix
        f_dist = np.linalg.norm(P_t - P_clique_t, ord='fro')
        frobenius_distances[t] = f_dist
        
        # 3. Compare TVD against the evolved Clique matrix
        l1_per_row = np.sum(np.abs(P_t - P_clique_t), axis=1)
        tvd_per_row = 0.5 * l1_per_row
        mean_tvd[t] = np.mean(tvd_per_row)
        
        # 4. Compare JSD against the evolved Clique matrix
        jsd_per_row = np.zeros(V)
        for i in range(V):
            # Strict safety clamp to avoid -0.0 issues in JSD
            p_vec = np.clip(P_t[i, :], 0, 1)
            q_vec = np.clip(P_clique_t[i, :], 0, 1)
            
            js_dist = jensenshannon(p_vec, q_vec, base=2.0)
            jsd_per_row[i] = js_dist ** 2 if not np.isnan(js_dist) else 0.0
            
        mean_jsd[t] = np.mean(jsd_per_row)
        
    return {
        "Frobenius": frobenius_distances,
        "Mean_TVD": mean_tvd,
        "Mean_JSD": mean_jsd
    }


import os 

def simulator_func(W, R, node_map, cfg, walk_type: str, K, N_walks):
    """
    Generates transition matrices (P_steps) for hypergraph random walks.
    Optimized for CPU via Shared Memory and Device-Agnostic cleanup.
    """
    experiment_type = 'Transition_Matrix_Generation'
    V = len(node_map)
    
    # 1. Device Setup (Ensures cleanup is ready for CUDA/MPS later)
    device = torch.device("cuda" if torch.cuda.is_available() else 
                          "mps" if torch.backends.mps.is_available() else "cpu")
    
    # 2. Convert W and R to Shared Tensors
    W_tensor = torch.from_numpy(W).share_memory_() if not torch.is_tensor(W) else W.share_memory_()
    R_tensor = torch.from_numpy(R).share_memory_() if not torch.is_tensor(R) else R.share_memory_()

    if walk_type == 'NL':
        target_func = simulate_random_walks_hyperwalk_NL
    elif walk_type == 'L':
        target_func = simulate_random_walks_hyperwalk
    else:
        raise ValueError(f"Invalid walk_type '{walk_type}'. Must be 'NL' or 'L'.")

    # 3. Dynamic Load Balancing
    n_workers = max(1, os.cpu_count() or 1)
    n_tasks = n_workers * 4 
    
    walks_per_task = [N_walks // n_tasks] * n_tasks
    for i in range(N_walks % n_tasks):
        walks_per_task[i] += 1
    walks_per_task = [n for n in walks_per_task if n > 0]

    base_seed = 42
    vertex_paths_by_start_hyperwalk = defaultdict(list)
    edge_paths_by_start_hyperwalk = defaultdict(list)
    successful_trials = 0


    
    with ProcessPoolExecutor(max_workers=n_workers) as executor:
        futures = []
        for i, n_i in enumerate(walks_per_task):
            seed = None if base_seed is None else base_seed + 9973 * i
            
            futures.append(
                executor.submit(
                    target_func,
                    W_tensor, R_tensor, node_map, 
                    K=K,
                    N=n_i,
                    seed=seed
                )
            )

        for future in as_completed(futures):
            try:
                paths_vertex, paths_edge = future.result()
                successful_trials += 1
                
                # Merge results efficiently
                for k, paths in paths_vertex.items():
                    vertex_paths_by_start_hyperwalk[k].extend(paths)
                for k, paths in paths_edge.items():
                    edge_paths_by_start_hyperwalk[k].extend(paths)
                    
            except Exception as e:
                print(f"[ERROR] Worker failed during {walk_type} simulation: {e}")

    if successful_trials == 0:
        raise RuntimeError(f"All workers failed for walk_type '{walk_type}'.")

    # 5. Final Step Distribution (CPU fallback but structure allows GPU transition)
    P_hyper = step_distributions_from_paths(
        vertex_paths_by_start_hyperwalk,
        V,
        K
    )
    
    clear_gpu_memory()
        
    return P_hyper

def determine_optimal_N(W, R,node_map,cfg,walk_type, K=3, N_sequence=[100, 500, 1000, 5000]):
    """
    Evaluates the Monte Carlo convergence of a non-Markovian hypergraph random walk.
    
    Parameters:
    -----------
    simulator_func : callable
        Your refactored worker function that returns P_probs directly.
        Must accept (W, R, K, N).
    W, R : np.ndarray
        The incidence matrices.
    K : int
        The target step depth to evaluate (usually the step before rapid mixing).
    N_sequence : list
        The sequence of walk counts to test.
        
    Returns:
    --------
    convergence_metrics : list of float
        The Mean TVD between consecutive N values.
    """
    P_matrices = []
    
    print("Generating transition matrices across N_sequence...")
    for N in N_sequence:
        # Assuming your simulator returns a (K, V, V) array
        # We extract the matrix for the specific target step K
        P_N = simulator_func(W, R,node_map, cfg,walk_type, K=K, N_walks=N)[K-1] 
        P_matrices.append(P_N)
        
    convergence_tvd = []
    
    print(f"\nConvergence Diagnostic (Target Step K={K}):")
    for i in range(len(N_sequence) - 1):
        P_current = P_matrices[i]
        P_next = P_matrices[i+1]
        
        # Calculate Mean TVD between N_i and N_{i+1}
        l1_per_row = np.sum(np.abs(P_current - P_next), axis=1)
        mean_tvd = np.mean(0.5 * l1_per_row)
        
        convergence_tvd.append(mean_tvd)
        
        print(f"N: {N_sequence[i]:>6} -> {N_sequence[i+1]:>6} | Mean TVD = {mean_tvd:.5f}")
        
    return convergence_tvd









def generate_P_steps_fast_pyemma(W, R, node_map, cfg, walk_type: str):
    """
    Generates transition matrices (P_steps) for hypergraph random walks.
    Optimized for CPU via Shared Memory, In-Worker Aggregation, and Fast Sampling.
    """

    ### Parameters ###
    experiment_type = cfg.experiments.experiment_type
    K = cfg['experiments'][experiment_type]['params']['K']
    N = len(node_map)

    # Generate random walk trajectories
    # Ensure raw_traj is a list of 1D numpy integer arrays!
    raw_traj = generate_trajectories_fast(W=W, R=R, node_map=node_map, cfg=cfg, walk_type=walk_type)    

    estimators_list = np.zeros((K,N,N))

    # DO NOT loop up to K. A standard rule of thumb is tau_max <= K / 3
    # to ensure sufficient sliding windows for statistical reliability.
    max_valid_lag = max(2, K // 3) 

    # Start at lag=1, never lag=0
    lagtimes_to_test = range(1, max_valid_lag + 1)

    print(f"Trajectory length (K): {K}")
    print(f"Testing lag times from 1 to {max_valid_lag}")

    for idx, lagtime in enumerate(lagtimes_to_test):
        print(f"\n--- Estimating for lagtime {lagtime} ---")
        
        try:
            # We catch PyEMMA warnings because non-reversible sparse matrices 
            # often result in disconnected states being dropped.
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                
                # Estimate the model
                msm_estimator = EMM(dtrajs=raw_traj, lag=lagtime, reversible=False)
                print('is reversible',msm_estimator.is_reversible)
                estimators_list[idx] = msm_estimator.transition_matrix
                
                # Critical Validation Check: 
                # Did PyEMMA drop nodes because the count matrix became too sparse?
                active_states = msm_estimator.active_set.size
                if active_states < len(node_map):
                    print(f"[WARNING] At lag {lagtime}, matrix disconnected. Only {active_states}/{len(node_map)} nodes retained.")
                    
        except Exception as e:
            print(f"[FATAL] PyEMMA failed at lag {lagtime}: {e}")
            # If it fails at lag X, it will fail at lag X+1. Break the loop.
            break

    return estimators_list


def generate_P_steps_fast(W, R, node_map, cfg, walk_type: str):
    """
    Generates transition matrices (P_steps) for hypergraph random walks.
    Optimized for CPU via Shared Memory, In-Worker Aggregation, and Fast Sampling.
    """
    experiment_type = 'Transition_Matrix_Generation'
    V = len(node_map)
    
    device = torch.device("cuda" if torch.cuda.is_available() else 
                          "mps" if torch.backends.mps.is_available() else "cpu")
    
    try:
        K = cfg['experiments'][experiment_type]['params']['walk_length']
        N_walks = cfg['experiments'][experiment_type]['params']['N_walks']
    except KeyError as e:
        raise KeyError(f"Missing required configuration key: {e}")

    # Convert W and R to Shared Tensors (for memory efficiency across forks)
    W_tensor = torch.from_numpy(W).share_memory_() if not torch.is_tensor(W) else W.share_memory_()
    R_tensor = torch.from_numpy(R).share_memory_() if not torch.is_tensor(R) else R.share_memory_()

    if walk_type == 'NL':
        # Assuming you will refactor NL similarly, or use the old one if un-updated
        target_func = simulate_random_walks_hyperwalk_NL_fast
    elif walk_type == 'L':
        target_func = simulate_random_walks_hyperwalk_fast
    elif walk_type == 'L_diff':
        target_func = simulate_random_walks_hyperwalk_simultaneous_fast
    elif walk_type == 'NB_sticky':
        target_func = simulate_random_walks_hyperwalk_sticky_directional
    else:
        raise ValueError(f"Invalid walk_type '{walk_type}'. Must be 'NL' or 'L'.")

    n_workers = max(1, os.cpu_count() or 1)
    n_tasks = n_workers * 2  # Less tasks needed since workers are fast and don't memory-choke
    
    walks_per_task = [N_walks // n_tasks] * n_tasks
    for i in range(N_walks % n_tasks):
        walks_per_task[i] += 1
    walks_per_task = [n for n in walks_per_task if n > 0]

    base_seed = 42
    successful_trials = 0
    
    # We will aggregate the raw counts here
    total_P_counts = np.zeros((K, V, V), dtype=np.uint64)

    print(f"Distributing {N_walks} walks across {n_workers} workers...")
    
    with ProcessPoolExecutor(max_workers=n_workers) as executor:
        futures = []
        for i, n_i in enumerate(walks_per_task):
            seed = None if base_seed is None else base_seed + 9973 * i
            
            futures.append(
                executor.submit(
                    target_func,
                    W_tensor, R_tensor, V,
                    K=K,
                    N=n_i,
                    seed=seed
                )
            )

        for future in as_completed(futures):
            try:
                worker_P_counts = future.result()
                successful_trials += 1
                
                # Instantly merge the 3D matrices
                total_P_counts += worker_P_counts
                    
            except Exception as e:
                print(f"[ERROR] Worker failed during {walk_type} simulation: {e}")

    if successful_trials == 0:
        raise RuntimeError(f"All workers failed for walk_type '{walk_type}'.")

    # Final Probability Normalization (Divide by total N)
    P_hyper = (total_P_counts / float(N_walks)).astype(np.float64)
    
    # Clear device memory if necessary
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    elif torch.backends.mps.is_available():
        torch.mps.empty_cache()
        
    return P_hyper



def generate_trajectories_from_STB(S, B, T, V, K, N, seed=None):
    """
    Generates N trajectories per starting vertex (V*N total), each of
    length K+1, drawn EXACTLY from the kernel:

        e_0 ~ S[v_0, :]
        e_t ~ φ(v_t, ·, e_{t-1}) = T[e_{t-1},e_t]*S[v_t,e_t] / Z
        v_{t+1} ~ B[e_t, :]

    Parameters
    ----------
    S : (V, E) array — P(e | v), row-stochastic
    B : (E, V) array — P(v | e), row-stochastic
    T : (E, E) array — edge kernel, row-stochastic
    V : number of starting vertices (walks start from 0..V-1)
    K : trajectory length (steps after v_0)
    N : walks per starting vertex
    seed : RNG seed

    Returns
    -------
    trajectories : (V*N, K+1) int32 array of vertex sequences
    """
    if torch.is_tensor(S): S = S.cpu().numpy()
    if torch.is_tensor(B): B = B.cpu().numpy()
    if torch.is_tensor(T): T = T.cpu().numpy()

    S = np.asarray(S, dtype=np.float64)
    B = np.asarray(B, dtype=np.float64)
    T = np.asarray(T, dtype=np.float64)

    rng = np.random.default_rng(seed)
    E = S.shape[1]
    n_vertices = S.shape[0]

    trajectories = np.empty((V * N, K + 1), dtype=np.int32)

    S_cumsum = np.cumsum(S, axis=1)   # (V, E)
    B_cumsum = np.cumsum(B, axis=1)   # (E, V)

    for v0 in range(V):
        for n in range(N):
            traj_idx = v0 * N + n
            current_vertex = v0
            trajectories[traj_idx, 0] = current_vertex

            # e_0 ~ S[v_0, :]
            r = rng.random()
            e_prev = min(np.searchsorted(S_cumsum[current_vertex], r), E - 1)

            for step in range(K):
                v_curr = current_vertex

                # e_t ~ φ(v_curr, ·, e_prev)
                joint = T[e_prev, :] * S[v_curr, :]
                denom = joint.sum()
                phi = joint / denom if denom > 0 else np.ones(E) / E

                r = rng.random()
                e_curr = min(np.searchsorted(np.cumsum(phi), r), E - 1)

                # v_{t+1} ~ B[e_curr, :]
                r = rng.random()
                v_next = min(np.searchsorted(B_cumsum[e_curr], r), n_vertices - 1)

                trajectories[traj_idx, step + 1] = v_next
                current_vertex = v_next
                e_prev = e_curr

    return trajectories

def generate_trajectories_fast(W, R, N_walks, K, node_map, cfg, walk_type: str, p_stay, seed):
    """
    Generates PyEMMA-compatible trajectories for hypergraph random walks.
    """
    V = len(node_map)
    
    device = torch.device("cuda" if torch.cuda.is_available() else 
                          "mps" if torch.backends.mps.is_available() else "cpu")
    

    # Convert W and R to Shared Tensors
    W_tensor = torch.from_numpy(W).share_memory_() if not torch.is_tensor(W) else W.share_memory_()
    R_tensor = torch.from_numpy(R).share_memory_() if not torch.is_tensor(R) else R.share_memory_()

    if walk_type == 'NL':
        target_func = simulate_random_walks_hyperwalk_NL_fast
    elif walk_type == 'L':
        target_func = simulate_random_walks_hyperwalk_fast_trajectories
    elif walk_type == 'L_diff':
        target_func = simulate_random_walks_hyperwalk_simultaneous_fast
    elif walk_type == "mc2":
        target_func = simulate_random_walks_mc2_synthetic_trajectories
    elif walk_type == "NMC":
        target_func = simulate_random_walks_hyperwalk_fast_trajectories_SBT
    else:
        raise ValueError(f"Invalid walk_type '{walk_type}'. Must be 'NL' or 'L'.")

    n_workers = max(1, os.cpu_count() or 1)
    n_tasks = n_workers * 2  
    
    walks_per_task = [N_walks // n_tasks] * n_tasks
    for i in range(N_walks % n_tasks):
        walks_per_task[i] += 1
    walks_per_task = [n for n in walks_per_task if n > 0]
    successful_trials = 0
    
    # We will aggregate the trajectories here
    all_worker_trajectories = []

    print(f"Distributing {N_walks} walks across {n_workers} workers...")
    
    with ProcessPoolExecutor(max_workers=n_workers) as executor:
        futures = []
        for i, n_i in enumerate(walks_per_task):
            
            futures.append(
                executor.submit(
                    target_func,
                    W_tensor, R_tensor, V,
                    K=K,
                    N=n_i,
                    p_stay=p_stay,
                    seed=seed
                )
            )

        for future in as_completed(futures):
            try:
                worker_trajectories = future.result()
                successful_trials += 1
                
                # Append the worker's trajectories to the master list
                all_worker_trajectories.append(worker_trajectories)
                    
            except Exception as e:
                print(f"[ERROR] Worker failed during {walk_type} simulation: {e}")

    if successful_trials == 0:
        raise RuntimeError(f"All workers failed for walk_type '{walk_type}'.")

    # Stack all results into one massive 2D array
    final_trajectories_2d = np.concatenate(all_worker_trajectories, axis=0)
    
    # PyEMMA expects a list of 1D numpy arrays for its 'dtrajs' argument
    pyemma_dtrajs = list(final_trajectories_2d)
    
    # Clear device memory if necessary
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    elif torch.backends.mps.is_available():
        torch.mps.empty_cache()
        
    return pyemma_dtrajs

    


def generate_P_steps_fast_window(W, R, K, node_map, cfg, walk_type: str, raw_traj=None):
    """
    Generates transition matrices (P_steps) for hypergraph random walks.
    Bypasses PyEMMA to directly compute the Overlapping Window Count (Method 2) via NumPy.
    """
    # Note: Adjust these config accessors if your cfg object requires dict notation
    N = len(node_map)

    if raw_traj is None:
        # 1. Generate random walk trajectories
        # raw_traj is a list of 1D numpy integer arrays
        raw_traj = generate_trajectories_fast(W=W, R=R, node_map=node_map, cfg=cfg, walk_type=walk_type)    

    # Initialize the master tensor to hold P matrices for all lags
    estimators_list = np.zeros((K, N, N), dtype=np.float64)

    print(f"\n[INFO] Trajectories generated. Computing windowed transition counts up to lag {K}...")

    # Start at lag=1 (index 0 in estimators_list)
    for lagtime in range(1, K + 1):
        # 2. Extract overlapping pairs (x_t, x_{t+\tau}) across ALL trajectories simultaneously
        all_starts = []
        all_targets = []
        
        for traj in raw_traj:
            if len(traj) > lagtime:
                # This naturally creates the overlapping windows!
                all_starts.append(traj[:-lagtime])
                all_targets.append(traj[lagtime:])
                
        if not all_starts:
            print(f"[WARNING] Lag {lagtime} is larger than the trajectory lengths. Stopping extraction.")
            break
            
        # Concatenate into massive 1D arrays for vectorized processing
        starts_arr = np.concatenate(all_starts)
        targets_arr = np.concatenate(all_targets)
        
        # 3. Super-fast 2D Counting (The NumPy magic)
        # We convert the 2D coordinates (start, target) into a 1D index
        # This allows us to use np.bincount, which executes at pure C-speed
        flat_indices = starts_arr * N + targets_arr
        C_flat = np.bincount(flat_indices, minlength=N * N)
        
        # Reshape back to the N x N count matrix C_{ij}(\tau)
        C = C_flat.reshape((N, N)).astype(np.float64)
        
        # 4. Row Normalization
        row_sums = C.sum(axis=1, keepdims=True)
        
        # Check for disconnected nodes (nodes the walker never visited or got trapped in)
        active_states = np.sum(row_sums > 0)
        if active_states < N:
            print(f"  - [WARNING] At lag {lagtime}, {N - active_states} nodes had no outbound transitions.")
        else:
            print(f"  - Estimated lag {lagtime} successfully.")
        
        # Divide by row sums to get probabilities. 
        # np.where ensures that 0/0 becomes 0.0 instead of NaN.
        with np.errstate(divide='ignore', invalid='ignore'):
            P = np.where(row_sums > 0, C / row_sums, 0.0)
            
        # Store in the list (lag 1 goes to index 0)
        estimators_list[lagtime - 1] = P

    return estimators_list



def simulate_random_walks_hyperwalk_fast(W, R, V, K, N, seed=None):
    """
    Highly optimized worker that tracks distributions directly in-place.
    Uses Cumulative Probabilities and binary search for 10x faster sampling.
    """
    if torch.is_tensor(W):
        W = W.cpu().numpy()
    if torch.is_tensor(R):
        R = R.cpu().numpy()
        
    rng = np.random.default_rng(seed)
    E = W.shape[1]

    # Pre-allocate counting matrix
    P_counts = np.zeros((K, V, V), dtype=np.uint32)

    # -------- FAST PRECOMPUTE: Cumulative Probabilities --------
    incident_edges = [[] for _ in range(V)]
    p_edge_given_v_cumsum = [[] for _ in range(V)]

    for v in range(V):
        edges_v = np.flatnonzero(W[v, :] > 0)
        incident_edges[v] = edges_v
        
        weights = W[v, edges_v].astype(float)
        s = weights.sum()
        probs = weights / s if s > 0 else np.full(edges_v.size, 1.0 / edges_v.size)
        
        # Store cumsum for fast np.searchsorted
        p_edge_given_v_cumsum[v] = np.cumsum(probs)

    vertices_in_edge = [[] for _ in range(E)]
    p_vertex_given_e_cumsum = [[] for _ in range(E)]
    edge_sizes = np.zeros(E, dtype=np.float64) # Precompute sizes for sticky logic

    for e in range(E):
        verts_e = np.flatnonzero(R[e, :] > 0)
        vertices_in_edge[e] = verts_e
        edge_sizes[e] = len(verts_e)

        gammas = R[e, verts_e].astype(float)
        s = gammas.sum()
        probs = gammas / s if s > 0 else np.full(verts_e.size, 1.0 / verts_e.size)
        
        p_vertex_given_e_cumsum[e] = np.cumsum(probs)

    # -------- FAST SIMULATION LOOP --------
    for v0 in range(V):
        for _ in range(N):
            current_vertex = v0
            current_edge = None
            keep_edge = False

            for step in range(K):
                # 1. Edge Draw
                if not keep_edge or current_edge is None:
                    Ev = incident_edges[current_vertex]
                    cum_probs = p_edge_given_v_cumsum[current_vertex]
                    
                    # O(log d) fast draw replacing rng.choice
                    idx = np.searchsorted(cum_probs, rng.random())
                    # Clamp index to prevent rare float rounding boundary errors
                    idx = min(idx, len(Ev) - 1) 
                    current_edge = Ev[idx]

                # 2. Vertex Draw
                Ve = vertices_in_edge[current_edge]
                cum_probs_v = p_vertex_given_e_cumsum[current_edge]
                
                idx_v = np.searchsorted(cum_probs_v, rng.random())
                idx_v = min(idx_v, len(Ve) - 1)
                current_vertex = Ve[idx_v]

                # 3. Aggregation (Directly increment matrix)
                P_counts[step, v0, current_vertex] += 1

                # 4. Sticky Logic (Non-Markovian)
                # I restored the proper sticky formula here based on your earlier code.
                # If you intentionally wanted p_keep = 0, you can comment this block out.
                s = edge_sizes[current_edge]
                p_keep = (s - 2.0) / s if s > 2.0 else 0.0
                keep_edge = (rng.random() > p_keep)

    return P_counts


def simulate_random_walks_hyperwalk_sticky_directional(W, R, V, K, N, seed=None):
    """
    Context-Aware Hyperwalk: 
    Preserves local hyperedge trapping (sticky logic) but forces non-backtracking 
    momentum when transitioning between hyperedges.
    """
    if torch.is_tensor(W): W = W.cpu().numpy()
    if torch.is_tensor(R): R = R.cpu().numpy()
        
    rng = np.random.default_rng(seed)
    E = W.shape[1]

    P_counts = np.zeros((K, V, V), dtype=np.uint32)

    # -------- FAST PRECOMPUTE --------
    incident_edges = [[] for _ in range(V)]
    p_edge_given_v_cumsum = [[] for _ in range(V)]
    for v in range(V):
        edges_v = np.flatnonzero(W[v, :] > 0)
        incident_edges[v] = edges_v
        weights = W[v, edges_v].astype(float)
        s = weights.sum()
        probs = weights / s if s > 0 else np.full(edges_v.size, 1.0 / edges_v.size)
        p_edge_given_v_cumsum[v] = np.cumsum(probs)

    vertices_in_edge = [[] for _ in range(E)]
    p_vertex_given_e_cumsum = [[] for _ in range(E)]
    edge_sizes = np.zeros(E, dtype=np.float64) 
    
    for e in range(E):
        verts_e = np.flatnonzero(R[e, :] > 0)
        vertices_in_edge[e] = verts_e
        edge_sizes[e] = len(verts_e)
        gammas = R[e, verts_e].astype(float)
        s = gammas.sum()
        probs = gammas / s if s > 0 else np.full(verts_e.size, 1.0 / verts_e.size)
        p_vertex_given_e_cumsum[e] = np.cumsum(probs)

    # -------- CONTEXT-AWARE SIMULATION LOOP --------
    for v0 in range(V):
        for _ in range(N):
            current_vertex = v0
            current_edge = None
            previous_edge = None # Tracks the MACROSCOPIC history
            keep_edge = False

            for step in range(K):
                # 1. Edge Draw (Transitioning Contexts)
                if not keep_edge or current_edge is None:
                    Ev = incident_edges[current_vertex]
                    cum_probs = p_edge_given_v_cumsum[current_vertex]
                    
                    idx = np.searchsorted(cum_probs, rng.random())
                    idx = min(idx, len(Ev) - 1) 
                    next_edge = Ev[idx]
                    
                    # HYPEREDGE-LEVEL NON-BACKTRACKING:
                    # If we are switching contexts, do not immediately U-turn to the previous hyperedge.
                    if previous_edge is not None and len(Ev) > 1:
                        max_rejections = 10
                        rejections = 0
                        # Reject if we draw the exact edge we just came from
                        while next_edge == previous_edge and rejections < max_rejections:
                            idx = np.searchsorted(cum_probs, rng.random())
                            idx = min(idx, len(Ev) - 1)
                            next_edge = Ev[idx]
                            rejections += 1
                    
                    # Only update macroscopic history if we actually changed edges
                    if current_edge is not None and next_edge != current_edge:
                        previous_edge = current_edge 
                        
                    current_edge = next_edge

                # 2. Vertex Draw (Local Context Exploration)
                Ve = vertices_in_edge[current_edge]
                cum_probs_v = p_vertex_given_e_cumsum[current_edge]
                
                idx_v = np.searchsorted(cum_probs_v, rng.random())
                idx_v = min(idx_v, len(Ve) - 1)
                current_vertex = Ve[idx_v]

                # 3. Aggregation 
                P_counts[step, v0, current_vertex] += 1

                # 4. Sticky Logic (Preserving the Context)
                s_size = edge_sizes[current_edge]
                p_keep = (s_size - 2.0) / s_size if s_size > 2.0 else 0.0
                keep_edge = (rng.random() > p_keep)

    return P_counts




def simulate_random_walks_hyperwalk_fast_trajectories(W, R, V, K, N, p_stay, seed=None):
    """
    Highly optimized worker that tracks full trajectories instead of counts.
    Returns a 2D numpy array of shape (V * N, K + 1) compatible with PyEMMA.
    """
    if torch.is_tensor(W):
        W = W.cpu().numpy()
    if torch.is_tensor(R):
        R = R.cpu().numpy()
        
    rng = np.random.default_rng(seed)
    E = W.shape[1]

    # Pre-allocate trajectory matrix
    # Dimensions: (Total walks for this worker) x (Start node + K steps)
    trajectories = np.empty((V * N, K + 1), dtype=np.int32)

    # -------- FAST PRECOMPUTE: Cumulative Probabilities --------
    incident_edges = [[] for _ in range(V)]
    p_edge_given_v_cumsum = [[] for _ in range(V)]
    for v in range(V):
        edges_v = np.flatnonzero(W[v, :] > 0)
        incident_edges[v] = edges_v
        
        weights = W[v, edges_v].astype(float)
        s = weights.sum()
        probs = weights / s if s > 0 else np.full(edges_v.size, 1.0 / edges_v.size)
        
        p_edge_given_v_cumsum[v] = np.cumsum(probs)

    vertices_in_edge = [[] for _ in range(E)]
    p_vertex_given_e_cumsum = [[] for _ in range(E)]
    edge_sizes = np.zeros(E, dtype=np.float64) 

    for e in range(E):
        verts_e = np.flatnonzero(R[e, :] > 0)
        vertices_in_edge[e] = verts_e
        edge_sizes[e] = len(verts_e)

        gammas = R[e, verts_e].astype(float)
        s = gammas.sum()
        probs = gammas / s if s > 0 else np.full(verts_e.size, 1.0 / verts_e.size)
        
        p_vertex_given_e_cumsum[e] = np.cumsum(probs)

    # -------- FAST SIMULATION LOOP --------
    for v0 in range(V):
        for n in range(N):
            # Calculate the row index for this specific walk
            traj_idx = v0 * N + n
            
            current_vertex = v0
            trajectories[traj_idx, 0] = current_vertex  # Record starting node
            current_edge = None
            keep_edge = False

            for step in range(K):
                # 1. Edge Draw
                if not keep_edge or current_edge is None:
                    Ev = incident_edges[current_vertex]
                    cum_probs = p_edge_given_v_cumsum[current_vertex]
                    
                    idx = np.searchsorted(cum_probs, rng.random())
                    idx = min(idx, len(Ev) - 1) 
                    current_edge = Ev[idx]

                # 2. Vertex Draw
                Ve = vertices_in_edge[current_edge]
                cum_probs_v = p_vertex_given_e_cumsum[current_edge]
                
                idx_v = np.searchsorted(cum_probs_v, rng.random())
                idx_v = min(idx_v, len(Ve) - 1)
                current_vertex = Ve[idx_v]

                # 3. Aggregation (Record the state in the trajectory matrix)
                trajectories[traj_idx, step + 1] = current_vertex

                # 4. Sticky Logic (Non-Markovian)
                s = edge_sizes[current_edge]
                #p_keep = (s - 2.0) / s if s > 2.0 else 0.0
                p_keep = p_stay
                keep_edge = (rng.random() < p_keep)
                #keep_edge = False
                
    return trajectories

def simulate_random_walks_mc2_synthetic_trajectories(W, R, V, K, N, p_stay, seed=None):
    """
    Highly optimized worker that strictly enforces a synthetic 2nd-order Markov process.
    Replaces hyperedge 'sticky' dynamics with a purely temporal memory tensor.
    Returns a 2D numpy array of shape (V * N, K + 1).
    """
    if hasattr(W, "cpu"): W = W.cpu().numpy()
    if hasattr(R, "cpu"): R = R.cpu().numpy()
        
    rng = np.random.default_rng(seed)
    
    # 1. Project hypergraph onto a standard 1st-order adjacency matrix
    A = np.dot(W, R)
    np.fill_diagonal(A, 0)  # Suppress self-loops to force temporal movement
    
    # 2. Synthesize distinct temporal dynamics
    # Generate random 1st-order transition probabilities based strictly on topology
    P1 = A * rng.random((V, V))
    row_sums = P1.sum(axis=1, keepdims=True)
    P1 = np.divide(P1, row_sums, out=np.zeros_like(P1), where=row_sums != 0)
    
    # Generate pure 2nd-order transition probabilities P(c | a, b)
    # We assign random stochastic vectors to every valid (a -> b) step.
    P2 = np.zeros((V, V, V), dtype=np.float64)
    for a in range(V):
        for b in range(V):
            if P1[a, b] > 0:
                # Node 'c' is reachable if A[b, c] > 0
                valid_c = (A[b, :] > 0).astype(np.float64)
                weights = valid_c * rng.random(V)
                s = weights.sum()
                if s > 0:
                    P2[a, b, :] = weights / s
                else:
                    P2[a, b, :] = P1[b, :]

    # 3. FAST PRECOMPUTE: Cumulative Probabilities
    P1_cumsum = np.cumsum(P1, axis=1)
    P2_cumsum = np.cumsum(P2, axis=2)

    # Pre-allocate trajectory matrix
    trajectories = np.empty((V * N, K + 1), dtype=np.int32)

    # 4. FAST SIMULATION LOOP
    for v0 in range(V):
        for n in range(N):
            traj_idx = v0 * N + n
            trajectories[traj_idx, 0] = v0
            
            if K >= 1:
                # The first step strictly requires 1st-order memory
                cum_probs_1 = P1_cumsum[v0]
                if cum_probs_1[-1] == 0: 
                    # Dead end fallback
                    v1 = rng.integers(0, V)
                else:
                    idx1 = np.searchsorted(cum_probs_1, rng.random())
                    v1 = min(idx1, V - 1)
                
                trajectories[traj_idx, 1] = v1

                # All subsequent steps use strict 2nd-order memory
                for step in range(1, K):
                    a = trajectories[traj_idx, step - 1]
                    b = trajectories[traj_idx, step]
                    
                    cum_probs_2 = P2_cumsum[a, b]
                    if cum_probs_2[-1] == 0:
                        # Dead end fallback
                        c = rng.integers(0, V)
                    else:
                        idx2 = np.searchsorted(cum_probs_2, rng.random())
                        c = min(idx2, V - 1)
                        
                    trajectories[traj_idx, step + 1] = c
                    
    return trajectories


def simulate_random_walks_hyperwalk_fast_trajectories_SBT(W, R, V, K, N, p_stay, seed=None):
    """
    Generates trajectories EXACTLY from the kernel:
    
        φ(v_t, e_t, e_{t-1}) = T[e_{t-1},e_t] * S[v_t,e_t] / sum_ẽ T[e_{t-1},ẽ]*S[v_t,ẽ]
        v_{t+1} ~ B[e_t, :]
    
    This is the literal generative process — no approximation, no p_stay
    mechanism. Persistence/stickiness emerges purely from the structure
    of T (e.g. set T diagonal-dominant for sticky behavior).
    
    Parameters
    ----------
    S : (V, E) array — P(e | v), row-stochastic
    B : (E, V) array — P(v | e), row-stochastic
    T : (E, E) array — base edge kernel, row-stochastic
    V : number of vertices to start walks from
    K : trajectory length (steps after v_0)
    N : walks per starting vertex
    
    Returns
    -------
    trajectories : (V*N, K+1) int32 array of vertex sequences
    """
    S, B, T = true_params_from_RW(W, R, p_stay)


    if torch.is_tensor(S): S = S.cpu().numpy()
    if torch.is_tensor(B): B = B.cpu().numpy()
    if torch.is_tensor(T): T = T.cpu().numpy()

    rng = np.random.default_rng(seed)
    E = S.shape[1]
    n_vertices = S.shape[0]

    trajectories = np.empty((V * N, K + 1), dtype=np.int32)

    # Precompute cumulative distributions
    S_cumsum = np.cumsum(S, axis=1)   # (V, E)
    B_cumsum = np.cumsum(B, axis=1)   # (E, V)

    for v0 in range(V):
        for n in range(N):
            traj_idx = v0 * N + n
            current_vertex = v0
            trajectories[traj_idx, 0] = current_vertex

            # ── e_0 ~ S[v_0, :] (no e_{-1} exists) ──
            r = rng.random()
            e_prev = np.searchsorted(S_cumsum[current_vertex], r)
            e_prev = min(e_prev, E - 1)

            for step in range(K):
                v_curr = current_vertex

                # ── e_t ~ φ(v_t, ·, e_{t-1}) — EXACT kernel draw ──
                joint = T[e_prev, :] * S[v_curr, :]
                denom = joint.sum()
                phi = joint / denom if denom > 0 else np.ones(E) / E

                phi_cumsum = np.cumsum(phi)
                r = rng.random()
                e_curr = np.searchsorted(phi_cumsum, r)
                e_curr = min(e_curr, E - 1)

                # ── v_{t+1} ~ B[e_t, :] ──
                r = rng.random()
                v_next = np.searchsorted(B_cumsum[e_curr], r)
                v_next = min(v_next, n_vertices - 1)

                trajectories[traj_idx, step + 1] = v_next

                current_vertex = v_next
                e_prev = e_curr

    return trajectories

def simulate_random_walks_hyperwalk_simultaneous_fast(W, R, V, K, N, seed=None):
    """
    Highly optimized worker that tracks distributions directly in-place.
    Uses Cumulative Probabilities and binary search for 10x faster sampling.
    """
    if torch.is_tensor(W):
        W = W.cpu().numpy()
    if torch.is_tensor(R):
        R = R.cpu().numpy()
        
    rng = np.random.default_rng(seed)
    E = W.shape[1]

    # Pre-allocate counting matrix
    P_counts = np.zeros((K, V, V), dtype=np.uint32)

    # -------- FAST PRECOMPUTE: Cumulative Probabilities --------
    incident_edges = [[] for _ in range(V)]
    p_edge_given_v_cumsum = [[] for _ in range(V)]

    for v in range(V):
        edges_v = np.flatnonzero(W[v, :] > 0)
        incident_edges[v] = edges_v
        
        weights = W[v, edges_v].astype(float)
        s = weights.sum()
        probs = weights / s if s > 0 else np.full(edges_v.size, 1.0 / edges_v.size)
        
        # Store cumsum for fast np.searchsorted
        p_edge_given_v_cumsum[v] = np.cumsum(probs)

    vertices_in_edge = [[] for _ in range(E)]
    p_vertex_given_e_cumsum = [[] for _ in range(E)]
    edge_sizes = np.zeros(E, dtype=np.float64) # Precompute sizes for sticky logic

    for e in range(E):
        verts_e = np.flatnonzero(R[e, :] > 0)
        vertices_in_edge[e] = verts_e
        edge_sizes[e] = len(verts_e)

        gammas = R[e, verts_e].astype(float)
        s = gammas.sum()
        probs = gammas / s if s > 0 else np.full(verts_e.size, 1.0 / verts_e.size)
        
        p_vertex_given_e_cumsum[e] = np.cumsum(probs)

    # -------- FAST SIMULATION LOOP --------
    for v0 in range(V):
        for _ in range(N):
            current_vertex = v0
            current_edge = None
            keep_edge = False

            for step in range(K):
                # 1. Edge Draw
                if not keep_edge or current_edge is None:
                    Ev = incident_edges[current_vertex]
                    cum_probs = p_edge_given_v_cumsum[current_vertex]
                    
                    # O(log d) fast draw replacing rng.choice
                    idx = np.searchsorted(cum_probs, rng.random())
                    # Clamp index to prevent rare float rounding boundary errors
                    idx = min(idx, len(Ev) - 1) 
                    current_edge = Ev[idx]

                # 2. Vertex Draw
                Ve = vertices_in_edge[current_edge]
                cum_probs_v = p_vertex_given_e_cumsum[current_edge]
                
                idx_v = np.searchsorted(cum_probs_v, rng.random())
                idx_v = min(idx_v, len(Ve) - 1)
                current_vertex = Ve[idx_v]

                # 3. Aggregation (Directly increment matrix)
                #P_counts[step, v0, current_vertex] += 1
                P_counts[step, v0, Ve] += 1
                # 4. Sticky Logic (Non-Markovian)
                # I restored the proper sticky formula here based on your earlier code.
                # If you intentionally wanted p_keep = 0, you can comment this block out.
                s = edge_sizes[current_edge]
                p_keep = (s - 2.0) / s if s > 2.0 else 0.0
                keep_edge = (rng.random() < p_keep)
                keep_edge = False

    return P_counts




def generate_P_Clique_fast(P_clique, node_map, cfg, walk_type: str):
    """
    Generates transition matrices (P_steps) for hypergraph random walks.
    Optimized for CPU via Shared Memory, In-Worker Aggregation, and Fast Sampling.
    """
    experiment_type = 'Transition_Matrix_Generation'
    V = len(node_map)
    
    device = torch.device("cuda" if torch.cuda.is_available() else 
                          "mps" if torch.backends.mps.is_available() else "cpu")
    
    try:
        K = cfg['experiments'][experiment_type]['params']['walk_length']
        N_walks = cfg['experiments'][experiment_type]['params']['N_walks']
    except KeyError as e:
        raise KeyError(f"Missing required configuration key: {e}")

    if walk_type == 'C':
        target_func = simulate_random_walks_clique_fast
    else:
        raise ValueError(f"Invalid walk_type '{walk_type}'. Must be 'NL' or 'L'.")

    n_workers = max(1, os.cpu_count() or 1)
    n_tasks = n_workers * 2  # Less tasks needed since workers are fast and don't memory-choke
    
    walks_per_task = [N_walks // n_tasks] * n_tasks
    for i in range(N_walks % n_tasks):
        walks_per_task[i] += 1
    walks_per_task = [n for n in walks_per_task if n > 0]

    base_seed = 42
    successful_trials = 0
    
    # We will aggregate the raw counts here
    total_P_counts = np.zeros((K, V, V), dtype=np.uint64)

    print(f"Distributing {N_walks} walks across {n_workers} workers...")
    
    with ProcessPoolExecutor(max_workers=n_workers) as executor:
        futures = []
        for i, n_i in enumerate(walks_per_task):
            seed = None if base_seed is None else base_seed + 9973 * i
            
            futures.append(
                executor.submit(
                    target_func,
                    P_clique,
                    K=K,
                    N=n_i,
                    seed=seed
                )
            )

        for future in as_completed(futures):
            try:
                worker_P_counts = future.result()
                successful_trials += 1
                
                # Instantly merge the 3D matrices
                total_P_counts += worker_P_counts
                    
            except Exception as e:
                print(f"[ERROR] Worker failed during {walk_type} simulation: {e}")

    if successful_trials == 0:
        raise RuntimeError(f"All workers failed for walk_type '{walk_type}'.")

    # Final Probability Normalization (Divide by total N)
    P_clique = (total_P_counts / float(N_walks)).astype(np.float64)
    
    # Clear device memory if necessary
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    elif torch.backends.mps.is_available():
        torch.mps.empty_cache()
        
    return P_clique


def simulate_random_walks_clique_fast(P_clique, K, N, seed=None):
    """
    Highly optimized worker that tracks distributions directly in-place
    for a standard memoryless Markovian node-to-node random walk.
    
    Parameters:
    -----------
    P_clique : np.ndarray or torch.Tensor (V, V)
        The static row-stochastic transition matrix of the Clique expansion.
    K : int
        Maximum walk length.
    N : int
        Number of walks per node.
    seed : int, optional
        Random seed for reproducibility.
        
    Returns:
    --------
    P_counts : np.ndarray (K, V, V)
        Raw hit counts for the simulated Markov chain.
    """
    if torch.is_tensor(P_clique):
        P_clique = P_clique.cpu().numpy()
        
    rng = np.random.default_rng(seed)
    V = P_clique.shape[0]

    # Pre-allocate counting matrix
    P_counts = np.zeros((K, V, V), dtype=np.uint32)

    # -------- FAST PRECOMPUTE: Cumulative Probabilities --------
    # For a standard Markov chain, we isolate the non-zero transitions
    # directly from the static pairwise matrix.
    neighbors = [[] for _ in range(V)]
    p_trans_cumsum = [[] for _ in range(V)]

    for v in range(V):
        # Identify valid neighbors (non-zero probability)
        neigh_v = np.flatnonzero(P_clique[v, :] > 0)
        neighbors[v] = neigh_v
        
        # Extract and verify probabilities
        probs = P_clique[v, neigh_v].astype(float)
        s = probs.sum()
        
        # Strict normalization guard
        if s > 0:
            probs = probs / s 
        else:
            probs = np.full(neigh_v.size, 1.0 / neigh_v.size)
            
        # Store cumsum for O(log d) sampling
        p_trans_cumsum[v] = np.cumsum(probs)

    # -------- FAST SIMULATION LOOP --------
    for v0 in range(V):
        for _ in range(N):
            current_vertex = v0

            for step in range(K):
                # 1. Memoryless Node Draw
                neigh = neighbors[current_vertex]
                cum_probs = p_trans_cumsum[current_vertex]
                
                # O(log d) fast draw
                idx = np.searchsorted(cum_probs, rng.random())
                idx = min(idx, len(neigh) - 1) # Clamp against rare float boundary issues
                
                current_vertex = neigh[idx]

                # 2. Aggregation (Directly increment matrix)
                P_counts[step, v0, current_vertex] += 1

    return P_counts



def simulate_random_walks_clique_fast(P_clique, K, N, seed=None):
    """
    Highly optimized worker that tracks distributions directly in-place
    for a standard memoryless Markovian node-to-node random walk.
    
    Parameters:
    -----------
    P_clique : np.ndarray or torch.Tensor (V, V)
        The static row-stochastic transition matrix of the Clique expansion.
    K : int
        Maximum walk length.
    N : int
        Number of walks per node.
    seed : int, optional
        Random seed for reproducibility.
        
    Returns:
    --------
    P_counts : np.ndarray (K, V, V)
        Raw hit counts for the simulated Markov chain.
    """
    if torch.is_tensor(P_clique):
        P_clique = P_clique.cpu().numpy()
        
    rng = np.random.default_rng(seed)
    V = P_clique.shape[0]

    # Pre-allocate counting matrix
    P_counts = np.zeros((K, V, V), dtype=np.uint32)

    # -------- FAST PRECOMPUTE: Cumulative Probabilities --------
    # For a standard Markov chain, we isolate the non-zero transitions
    # directly from the static pairwise matrix.
    neighbors = [[] for _ in range(V)]
    p_trans_cumsum = [[] for _ in range(V)]

    for v in range(V):
        # Identify valid neighbors (non-zero probability)
        neigh_v = np.flatnonzero(P_clique[v, :] > 0)
        neighbors[v] = neigh_v
        
        # Extract and verify probabilities
        probs = P_clique[v, neigh_v].astype(float)
        s = probs.sum()
        
        # Strict normalization guard
        if s > 0:
            probs = probs / s 
        else:
            probs = np.full(neigh_v.size, 1.0 / neigh_v.size)
            
        # Store cumsum for O(log d) sampling
        p_trans_cumsum[v] = np.cumsum(probs)

    # -------- FAST SIMULATION LOOP --------
    for v0 in range(V):
        for _ in range(N):
            current_vertex = v0

            for step in range(K):
                # 1. Memoryless Node Draw
                neigh = neighbors[current_vertex]
                cum_probs = p_trans_cumsum[current_vertex]
                
                # O(log d) fast draw
                idx = np.searchsorted(cum_probs, rng.random())
                idx = min(idx, len(neigh) - 1) # Clamp against rare float boundary issues
                
                current_vertex = neigh[idx]

                # 2. Aggregation (Directly increment matrix)
                P_counts[step, v0, current_vertex] += 1

    return P_counts


def true_params_from_RW(W, R, p_stay):
    """
    Constructs ground truth S, B, T from incidence matrices W, R and
    a persistence parameter p_stay, ready to be used directly in
    simulate_random_walks_hyperwalk_fast_trajectories(S, B, T, V, K, N).
    
    S[v,e] = P(e|v)  — row-normalized W
    B[e,v] = P(v|e)  — row-normalized R
    T[e,e'] = p_stay * 1{e=e'} + (1-p_stay) * (1/E)   — uniform redraw on non-stay
    
    Parameters
    ----------
    W : (V, E) array — vertex-edge incidence weights
    R : (E, V) array — edge-vertex membership weights
    p_stay : float in [0,1] — probability of staying on the same edge
    
    Returns
    -------
    S, B, T : ground truth parameters
    """
    if torch.is_tensor(W): W = W.cpu().numpy()
    if torch.is_tensor(R): R = R.cpu().numpy()

    W = np.asarray(W, dtype=np.float64)
    R = np.asarray(R, dtype=np.float64)

    V, E = W.shape

    # ── S[v,e] = P(e|v) — row-normalize W, uniform fallback for zero rows ──
    S = np.zeros((V, E), dtype=np.float64)
    for v in range(V):
        row_sum = W[v, :].sum()
        S[v, :] = W[v, :] / row_sum if row_sum > 0 else np.ones(E) / E

    # ── B[e,v] = P(v|e) — row-normalize R, uniform fallback for zero rows ──
    B = np.zeros((E, V), dtype=np.float64)
    for e in range(E):
        row_sum = R[e, :].sum()
        B[e, :] = R[e, :] / row_sum if row_sum > 0 else np.ones(V) / V

    # ── T[e,e'] = p_stay * 1{e=e'} + (1-p_stay) * uniform redraw ──
    T = p_stay * np.eye(E) + (1.0 - p_stay) * np.ones((E, E)) / E
    T = T / T.sum(axis=1, keepdims=True)   # numerical safety

    return S, B, T