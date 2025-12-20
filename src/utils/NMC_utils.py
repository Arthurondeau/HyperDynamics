import numpy as np
from collections import defaultdict
import random
import matplotlib.pyplot as plt
import multiprocessing as mp
from tqdm.auto import tqdm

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


                keep_edge = False # always reset keep_edge to False, as we want to pick a new edge each time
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
