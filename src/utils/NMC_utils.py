import numpy as np
from collections import defaultdict
import random
def simulate_random_walks_hypergraph(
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

    total_walks = V * N
    pbar = _tqdm(total=total_walks, desc=desc, unit="walk")

    for v0 in range(V):
        for _ in range(N):
            path = [v0]
            current_vertex = v0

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
                """
                keep_edge = (rng.random() < 0.5)
                if not keep_edge:
                    current_edge = None
                """
                # Choose to stay in current edge with probability proportional to the number of vertices in the edge minus 2
                keep_edge = True if random.random() < (len(vertices_in_edge[current_edge])-2)/len(vertices_in_edge[current_edge]) else False
                if not keep_edge:
                    current_edge = None
                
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
    P_steps : np.ndarray, shape (K+1, V, V)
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
        # Sanity: all paths should start at i; if not, ignore or fix
        # (optional) assert np.all(arr[:, 0] == i)

        N_i = arr.shape[0]
        for t in range(1, K + 1):
            # endpoints at step t for start i
            col = arr[:, t]
            counts = np.bincount(col, minlength=V)
            P_steps[t, i, :] = counts / float(N_i)

    return P_steps


def score_matrix_NMC_RW(
    P_steps: np.ndarray,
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

    S = np.zeros(P_steps.shape[0], dtype=float)
    K = P_steps.shape[0] - 1  # number of steps (K+1 in P_steps)
    Pk = np.sum(P_steps[1:, :, :], axis=0)  # sum over t=1..K
    S = Pk + Pk.T  # symmetrize
    S = S / K
    return S