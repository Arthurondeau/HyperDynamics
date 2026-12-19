import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from typing import Any, NamedTuple, Optional
import numpy as np
import torch



class GeneratedTrajectories(NamedTuple):
    trajectories: Any
    S: Optional[Any] = None   # (|V|, |E|)  P(e | v)
    B: Optional[Any] = None   # (|E|, |V|)  P(v | e)
    T: Optional[Any] = None   # (|E|, |E|)  proposal kernel


def generate_trajectories(
    W, R, *,
    walk_type,            # "NMC" or "mc2"
    p_stay,
    walk_length,          # steps after v_0 (the K of your calls)
    N_walks,
    V=None,               # NMC only: number of starting vertices (default: all rows of W)
    node_map=None,        # mc2 only
    cfg=None,             # mc2 only
    seed=None,
):
    """Single entry point for synthetic trajectory generation.

    "NMC": S, B, T are built from (W, R, p_stay) and the trajectories are sampled
           exactly from that kernel; the same S, B, T are returned as ground truth.
    "mc2": second-order walk via generate_trajectories_fast; S, B, T are None.
    """
    wt = str(walk_type).strip().lower()

    if wt == "nmc":
        S, B, T = true_params_from_RW(W, R, p_stay)
        n_start = W.shape[0] if V is None else V
        traj = generate_trajectories_from_STB(
            S, B, T, n_start, K=walk_length, N=N_walks, seed=seed
        )
        print(f"Generated {len(traj)} trajectories of length {walk_length + 1} for walk_type='{walk_type}'")
        return GeneratedTrajectories(traj, S, B, T)

    if wt == "mc2":
        if node_map is None or cfg is None:
            raise ValueError("walk_type='mc2' requires node_map and cfg.")
        traj = generate_trajectories_fast(
            W, R, N_walks, walk_length, node_map, cfg, walk_type, p_stay, seed
        )
        print(f"Generated {len(traj)} trajectories of length {walk_length + 1} for walk_type='{walk_type}'")
        return GeneratedTrajectories(traj)

    raise ValueError(f"Unknown walk_type={walk_type!r}; expected 'NMC' or 'mc2'.")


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
 
    if walk_type != "mc2":
        raise ValueError(
            f"generate_trajectories_fast only handles walk_type='mc2' (got {walk_type!r}); "
            "'NMC' is sampled directly by generate_trajectories_from_STB."
        )
    target_func = simulate_random_walks_mc2_synthetic_trajectories
 
    if seed is None:
        # every worker builds the process from `seed`: it must be ONE common value, not one per worker
        seed = int(np.random.SeedSequence().entropy % (2 ** 32))
        print(f"[mc2] seed=None -> process seed drawn once: {seed}")
 
    n_workers = max(1, os.cpu_count() or 1)
    n_tasks = n_workers * 2  
    
    walks_per_task = [N_walks // n_tasks] * n_tasks
    for i in range(N_walks % n_tasks):
        walks_per_task[i] += 1
    walks_per_task = [n for n in walks_per_task if n > 0]
    successful_trials = 0
    
    # We will aggregate the trajectories here, in TASK order (not completion order), so that the
    # same seed always gives the same trajectories in the same order.
    all_worker_trajectories = {}
 
    print(f"Distributing {N_walks} walks across {n_workers} workers...")
    
    with ProcessPoolExecutor(max_workers=n_workers) as executor:
        futures = {}
        for i, n_i in enumerate(walks_per_task):
            fut = executor.submit(
                target_func,
                W_tensor, R_tensor, V,
                K=K,
                N=n_i,
                p_stay=p_stay,
                seed=seed,       # same for all tasks: defines the process
                stream=i,        # different per task: own sampling stream
            )
            futures[fut] = i
 
        for future in as_completed(futures):
            try:
                worker_trajectories = future.result()
                successful_trials += 1
                
                # Keep the worker's trajectories under its task index
                all_worker_trajectories[futures[future]] = worker_trajectories
                    
            except Exception as e:
                print(f"[ERROR] Worker failed during {walk_type} simulation: {e}")
 
    if successful_trials == 0:
        raise RuntimeError(f"All workers failed for walk_type '{walk_type}'.")
 
    # Stack all results into one massive 2D array
    final_trajectories_2d = np.concatenate([all_worker_trajectories[i] for i in sorted(all_worker_trajectories)], axis=0)
    
    # PyEMMA expects a list of 1D numpy arrays for its 'dtrajs' argument
    pyemma_dtrajs = list(final_trajectories_2d)
    
    # Clear device memory if necessary
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    elif torch.backends.mps.is_available():
        torch.mps.empty_cache()
        
    return pyemma_dtrajs 

def simulate_random_walks_mc2_synthetic_trajectories(W, R, V, K, N, p_stay, seed=None, stream=0):
    """
    Highly optimized worker that strictly enforces a synthetic 2nd-order Markov process.
    Replaces hyperedge 'sticky' dynamics with a purely temporal memory tensor.
    Returns a 2D numpy array of shape (V * N, K + 1).
 
    `seed` defines the PROCESS (P1, P2): it must be the same in every worker, so that all workers
    sample from the same process.  `stream` selects the worker's own SAMPLING stream: same seed +
    different streams = different trajectories from that one process.  (Before, every worker used
    the same seed for both, so all workers drew the very same trajectories.)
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
 
    # The process is now fixed. From here on, draw from an independent stream per task.
    rng = np.random.default_rng(None if seed is None else [int(seed), 1 + int(stream)])
 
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