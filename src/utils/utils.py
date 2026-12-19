import numpy as np

def is_row_stochastic(P, atol=1e-10):
    P = np.asarray(P, dtype=float)
    if (P < -atol).any():
        return False
    rowsum = P.sum(axis=1)
    return np.allclose(rowsum, 1.0, atol=atol)

def _safe_row_normalize(X, *, axis=1):
    """
    Row-normalize (axis=1) or column-normalize (axis=0) X safely.
    Returns (Y, mask) where mask marks rows/cols that had positive sum.
    """
    X = np.asarray(X, dtype=float)

    if axis == 1:
        sums = X.sum(axis=1, keepdims=True)        # shape (n,1)
        Y = np.zeros_like(X, dtype=float)
        np.divide(X, sums, out=Y, where=(sums > 0))  # broadcast-safe
        mask = (sums > 0).squeeze(axis=1)          # shape (n,)
        return Y, mask

    elif axis == 0:
        sums = X.sum(axis=0, keepdims=True)        # shape (1,m)
        Y = np.zeros_like(X, dtype=float)
        np.divide(X, sums, out=Y, where=(sums > 0))
        mask = (sums > 0).squeeze(axis=0)          # shape (m,)
        return Y, mask

    else:
        raise ValueError("axis must be 0 (cols) or 1 (rows)")

def random_walk_P_from_hyperedges(
    hyperedges,
    node_map,
    edge_map,
    cfg,
    *,
    rng=None,                    # pass np.random.Generator for reproducibility
    check_stochasticity=False,
    jitter_R=False               # if True, add tiny deterministic jitter to R via rng
):
    """
    Build R (|E| x |V|), W (|V| x |E|), then P = (D_V^{-1} W) (D_E^{-1} R) = W_norm @ R_norm.

    - Uses `edge_map[frozenset(hyperedge)]` (no enumerate) for ALL datasets.
    - Uses `node_map.get(node)` with clear errors if maps are misaligned (when required).
    - Uses `rng` (np.random.Generator) for all randomness; default is deterministic.
    - Optional `jitter_R` adds tiny ±1e-3 noise to R entries to break exact ties safely.
    """
    if rng is None:
        rng = np.random.default_rng(0)  # deterministic default

    m = len(hyperedges)
    n = len(node_map)

    R = np.zeros((m, n), dtype=float)
    W = np.zeros((n, m), dtype=float)

    ds = cfg.networks.dataset_name
    W_type = cfg.networks.EDVW_params.W_type
    R_synthetic_type = cfg.networks.EDVW_params.R_synth_type
    
    def _w_fill(idx_v, idx_e, size_ref):
        if W_type == 'random_uniform':
            W[idx_v, idx_e] = rng.uniform(0.0, 1.0)
        elif W_type == 'uniform':
            W[idx_v, idx_e] = 1.0
        elif W_type == 'size_ratio':
            W[idx_v, idx_e] = float(size_ref)
        else:
            raise ValueError(f"Unknown W_type='{W_type}'")


    # 0. Initialize a local deterministic RNG specific to this task
    # This isolates R generation from any other random state in the program.
    local_rng = np.random.default_rng(cfg.networks.EDVW_params.R_synth_seed)
    
    # 1. Sort hyperedges to ensure strict iteration order
    # We sort by the content of the edge (sorted tuple of strings) to guarantee stability.
    # Without this, 'set' iteration order varies between runs.
    sorted_edges = sorted(hyperedges, key=lambda e: tuple(sorted(e, key=str)))

    for hyperedge in sorted_edges:
        if len(hyperedge) ==1:
            raise ValueError("Singleton edge")
        # Get the edge index consistent with the map
        fkey = frozenset(hyperedge)
        edge_idx = edge_map.get(fkey)
        if edge_idx is None:
            raise KeyError("edge_map missing hyperedge key; maps are misaligned.")

        # 2. Iterate over nodes in the hyperedge in a DETERMINISTIC order
        # Sorting nodes ensures that 'base' values are assigned consistently.
        for entity in sorted(hyperedge, key=str):
            idx = node_map.get(entity)
            if idx is None:
                raise ValueError("Mismatched node index")
            
            # 3. Determine 'base' using the deterministic local_rng
            while True:
                if R_synthetic_type == 'normal':
                    # centered at 1.5 with enough spread to cover 1.0-2.0 range
                    base = float(local_rng.normal(loc=1.0, scale=0.25))
                    
                elif R_synthetic_type == 'uniform':
                    # Randomly spread between 1.0 and 2.0
                    base = float(local_rng.uniform(1.0, 2.0))
                    
                elif R_synthetic_type == 'bimodal':
                    # Randomly snap to either 1.0 or 2.0 with tiny jitter
                    choice = float(local_rng.choice([1.0, 2.0])) 
                    jitter = float(local_rng.uniform(-0.05, 0.05))
                    base = choice + jitter
                
                elif R_synthetic_type == 'indep':
                    base = 1.0
            
                else:
                    # Default fallback
                    base = 1.0
                
                # EXIT CONDITION: Only break if base is non-negative
                # (I included > 0.0 to also prevent the 'Invalid weighting' 0.0 case)
                if base > 0.0:
                    break

            R[edge_idx, idx] = base
            
            # 5. Sync W using the exact same indices
            _w_fill(idx, edge_idx, size_ref=len(hyperedge))


    ## Check is no singleton 
    print('Checking with dummy test')
    if np.any(np.sum(R>0, axis=1) == 1):
        raise ValueError('Singleton edge detected in R matrix. Each edge must connect at least 2 nodes.')
        
    print(f"Constructed R and W matrices for dataset '{ds}' with shapes R:{R.shape}, W:{W.shape}")
    print('Normalizing to get transition matrix P...')
    # ----------- Normalize & build P -----------
    Wnorm, wmask = _safe_row_normalize(W, axis=1)   # D_V^{-1} W
    Rnorm, rmask = _safe_row_normalize(R, axis=1)   # D_E^{-1} R
    
    if not np.all(wmask):
        bad = np.where(~wmask)[0]
        print(f"[warn] {bad.size} vertex row(s) in W sum to 0; left as zeros.")
    if not np.all(rmask):
        bad = np.where(~rmask)[0]
        print(f"[warn] {bad.size} edge row(s) in R sum to 0; left as zeros.")

    P = Wnorm @ Rnorm 

    if check_stochasticity:
        try:
            ok, info = is_row_stochastic(P, tol=1e-10, allow_zero_rows=False, clip_tiny_negatives=True)  # type: ignore
            if not ok:
                raise ValueError(
                    f"P not row-stochastic (reason={info.get('reason')}, "
                    f"shape={info['shape']}, neg={info['negative_count']}, "
                    f"zero_rows={info['zero_row_count']}, bad_rows={len(info['bad_sum_rows'])}, "
                    f"max_dev={info['max_sum_deviation']:.2e})"
                )
        except TypeError:
            # Fallback to simple form you also use
            if not is_row_stochastic(P, tol=1e-10):  # type: ignore
                raise ValueError("Transition matrix P is not row-stochastic (rows must sum to 1).")

    return P, R, W