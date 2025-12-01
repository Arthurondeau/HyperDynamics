from __future__ import annotations
import numpy as np
import itertools
from typing import Any, Iterable, Mapping, Sequence, List, Dict, Tuple, Optional

# ---------------------------
# Quick diagnostic utilities
# ---------------------------
def diag_step_signal(Eo, S_steps, node_map, K_range=None, pairwise="ordered", agg="mean",
                     n_probe_negs=200, seed=0) -> Dict[str, float]:
    """
    Compute basic separability diagnostics between true and random edges:
      - mean L2 distance between s(true) and s(neg)
      - per-step variance across all s(true)
    If these are ~0, your loss will stay flat no matter the optimizer.
    """
    rng = np.random.default_rng(seed)
    # steps selection
    K_total = len(S_steps)
    K_idx = np.arange(K_total, dtype=int) if K_range is None else np.array([k-1 for k in K_range], int)
    K_use = len(K_idx)

    # helpers
    def _pairs(h: Sequence[Any]):
        idxs = [node_map[u] for u in h]
        if pairwise == "ordered":
            for i in idxs:
                for j in idxs:
                    if i != j:
                        yield i, j
        else:
            for i, j in itertools.combinations(idxs, 2):
                yield i, j

    def _agg(vals: np.ndarray) -> float:
        if vals.size == 0: return 0.0
        if agg == "mean":   return float(vals.mean())
        if agg == "sum":    return float(vals.sum())
        if agg == "median": return float(np.median(vals))
        raise ValueError

    def s_vec(h):
        ps = list(_pairs(h))
        if not ps: return np.zeros(K_use)
        out = np.empty(K_use)
        for t,k in enumerate(K_idx):
            M = S_steps[k]
            vals = np.fromiter((M[i,j] for (i,j) in ps), dtype=float, count=len(ps))
            out[t] = _agg(vals)
        return out

    Eo_list = [tuple(e) for e in Eo]
    Vpool = list(node_map.keys())
    # true vectors
    S_true = np.vstack([s_vec(e) for e in Eo_list])
    # random negatives of matching sizes
    S_neg = []
    for _ in range(min(n_probe_negs, len(Eo_list))):
        e = Eo_list[rng.integers(len(Eo_list))]
        k = len(e)
        g = tuple(rng.choice(Vpool, size=k, replace=False))
        S_neg.append(s_vec(g))
    S_neg = np.vstack(S_neg) if S_neg else np.zeros_like(S_true[:1])

    # distances
    d = []
    for e in Eo_list[:len(S_neg)]:
        s_t = s_vec(e)
        s_g = S_neg[len(d)]
        d.append(np.linalg.norm(s_t - s_g))
    d = np.array(d) if d else np.array([0.0])

    return {
        "mean_l2_true_vs_rand": float(d.mean()),
        "step_var_mean_true": float(np.var(S_true, axis=0).mean()) if len(S_true) else 0.0,
        "K_use": int(K_use),
        "n_true": int(len(S_true)),
        "n_neg_probe": int(len(S_neg)),
    }


# ---------------------------------------
# Consistency-aware linear ranking trainer
# ---------------------------------------
def train_hyperedge_predictor_consistency(
    Eo: Iterable[Iterable[Any]],
    S_steps: Sequence[np.ndarray],           # (n x n) per step
    node_map: Mapping[Any, int],
    *,
    Vpool: Optional[Sequence[Any]] = None,   # full node universe; defaults to node_map keys
    K_range: Optional[Sequence[int]] = None, # steps to use (1-based)
    pairwise: str = "ordered",               # {"ordered","unordered"}
    agg: str = "mean",                       # {"mean","sum","median"}
    n_negatives: int = 64,                   # hard-negative draws per e/epoch
    neg_mode: str = "size_match",            # {"size_match","partial_replace"}
    neg_replacements: int = 1,               # only for partial_replace
    epochs: int = 200,
    lr: float = 0.1,
    l2: float = 1e-4,
    margin: float = 1.0,
    seed: int = 42,
    log_every: int = 1,
    progress: bool = True,
    live_plot: bool = False,
) -> Dict[str, Any]:
    """
    Learn non-negative weights over augmented features φ(h) = [ s(h),  -|Δs(h)|,  -|Δ²s(h)| ].
    This favors edges whose per-step profile is high AND consistent across steps.

    Optimizes hinge loss with hard-negative mining under simplex constraint on weights.
    Returns: {"weights", "history", "score_fn", "phi_fn", "blocks"}.
    """
    rng = np.random.default_rng(seed)

    # ---- steps
    K_total = len(S_steps)
    K_idx = np.arange(K_total, dtype=int) if K_range is None else np.array([k-1 for k in K_range], int)
    if np.any((K_idx < 0) | (K_idx >= K_total)):
        raise ValueError("K_range outside S_steps.")
    K = len(K_idx)
    if K < 2 and neg_mode == "partial_replace":
        # still fine, but Δ and Δ² will be empty
        pass

    # ---- helpers
    def _pairs(h: Sequence[Any]):
        idxs = [node_map[u] for u in h]
        if pairwise == "ordered":
            for i in idxs:
                for j in idxs:
                    if i != j:
                        yield i, j
        else:
            for i, j in itertools.combinations(idxs, 2):
                yield i, j

    def _agg(vals: np.ndarray) -> float:
        if vals.size == 0: return 0.0
        if agg == "mean":   return float(vals.mean())
        if agg == "sum":    return float(vals.sum())
        if agg == "median": return float(np.median(vals))
        raise ValueError

    def s_vec(h: Iterable[Any]) -> np.ndarray:
        ps = list(_pairs(list(h)))
        if not ps:
            return np.zeros(K)
        out = np.empty(K)
        for t,k in enumerate(K_idx):
            M = S_steps[k]
            vals = np.fromiter((M[i,j] for (i,j) in ps), dtype=float, count=len(ps))
            out[t] = _agg(vals)
        return out

    # Augmented features φ = [s, -|Δs|, -|Δ²s|] with per-block normalization for stability
    def make_phi(s: np.ndarray, stats=None):
        ds = np.diff(s) if s.size >= 2 else np.array([])
        d2 = np.diff(ds) if ds.size >= 2 else np.array([])
        blocks = [s, -np.abs(ds), -np.abs(d2)]
        if stats is None:
            # fit stats
            fitted = []
            out = []
            for b in blocks:
                if b.size == 0:
                    fitted.append((0.0, 1.0))
                    continue
                mu = float(b.mean())
                sigma = float(b.std()) if b.std() > 1e-12 else 1.0
                out.append((b - mu) / sigma)
                fitted.append((mu, sigma))
            return np.concatenate(out) if out else np.array([]), fitted
        else:
            out = []
            for b, (mu, sigma) in zip(blocks, stats):
                if b.size == 0: continue
                out.append((b - mu) / (sigma if sigma > 1e-12 else 1.0))
            return np.concatenate(out) if out else np.array([])

    # ---- fit normalization on a small mix of true + random edges
    Eo_list = [tuple(e) for e in Eo]
    if Vpool is None:
        Vpool = list(node_map.keys())
    Vpool = list(Vpool)
    if not Vpool:
        raise ValueError("Empty Vpool.")

    def sample_rand_edge_like(e: Tuple[Any, ...]) -> Tuple[Any, ...]:
        k = len(e)
        # pure random of same size
        return tuple(rng.choice(Vpool, size=k, replace=False))

    probe = Eo_list[:min(256, len(Eo_list))]
    probe_rand = [sample_rand_edge_like(e) for e in probe]
    S_probe = [s_vec(e) for e in (probe + probe_rand)]
    _, phi_stats = make_phi(S_probe[0], stats=None) if S_probe else (np.array([]), [])
    # guard: if there was no data (edge size=1 and K<2), still proceed

    # Precompute φ(true)
    Phi_true = [make_phi(s_vec(e), stats=phi_stats) for e in Eo_list]
    d_dim = Phi_true[0].size if Phi_true and Phi_true[0].size else (K + max(0, K-1) + max(0, K-2))
    if d_dim == 0:
        raise ValueError("Augmented feature dimension is 0. Need K>=1 and non-empty edges.")

    # ---- negatives
    def sample_negative(e: Tuple[Any, ...]) -> Tuple[Any, ...]:
        if neg_mode == "size_match":
            return sample_rand_edge_like(e)
        elif neg_mode == "partial_replace":
            e_set = set(e)
            k = len(e)
            r = min(max(1, neg_replacements), k)
            pos = rng.choice(k, size=r, replace=False)
            pool = list(set(Vpool) - e_set)
            if len(pool) < r:
                return sample_rand_edge_like(e)
            repl = list(rng.choice(pool, size=r, replace=False))
            out = list(e)
            for j, v in zip(pos, repl): out[j] = v
            return tuple(out)
        else:
            raise ValueError("neg_mode must be 'size_match' or 'partial_replace'.")

    # ---- simplex projection
    def project_to_simplex(v: np.ndarray) -> np.ndarray:
        u = np.sort(v)[::-1]
        cssv = np.cumsum(u)
        rho_idx = np.nonzero(u * (np.arange(1, v.size + 1)) > (cssv - 1))[0]
        rho = rho_idx[-1] if rho_idx.size else 0
        theta = (cssv[rho] - 1.0) / (rho + 1)
        w = np.maximum(v - theta, 0.0)
        s = w.sum()
        return w / s if s > 0 else np.full_like(w, 1.0 / w.size)

    # ---- init
    w = np.ones(d_dim) / d_dim
    history: List[Dict[str, float]] = []

    # live plot
    if live_plot:
        import matplotlib.pyplot as plt
        plt.ion()
        fig, ax = plt.subplots(figsize=(7,4.2))
        (loss_line,) = ax.plot([], [], label="Loss")
        (margin_line,) = ax.plot([], [], label="Avg margin")
        ax.set_xlabel("Epoch"); ax.set_title("Training evolution (consistency-aware)")
        ax.legend(); fig.tight_layout()

    # progress
    if progress:
        try:
            from tqdm.auto import tqdm as _tqdm
        except Exception:
            _tqdm = lambda x, **k: x
        pbar = _tqdm(range(1, epochs+1), desc="Training w", leave=True)
    else:
        pbar = range(1, epochs+1)

    m = len(Eo_list)
    for ep in pbar:
        grad = np.zeros_like(w)
        tot_loss = 0.0
        tot_margin = 0.0
        active = 0

        for e, phi_t in zip(Eo_list, Phi_true):
            # mine a hard negative on φ
            best_val = -np.inf
            phi_best = None
            for _ in range(n_negatives):
                g = sample_negative(e)
                phi_g = make_phi(s_vec(g), stats=phi_stats)
                val = float(w @ phi_g)
                if val > best_val:
                    best_val, phi_best = val, phi_g
            dphi = phi_t - phi_best
            margin_val = float(w @ dphi)
            loss = max(0.0, margin - margin_val)

            tot_loss += loss
            tot_margin += margin_val
            if loss > 0:
                grad -= dphi
                active += 1

        # regularize and step
        grad += 2.0 * l2 * w
        w = w - (lr / max(1, m)) * grad
        w = project_to_simplex(w)

        if ep % log_every == 0:
            metrics = {
                "epoch": ep,
                "loss": tot_loss / max(1, m),
                "avg_margin": tot_margin / max(1, m),
                "active_frac": active / max(1, m),
                "lr": lr,
            }
            history.append(metrics)
            if progress and hasattr(pbar, "set_postfix"):
                pbar.set_postfix({k: f"{v:.4f}" if isinstance(v, float) else v for k,v in metrics.items()})
            if live_plot:
                import matplotlib.pyplot as plt
                ep_x = np.array([h["epoch"] for h in history], int)
                yL = np.array([h["loss"] for h in history], float)
                yM = np.array([h["avg_margin"] for h in history], float)
                loss_line.set_data(ep_x, yL);  margin_line.set_data(ep_x, yM)
                ax.relim(); ax.autoscale_view()
                fig.canvas.draw(); fig.canvas.flush_events(); plt.pause(0.001)

    if progress and hasattr(pbar, "close"):
        try: pbar.close()
        except Exception: pass
    if live_plot:
        import matplotlib.pyplot as plt
        plt.ioff()

    # blocks info to interpret weights
    blocks = {
        "level": slice(0, K),
        "slope": slice(K, K + max(0, K-1)),
        "curvature": slice(K + max(0, K-1), None),
    }

    def phi_fn(h: Iterable[Any]) -> np.ndarray:
        return make_phi(s_vec(h), stats=phi_stats)

    def score_fn(h: Iterable[Any]) -> float:
        return float(w @ phi_fn(h))

    return {"weights": w, "history": history, "score_fn": score_fn, "phi_fn": phi_fn, "blocks": blocks}
