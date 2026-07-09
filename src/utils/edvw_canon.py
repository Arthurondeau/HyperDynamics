# edvw_canon.py
from __future__ import annotations
from typing import Iterable, List, Tuple, Dict, Any
import numpy as np

# ---------- Canonical sort keys ----------
def stable_key_node(x: Any) -> Tuple[str, str]:
    # Works across mixed types. Sorts by type name then by str().
    return (type(x).__name__, str(x))

def stable_key_edge(edge: Iterable[Any]) -> Tuple[int, Tuple[str, ...]]:
    # Sort vertices inside, then sort edges by (size, tuple-of-node-strings)
    inner = tuple(sorted(map(str, edge)))
    return (len(inner), inner)

# ---------- Canonicalize Eo / Em ----------
def canonicalize_edge_list(edges: Iterable[Iterable[Any]]) -> List[Tuple[Any, ...]]:
    """
    Return a list of edges as tuples of original node-objects
    but ordered canonically: nodes sorted inside edge (by str), edges sorted by stable_key_edge.
    """
    # normalize: sort nodes inside each edge (by str), but keep original objects
    norm = [tuple(sorted(edge, key=lambda z: str(z))) for edge in edges]
    norm.sort(key=stable_key_edge)
    return norm

def canonical_nodes_from_edges(edges: Iterable[Iterable[Any]]) -> List[Any]:
    """
    Build the node list *directly from Eo/Em*, not from xgi.Heo.nodes.
    Canonical order via stable_key_node.
    """
    node_set = set()
    for e in edges:
        for v in e:
            node_set.add(v)
    nodes = sorted(node_set, key=stable_key_node)
    return nodes

# ---------- Canonical maps ----------
def build_maps(Eo: Iterable[Iterable[Any]]) -> Tuple[Dict[frozenset, int], Dict[Any, int]]:
    """
    Build (edge_map, node_map) deterministically from Eo.
    edge_map key is frozenset(edge), value is row index (0..|E|-1).
    node_map key is node object, value is col index (0..|V|-1).
    """
    Eo_canon = canonicalize_edge_list(Eo)
    nodes = canonical_nodes_from_edges(Eo_canon)
    edge_map = {frozenset(e): i for i, e in enumerate(Eo_canon)}
    node_map = {v: i for i, v in enumerate(nodes)}
    return edge_map, node_map

# ---------- Canonical RNG ----------
def canonical_rng(cfg) -> np.random.Generator:
    """
    Single source of truth for EDVW randomness.
    Pulls a seed from cfg if present, falls back to a constant.
    """
    # Prefer a dedicated EDVW seed if provided
    try:
        seed = int(cfg['experiments']['Transition_Matrix_Generation']['params']['EDVW_uniform_seed'])
    except Exception:
        try:
            seed = int(cfg['experiments'][cfg['experiments']['experiment_type']]['params']['EDVW_uniform_seed'])
        except Exception:
            seed = 12345  # hard fallback
    return np.random.default_rng(seed)
