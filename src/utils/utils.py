import numpy as np
import xgi
import random
from pprint import pprint

import numpy as np
import scipy.optimize
import scipy.stats
from sqlalchemy import create_engine, inspect
import pandas as pd
import os 
from datasets import load_dataset
from scipy.stats import mannwhitneyu
import scipy.sparse as sp
from typing import Union, Tuple
from tqdm import tqdm
from src.utils.MC_utils import is_row_stochastic
from collections import Counter, defaultdict
import itertools
import warnings

def EDVW_vertex_weights(H: xgi.Hypergraph, R_type: str) -> np.ndarray:
    """
    Compute the vertex weight matrix R for the EDVW hypergraph based on work by
    U Chitra, B Raphael, "Random walks on hypergraphs with edge-dependent vertex weights" 2019. 
    This function calculates a matrix `R` where each entry represents the weight of a vertex
    in a specific hyperedge. The weights are generated based on the specified distribution type.

    Parameters:
    -----------
    H : xgi.Hypergraph
        The input hypergraph, represented as an XGI hypergraph object.
    R_type : str
        The type of distribution to use for generating weights. Currently, only 'normal'
        distribution is supported.

    Returns:
    --------
    numpy.ndarray
        A 2D matrix `R` of shape (M, N), where `M` is the number of hyperedges and `N` is the
        number of nodes. Each entry `R[i, j]` represents the weight of node `j` in hyperedge `i`.

    Notes:
    ------
    - The weights are generated using a normal distribution with mean 0.5 and standard
      deviation 0.1.
    - If a node does not belong to a hyperedge, its weight in that hyperedge is set to 0.
    """
    R = np.zeros((len(H.edges), len(H.nodes)))

    if R_type == 'normal':
        for i, edge in enumerate(H.edges):
            for node in H.edges.members(edge):
                R[i, node] = np.random.normal(0.5, 0.1)

    return R


def Hyperedge_weights(H:object,W_weights_type:str,order:int)-> np.ndarray:
    """
    Compute the hyperedge weight matrix W for the hypergraph.
    This function calculates a matrix `W` where each entry represents the weight of a node
    in a specific hyperedge. The weights are generated based on the specified distribution type.

    Parameters:
    -----------
    H : xgi.Hypergraph
        The input hypergraph, represented as an XGI hypergraph object.
    W_weights_type : str
        The type of distribution to use for generating weights. Currently, only 'normal'
        distribution is supported.
    order : int
        The order of the hypergraph (not currently used in the function).

    Returns:
    --------
    numpy.ndarray
        A 2D matrix `W` of shape (N, M), where `N` is the number of nodes and `M` is the
        number of hyperedges. Each entry `W[i, j]` represents the weight of node `i` in
        hyperedge `j`.

    Notes:
    ------
    - The weights are generated using a normal distribution with mean 0.5 and standard
      deviation 0.1.
    - If a node does not belong to a hyperedge, its weight in that hyperedge is set to 0.
    """
    ## Initialize the weight matrix (default is zero is a node doesn't belong to a hyperedge)
    W = np.zeros((len(H.nodes), len(H.edges)))

    for edge in H.edges:
        if W_weights_type == 'normal':
            weight = np.random.normal(0.5, 0.1)
            H.edges[edge]['weight'] = weight
            for node in H.edges.members(edge):
                    W[node,edge] = weight #Common weight for all nodes in the hyperedge

    return W

def lambda_normal_weights(node:int,edge:int,H:xgi.hypergraph)-> float:
    """
    Computes the lambda normal weights for the hypergraph based on the given network configuration.

    Args:
        node (int): Node index.
        edge (int): Edge index.
        H (XGI hypergraph object): Hypergraph input.
    Returns:
        weight: Weight for the (node,hyperedge).
    """

    weight = np.random.normal(0.5, 0.1, size=(node, edge))
    return weight

def compute_gh_adj(R:np.ndarray, W:np.ndarray)-> np.ndarray:
    """
    Compute the generalized adjcency matrix of the clique graph based on Eq 10 from 
    U Chitra, B Raphael, "Random walks on hypergraphs with edge-dependent vertex weights" 2019. 
    This function calculates a vertex-to-vertex weight matrix `A` for a hypergraph
    based on the incidence matrix `R` and the edge weight matrix `W`. The resulting
    matrix `A` represents the weighted connections between vertices in the hypergraph.
    Parameters:
    -----------
    R : numpy.ndarray
        A 2D binary incidence matrix of shape (E, V), where `E` is the number of edges
        and `V` is the number of vertices. `R[e, v]` is non-zero if vertex `v` belongs
        to edge `e`.
    W : numpy.ndarray
        A 2D weight matrix of shape (V, E), where `W[v, e]` represents the weight of
        vertex `v` in edge `e`.
    Returns:
    --------
    numpy.ndarray
        A 2D symmetric matrix `A` of shape (V, V), where `A[u, v]` represents the
        weighted connection between vertices `u` and `v` in the hypergraph.
    Notes:
    ------
    - The edge weight vector `WE` is computed by extracting the first non-zero weight
      greater than zero for each edge in `W`.
    - The matrix `A` is constructed by iterating over all edges and summing the
      contributions of each edge to the vertex-to-vertex weights.
    Example:
    --------
    Given an incidence matrix `R` and weight matrix `W`, compute the vertex-to-vertex
    weight matrix `A`:
    >>> R = np.array([[1, 0, 1], [0, 1, 1]])
    >>> W = np.array([[1, 0], [0, 2], [3, 0]])
    >>> A = compute_gh_weights(R, W)
    >>> print(A)
    [[10.  3. 10.]
     [ 3.  4.  6.]
     [10.  6. 13.]]
    """
    E, V = R.shape
    A = np.zeros([V,V]) # to return
    
    # first, create edge weight vector
    WE = np.zeros(E)
    # for each edge, find first non-zero value that is >0
    for e in range(E):
        WE[e] = W[np.where(W[:,e] > 0)[0],e][0]
    
    # iterate over edges, add w(e) * gam_e(u) * gam_e(v) term
    # for each pair of vertices u,v \in e
    for e in range(E):
        nodes_in_e = np.nonzero(R[e,:])[0]
        for u in nodes_in_e:
            for v in nodes_in_e:
                A[u,v] += WE[e] * R[e,u] * R[e,v]
    return A


def random_walk_P_old(R:np.ndarray,W:np.ndarray) -> int:
    """
    Compute the random walk matrix P for the hypergraph based on the incidence matrix R and
    the edge weight matrix W. The resulting matrix P represents the transition probabilities
    for a random walk on the hypergraph.

    Parameters:
    -----------
    R : numpy.ndarray
        A 2D binary incidence matrix of shape (E, V), where `E` is the number of edges
        and `V` is the number of vertices. `R[e, v]` is non-zero if vertex `v` belongs
        to edge `e`.
    W : numpy.ndarray
        A 2D weight matrix of shape (V, E), where `W[v, e]` represents the weight of
        vertex `v` in edge `e`.

    Returns:
    --------
    numpy.ndarray
        A 2D transition probability matrix P of shape (V, V), where P[u, v] represents
        the probability of transitioning from vertex u to vertex v in one step of the
        random walk.

    Notes:
    ------
    - The transition probabilities are computed based on the edge weights and the incidence
      matrix.
    """
    
    print("Unique values in W:", np.unique(W))

    # Assume W: |V| x |E|, R: |E| x |V|
    W = sp.csr_matrix(W)
    R = sp.csr_matrix(R)

    # Degree matrices (diagonal)
    d_v = np.array(W.dot(np.ones(W.shape[1]))).flatten()  # sum over edges
    d_e = np.array(R.dot(np.ones(R.shape[1]))).flatten()  # sum over vertices

    D_V_inv = sp.diags(1.0 / np.where(d_v == 0, 1, d_v))  # avoid div by 0
    D_E_inv = sp.diags(1.0 / np.where(d_e == 0, 1, d_e))

    # Efficient computation
    P = D_V_inv.dot(W).dot(D_E_inv).dot(R)

    return P


def random_walk_P_old(R:np.ndarray,W:np.ndarray) -> int:
    """
    Compute the random walk matrix P for the hypergraph based on the incidence matrix R and
    the edge weight matrix W. The resulting matrix P represents the transition probabilities
    for a random walk on the hypergraph.

    Parameters:
    -----------
    R : numpy.ndarray
        A 2D binary incidence matrix of shape (E, V), where `E` is the number of edges
        and `V` is the number of vertices. `R[e, v]` is non-zero if vertex `v` belongs
        to edge `e`.
    W : numpy.ndarray
        A 2D weight matrix of shape (V, E), where `W[v, e]` represents the weight of
        vertex `v` in edge `e`.

    Returns:
    --------
    numpy.ndarray
        A 2D transition probability matrix P of shape (V, V), where P[u, v] represents
        the probability of transitioning from vertex u to vertex v in one step of the
        random walk.

    Notes:
    ------
    - The transition probabilities are computed based on the edge weights and the incidence
      matrix.
    """
    
    print("Unique values in W:", np.unique(W))

    # Assume W: |V| x |E|, R: |E| x |V|
    W = sp.csr_matrix(W)
    R = sp.csr_matrix(R)

    # Degree matrices (diagonal)
    d_v = np.array(W.dot(np.ones(W.shape[1]))).flatten()  # sum over edges
    d_e = np.array(R.dot(np.ones(R.shape[1]))).flatten()  # sum over vertices

    D_V_inv = sp.diags(1.0 / np.where(d_v == 0, 1, d_v))  # avoid div by 0
    D_E_inv = sp.diags(1.0 / np.where(d_e == 0, 1, d_e))

    # Efficient computation
    P = D_V_inv.dot(W).dot(D_E_inv).dot(R)

    return P

def random_walk_P(R:np.ndarray,W:np.ndarray,sparse=False) -> int:
    """
    Compute the random walk matrix P for the hypergraph based on the incidence matrix R and
    the edge weight matrix W. The resulting matrix P represents the transition probabilities
    for a random walk on the hypergraph.

    Parameters:
    -----------
    R : numpy.ndarray
        A 2D binary incidence matrix of shape (E, V), where `E` is the number of edges
        and `V` is the number of vertices. `R[e, v]` is non-zero if vertex `v` belongs
        to edge `e`.
    W : numpy.ndarray
        A 2D weight matrix of shape (V, E), where `W[v, e]` represents the weight of
        vertex `v` in edge `e`.

    Returns:
    --------
    numpy.ndarray
        A 2D transition probability matrix P of shape (V, V), where P[u, v] represents
        the probability of transitioning from vertex u to vertex v in one step of the
        random walk.

    Notes:
    ------
    - The transition probabilities are computed based on the edge weights and the incidence
      matrix.
    """
    # Assume W: |V| x |E|, R: |E| x |V|
    if sparse: 
        W = sp.csr_matrix(W)
        R = sp.csr_matrix(R)

    # create prob trans matrices
    P = W.dot(R)
    return P 
    

def compute_gh_P(R, W, P):
    E, V = R.shape
    A = np.zeros([V,V]) # to return
    
    # first, create edge weight vector
    WE = np.zeros(E)
    # for each edge, find first non-zero value that is >0
    for e in range(E):
        WE[e] = W[np.where(W[:,e] > 0)[0],e][0]
    
    # iterate over edges, add w(e) * gam_e(u) * gam_e(v) term
    # for each pair of vertices u,v \in e
    for e in range(E):
        nodes_in_e = np.nonzero(R[e,:])[0]
        for u in nodes_in_e:
            for v in nodes_in_e:
                A[u,v] += WE[e] * R[e,u] * R[e,v]
    # get probability transition matrix
    P = A/A.sum(axis=1)[:,None]
    
    P = sp.csr_matrix(P)

import numpy as np

import numpy as np

import numpy as np

import numpy as np

def score_walk_matrix_safe(P: np.ndarray, max_K: int = 100) -> np.ndarray:
    """
    Compute score matrix S = (1/K) * sum_{i=1}^K P^i,
    stopping when:
    - S contains no zero values, and
    - percentage change from previous S is above 0

    Parameters:
    -----------
    P : np.ndarray
        Transition matrix (V x V)
    max_K : int
        Maximum number of steps to avoid infinite loops

    Returns:
    --------
    np.ndarray
        Final score matrix S
    """
    print('Transition matrix statistics:')
    print('shape:', P.shape)
    print('zero entries in P:', np.sum(P == 0))

    S = np.zeros_like(P)
    prev_S_avg = None
    K = 0

    while K < max_K:
        K += 1
        Pk = np.linalg.matrix_power(P, K)
        S += Pk
        S_avg = S / K

        num_zeros = np.sum(S_avg == 0)

        if prev_S_avg is not None:
            # L1 norm of difference
            delta = np.sum(np.abs(S_avg - prev_S_avg))
            base = np.sum(np.abs(prev_S_avg)) + 1e-10  # Avoid division by 0
            percent_change = (delta / base) * 100
        else:
            percent_change = np.inf  # First iteration

        print(f"Step k={K}: zeros={num_zeros}, % change from prev = {percent_change:.6f}%")

        if num_zeros == 0 and percent_change > 0:
            print(f"✅ Stopping at k = {K}: no zeros and S changed.")
            break

        prev_S_avg = S_avg.copy()

    if K == max_K:
        print(f"⚠️ Reached max_K = {max_K} without full convergence.")

    print('Final score matrix statistics:')
    print('non-zeros:', np.count_nonzero(S_avg))
    print('zeros:', np.sum(S_avg == 0))
    print('min:', np.min(S_avg))
    print('max:', np.max(S_avg))
    print('mean:', np.mean(S_avg))
    print('std:', np.std(S_avg))

    return S_avg

def score_walk_matrix(P: np.ndarray, K: int = 10000) -> np.ndarray:
    """
    Compute score matrix S = (1/K) * sum_{i=1}^K P^i,
    stopping when:
    - S contains no zero values, and
    - percentage change from previous S is above 0

    Parameters:
    -----------
    P : np.ndarray
        Transition matrix (V x V)
    max_K : int
        Maximum number of steps to avoid infinite loops

    Returns:
    --------
    np.ndarray
        Final score matrix S
    """
    print('Transition matrix statistics:')
    print('shape:', P.shape)
    print('zero entries in P:', np.sum(P == 0))

    # Initialize score matrix S
    S = np.zeros_like(P)

    # Number of steps in the random walk

    # Accumulate matrix powers P^1 + P^2 + ... + P^K
    for k in range(1, K + 1):
        Pk = np.linalg.matrix_power(P, k)
        S += Pk


    print(f"Computed score matrix S after {K} steps.")
    print('Final score matrix statistics:')
    print('non-zeros:', np.count_nonzero(S))
    print('zeros:', np.sum(S == 0))

    return S/K


def score_walk_matrix_sparse_outdated(P: sp.csr_matrix, K: int = 10000, tol: float = 1e-6) -> np.ndarray:
    """
    Compute sparse score matrix S = (1/K) * sum_{i=1}^K P^i,
    stopping early if:
    - S contains no zero entries (in dense form), AND
    - relative Frobenius norm change < tol

    Parameters
    ----------
    P : sp.csr_matrix
        Sparse transition matrix (V x V)
    K : int
        Maximum number of steps
    tol : float
        Convergence tolerance for early stopping

    Returns
    -------
    np.ndarray
        Final score matrix S (dense)
    """
    print('Transition matrix statistics:')
    print('  shape:', P.shape)
    print('  non-zero entries in P:', P.nnz)

    S = sp.csr_matrix(P.shape)
    Pk = P.copy()

    for k in range(1, K + 1):
        prev_S = S.copy()
        S += Pk
        Pk = Pk @ P  # Efficient sparse matrix multiplication

        # Compute convergence statistics every few steps to save time
        if k % 5 == 0 or k == K:
            delta = sp.linalg.norm(S - prev_S)
            norm_prev = sp.linalg.norm(prev_S) + 1e-10
            rel_change = delta / norm_prev

            # Early stopping: if support is full + converged
            support_dense = S.toarray()
            full_support = np.all(support_dense > 0)
            if full_support and rel_change < tol:
                print(f"Early stop at step {k}: full support + rel change = {rel_change:.2e}")
                break

    # Return dense normalized version
    final_S = S.toarray() / k
    print(f"Computed score matrix S after {k} steps.")
    print('  non-zeros:', np.count_nonzero(final_S))
    print('  zeros:', np.sum(final_S == 0))
    return final_S

import numpy as np
import scipy.sparse as sp

def score_walk_matrix_sparse_original(P: sp.csr_matrix, K: int = 10000, tol: float = 1e-6) -> np.ndarray:
    """
    Compute sparse score matrix S = (1/K) * sum_{i=1}^K P^i,
    stopping early if:
    - S contains no zero entries (in dense form), AND
    - relative Frobenius norm change < tol

    Parameters
    ----------
    P : sp.csr_matrix
        Sparse transition matrix (V x V)
    K : int
        Maximum number of steps
    tol : float
        Convergence tolerance for early stopping

    Returns
    -------
    np.ndarray
        Final score matrix S (dense)
    """
    print('Transition matrix statistics:')
    print('  shape:', P.shape)
    print('  non-zero entries in P:', P.nnz)

    S = sp.csr_matrix(P.shape)
    Pk = P.copy()

    for k in range(1, K + 1):
        prev_S = S.copy()
        S += Pk
        Pk = Pk @ P  # Efficient sparse matrix multiplication

        # Compute convergence statistics every few steps to save time
        if k % 5 == 0 or k == K:
            delta = sp.linalg.norm(S - prev_S)
            norm_prev = sp.linalg.norm(prev_S) + 1e-10
            rel_change = delta / norm_prev

            # Early stopping: if support is full + converged
            support_dense = S.toarray()
            full_support = np.all(support_dense > 0)
            if full_support and rel_change < tol:
                print(f"Early stop at step {k}: full support + rel change = {rel_change:.2e}")
                break

    # Return dense normalized version
    final_S = S.toarray() / k
    print(f"Computed score matrix S after {k} steps.")
    print('  non-zeros:', np.count_nonzero(final_S))
    print('  zeros:', np.sum(final_S == 0))
    return final_S
def score_walk_matrix_sparse_old(P: sp.csr_matrix, K: int = 10000, tol: float = 1e-6, stationary_tol: float = 1e-5) -> np.ndarray:
    """
    Compute sparse score matrix S = (1/K) * sum_{i=1}^K P^i,
    stopping early if:
    - S contains no zero entries (in dense form), AND
    - relative Frobenius norm change < tol

    Additionally checks if P^k appears to have converged to stationary (rows ≈ equal).

    Parameters
    ----------
    P : sp.csr_matrix
        Sparse transition matrix (V x V)
    K : int
        Maximum number of steps
    tol : float
        Convergence tolerance for early stopping
    stationary_tol : float
        Threshold for checking if P^k rows have converged to same distribution

    Returns
    -------
    np.ndarray
        Final score matrix S (dense)
    """
    print('Transition matrix statistics:')
    print('  shape:', P.shape)
    print('  non-zero entries in P:', P.nnz)

    S = sp.csr_matrix(P.shape)
    Pk = P.copy()

    for k in range(1, K + 1):
        prev_S = S.copy()
        S += Pk
        Pk = Pk @ P  # Efficient sparse matrix multiplication

        # Check convergence statistics
        if k % 5 == 0 or k == K:
            delta = sp.linalg.norm(S - prev_S)
            norm_prev = sp.linalg.norm(prev_S) + 1e-10
            rel_change = delta / norm_prev

            support_dense = S.toarray()
            full_support = np.all(support_dense > 0)

            # --- Check if P^k rows have converged to stationary ---
            Pk_dense = Pk.toarray()
            max_row_diff = max(
                np.linalg.norm(Pk_dense[i] - Pk_dense[j], ord=1)
                for i in range(Pk_dense.shape[0])
                for j in range(i + 1, Pk_dense.shape[0])
            )
            if max_row_diff < stationary_tol:
                print(f"[Warning] P^{k} appears stationary (max row diff = {max_row_diff:.2e})")

            if full_support and rel_change < tol:
                print(f"Early stop at step {k}: full support + rel change = {rel_change:.2e}")
                break

    final_S = S.toarray() / k
    print(f"Computed score matrix S after {k} steps.")
    print('  non-zeros:', np.count_nonzero(final_S))
    print('  zeros:', np.sum(final_S == 0))
    return final_S

def score_walk_matrix_sparse_old(P: sp.csr_matrix, K: int = 10000,
                             tol: float = 1e-6,
                             stationary_tol: float = 1e-5,
                             temporal_tol: float = 1e-6,
                             verbose: bool = True):
    """
    Compute score matrix S = (1/K) * sum_{i=1}^K P^i and check convergence to stationarity.

    Parameters
    ----------
    P : sp.csr_matrix
        Sparse transition matrix (V x V)
    K : int
        Maximum number of steps
    tol : float
        Convergence tolerance for early stopping based on score change
    stationary_tol : float
        Threshold for checking if rows of P^k are approximately equal (mixing)
    temporal_tol : float
        Threshold for checking if P^k ≈ P^{k-1} (stationary)
    verbose : bool
        Whether to print detailed diagnostics

    Returns
    -------
    S : np.ndarray
        Final score matrix (dense)
    convergence_step : int | None
        Step at which P^k converged to stationary distribution (None if not detected)
    """
    print('Transition matrix statistics:')
    print('  shape:', P.shape)
    print('  non-zero entries in P:', P.nnz)

    S = sp.csr_matrix(P.shape)
    Pk = P.copy()
    Pk_prev_dense = None
    convergence_steps = []

    for k in range(1, K + 1):
        prev_S = S.copy()
        S += Pk
        Pk_dense = Pk.toarray()

        # -- Temporal convergence: P^k ≈ P^{k-1}
        if Pk_prev_dense is not None:
            delta_Pk = np.linalg.norm(Pk_dense - Pk_prev_dense, ord='fro')
        else:
            delta_Pk = np.inf

        # -- Mixing: check row similarity
        max_row_diff = max(
            np.linalg.norm(Pk_dense[i] - Pk_dense[j], ord=1)
            for i in range(Pk_dense.shape[0])
            for j in range(i + 1, Pk_dense.shape[0])
        )

        if verbose and (k % 5 == 0 or k == K):
            print(f"Step {k:4d} | Δ(P^k): {delta_Pk:.2e} | Max row diff: {max_row_diff:.2e}")

        # Save for next step
        Pk_prev_dense = Pk_dense.copy()
        Pk = Pk @ P



    final_S = S.toarray() / K
    print(f"\nComputed score matrix S after {k} steps.")
    print('  non-zeros:', np.count_nonzero(final_S))
    print('  zeros:', np.sum(final_S == 0))
    return final_S, min(convergence_steps) if len(convergence_steps) >=1 else None


def score_walk_matrix_sparse(P: sp.csr_matrix, K: int = 10000,
                             tol: float = 1e-6,
                             verbose: bool = True):
    """
    Compute score matrix S = (1/K) * sum_{i=1}^K P^i

    Parameters
    ----------
    P : sp.csr_matrix
        Sparse transition matrix (V x V), row-stochastic
    K : int
        Maximum number of steps
    tol : float
        Unused (retained for interface compatibility)
    verbose : bool
        Whether to print step diagnostics

    Returns
    -------
    S : np.ndarray
        Final score matrix (dense)
    convergence_step : None
        Always returns None (no convergence detection used)
    """

    print('Transition matrix statistics:')
    print('  shape:', P.shape)
    print('  non-zero entries in P:', P.nnz)

    S = sp.csr_matrix(P.shape)
    Pk = P.copy()
    Pk_prev_dense = None

    for k in range(1, K + 1):
        S += Pk
        Pk = Pk @ P

    final_S = S.toarray() / K
    print(f"\nComputed score matrix S after {k} steps.")
    print('  non-zeros:', np.count_nonzero(final_S))
    print('  zeros:', np.sum(final_S == 0))

    return final_S, None
import numpy as np
import scipy.sparse as sp
from typing import Tuple

import numpy as np
import scipy.sparse as sp
from typing import Tuple
def steps_score_propflow(A: sp.csr_matrix, K: int) -> Tuple[np.ndarray, np.ndarray]:
    """
    PropFlow scores up to length <= l (l=1..K), using layer-by-layer propagation.
    Only the *incremental* frontier mass is pushed each layer, avoiding explosion.

    Returns
    -------
    S_steps[l-1, x, y] = PropFlow score S_{x,y}^{(<= l)}
    final_S = S_steps[-1]
    """
    if not sp.isspmatrix_csr(A):
        A = A.tocsr()
    n = A.shape[0]
    if K < 1:
        raise ValueError("K must be >= 1.")

    indptr, indices = A.indptr, A.indices
    neighbors = [indices[indptr[i]:indptr[i + 1]] for i in range(n)]
    degrees = (indptr[1:] - indptr[:-1]).astype(np.int64)

    S_steps = np.zeros((K, n, n), dtype=np.float64)

    for x in range(n):
        # cumulative scores (<= l) and frontier mass (== l)
        Sx = np.zeros(n, dtype=np.float64)
        F = np.zeros(n, dtype=np.float64)

        Sx[x] = 1.0       # discovery at length 0
        F[x] = 1.0

        found = np.zeros(n, dtype=bool)
        found[x] = True

        for l in range(1, K + 1):
            next_F = np.zeros(n, dtype=np.float64)

            # expand only nodes discovered at previous layer (frontier)
            frontier_idx = np.nonzero(F)[0]
            if frontier_idx.size == 0:
                # saturate remaining layers with current Sx
                S_steps[l-1:, x, :] = Sx
                break

            for i in frontier_idx:
                deg_i = degrees[i]
                if deg_i == 0:
                    continue
                share = F[i] / deg_i  # NOTE: propagate *frontier* mass, not cumulative Sx[i]
                nbrs = neighbors[i]
                # push mass to neighbors
                next_F[nbrs] += share

            # mark first discoveries to replicate "restricted" expansion
            newly_found = ~found & (next_F > 0)
            found[newly_found] = True

            # accumulate new frontier mass into cumulative scores
            Sx += next_F

            # snapshot after length l
            S_steps[l - 1, x, :] = Sx

            # advance
            F = next_F

    final_S = S_steps[-1]
    return S_steps, final_S

def steps_score_walk_matrix(P: sp.csr_matrix, K: int, method: str) -> Tuple[np.ndarray, np.ndarray]:
    """
    Build step-based score tensors for a clique RW.

    Parameters
    ----------
    P : sp.csr_matrix
        Row-stochastic sparse transition matrix (n x n).
    K : int
        Number of steps (>=1).
    method : {'no_sum', 'sum'}
        - 'no_sum': Sk[k-1] = P^k
        - 'sum'   : Sk[k-1] = sum_{t=1}^k P^t

    Returns
    -------
    Sk : np.ndarray
        Dense array of shape (K, n, n) with per-k score matrices as above.
    final_S : np.ndarray
        Dense matrix:
          - if method == 'no_sum': final_S = P^K
          - if method == 'sum'   : final_S = (1/K) * sum_{t=1}^K P^t  (the average)
    """
    if not sp.isspmatrix_csr(P):
        P = P.tocsr()
    if P.dtype != np.float64:
        P = P.astype(np.float64, copy=False)

    n = P.shape[0]
    Sk = np.zeros((K, n, n), dtype=np.float64)

    # Iterative powers: Pk = P^k
    Pk = P.copy()

    if method not in {"no_sum", "sum"}:
        raise ValueError("method must be 'no_sum' or 'sum'.")

    if method == "sum":
        S_cum = sp.csr_matrix(P.shape, dtype=np.float64)  # cumulative sum of powers

    for k in range(1, K + 1):
        if method == "no_sum":
            # Store P^k
            Sk[k - 1] = Pk.toarray()
        else:  # 'sum'
            # Accumulate and store sum_{t=1}^k P^t
            S_cum = S_cum + Pk
            Sk[k - 1] = S_cum.toarray()

        # Prepare next power
        Pk = Pk @ P

    if method == "no_sum":
        final_S = Sk[-1]            # P^K
    else:
        final_S = Sk[-1] / K        # (1/K) * sum_{t=1}^K P^t

    return Sk, final_S
def score_walk_k_matrix_sparse(P: sp.csr_matrix, K: int = 10000,
                             tol: float = 1e-6,
                             stationary_tol: float = 1e-5,
                             temporal_tol: float = 1e-6,
                             verbose: bool = True):
    """
    Compute score matrix S = (1/K) * P^k and check convergence to stationarity.

    Parameters
    ----------
    P : sp.csr_matrix
        Sparse transition matrix (V x V)
    K : int
        Maximum number of steps
    tol : float
        Convergence tolerance for early stopping based on score change
    stationary_tol : float
        Threshold for checking if rows of P^k are approximately equal (mixing)
    temporal_tol : float
        Threshold for checking if P^k ≈ P^{k-1} (stationary)
    verbose : bool
        Whether to print detailed diagnostics

    Returns
    -------
    S : np.ndarray
        Final score matrix (dense)
    convergence_step : int | None
        Step at which P^k converged to stationary distribution (None if not detected)
    """
    print('Transition matrix statistics:')
    print('  shape:', P.shape)
    print('  non-zero entries in P:', P.nnz)

    S = sp.csr_matrix(P.shape)
    Pk = P.copy()

    #Compute S = P^K 
    S = sp.linalg.matrix_power(P,K)
    # Convert in dense matrix score
    final_S = S.toarray() / K
    print(f"\nComputed score matrix S for {K} steps.")
    print('  non-zeros:', np.count_nonzero(final_S))
    print('  zeros:', np.sum(final_S == 0))
    return final_S, None


def check_markov_chain_convergence(P: sp.csr_matrix, K: int = 10000,
                                    stationary_tol: float = 1e-5,
                                    temporal_tol: float = 1e-6,
                                    verbose: bool = True):
    """
    Check whether the Markov chain has converged to stationarity and/or is well mixed.
    Returns the step k at which it converged, or None if not.
    """
    Pk = P.copy()
    Pk_prev = None

    for k in range(1, K + 1):
        Pk_dense = Pk.toarray()

        # 1. Check row uniformity (mixing)
        max_row_diff = max(
            np.linalg.norm(Pk_dense[i] - Pk_dense[j], ord=1)
            for i in range(Pk_dense.shape[0])
            for j in range(i + 1, Pk_dense.shape[0])
        )

        # 2. Check if matrix is not changing anymore (stationarity)
        if Pk_prev is not None:
            delta_Pk = np.linalg.norm(Pk_dense - Pk_prev, ord='fro')
        else:
            delta_Pk = np.inf

        if verbose and (k % 5 == 0 or k == K):
            print(f"Step {k:4d} | Δ(P^k): {delta_Pk:.2e} | Max row diff: {max_row_diff:.2e}")

        # Report status
        if max_row_diff < stationary_tol and delta_Pk < temporal_tol:
            if verbose:
                print(f"\n[✓] Converged at step {k}:")
                print(f"    - All rows ≈ equal (mixed), max diff = {max_row_diff:.2e}")
                print(f"    - Matrix stable over time, Δ(P^k) = {delta_Pk:.2e}")
            return k

        Pk_prev = Pk_dense
        Pk = Pk @ P  # next power

    if verbose:
        print("\n[!] Reached maximum steps without full convergence.")
        print(f"    Final max row diff: {max_row_diff:.2e}")
        print(f"    Final Δ(P^k): {delta_Pk:.2e}")
    return None

import numpy as np
from itertools import combinations

import numpy as np

def jensen_shannon_divergence(p, q):
    """
    Compute Jensen-Shannon divergence between two distributions.
    Also prints the portion of unsafe (zero) values replaced in p, q, and m.
    """
    p = np.asarray(p)
    q = np.asarray(q)
    m = 0.5 * (p + q)

    # Count unsafe (zero) values before replacement
    p_unsafe_ratio = np.sum(p == 0) / len(p)
    q_unsafe_ratio = np.sum(q == 0) / len(q)
    m_unsafe_ratio = np.sum(m == 0) / len(m)

    #print(f"Unsafe values (zeros) - p: {p_unsafe_ratio:.2%}, q: {q_unsafe_ratio:.2%}, m: {m_unsafe_ratio:.2%}")

    # Replace zeros to avoid log(0)
    #p_safe = np.where(p == 0, 1, p)
   #q_safe = np.where(q == 0, 1, q)
    #m_safe = np.where(m == 0, 1, m)

    kl_pm = np.sum(p * np.log2(p / m))
    kl_qm = np.sum(q * np.log2(q / m))

    return 0.5 * (kl_pm + kl_qm)


def generalized_js_divergence_old(distributions, weights=None):
    """
    Compute the Generalized Jensen-Shannon divergence over multiple distributions.
    """
    distributions = np.array(distributions)  # shape (t, K)
    t, K = distributions.shape
    
    if weights is None:
        weights = np.full(t, 1.0 / t)
    else:
        weights = np.asarray(weights)

    # Mixture distribution r(x)
    r = np.sum(weights[:, None] * distributions, axis=0)
    #r_safe = np.where(r == 0, 1, r)

    gjs = 0.0
    for i in range(t):
        pi = distributions[i]
        #pi_safe = np.where(pi == 0, 1, pi)
        #gjs += weights[i] * np.sum(pi * np.log2(pi_safe / r_safe))
        gjs += weights[i] * np.sum(pi * np.log2(pi / r))

    return gjs
def generalized_js_divergence(distributions, weights=None, base=2.0, eps=1e-12, on_error_return=1e-12):
    """
    Safe Generalized Jensen–Shannon divergence over multiple discrete distributions.

    - Accepts any nonnegative arrays; negatives/NaNs/±inf are sanitized.
    - Row-normalizes inputs; all-zero rows become uniform (low-information).
    - Mixture and inputs are clipped to [eps, 1] before logs (no warnings).
    - If anything is ill-posed (bad shapes, t<2, K==0, etc.), returns a very low value.
    - Output is clamped to [0, log_base(t)].

    Parameters
    ----------
    distributions : array-like, shape (t, K)
        Each row is a (possibly unnormalized) nonnegative vector.
    weights : array-like of shape (t,), optional
        Mixture weights; defaults to uniform.
    base : float
        Log base (2.0 gives bits).
    eps : float
        Small positive number to avoid log(0).
    on_error_return : float
        Value to return on any error/degenerate case (very low score).

    Returns
    -------
    float
        D_JS({p_i}; {w_i}) in the chosen log base.
    """
    try:
        P = np.asarray(distributions, dtype=float)

        # Basic sanity checks
        if P.ndim != 2:
            return float(on_error_return)
        t, K = P.shape
        if t < 2 or K == 0:
            return float(on_error_return)

        # Sanitize inputs
        if not np.all(np.isfinite(P)):
            P = np.nan_to_num(P, nan=0.0, posinf=0.0, neginf=0.0)
        P = np.clip(P, 0.0, None)

        # Row-normalize; replace all-zero rows by uniform (low-information)
        row_sums = P.sum(axis=1, keepdims=True)
        bad = (row_sums <= eps).squeeze()
        if np.any(bad):
            print(f'warning: {np.sum(bad)} / {t} all-zero or invalid distributions replaced by uniform')
            P[bad] = 1.0 / K
            row_sums = P.sum(axis=1, keepdims=True)
        P = P / row_sums

        # Weights
        if weights is None:
            w = np.full(t, 1.0 / t, dtype=float)
        else:
            w = np.asarray(weights, dtype=float).reshape(-1)
            if w.shape != (t,) or not np.all(np.isfinite(w)):
                w = np.full(t, 1.0 / t, dtype=float)
            s = w.sum()
            w = (w / s) if s > eps else np.full(t, 1.0 / t, dtype=float)

        # Mixture
        M = np.sum(w[:, None] * P, axis=0)
        M = np.clip(M, eps, 1.0)
        P = np.clip(P, eps, 1.0)

        # Log base handling
        if base == 2.0:
            log = np.log2
            denom = 1.0
        else:
            denom = np.log(base) if np.isfinite(base) and base > 0 else np.log(2.0)
            log = np.log

        # KL(p_i || M) per row
        kl = np.sum(P * (log(P) - log(M)), axis=1) / denom
        gjs = float(np.sum(w * kl))

        # Clamp to valid range
        max_js = (np.log2(t) if base == 2.0 else np.log(t) / np.log(base)) if t > 1 else 0.0
        if not np.isfinite(gjs):
            return float(on_error_return)
        return float(np.clip(gjs, 0.0, max_js))

    except Exception:
        print('warning: exception in generalized_js_divergence()')
        # Anything unexpected -> very low score, not an error
        return float(on_error_return)

def compute_hyperedge_scores(hyperedges, S, node_map, methods):
    """
    Compute hyperlink scores for a list of hyperedges using the specified divergence methods.
    
    Parameters:
    - hyperedges: List of hyperedges (each is a list of node IDs)
    - S: np.ndarray of shape (n_nodes, n_features), each row is a probability distribution
    - node_map: dict mapping node IDs to row indices in S
    - methods: list of method names: ['js', 'generalized_js']
    
    Returns:
    - scores: dict from method name to array of scores
    """
    scores = {}
    for method in methods:
        method_scores = []

        for hyperedge in hyperedges:
            #nodes = [node_map[n] for n in hyperedge if n in node_map]
            nodes = [node_map[n] for n in hyperedge]
            if len(nodes) <= 1:
                method_scores.append(0.0)
                continue

            if method == 'js':  # LRW-JS
                total_js = 0.0
                pair_count = 0
                for i, j in combinations(nodes, 2):
                    Si = S[i]
                    Sj = S[j]
                    js = jensen_shannon_divergence(Si, Sj)
                    total_js += js
                    pair_count += 1
                avg_js = total_js / pair_count if pair_count > 0 else 0.0
                score = 1 - avg_js
                method_scores.append(score)

            elif method == 'js_generalized':  # LRW-GJS
                t = len(nodes)
                distributions = S[nodes]
                gjs = generalized_js_divergence(distributions)
                score = 1 - gjs / np.log2(t)
                method_scores.append(score)


            elif method == 'similarity':
                total_sim = 0.0
                for i, j in combinations(nodes, 2):
                    Sij = S[i][j]
                    Sji = S[j][i]
                    total_sim += (Sij + Sji)
                
                n = len(nodes)
                if n > 1:
                    score = (2 / (n * (n - 1))) * total_sim
                else:
                    score = 0.0

                method_scores.append(score)
        scores[method] = np.array(method_scores)


    return scores

from scipy.stats import gmean

def compute_hyperedge_scores_steps(hyperedges, S_step, node_map, methods):
    """
    Compute hyperlink scores for a list of hyperedges using the specified divergence methods.
    
    Parameters:
    - hyperedges: List of hyperedges (each is a list of node IDs)
    - S_step: np.ndarray of shape (K, n_nodes, n_features), each row is a probability distribution
    - node_map: dict mapping node IDs to row indices in S
    - methods: list of method names: ['js', 'generalized_js']
    
    Returns:
    - scores: dict from method name to array of scores
    """
    scores_step = {}
    for step in range(S_step.shape[0]):
        scores = {}
        S = S_step[step]  # Get the S matrix for this step
        for method in methods:
            method_scores = []

            for edge_n, hyperedge in enumerate(hyperedges):
                #nodes = [node_map[n] for n in hyperedge if n in node_map]
                nodes = [node_map[n] for n in hyperedge]
                if len(nodes) <= 1:
                    method_scores.append(0.0)
                    continue

                if method == 'js':  # LRW-JS
                    total_js = 0.0
                    pair_count = 0
                    for i, j in combinations(nodes, 2):
                        Si = S[i]
                        Sj = S[j]
                        js = jensen_shannon_divergence(Si, Sj)
                        total_js += js
                        pair_count += 1
                    avg_js = total_js / pair_count if pair_count > 0 else 0.0
                    score = 1 - avg_js
                    method_scores.append(score)

                elif method == 'js_generalized':  # LRW-GJS
                    t = len(nodes)
                    distributions = S[nodes]
                    gjs = generalized_js_divergence(distributions)
                    score = 1 - gjs / np.log2(t)
                    method_scores.append(score)
                    if nodes == [0, 57, 211, 230] :
                        print(f"Edge {edge_n} with nodes {nodes} has GJS score: {score}")


                elif method == 'similarity':
                    total_sim = []
                    for i, j in combinations(nodes, 2):
                        Sij = S[i][j]
                        Sji = S[j][i]
                        total_sim.append(Sij + Sji)
                    
                    n = len(nodes)
                    if n > 1:
                        score = gmean(np.array(total_sim))

                    else:
                        score = 0.0

                    method_scores.append(score)
            scores[method] = np.array(method_scores)
        scores_step[str(step + 1)] = scores

    return scores_step


def compute_hyperedge_scores_steps(hyperedges, S_step, node_map, methods):
    """
    Compute hyperlink scores for a list of hyperedges using the specified divergence methods.
    
    Parameters:
    - hyperedges: List of hyperedges (each is a list of node IDs)
    - S_step: np.ndarray of shape (K, n_nodes, n_features), each row is a probability distribution
    - node_map: dict mapping node IDs to row indices in S
    - methods: list of method names: ['js', 'generalized_js']
    
    Returns:
    - scores: dict from method name to array of scores
    """
    scores_step = {}
    for step in range(S_step.shape[0]):
        scores = {}
        S = S_step[step]  # Get the S matrix for this step
        for method in methods:
            method_scores = []

            for edge_n, hyperedge in enumerate(hyperedges):
                #nodes = [node_map[n] for n in hyperedge if n in node_map]
                nodes = [node_map[n] for n in hyperedge]
                if len(nodes) <= 1:
                    method_scores.append(0.0)
                    continue

                if method == 'js':  # LRW-JS
                    total_js = 0.0
                    pair_count = 0
                    for i, j in combinations(nodes, 2):
                        Si = S[i]
                        Sj = S[j]
                        js = jensen_shannon_divergence(Si, Sj)
                        total_js += js
                        pair_count += 1
                    avg_js = total_js / pair_count if pair_count > 0 else 0.0
                    score = 1 - avg_js
                    method_scores.append(score)

                elif method == 'js_generalized':  # LRW-GJS
                    t = len(nodes)
                    distributions = S[nodes]
                    gjs = generalized_js_divergence(distributions)
                    score = 1 - gjs / np.log2(t)
                    method_scores.append(score)
                    if nodes == [0, 57, 211, 230] :
                        print(f"Edge {edge_n} with nodes {nodes} has GJS score: {score}")


                elif method == 'similarity':
                    total_sim = []
                    for i, j in combinations(nodes, 2):
                        Sij = S[i][j]
                        Sji = S[j][i]
                        total_sim.append(Sij + Sji)
                    
                    n = len(nodes)
                    if n > 1:
                        score = gmean(np.array(total_sim))

                    else:
                        score = 0.0

                    method_scores.append(score)
            scores[method] = np.array(method_scores)
        scores_step[str(step + 1)] = scores

    return scores_step

from typing import Dict, List, Iterable, Tuple, Any, Optional
from collections import defaultdict

def coverage_allnodes_before_K_steps(
    EC: Iterable[Iterable[Any]],
    paths_by_start: Dict[int, List[List[int]]],
    node_map: Dict[Any, int],
    methods: List[str],
) -> Dict[str, Dict[str, np.ndarray]]:
    """
    Compute coverage probability (visit all nodes before K steps) for each step length and method.

    Returns:
        scores_step: dict mapping step(str) -> dict[method -> np.ndarray of scores]
    """
    max_steps = max(len(path) for paths in paths_by_start.values() for path in paths) - 1

    scores_step = {}
    for step in range(1, max_steps + 1):
        scores = {}
        for method in methods:
            method_scores = []

            for edge in EC:
                try:
                    edge_idx_set = {node_map[u] for u in edge}
                except KeyError:
                    method_scores.append(0.0)
                    continue

                hits = 0
                trials = 0

                for u in edge:
                    start_idx = node_map.get(u)
                    if start_idx is None or start_idx not in paths_by_start:
                        continue

                    for path in paths_by_start[start_idx]:
                        if not path:
                            continue

                        end_pos = min(len(path), step + 1)
                        visited = set(path[:end_pos])

                        trials += 1
                        if edge_idx_set.issubset(visited):
                            hits += 1

                method_scores.append(hits / trials if trials > 0 else 0.0)

            scores[method] = np.array(method_scores, dtype=float)
        scores_step[str(step)] = scores

    return scores_step

def within_edge_coverage_before_exit_steps(
    EC: Iterable[Iterable[Any]],
    paths_by_start: Dict[int, List[List[int]]],
    node_map: Dict[Any, int],
    methods: List[str],
) -> Dict[str, Dict[str, np.ndarray]]:
    """
    Compute within-edge coverage before exit for each step length and method.

    Returns:
        scores_step: dict mapping step(str) -> dict[method -> np.ndarray of scores]
    """
    # Determine max possible steps from the longest path
    max_steps = max(len(path) for paths in paths_by_start.values() for path in paths) - 1

    scores_step = {}
    for step in range(1, max_steps + 1):
        scores = {}
        for method in methods:
            method_scores = []

            for edge in EC:
                try:
                    edge_idx_set = {node_map[u] for u in edge}
                except KeyError:
                    method_scores.append(0.0)
                    continue

                hits = 0
                trials = 0

                for u in edge:
                    start_idx = node_map.get(u)
                    if start_idx is None or start_idx not in paths_by_start:
                        continue

                    for path in paths_by_start[start_idx]:
                        if not path:
                            continue

                        visited = set()
                        if path[0] in edge_idx_set:
                            visited.add(path[0])

                        max_end = min(len(path), step + 1)

                        for t in range(1, max_end):
                            v = path[t]
                            if v in edge_idx_set:
                                visited.add(v)
                                if len(visited) == len(edge_idx_set):
                                    hits += 1
                                    trials += 1
                                    break
                            else:
                                trials += 1
                                break
                        else:
                            trials += 1
                            if len(visited) == len(edge_idx_set):
                                hits += 1

                method_scores.append(hits / trials if trials > 0 else 0.0)

            scores[method] = np.array(method_scores, dtype=float)
        scores_step[str(step)] = scores

    return scores_step



def compute_hyperedge_scores_steps_old(hyperedges, S_step, node_map, methods):
    """
    Compute hyperlink scores for a list of hyperedges using the specified divergence methods.
    
    Parameters:
    - hyperedges: List of hyperedges (each is a list of node IDs)
    - S_step: np.ndarray of shape (K, n_nodes, n_features), each row is a probability distribution
    - node_map: dict mapping node IDs to row indices in S
    - methods: list of method names: ['js', 'generalized_js']
    
    Returns:
    - scores: dict from method name to array of scores
    """
    scores_step = {}
    for step in range(S_step.shape[0]):
        scores = {}
        S = S_step[step]  # Get the S matrix for this step
        for method in methods:
            method_scores = []

            for hyperedge in hyperedges:
                #nodes = [node_map[n] for n in hyperedge if n in node_map]
                nodes = [node_map[n] for n in hyperedge]
                if len(nodes) <= 1:
                    method_scores.append(0.0)
                    continue

                if method == 'js':  # LRW-JS
                    total_js = 0.0
                    pair_count = 0
                    for i, j in combinations(nodes, 2):
                        Si = S[i]
                        Sj = S[j]
                        js = jensen_shannon_divergence(Si, Sj)
                        total_js += js
                        pair_count += 1
                    avg_js = total_js / pair_count if pair_count > 0 else 0.0
                    score = 1 - avg_js
                    method_scores.append(score)

                elif method == 'js_generalized':  # LRW-GJS
                    t = len(nodes)
                    distributions = S[nodes]
                    gjs = generalized_js_divergence(distributions)
                    score = 1 - gjs / np.log2(t)
                    method_scores.append(score)


                elif method == 'similarity':
                    total_sim = 0.0
                    for i, j in combinations(nodes, 2):
                        Sij = S[i][j]
                        Sji = S[j][i]
                        total_sim += (Sij + Sji)
                    
                    n = len(nodes)
                    if n > 1:
                        score = (2 / (n * (n - 1))) * total_sim
                    else:
                        score = 0.0

                    method_scores.append(score)
            scores[method] = np.array(method_scores)
        scores_step[str(step + 1)] = scores

    return scores_step

def simulate_random_walks_markov(
    P: np.ndarray,
    K: int,
    N: int,
    *,
    seed: None,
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

def compute_hyperedge_lrw_scores(hyperedges, node_map, P, R, W, t_steps=3, type='hypergraph'):
    """
    Compute LRW similarity scores for a list of hyperedges using the hypergraph-native
    random walk definition, with column-vector initial distribution.
    """
    scores_method = {}
    _, num_vertices = P.shape
    P = P.T # Transpose to match with the column format of initial distribution
    scores = []

    for hyperedge in hyperedges:
        nodes = [node_map[n] for n in hyperedge if n in node_map]
        if len(nodes) <= 1:
            scores.append(0.0)
            continue

        # Uniform initial distribution as a column vector
        init = np.zeros((num_vertices, 1))
        if type == 'hypergraph':
            init[nodes, 0] = 1 / len(nodes)
        else:
            init[nodes, 0] = 1.0 / len(nodes)
        # Evolve
        mu_t = init
        for _ in range(t_steps):
            mu_t = P @ mu_t  # shape: (num_vertices, 1)

        
        # Sum of probabilities over hyperedge nodes
        score = mu_t[nodes, 0].sum() # Not the correct probability, I need the probability of comming back to the edge ! 
        scores.append(score)

    scores_method['similarity'] = np.array(scores)
    return scores_method

def compute_hyperedge_lrw_scores_geom(hyperedges, node_map, R, W, t_steps=3):
    """
    Compute LRW similarity scores for hyperedges using the hypergraph-native
    random walk definition, with geometric mean of probabilities inside the set.
    """
    scores_method = {}

    # Convert to sparse
    R = sp.csr_matrix(R)
    W = sp.csr_matrix(W)

    num_edges, num_vertices = R.shape

    # Degrees
    d_v = np.array(W.sum(axis=1)).flatten()
    delta_e = np.array(R.sum(axis=1)).flatten()

    inv_dv = np.reciprocal(d_v, where=d_v != 0)
    inv_delta_e = np.reciprocal(delta_e, where=delta_e != 0)

    # Transition matrix P (V,V)
    P = W @ sp.diags(inv_delta_e) @ R
    P = sp.diags(inv_dv) @ P
    P = P.toarray()

    scores = []
    for hyperedge in hyperedges:
        nodes = [node_map[n] for n in hyperedge if n in node_map]
        if len(nodes) <= 1:
            scores.append(0.0)
            continue

        # Uniform initial distribution
        init = np.zeros(num_vertices)
        init[nodes] = 1 / len(nodes)

        # Evolve t_steps
        mu_t = init
        for _ in range(t_steps):
            mu_t = mu_t @ P

        # Geometric mean of probabilities inside hyperedge
        probs = mu_t[nodes]
        geom_mean = np.prod(probs) ** (1 / len(probs))
        scores.append(geom_mean)

    scores_method['similarity'] = np.array(scores)
    return scores_method

def compute_hyperedge_lrw_scores_sum_norm(hyperedges, node_map, R, W, t_steps=3):
    """
    Compute LRW similarity scores for hyperedges using the hypergraph-native
    random walk definition, with normalized sum (mean probability) inside the set.

    This makes scores comparable between hyperedges of different sizes.
    """
    scores_method = {}

    # Convert to sparse
    R = sp.csr_matrix(R)
    W = sp.csr_matrix(W)

    num_edges, num_vertices = R.shape

    # Degrees
    d_v = np.array(W.sum(axis=1)).flatten()
    delta_e = np.array(R.sum(axis=1)).flatten()

    inv_dv = np.reciprocal(d_v, where=d_v != 0)
    inv_delta_e = np.reciprocal(delta_e, where=delta_e != 0)

    # Transition matrix P (V,V)
    P = W @ sp.diags(inv_delta_e) @ R
    P = sp.diags(inv_dv) @ P
    P = P.toarray()

    scores = []
    for hyperedge in hyperedges:
        nodes = [node_map[n] for n in hyperedge if n in node_map]
        if len(nodes) <= 1:
            scores.append(0.0)
            continue

        # Uniform initial distribution
        init = np.zeros(num_vertices)
        init[nodes] = 1.0 / len(nodes)

        # Evolve t_steps
        mu_t = init
        for _ in range(t_steps):
            mu_t = mu_t @ P

        # Mean probability inside hyperedge (size-normalized sum)
        probs = mu_t[nodes]
        mean_sum = np.mean(probs)
        scores.append(mean_sum)

    scores_method['similarity'] = np.array(scores)
    return scores_method


def compute_pairwise_hyperedge_scores(hyperedges, S, node_map, methods):
    """
    Compute hyperlink scores for a list of hyperedges using the specified divergence methods.
    
    Parameters:
    - hyperedges: List of hyperedges (each is a list of node IDs)
    - S: np.ndarray of shape (n_nodes, n_features), each row is a probability distribution
    - node_map: dict mapping node IDs to row indices in S
    - methods: list of method names: ['js', 'generalized_js']
    
    Returns:
    - scores: dict from method name to array of scores
    """
    print("Computing pairwise hyperedge scores...")
    scores = {}
    method_scores = []
    method = 'js'
    for hyperedge in hyperedges:
        nodes_index = [node_map[n] for n in hyperedge if n in node_map]
        if len(nodes_index) <= 1:
            method_scores.append(0.0)
            continue
        if method == 'js':  # LRW-JS
            total_js = 0.0
            pair_count = 0
            for i, j in combinations(nodes_index, 2):
                Si = S[i]  # Exclude last two elements
                Sj = S[j]
                """
                # Create a boolean mask where both Si and Sj are non-zero
                mask = (Si != 0) & (Sj != 0)
                # Apply the mask to filter out zero entries at the same index
                Si = Si[mask]
                Sj = Sj[mask]
                """

                js = jensen_shannon_divergence(Si, Sj)
                total_js += js
                pair_count += 1
            avg_js = total_js / pair_count if pair_count > 0 else 0.0
            score = 1 - avg_js
            method_scores.append(score)

    scores[method] = np.array(method_scores)


    return scores


def degree_matrix(X:np.ndarray)-> np.ndarray:
    """
    Compute the degree matrix for a given incidence matrix X.
    The degree matrix is a diagonal matrix where each diagonal element
    represents the degree of the corresponding vertex/edge in the hypergraph.
    Parameters:
    -----------
    X : numpy.ndarray
        A 2D binary incidence matrix of shape (E, V) (or (V,E)), where `E` is the number of edges
        and `V` is the number of vertices. `X[e, v]` is non-zero if vertex `v` belongs
        to edge `e`.
    Returns:
    --------
    numpy.ndarray
        A 2D diagonal matrix of shape (V, V) (or (E,E)), where the diagonal elements represent
        the degree of each vertex/edge in the hypergraph.
    """

    # Compute the degree of each vertex/edge
    return np.diag(np.sum(X, axis=1))



def load_data(dataset_name: str, output_dir: str) -> None:
    """
    Generate a dataset based on the specified dataset name and save it to the output directory.

    Args:
        dataset_name (str): The name of the dataset to generate.
        output_dir (str): The directory where the generated dataset will be saved.

    Returns:
        None
    """
    # Placeholder for dataset generation logic
    # You can implement your own logic here based on the dataset_name

    if dataset_name == "WORLDREP" : 
        # Login using e.g. `huggingface-cli login` to access this dataset
        df = load_dataset("Daehoon/WORLDREP", split="train")
        print(f"Generating {dataset_name} dataset and saving to {output_dir}")
    if dataset_name == "US_Cables":
        # Create the engine
        engine = create_engine("postgresql+psycopg2://arthurrondeau@localhost:5432/cable_gate")
        # List tables
        inspector = inspect(engine)
        tables = inspector.get_table_names()
        print("Tables:", tables)

        for table in tables:
            print(f"Exporting '{table}'...")
            df = pd.read_sql(f"SELECT * FROM {table}", engine)
            csv_path = os.path.join(output_dir, f"{table}.csv")
            df.to_csv(csv_path, index=False)
            print(f"Saved to {csv_path}")

        print("\nAll tables exported.")
    return df

##################################################
# HELPERS FUNCTION RELATED TO CHITRA PAPER
##################################################


def create_pi_list(n, s, p, means, sigma):
    pi_list = []
    included_elts = set() # list of all elements in some partial ranking
    while (len(included_elts) < n) or (len(pi_list) < s):
        pi=[]
        for v in range(1, n+1):
            if random.uniform(0,1) < p:
                pi += [v]
        scaling = np.random.uniform(low=1/3,high=3)
        scores = [np.random.normal(means[w-1] / 5, sigma) * scaling for w in pi]

        if len(pi) > 1:
            scores_sorted = [x for x, _ in sorted(zip(scores, pi), key=lambda pair: pair[0])]
            pi_sorted = [x for _, x in sorted(zip(scores, pi), key=lambda pair: pair[0])]
            pi_list += [(pi_sorted, scores_sorted)]
            included_elts.update(pi_sorted)
    universe=np.array(list(included_elts))
    return (universe, pi_list)


##################################################
# given probability transition matrix P
# where P_{v,w} = Prob(w -> v)
# find pagerank scores with restart probability r
def compute_pr(P:np.ndarray, r:float, n:int, eps:float=1e-8)-> np.ndarray:
    """
    Compute PageRank scores for a given probability transition matrix P.
    This function calculates the PageRank scores using the power iteration method with
    a restart probability of r. The scores are computed until convergence or until
    a maximum number of iterations is reached.
    Parameters:
    -----------
    P : numpy.ndarray
        A 2D probability transition matrix of shape (V, V), where P[u, v] represents
        the probability of transitioning from vertex u to vertex v in one step of the
        random walk.
    r : float
        The restart probability for the random walk. A value between 0 and 1.
    n : int
        The number of nodes in the hypergraph.
    eps : float, optional
        The convergence threshold for the PageRank scores. Default is 1e-8.
    Returns:
    --------
    numpy.ndarray
        A 1D array of PageRank scores for each node in the hypergraph. The scores are
        normalized to sum to 1.
    Notes:
    ------
    - The PageRank scores are computed using the power iteration method with a restart
      probability of r.
    - The scores are normalized to sum to 1.
    Example:
    --------
    Given a probability transition matrix P and a restart probability r, compute
    the PageRank scores:
    >>> P = np.array([[0.1, 0.9], [0.9, 0.1]])
    >>> r = 0.15
    >>> n = 2
    >>> scores = compute_pr(P, r, n)
    >>> print(scores)
    [0.5 0.5]
    """
    x = np.ones(n) / n*1.0
    flag = True
    t=0
    while flag:
        x_new = (1-r)*P.dot(x)
        x_new = x_new + np.ones(n) * r / n
        diff = np.linalg.norm(x_new - x)
        if np.linalg.norm(x_new - x,ord=1) < eps and t > 100:
            flag = False
        t=t+1
        x = x_new
    return x

def hg_rank(universe, pi_list):
    # first create these matrices
    # R = |E| x |V|, H(e, v) = lambda_e(v)
    # W = |V| x |E|, W(v, e) = w(e) 1(v in e)
    m = len(pi_list) # number of hyperedges
    n = len(universe) # number of items to be ranked 
    R = np.zeros([m, n])
    W = np.zeros([n, m])

    for i in range(len(pi_list)):
        pi, scores = pi_list[i]
        if len(pi) > 1:   
            for j in range(len(pi)):
                v = pi[j]
                v = np.where(universe == v)[0][0] #equivalent to universe.index(v) but for np arrays
                R[i, v] = np.exp(scores[j])
                W[v, i] = 1.0

            # edge weight is stdev of vertex weights
            W[:, i] = (np.std(scores) + 1.0) * W[:, i]

            R[i, :] = R[i,:] / sum(R[i,:])

    # create diagonal matrix with entries d(v)
    D_V = degree_matrix(W)

    # create prob trans matrix
    P = random_walk_P(R, W)
    # create RWR matrix
    r=0.40
    rankings = compute_pr(P, r, n)
    return universe[np.argsort(rankings)]

def gh_rank(universe, pi_list):
    # first create these matrices
    # R = |E| x |V|, H(e, v) = lambda_e(v)
    # W = |V| x |E|, W(v, e) = w(e) 1(v in e)
    m = len(pi_list) # number of hyperedges
    n = len(universe) # number of items to be ranked 
    R = np.zeros([m, n])
    W = np.zeros([n, m])

    for i in range(len(pi_list)):
        pi, scores = pi_list[i]
        if len(pi) > 1:   
            for j in range(len(pi)):
                v = pi[j]
                v = np.where(universe == v)[0][0] #equivalent to universe.index(v) but for np arrays
                R[i, v] = np.exp(scores[j])
                W[v, i] = 1.0

            # edge weight is stdev of vertex weights?
            W[:, i] = (np.std(scores) + 1.0) * W[:, i]

            R[i, :] = R[i,:] / sum(R[i,:])

    # compute edge weights of G^H
    A = compute_gh_adj(R, W)
            
    # create prob trans matrix by normalizing columns to sum to 1
    P = A/A.sum(axis=1)[:,None]
    P=P.T

    # create RWR matrix
    r=0.40
    rankings = compute_pr(P, r, n)
    return universe[np.argsort(rankings)]


def compute_AUC_U_test(test_pos_scores, test_neg_scores, alternative='greater') -> float:
    # Compute AUC using Mann–Whitney U Test
    U, _ = mannwhitneyu(test_pos_scores, test_neg_scores, alternative='greater')
    auc = U / (len(test_pos_scores) * len(test_neg_scores))

    print(f"\nAUC based on GJS divergence: {auc:.4f}")
    return auc


import numpy as np
from itertools import combinations
from concurrent.futures import ProcessPoolExecutor
from typing import List, Dict

# Assumes jensen_shannon_divergence and generalized_js_divergence are defined elsewhere

def _score_hyperedge(hyperedge, S, node_map, methods):
    """
    Compute scores for a single hyperedge across all methods.
    Returns: dict of method -> score
    """
    nodes = [node_map[n] for n in hyperedge if n in node_map]
    if len(nodes) <= 1:
        return {method: 0.0 for method in methods}

    scores = {}
    for method in methods:
        if method == 'js':
            total_js = 0.0
            pair_count = 0
            for i, j in combinations(nodes, 2):
                Si = S[i]
                Sj = S[j]
                js = jensen_shannon_divergence(Si, Sj)
                total_js += js
                pair_count += 1
            avg_js = total_js / pair_count if pair_count > 0 else 0.0
            scores[method] = 1 - avg_js

        elif method == 'js_generalized':
            t = len(nodes)
            distributions = S[nodes]
            gjs = generalized_js_divergence(distributions)
            scores[method] = 1 - gjs / np.log2(t)

        else:
            scores[method] = 0.0  # Unknown method fallback

    return scores


def compute_hyperedge_scores_paral(hyperedges: List[List[int]],
                             S: np.ndarray,
                             node_map: Dict[int, int],
                             methods: List[str],
                             max_workers: int = None) -> Dict[str, np.ndarray]:
    """
    Parallelized computation of hyperedge scores.
    
    Returns:
    - dict mapping each method name to a NumPy array of scores (in original hyperedge order)
    """
    from functools import partial

    scores_dict = {method: [0.0] * len(hyperedges) for method in methods}

    with ProcessPoolExecutor(max_workers=max_workers) as executor:
        func = partial(_score_hyperedge, S=S, node_map=node_map, methods=methods)
        results = list(executor.map(func, hyperedges))

    for idx, method_scores in enumerate(results):
        for method in methods:
            scores_dict[method][idx] = method_scores[method]

    for method in methods:
        scores_dict[method] = np.array(scores_dict[method])

    return scores_dict




def generate_connected_Em_Eo_split_from_H_old_old(H: xgi.Hypergraph, num_trials=10, ratio=0.2, seeds=None):
    """
    Generate Em and Eo sets from a hypergraph by removing a portion of hyperedges to form Em,
    and retaining the rest in Eo, ensuring Eo is fully connected.

    Args:
        H (xgi.Hypergraph): Original hypergraph
        num_trials (int): Number of valid splits to return
        ratio (float): Proportion of hyperedges to remove for Em
        seed (list): Random seeds list for reproducibility

    Returns:
        all_splits (list of tuples): List of (Eo_edges, Em_edges) where each edge list contains node sets
    """


    edge_ids = list(H.edges)
    all_splits = []
    for k in range(num_trials):
        seed = seeds[k]
        random.seed(seed)  # Set the seed for reproducibility

        # Sample Em edges by ID
        num_to_remove = int(len(edge_ids) * ratio)
        Em_ids = set(random.sample(edge_ids, num_to_remove))

        # Create Eo as a copy of H and remove Em
        H_Eo = H.copy()
        H_Eo.remove_edges_from(Em_ids)
        
        Em = [H.edges.members(e) for e in Em_ids]
        Eo = [H.edges.members(e) for e in H_Eo.edges]
        E = Em + Eo # all edges
        # Check if Eo has isolated nodes : 
        isolated_nodes = H_Eo.nodes.isolates()
        print(f"Trial: {len(all_splits) + 1}, isolated nodes in Eo: {len(isolated_nodes)}")

        #Check that Eo has the same number of nodes as original hypergraph
        Eo_nodes = len(set(node for hedge in Eo for node in hedge))
        # Remove Em, Eo edges containing isolated nodes
        Em = [e for e in Em if not any(node in isolated_nodes for node in e)]
        Eo = [e for e in Eo if not any(node in isolated_nodes for node in e)]
        print("largest Eo edge size:", max(len(e) for e in Eo) if Eo else 0)
        print("largest Em edge size:", max(len(e) for e in Em) if Em else 0)

        # Check that H_Em nodes are a subset of H_Eo nodes
        Heo = xgi.Hypergraph()
        Heo.add_edges_from(Eo)
        Hem = xgi.Hypergraph()
        Hem.add_edges_from(Em)
        # sanity check nodes of Hem is subset of nodes of Heo
        set_Heo = set(Heo.nodes)
        set_Hem = set(Hem.nodes)
        if not set_Hem.issubset(set_Heo):
            raise ValueError(
                "Nodes in Em are not a subset of nodes in Eo. "
                "This is required for edge prediction."
            )
        Em = get_missing_edges(Em,Eo) 
        # Sanity checks on Eo and Em 
        checks = count_exact_subset_missing(Em,Eo)
        print('checks', checks)
        if checks['exact'] > 0:
            raise ValueError(
                "Em and Eo have exact matches, which is not allowed."
            )
        if checks['subset'] > 0:
            raise ValueError(
                "Em and Eo have subset matches, which is not allowed."
            )

               
        all_splits.append((Eo, Em))


    return all_splits, isolated_nodes

def generate_connected_Em_Eo_split_from_H_old(H: xgi.Hypergraph, num_trials=10, ratio=0.2, seeds=None, cfg=None):
    """
    Generate Em and Eo sets from a hypergraph by removing a portion of hyperedges to form Em,
    and retaining the rest in Eo, ensuring Eo is fully connected.

    Args:
        H (xgi.Hypergraph): Original hypergraph
        num_trials (int): Number of valid splits to return
        ratio (float): Proportion of hyperedges to remove for Em
        seed (list): Random seeds list for reproducibility

    Returns:
        all_splits (list of tuples): List of (Eo_edges, Em_edges) where each edge list contains node sets
    """
    dataset = cfg['networks']['dataset_name']

    all_splits = []
    for k in range(num_trials):
        print('k trial',k)
        H_trial = H.copy()

        #H_trial.remove_node(283, strong=True) #For fold 0 remove the node 283 and all edges containing it.          
        
        """
        if dataset == 'email-eu':
            if k == 9:
                H_trial.remove_node(774,strong=True) #For fold 9 remove the node 789 and all edges containing it.
            if k == 0: 
                H_trial.remove_node(679, strong=True) #For fold 0 remove the node 635 and all edges containing it.
            if k==1:
                H_trial.remove_node(993, strong=True) #For fold 1, remove the node 993 and all edges containing it.
        
        elif dataset == 'senate-bills':
            if k == 0:
                H_trial.remove_node(66, strong=True) #For fold 0 remove the node 66 and all edges containing it.
            if k in [1,2,3,4,9]:
                H_trial.remove_node(283, strong=True) #For fold 0 remove the node 283 and all edges containing it.          
        """

        
        print(f"Loaded hypergraph with {len(H_trial.nodes)} nodes and {len(H_trial.edges)} hyperedges.")

        edge_ids = list(H_trial.edges)
        if not seeds or len(seeds) <= k:
            raise ValueError("Provide `seeds` with length >= num_trials.")

        seed = seeds[k]
        random.seed(seed)  # Set the seed for reproducibility

        # Sample Em edges by ID
        m = len(edge_ids)
        num_to_remove = min(max(1, int(m * ratio)), m - 1)
        Em_ids = set(random.sample(edge_ids, num_to_remove))


        # Create Eo as a copy of H and remove Em
        H_Eo = H_trial.copy()
        H_Eo.remove_edges_from(Em_ids)
        
        Em = [H_trial.edges.members(e) for e in Em_ids]
        Eo = [H_Eo.edges.members(e) for e in H_Eo.edges]

        # -------------------------------------------------------------------

        # Check if Eo has isolated nodes : 
        isolated_nodes = H_Eo.nodes.isolates()
        print(f"Trial: {len(all_splits) + 1}, isolated nodes in Eo: {len(isolated_nodes)}")

        # Remove Em, Eo edges containing isolated nodes
        Em = [e for e in Em if not any(node in isolated_nodes for node in e)]
        Eo = [e for e in Eo if not any(node in isolated_nodes for node in e)]
        print("largest Eo edge size:", max(len(e) for e in Eo) if Eo else 0)
        print("largest Em edge size:", max(len(e) for e in Em) if Em else 0)

        # Check that Eo is connected
        Heo = xgi.Hypergraph(); Heo.add_edges_from(Eo)
        comps = list(xgi.connected_components(Heo))
        if len(comps) > 1:
            raise ValueError(f"Eo not connected after isolate filtering (|C|={len(comps)}).")
        if not Eo:
            raise ValueError("Eo empty after filtering.")

        # Check that H_Em nodes are a subset of H_Eo nodes
        Hem = xgi.Hypergraph()
        Hem.add_edges_from(Em)
        # sanity check nodes of Hem is subset of nodes of Heo
        set_Heo = set(Heo.nodes)
        set_Hem = set(Hem.nodes)
        if not set_Hem.issubset(set_Heo):
            raise ValueError(
                "Nodes in Em are not a subset of nodes in Eo. "
                "This is required for edge prediction."
            )
        Em = get_missing_edges(Em, Eo)
        if not Em:
            raise ValueError("Em became empty after strict missing filter; decrease `ratio` or adjust rules.")
        # Sanity checks on Eo and Em 
        checks = count_exact_subset_missing(Em,Eo)
        print('checks', checks)
        if checks['exact'] > 0:
            raise ValueError(
                "Em and Eo have exact matches, which is not allowed."
            )
        if checks['subset'] > 0:
            raise ValueError(
                "Em and Eo have subset matches, which is not allowed."
            )


        E = Em + Eo  # all edges
        

        # --- NEW: check duplicates in E (order-invariant by member set) ---
        from collections import Counter
        def _fmt(fs):
            # stable, order-invariant preview for mixed node types
            try:
                return tuple(sorted(fs))
            except TypeError:
                return tuple(sorted(fs, key=repr))

        edge_counter = Counter(frozenset(e) for e in E)
        dup_keys = [fs for fs, c in edge_counter.items() if c > 1]
        if dup_keys:
            examples = [_fmt(fs) for fs in dup_keys[:5]]
            raise ValueError(
                f"Duplicate hyperedges detected in union E = Em ∪ Eo "
                f"(by member set, ignoring order). "
                f"Count of duplicate member-sets: {len(dup_keys)}. "
                f"Examples: {examples}"
            )
        
        all_splits.append((Eo, Em))

    return all_splits

def generate_connected_Em_Eo_split_from_H(H: xgi.Hypergraph, num_trials=10, ratio=0.2, seed=42):
    """
    Generate Em and Eo sets from a hypergraph by iteratively removing hyperedges to form Em,
    ensuring that after each removal, the remaining hypergraph H_Eo stays fully connected.

    Args:
        H (xgi.Hypergraph): Original hypergraph
        num_trials (int): Number of valid (Eo, Em) splits to return
        ratio (float): Proportion of hyperedges to remove for Em
        seed (int): Random seed for reproducibility

    Returns:
        all_splits (list of tuples): List of (Eo_edges, Em_edges) where each edge list contains node sets
    """

    random.seed(seed)
    all_splits = []
    edge_ids = list(H.edges)
    total_edges = len(edge_ids)

    print(f"Generating {num_trials} connected Em/Eo splits (target removal: {int(total_edges * ratio)} edges per trial)\n")

    trial_id = 0
    while len(all_splits) < num_trials:
        trial_id += 1
        print(f"--- Trial {trial_id} ---")

        # Copy the original hypergraph
        H_Eo = H.copy()
        Em_ids = set()

        # Shuffle edge IDs for random selection order
        candidate_ids = random.sample(edge_ids, total_edges)
        num_to_remove = int(total_edges * ratio)

        with tqdm(total=num_to_remove, desc=f"Building Em (trial {trial_id})", ncols=80) as pbar:
            for eid in candidate_ids:
                if len(Em_ids) >= num_to_remove:
                    break

                # Try removing edge eid and check connectivity
                H_tmp = H_Eo.copy()
                H_tmp.remove_edge(eid)

                components = list(xgi.connected_components(H_tmp))
                if len(components) == 1:
                    H_Eo.remove_edge(eid)
                    Em_ids.add(eid)
                    pbar.update(1)

        if len(Em_ids) == num_to_remove:
            Em = [H.edges.members(e) for e in Em_ids]
            Eo = [H.edges.members(e) for e in H_Eo.edges]

            isolated_nodes = H_Eo.nodes.isolates()
            if len(isolated_nodes) > 0:
                raise ValueError(f"Generated Eo has {len(isolated_nodes)} isolated nodes.")

            print(f"Trial {trial_id} accepted. Em size: {len(Em)}, Eo size: {len(Eo)}\n")
            all_splits.append((Eo, Em))
        else:
            print(f"Trial {trial_id} rejected — could only remove {len(Em_ids)} edges\n")

        # Check that H_Em nodes are a subset of H_Eo nodes
        Heo = xgi.Hypergraph()
        Heo.add_edges_from(Eo)
        Hem = xgi.Hypergraph()
        Hem.add_edges_from(Em)
        # sanity check nodes of Hem is subset of nodes of Heo
        set_Heo = set(Heo.nodes)
        set_Hem = set(Hem.nodes)
        if not set_Hem.issubset(set_Heo):
            raise ValueError(
                "Nodes in Em are not a subset of nodes in Eo. "
                "This is required for edge prediction."
            )
    print("Finished generating all splits.\n")
    return all_splits, isolated_nodes

def random_walk_P_from_hyperedges_old(hyperedges, edge_role_mapping, node_map, edge_map, cfg):
    m = len(hyperedges)
    n = len(node_map)


    R = np.zeros([m, n])
    W = np.zeros([n, m])

    if cfg.networks.dataset_name in ['senate-bills', 'senate-committees']:
        for i, hyperedge in enumerate(hyperedges):
            i = edge_map.get(frozenset(hyperedge), {})
            roles = edge_role_mapping.get(frozenset(hyperedge), {})

            # Classify nodes by party
            party_map = {
                node: roles[node][0]
                for node in hyperedge
                if node in roles and roles[node][0] in {'Democrat', 'Republican'}
            }

            dem_count = sum(1 for p in party_map.values() if p == 'Democrat')
            rep_count = sum(1 for p in party_map.values() if p == 'Republican')
            total = dem_count + rep_count

            # Compute weights
            if dem_count == total or rep_count == total:
                # Homogeneous party: assign weight 1 to all known-party nodes
                for node in party_map:
                    idx = node_map.get(node)
                    R[i, idx] = 1
                    if cfg.networks.EDVW_params.W_type == 'random_uniform':
                        W[idx,i] = np.random.uniform(0, 1)
                    elif cfg.networks.EDVW_params.W_type == 'uniform':
                        W[idx,i] = 1       
            else:
                # Mixed-party: apply signed relative ratio
                ratio = (dem_count - rep_count) / total
                for node, party in party_map.items():
                    idx = node_map.get(node)
                    sign = +1 if party == 'Democrat' else -1
                    R[i, idx] = 1 + sign * ratio
                    if cfg.networks.EDVW_params.W_type == 'random_uniform':
                        W[idx,i] = np.random.uniform(0, 1)
                    elif cfg.networks.EDVW_params.W_type == 'uniform':
                        W[idx,i] = 1
    elif cfg.networks.dataset_name in ['US_Cables_Clean_Ind']:
        for i, hyperedge in enumerate(hyperedges):
            i = edge_map.get(frozenset(hyperedge), {})
            for entity in hyperedge:
                if entity not in node_map:
                    continue
                direction = edge_role_mapping[frozenset(hyperedge)].get(entity)
                idx = node_map[entity]
                if direction == ['From', 'To']:
                    R[i, idx] = 1.5 # 1.5
                elif direction == ['From']:
                    R[i, idx] = 2 # 2 
                elif direction == ['To']:
                    R[i, idx] = 1 # 1 
                if cfg.networks.EDVW_params.W_type == 'random_uniform':
                    W[idx,i] = np.random.uniform(0, 1)
                elif cfg.networks.EDVW_params.W_type == 'uniform':
                    W[idx,i] = 1

        # === STEP 2: Normalize R so that each node has equal weight across its edges ===
        # This ensures that each node has the same weight among all hyperedges it belongs to for an EIVW hypergraph formulation
        for node_idx in range(R.shape[1]):
            nonzero_rows = R[:, node_idx].nonzero()[0]
            if len(nonzero_rows) > 0:
                R[nonzero_rows, node_idx] = 1 / len(nonzero_rows)

    elif cfg.networks.dataset_name in ['US_Cables_Clean','US_Cables_UNCLASSIFIED','email-eu','email-enron']:
        for i, hyperedge in enumerate(hyperedges):
            i = edge_map.get(frozenset(hyperedge), {})
            for entity in hyperedge:
                if entity not in node_map:
                    continue
                direction = edge_role_mapping[frozenset(hyperedge)].get(entity)
                idx = node_map[entity]
                if direction == ['From', 'To']:
                    R[i, idx] = 1.5 # 1.5
                elif direction == ['From']:
                    R[i, idx] = 2 # 2 
                elif direction == ['To']:
                    R[i, idx] = 1 # 1 
                if cfg.networks.EDVW_params.W_type == 'random_uniform':
                    W[idx,i] = np.random.uniform(0, 1)
                elif cfg.networks.EDVW_params.W_type == 'uniform':
                    W[idx,i] = 1
    P = random_walk_P_old(R, W)

    return P, R, W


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
    edge_role_mapping,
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

    def _w_fill(idx_v, idx_e, size_ref):
        if W_type == 'random_uniform':
            W[idx_v, idx_e] = rng.uniform(0.0, 1.0)
        elif W_type == 'uniform':
            W[idx_v, idx_e] = 1.0
        elif W_type == 'size_ratio':
            W[idx_v, idx_e] = float(size_ref)
        else:
            raise ValueError(f"Unknown W_type='{W_type}'")

    # ----------- Senate datasets -----------
    if ds in ['senate-bills', 'senate-committees']:
        for hyperedge in hyperedges:
            fkey = frozenset(hyperedge)
            roles = edge_role_mapping.get(fkey, {})
            edge_idx = edge_map.get(fkey)
            if edge_idx is None:
                raise KeyError("edge_map missing hyperedge key; maps are misaligned.")

            # Classify nodes by party
            party_map = {
                node: roles[node][0]
                for node in hyperedge
                if (node in roles) and (roles[node][0] in {'Democrat', 'Republican'})
            }
            unknown = [n for n in hyperedge if n not in party_map]
            if unknown:
                warnings.warn(f"{len(unknown)} node(s) in edge {edge_idx} lack party; ignored.")

            dem_count = sum(p == 'Democrat' for p in party_map.values())
            rep_count = sum(p == 'Republican' for p in party_map.values())
            total = dem_count + rep_count
            if total == 0:
                warnings.warn(f"No party-labeled nodes in edge {edge_idx}; skipping R/W for this edge.")
                continue

            if dem_count == total or rep_count == total:
                # homogeneous
                for node in party_map:
                    idx = node_map.get(node)
                    if idx is None:
                        raise KeyError(f"node '{node}' missing in node_map; maps misaligned.")
                    base = 1.0
                    if jitter_R:
                        base += 1e-3 * float(rng.uniform(-1.0, 1.0))
                    R[edge_idx, idx] = base
                    _w_fill(idx, edge_idx, size_ref=len(party_map))
            else:
                # mixed
                ratio = (dem_count - rep_count) / total  # in [-1, 1]
                for node, party in party_map.items():
                    idx = node_map.get(node)
                    if idx is None:
                        raise KeyError(f"node '{node}' missing in node_map; maps misaligned.")
                    sign = +1 if party == 'Democrat' else -1
                    base = 1.0 + sign * ratio
                    if jitter_R:
                        base += 1e-3 * float(rng.uniform(-1.0, 1.0))
                    R[edge_idx, idx] = base
                    _w_fill(idx, edge_idx, size_ref=len(party_map))

    # ----------- US_Cables_Clean_Ind -----------
    elif ds in ['US_Cables_Clean_Ind']:
        for hyperedge in hyperedges:
            fkey = frozenset(hyperedge)
            edge_idx = edge_map.get(fkey)
            if edge_idx is None:
                raise KeyError("edge_map missing hyperedge key; maps are misaligned.")

            roles = edge_role_mapping.get(fkey, {})
            for entity in hyperedge:
                idx = node_map.get(entity)
                if idx is None:
                    # silently skip nodes not in node_map (consistent with your previous logic)
                    continue
                direction = roles.get(entity)
                if direction == ['From', 'To']:
                    base = 1.5
                elif direction == ['From']:
                    base = 2.0
                elif direction == ['To']:
                    base = 1.0
                else:
                    base = 1.0
                if jitter_R:
                    base += 1e-3 * float(rng.uniform(-1.0, 1.0))
                R[edge_idx, idx] = base
                _w_fill(idx, edge_idx, size_ref=len(hyperedge))

        # EIVW-like: equal weight per node across its incident edges
        for v in range(R.shape[1]):
            rows = np.nonzero(R[:, v])[0]
            if rows.size > 0:
                R[rows, v] = 1.0 / rows.size

    # ----------- Other datasets -----------

    elif ds in ['US_Cables_Clean','US_Cables_Clean_Country','US_Cables_Clean_City','US_Cables_Clean_City_test','US_Cables_Clean_City_Ind','US_Cables_UNCLASSIFIED','email-eu','email-enron']:
        for hyperedge in hyperedges:
            fkey = frozenset(hyperedge)
            edge_idx = edge_map.get(fkey)
            if edge_idx is None:
                raise KeyError("edge_map missing hyperedge key; maps are misaligned.")
            roles = edge_role_mapping.get(fkey, {})
            for entity in hyperedge:
                idx = node_map.get(entity)
                if idx is None:
                    continue
                direction = roles.get(entity)
                if direction == ['From', 'To']:
                    base = 1.5
                elif direction == ['From']:
                    base = 2.0
                elif direction == ['To']:
                    base = 1.0
                else:
                    base = 1.0
                if jitter_R:
                    base += 1e-3 * float(rng.uniform(-1.0, 1.0))
                R[edge_idx, idx] = base
                _w_fill(idx, edge_idx, size_ref=len(hyperedge))
    else:
        raise ValueError(f"Unhandled dataset_name: {ds}")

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

def compute_EDVW_Hyper_P(R,W,check_stochasticity=False):
        #normalize W  
    Wnorm =W/W.sum(axis=1)[:,None]
    #normalize R
    Rnorm = R / R.sum(axis=1)[:, None]
    # Create probability transition matrix P
    P = random_walk_P(Rnorm, Wnorm)


    #Check if P is stochastic
    if check_stochasticity:
        stochastic = is_row_stochastic(P)
        if not stochastic:
            raise ValueError("Hypergraph Transition matrix P is not row-stochastic. Each row must sum to 1.")
        else:
            print("Hypergraph Transition matrix P is row-stochastic. Each row sums to 1.")
    return P

def random_walk_sanity_check(hyperedges, edge_role_mapping, node_map, edge_map, cfg):
    m = len(hyperedges)
    n = len(node_map)


    R = np.zeros([m, n])
    W = np.zeros([n, m])


    if cfg.networks.dataset_name in ['senate-bills', 'senate-committees']:
        for edge_idx, hyperedge in enumerate(hyperedges):
            roles = edge_role_mapping.get(frozenset(hyperedge), {})
            #edge_idx = edge_map.get(frozenset(hyperedge), {})
            # Classify nodes by party
            party_map = {
                node: roles[node][0]
                for node in hyperedge
                if node in roles and roles[node][0] in {'Democrat', 'Republican'}
            }

            dem_count = sum(1 for p in party_map.values() if p == 'Democrat')
            rep_count = sum(1 for p in party_map.values() if p == 'Republican')
            total = dem_count + rep_count

            # Compute weights
            if dem_count == total or rep_count == total:
                # Homogeneous party: assign weight 1 to all known-party nodes
                for node in party_map:
                    idx = node_map.get(node)
                    R[edge_idx, idx] = 1
                    if cfg.networks.EDVW_params.W_type == 'random_uniform':
                        W[idx,edge_idx] = np.random.uniform(0, 1)
                    elif cfg.networks.EDVW_params.W_type == 'uniform':
                        W[idx,edge_idx] = 1      
                    elif cfg.networks.EDVW_params.W_type == 'size_ratio':
                        W[idx,edge_idx] = len(party_map) 
            else:
                # Mixed-party: apply signed relative ratio
                ratio = (dem_count - rep_count) / total
                for node, party in party_map.items():
                    idx = node_map.get(node)
                    sign = +1 if party == 'Democrat' else -1
                    R[edge_idx, idx] = 1 + sign * ratio
                    if cfg.networks.EDVW_params.W_type == 'random_uniform':
                        W[idx,edge_idx] = np.random.uniform(0, 1)
                    elif cfg.networks.EDVW_params.W_type == 'uniform':
                        W[idx,edge_idx] = 1
                    elif cfg.networks.EDVW_params.W_type == 'size_ratio':
                        W[idx,edge_idx] = len(party_map)


    elif cfg.networks.dataset_name in ['US_Cables_Clean_Ind']:
        for edge_idx, hyperedge in enumerate(hyperedges):
            #edge_idx = edge_map.get(frozenset(hyperedge), {})
            for entity in hyperedge:
                if entity not in node_map:
                    continue
                direction = edge_role_mapping[frozenset(hyperedge)].get(entity)
                idx = node_map[entity]
                if direction == ['From', 'To']:
                    R[edge_idx, idx] = 1.5 # 1.5
                elif direction == ['From']:
                    R[edge_idx, idx] = 2 # 2 
                elif direction == ['To']:
                    R[edge_idx, idx] = 1 # 1 
                if cfg.networks.EDVW_params.W_type == 'random_uniform':
                    W[idx,edge_idx] = np.random.uniform(0, 1)
                elif cfg.networks.EDVW_params.W_type == 'uniform':
                    W[idx,edge_idx] = 1
                elif cfg.networks.EDVW_params.W_type == 'size_ratio':
                    W[idx,edge_idx] = 1/len(hyperedges)           

        # === STEP 2: Normalize R so that each node has equal weight across its edges ===
        # This ensures that each node has the same weight among all hyperedges it belongs to for an EIVW hypergraph formulation
        for node_idx in range(R.shape[1]):
            nonzero_rows = R[:, node_idx].nonzero()[0]
            if len(nonzero_rows) > 0:
                R[nonzero_rows, node_idx] = 1 / len(nonzero_rows)

    elif cfg.networks.dataset_name in ['US_Cables_Clean','US_Cables_UNCLASSIFIED','email-eu','email-enron']:
        for i, hyperedge in enumerate(hyperedges):
            edge_idx = edge_map.get(frozenset(hyperedge), {})
            for entity in hyperedge:
                if entity not in node_map:
                    continue
                direction = edge_role_mapping[frozenset(hyperedge)].get(entity)
                idx = node_map[entity]
                if direction == ['From', 'To']:
                    R[edge_idx, idx] = 1.5 # 1.5
                elif direction == ['From']:
                    R[edge_idx, idx] = 2 # 2 
                elif direction == ['To']:
                    R[edge_idx, idx] = 1 # 1 
                if cfg.networks.EDVW_params.W_type == 'random_uniform':
                    W[idx,edge_idx] = np.random.uniform(0, 1)
                elif cfg.networks.EDVW_params.W_type == 'uniform':
                    W[idx,edge_idx] = 1
                elif cfg.networks.EDVW_params.W_type == 'size_ratio':
                    W[idx,edge_idx] = len(hyperedge)

    # METHOD 1 

    #normalize W  
    Wnorm=W/W.sum(axis=1)[:,None]
    #normalize R
    Rnorm = R / R.sum(axis=1)[:, None]
    # Create probability transition matrix P
    P_new = random_walk_P(Rnorm, Wnorm)

    # METHOD 2 
    P_old = random_walk_P_old(R, W)

    #Check if P is stochastic
    stochastic = is_row_stochastic(P_new)
    if not stochastic:
        raise ValueError("Hypergraph Transition matrix P_new is not row-stochastic. Each row must sum to 1.")
    else:
        print("Hypergraph Transition matrix P_new is row-stochastic. Each row sums to 1.")
    #Check if P is stochastic
    stochastic = is_row_stochastic(P_old)
    if not stochastic:
        raise ValueError("Hypergraph Transition matrix P_old is not row-stochastic. Each row must sum to 1.")
    else:
        print("Hypergraph Transition matrix P_old is row-stochastic. Each row sums to 1.")
    
    # Check if P_new and P_old are equal
    # Convert to dense for comparison
    P_new_dense = P_new.todense() if sp.issparse(P_new) else P_new
    P_old_dense = P_old.todense() if sp.issparse(P_old) else P_old

    if np.allclose(P_new_dense, P_old_dense):
        print("P_new and P_old are equal.")
    else:
        print("P_new and P_old are not equal.")

    return None

from collections import defaultdict

# Create matrix A, where A_{u,v} is given in Eq 10 in Chitra and Raphael, NeurIPS 2019
def compute_clique_P(R, W, *, drop_self_loops=False, check_stochasticity=False, tol=1e-12):
    """
    Clique RW:
      A[u,v] += ω(e) * γ_e(u) * γ_e(v) / δ(e)
      P = row-normalize(A)
    Assumes W is UN-normalized and carries a constant ω(e) on rows incident to edge e.
    """
    E, V = R.shape
    A = np.zeros((V, V), dtype=np.float64)

    # δ(e) = sum_v γ_e(v)
    delta_e = (np.array(R.sum(axis=1)).ravel() if sp.issparse(R) else R.sum(axis=1))
    if np.any(delta_e <= 0):
        raise ValueError("Some edges have δ(e)=0; cannot build clique projection.")

    # ω(e): take the max positive entry in column e of W
    WE = np.zeros(E, dtype=np.float64)
    if sp.issparse(W):
        W = W.tocsc()
        for e in range(E):
            col = W.getcol(e).data
            pos = col[col > 0]
            if pos.size == 0:
                # allow ω=0 (edge contributes nothing)
                WE[e] = 0.0
            else:
                WE[e] = float(pos.max())
    else:
        for e in range(E):
            col = W[:, e]
            pos = col[col > 0]
            WE[e] = float(pos.max()) if pos.size else 0.0

    # Build A
    if sp.issparse(R):
        R = R.tocsr()
        for e in range(E):
            if WE[e] == 0.0: 
                continue
            idx = R.indices[R.indptr[e]:R.indptr[e+1]]  # vertices in edge e
            vals = R.data[R.indptr[e]:R.indptr[e+1]]    # γ_e(v)
            if idx.size == 0:
                continue
            factor = WE[e] / delta_e[e]
            block = factor * np.outer(vals, vals)
            A[np.ix_(idx, idx)] += block
    else:
        for e in range(E):
            if WE[e] == 0.0:
                continue
            ge = R[e, :]                   # γ_e(:)
            if not np.any(ge):
                continue
            A += (WE[e] / delta_e[e]) * np.outer(ge, ge)

    if drop_self_loops:
        np.fill_diagonal(A, 0.0)

    # Row-normalize A → P
    rowsum = A.sum(axis=1, dtype=np.float64)
    P = np.zeros_like(A)
    np.divide(A, rowsum[:, None], out=P, where=(rowsum > 0)[:, None])

    if check_stochasticity:
        dev = np.max(np.abs(P.sum(axis=1) - 1.0))
        if dev > tol:
            raise ValueError(f"P rows do not sum to 1 (max dev {dev:.2e}).")
        if (P < -tol).any():
            raise ValueError("P has negative entries.")

    return P


def compute_gh_transition_matrix(R, W, allow_self_loops=False, check_stochasticity=False, tol=1e-12, return_A=False):
    """
    Build the clique-graph transition matrix P for a hypergraph with edge-dependent vertex weights.

    Inputs
    ------
    R : (E, V) array or csr_matrix, R[e, v] = γ_e(v)
    W : (V, E) array or csr_matrix, W[v, e] = ω(e) if v∈e else 0
    allow_self_loops : include w_{u,u} terms if True; otherwise set diag(A)=0
    check_stochasticity : verify rows of P sum to 1 (for rows with positive degree)
    tol : tolerance for stochasticity check
    return_A : also return the weighted adjacency A if True

    Returns
    -------
    P : (V, V) ndarray, row-stochastic on rows with positive degree
    (optional) A : (V, V) ndarray of clique weights
    """

    # Ensure arrays
    R = sp.csr_matrix(R) if sp.issparse(R) else np.asarray(R)
    W = sp.csr_matrix(W) if sp.issparse(W) else np.asarray(W)

    E, V = R.shape
    if (W.shape[0] != V) or (W.shape[1] != E):
        raise ValueError(f"Incompatible shapes: R {R.shape} vs W {W.shape} (expected W to be (V,E)).")

    # δ(e) = sum_v γ_e(v)
    delta = np.array(R.sum(axis=1)).ravel() if sp.issparse(R) else R.sum(axis=1)
    if np.any(delta <= 0):
        bad = np.where(delta <= 0)[0]
        raise ValueError(f"Found edges with δ(e) ≤ 0 at indices {bad[:5]} (…); check R.")

    # ω(e): any nonzero in column e of W is ω(e); max works if nonmembers are 0
    omega = np.array(W.max(axis=0)).ravel() if sp.issparse(W) else W.max(axis=0)
    if np.any(omega < 0):
        raise ValueError("ω(e) must be nonnegative.")

    coeff = omega / delta  # shape (E,)

    # A = R^T diag(coeff) R  (works for both dense and sparse)
    if sp.issparse(R):
        A = (R.T.multiply(coeff)) @ R   # (V,E)*(E,) scales columns; then @R gives (V,V)
        A = A.toarray()
    else:
        A = (R.T * coeff) @ R  # broadcasting multiplies each column of R^T by coeff

    # Remove self-loops unless requested
    if not allow_self_loops:
        np.fill_diagonal(A, 0.0)

    # Row-normalize: P = D^{-1} A
    row_sums = A.sum(axis=1)
    P = np.zeros_like(A, dtype=float)
    positive = row_sums > 0
    P[positive, :] = A[positive, :] / row_sums[positive, None]

    if check_stochasticity:
        ok = np.allclose(P[positive, :].sum(axis=1), 1.0, atol=tol, rtol=0)
        if not ok:
            raise ValueError("P is not row-stochastic within tolerance on rows with positive degree.")

    return (P, A) if return_A else P

def compute_projected_transition_matrix(R, W):
    """
    Compute projected graph using element-wise implementation from hypergraph.

    Parameters
    ----------
    R : scipy.sparse.csr_matrix
        Edge × Vertex matrix (|E| x |V|), with R[e, v] = γ_e(v)
    W : scipy.sparse.csr_matrix
        Vertex × Edge matrix (|V| x |E|), with W[v, e] = ω(e) if v ∈ e else 0

    Returns
    -------
    P : scipy.sparse.csr_matrix
        Projected graph matrix (|V| × |V|)
    """


    R = sp.csr_matrix(R)
    W = sp.csr_matrix(W)

    E, V = R.shape
    projected_data = defaultdict(float)

    # Step 1: Get ω(e) for each edge
    omega = np.array(W.max(axis=0)).flatten()
    print('omega', omega)
    # Step 2: Iterate over each edge
    for e in range(E):
        # Get all nodes in edge e
        nodes_in_e = R[e].nonzero()[1]
        if len(nodes_in_e) < 2:
            continue

        gamma_vals = R[e, nodes_in_e].toarray().flatten()
        delta_e = gamma_vals.sum()

        if delta_e == 0:
            continue

        w_e = omega[e]

        # Step 3: For each pair (u, v) in edge e
        for i in range(len(nodes_in_e)):
            u = nodes_in_e[i]
            γu = gamma_vals[i]
            for j in range(i, len(nodes_in_e)):
                v = nodes_in_e[j]
                γv = gamma_vals[j]

                contrib = w_e * γu * γv / delta_e

                # Accumulate to symmetric position
                projected_data[(u, v)] += contrib
                if u != v:
                    projected_data[(v, u)] += contrib

    # Step 4: Build sparse matrix
    rows, cols, data = zip(*[(u, v, val) for (u, v), val in projected_data.items()])
    P = sp.coo_matrix((data, (rows, cols)), shape=(V, V)).tocsr()

    return P


import numpy as np
from scipy.sparse import csr_matrix


def compute_weighted_adjacency_simple(R, W):
    """
    Simple element-wise implementation of the weighted adjacency matrix.
    
    Formula: w_{u,v} = ∑_{e∈E(u,v)} ω(e)γₑ(u)γₑ(v)/δ(e)
    
    Parameters:
    -----------
    R : numpy.ndarray, shape (|E|, |V|)
        Vertex-weight matrix with entries R(e, v) = γₑ(v)
    W : numpy.ndarray, shape (|V|, |E|)
        Hyperedge weight matrix with W(v, e) = ω(e) if v ∈ e, else 0
        
    Returns:
    --------
    numpy.ndarray, shape (|V|, |V|)
        Weighted adjacency matrix where entry (u,v) represents w_{u,v}
    """
    
    num_edges, num_vertices = R.shape
    
    # Initialize the result matrix
    w = np.zeros((num_vertices, num_vertices))
    
    # For each pair of vertices (u, v)
    for u in range(num_vertices):
        for v in range(num_vertices):
            
            total = 0.0
            
            # Sum over all hyperedges e
            for e in range(num_edges):
                
                # Check if both u and v are in hyperedge e
                # (both W[u,e] and W[v,e] should be non-zero)
                if W[u, e] > 0 and W[v, e] > 0:
                    
                    # Get ω(e) - the hyperedge weight
                    omega_e = W[u, e]  # Since W[v,e] = ω(e) when v ∈ e
                    
                    # Get γₑ(u) and γₑ(v) - the vertex weights for this hyperedge
                    gamma_e_u = R[e, u]
                    gamma_e_v = R[e, v]
                    
                    # Compute δ(e) = ∑_{v∈e} γₑ(v) - the hyperedge degree
                    delta_e = 0.0
                    for vertex in range(num_vertices):
                        if W[vertex, e] > 0:  # vertex is in hyperedge e
                            delta_e += R[e, vertex]
                    
                    # Add the contribution: ω(e) * γₑ(u) * γₑ(v) / δ(e)
                    if delta_e > 0:  # Avoid division by zero
                        contribution = omega_e * gamma_e_u * gamma_e_v / delta_e
                        total += contribution
            
            # Set the result
            w[u, v] = total
    P = csr_matrix(w)  # Convert if needed

    return w

def compute_pairwise_transition_matrix(R, W):
    """
    Vectorized version of weighted adjacency matrix computation.
    
    Formula: w_{u,v} = ∑_{e∈E(u,v)} ω(e)γₑ(u)γₑ(v)/δ(e)
    
    Parameters:
    -----------
    R : numpy.ndarray, shape (|E|, |V|)
        Vertex-weight matrix with entries R[e, v] = γₑ(v)
    W : numpy.ndarray, shape (|V|, |E|)
        Hyperedge weight matrix with W[v, e] = ω(e) if v ∈ e, else 0
        
    Returns:
    --------
    csr_matrix, shape (|V|, |V|)
        Weighted adjacency matrix
    """
    E, V = R.shape

    # Compute delta_e = ∑_{v∈e} γₑ(v) for each edge
    delta = R.sum(axis=1)  # shape (E,)

    # Compute ω(e) from W (all non-zero values in each column are equal)
    omega = np.max(W, axis=0)  # shape (E,)

    # Avoid division by zero
    delta = np.where(delta == 0, 1e-10, delta)

    # Rescale R: R'[e, v] = ω(e) * γₑ(v) / δ(e)
    scaled_R = (omega / delta)[:, None] * R  # shape (E, V)

    # Compute w = R'.T @ R' = ∑ₑ (ω(e) / δ(e)) * γₑ(u) * γₑ(v)
    w = scaled_R.T @ R  # shape (V, V)

    D_u = compute_weighted_degree_vector(R, W)
        # Step 6: Normalize rows of w by D_u to get transition probabilities
    P = np.divide(w.T, D_u).T  # row-normalize
    """
    # Normalize rows to make w row-stochastic
    row_sums = np.sum(w, axis=1, keepdims=True)
    row_sums = np.where(row_sums == 0, 1, row_sums)  # avoid division by 0
    P = w / row_sums
    """
    return csr_matrix(P)

def compute_weighted_degree_vector(R, W):
    """
    Compute the weighted degree vector d(u) = sum_{f in E(u)} ω(f) * γ_f(u)
    for all vertices u using R and W.

    Parameters:
    -----------
    R : scipy.sparse.csr_matrix or np.ndarray (shape |E| × |V|)
        Vertex-weight matrix with entries R[f, u] = γ_f(u)

    W : scipy.sparse.csr_matrix or np.ndarray (shape |V| × |E|)
        Hyperedge weight matrix with W[u, f] = ω(f) if u ∈ f, else 0

    Returns:
    --------
    d : np.ndarray, shape (|V|,)
        Weighted degree vector: d[u] = ∑_{f ∈ E(u)} ω(f) * γ_f(u)
    """
    # Ensure matrices are in compatible sparse format
    R = sp.csr_matrix(R)
    W = sp.csr_matrix(W)

    # Extract ω(f) as max along each column (assuming all nonzero values in column f equal ω(f))
    omega = np.array(W.max(axis=0).toarray()).flatten()

    # Multiply R[f, u] * ω(f) for each f, u
    weighted_R = R.multiply(omega[:, np.newaxis])  # shape (|E|, |V|)

    # Sum over edges (rows) for each vertex u to get degree
    d = np.array(weighted_R.sum(axis=0)).flatten()  # shape (|V|,)

    return d


def compare_matrices_old(A, B, tol=1e-8):
    # Check shapes first
    if A.shape != B.shape:
        return {
            "same_shape": False,
            "exact_equal": False,
            "close_equal": False
        }
    
    # If sparse, convert to CSR for consistency
    if sp.issparse(A) and sp.issparse(B):
        A_csr = A.tocsr()
        B_csr = B.tocsr()

        # Exact equality for sparse
        exact_equal = (A_csr != B_csr).nnz == 0

        # Close equality for sparse
        diff = (A_csr - B_csr).tocoo()
        close_equal = np.all(np.abs(diff.data) <= tol)

    else:
        # Ensure dense arrays
        A_dense = np.array(A)
        B_dense = np.array(B)

        exact_equal = np.array_equal(A_dense, B_dense)
        close_equal = np.allclose(A_dense, B_dense, atol=tol, rtol=0)

    return {
        "same_shape": True,
        "exact_equal": exact_equal,
        "close_equal": close_equal
    }

import numpy as np
import scipy.sparse as sp

def compare_matrices(A, B, tol=1e-6, rtol=0.0, check_proportional=False):
    import numpy as np
    import scipy.sparse as sp

    def _to_dense_float(x):
        if sp.issparse(x):
            x = x.tocsr().astype(np.float64).toarray()
        else:
            x = np.asarray(x)
            if x.dtype == object:
                x = x.astype(np.float64)
            else:
                x = x.astype(np.float64, copy=False)
        return x

    A_dense = _to_dense_float(A)
    B_dense = _to_dense_float(B)

    # Early shape check
    same_shape = A_dense.shape == B_dense.shape
    if not same_shape:
        return {"same_shape": False, "exact_equal": False, "close_equal": False}

    # Non-finite check (prevents isfinite TypeError inside allclose)
    if not (np.isfinite(A_dense).all() and np.isfinite(B_dense).all()):
        badA = np.argwhere(~np.isfinite(A_dense))
        badB = np.argwhere(~np.isfinite(B_dense))
        raise ValueError(
            f"Non-finite entries detected. "
            f"A has {badA.shape[0]} bad entries, B has {badB.shape[0]}."
        )

    exact_equal = np.array_equal(A_dense, B_dense)
    close_equal = np.allclose(A_dense, B_dense, atol=tol, rtol=rtol)

    out = {
        "same_shape": True,
        "exact_equal": exact_equal,
        "close_equal": close_equal,
    }

    if check_proportional:
        # Best scalar c minimizing ||A - cB||_F
        num = np.vdot(B_dense, A_dense).real
        den = np.vdot(B_dense, B_dense).real
        c = 0.0 if den == 0 else num / den
        resid = np.linalg.norm(A_dense - c * B_dense, ord="fro")
        base = max(np.linalg.norm(A_dense, ord="fro"), 1e-15)
        proportional = (resid / base) <= tol
        out.update({"proportional": proportional, "scale": c, "rel_error": resid / base})

    return out

def _check_proportionality_dense(A, B, tol):
    """Check if two dense matrices are proportional (B = k * A for some scalar k)"""
    # Handle zero matrices
    if np.allclose(A, 0, atol=tol) and np.allclose(B, 0, atol=tol):
        return True, None  # Both zero matrices are considered proportional
    
    if np.allclose(A, 0, atol=tol) or np.allclose(B, 0, atol=tol):
        return False, None  # One zero, one non-zero
    
    # Find non-zero elements in A to compute potential proportionality factors
    nonzero_mask = np.abs(A) > tol
    
    if not np.any(nonzero_mask):
        return False, None
    
    # Calculate ratios B[i,j] / A[i,j] for non-zero elements
    ratios = B[nonzero_mask] / A[nonzero_mask]
    """
    # Check if all ratios are approximately the same
    if len(ratios) == 0:
        return False, None
    """
    factor = ratios[0]
    if np.allclose(ratios, factor, atol=tol, rtol=tol):
        # Verify that B ≈ factor * A everywhere
        if np.allclose(B, factor * A, atol=tol, rtol=0):
            return True, factor
    
    return False, None

def _check_proportionality_sparse(A_csr, B_csr, tol):
    """Check if two sparse matrices are proportional"""
    # Convert to COO for easier element access
    A_coo = A_csr.tocoo()
    B_coo = B_csr.tocoo()
    
    # Handle zero matrices
    if A_coo.nnz == 0 and B_coo.nnz == 0:
        return True, None
    
    if A_coo.nnz == 0 or B_coo.nnz == 0:
        return False, None
    
    # Check if sparsity patterns are compatible
    # For proportionality, non-zero elements should be in the same positions
    A_pattern = set(zip(A_coo.row, A_coo.col))
    B_pattern = set(zip(B_coo.row, B_coo.col))
    
    # If B has non-zeros where A has zeros, they can't be proportional (unless factor is 0)
    if not B_pattern.issubset(A_pattern.union({(i, j) for i, j in B_pattern if abs(B_csr[i, j]) <= tol})):
        # Check if extra elements in B are effectively zero
        extra_elements = B_pattern - A_pattern
        if any(abs(B_csr[i, j]) > tol for i, j in extra_elements):
            return False, None
    
    # Get overlapping non-zero positions
    common_positions = A_pattern.intersection(B_pattern)
    
    if not common_positions:
        return False, None
    
    # Calculate ratios for common non-zero positions
    ratios = []
    for i, j in common_positions:
        a_val = A_csr[i, j]
        b_val = B_csr[i, j]
        if abs(a_val) > tol:  # Avoid division by very small numbers
            ratios.append(b_val / a_val)
    
    if not ratios:
        return False, None
    
    # Check if all ratios are approximately the same
    factor = ratios[0]
    if all(abs(r - factor) <= tol for r in ratios):
        # Verify proportionality holds for the entire matrix
        diff = (B_csr - factor * A_csr).tocoo()
        if np.all(np.abs(diff.data) <= tol):
            return True, factor
    
    return False, None

def compare_rows(A, B, tol=1e-8):
    if A.shape[1] != B.shape[1]:
        raise ValueError("Matrices must have the same number of columns to compare rows.")

    # Ensure consistent type
    if sp.issparse(A):
        A = A.tocsr()
    else:
        A = np.array(A)

    if sp.issparse(B):
        B = B.tocsr()
    else:
        B = np.array(B)

    exact_matches = 0
    close_matches = 0
    unmatched_rows = []

    for i in range(A.shape[0]):
        found_exact = False
        found_close = False
        for j in range(B.shape[0]):
            if sp.issparse(A) and sp.issparse(B):
                exact_equal = (A[i] != B[j]).nnz == 0
                diff = (A[i] - B[j]).tocoo()
                close_equal = np.all(np.abs(diff.data) <= tol)
            else:
                exact_equal = np.array_equal(A[i], B[j])
                close_equal = np.allclose(A[i], B[j], atol=tol, rtol=0)

            if exact_equal:
                found_exact = True
                found_close = True  # exact implies close
                break
            elif close_equal:
                found_close = True

        if found_exact:
            exact_matches += 1
        elif found_close:
            close_matches += 1
        else:
            unmatched_rows.append(i)

    return {
        "total_rows": A.shape[0],
        "exact_matches": exact_matches,
        "close_matches": close_matches,
    }
    
def compute_R_W_EDVW_robust(hyperedges, edge_role_mapping, node_map, edge_map, cfg, normalized=True):
    import numpy as np

    m = len(hyperedges)
    n = len(node_map)

    R = np.zeros((m, n), dtype=float)
    W = np.zeros((n, m), dtype=float)

    ds = cfg.networks.dataset_name
    W_type = cfg.networks.EDVW_params.W_type

    def set_W(idx_node, idx_edge, size_hint):
        if W_type == 'random_uniform':
            # If you ever use this, pass a seeded RNG from cfg for determinism
            W[idx_node, idx_edge] = np.random.uniform(0, 1)
        elif W_type == 'uniform':
            W[idx_node, idx_edge] = 1.0
        elif W_type == 'size_ratio':
            W[idx_node, idx_edge] = float(size_hint)
        else:
            raise ValueError(f"Unknown W_type: {W_type}")

    if ds in ['senate-bills', 'senate-committees']:
        for i, hyperedge in enumerate(hyperedges):
            roles = edge_role_mapping.get(frozenset(hyperedge), {})
            party_map = {
                node: roles[node][0]
                for node in hyperedge
                if node in roles and roles[node][0] in {'Democrat', 'Republican'}
            }

            dem = sum(p == 'Democrat' for p in party_map.values())
            rep = sum(p == 'Republican' for p in party_map.values())
            total = dem + rep
            size_hint = len(party_map) if party_map else 0

            if total == 0:
                continue

            if dem == total or rep == total:
                for node in party_map:
                    j = node_map[node]
                    R[i, j] = 1.0
                    set_W(j, i, size_hint)
            else:
                ratio = (dem - rep) / total
                for node, party in party_map.items():
                    j = node_map[node]
                    sign = +1 if party == 'Democrat' else -1
                    R[i, j] = 1.0 + sign * ratio
                    set_W(j, i, size_hint)

    elif ds in ['US_Cables_Clean_Ind']:
        for i, hyperedge in enumerate(hyperedges):
            roles = edge_role_mapping.get(frozenset(hyperedge), {})
            for entity in hyperedge:
                if entity not in node_map:
                    continue
                direction = roles.get(entity)
                j = node_map[entity]
                if direction == ['From', 'To']:
                    R[i, j] = 1.5
                elif direction == ['From']:
                    R[i, j] = 2.0
                elif direction == ['To']:
                    R[i, j] = 1.0
                set_W(j, i, len(hyperedge))

        # per-node normalization (their IND variant)
        for j in range(n):
            nz = R[:, j] != 0
            cnt = np.count_nonzero(nz)
            if cnt:
                R[nz, j] = 1.0 / cnt

    elif ds in ['US_Cables_Clean', 'US_Cables_UNCLASSIFIED', 'email-eu', 'email-enron']:
        for i, hyperedge in enumerate(hyperedges):
            roles = edge_role_mapping.get(frozenset(hyperedge), {})
            for entity in hyperedge:
                if entity not in node_map:
                    continue
                direction = roles.get(entity)
                j = node_map[entity]
                if direction == ['From', 'To']:
                    R[i, j] = 1.5
                elif direction == ['From']:
                    R[i, j] = 2.0
                elif direction == ['To']:
                    R[i, j] = 1.0
                set_W(j, i, len(hyperedge))

    else:
        raise ValueError(f"Unknown dataset_name: {ds}")

    if normalized:
        # row-normalize R (per-edge) and row-normalize W (per-node)
        R_sum = R.sum(axis=1, keepdims=True)
        R_sum[R_sum == 0] = 1.0
        R = R / R_sum

        W_sum = W.sum(axis=1, keepdims=True)
        W_sum[W_sum == 0] = 1.0
        W = W / W_sum

    return R, W



def compute_R_W_EDVW(hyperedges, edge_role_mapping, node_map, edge_map, cfg, normalized=True):
    m = len(hyperedges)
    n = len(node_map)


    R = np.zeros([m, n])
    W = np.zeros([n, m])


    if cfg.networks.dataset_name in ['senate-bills', 'senate-committees']:
        for edge_idx, hyperedge in enumerate(hyperedges):
            roles = edge_role_mapping.get(frozenset(hyperedge), {})
            edge_idx = edge_map.get(frozenset(hyperedge), {})
            # Classify nodes by party
            party_map = {
                node: roles[node][0]
                for node in hyperedge
                if node in roles and roles[node][0] in {'Democrat', 'Republican'}
            }

            dem_count = sum(1 for p in party_map.values() if p == 'Democrat')
            rep_count = sum(1 for p in party_map.values() if p == 'Republican')
            total = dem_count + rep_count

            # Compute weights
            if dem_count == total or rep_count == total:
                # Homogeneous party: assign weight 1 to all known-party nodes
                for node in party_map:
                    idx = node_map.get(node)
                    R[edge_idx, idx] = 1
                    if cfg.networks.EDVW_params.W_type == 'random_uniform':
                        W[idx,edge_idx] = np.random.uniform(0, 1)
                    elif cfg.networks.EDVW_params.W_type == 'uniform':
                        W[idx,edge_idx] = 1      
                    elif cfg.networks.EDVW_params.W_type == 'size_ratio':
                        W[idx,edge_idx] = len(party_map) 
            else:
                # Mixed-party: apply signed relative ratio
                ratio = (dem_count - rep_count) / total
                ratio_sign = np.sign(ratio)
                for node, party in party_map.items():
                    idx = node_map.get(node)
                    sign_party = +1 if party == 'Democrat' else -1
                    R[edge_idx, idx] = 1 + sign_party * ratio_sign * (1-np.abs(ratio))
                    if cfg.networks.EDVW_params.W_type == 'random_uniform':
                        W[idx,edge_idx] = np.random.uniform(0, 1)
                    elif cfg.networks.EDVW_params.W_type == 'uniform':
                        W[idx,edge_idx] = 1
                    elif cfg.networks.EDVW_params.W_type == 'size_ratio':
                        W[idx,edge_idx] = len(party_map)


    elif cfg.networks.dataset_name in ['US_Cables_Clean_Ind']:
        for edge_idx, hyperedge in enumerate(hyperedges):
            edge_idx = edge_map.get(frozenset(hyperedge), {})
            for entity in hyperedge:
                if entity not in node_map:
                    continue
                direction = edge_role_mapping[frozenset(hyperedge)].get(entity)
                idx = node_map[entity]
                if direction == ['From', 'To']:
                    R[edge_idx, idx] = 1.5 # 1.5
                elif direction == ['From']:
                    R[edge_idx, idx] = 2 # 2 
                elif direction == ['To']:
                    R[edge_idx, idx] = 1 # 1 
                if cfg.networks.EDVW_params.W_type == 'random_uniform':
                    W[idx,edge_idx] = np.random.uniform(0, 1)
                elif cfg.networks.EDVW_params.W_type == 'uniform':
                    W[idx,edge_idx] = 1
                elif cfg.networks.EDVW_params.W_type == 'size_ratio':
                    W[idx,edge_idx] = len(hyperedge)           

        # === STEP 2: Normalize R so that each node has equal weight across its edges ===
        # This ensures that each node has the same weight among all hyperedges it belongs to for an EIVW hypergraph formulation
        for node_idx in range(R.shape[1]):
            nonzero_rows = R[:, node_idx].nonzero()[0]
            if len(nonzero_rows) > 0:
                R[nonzero_rows, node_idx] = 1 / len(nonzero_rows)

    elif cfg.networks.dataset_name in ['US_Cables_Clean','US_Cables_Clean_Country','US_Cables_Clean_City','US_Cables_Clean_City_test','US_Cables_Clean_City_Ind','US_Cables_UNCLASSIFIED','email-eu','email-enron']:
        for i, hyperedge in enumerate(hyperedges):
            edge_idx = edge_map.get(frozenset(hyperedge), {})
            for entity in hyperedge:
                if entity not in node_map:
                    continue
                direction = edge_role_mapping[frozenset(hyperedge)].get(entity)
                idx = node_map[entity]
                if cfg.networks.dataset_name != 'US_Cables_Clean_City_Ind':
                    if direction == ['From', 'To']:
                        R[edge_idx, idx] = 1.5 
                    elif direction == ['From']:
                        R[edge_idx, idx] = 2  # 2 
                    elif direction == ['To']:
                        R[edge_idx, idx] = 1 # 1 
                else:
                    R[edge_idx, idx] = 1
                if cfg.networks.EDVW_params.W_type == 'random_uniform':
                    W[idx,edge_idx] = np.random.uniform(0, 1)
                elif cfg.networks.EDVW_params.W_type == 'uniform':
                    W[idx,edge_idx] = 1
                elif cfg.networks.EDVW_params.W_type == 'size_ratio':
                    W[idx,edge_idx] = len(hyperedge)

    if normalized:
        #normalize W  
        Wnorm =W/W.sum(axis=1)[:,None]
        #normalize R
        Rnorm = R / R.sum(axis=1)[:, None]
        return Rnorm, Wnorm
    else:
        return R, W
    


def build_pairwise_role_mapping_with_edge_list(all_edges, edge_role_mapping, cfg):
    """
    Builds a pairwise role/weight mapping and edge list.
    For 'senate-bills', computes weights per node in each pair using:
        weight = 1 + sign * ((#Dem - #Rep) / (#Dem + #Rep))
        sign = +1 if node is Democrat, -1 if Republican
        If all same party, assigns weight = 1

    Returns:
        cleaned_role_mapping: dict of pair -> dict of node -> [role or weight]
        cleaned_edge_list: list of (node1, node2)
    """
    pairwise_role_mapping = defaultdict(lambda: defaultdict(set))
    edge_list = set()

    for hyperedge in all_edges:
        he_set = frozenset(hyperedge)
        role_map = edge_role_mapping.get(he_set, {})

        # Filter valid party roles
        party_roles = {
            node: role_map[node][0]
            for node in hyperedge
            if node in role_map and role_map[node][0] in {"Democrat", "Republican"}
        }

        dem_count = sum(1 for p in party_roles.values() if p == "Democrat")
        rep_count = sum(1 for p in party_roles.values() if p == "Republican")
        total = dem_count + rep_count

        if total > 0:
            homogeneous = (dem_count == total or rep_count == total)
            ratio = (dem_count - rep_count) / total if not homogeneous else 0

        for i in range(len(hyperedge)):
            for j in range(i + 1, len(hyperedge)):
                e1 = list(hyperedge)[i]
                e2 = list(hyperedge)[j]
                pair = frozenset([e1, e2])
                edge_list.add(pair)

                if cfg.networks.dataset_name == 'senate-bills':
                    for e in (e1, e2):
                        party = party_roles.get(e)
                        if not party:
                            continue
                        sign = 1 if party == "Democrat" else -1
                        weight = 1 if total == 0 or homogeneous else round(1 + sign * ratio, 4)
                        pairwise_role_mapping[pair][e].add(weight)
                else:
                    if e1 in role_map:
                        pairwise_role_mapping[pair][e1].update(role_map[e1])
                    if e2 in role_map:
                        pairwise_role_mapping[pair][e2].update(role_map[e2])

    # Final cleanup
    cleaned_role_mapping = {
        pair: {entity: sorted(list(roles)) for entity, roles in role_dict.items()}
        for pair, role_dict in pairwise_role_mapping.items()
    }

    cleaned_edge_list = [tuple(sorted(pair)) for pair in edge_list]


    return cleaned_role_mapping, cleaned_edge_list


def compute_R_W_EDVW_clique_old(hyperedges, edge_role_mapping, node_map, cfg):
    """
    Constructs incidence matrix R and weights W from a pairwise edge list with role-aware weighting.
    """
    m = len(hyperedges)  # Number of hyperedges (pairs)
    n = len(node_map)    # Number of nodes

    R = np.zeros((m, n))
    W = np.zeros((n, m))

    if cfg.networks.EDVW_params.EDVW:
        for i, pair in enumerate(hyperedges):
            edge_key = frozenset(pair)
            role_dict = edge_role_mapping.get(edge_key, {})

            for entity in pair:
                if entity not in node_map:
                    continue
                node_idx = node_map[entity]
                roles = role_dict.get(entity, [])
                # Convert roles to numeric values
                role_values = []
                for r in roles:
                    if r == 'From':
                        role_values.append(2)
                    elif r == 'To':
                        role_values.append(1)
                if role_values:
                    mean_role_value = np.mean(role_values)
                else:
                    mean_role_value = 1  # default if no known roles

                R[i, node_idx] = mean_role_value
                if cfg.networks.EDVW_params.W_type == 'random_uniform':
                    W[node_idx,i] = np.random.uniform(0, 1)
                elif cfg.networks.EDVW_params.W_type == 'uniform':
                    W[node_idx,i] = 1
    return R, W

def compute_R_W_EDVW_clique(R_h):
    """
    Inputs
    ------
    R_h : (E_h, V) array
        Hypergraph vertex-weight matrix with R_h[e, u] = γ_e(u) and 0 if u ∉ e.

    Outputs
    -------
    R_c : (E_pairs, V) array
        Clique-graph vertex-weight matrix (per-edge rows).
    W_c : (V, E_pairs) array
        Clique-graph edge-weight incidence (columns are edges), with ω(e_uv)=2.
    DE_c : (E_pairs,) array
        Hyperedge-degree vector δ(e_uv) = sum of its row in R_c over {u,v}.
    DV_c : (V,) array
        Vertex-degree vector d(u) = sum_e ω(e) over edges incident to u = 2 * deg_clique(u).
    pairs : list of (u, v)
        Edge index map: row/column k corresponds to pair pairs[k] with u < v.
    """
    E_h, V = R_h.shape
    # Membership (boolean): X[e, v] = 1 iff v ∈ e
    X = (R_h > 0).astype(np.int8)

    # Co-occurrence counts: C[u, v] = number of hyperedges containing both u and v
    C = X.T @ X
    np.fill_diagonal(C, 0)

    # List of clique edges: all pairs with co-occurrence > 0 (u<v to avoid duplicates)
    us, vs = np.where(np.triu(C, k=1) > 0)
    pairs = list(zip(us.tolist(), vs.tolist()))
    E_pairs = len(pairs)

    # M[u, v] = sum_e R_h[e, u] * 1_{v ∈ e}
    # This equals ∑_{e: v∈e} γ_e(u), and since γ_e(u)=0 if u∉e, it is effectively ∑_{e: u,v∈e} γ_e(u)
    M = R_h.T @ X  # shape (V, V)

    # Build R_c
    R_c = np.zeros((E_pairs, V), dtype=R_h.dtype)
    for k, (u, v) in enumerate(pairs):
        R_c[k, u] = M[u, v]
        R_c[k, v] = M[v, u]
        # all other vertices get 0 by construction

    # Build W_c: each edge column has two entries == 2 at its endpoints
    W_c = np.zeros((V, E_pairs), dtype=R_h.dtype)
    for k, (u, v) in enumerate(pairs):
        W_c[u, k] = 2.0
        W_c[v, k] = 2.0

    # Degrees
    DE_c = R_c.sum(axis=1)               # δ(e_uv) = R(e_uv,u)+R(e_uv,v)
    DV_c = (W_c.sum(axis=1)).astype(R_h.dtype)  # each incident edge contributes 2 → 2*deg_clique(u)

    return R_c, W_c



def evaluate_scores_per_step_dict(scores_by_step, method, Em, cfg, experiment_type, seed=None):
    """
    Evaluate AUC and Precision@L for each step for one model/method.
    Returns list of dicts: [{"step": int, "method": str, "auc": float, "precision": float}, ...]
    """
    step_keys = sorted(scores_by_step.keys(), key=lambda s: int(s))
    n_em = len(Em)
    n_edges = len(scores_by_step[step_keys[0]][method])
    n_ef = n_edges - n_em
    if n_em <= 0 or n_ef <= 0:
        raise ValueError("Empty Em or Ef in step evaluation.")

    # Fixed sampling indices for fairness
    sample_size = min(n_em, n_ef)
    rng = np.random.default_rng()
    em_indices = rng.choice(n_em, size=sample_size, replace=False)
    ef_indices = rng.choice(n_ef, size=sample_size, replace=False)

    num_auc_samples = cfg['experiments'][experiment_type]['params']['num_auc_samples']
    L = cfg['experiments'][experiment_type]['params']['precision_candidates']

    results = []
    for k in step_keys:
        vec = np.asarray(scores_by_step[k][method])
        scores_em = vec[:n_em]
        scores_ef = vec[n_em:]

        sample_em = scores_em[em_indices]
        sample_ef = scores_ef[ef_indices]

        auc_val, n_samples = compute_sampled_auc(sample_em, sample_ef, n=num_auc_samples)
        precision_val = compute_precision_at_L(scores_em, scores_ef, L=L)

        results.append({
            "step": int(k),
            "method": method,
            "n_samples": n_samples,
            "auc": float(auc_val),
            "precision": float(precision_val)
        })

    return results


def compute_sampled_auc(R1, R0, n=1000, seed=None):
    """
    Compute sampled AUC by performing n pairwise comparisons between scores from R1 and R0.
    
    R1: list or array of scores for true/missing edges
    R0: list or array of scores for fake/non-existent edges
    n: number of random comparisons
    seed: optional random seed for reproducibility
    """
    if seed is not None:
        np.random.seed(seed)

    R1 = np.array(R1)
    R0 = np.array(R0)

    if n > len(R1) * len(R0):
        n = len(R1) * len(R0)
        print(f"Warning: n reduced to {n} due to insufficient pairs.")
    
    gt = 0  # R1 > R0
    eq = 0  # R1 == R0

    for _ in range(n):
        s1 = np.random.choice(R1)
        s0 = np.random.choice(R0)
        if s1 > s0:
            gt += 1
        elif s1 == s0:
            eq += 1

    auc = (gt + 0.5 * eq) / n
    return auc, n

def compute_precision_at_L(scores_em_classic, scores_ef_classic, L=100):
    """
    Computes precision@L: the fraction of correctly ranked Em edges among top-L predictions.

    Parameters:
    -----------
    scores_em_classic : list of float
        Scores of true missing edges (Em)
    scores_ef_classic : list of float
        Scores of fake (negative) edges (Ef)
    L : int
        Number of top-ranked candidates to evaluate precision over

    Returns:
    --------
    precision : float
        Precision at L (correct Em edges in top L / L)
    """
    # Label edges: 1 for Em (true), 0 for Ef (fake)
    all_scores = [(score, 1) for score in scores_em_classic] + [(score, 0) for score in scores_ef_classic]

    # Sort all edges by score in descending order
    all_scores_sorted = sorted(all_scores, key=lambda x: x[0], reverse=True)

    # Take top L and count how many are true (Em)
    top_L = all_scores_sorted[:L]
    num_true_in_top_L = sum(label for _, label in top_L)

    # Compute precision
    precision = num_true_in_top_L / L
    return precision

import math
def compare_effective_reports_over_K(
    report1: dict,
    report2: dict,
    label1: str = "A",
    label2: str = "B",
    macro_metrics: tuple = ("recall_mean", "precision_mean", "ndcg_mean", "mrr_mean", "map_mean", "any_hit_rate"),
    micro_metrics: tuple = ("recall", "precision", "ndcg_mean", "mrr_mean", "map_mean", "any_hit_rate"),
    include_support: bool = True,
    aggregate_summary: bool = False,
    make_plots: bool = True,
    show_plots: bool = True,
):
    """
    Compare 2 ranking reports (as returned by compute_topN_ranking_report) on the
    **effective** bins over K.

    For each K and each effective N (N_eff) present in either report:
      - Show values for report1 (label1) and report2 (label2) for selected macro & micro metrics.
      - Compute deltas: delta = report2 - report1.
      - Optionally include support fields (macro: n_em_contrib; micro: n_trials, sum_m, sum_Neff_den).

    If `make_plots=True`, also produces one figure per K:
      - 2 rows: macro (top) and micro (bottom).
      - One column per metric in macro_metrics / micro_metrics.
      - Thick lines for label1 and label2, dashed line for delta.

    Parameters
    ----------
    report1, report2 : dict
        Outputs of `compute_topN_ranking_report(..., store="effective" or "both")`.
    label1, label2 : str
        Names for the two systems (used as keys in the output and in the legend).
    macro_metrics : tuple[str]
        Macro metrics to compare. Must match keys found under report[K]['effective'][N_eff]['macro'].
    micro_metrics : tuple[str]
        Micro metrics to compare. Must match keys found under report[K]['effective'][N_eff]['micro'].
    include_support : bool
        If True, also include support counts (macro: n_em_contrib; micro: n_trials, sum_m, sum_Neff_den).
    aggregate_summary : bool
        If True, add a `_summary` section averaging deltas across all available (K, N_eff).
    make_plots : bool
        If True, generate matplotlib plots of the metrics over N_eff for each K.
    show_plots : bool
        If True and `make_plots=True`, call plt.show() for each figure.

    Returns
    -------
    out : dict
        {
          K: {
            'available_neff': [...],
            N_eff: {
              'macro': {
                 label1: {metric: val, ...},
                 label2: {metric: val, ...},
                 'delta': {metric: val2 - val1, ...},
                 # (optional) 'support': {'n_em_contrib_1': int, 'n_em_contrib_2': int}
              },
              'micro': {
                 label1: {...}, label2: {...}, 'delta': {...},
                 # (optional) 'support': {'n_trials_1': int, 'n_trials_2': int, 'sum_m_1': ..., ...}
              }
            }
          },
          '_summary': { 'macro': {...}, 'micro': {...} }  # only if aggregate_summary=True
        }
    """
    def _get_effective(rpt, K):
        if K not in rpt:
            return {}
        if "effective" not in rpt[K]:
            # If someone stored only "requested", we refuse: this comparator is for "effective".
            return {}
        return rpt[K]["effective"]

    def _pick(d, keys):
        return {k: d.get(k, float("nan")) for k in keys}

    out = {}
    # For global summaries of deltas
    macro_deltas_all = {m: [] for m in macro_metrics}
    micro_deltas_all = {m: [] for m in micro_metrics}

    for K in sorted(set(report1.keys()) | set(report2.keys())):
        eff1 = _get_effective(report1, K)
        eff2 = _get_effective(report2, K)
        if not eff1 and not eff2:
            continue

        neffs = sorted(set(eff1.keys()) | set(eff2.keys()))
        K_block = {"available_neff": neffs}

        for neff in neffs:
            macro = {}
            micro = {}

            mac1 = eff1.get(neff, {}).get("macro", {})
            mac2 = eff2.get(neff, {}).get("macro", {})
            mi1 = eff1.get(neff, {}).get("micro", {})
            mi2 = eff2.get(neff, {}).get("micro", {})

            # ---- MACRO
            m1_vals = _pick(mac1, macro_metrics)
            m2_vals = _pick(mac2, macro_metrics)
            m_delta = {k: (m2_vals[k] - m1_vals[k]) for k in macro_metrics}

            macro[label1] = m1_vals
            macro[label2] = m2_vals
            macro["delta"] = m_delta

            if include_support:
                macro["support"] = {
                    "n_em_contrib_1": mac1.get("n_em_contrib", 0),
                    "n_em_contrib_2": mac2.get("n_em_contrib", 0),
                }

            # collect for global summary
            for k, v in m_delta.items():
                # skip NaN
                if not (isinstance(v, float) and v != v):
                    macro_deltas_all[k].append(v)

            # ---- MICRO
            u1_vals = _pick(mi1, micro_metrics)
            u2_vals = _pick(mi2, micro_metrics)
            u_delta = {k: (u2_vals[k] - u1_vals[k]) for k in micro_metrics}

            micro[label1] = u1_vals
            micro[label2] = u2_vals
            micro["delta"] = u_delta

            if include_support:
                micro["support"] = {
                    "n_trials_1": mi1.get("n_trials", 0),
                    "n_trials_2": mi2.get("n_trials", 0),
                    "sum_m_1": mi1.get("sum_m", 0),
                    "sum_m_2": mi2.get("sum_m", 0),
                    "sum_Neff_den_1": mi1.get("sum_Neff_den", mi1.get("sum_Neff_den", 0)),
                    "sum_Neff_den_2": mi2.get("sum_Neff_den", mi2.get("sum_Neff_den", 0)),
                }

            K_block[neff] = {"macro": macro, "micro": micro}

            # collect for global summary
            for k, v in u_delta.items():
                if not (isinstance(v, float) and v != v):
                    micro_deltas_all[k].append(v)

        out[K] = K_block

    if aggregate_summary:
        def _avg(xs):
            xs = [x for x in xs if not (isinstance(x, float) and x != x)]
            return (sum(xs) / len(xs)) if xs else 0.0

        out["_summary"] = {
            "macro": {k: _avg(vs) for k, vs in macro_deltas_all.items()},
            "micro": {k: _avg(vs) for k, vs in micro_deltas_all.items()},
        }

    # ---------- PLOTTING ----------
    if make_plots:
        import matplotlib.pyplot as plt

        def _plot_comparison_over_K(
            out_dict,
            macro_metrics,
            micro_metrics,
            label1,
            label2,
            show_plots=True,
        ):
            # Ks except the optional "_summary"
            Ks = [k for k in out_dict.keys() if k != "_summary"]

            for K in Ks:
                block = out_dict[K]
                neffs = block.get("available_neff", [])
                if not neffs:
                    continue

                n_macro = len(macro_metrics)
                n_micro = len(micro_metrics)
                ncols = max(n_macro, n_micro)
                nrows = 2  # macro row + micro row

                fig, axes = plt.subplots(
                    nrows,
                    ncols,
                    figsize=(4 * ncols, 3.5 * nrows),
                    squeeze=False,
                )

                fig.suptitle(f"Comparison over N_eff (K={K})", fontsize=14)

                # Helper to safely check if all values are NaN
                def _all_nan(values):
                    valid = [
                        v for v in values
                        if not (isinstance(v, float) and v != v)
                    ]
                    return len(valid) == 0

                # ---- MACRO ROW (row 0)
                for j, metric in enumerate(macro_metrics):
                    ax = axes[0, j]

                    y1 = [
                        block[neff]["macro"][label1].get(metric, float("nan"))
                        for neff in neffs
                    ]
                    y2 = [
                        block[neff]["macro"][label2].get(metric, float("nan"))
                        for neff in neffs
                    ]
                    yd = [
                        block[neff]["macro"]["delta"].get(metric, float("nan"))
                        for neff in neffs
                    ]

                    if _all_nan(y1 + y2 + yd):
                        ax.set_visible(False)
                        continue

                    ax.plot(
                        neffs, y1,
                        linewidth=2.5,
                        linestyle="-",
                        label=label1,
                    )
                    ax.plot(
                        neffs, y2,
                        linewidth=2.5,
                        linestyle="--",
                        label=label2,
                    )

                    # Optional delta on secondary axis
                    ax2 = ax.twinx()
                    ax2.plot(
                        neffs, yd,
                        linewidth=1.8,
                        linestyle=":",
                        label="delta",
                    )
                    ax2.axhline(0.0, linewidth=1.0, linestyle=":")

                    ax.set_xlabel("N_eff")
                    ax.set_ylabel(metric)
                    ax.set_title(f"Macro: {metric}")

                    # Combined legend (primary + secondary)
                    lines, labels = ax.get_legend_handles_labels()
                    lines2, labels2 = ax2.get_legend_handles_labels()
                    ax.legend(
                        lines + lines2,
                        labels + labels2,
                        fontsize=8,
                        loc="best",
                    )

                # ---- MICRO ROW (row 1)
                for j, metric in enumerate(micro_metrics):
                    ax = axes[1, j]

                    y1 = [
                        block[neff]["micro"][label1].get(metric, float("nan"))
                        for neff in neffs
                    ]
                    y2 = [
                        block[neff]["micro"][label2].get(metric, float("nan"))
                        for neff in neffs
                    ]
                    yd = [
                        block[neff]["micro"]["delta"].get(metric, float("nan"))
                        for neff in neffs
                    ]

                    if _all_nan(y1 + y2 + yd):
                        ax.set_visible(False)
                        continue

                    ax.plot(
                        neffs, y1,
                        linewidth=2.5,
                        linestyle="-",
                        label=label1,
                    )
                    ax.plot(
                        neffs, y2,
                        linewidth=2.5,
                        linestyle="--",
                        label=label2,
                    )

                    ax2 = ax.twinx()
                    ax2.plot(
                        neffs, yd,
                        linewidth=1.8,
                        linestyle=":",
                        label="delta",
                    )
                    ax2.axhline(0.0, linewidth=1.0, linestyle=":")

                    ax.set_xlabel("N_eff")
                    ax.set_ylabel(metric)
                    ax.set_title(f"Micro: {metric}")

                    lines, labels = ax.get_legend_handles_labels()
                    lines2, labels2 = ax2.get_legend_handles_labels()
                    ax.legend(
                        lines + lines2,
                        labels + labels2,
                        fontsize=8,
                        loc="best",
                    )

                # Hide unused axes if any (e.g. when n_macro < ncols)
                for j in range(len(macro_metrics), ncols):
                    axes[0, j].set_visible(False)
                for j in range(len(micro_metrics), ncols):
                    axes[1, j].set_visible(False)

                fig.tight_layout(rect=[0, 0.03, 1, 0.95])

                if show_plots:
                    plt.show()

        _plot_comparison_over_K(
            out,
            macro_metrics=macro_metrics,
            micro_metrics=micro_metrics,
            label1=label1,
            label2=label2,
            show_plots=show_plots,
        )

    return out



def compute_topN_ranking_report(
    clique_trials_over_k,
    topNs=(1, 3, 5, 10),
    min_nodes_relevant: int = 1,
    store: str = "both",   # {"requested","effective","both"}
):
    """
    Build Top-N ranking reports for each K from:
        clique_trials_over_k[K][em_key] = list_of_trial_dicts

    - "requested": metrics keyed by the *requested* N in topNs.
    - "effective": metrics keyed by the *actual* N_eff used per trial,
                   with N_eff = min(N, #candidates). Per trial we dedupe:
                   the first requested N that yields a given N_eff is kept,
                   later Ns with same N_eff are ignored.

    Relevance threshold:
      A candidate hyperedge is *relevant* (for NDCG/MRR/MAP) iff it adds at least
      `min_nodes_relevant` **new** true-missing nodes to the union so far.

    Node-level metrics still count distinct correct nodes recovered in the union.

    Per-trial metrics @N (or @N_eff):
      - hits:        # distinct true-missing nodes recovered in the union of first N candidates
      - recall:      hits / m, with m = |target_missing|
      - precision:   hits / N_eff_den, with N_eff_den = min(N, #candidates) (≥1)
      - ndcg:        DCG of binary relevance (1 if gained>=threshold), with
                     IDCG = sum_{j=1..min(N_eff, floor(m/min_nodes_relevant))} 1/log2(j+1)
      - any_hit:     1 if hits>0 else 0
      - mrr:         1/rank of first relevant candidate (else 0)
      - map:         AP over top N_eff (binary relevance),
                     denominator = max(1, min(N_eff, floor(m/min_nodes_relevant)))

    Aggregation:
      - Macro: for each Em, average its trials; then average these Em-means across Em.
      - Micro: pool all trials directly.
    """
    if min_nodes_relevant < 1:
        raise ValueError("min_nodes_relevant must be >= 1")
    if store not in {"requested","effective","both"}:
        raise ValueError("store must be 'requested', 'effective', or 'both'.")

    topNs = tuple(sorted(set(topNs)))  # ensure ascending & unique

    def _mean_std(xs):
        n = len(xs)
        if n == 0:
            return (0.0, 0.0)
        mu = sum(xs) / n
        if n == 1:
            return (mu, 0.0)
        var = sum((x - mu) ** 2 for x in xs) / (n - 1)
        return (mu, math.sqrt(var))

    def _extract_completed_list(trial):
        """Return ranked list of COMPLETED candidate edges (each as a set of nodes)."""
        preserved = set(trial.get('preserved', []))

        if 'topN_candidates' in trial and isinstance(trial['topN_candidates'], list):
            comps = []
            for item in trial['topN_candidates']:
                comp = item.get('completed') or item.get('nodes') or item.get('edge')
                if comp is None and 'guessed' in item:
                    comp = list(preserved) + list(item['guessed'])
                if comp is not None:
                    comps.append(set(comp))
            if comps:
                return comps

        for key in ('topN_completed', 'topN'):
            if key in trial and isinstance(trial[key], list) and trial[key]:
                return [set(c) for c in trial[key]]

        if 'completed' in trial:
            return [set(trial['completed'])]

        return []

    def _trial_metrics_at_N(trial, N):
        """Compute metrics for requested N; also return N_eff used."""
        preserved = set(trial.get('preserved', []))
        true_missing = set(trial.get('target_missing', []))
        m = len(true_missing)
        candidates_completed = _extract_completed_list(trial)
        num_cand = len(candidates_completed)

        if m == 0 or num_cand == 0 or N <= 0:
            return {
                'hits': 0.0, 'recall': 0.0,
                'precision': 0.0, 'ndcg': 0.0,
                'any_hit': 0, 'mrr': 0.0, 'map': 0.0,
                'm': m, 'N_eff': 0, 'num_candidates': num_cand
            }

        cand_missing = [comp - preserved for comp in candidates_completed]
        N_eff = min(N, num_cand)                 # how many candidates we actually use
        N_eff_den = max(1, N_eff)                # avoid div by 0 in degenerate cases

        found_nodes = set()
        hits = 0

        # NDCG/AP/MRR with binary candidate relevance under threshold
        dcg = 0.0
        first_rel_rank = None
        rel_seen_count = 0
        ap_accum = 0.0

        # Max #relevant candidates possible given threshold & N_eff
        max_rels_possible = min(N_eff, m // min_nodes_relevant)

        for i in range(N_eff):
            gained = (cand_missing[i] & true_missing) - found_nodes
            gained_cnt = len(gained)

            if gained_cnt > 0:
                hits += gained_cnt
                found_nodes.update(gained)

            if gained_cnt >= min_nodes_relevant:
                if first_rel_rank is None:
                    first_rel_rank = i + 1
                rel_seen_count += 1
                ap_accum += (rel_seen_count / (i + 1))
                # DCG with log2(rank+1)
                dcg += 1.0 / math.log2((i + 1) + 1)

        recall = (hits / m) if m > 0 else 0.0
        precision = hits / N_eff_den

        # Ideal DCG and AP denominator aligned to the threshold & N_eff
        idcg = sum(1.0 / math.log2(r + 1) for r in range(2, max_rels_possible + 2))  # ranks 1..max_rels -> r+1 in log
        ndcg = (dcg / idcg) if idcg > 0 else 0.0

        mrr = (1.0 / first_rel_rank) if first_rel_rank is not None else 0.0
        denom_ap = max(1, max_rels_possible)
        ap = ap_accum / denom_ap

        any_hit = 1 if hits > 0 else 0

        return {
            'hits': float(hits), 'recall': float(recall), 'precision': float(precision),
            'ndcg': float(ndcg), 'any_hit': any_hit, 'mrr': float(mrr), 'map': float(ap),
            'm': m, 'N_eff': int(N_eff), 'num_candidates': int(num_cand)
        }

    # ---- Report containers per K
    report = {}

    for K, em_dict in clique_trials_over_k.items():
        out_K = {}

        # ---------- REQUESTED bins ----------
        if store in {"requested", "both"}:
            req_macro_bins = {
                N: {'hits': [], 'recall': [], 'precision': [], 'ndcg': [], 'any_hit': [],
                    'mrr': [], 'map': []}
                for N in topNs
            }
            req_micro = {
                N: {'hits': 0.0, 'sum_m': 0, 'sum_Neff_den': 0, 'n_trials': 0,
                    'ndcgs': [], 'any_hits': [], 'mrrs': [], 'maps': []}
                for N in topNs
            }

        # ---------- EFFECTIVE bins ----------
        if store in {"effective", "both"}:
            eff_macro_bins = {}   # N_eff -> lists (filled lazily)
            eff_micro = {}        # N_eff -> aggregates (filled lazily)

        # Iterate edges
        for em_key, trials in em_dict.items():
            if not trials:
                continue

            # Per-Em accumulators
            if store in {"requested", "both"}:
                em_req = {N: {'hits': [], 'rec': [], 'prec': [], 'ndcg': [], 'any': [], 'mrr': [], 'map': []}
                          for N in topNs}

            if store in {"effective", "both"}:
                # Dedupe effective N within this Em/trial set
                # We’ll collect per-N_eff trial metrics here first
                em_eff = {}  # N_eff -> lists of trial metrics

            # Loop trials
            for tr in trials:
                # For effective: remember which N_eff already recorded for this trial
                seen_neff_this_trial = set()

                for N in topNs:
                    mt = _trial_metrics_at_N(tr, N)

                    # ----- requested bins -----
                    if store in {"requested", "both"}:
                        em_req[N]['hits'].append(mt['hits'])
                        em_req[N]['rec'].append(mt['recall'])
                        em_req[N]['prec'].append(mt['precision'])
                        em_req[N]['ndcg'].append(mt['ndcg'])
                        em_req[N]['any'].append(mt['any_hit'])
                        em_req[N]['mrr'].append(mt['mrr'])
                        em_req[N]['map'].append(mt['map'])

                        req_micro[N]['hits'] += mt['hits']
                        req_micro[N]['sum_m'] += mt['m']
                        # precision denominator uses N_eff_den
                        req_micro[N]['sum_Neff_den'] += max(1, mt['N_eff'])
                        req_micro[N]['n_trials'] += 1
                        req_micro[N]['ndcgs'].append(mt['ndcg'])
                        req_micro[N]['any_hits'].append(mt['any_hit'])
                        req_micro[N]['mrrs'].append(mt['mrr'])
                        req_micro[N]['maps'].append(mt['map'])

                    # ----- effective bins -----
                    if store in {"effective", "both"}:
                        neff = mt['N_eff']
                        if neff == 0:
                            # keep a bin for 0 only if you want; commonly skipped
                            continue
                        # Deduplicate: only first requested N that produces this N_eff per trial
                        if neff in seen_neff_this_trial:
                            continue
                        seen_neff_this_trial.add(neff)

                        if neff not in em_eff:
                            em_eff[neff] = {'hits': [], 'rec': [], 'prec': [], 'ndcg': [], 'any': [], 'mrr': [], 'map': []}
                        em_eff[neff]['hits'].append(mt['hits'])
                        em_eff[neff]['rec'].append(mt['recall'])
                        em_eff[neff]['prec'].append(mt['precision'])
                        em_eff[neff]['ndcg'].append(mt['ndcg'])
                        em_eff[neff]['any'].append(mt['any_hit'])
                        em_eff[neff]['mrr'].append(mt['mrr'])
                        em_eff[neff]['map'].append(mt['map'])

                        if neff not in eff_micro:
                            eff_micro[neff] = {'hits': 0.0, 'sum_m': 0, 'sum_Neff_den': 0, 'n_trials': 0,
                                               'ndcgs': [], 'any_hits': [], 'mrrs': [], 'maps': []}
                        eff_micro[neff]['hits'] += mt['hits']
                        eff_micro[neff]['sum_m'] += mt['m']
                        eff_micro[neff]['sum_Neff_den'] += max(1, neff)
                        eff_micro[neff]['n_trials'] += 1
                        eff_micro[neff]['ndcgs'].append(mt['ndcg'])
                        eff_micro[neff]['any_hits'].append(mt['any_hit'])
                        eff_micro[neff]['mrrs'].append(mt['mrr'])
                        eff_micro[neff]['maps'].append(mt['map'])

            # After all trials for this Em, push Em means to macro bins
            if store in {"requested", "both"}:
                for N in topNs:
                    L = len(em_req[N]['hits'])
                    if L == 0:
                        continue
                    req_macro_bins[N]['hits'].append(sum(em_req[N]['hits'])/L)
                    req_macro_bins[N]['recall'].append(sum(em_req[N]['rec'])/L)
                    req_macro_bins[N]['precision'].append(sum(em_req[N]['prec'])/L)
                    req_macro_bins[N]['ndcg'].append(sum(em_req[N]['ndcg'])/L)
                    req_macro_bins[N]['any_hit'].append(sum(em_req[N]['any'])/L)
                    req_macro_bins[N]['mrr'].append(sum(em_req[N]['mrr'])/L)
                    req_macro_bins[N]['map'].append(sum(em_req[N]['map'])/L)

            if store in {"effective", "both"} and em_eff:
                for neff, bags in em_eff.items():
                    L = len(bags['hits'])
                    if L == 0:
                        continue
                    if neff not in eff_macro_bins:
                        eff_macro_bins[neff] = {'hits': [], 'recall': [], 'precision': [], 'ndcg': [],
                                                'any_hit': [], 'mrr': [], 'map': []}
                    eff_macro_bins[neff]['hits'].append(sum(bags['hits'])/L)
                    eff_macro_bins[neff]['recall'].append(sum(bags['rec'])/L)
                    eff_macro_bins[neff]['precision'].append(sum(bags['prec'])/L)
                    eff_macro_bins[neff]['ndcg'].append(sum(bags['ndcg'])/L)
                    eff_macro_bins[neff]['any_hit'].append(sum(bags['any'])/L)
                    eff_macro_bins[neff]['mrr'].append(sum(bags['mrr'])/L)
                    eff_macro_bins[neff]['map'].append(sum(bags['map'])/L)

        # ---- Build summaries
        if store in {"requested", "both"}:
            K_requested = {}
            n_em = len(em_dict)
            for N in topNs:
                hits_mu, hits_sd = _mean_std(req_macro_bins[N]['hits'])
                rec_mu,  rec_sd  = _mean_std(req_macro_bins[N]['recall'])
                pre_mu,  pre_sd  = _mean_std(req_macro_bins[N]['precision'])
                ndcg_mu, ndcg_sd = _mean_std(req_macro_bins[N]['ndcg'])
                any_mu,  any_sd  = _mean_std(req_macro_bins[N]['any_hit'])
                mrr_mu,  mrr_sd  = _mean_std(req_macro_bins[N]['mrr'])
                map_mu,  map_sd  = _mean_std(req_macro_bins[N]['map'])

                micro = req_micro[N]
                micro_hits = micro['hits']
                micro_sum_m = micro['sum_m']
                micro_sum_Neff_den = micro['sum_Neff_den']
                micro_n = micro['n_trials']
                micro_recall = (micro_hits / micro_sum_m) if micro_sum_m > 0 else 0.0
                micro_precision = (micro_hits / micro_sum_Neff_den) if micro_sum_Neff_den > 0 else 0.0
                micro_ndcg_mean = sum(micro['ndcgs'])/micro_n if micro_n > 0 else 0.0
                micro_any_rate  = sum(micro['any_hits'])/micro_n if micro_n > 0 else 0.0
                micro_mrr_mean  = sum(micro['mrrs'])/micro_n if micro_n > 0 else 0.0
                micro_map_mean  = sum(micro['maps'])/micro_n if micro_n > 0 else 0.0

                K_requested[N] = {
                    'macro': {
                        'hits_mean': hits_mu, 'hits_std': hits_sd,
                        'recall_mean': rec_mu, 'recall_std': rec_sd,
                        'precision_mean': pre_mu, 'precision_std': pre_sd,
                        'ndcg_mean': ndcg_mu, 'ndcg_std': ndcg_sd,
                        'mrr_mean': mrr_mu, 'mrr_std': mrr_sd,
                        'map_mean': map_mu, 'map_std': map_sd,
                        'any_hit_rate': any_mu,
                        'n_em': n_em,
                    },
                    'micro': {
                        'hits': micro_hits,
                        'recall': micro_recall,
                        'precision': micro_precision,
                        'ndcg_mean': micro_ndcg_mean,
                        'mrr_mean': micro_mrr_mean,
                        'map_mean': micro_map_mean,
                        'any_hit_rate': micro_any_rate,
                        'n_trials': micro_n,
                        'sum_m': micro_sum_m,
                    }
                }
            out_K['requested'] = K_requested

        if store in {"effective", "both"}:
            K_effective = {}
            # Sort effective N keys for readability
            for neff in sorted(eff_macro_bins.keys()):
                hits_mu, hits_sd = _mean_std(eff_macro_bins[neff]['hits'])
                rec_mu,  rec_sd  = _mean_std(eff_macro_bins[neff]['recall'])
                pre_mu,  pre_sd  = _mean_std(eff_macro_bins[neff]['precision'])
                ndcg_mu, ndcg_sd = _mean_std(eff_macro_bins[neff]['ndcg'])
                any_mu,  any_sd  = _mean_std(eff_macro_bins[neff]['any_hit'])
                mrr_mu,  mrr_sd  = _mean_std(eff_macro_bins[neff]['mrr'])
                map_mu,  map_sd  = _mean_std(eff_macro_bins[neff]['map'])

                micro = eff_micro.get(neff, {'hits':0,'sum_m':0,'sum_Neff_den':0,'n_trials':0,
                                             'ndcgs':[],'any_hits':[],'mrrs':[],'maps':[]})
                micro_hits = micro['hits']
                micro_sum_m = micro['sum_m']
                micro_sum_Neff_den = micro['sum_Neff_den']
                micro_n = micro['n_trials']
                micro_recall = (micro_hits / micro_sum_m) if micro_sum_m > 0 else 0.0
                micro_precision = (micro_hits / micro_sum_Neff_den) if micro_sum_Neff_den > 0 else 0.0
                micro_ndcg_mean = sum(micro['ndcgs'])/micro_n if micro_n > 0 else 0.0
                micro_any_rate  = sum(micro['any_hits'])/micro_n if micro_n > 0 else 0.0
                micro_mrr_mean  = sum(micro['mrrs'])/micro_n if micro_n > 0 else 0.0
                micro_map_mean  = sum(micro['maps'])/micro_n if micro_n > 0 else 0.0

                K_effective[neff] = {
                    'macro': {
                        'hits_mean': hits_mu, 'hits_std': hits_sd,
                        'recall_mean': rec_mu, 'recall_std': rec_sd,
                        'precision_mean': pre_mu, 'precision_std': pre_sd,
                        'ndcg_mean': ndcg_mu, 'ndcg_std': ndcg_sd,
                        'mrr_mean': mrr_mu, 'mrr_std': mrr_sd,
                        'map_mean': map_mu, 'map_std': map_sd,
                        # n_em contributing to this neff bin:
                        'n_em_contrib': len(eff_macro_bins[neff]['hits']),
                    },
                    'micro': {
                        'hits': micro_hits,
                        'recall': micro_recall,
                        'precision': micro_precision,
                        'ndcg_mean': micro_ndcg_mean,
                        'mrr_mean': micro_mrr_mean,
                        'map_mean': micro_map_mean,
                        'any_hit_rate': micro_any_rate,
                        'n_trials': micro_n,
                        'sum_m': micro_sum_m,
                        'sum_Neff_den': micro_sum_Neff_den,
                    }
                }
            out_K['effective'] = K_effective

        report[K] = out_K

    return report
import math
import numpy as np
import matplotlib.pyplot as plt

def plot_true_and_topN_ranks(
    trials_out,
    max_trials_strip: int = 12,
    hist_bins: int = None,
    show: bool = True,
):
    """
    Plot the rank of the true edge (among returned Top-N candidates) and visualize all guesses.

    Parameters
    ----------
    trials_out : list[dict]
        The first element of the tuple returned by `guess_neighbors_refine_all_trials_TopN`.
        Each trial dict must include:
          - 'topN_scores': list[float]      (sorted desc by last-K score)
          - 'topN_guessed': list[list]      (guessed missing nodes for each candidate)
          - 'target_missing': tuple/list    (ground-truth missing nodes)
          - 'score_true_last': float        (true edge score at last K)
    max_trials_strip : int
        How many trials to show in the per-trial strip plot (left-to-right, 1 row).
    hist_bins : int or None
        Number of bins for the histogram of true ranks. If None, chosen automatically.
    show : bool
        Whether to call plt.show() at the end.

    Returns
    -------
    out : dict
        {
          'true_ranks': np.ndarray of shape (n_trials, ),
          'topN_lengths': np.ndarray of shape (n_trials, ),
          'fig_hist': matplotlib.figure.Figure,
          'fig_strip': matplotlib.figure.Figure
        }

    Notes
    -----
    - True rank among Top-N is computed as:
          rank_true = 1 + number of candidate scores strictly greater than true_score
      (so best rank is 1).
    - The strip plot shows, for up to `max_trials_strip` trials:
        * x-axis: rank (1..N within that trial)
        * y-axis: trial index (1..T_shown)
        * markers: candidates at their rank; marker size encodes the fraction of
          correctly guessed missing nodes (overlap with `target_missing`).
        * overlay a star (✦) at the true rank position; a dashed vertical line at that rank.
    """
    if not trials_out:
        raise ValueError("trials_out is empty.")

    # ---- Collect per-trial data ----
    true_ranks = []
    topN_lengths = []
    per_trial_payload = []  # [(scores_desc, guessed_lists, target_missing, score_true), ...]

    for tr in trials_out:
        scores = tr.get('topN_scores', None)
        if scores is None or len(scores) == 0:
            continue
        guessed_lists = tr['topN_guessed']
        target_missing = set(tr['target_missing'])
        s_true = float(tr['score_true_last'])

        # Rank of true among Top-N (dense-style: 1 + count strictly greater)
        r_true = 1 + sum(1 for s in scores if s > s_true)
        true_ranks.append(r_true)
        topN_lengths.append(len(scores))
        per_trial_payload.append((scores, guessed_lists, target_missing, s_true))

    true_ranks = np.array(true_ranks, dtype=int)
    topN_lengths = np.array(topN_lengths, dtype=int)

    # ---- Figure 1: histogram of true ranks ----
    fig_hist, axh = plt.subplots(figsize=(6, 4))
    maxN = int(topN_lengths.max()) if len(topN_lengths) else 0
    bins = hist_bins if hist_bins is not None else np.arange(0.5, maxN + 1.6, 1.0)
    axh.hist(true_ranks, bins=bins, rwidth=0.9)
    axh.set_xlabel("True rank among Top-N (1 = best)")
    axh.set_ylabel("# Trials")
    axh.set_title("Distribution of true-edge rank within Top-N")

    if len(true_ranks):
        mean_rank = true_ranks.mean()
        axh.axvline(mean_rank, linestyle="--")
        axh.text(mean_rank, axh.get_ylim()[1]*0.95, f"mean ≈ {mean_rank:.2f}", ha="center", va="top")

    # ---- Figure 2: per-trial strip plot (first `max_trials_strip` trials) ----
    T_show = min(len(per_trial_payload), max_trials_strip)
    if T_show == 0:
        fig_strip = plt.figure(figsize=(6, 1))
        plt.text(0.5, 0.5, "No trials to show", ha="center", va="center")
        if show:
            plt.show()
        return {
            'true_ranks': true_ranks,
            'topN_lengths': topN_lengths,
            'fig_hist': fig_hist,
            'fig_strip': fig_strip
        }

    fig_strip, ax = plt.subplots(figsize=(max(8, 0.6 * max(topN_lengths[:T_show], default=5)), 0.6 * T_show + 2))
    ax.set_title(f"Top-N ranks per trial (first {T_show} trials)")

    # y positions (trial 1 at top)
    y_positions = np.arange(T_show, 0, -1)

    for idx in range(T_show):
        scores, guessed_lists, target_missing, s_true = per_trial_payload[idx]
        N = len(scores)
        # candidate ranks are 1..N
        ranks = np.arange(1, N + 1)

        # compute correctness ratio for each candidate
        denom = max(1, len(target_missing))
        corr_ratios = []
        for g in guessed_lists:
            cc = len(set(g).intersection(target_missing))
            corr_ratios.append(cc / denom)
        corr_ratios = np.array(corr_ratios)

        # scatter candidates: x=ranks, y=y_pos
        # size: map ratio in [0,1] to [50, 300]
        sizes = 50 + 250 * corr_ratios
        y = np.full(N, y_positions[idx], dtype=float)
        ax.scatter(ranks, y, s=sizes)

        # true-edge rank among Top-N
        r_true = 1 + sum(1 for s in scores if s > s_true)
        ax.scatter([r_true], [y_positions[idx]], marker='*', s=250)  # star for true
        ax.axvline(r_true, ymin=(T_show - idx - 1)/T_show, ymax=(T_show - idx)/T_show, linestyle='--')  # local dashed line

        # annotate left: trial number
        ax.text(0.6, y_positions[idx], f"trial {idx+1}", ha="right", va="center")

    ax.set_yticks(y_positions)
    ax.set_yticklabels([f"{i}" for i in range(1, T_show + 1)][::-1])
    ax.set_xlabel("Rank (1 = best)")
    ax.set_ylabel("Trial index")
    ax.set_xlim(0.5, max(topN_lengths[:T_show].max(), 1) + 0.5)

    # small legend hint
    ax.text(0.02, 0.02,
            "Marker size ∝ fraction of correct missing nodes\nStar = true-edge rank; dashed = true rank line",
            transform=ax.transAxes, ha="left", va="bottom")

    if show:
        plt.show()

    return {
        'true_ranks': true_ranks,
        'topN_lengths': topN_lengths,
        'fig_hist': fig_hist,
        'fig_strip': fig_strip
    }


def aggregate_supra_results_over_trials_task_intruder(trial_supras):
    """
    Aggregate supra_results over multiple trials (folds).

    Parameters
    ----------
    trial_supras : list of dict
        Each element corresponds to a fold's supra_results dictionary.
        Example structure (per fold):
        {
          'js_generalized': {
              'steps': [...],
              'clique': [...],
              'hyper': [...],
              'hyperwalk': [...]
          }
        }

    Returns
    -------
    agg : dict
        Per-fold scalar gaps, keyed by fold index:
            {
              fold_idx: {
                'clique':    [ {'step': k, 'gap': val}, ... ],
                'hyper':     [ {'step': k, 'gap': val}, ... ],
                'hyperwalk': [ {'step': k, 'gap': val}, ... ],
              },
              ...
            }
    """
    agg = {}

    for fold_idx, supra_result in enumerate(trial_supras):
        fold_data = {}
        js_data = supra_result.get("js_generalized", {})
        steps = js_data.get("steps", [])

        for method in ["clique", "hyper", "hyperwalk"]:
            values = js_data.get(method, [])
            fold_data[method] = [
                {"step": step, "gap": val}
                for step, val in zip(steps, values)
            ]

        agg[fold_idx] = fold_data

    return agg


def aggregate_supra_results_over_trials(trial_supras):
    """
    Build *per-fold* summaries (one entry per element of `trial_supras`).

    Parameters
    ----------
    trial_supras : list of dict
        One item per fold (or trial). Each item has the structure:
            { method: { model: [ {step, method, auc, precision}, ... ] } }

    Returns
    -------
    agg_mean : dict
        Per-fold stats, keyed by fold index:
            {
              fold_idx: {
                method: {
                  model: [
                    { 'step': int,
                      'method': str,
                      'auc_mean': float,
                      'auc_std': float,
                      'precision_mean': float,
                      'precision_std': float
                    },
                    ...
                  ]
                }, ...
              }, ...
            }
        Notes:
        - Steps are kept in ascending order per (fold, method, model).
        - We compute mean/std over all records in the *same* fold for a given (step, method, model).
    """
    # stats_by_fold[fold][method][model][step] -> {'auc': [...], 'precision': [...]}
    stats_by_fold = defaultdict(
        lambda: defaultdict(
            lambda: defaultdict(
                lambda: defaultdict(lambda: {'auc': [], 'precision': [], 'n_samples': []})
            )
        )
    )
    steps_seen = defaultdict(lambda: defaultdict(lambda: defaultdict(set)))

    # Fill accumulators fold-by-fold
    for fold_idx, supra in enumerate(trial_supras):
        if not isinstance(supra, dict):
            continue
        for method, model_dict in supra.items():
            if not isinstance(model_dict, dict):
                continue
            for model, step_list in model_dict.items():
                if not isinstance(step_list, (list, tuple)):
                    continue
                for rec in step_list:
                    # Be robust to missing fields
                    try:
                        s = int(rec['step'])
                        n_samples = int(rec['n_samples'])
                        auc = float(rec.get('auc', np.nan))
                        pre = float(rec.get('precision', np.nan))
                    except Exception:
                        continue
                    # Accumulate
                    stats_by_fold[fold_idx][method][model][s]['auc'].append(auc)
                    stats_by_fold[fold_idx][method][model][s]['precision'].append(pre)
                    stats_by_fold[fold_idx][method][model][s]['n_samples'].append(n_samples)
                    steps_seen[fold_idx][method][model].add(s)


    # Build output mirroring the requested per-fold structure
    agg_mean = {}
    for fold_idx, methods in stats_by_fold.items():
        agg_mean[fold_idx] = {}
        for method, model_map in methods.items():
            agg_mean[fold_idx][method] = {}
            for model, step_map in model_map.items():
                ordered_steps = sorted(steps_seen[fold_idx][method][model])
                out = []
                for s in ordered_steps:
                    auc_arr = np.array(step_map[s]['auc'], dtype=float)
                    pre_arr = np.array(step_map[s]['precision'], dtype=float)
                    out.append({
                        'step': s,
                        'method': method,
                        'n_samples': n_samples,
                        'auc_mean': float(np.nanmean(auc_arr)) if auc_arr.size else np.nan,
                        'auc_std':  float(np.nanstd(auc_arr))  if auc_arr.size else np.nan,
                        'precision_mean': float(np.nanmean(pre_arr)) if pre_arr.size else np.nan,
                        'precision_std':  float(np.nanstd(pre_arr))  if pre_arr.size else np.nan,
                    })
                agg_mean[fold_idx][method][model] = out
    return agg_mean

def aggregate_supra_results_over_trials_old(trial_supras):
    """
    trial_supras: list of supra_results (one per trial), where each supra_results is:
        { method: { model: [ {step, method, auc, precision}, ... ] } }

    Returns:
        agg_mean: same structure, but with per-step dicts containing mean/stats:
            { method: { model: [ {step, method, auc_mean, auc_std, precision_mean, precision_std}, ... ] } }
    """
    # stats[method][model][step] -> {'auc': [..], 'precision': [..]}
    stats = defaultdict(lambda: defaultdict(lambda: defaultdict(lambda: {'auc': [], 'precision': []})))
    steps_seen = defaultdict(lambda: defaultdict(set))  # to preserve ordering

    for supra in trial_supras:
        for method, model_dict in supra.items():
            for model, step_list in model_dict.items():
                for rec in step_list:
                    s = int(rec['step'])
                    stats[method][model][s]['auc'].append(float(rec['auc']))
                    stats[method][model][s]['precision'].append(float(rec['precision']))
                    steps_seen[method][model].add(s)

    # build mean/std structure mirroring input
    agg_mean = {}
    for method, model_dict in stats.items():
        agg_mean[method] = {}
        for model, step_map in model_dict.items():
            # sort steps to keep order
            ordered_steps = sorted(steps_seen[method][model])
            out = []
            for s in ordered_steps:
                auc_arr = np.array(step_map[s]['auc'], dtype=float)
                pre_arr = np.array(step_map[s]['precision'], dtype=float)
                out.append({
                    'step': s,
                    'method': method,
                    'auc_mean': float(np.mean(auc_arr)) if auc_arr.size else np.nan,
                    'auc_std':  float(np.std(auc_arr))  if auc_arr.size else np.nan,
                    'precision_mean': float(np.mean(pre_arr)) if pre_arr.size else np.nan,
                    'precision_std':  float(np.std(pre_arr))  if pre_arr.size else np.nan,
                })
            agg_mean[method][model] = out
    return agg_mean

def aggregate_supra_results_per_fold_old(trial_supras):
    """
    Returns
    -------
    fold_agg : dict
      {
        <fold_idx>: {
          <method>: {
            <model>: {
              'ratio_mean': float,          # mean over trials within this fold
              'ratio_std': float,           # std over trials within this fold
              'num_trials': int,
              'total_correct': int,
              'total_missing': int,
              'micro_ratio': float,         # total_correct / total_missing within fold
              'ratios': list[float],        # raw per-trial ratios
            }
          }
        }
      }
    """
    fold_agg = {}

    for fold_idx, supra in enumerate(trial_supras):
        fold_agg[fold_idx] = {}
        if not isinstance(supra, dict):
            continue

        for method, model_dict in supra.items():
            if not isinstance(model_dict, dict):
                continue
            fold_agg[fold_idx].setdefault(method, {})

            for model, trials in model_dict.items():
                if not isinstance(trials, (list, tuple)):
                    continue

                ratios, tot_c, tot_m = [], 0, 0
                for tr in trials:
                    r  = tr.get('ratio', tr.get('correct_ratio', 0.0))
                    tc = tr.get('total_correct', tr.get('correct_count', 0))
                    tm = tr.get('total_missing', len(tr.get('target_missing', ())))
                    try: r = float(r)
                    except Exception: r = 0.0
                    try: tc = int(tc)
                    except Exception: tc = 0
                    try: tm = int(tm)
                    except Exception: tm = 0
                    ratios.append(r); tot_c += tc; tot_m += tm

                n = len(ratios)
                fold_agg[fold_idx][method][model] = {
                    'ratio_mean': float(np.mean(ratios)) if n else 0.0,
                    'ratio_std':  float(np.std(ratios, ddof=0)) if n else 0.0,
                    'num_trials': n,
                    'total_correct': tot_c,
                    'total_missing': tot_m,
                    'micro_ratio': float(tot_c / tot_m) if tot_m > 0 else 0.0,
                    'ratios': ratios,
                }

    return fold_agg
def _merge_bucket(b1, b2, *, is_seen_crowded: bool = False):
    """Sum counts and recompute ratio; optionally carry exact-alternative stats."""
    if not b1: 
        return dict(b2) if b2 else {}
    if not b2: 
        return dict(b1)

    out = {
        'correct': int(b1.get('correct', 0) + b2.get('correct', 0)),
        'theoretical_max': int(b1.get('theoretical_max', 0) + b2.get('theoretical_max', 0)),
        'n_trials': int(b1.get('n_trials', 0) + b2.get('n_trials', 0)),
    }
    theo = out['theoretical_max']
    out['ratio'] = (out['correct'] / theo) if theo else 0.0

    if is_seen_crowded:
        # carry exact alternatives stats if present
        sum_alt = int(b1.get('sum_alternatives_exact', 0)) + int(b2.get('sum_alternatives_exact', 0))
        n_crowd = int(b1.get('n_crowded_exact', 0)) + int(b2.get('n_crowded_exact', 0))
        out['sum_alternatives_exact'] = sum_alt
        out['n_crowded_exact'] = n_crowd
        out['avg_alternatives_exact'] = (sum_alt / n_crowd) if n_crowd > 0 else 0.0

    return out


def _merge_summary_dicts(s1, s2):
    """
    Merge two summary dicts:
      {
        'overall': {...},
        'by_seen': {
            'novel': {...}, 'seen': {...},
            'seen_unique': {...}, 'seen_crowded': {...}
        }
      }
    """
    if not s1:
        return dict(s2) if s2 else {}
    if not s2:
        return dict(s1)

    out = {'overall': {}, 'by_seen': {}}
    out['overall'] = _merge_bucket(s1.get('overall', {}), s2.get('overall', {}))

    by1, by2 = s1.get('by_seen', {}), s2.get('by_seen', {})
    for key in ('novel', 'seen', 'seen_unique'):
        out['by_seen'][key] = _merge_bucket(by1.get(key, {}), by2.get(key, {}))
    # special handling for seen_crowded to keep exact-alt metrics
    out['by_seen']['seen_crowded'] = _merge_bucket(
        by1.get('seen_crowded', {}), by2.get('seen_crowded', {}), is_seen_crowded=True
    )

    return out

def aggregate_supra_results_per_fold(trial_supras):
    """
    Reduce trial-level supra_results into per-fold summaries with:
      - overall:   correct, theoretical_max, ratio
      - by_seen:   per-bucket correct, theoretical_max only
      - seen_crowded: keep all 'sum_*' and 'n_crowded_*' fields and recompute avg_* over
                      the number of seen_crowded trials (internal counter).
    """
    def _ensure_model_slot(store, method, model):
        if method not in store:
            store[method] = {}
        if model not in store[method]:
            store[method][model] = {
                'overall': {'correct': 0, 'theoretical_max': 0, 'ratio': 0.0},
                'by_seen': {
                    'novel':       {'correct': 0, 'theoretical_max': 0},
                    'seen':        {'correct': 0, 'theoretical_max': 0},
                    'seen_unique': {'correct': 0, 'theoretical_max': 0},
                    'seen_crowded':{
                        'correct': 0, 'theoretical_max': 0,
                        # sums that may be present; we create on demand below
                        # 'sum_alternatives_sampled_K': 0,
                        # 'sum_alt_nooverlap_K': 0,
                        # 'sum_alt_overlap_K': 0,
                        # 'sum_alternatives_exact': 0,
                        # 'sum_alternatives_lb': 0,
                        # 'sum_alternatives_ub': 0,
                        # 'sum_alternatives_est': 0,
                        # counts like 'n_crowded_sampled_K': 0,
                    },
                },
                # internal counter to compute avg_* for seen_crowded
                '_sc_n_trials': 0,
            }
        return store[method][model]

    def _add_counts(dst_bucket, src_bucket):
        """Sum only 'correct' and 'theoretical_max' from a bucket dict if present."""
        if not src_bucket:
            return
        dst_bucket['correct']         += int(src_bucket.get('correct', 0))
        dst_bucket['theoretical_max'] += int(src_bucket.get('theoretical_max', 0))

    def _merge_seen_crowded(dst_sc, src_sc, model_slot):
        """Merge seen_crowded bucket: counts + crowded extras."""
        if not src_sc:
            return
        # core counts
        _add_counts(dst_sc, src_sc)

        # seen_crowded trial count for averaging (internal only)
        model_slot['_sc_n_trials'] += int(src_sc.get('n_trials', 0))

        # bring over all 'sum_*' and 'n_crowded_*' fields by summation
        for k, v in src_sc.items():
            if k.startswith('sum_') or k.startswith('n_crowded'):
                if isinstance(v, (int, float)):
                    dst_sc[k] = dst_sc.get(k, 0) + v

        # (Ignore any incoming avg_*; we'll recompute at the end.)

    fold_agg = {}

    # ---- Merge loop ----
    for fold_idx, supra in enumerate(trial_supras):
        if fold_idx not in fold_agg:
            fold_agg[fold_idx] = {}
        if not isinstance(supra, dict):
            continue

        for method, models in supra.items():
            if not isinstance(models, dict):
                continue
            for model_name, summary in models.items():
                if not isinstance(summary, dict):
                    continue

                slot = _ensure_model_slot(fold_agg[fold_idx], method, model_name)

                # overall
                overall_src = summary.get('overall', {}) or {}
                print('overall_src',slot['overall']['correct'])
                slot['overall']['correct']         += int(overall_src.get('correct', 0))
                slot['overall']['theoretical_max'] += int(overall_src.get('theoretical_max', 0))
                # ratio will be recomputed later

                # by_seen buckets
                by = summary.get('by_seen', {}) or {}

                _add_counts(slot['by_seen']['novel'],       by.get('novel', {}))
                _add_counts(slot['by_seen']['seen'],        by.get('seen', {}))
                _add_counts(slot['by_seen']['seen_unique'], by.get('seen_unique', {}))

                _merge_seen_crowded(slot['by_seen']['seen_crowded'], by.get('seen_crowded', {}), slot)


    return fold_agg

def aggregate_supra_results_per_fold_old(trial_supras):
    """
    Aggregates trial-level supra_results into per-fold summaries.

    Input (per trial): supra_results = {
        <method>: {
            'hyperwalk'   : <summary dict>,
            'EDVW_hyper'  : <summary dict>,
            'EDVW_clique' : <summary dict>,
            'random'      : <summary dict>,
        }, ...
    }

    Output:
      {
        <fold_idx>: {
          <method>: {
            <model>: {
              'overall': {...},              # merged counts/ratio
              'by_seen': {                   # merged counts/ratios
                  'novel': {...},
                  'seen': {...},
                  'seen_unique': {...},
                  'seen_crowded': {...},     # incl. exact alternatives if provided
              },
              'num_trials': int              # number of trial entries merged
            }
          }
        }
      }
    """
    fold_agg = {}

    for fold_idx, supra in enumerate(trial_supras):
        fold_agg[fold_idx] = {}
        if not isinstance(supra, dict):
            continue

        for method, models in supra.items():
            if not isinstance(models, dict):
                continue
            fold_agg[fold_idx].setdefault(method, {})

            for model_name, summary in models.items():
                if not isinstance(summary, dict):
                    continue
                acc = fold_agg[fold_idx][method].get(model_name)
                if acc is None:
                    # initialize
                    fold_agg[fold_idx][method][model_name] = {
                        'overall': summary.get('overall', {}),
                        'by_seen': {
                            'novel': summary.get('by_seen', {}).get('novel', {}),
                            'seen': summary.get('by_seen', {}).get('seen', {}),
                            'seen_unique': summary.get('by_seen', {}).get('seen_unique', {}),
                            'seen_crowded': summary.get('by_seen', {}).get('seen_crowded', {}),
                        },
                        'num_trials': 1
                    }
                else:
                    merged = _merge_summary_dicts(
                        {'overall': acc['overall'], 'by_seen': acc['by_seen']},
                        summary
                    )
                    acc['overall'] = merged['overall']
                    acc['by_seen'] = merged['by_seen']
                    acc['num_trials'] += 1

    return fold_agg

def amw_scores_from_P(P, edge_list, node_map, K, *, progress=True, desc="AMW (analytic)"):
    """
    Analytic AMW_K (visited-all) scores via inclusion–exclusion, with progress.

    Event: starting from v in S, the walk has visited all nodes in S\{v} by time ≤ K
           (revisits allowed). Uses:
               p_K(v;T) = sum_{B ⊆ T} (-1)^{|B|} e_v^T Q_B^K 1,
           where Q_B = P restricted to rows/cols outside B.

    Parameters
    ----------
    P : (V,V) ndarray (row-stochastic)
    edge_list : list[iterable[str]]
        Each element S is an iterable of node labels (hyperedge candidates).
    node_map : dict[label -> int]
        Maps node labels in edge_list to row/col indices in P.
    K : int
        Horizon (>= 0).
    progress : bool
        Show a tqdm progress bar over total subset terms.
    desc : str
        Label for the progress bar.

    Returns
    -------
    list[float]
        AMW_K(S) for each S in edge_list (same order).
    """
    # Optional tqdm with graceful fallback
    if progress:
        try:
            from tqdm.auto import tqdm as _tqdm
        except Exception:
            def _tqdm(*args, **kwargs):
                class _NoBar:
                    def update(self, *a, **k): pass
                    def close(self): pass
                return _NoBar()
    else:
        def _tqdm(*args, **kwargs):
            class _NoBar:
                def update(self, *a, **k): pass
                def close(self): pass
            return _NoBar()

    P = np.asarray(P, dtype=float)
    V = P.shape[0]
    if P.shape[0] != P.shape[1]:
        raise ValueError("P must be square")
    if K < 0:
        raise ValueError("K must be >= 0")
    if not isinstance(node_map, dict) or not node_map:
        raise ValueError("node_map must be a non-empty dict {label -> idx}")

    # Deduplicate labels inside each S (preserve order) and map to indices
    sets_idx = []
    for S in edge_list:
        S_labels = list(dict.fromkeys(S))
        if len(S_labels) == 0:
            sets_idx.append([])
            continue
        try:
            S_idx = [node_map[lbl] for lbl in S_labels]
        except KeyError as e:
            missing = [lbl for lbl in S_labels if lbl not in node_map]
            raise KeyError(f"Labels not found in node_map: {missing}") from e
        sets_idx.append(S_idx)

    # Pre-compute total "subset terms" for progress bar:
    # For each S with |S|>=2: |S| * 2^{|S|-1}.
    total_terms = sum(len(S) * (1 << (len(S) - 1)) for S in sets_idx if len(S) >= 2)
    pbar = _tqdm(total=total_terms, desc=desc)

    # Cache for survival computations per B (frozenset of node indices)
    # Each entry: (C_idx, r_B, pos_in_C) with r_B = (Q_B^K) @ 1_C
    survival_cache = {}

    def survival_vec_for_B(B_fro):
        """Return (C_idx, r_B, pos_in_C) for kill set B (frozenset of indices)."""
        entry = survival_cache.get(B_fro)
        if entry is not None:
            return entry

        if not B_fro:
            C_idx = np.arange(V, dtype=int)
        else:
            B_set = set(B_fro)
            C_idx = np.fromiter((i for i in range(V) if i not in B_set), dtype=int)

        # Submatrix Q_B and vector r_B = Q_B^K 1
        Q = P[np.ix_(C_idx, C_idx)]
        r = np.ones(C_idx.shape[0], dtype=float)
        # Iterative multiplication is typically faster/more stable than matrix_power for this
        for _ in range(K):
            r = Q @ r

        pos_in_C = {idx: j for j, idx in enumerate(C_idx)}
        survival_cache[B_fro] = (C_idx, r, pos_in_C)
        return C_idx, r, pos_in_C

    def avoid_prob_K(v_idx, B_fro):
        """Probability to avoid all nodes in B for K steps starting at v_idx."""
        if v_idx in B_fro:
            return 0.0
        _, r_B, pos = survival_vec_for_B(B_fro)
        j = pos.get(v_idx, None)
        return 0.0 if j is None else float(r_B[j])

    def visited_all_prob_for_S_from_v(S_idx, v_idx):
        """
        p_K(v; T=S\\{v}) via inclusion–exclusion; updates progress per subset term.
        """
        mset = [u for u in S_idx if u != v_idx]
        m = len(mset)
        if m == 0:
            return 1.0

        acc = 0.0
        # Enumerate all subsets B of T using bit masks
        for mask in range(1 << m):
            if mask == 0:
                B_fro = frozenset()
                sign = 1
            else:
                B = [mset[i] for i in range(m) if (mask >> i) & 1]
                B_fro = frozenset(B)
                sign = -1 if (len(B) % 2 == 1) else 1
            acc += sign * avoid_prob_K(v_idx, B_fro)
            pbar.update(1)  # progress per subset term
        # Numerical hygiene (clip tiny negatives / overshoots)
        if acc < 0.0: acc = 0.0
        if acc > 1.0: acc = 1.0
        return acc

    scores = []
    try:
        for S_idx in sets_idx:
            if len(S_idx) == 0:
                scores.append(0.0)
                continue
            if len(S_idx) == 1:
                scores.append(1.0 if K >= 0 else 0.0)
                continue
            vals = [visited_all_prob_for_S_from_v(S_idx, v) for v in S_idx]
            scores.append(float(np.mean(vals)))
    finally:
        # Make sure to close the bar even if an exception occurs
        try:
            pbar.close()
        except Exception:
            pass
    scores_step = {}
    for step in range(K):
        scores = {}
        for method in methods:
            scores[method] = np.array(score)
        scores_step[str(step + 1)] = scores
    return scores


def amw_scores_from_paths(paths_by_start, edge_list, node_map, K, *, progress=True, desc="AMW (paths)"):
    """
    Monte-Carlo AMW_K(S) from simulated paths.

    Parameters
    ----------
    paths_by_start : dict
        start -> list of paths. Each path is a sequence (list/tuple/np.array) of nodes.
        Nodes can be labels or indices; labels will be mapped via node_map.
        Paths should include the start at position 0. Only the prefix up to step K is used.
    edge_list : list[iterable]
        Each S is an iterable of node labels (candidate hyperedge).
    node_map : dict[label -> int]
        Maps node labels (used in edge_list and possibly in paths) to indices in P.
    K : int
        Horizon. We check whether all other members of S appear within the first K steps
        (i.e., among the first K+1 nodes of the path, including the start at t=0).
    progress : bool
        Show a progress bar over all (S, start in S) pairs.
    desc : str
        Progress bar label.

    Returns
    -------
    list[float]
        AMW_K(S) for each S in edge_list (same order).
    """
    # progress bar (safe fallback)
    if progress:
        try:
            from tqdm.auto import tqdm as _tqdm
        except Exception:
            def _tqdm(*a, **k):
                class _NoBar:
                    def update(self, *x, **y): pass
                    def close(self): pass
                return _NoBar()
    else:
        def _tqdm(*a, **k):
            class _NoBar:
                def update(self, *x, **y): pass
                def close(self): pass
            return _NoBar()

    if K < 0:
        raise ValueError("K must be >= 0.")
    if not isinstance(node_map, dict) or not node_map:
        raise ValueError("node_map must be a non-empty dict {label -> idx}.")
    if not isinstance(paths_by_start, dict) or not paths_by_start:
        raise ValueError("paths_by_start must be a non-empty dict.")

    # Normalize node mapping helpers
    label_to_idx = dict(node_map)
    idx_to_label = {idx: lbl for lbl, idx in label_to_idx.items()}

    def to_idx(node):
        if isinstance(node, (int, np.integer)):
            return int(node)
        try:
            return label_to_idx[node]
        except KeyError as e:
            raise KeyError(f"Node label '{node}' not found in node_map.") from e

    # Make sure we can fetch paths by either label or index for convenience
    # Build a unified dict keyed by node index
    paths_by_start_idx = {}
    for k_start, plist in paths_by_start.items():
        try:
            v_idx = to_idx(k_start)  # works for both labels and ints
        except KeyError:
            # If key is an index not present in node_map, still allow it
            if isinstance(k_start, (int, np.integer)):
                v_idx = int(k_start)
            else:
                raise
        # Convert all paths to index sequences and truncate to K+1
        idx_paths = []
        max_len = K + 1  # nodes at times 0..K
        for p in plist:
            if len(p) == 0:
                continue
            # map to indices
            p_idx = [to_idx(x) for x in p]
            # truncate
            if len(p_idx) > max_len:
                p_idx = p_idx[:max_len]
            idx_paths.append(p_idx)
        paths_by_start_idx[v_idx] = idx_paths

    # Precompute visited sets per start for speed
    visited_sets_by_start = {}
    for v_idx, plist in paths_by_start_idx.items():
        visited_sets_by_start[v_idx] = [set(p) for p in plist]

    # Progress total = sum |S|
    total = sum(len(set(S)) for S in edge_list)
    pbar = _tqdm(total=total, desc=desc)

    scores = []
    try:
        for S in edge_list:
            # De-duplicate labels while preserving order
            S_labels = list(dict.fromkeys(S))
            if len(S_labels) == 0:
                scores.append(0.0)
                continue
            # Map to indices
            try:
                S_idx = [to_idx(lbl) for lbl in S_labels]
            except KeyError as e:
                raise

            if len(S_idx) == 1:
                scores.append(1.0)  # visiting "all others" is vacuously true
                pbar.update(1)
                continue

            # For each start in S: estimate probability from its paths
            vals = []
            for v_idx in S_idx:
                # target set is S\{v}
                target = set(S_idx)
                target.discard(v_idx)

                paths_sets = visited_sets_by_start.get(v_idx)
                if not paths_sets:
                    raise ValueError(f"No paths provided for start node index {v_idx} "
                                     f"(label '{idx_to_label.get(v_idx, v_idx)}').")

                hits = sum(1 for vs in paths_sets if target.issubset(vs))
                vals.append(hits / len(paths_sets))
                pbar.update(1)

            scores.append(float(np.mean(vals)))
    finally:
        try:
            pbar.close()
        except Exception:
            pass

    return scores


def count_zeros_per_K(arr):
    """
    Count the number of zero elements for each K in a (K+1, V, V) array.

    Parameters
    ----------
    arr : np.ndarray
        A 3D NumPy array with shape (K+1, V, V).

    Returns
    -------
    zeros_per_K : np.ndarray
        1D array of length K+1, where each element is the count of zeros for that K.
    """
    if arr.ndim != 3:
        raise ValueError("Input array must have shape (K+1, V, V).")

    # Boolean mask for zeros
    zero_mask = (arr == 0)
    
    # Count along the V × V dimensions for each K
    zeros_per_K = zero_mask.sum(axis=(1, 2))

    return zeros_per_K

def count_exact_subset_missing(Em, Eo):
    """
    Count how many Em edges are:
      - exact matches in Eo
      - proper subsets of some Eo edge
      - missing (neither exact nor subset)
    """
    print('first Em edge:', Em[0] if Em else '[]')
    print('first Eo edge:', Eo[0] if Eo else '[]')

    Em_sets = [set(e) for e in Em]
    Eo_sets = [set(e) for e in Eo]

    # Exact matches
    eo_index_by_fset = {frozenset(s): j for j, s in enumerate(Eo_sets)}
    exact_count = 0
    for s in Em_sets:
        if frozenset(s) in eo_index_by_fset:
            exact_count += 1

    # Inverted index for subset search
    inv = defaultdict(set)
    for j, s in enumerate(Eo_sets):
        for v in s:
            inv[v].add(j)

    subset_count = 0
    matched_indices = set()
    for i, s in enumerate(Em_sets):
        if frozenset(s) in eo_index_by_fset:
            matched_indices.add(i)
            continue
        if not s:
            continue
        cand = None
        for v in s:
            cand = inv[v] if cand is None else cand & inv[v]
            if not cand:
                break
        if cand and any(s.issubset(Eo_sets[j]) for j in cand):
            subset_count += 1
            matched_indices.add(i)

    missing_count = len(Em_sets) - len(matched_indices)

    return {
        "exact": exact_count,
        "subset": subset_count,
        "missing": missing_count
    }

def get_missing_edges(Em, Eo):
    """
    Return the list of Em edges that are neither exact matches
    nor subsets of any edge in Eo.
    Output format matches the input (list of sets).
    """
    Em_sets = [set(e) for e in Em]
    Eo_sets = [set(e) for e in Eo]

    # Exact matches lookup
    eo_index_by_fset = {frozenset(s): j for j, s in enumerate(Eo_sets)}

    # Inverted index for subset search
    inv = defaultdict(set)
    for j, s in enumerate(Eo_sets):
        for v in s:
            inv[v].add(j)

    missing_edges = []
    for i, s in enumerate(Em_sets):
        # Exact match
        if frozenset(s) in eo_index_by_fset:
            continue
        # Subset check
        if s:
            cand = None
            for v in s:
                cand = inv[v] if cand is None else cand & inv[v]
                if not cand:
                    break
            if cand and any(s.issubset(Eo_sets[j]) for j in cand):
                continue
        # If neither exact nor subset
        missing_edges.append(s)

    return missing_edges


def edge_key(edge, *, ordered=False):
    if isinstance(edge, set):
        return frozenset(edge) if not ordered else tuple(sorted(edge))
    if isinstance(edge, (list, tuple)):
        return tuple(edge) if ordered else frozenset(edge)
    return edge

from typing import List, Sequence, Mapping, Any, Tuple, Iterable, Optional

import itertools
import math
import random
from typing import Sequence, Mapping, Any, Iterable, Optional, Tuple, List, Dict

import numpy as np
import matplotlib.pyplot as plt
import itertools
import math
import random
from typing import Sequence, Mapping, Any, Iterable, Optional, Tuple, List, Dict

import numpy as np
import matplotlib.pyplot as plt
from typing import Iterable, Sequence, Mapping, Optional, Tuple, List, Dict, Any
import itertools, math, random, time
import numpy as np
import matplotlib.pyplot as plt

from typing import List, Dict, Any, Iterable, Optional
import numpy as np
import matplotlib.pyplot as plt

from typing import Iterable, Dict, Any, Sequence
import numpy as np
def compute_classic_topK_node_metrics(
    trials_out: Iterable[Dict[str, Any]],
    ks: Sequence[int] = (1, 3, 5, 10),
) -> Dict[str, Any]:
    """
    Compute classic @K-style metrics from `trials_out` produced by
    `ranking_gap_based_guessing`.

    MULTI-MODEL SUPPORT
    -------------------
    Each trial dict may have a 'model' field, e.g. "Hyperwalk", "Clique".
    Metrics are computed SEPARATELY per model.

    Interpretation (per trial, per model)
    -------------------------------------
    - Ground truth = set(target_missing)  (nodes to be recovered).
    - Candidates are ranked by J(U) for that model.
    - For each K in `ks`, we look at the *union* of guessed nodes in the top-K
      candidates:

          P_K = union_{i <= K} guessed_i

      and compute node-level metrics:

        hits@K      : 1 if P_K ∩ target_missing ≠ ∅, else 0
        precision@K : |P_K ∩ target_missing| / |P_K|              (if |P_K|>0)
        recall@K    : |P_K ∩ target_missing| / |target_missing|   (if |target_missing|>0)
        F1@K        : 2 * prec * rec / (prec+rec) if denom>0 else 0

    Additionally we compute, for K=1 and each model, the
    *average ratio of nodes guessed correctly*:

        correct_ratio_at_1(model) = mean_over_trials( |P_1 ∩ T| / |T| )

    This is numerically the same as recall@1, but exposed explicitly.
    """

    # Small robustness: if someone accidentally passes (trials_list, num_dup)
    if isinstance(trials_out, tuple) and len(trials_out) >= 1:
        trials_raw = trials_out[0]
    else:
        trials_raw = trials_out

    trials = list(trials_raw)
    if len(trials) == 0:
        print("[metrics] No trials provided.")
        return {
            "ks": list(ks),
            "overall": {},
            "per_trial": [],
            "avg_correct_ratio_at_1": {},
        }

    ks_sorted = sorted(set(int(k) for k in ks if k >= 1))
    per_trial_records = []

    for t in trials:
        model = t.get("model", "default")
        trial_num = t.get("trial_number", None)
        target_missing = set(t.get("target_missing", []))

        # If no target nodes, skip this trial completely
        if len(target_missing) == 0:
            continue

        topN_candidates = t.get("topN_candidates", [])
        cumulative_pred_nodes = set()

        for rank_idx, cand in enumerate(topN_candidates):
            guessed_nodes = set(cand.get("guessed", []))
            cumulative_pred_nodes |= guessed_nodes

            K_current = rank_idx + 1
            if K_current not in ks_sorted:
                continue  # only care about specified Ks

            n_target = len(target_missing)
            n_pred = len(cumulative_pred_nodes)
            n_correct = len(cumulative_pred_nodes & target_missing)

            hits = 1.0 if n_correct > 0 else 0.0
            precision = n_correct / float(n_pred) if n_pred > 0 else 0.0
            recall = n_correct / float(n_target) if n_target > 0 else 0.0

            if precision + recall > 0:
                f1 = 2.0 * precision * recall / (precision + recall)
            else:
                f1 = 0.0

            per_trial_records.append({
                "model": model,
                "trial_number": trial_num,
                "K": K_current,
                "hits_at_K": hits,
                "precision_at_K": precision,
                "recall_at_K": recall,
                "f1_at_K": f1,
                "n_target": n_target,
                "n_pred": n_pred,
                "n_correct": n_correct,
            })

    if not per_trial_records:
        print("[metrics] No trials with non-empty target_missing.")
        return {
            "ks": ks_sorted,
            "overall": {},
            "per_trial": [],
            "avg_correct_ratio_at_1": {},
        }

    # Aggregate per MODEL and per K
    overall: Dict[str, Dict[int, Dict[str, float]]] = {}
    models = sorted(set(r["model"] for r in per_trial_records))

    for model in models:
        overall[model] = {}
        for K in ks_sorted:
            recs_mk = [r for r in per_trial_records if r["model"] == model and r["K"] == K]
            if not recs_mk:
                continue
            hits = np.array([r["hits_at_K"] for r in recs_mk], dtype=float)
            prec = np.array([r["precision_at_K"] for r in recs_mk], dtype=float)
            rec = np.array([r["recall_at_K"] for r in recs_mk], dtype=float)
            f1  = np.array([r["f1_at_K"] for r in recs_mk], dtype=float)

            overall[model][K] = {
                "hits_at_K": float(hits.mean()),
                "precision_at_K": float(prec.mean()),
                "recall_at_K": float(rec.mean()),
                "f1_at_K": float(f1.mean()),
                "support_trials": len(recs_mk),
            }

    # ---- NEW: average ratio of nodes guessed correctly at Top K=1 ----
    # This is exactly mean( n_correct / n_target ) over trials with K=1.
    avg_correct_ratio_at_1: Dict[str, float] = {}
    for model in models:
        recs_m1 = [r for r in per_trial_records if r["model"] == model and r["K"] == 1]
        if not recs_m1:
            continue
        ratios = [
            (r["n_correct"] / r["n_target"]) if r["n_target"] > 0 else 0.0
            for r in recs_m1
        ]
        avg = float(np.mean(ratios))
        avg_correct_ratio_at_1[model] = avg

        # also store it explicitly under overall[model][1], if K=1 exists
        if 1 in overall[model]:
            overall[model][1]["correct_ratio_at_1"] = avg

    # Pretty print
    print("\n=== Classic Top-K node metrics (per model) ===")
    for model in models:
        print(f"\nModel: {model}")
        for K in ks_sorted:
            if K not in overall[model]:
                continue
            o = overall[model][K]
            extra = ""
            if K == 1 and model in avg_correct_ratio_at_1:
                extra = f", correct_ratio@1={avg_correct_ratio_at_1[model]:.3f}"
            print(
                f"  K={K:2d}: "
                f"hits@K={o['hits_at_K']:.3f}, "
                f"prec@K={o['precision_at_K']:.3f}, "
                f"recall@K={o['recall_at_K']:.3f}, "
                f"F1@K={o['f1_at_K']:.3f} "
                f"(n_trials={o['support_trials']})"
                f"{extra}"
            )
    print("=============================================\n")

    return {
        "ks": ks_sorted,
        "overall": overall,
        "per_trial": per_trial_records,
        "avg_correct_ratio_at_1": avg_correct_ratio_at_1,
    }


def compute_classic_topK_node_metricsOld(
    trials_out: Iterable[Dict[str, Any]],
    ks: Sequence[int] = (1, 3, 5, 10),
) -> Dict[str, Any]:
    """
    Compute classic @K-style metrics from `trials_out` produced by
    `compare_true_vs_nontrue_candidates_heatmap`.

    Interpretation
    --------------
    - Ground truth for each trial = set(target_missing)  (nodes to be recovered).
    - Per trial, candidates are ranked by J(U) (multi-K gap objective).
    - For each K in `ks`, we look at the *union* of guessed nodes in the top-K
      candidates:

          P_K = union_{i <= K} guessed_i

      and compute node-level metrics:

        hits@K      : 1 if P_K ∩ target_missing ≠ ∅, else 0
        precision@K : |P_K ∩ target_missing| / |P_K|              (if |P_K|>0)
        recall@K    : |P_K ∩ target_missing| / |target_missing|   (if |target_missing|>0)
        F1@K        : 2 * prec * rec / (prec+rec) if denom>0 else 0

    Returns
    -------
    metrics : dict
        {
          "ks": [...],
          "overall": {
              K: {
                 "hits_at_K": float,
                 "precision_at_K": float,
                 "recall_at_K": float,
                 "f1_at_K": float,
                 "support_trials": int
              }, ...
          },
          "per_trial": [
              {
                 "trial_number": ...,
                 "K": ...,
                 "hits_at_K": ...,
                 "precision_at_K": ...,
                 "recall_at_K": ...,
                 "f1_at_K": ...,
                 "n_target": ...,
                 "n_pred": ...,
                 "n_correct": ...,
              },
              ...
          ]
        }
    """
    trials = list(trials_out)
    if len(trials) == 0:
        print("[metrics] No trials provided.")
        return {"ks": list(ks), "overall": {}, "per_trial": []}

    ks_sorted = sorted(set(int(k) for k in ks if k >= 1))
    per_trial_records = []

    for t in trials:
        trial_num = t.get("trial_number", None)
        target_missing = set(t.get("target_missing", []))

        # If no target nodes, skip this trial completely
        if len(target_missing) == 0:
            continue

        topN_candidates = t.get("topN_candidates", [])
        # build cumulative union of guessed nodes as K increases
        cumulative_pred_nodes = set()

        for rank_idx, cand in enumerate(topN_candidates):
            guessed_nodes = set(cand.get("guessed", []))
            cumulative_pred_nodes |= guessed_nodes

            K_current = rank_idx + 1
            if K_current not in ks_sorted:
                continue  # we only care about specified Ks

            n_target = len(target_missing)
            n_pred = len(cumulative_pred_nodes)

            n_correct = len(cumulative_pred_nodes & target_missing)
            hits = 1.0 if n_correct > 0 else 0.0

            if n_pred > 0:
                precision = n_correct / float(n_pred)
            else:
                precision = 0.0

            recall = n_correct / float(n_target) if n_target > 0 else 0.0

            if precision + recall > 0:
                f1 = 2.0 * precision * recall / (precision + recall)
            else:
                f1 = 0.0

            per_trial_records.append({
                "trial_number": trial_num,
                "K": K_current,
                "hits_at_K": hits,
                "precision_at_K": precision,
                "recall_at_K": recall,
                "f1_at_K": f1,
                "n_target": n_target,
                "n_pred": n_pred,
                "n_correct": n_correct,
            })

    if not per_trial_records:
        print("[metrics] No trials with non-empty target_missing.")
        return {"ks": ks_sorted, "overall": {}, "per_trial": []}

    # Aggregate over trials
    overall = {}
    for K in ks_sorted:
        recs_K = [r for r in per_trial_records if r["K"] == K]
        if not recs_K:
            continue
        hits = np.array([r["hits_at_K"] for r in recs_K], dtype=float)
        prec = np.array([r["precision_at_K"] for r in recs_K], dtype=float)
        rec = np.array([r["recall_at_K"] for r in recs_K], dtype=float)
        f1 = np.array([r["f1_at_K"] for r in recs_K], dtype=float)

        overall[K] = {
            "hits_at_K": float(hits.mean()),
            "precision_at_K": float(prec.mean()),
            "recall_at_K": float(rec.mean()),
            "f1_at_K": float(f1.mean()),
            "support_trials": len(recs_K),
        }

    print("\n=== Classic Top-K node metrics ===")
    for K in ks_sorted:
        if K not in overall:
            continue
        o = overall[K]
        print(f"K={K:2d}: "
              f"hits@K={o['hits_at_K']:.3f}, "
              f"prec@K={o['precision_at_K']:.3f}, "
              f"recall@K={o['recall_at_K']:.3f}, "
              f"F1@K={o['f1_at_K']:.3f} "
              f"(n_trials={o['support_trials']})")
    print("==================================\n")

    return {
        "ks": ks_sorted,
        "overall": overall,
        "per_trial": per_trial_records,
    }

def ranking_gap_based_guessing(
    em: Iterable[Any],
    Em_all: Iterable[Iterable[Any]],
    Eo_all: Iterable[Iterable[Any]],
    S_steps_clique: Sequence[Any],
    S_steps_hyper: Sequence[Any],
    Vpool: Sequence[Any],
    node_map: Mapping[Any, int],
    *,
    alpha: float = 0.0,
    label_clique: str = "Clique",
    label_hyper: str = "Hyperwalk",
    method: str = "js_generalized",
    preserved: Optional[Iterable[Any]] = None,
    max_candidates: int = 4000,
    sample_mode: str = "exhaustive_if_small",   # {"random","exhaustive_if_small"}
    seed: int = 123,
    topN_to_show: Optional[int] = 300,
    lambda_score: float = 0.5,
    annotate_true: bool = True,
    k_list: Optional[Sequence[int]] = None,

    # visibility & monitoring
    progress: bool = True,
    progress_levels: Tuple[str, ...] = ("stages", "sizes", "partials", "scoring"),
    verbose: int = 1,
    log_every: int = 25000,

    # partials (kept for API symmetry, not really used here)
    compute_partials: bool = True,
    partial_sample_mode: Optional[str] = None,
    partial_max_candidates: Optional[int] = None,

    # plots
    draw_plots: bool = True,

    # heatmaps (kept for API symmetry, not used here)
    draw_heatmaps: bool = True,
    heatmap_pool: Tuple[bool, bool] = (True, True),  # (negatives-only, vs-Eo_all)
    heatmap_norm: str = "raw",   # {"raw","zscore_row"}
    cmap: str = "viridis",
) -> Tuple[List[Dict[str, Any]], int]:
    """
    Python 3.9–safe version.

    Now builds Top-N guessed hyperedges for **both**:
       - Hyperwalk   (label_hyper)
       - Clique      (label_clique)

    OBJECTIVE (UPDATED)
    -------------------
    For each model, for candidate U:

      - rank_k(U): rank at step k (1 = best).
      - gap(U)   : mean_k |rank_k(U) - mean_k rank_k(U)|
                   (stability term, uses ALL k in `steps`)

      - score_k(U): score at step k from compute_hyperedge_scores.
      - score_1(U): score at k = 1  (or first available step if 1 ∉ steps)

    After min-max normalization to [0,1]:

        gap_norm(U), score_norm(U),

    we use:

        J(U) = λ * score_norm(U) - (1-λ) * gap_norm(U)

    with λ = 0.5 by default.

    NOTE: score_norm is computed **only from k = 1**.
    """
    rng = random.Random(seed)

    # ---- trade-off weight between score and stability (0..1) ----
    lambda_score = lambda_score   # 0 => pure stability, 1 => pure score

    # ---------------- tqdm wrappers ----------------
    def _get_tqdm():
        if progress:
            try:
                from tqdm.auto import tqdm as _tqdm
                return _tqdm
            except Exception:
                pass

        def _noop(iterable=None, **kwargs):
            return iterable if iterable is not None else None

        return _noop

    tqdm = _get_tqdm()

    def _maybe_bar(iterable, total=None, desc="", level=None, **kw):
        if (not progress) or (level and level not in progress_levels):
            return iterable
        return tqdm(iterable, total=total, desc=desc, leave=False, **kw)

    # ---------------- helpers ----------------
    def _to_tuple_sorted(edge) -> Tuple:
        if isinstance(edge, (set, frozenset)):
            return tuple(sorted(edge))
        if isinstance(edge, (list, tuple, np.ndarray)):
            return tuple(sorted(edge))
        return tuple(sorted(list(edge)))

    def _to_key(edge) -> frozenset:
        if isinstance(edge, frozenset):
            return edge
        if isinstance(edge, (set, list, tuple, np.ndarray)):
            return frozenset(edge)
        return frozenset(list(edge))

    def _extract_scores(scored_obj, method_name: str) -> np.ndarray:
        if isinstance(scored_obj, dict) and method_name in scored_obj:
            return np.asarray(scored_obj[method_name]).reshape(-1)
        if isinstance(scored_obj, (tuple, list)) and len(scored_obj) >= 1:
            arr0 = np.asarray(scored_obj[0])
            if arr0.ndim == 1:
                return arr0
        arr = np.asarray(scored_obj)
        if arr.ndim == 1:
            return arr
        raise TypeError("Unrecognized return shape from compute_hyperedge_scores.")

    # ---------------- normalize inputs ----------------
    true_edge = _to_tuple_sorted(em)
    k_size = len(true_edge)
    if k_size < 2:
        raise ValueError("True hyperedge must have size >= 2.")

    Vpool_set = set(Vpool)
    if any(u not in Vpool_set or u not in node_map for u in true_edge):
        raise ValueError("Some nodes of `em` are not in Vpool or node_map.")

    if preserved is None:
        a = max(0.0, min(1.0, float(alpha)))
        m = int(round(a * k_size))
        if m >= k_size:
            m = k_size - 1
        preserved_nodes = tuple(sorted(rng.sample(list(true_edge), m))) if m > 0 else tuple()
    else:
        preserved_nodes = tuple(sorted(preserved))
    m = len(preserved_nodes)

    # forbid using any existing hyperedge
    forbidden_keys = set()
    for coll in (Em_all, Eo_all):
        if coll is None:
            continue
        for e in coll:
            try:
                forbidden_keys.add(_to_key(e))
            except Exception:
                continue
    true_key = _to_key(true_edge)

    # group Eo by size (kept for possible partials)
    Eo_by_size: Dict[int, List[Tuple]] = {}
    if Eo_all is not None:
        for e in Eo_all:
            t = _to_tuple_sorted(e)
            Eo_by_size.setdefault(len(t), []).append(t)

    # steps
    K = min(len(S_steps_clique), len(S_steps_hyper))
    steps = list(range(1, K + 1)) if k_list is None else [k for k in k_list if 1 <= k <= K]
    if not steps:
        raise ValueError("k_list has no valid steps within both tensors' range.")

    timings: Dict[str, float] = {}
    t0 = time.perf_counter()

    # ---------------- STAGE: build negatives (full size) ----------------
    base_pool = sorted(Vpool_set)
    monitor = {
        "mode": sample_mode,
        "preserved": preserved_nodes,
        "alpha_used": (None if preserved is not None else alpha),
        "k_size": k_size,
        "total_all_combinations": 0,
        "target_negatives": max(0, max_candidates - 1),
        "attempts": 0,
        "accepted_negatives": 0,
        "filtered_forbidden": 0,
        "filtered_true": 0,
        "duplicates_rejected": 0,
    }

    if len(preserved_nodes) > 0:
        remain_pool = sorted(Vpool_set.difference(set(preserved_nodes)))
        r = k_size - len(preserved_nodes)
        if r <= 0:
            if len(preserved_nodes) == k_size:
                preserved_nodes = tuple(sorted(true_edge[:-1]))
                remain_pool = sorted(Vpool_set.difference(set(preserved_nodes)))
                r = 1
            else:
                raise ValueError("Invalid preserved size; must be < |em|.")
        total_all = math.comb(len(remain_pool), r)
        monitor["total_all_combinations"] = total_all

        def _gen_all_full():
            for comb in itertools.combinations(remain_pool, r):
                yield tuple(sorted(tuple(preserved_nodes) + tuple(comb)))
    else:
        total_all = math.comb(len(base_pool), k_size)
        monitor["total_all_combinations"] = total_all

        def _gen_all_full():
            for comb in itertools.combinations(base_pool, k_size):
                yield tuple(sorted(comb))

    if verbose >= 1:
        print(
            f"[Gen] |E|={k_size}, alpha={monitor['alpha_used']}, preserved={preserved_nodes}, "
            f"mode='{sample_mode}', total combos={monitor['total_all_combinations']:,}, "
            f"target negatives={monitor['target_negatives']:,}"
        )

    cap_neg = monitor["target_negatives"]

    stage_it = _maybe_bar([0], desc="build negatives (full size)", level="stages")
    for _ in stage_it:
        if sample_mode == "exhaustive_if_small":
            negatives: List[Tuple] = []
            it = _maybe_bar(
                _gen_all_full(),
                total=monitor["total_all_combinations"],
                desc="enumerate combos",
                level="stages",
            )
            for cand in it:
                key = _to_key(cand)
                if key == true_key:
                    monitor["filtered_true"] += 1
                    continue
                if key in forbidden_keys:
                    monitor["filtered_forbidden"] += 1
                    continue
                negatives.append(cand)
                if cap_neg and len(negatives) >= cap_neg:
                    break
            if cap_neg and len(negatives) > cap_neg:
                negatives = negatives[:cap_neg]
            monitor.update({"attempts": None, "accepted_negatives": len(negatives)})
        else:
            negatives_set: set = set()
            target = (
                min(cap_neg, monitor["total_all_combinations"])
                if cap_neg
                else monitor["total_all_combinations"]
            )
            it = _maybe_bar(
                range(target),
                total=target,
                desc="sample negatives",
                level="stages",
            )
            attempts = 0
            filtered_forbidden = 0
            filtered_true = 0
            duplicates_rejected = 0
            max_attempts = max(
                500000, 10 * (target if target > 0 else 1) + 10000
            )
            while len(negatives_set) < target and attempts < max_attempts:
                attempts += 1
                if len(preserved_nodes) > 0:
                    r = k_size - len(preserved_nodes)
                    sample = tuple(
                        sorted(
                            tuple(preserved_nodes)
                            + tuple(rng.sample(remain_pool, r))
                        )
                    )
                else:
                    sample = tuple(sorted(rng.sample(base_pool, k_size)))
                key = _to_key(sample)
                if key == true_key:
                    filtered_true += 1
                    continue
                if key in forbidden_keys:
                    filtered_forbidden += 1
                    continue
                if sample in negatives_set:
                    duplicates_rejected += 1
                    continue
                negatives_set.add(sample)
                if (
                    it is None
                    and verbose >= 2
                    and (attempts % log_every == 0)
                ):
                    print(
                        f"[Gen] attempts={attempts:,} accepted={len(negatives_set):,} "
                        f"(forbidden={filtered_forbidden:,}, true={filtered_true:,}, "
                        f"dup={duplicates_rejected:,})"
                    )
            negatives = sorted(negatives_set)
            monitor.update(
                {
                    "attempts": attempts,
                    "accepted_negatives": len(negatives_set),
                    "filtered_forbidden": filtered_forbidden,
                    "filtered_true": filtered_true,
                    "duplicates_rejected": duplicates_rejected,
                }
            )

    timings["build_negatives_full"] = time.perf_counter() - t0

    candidates = list(negatives)
    candidates.append(true_edge)
    true_idx = len(candidates) - 1

    # ---------------- STAGE: score full-size ----------------
    t1 = time.perf_counter()
    color_cycle = plt.rcParams["axes.prop_cycle"].by_key().get("color", [])
    n_colors = max(1, len(color_cycle))

    results: Dict[str, Any] = {
        "true_edge": true_edge,
        "preserved": preserved_nodes,
        "alpha_used": (None if preserved is not None else alpha),
        "candidates": candidates,
        "candidate_count": len(candidates),
        "negatives_count": len(negatives),
        "steps": steps,
        "ranks": {label_clique: [], label_hyper: []},
        "true_scores": {label_clique: [], label_hyper: []},
        "sorted_curves": {label_clique: {}, label_hyper: {}},
        "monitor": monitor,
        "timings": timings,
        "rank_matrix": {label_clique: None, label_hyper: None},
        "score_matrix": {label_clique: None, label_hyper: None},
        "partials_neg": {"sizes": [], label_clique: {}, label_hyper: {}},
        "partials_vsEo": {"sizes": [], label_clique: {}, label_hyper: {}},
        "partials_scores_neg": {"sizes": [], label_clique: {}, label_hyper: {}},
        "partials_scores_vsEo": {"sizes": [], label_clique: {}, label_hyper: {}},
    }

    def _score_and_rank_full(S_steps, label):
        M = len(candidates)
        S_len = len(steps)
        rank_mat = np.zeros((M, S_len), dtype=float)
        score_mat = np.zeros((M, S_len), dtype=float)

        it = _maybe_bar(
            steps,
            total=len(steps),
            desc=f"{label}: full-size scoring",
            level="stages",
        )
        for j, k in enumerate(it):
            S_curr = S_steps[k - 1]
            scored = compute_hyperedge_scores(
                candidates, S_curr, node_map, methods=[method]
            )
            scores = _extract_scores(scored, method)  # shape (M,)
            score_mat[:, j] = scores

            order = np.argsort(-scores)
            sorted_scores = scores[order]

            ranks_k = np.empty(M, dtype=float)
            ranks_k[order] = np.arange(1, M + 1)
            rank_mat[:, j] = ranks_k

            rank_true = int(ranks_k[true_idx])
            score_true = float(scores[true_idx])

            Mtot = len(candidates)
            mplot = min(Mtot, topN_to_show) if topN_to_show is not None else Mtot
            x = np.arange(1, mplot + 1)
            y = sorted_scores[:mplot]

            results["ranks"][label].append(rank_true)
            results["true_scores"][label].append(score_true)
            results["sorted_curves"][label][k] = (x, y)

        results["rank_matrix"][label] = rank_mat
        results["score_matrix"][label] = score_mat

    _score_and_rank_full(S_steps_clique, label_clique)
    _score_and_rank_full(S_steps_hyper, label_hyper)
    timings["score_full"] = time.perf_counter() - t1

    # ------- Plots for full-size (can be disabled with draw_plots) -------
    if draw_plots:
        plt.figure(figsize=(9.5, 5.6))
        for idx, k in enumerate(steps):
            color_k = color_cycle[idx % n_colors]
            xH, yH = results["sorted_curves"][label_hyper][k]
            plt.plot(
                xH,
                yH,
                "-",
                linewidth=1.8,
                color=color_k,
                label=f"{label_hyper} k={k}",
            )
            rH = results["ranks"][label_hyper][idx]
            sH = results["true_scores"][label_hyper][idx]
            if annotate_true and rH <= len(xH):
                plt.scatter(
                    [rH],
                    [sH],
                    s=70,
                    facecolors="none",
                    edgecolors=color_k,
                    linewidths=2,
                    zorder=5,
                )

            xC, yC = results["sorted_curves"][label_clique][k]
            plt.plot(
                xC,
                yC,
                "--",
                linewidth=1.8,
                color=color_k,
                label=f"{label_clique} k={k}",
            )
            rC = results["ranks"][label_clique][idx]
            sC = results["true_scores"][label_clique][idx]
            if annotate_true and rC <= len(xC):
                plt.scatter(
                    [rC],
                    [sC],
                    s=70,
                    facecolors="none",
                    edgecolors=color_k,
                    linewidths=2,
                    zorder=5,
                )

        plt.xlabel("Rank among candidates (1 = best)")
        plt.ylabel(f"Score ({method})")
        ttl = (
            f"True vs Non-true candidates (|E|={k_size}, negatives={len(negatives):,}, "
            f"total={len(candidates):,})\n"
            f"{label_hyper} solid vs {label_clique} dashed — same color per k"
        )
        if len(preserved_nodes) > 0:
            ttl += f" — preserved={preserved_nodes} (alpha={results['alpha_used']})"
        plt.title(ttl)
        plt.grid(True, alpha=0.3)
        plt.legend(ncol=3, frameon=False)
        if topN_to_show is not None:
            plt.xlim(1, topN_to_show)
        plt.tight_layout()
        plt.show()

        plt.figure(figsize=(7.5, 4.6))
        xs = np.array(steps)
        ysC = np.array(results["ranks"][label_clique], dtype=float)
        ysH = np.array(results["ranks"][label_hyper], dtype=float)
        plt.plot(xs, ysH, "-", marker="o", linewidth=2, label=label_hyper)
        plt.plot(xs, ysC, "--", marker="s", linewidth=2, label=label_clique)
        plt.xlabel("Walk step k")
        plt.ylabel("True-edge rank (↓ better)")
        plt.title("True-edge rank over k (non-true negatives only)")
        plt.grid(True, alpha=0.3)
        plt.legend(frameon=False)
        plt.tight_layout()
        plt.show()

    if verbose >= 1:
        summary = []
        for j, k in enumerate(steps):
            summary.append(
                f"k={k}: {label_hyper} rank={results['ranks'][label_hyper][j]}, "
                f"{label_clique} rank={results['ranks'][label_clique][j]}, "
                f"Δrank(H-C)={results['ranks'][label_hyper][j]-results['ranks'][label_clique][j]}"
            )
        print("[Summary ranks] " + " | ".join(summary))

    # =====================================================================
    # NEW PART: Top-N guessed hyperedges for BOTH models, based on
    #           J(U) = λ * score_norm(U) - (1-λ) * gap_norm(U),
    #           with score_norm using ONLY k=1.
    # =====================================================================
    rank_mat_hyper = results["rank_matrix"][label_hyper]
    rank_mat_clique = results["rank_matrix"][label_clique]
    score_mat_hyper = results["score_matrix"][label_hyper]
    score_mat_clique = results["score_matrix"][label_clique]

    if rank_mat_hyper is None or rank_mat_clique is None:
        raise RuntimeError("Rank matrices missing — something went wrong upstream.")
    if score_mat_hyper is None or score_mat_clique is None:
        raise RuntimeError("Score matrices missing — something went wrong upstream.")

    M = rank_mat_hyper.shape[0]
    cand_indices = [i for i in range(M) if i != true_idx]

    # how many guesses? reuse topN_to_show as a knob (default 10 if None)
    default_topN = 10
    eff_topN = topN_to_show if topN_to_show is not None else default_topN
    eff_topN = max(1, int(eff_topN))
    eff_topN = min(eff_topN, len(cand_indices))

    preserved_set = set(preserved_nodes)
    target_missing = [u for u in true_edge if u not in preserved_set]
    true_missing_set = set(target_missing)

    # which column is k=1? (score_norm uses only this column)
    if 1 in steps:
        col_k1 = steps.index(1)  # index in axis=1 of score_mat
    else:
        # fallback: first step available
        col_k1 = 0
        if verbose >= 1:
            print("[Warning] k=1 not in 'steps'; using steps[0] for score_norm.")

    def _build_trial_for_model(label: str,
                               rank_mat: np.ndarray,
                               score_mat: np.ndarray) -> Dict[str, Any]:
        """
        Build the trial record for a given model using the combined objective J(U).

        gap_norm(U) : from ranks over ALL k
        score_norm(U) : from score at k = 1 only (column 'col_k1')
        """
        eps = 1e-12

        # ---- stability term: gap over ranks ----
        mean_ranks = rank_mat.mean(axis=1)
        gap_vals = np.mean(np.abs(rank_mat - mean_ranks[:, None]), axis=1)

        # ---- score term: ONLY k=1 (or first column if k=1 not in steps) ----
        score_vals = score_mat[:, col_k1]  # shape (M,)

        # ---- min-max normalize to [0,1] ----
        g_min, g_max = float(gap_vals.min()), float(gap_vals.max())
        s_min, s_max = float(score_vals.min()), float(score_vals.max())

        gap_norm = (gap_vals - g_min) / (g_max - g_min + eps)
        score_norm = (score_vals - s_min) / (s_max - s_min + eps)

        # ---- combined objective ----
        # J(U) = λ * score_norm - (1-λ) * gap_norm
        J_vals = lambda_score * score_norm - (1.0 - lambda_score) * gap_norm

        # sort candidates by J (desc), but never pick the true edge as candidate
        cand_idx_sorted = sorted(cand_indices, key=lambda i: J_vals[i], reverse=True)
        top_indices = cand_idx_sorted[:eff_topN]

        topN_candidates = []
        topN_completed = []
        topN_J = []

        for idx in top_indices:
            edge = candidates[idx]
            edge_set = set(edge)
            guessed_nodes = list(edge_set.difference(preserved_set))
            J_u = float(J_vals[idx])

            topN_candidates.append(
                {
                    "guessed": guessed_nodes,
                    "completed": tuple(edge),
                    "J": J_u,
                    "F_w": 0.0,
                    "G_w": 0.0,
                }
            )
            topN_completed.append(tuple(edge))
            topN_J.append(J_u)

        # best candidate (top-1 by J)
        best_idx = top_indices[0]
        best_edge = candidates[best_idx]
        best_edge_set = set(best_edge)
        best_guessed = list(best_edge_set.difference(preserved_set))
        best_J = float(J_vals[best_idx])

        # score at largest k for this best edge (actual score, not rank)
        score_lastK_best = float(score_mat[best_idx, -1])

        correct = tuple(x for x in best_guessed if x in true_missing_set)
        correct_count = len(correct)
        denom = len(true_missing_set) if true_missing_set else 1
        correct_ratio = correct_count / denom

        trial = {
            "model": label,
            "trial_number": 0,
            "preserved": tuple(preserved_nodes),
            "guessed": best_guessed,
            "completed": tuple(best_edge),
            "score_J_best": best_J,
            "score_lastK_best": score_lastK_best,
            "target_missing": tuple(target_missing),
            "correct": correct,
            "correct_count": int(correct_count),
            "correct_ratio": float(correct_ratio),
            "retention_k_min": 1,
            "retention_k_max": None,
            "lambda_retention": 0.0,
            "topN_candidates": topN_candidates,
            "topN_completed": topN_completed,
            "topN_J": topN_J,
            "results_heatmap": results,
        }

        trial["trace"] = [
            {
                "stage": "multiK_rank_gap+score_k1",
                "steps": list(steps),
                "objective": (
                    "J(U) = λ * score_norm_k1(U) - (1-λ) * gap_norm(U), "
                    "gap from ranks over all k, score_norm from score at k=1 only"
                ),
                "lambda_score": lambda_score,
                "score_k1_step": steps[col_k1],
            }
        ]
        return trial

    trial_hyper = _build_trial_for_model(label_hyper, rank_mat_hyper, score_mat_hyper)
    trial_clique = _build_trial_for_model(label_clique, rank_mat_clique, score_mat_clique)

    trials_out: List[Dict[str, Any]] = [trial_hyper, trial_clique]
    num_duplicates_skipped = 0
    return trials_out, num_duplicates_skipped


def ranking_gap_based_guessing_old(
    em: Iterable[Any],
    Em_all: Iterable[Iterable[Any]],
    Eo_all: Iterable[Iterable[Any]],
    S_steps_clique: Sequence[Any],
    S_steps_hyper: Sequence[Any],
    Vpool: Sequence[Any],
    node_map: Mapping[Any, int],
    *,
    alpha: float = 0.0,
    label_clique: str = "Clique",
    label_hyper: str = "Hyperwalk",
    method: str = "js_generalized",
    preserved: Optional[Iterable[Any]] = None,
    max_candidates: int = 4000,
    sample_mode: str = "exhaustive_if_small",   # {"random","exhaustive_if_small"}
    seed: int = 123,
    topN_to_show: Optional[int] = 300,
    annotate_true: bool = True,
    k_list: Optional[Sequence[int]] = None,

    # visibility & monitoring
    progress: bool = True,
    progress_levels: Tuple[str, ...] = ("stages","sizes","partials","scoring"),
    verbose: int = 1,
    log_every: int = 25000,

    # partials
    compute_partials: bool = True,
    partial_sample_mode: Optional[str] = None,
    partial_max_candidates: Optional[int] = None,

    # plots
    draw_plots: bool = True,

    # heatmaps (kept for API symmetry, not used here)
    draw_heatmaps: bool = True,
    heatmap_pool: Tuple[bool, bool] = (True, True),  # (negatives-only, vs-Eo_all)
    heatmap_norm: str = "raw",   # {"raw","zscore_row"}
    cmap: str = "viridis",
) -> Tuple[List[Dict[str, Any]], int]:
    """
    Python 3.9–safe version.

    Now builds Top-N guessed hyperedges for **both**:
       - Hyperwalk   (label_hyper)
       - Clique      (label_clique)

    Using for each model:
        J(U) = - gap(U),
    where gap(U) is the average dispersion of ranks across K for that model.

    Parameters
    ----------
    draw_plots : bool
        If False, disables all matplotlib plots (main curves & rank plots).
        Computations and returned trials are unchanged.

    Returns
    -------
    trials_out, num_duplicates_skipped

    trials_out : list of 2 dicts
        [
          trial_for_Hyperwalk,
          trial_for_Clique,
        ]
        Each trial has:
          - 'model'              : label_hyper or label_clique
          - 'topN_candidates'    : guessed hyperedges, ranked by J(U)
          - 'target_missing'     : true missing nodes
          - 'correct_ratio', etc.

    num_duplicates_skipped : int
        Always 0 here (no global dedupe).
    """
    rng = random.Random(seed)

    # ---------------- tqdm wrappers ----------------
    def _get_tqdm():
        if progress:
            try:
                from tqdm.auto import tqdm as _tqdm
                return _tqdm
            except Exception:
                pass
        def _noop(iterable=None, **kwargs):
            return iterable if iterable is not None else None
        return _noop

    tqdm = _get_tqdm()

    def _maybe_bar(iterable, total=None, desc="", level=None, **kw):
        if (not progress) or (level and level not in progress_levels):
            return iterable
        return tqdm(iterable, total=total, desc=desc, leave=False, **kw)

    # ---------------- helpers ----------------
    def _to_tuple_sorted(edge) -> Tuple:
        if isinstance(edge, (set, frozenset)):
            return tuple(sorted(edge))
        if isinstance(edge, (list, tuple, np.ndarray)):
            return tuple(sorted(edge))
        return tuple(sorted(list(edge)))

    def _to_key(edge) -> frozenset:
        if isinstance(edge, frozenset):
            return edge
        if isinstance(edge, (set, list, tuple, np.ndarray)):
            return frozenset(edge)
        return frozenset(list(edge))

    def _extract_scores(scored_obj, method_name: str) -> np.ndarray:
        if isinstance(scored_obj, dict) and method_name in scored_obj:
            return np.asarray(scored_obj[method_name]).reshape(-1)
        if isinstance(scored_obj, (tuple, list)) and len(scored_obj) >= 1:
            arr0 = np.asarray(scored_obj[0])
            if arr0.ndim == 1:
                return arr0
        arr = np.asarray(scored_obj)
        if arr.ndim == 1:
            return arr
        raise TypeError("Unrecognized return shape from compute_hyperedge_scores.")

    def _rank_target_over_steps(S_steps, cands_list, idx_target, steps):
        out = []
        it = _maybe_bar(steps, total=len(steps), desc="score/rank over k", level="scoring")
        for k in it:
            S_curr = S_steps[k - 1]
            scored = compute_hyperedge_scores(cands_list, S_curr, node_map, methods=[method])
            scores = _extract_scores(scored, method)
            order = np.argsort(-scores)
            out.append(int(np.where(order == idx_target)[0][0]) + 1)
        return np.array(out, dtype=float)

    def _score_target_over_steps(S_steps, cands_list, idx_target, steps):
        out = []
        it = _maybe_bar(steps, total=len(steps), desc="score value over k", level="scoring")
        for k in it:
            S_curr = S_steps[k - 1]
            scored = compute_hyperedge_scores(cands_list, S_curr, node_map, methods=[method])
            scores = _extract_scores(scored, method)
            out.append(float(scores[idx_target]))
        return np.array(out, dtype=float)

    def _zscore_rows(mat: np.ndarray) -> np.ndarray:
        mu = np.nanmean(mat, axis=1, keepdims=True)
        sd = np.nanstd(mat, axis=1, keepdims=True)
        sd = np.where(sd == 0, 1.0, sd)
        return (mat - mu) / sd

    # ---------------- normalize inputs ----------------
    true_edge = _to_tuple_sorted(em)
    k_size = len(true_edge)
    if k_size < 2:
        raise ValueError("True hyperedge must have size >= 2.")

    Vpool_set = set(Vpool)
    if any(u not in Vpool_set or u not in node_map for u in true_edge):
        raise ValueError("Some nodes of `em` are not in Vpool or node_map.")

    if preserved is None:
        a = max(0.0, min(1.0, float(alpha)))
        m = int(round(a * k_size))
        if m >= k_size:
            m = k_size - 1
        preserved_nodes = tuple(sorted(rng.sample(list(true_edge), m))) if m > 0 else tuple()
    else:
        preserved_nodes = tuple(sorted(preserved))
    m = len(preserved_nodes)

    forbidden_keys = set()
    for coll in (Em_all, Eo_all):
        if coll is None:
            continue
        for e in coll:
            try:
                forbidden_keys.add(_to_key(e))
            except Exception:
                continue
    true_key = _to_key(true_edge)

    # group Eo by size
    Eo_by_size: Dict[int, List[Tuple]] = {}
    if Eo_all is not None:
        for e in Eo_all:
            t = _to_tuple_sorted(e)
            Eo_by_size.setdefault(len(t), []).append(t)

    # steps
    K = min(len(S_steps_clique), len(S_steps_hyper))
    steps = list(range(1, K + 1)) if k_list is None else [k for k in k_list if 1 <= k <= K]
    if not steps:
        raise ValueError("k_list has no valid steps within both tensors' range.")

    timings: Dict[str, float] = {}
    t0 = time.perf_counter()

    # ---------------- STAGE: build negatives (full size) ----------------
    base_pool = sorted(Vpool_set)
    monitor = {
        "mode": sample_mode,
        "preserved": preserved_nodes,
        "alpha_used": (None if preserved is not None else alpha),
        "k_size": k_size,
        "total_all_combinations": 0,
        "target_negatives": max(0, max_candidates - 1),
        "attempts": 0,
        "accepted_negatives": 0,
        "filtered_forbidden": 0,
        "filtered_true": 0,
        "duplicates_rejected": 0,
    }

    if len(preserved_nodes) > 0:
        remain_pool = sorted(Vpool_set.difference(set(preserved_nodes)))
        r = k_size - len(preserved_nodes)
        if r <= 0:
            if len(preserved_nodes) == k_size:
                preserved_nodes = tuple(sorted(true_edge[:-1]))
                remain_pool = sorted(Vpool_set.difference(set(preserved_nodes)))
                r = 1
            else:
                raise ValueError("Invalid preserved size; must be < |em|.")
        total_all = math.comb(len(remain_pool), r)
        monitor["total_all_combinations"] = total_all

        def _gen_all_full():
            for comb in itertools.combinations(remain_pool, r):
                yield tuple(sorted(tuple(preserved_nodes) + tuple(comb)))
    else:
        total_all = math.comb(len(base_pool), k_size)
        monitor["total_all_combinations"] = total_all

        def _gen_all_full():
            for comb in itertools.combinations(base_pool, k_size):
                yield tuple(sorted(comb))

    if verbose >= 1:
        print(
            f"[Gen] |E|={k_size}, alpha={monitor['alpha_used']}, preserved={preserved_nodes}, "
            f"mode='{sample_mode}', total combos={monitor['total_all_combinations']:,}, "
            f"target negatives={monitor['target_negatives']:,}"
        )

    cap_neg = monitor["target_negatives"]

    stage_it = _maybe_bar([0], desc="build negatives (full size)", level="stages")
    for _ in stage_it:
        if sample_mode == "exhaustive_if_small":
            negatives: List[Tuple] = []
            it = _maybe_bar(
                _gen_all_full(),
                total=monitor["total_all_combinations"],
                desc="enumerate combos",
                level="stages",
            )
            for cand in it:
                key = _to_key(cand)
                if key == true_key:
                    monitor["filtered_true"] += 1
                    continue
                if key in forbidden_keys:
                    monitor["filtered_forbidden"] += 1
                    continue
                negatives.append(cand)
                if cap_neg and len(negatives) >= cap_neg:
                    break
            if cap_neg and len(negatives) > cap_neg:
                negatives = negatives[:cap_neg]
            monitor.update({"attempts": None, "accepted_negatives": len(negatives)})
        else:
            negatives_set: set = set()
            target = (
                min(cap_neg, monitor["total_all_combinations"])
                if cap_neg
                else monitor["total_all_combinations"]
            )
            it = _maybe_bar(
                range(target),
                total=target,
                desc="sample negatives",
                level="stages",
            )
            attempts = 0
            filtered_forbidden = 0
            filtered_true = 0
            duplicates_rejected = 0
            max_attempts = max(
                500000, 10 * (target if target > 0 else 1) + 10000
            )
            while len(negatives_set) < target and attempts < max_attempts:
                attempts += 1
                if len(preserved_nodes) > 0:
                    r = k_size - len(preserved_nodes)
                    sample = tuple(
                        sorted(
                            tuple(preserved_nodes)
                            + tuple(rng.sample(remain_pool, r))
                        )
                    )
                else:
                    sample = tuple(sorted(rng.sample(base_pool, k_size)))
                key = _to_key(sample)
                if key == true_key:
                    filtered_true += 1
                    continue
                if key in forbidden_keys:
                    filtered_forbidden += 1
                    continue
                if sample in negatives_set:
                    duplicates_rejected += 1
                    continue
                negatives_set.add(sample)
                if (
                    it is None
                    and verbose >= 2
                    and (attempts % log_every == 0)
                ):
                    print(
                        f"[Gen] attempts={attempts:,} accepted={len(negatives_set):,} "
                        f"(forbidden={filtered_forbidden:,}, true={filtered_true:,}, "
                        f"dup={duplicates_rejected:,})"
                    )
            negatives = sorted(negatives_set)
            monitor.update(
                {
                    "attempts": attempts,
                    "accepted_negatives": len(negatives_set),
                    "filtered_forbidden": filtered_forbidden,
                    "filtered_true": filtered_true,
                    "duplicates_rejected": duplicates_rejected,
                }
            )
    timings["build_negatives_full"] = time.perf_counter() - t0

    candidates = list(negatives)
    candidates.append(true_edge)
    true_idx = len(candidates) - 1

    # ---------------- STAGE: score full-size ----------------
    t1 = time.perf_counter()
    color_cycle = plt.rcParams["axes.prop_cycle"].by_key().get("color", [])
    n_colors = max(1, len(color_cycle))

    results: Dict[str, Any] = {
        "true_edge": true_edge,
        "preserved": preserved_nodes,
        "alpha_used": (None if preserved is not None else alpha),
        "candidates": candidates,
        "candidate_count": len(candidates),
        "negatives_count": len(negatives),
        "steps": steps,
        "ranks": {label_clique: [], label_hyper: []},
        "true_scores": {label_clique: [], label_hyper: []},
        "sorted_curves": {label_clique: {}, label_hyper: {}},
        "monitor": monitor,
        "timings": timings,
        "rank_matrix": {label_clique: None, label_hyper: None},
        "partials_neg": {"sizes": [], label_clique: {}, label_hyper: {}},
        "partials_vsEo": {"sizes": [], label_clique: {}, label_hyper: {}},
        "partials_scores_neg": {"sizes": [], label_clique: {}, label_hyper: {}},
        "partials_scores_vsEo": {"sizes": [], label_clique: {}, label_hyper: {}},
    }

    def _score_and_rank_full(S_steps, label):
        M = len(candidates)
        S_len = len(steps)
        rank_mat = np.zeros((M, S_len), dtype=float)

        it = _maybe_bar(
            steps,
            total=len(steps),
            desc=f"{label}: full-size scoring",
            level="stages",
        )
        for j, k in enumerate(it):
            S_curr = S_steps[k - 1]
            scored = compute_hyperedge_scores(
                candidates, S_curr, node_map, methods=[method]
            )
            scores = _extract_scores(scored, method)
            order = np.argsort(-scores)
            sorted_scores = scores[order]

            ranks_k = np.empty(M, dtype=float)
            ranks_k[order] = np.arange(1, M + 1)
            rank_mat[:, j] = ranks_k

            rank_true = int(ranks_k[true_idx])
            score_true = float(scores[true_idx])

            Mtot = len(candidates)
            mplot = min(Mtot, topN_to_show) if topN_to_show is not None else Mtot
            x = np.arange(1, mplot + 1)
            y = sorted_scores[:mplot]

            results["ranks"][label].append(rank_true)
            results["true_scores"][label].append(score_true)
            results["sorted_curves"][label][k] = (x, y)

        results["rank_matrix"][label] = rank_mat

    _score_and_rank_full(S_steps_clique, label_clique)
    _score_and_rank_full(S_steps_hyper, label_hyper)
    timings["score_full"] = time.perf_counter() - t1

    # ------- Plots for full-size (can be disabled with draw_plots) -------
    if draw_plots:
        plt.figure(figsize=(9.5, 5.6))
        for idx, k in enumerate(steps):
            color_k = color_cycle[idx % n_colors]
            xH, yH = results["sorted_curves"][label_hyper][k]
            plt.plot(
                xH,
                yH,
                "-",
                linewidth=1.8,
                color=color_k,
                label=f"{label_hyper} k={k}",
            )
            rH = results["ranks"][label_hyper][idx]
            sH = results["true_scores"][label_hyper][idx]
            if annotate_true and rH <= len(xH):
                plt.scatter(
                    [rH],
                    [sH],
                    s=70,
                    facecolors="none",
                    edgecolors=color_k,
                    linewidths=2,
                    zorder=5,
                )

            xC, yC = results["sorted_curves"][label_clique][k]
            plt.plot(
                xC,
                yC,
                "--",
                linewidth=1.8,
                color=color_k,
                label=f"{label_clique} k={k}",
            )
            rC = results["ranks"][label_clique][idx]
            sC = results["true_scores"][label_clique][idx]
            if annotate_true and rC <= len(xC):
                plt.scatter(
                    [rC],
                    [sC],
                    s=70,
                    facecolors="none",
                    edgecolors=color_k,
                    linewidths=2,
                    zorder=5,
                )

        plt.xlabel("Rank among candidates (1 = best)")
        plt.ylabel(f"Score ({method})")
        ttl = (
            f"True vs Non-true candidates (|E|={k_size}, negatives={len(negatives):,}, "
            f"total={len(candidates):,})\n"
            f"{label_hyper} solid vs {label_clique} dashed — same color per k"
        )
        if len(preserved_nodes) > 0:
            ttl += f" — preserved={preserved_nodes} (alpha={results['alpha_used']})"
        plt.title(ttl)
        plt.grid(True, alpha=0.3)
        plt.legend(ncol=3, frameon=False)
        if topN_to_show is not None:
            plt.xlim(1, topN_to_show)
        plt.tight_layout()
        plt.show()

        plt.figure(figsize=(7.5, 4.6))
        xs = np.array(steps)
        ysC = np.array(results["ranks"][label_clique], dtype=float)
        ysH = np.array(results["ranks"][label_hyper], dtype=float)
        plt.plot(xs, ysH, "-", marker="o", linewidth=2, label=label_hyper)
        plt.plot(xs, ysC, "--", marker="s", linewidth=2, label=label_clique)
        plt.xlabel("Walk step k")
        plt.ylabel("True-edge rank (↓ better)")
        plt.title("True-edge rank over k (non-true negatives only)")
        plt.grid(True, alpha=0.3)
        plt.legend(frameon=False)
        plt.tight_layout()
        plt.show()

    if verbose >= 1:
        summary = []
        for j, k in enumerate(steps):
            summary.append(
                f"k={k}: {label_hyper} rank={results['ranks'][label_hyper][j]}, "
                f"{label_clique} rank={results['ranks'][label_clique][j]}, "
                f"Δrank(H-C)={results['ranks'][label_hyper][j]-results['ranks'][label_clique][j]}"
            )
        print("[Summary ranks] " + " | ".join(summary))

    # ---------------- STAGE: partial-completion ----------------
    # (unchanged from your original version – omitted here for brevity)
    # You can keep or drop compute_partials / heatmaps as you wish.
    # ...

    # =====================================================================
    # NEW PART: Top-N guessed hyperedges for BOTH models, based on J(U) = -gap
    # =====================================================================
    rank_mat_hyper = results["rank_matrix"][label_hyper]
    rank_mat_clique = results["rank_matrix"][label_clique]
    if rank_mat_hyper is None or rank_mat_clique is None:
        raise RuntimeError("Rank matrices missing — something went wrong upstream.")

    M = rank_mat_hyper.shape[0]
    cand_indices = [i for i in range(M) if i != true_idx]

    # how many guesses? reuse topN_to_show as a knob (default 10 if None)
    default_topN = 10
    eff_topN = topN_to_show if topN_to_show is not None else default_topN
    eff_topN = max(1, int(eff_topN))
    eff_topN = min(eff_topN, len(cand_indices))

    preserved_set = set(preserved_nodes)
    true_set = set(true_edge)
    target_missing = [u for u in true_edge if u not in preserved_set]
    true_missing_set = set(target_missing)

    def _build_trial_for_model(label: str, rank_mat: np.ndarray) -> Dict[str, Any]:
        # gap and J for this model
        mean_ranks = rank_mat.mean(axis=1)
        gap_vals = np.mean(np.abs(rank_mat - mean_ranks[:, None]), axis=1)
        J_vals = -gap_vals

        cand_idx_sorted = sorted(cand_indices, key=lambda i: gap_vals[i])
        top_indices = cand_idx_sorted[:eff_topN]

        topN_candidates = []
        topN_completed = []
        topN_J = []

        for idx in top_indices:
            edge = candidates[idx]
            edge_set = set(edge)
            guessed_nodes = list(edge_set.difference(preserved_set))
            J_u = float(J_vals[idx])

            topN_candidates.append(
                {
                    "guessed": guessed_nodes,
                    "completed": tuple(edge),
                    "J": J_u,
                    "F_w": 0.0,
                    "G_w": 0.0,
                }
            )
            topN_completed.append(tuple(edge))
            topN_J.append(J_u)

        best_idx = top_indices[0]
        best_edge = candidates[best_idx]
        best_edge_set = set(best_edge)
        best_guessed = list(best_edge_set.difference(preserved_set))
        best_J = float(J_vals[best_idx])

        score_lastK_best = float(rank_mat[best_idx, -1])  # rank at largest k

        correct = tuple(x for x in best_guessed if x in true_missing_set)
        correct_count = len(correct)
        denom = len(true_missing_set) if true_missing_set else 1
        correct_ratio = correct_count / denom

        trial = {
            "model": label,
            "trial_number": 0,
            "preserved": tuple(preserved_nodes),
            "guessed": best_guessed,
            "completed": tuple(best_edge),
            "score_J_best": best_J,
            "score_lastK_best": score_lastK_best,
            "target_missing": tuple(target_missing),
            "correct": correct,
            "correct_count": int(correct_count),
            "correct_ratio": float(correct_ratio),
            "retention_k_min": 1,
            "retention_k_max": None,
            "lambda_retention": 0.0,
            "topN_candidates": topN_candidates,
            "topN_completed": topN_completed,
            "topN_J": topN_J,
            "results_heatmap": results,
        }

        trial["trace"] = [
            {
                "stage": "multiK_rank_gap",
                "steps": list(steps),
                "objective": "J(U) = -mean_k |rank_k(U) - mean_rank(U)|",
            }
        ]
        return trial

    trial_hyper = _build_trial_for_model(label_hyper, rank_mat_hyper)
    trial_clique = _build_trial_for_model(label_clique, rank_mat_clique)

    trials_out: List[Dict[str, Any]] = [trial_hyper, trial_clique]
    num_duplicates_skipped = 0
    return trials_out, num_duplicates_skipped
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple
import time, math, itertools, random
import numpy as np

def greedy_based_guessing(
    Em,
    S_steps,
    Vpool,
    node_map,
    trial,
    K,
    alpha: float = 0.5,
    seed: int = 42,
    n_passes: int = 5,
    pivot_strategy: str = "cycle",   # "cycle" or "first"
    early_stop: bool = True,
    patience: int = 1,
    report_trace: bool = True,
    dedupe_by: str = "set",          # "set" (order-independent) or "ordered"
    topN: int = 5,                   # how many guesses to keep per trial
    model_label: str = "Hyperwalk",  # or "Clique" etc., for metrics
):
    """
    Iterative refinement with deduplication + Top-N:
    - After building a completed guess (post-refinement), we keep ALL unique
      completed guesses encountered locally in the trial (baseline + passes
      + optional 1-swap neighbors).
    - Finally we batch-score all candidates at S_last and return the topN by score.

    Returns
    -------
    trials_out, num_duplicates_skipped

    trials_out : list of trial dicts, each including:
      - 'model'          : model_label (e.g. "Hyperwalk" / "Clique")
      - 'trial_number'   : int
      - 'preserved'      : tuple of preserved nodes
      - 'guessed'        : list of guessed nodes (top-1)
      - 'completed'      : tuple of full predicted hyperedge (top-1)
      - 'score'          : score(last K) of top-1
      - 'target_missing' : tuple of true missing nodes
      - 'correct'        : tuple of correctly guessed nodes in top-1
      - 'correct_count'  : number of correctly guessed nodes in top-1
      - 'correct_ratio'  : correct_count / |target_missing|
      - 'topN_candidates': list of dicts with
            {'guessed', 'completed', 'J', 'F_w', 'G_w'}
        where here J = score(last K)
      - 'topN_completed' : list of completed tuples (Top-N)
      - 'topN_J'         : list of scores(last K) for Top-N
      - 'results_heatmap': None (for API symmetry w/ ranking_gap_based_guessing)
      - plus legacy fields: score_curve, score_true_last, etc.

    num_duplicates_skipped : int
      Number of trials skipped because top-1 was duplicate (w.r.t dedupe_by).
    """
    import random
    rng = random.Random(seed)

    # -------------- helpers --------------
    def _score_edges_batch(edges, S, node_map):
        """
        Score a batch of candidate edges on a given S matrix.
        Uses 'js_generalized' from compute_hyperedge_scores.
        """
        if not edges:
            return []
        scored = compute_hyperedge_scores(edges, S, node_map, methods=['js_generalized'])
        arr = scored['js_generalized']
        return [float(x) for x in arr]

    def greedy_fill(preserved, must_keep, need, S_steps, V_pool, node_map, K):
        """
        Classic greedy fill:
          - start from preserved + must_keep,
          - at each step t, use S_steps[min(t, K-1)] as scoring matrix,
          - add the best-scoring new node.
        """
        chosen = list(must_keep)
        used = set(preserved) | set(must_keep)
        for t in range(need):
            S_curr = S_steps[min(t, K - 1)]
            pool = [j for j in V_pool if j not in used]
            if not pool:
                break
            cand_edges = [preserved + chosen + [j] for j in pool]
            scores = _score_edges_batch(cand_edges, S_curr, node_map)
            # tie-break by node id for determinism
            j_best_idx = max(range(len(pool)), key=lambda i: (scores[i], pool[i]))
            best_j = pool[j_best_idx]
            chosen.append(best_j)
            used.add(best_j)
        return chosen

    def score_edge_last(nodes_tuple, S_last, node_map):
        return _score_edges_batch([list(nodes_tuple)], S_last, node_map)[0]

    def score_edge_over_k(nodes_tuple, S_steps, node_map):
        """
        CORRECTED: loop over each S_k in S_steps and score the same edge.
        """
        lt = list(nodes_tuple)
        out = []
        for S_k in S_steps:
            scored = compute_hyperedge_scores([lt], S_k, node_map, methods=['js_generalized'])
            out.append(float(scored['js_generalized'][0]))
        return out

    # Normalize inputs
    Em_list = list(Em)             # nodes of the true hyperedge
    V_pool  = sorted(set(Vpool))   # all possible nodes

    m = len(Em_list)
    if m == 0:
        return [], 0

    num_preserve = max(1, int(alpha * m))
    num_missing  = m - num_preserve
    if num_missing <= 0:
        raise ValueError("alpha is too high; no nodes left to guess.")

    S_last = S_steps[-1]
    trials_out = []

    # Dedup across trials (based on final top-1)
    seen = set()
    num_duplicates_skipped = 0

    for trial_idx in range(trial):
        # ---- preserved subset & ground truth ----
        preserved_list = rng.sample(Em_list, num_preserve)
        target_missing = [x for x in Em_list if x not in preserved_list]
        true_edge = tuple(preserved_list + target_missing)
        true_missing_set = set(target_missing)
        denom = len(target_missing) if target_missing else 1

        # ---- initial greedy fill (baseline) ----
        guessed = greedy_fill(
            preserved=preserved_list,
            must_keep=[],
            need=num_missing,
            S_steps=S_steps,
            V_pool=V_pool,
            node_map=node_map,
            K=K,
        )
        completed = tuple(list(preserved_list) + guessed)
        best_score = score_edge_last(completed, S_last, node_map)

        # Collect ALL unique candidates (local to this trial)
        local_cands = {}  # key -> (guessed_list, completed_tuple)

        def _cand_key(g):
            if dedupe_by == "set":
                return (frozenset(preserved_list), frozenset(g))
            else:  # "ordered"
                return (tuple(preserved_list), tuple(g))

        local_cands[_cand_key(guessed)] = (list(guessed), completed)

        # best-so-far evolution (includes pass 0)
        best_score_curve = [best_score]
        trace = []
        if report_trace:
            trace.append({
                'pass': 0,
                'pivot': None,
                'completed': completed,
                'score': best_score,
                'accepted': True,
                'best_so_far': best_score,
            })

        # ---- refinement passes (store every new completion we build) ----
        no_improve_passes = 0
        if pivot_strategy not in ("cycle", "first"):
            raise ValueError("pivot_strategy must be 'cycle' or 'first'.")

        for p in range(1, n_passes + 1):
            if not guessed:
                # plateau record
                best_score_curve.append(best_score_curve[-1])
                if report_trace:
                    trace.append({
                        'pass': p, 'pivot': None, 'completed': completed,
                        'score': best_score, 'accepted': False,
                        'best_so_far': best_score_curve[-1],
                    })
                if early_stop:
                    break
                else:
                    continue

            pivot = guessed[(p - 1) % len(guessed)] if pivot_strategy == "cycle" else guessed[0]
            must_keep = [pivot]
            need = max(0, num_missing - len(must_keep))

            new_guessed = greedy_fill(
                preserved=preserved_list,
                must_keep=must_keep,
                need=need,
                S_steps=S_steps,
                V_pool=V_pool,
                node_map=node_map,
                K=K,
            )
            new_completed = tuple(list(preserved_list) + new_guessed)
            new_score = score_edge_last(new_completed, S_last, node_map)

            # store candidate regardless of acceptance
            key_ng = _cand_key(new_guessed)
            if key_ng not in local_cands:
                local_cands[key_ng] = (list(new_guessed), new_completed)

            improved = new_score > best_score
            if improved:
                guessed = list(new_guessed)
                completed = new_completed
                best_score = new_score
                no_improve_passes = 0
            else:
                no_improve_passes += 1

            best_score_curve.append(max(best_score_curve[-1], new_score))

            if report_trace:
                trace.append({
                    'pass': p,
                    'pivot': pivot,
                    'completed': new_completed,
                    'score': new_score,
                    'accepted': bool(improved),
                    'best_so_far': best_score_curve[-1],
                })

            if early_stop and no_improve_passes >= patience:
                break

        # ---- If we still have fewer than topN, add naive 1-swap neighbors of the BEST ----
        if len(local_cands) < topN and num_missing > 0:
            best_g = list(guessed)  # current best after refinement
            used_base = set(preserved_list) | set(best_g)
            pool = [u for u in V_pool if u not in used_base]

            one_swap_cap = 500
            gen = 0
            for pos in range(len(best_g)):
                for u in pool:
                    g1 = list(best_g)
                    g1[pos] = u
                    if dedupe_by == "set" and len(set(g1)) < len(g1):
                        continue
                    k1 = _cand_key(g1)
                    if k1 in local_cands:
                        continue
                    c1 = tuple(list(preserved_list) + g1)
                    local_cands[k1] = (g1, c1)
                    gen += 1
                    if gen >= one_swap_cap or len(local_cands) >= 8 * topN:
                        break
                if gen >= one_swap_cap or len(local_cands) >= 8 * topN:
                    break

        # ---- Score all local candidates at S_last, take topN ----
        cand_items = list(local_cands.values())
        cand_edges = [comp for (_, comp) in cand_items]
        cand_scores = _score_edges_batch([list(c) for c in cand_edges], S_last, node_map)

        pack = []
        for (g, comp), sc in zip(cand_items, cand_scores):
            corr_nodes = tuple(x for x in g if x in true_missing_set)
            rr = len(corr_nodes) / denom if denom > 0 else 0.0
            pack.append((g, comp, float(sc), corr_nodes, len(corr_nodes), float(rr)))

        # sort by score(last K) descending (our J(U))
        pack.sort(key=lambda z: (z[2], z[1]), reverse=True)
        pack = pack[:max(1, topN)]

        # ---- choose top-1 for legacy / summary fields ----
        g1, e1, s1, corr1, cc1, rr1 = pack[0]

        # per-k curves for FINAL predicted vs TRUE (top-1)
        score_over_k_pred = score_edge_over_k(e1,        S_steps, node_map)
        score_over_k_true = score_edge_over_k(true_edge, S_steps, node_map)
        score_over_k_gap  = [t - p for t, p in zip(score_over_k_true, score_over_k_pred)]

        # GAP vs TRUE (top-1) at last-K
        score_true_last = score_edge_last(true_edge, S_last, node_map)
        score_gap_best_vs_true = score_true_last - s1
        score_gap_curve_best_vs_true = [score_true_last - s for s in best_score_curve]

        # ---- build Top-N payload in the same style as ranking_gap_based_guessing ----
        topN_candidates = []
        topN_completed = []
        topN_J = []
        preserved_set = set(preserved_list)

        for g, comp, sc, corr_nodes, cc, rr in pack:
            edge_set = set(comp)
            guessed_nodes = list(edge_set.difference(preserved_set))
            J_u = sc  # J(U) = score(last K)
            topN_candidates.append({
                "guessed": guessed_nodes,
                "completed": tuple(comp),
                "J": float(J_u),
                "F_w": 0.0,
                "G_w": 0.0,
            })
            topN_completed.append(tuple(comp))
            topN_J.append(float(J_u))

        # dedup top-1 across trials
        if dedupe_by == "set":
            key = (frozenset(preserved_list), frozenset(g1))
        else:
            key = (tuple(preserved_list), tuple(g1))
        if key in seen:
            num_duplicates_skipped += 1
            continue
        seen.add(key)

        trial_record = {
            # multi-model field for metrics compat
            "model": model_label,

            "trial_number": trial_idx,
            "preserved": tuple(preserved_list),
            "guessed":   list(g1),
            "completed": tuple(e1),
            "score":     float(s1),
            "target_missing": tuple(target_missing),
            "correct":   tuple(corr1),
            "correct_count": int(cc1),
            "correct_ratio": float(rr1),

            # evolution & gaps
            "score_curve": best_score_curve,
            "score_true_last": float(score_true_last),
            "score_gap_best_vs_true": float(score_gap_best_vs_true),
            "score_gap_curve_best_vs_true": [float(x) for x in score_gap_curve_best_vs_true],

            # per-k curves for final top-1
            "score_over_k_pred": [float(x) for x in score_over_k_pred],
            "score_over_k_true": [float(x) for x in score_over_k_true],
            "score_over_k_gap":  [float(x) for x in score_over_k_gap],

            # ---- Top-N payload (for compute_classic_topK_node_metrics) ----
            "topN_candidates": topN_candidates,
            "topN_completed": topN_completed,
            "topN_J": topN_J,

            # symmetry with ranking_gap_based_guessing (not used here)
            "results_heatmap": None,
        }

        if report_trace:
            trial_record["trace"] = trace

        trials_out.append(trial_record)

    return trials_out, num_duplicates_skipped


def compute_classic_ranking_metrics(
    trials_out: Iterable[Dict[str, Any]],
    ks: Sequence[int] = (3, 5, 10),
) -> Dict[str, Any]:
    """
    Compute classic ranking metrics (MRR, MAP, NDCG@K) from `trials_out`
    produced by `ranking_gap_based_guessing`.

    MULTI-MODEL SUPPORT
    -------------------
    Each trial dict may have a 'model' field, e.g. "Hyperwalk", "Clique".
    Metrics are computed SEPARATELY per model.

    Interpretation (per trial, per model)
    -------------------------------------
    - We have a ranked list of hyperedge candidates: `topN_candidates`.
    - Ground truth nodes to recover: `target_missing` (set of missing nodes).
    - For candidate i (0-based):
         guessed_i = set(topN_candidates[i]["guessed"])
         n_correct_i = |guessed_i ∩ target_missing|
         rel_bin_i   = 1 if n_correct_i > 0 else 0      (binary relevance)
         rel_grad_i  = n_correct_i                      (graded relevance)

    Metrics
    -------
    - MRR (binary relevance):
         For each trial, find rank r of first candidate with rel_bin_i = 1.
         RR = 1 / r  (r is 1-based). If no relevant, RR=0.
         MRR = mean RR over trials of that model.

    - MAP (binary relevance):
         AP = average of precision@i at all positions i with rel_bin_i = 1.
         If no relevant, AP=0.
         MAP = mean AP over trials of that model.

    - NDCG@K (graded relevance, default K ∈ ks):
         DCG@K  = sum_{i<K} (2^{rel_grad_i} - 1) / log2(i + 2)
         IDCG@K = DCG@K on ideal sorted rel_grad list (descending).
         NDCG@K = DCG@K / IDCG@K (0 if IDCG@K == 0).

    Returns
    -------
    {
      "ks": [...],
      "per_model": {
         model_name: {
            "MRR": float,
            "MAP": float,
            "NDCG": {K: float, ...},
            "support_trials": int
         }, ...
      },
      "per_trial": [
         {
            "model": ...,
            "trial_number": ...,
            "MRR_contrib": float,
            "AP": float,
            "NDCG": {K: float, ...},
            "n_target": int,
            "n_relevant_bin": int,
         },
         ...
      ]
    }
    """
    # Robustness: accept (trials, num_dup) tuple
    if isinstance(trials_out, tuple) and len(trials_out) >= 1:
        trials_raw = trials_out[0]
    else:
        trials_raw = trials_out

    trials = list(trials_raw)
    if len(trials) == 0:
        print("[ranking_metrics] No trials provided.")
        return {"ks": list(ks), "per_model": {}, "per_trial": []}

    ks_sorted = sorted(set(int(k) for k in ks if k >= 1))
    per_trial_records = []

    # --- helper for NDCG ---
    def _dcg_at_k(rel, K):
        """rel: list/array of graded relevances."""
        r = np.asarray(rel, dtype=float)
        if r.size == 0:
            return 0.0
        K_eff = min(K, len(r))
        gains = (2.0 ** r[:K_eff] - 1.0) / np.log2(np.arange(2, 2 + K_eff))
        return float(gains.sum())

    for t in trials:
        model = t.get("model", "default")
        trial_num = t.get("trial_number", None)
        target_missing = set(t.get("target_missing", []))

        # If no target nodes, skip this trial (nothing to recover)
        if len(target_missing) == 0:
            continue

        topN_candidates = t.get("topN_candidates", [])
        if not topN_candidates:
            # no candidates at all
            continue

        # Build relevance lists along the ranking
        rel_bin = []   # binary relevance per candidate
        rel_grad = []  # graded relevance per candidate (#correct nodes)
        for cand in topN_candidates:
            guessed_nodes = set(cand.get("guessed", []))
            n_correct = len(guessed_nodes & target_missing)
            rel_grad.append(float(n_correct))
            rel_bin.append(1.0 if n_correct > 0 else 0.0)

        rel_bin = np.asarray(rel_bin, dtype=float)
        rel_grad = np.asarray(rel_grad, dtype=float)

        # ---- MRR ----
        idx_relevant = np.where(rel_bin > 0)[0]
        if idx_relevant.size == 0:
            rr = 0.0
        else:
            r = int(idx_relevant[0]) + 1  # 1-based rank
            rr = 1.0 / float(r)

        # ---- MAP (binary AP) ----
        num_rel = float(np.sum(rel_bin))
        if num_rel == 0:
            ap = 0.0
        else:
            prec_sum = 0.0
            rel_so_far = 0.0
            for i, rel_i in enumerate(rel_bin):
                if rel_i > 0:
                    rel_so_far += 1.0
                    prec_i = rel_so_far / float(i + 1)
                    prec_sum += prec_i
            ap = prec_sum / num_rel

        # ---- NDCG@K (graded) ----
        ndcg_per_K = {}
        for K in ks_sorted:
            dcg = _dcg_at_k(rel_grad, K)
            # ideal rels are just rel_grad sorted descending
            ideal_rel = np.sort(rel_grad)[::-1]
            idcg = _dcg_at_k(ideal_rel, K)
            if idcg > 0:
                ndcg = dcg / idcg
            else:
                ndcg = 0.0
            ndcg_per_K[K] = float(ndcg)

        per_trial_records.append({
            "model": model,
            "trial_number": trial_num,
            "MRR_contrib": float(rr),
            "AP": float(ap),
            "NDCG": ndcg_per_K,
            "n_target": int(len(target_missing)),
            "n_relevant_bin": int(np.sum(rel_bin > 0)),
        })

    if not per_trial_records:
        print("[ranking_metrics] No trials with non-empty target_missing.")
        return {"ks": ks_sorted, "per_model": {}, "per_trial": []}

    # ---- Aggregate per model ----
    per_model = {}
    models = sorted(set(r["model"] for r in per_trial_records))

    for model in models:
        recs_m = [r for r in per_trial_records if r["model"] == model]
        if not recs_m:
            continue

        mrr_vals = np.array([r["MRR_contrib"] for r in recs_m], dtype=float)
        ap_vals  = np.array([r["AP"] for r in recs_m], dtype=float)

        ndcg_agg = {}
        for K in ks_sorted:
            ndcg_vals = np.array(
                [r["NDCG"].get(K, 0.0) for r in recs_m],
                dtype=float
            )
            ndcg_agg[K] = float(ndcg_vals.mean())

        per_model[model] = {
            "MRR": float(mrr_vals.mean()),
            "MAP": float(ap_vals.mean()),
            "NDCG": ndcg_agg,
            "support_trials": len(recs_m),
        }

    # Pretty print
    print("\n=== Classic ranking metrics (MRR / MAP / NDCG) ===")
    for model in models:
        pm = per_model[model]
        print(f"\nModel: {model}")
        print(f"  MRR = {pm['MRR']:.4f}")
        print(f"  MAP = {pm['MAP']:.4f}")
        for K in ks_sorted:
            nd = pm["NDCG"].get(K, 0.0)
            print(f"  NDCG@{K} = {nd:.4f}")
        print(f"  (support_trials = {pm['support_trials']})")
    print("=================================================\n")

    return {
        "ks": ks_sorted,
        "per_model": per_model,
        "per_trial": per_trial_records,
    }

def ranking_gap_based_guessing_old(
    em: Iterable[Any],
    Em_all: Iterable[Iterable[Any]],
    Eo_all: Iterable[Iterable[Any]],
    S_steps_clique: Sequence[Any],
    S_steps_hyper: Sequence[Any],
    Vpool: Sequence[Any],
    node_map: Mapping[Any, int],
    *,
    alpha: float = 0.0,
    label_clique: str = "Clique",
    label_hyper: str = "Hyperwalk",
    method: str = "js_generalized",
    preserved: Optional[Iterable[Any]] = None,
    max_candidates: int = 4000,
    sample_mode: str = "exhaustive_if_small",   # {"random","exhaustive_if_small"}
    seed: int = 123,
    topN_to_show: Optional[int] = 300,
    annotate_true: bool = True,
    k_list: Optional[Sequence[int]] = None,

    # visibility & monitoring
    progress: bool = True,                         # master switch
    progress_levels: Tuple[str, ...] = ("stages","sizes","partials","scoring"),
    verbose: int = 1,
    log_every: int = 25000,

    # partials
    compute_partials: bool = True,
    partial_sample_mode: Optional[str] = None,
    partial_max_candidates: Optional[int] = None,

    # heatmaps
    draw_heatmaps: bool = True,
    heatmap_pool: Tuple[bool, bool] = (True, True),  # (negatives-only, vs-Eo_all)
    heatmap_norm: str = "raw",   # {"raw","zscore_row"}
    cmap: str = "viridis",
) -> Tuple[List[Dict[str, Any]], int]:
    """
    Python 3.9–safe version.

    Adds:
      - Partial-completion ranks & scores + progress bars + heatmaps.
      - A Top-N 'guessed hyperedges' output in the SAME FORMAT as
        `guess_neighbors_retention_all_trials_TopN`, but with:

          J(U) = - gap(U),

        where gap(U) is the average dispersion of ranks across K for the
        Hyperwalk model (lower gap => higher J, more consistent over K).

    Returns
    -------
    trials_out, num_duplicates_skipped
      trials_out: list with a single trial dict (trial_number=0) for Hyperwalk.
      num_duplicates_skipped: always 0 here (no global dedupe needed).
    """
    rng = random.Random(seed)

    # ---------------- tqdm wrappers ----------------
    def _get_tqdm():
        if progress:
            try:
                from tqdm.auto import tqdm as _tqdm
                return _tqdm
            except Exception:
                pass
        def _noop(iterable=None, **kwargs):
            return iterable if iterable is not None else None
        return _noop

    tqdm = _get_tqdm()

    def _maybe_bar(iterable, total=None, desc="", level=None, **kw):
        if (not progress) or (level and level not in progress_levels):
            return iterable
        return tqdm(iterable, total=total, desc=desc, leave=False, **kw)

    # ---------------- helpers ----------------
    def _to_tuple_sorted(edge) -> Tuple:
        if isinstance(edge, (set, frozenset)):
            return tuple(sorted(edge))
        if isinstance(edge, (list, tuple, np.ndarray)):
            return tuple(sorted(edge))
        return tuple(sorted(list(edge)))

    def _to_key(edge) -> frozenset:
        if isinstance(edge, frozenset):
            return edge
        if isinstance(edge, (set, list, tuple, np.ndarray)):
            return frozenset(edge)
        return frozenset(list(edge))

    def _extract_scores(scored_obj, method_name: str) -> np.ndarray:
        if isinstance(scored_obj, dict) and method_name in scored_obj:
            return np.asarray(scored_obj[method_name]).reshape(-1)
        if isinstance(scored_obj, (tuple, list)) and len(scored_obj) >= 1:
            arr0 = np.asarray(scored_obj[0])
            if arr0.ndim == 1:
                return arr0
        arr = np.asarray(scored_obj)
        if arr.ndim == 1:
            return arr
        raise TypeError("Unrecognized return shape from compute_hyperedge_scores.")

    def _rank_target_over_steps(S_steps, cands_list, idx_target, steps):
        out = []
        it = _maybe_bar(steps, total=len(steps), desc="score/rank over k", level="scoring")
        for k in it:
            S_curr = S_steps[k - 1]
            scored = compute_hyperedge_scores(cands_list, S_curr, node_map, methods=[method])
            scores = _extract_scores(scored, method)
            order = np.argsort(-scores)
            out.append(int(np.where(order == idx_target)[0][0]) + 1)
        return np.array(out, dtype=float)

    def _score_target_over_steps(S_steps, cands_list, idx_target, steps):
        out = []
        it = _maybe_bar(steps, total=len(steps), desc="score value over k", level="scoring")
        for k in it:
            S_curr = S_steps[k - 1]
            scored = compute_hyperedge_scores(cands_list, S_curr, node_map, methods=[method])
            scores = _extract_scores(scored, method)
            out.append(float(scores[idx_target]))
        return np.array(out, dtype=float)

    def _zscore_rows(mat: np.ndarray) -> np.ndarray:
        mu = np.nanmean(mat, axis=1, keepdims=True)
        sd = np.nanstd(mat, axis=1, keepdims=True)
        sd = np.where(sd == 0, 1.0, sd)
        return (mat - mu) / sd

    # ---------------- normalize inputs ----------------
    true_edge = _to_tuple_sorted(em)
    k_size = len(true_edge)
    if k_size < 2:
        raise ValueError("True hyperedge must have size >= 2.")

    Vpool_set = set(Vpool)
    if any(u not in Vpool_set or u not in node_map for u in true_edge):
        raise ValueError("Some nodes of `em` are not in Vpool or node_map.")

    if preserved is None:
        a = max(0.0, min(1.0, float(alpha)))
        m = int(round(a * k_size))
        if m >= k_size:
            m = k_size - 1
        preserved_nodes = tuple(sorted(rng.sample(list(true_edge), m))) if m > 0 else tuple()
    else:
        preserved_nodes = tuple(sorted(preserved))
    m = len(preserved_nodes)

    forbidden_keys = set()
    for coll in (Em_all, Eo_all):
        if coll is None:
            continue
        for e in coll:
            try:
                forbidden_keys.add(_to_key(e))
            except Exception:
                continue
    true_key = _to_key(true_edge)

    # group Eo by size
    Eo_by_size: Dict[int, List[Tuple]] = {}
    if Eo_all is not None:
        for e in Eo_all:
            t = _to_tuple_sorted(e)
            Eo_by_size.setdefault(len(t), []).append(t)

    # steps
    K = min(len(S_steps_clique), len(S_steps_hyper))
    steps = list(range(1, K + 1)) if k_list is None else [k for k in k_list if 1 <= k <= K]
    if not steps:
        raise ValueError("k_list has no valid steps within both tensors' range.")

    timings: Dict[str, float] = {}
    t0 = time.perf_counter()

    # ---------------- STAGE: build negatives (full size) ----------------
    base_pool = sorted(Vpool_set)
    monitor = {
        "mode": sample_mode,
        "preserved": preserved_nodes,
        "alpha_used": (None if preserved is not None else alpha),
        "k_size": k_size,
        "total_all_combinations": 0,
        "target_negatives": max(0, max_candidates - 1),
        "attempts": 0,
        "accepted_negatives": 0,
        "filtered_forbidden": 0,
        "filtered_true": 0,
        "duplicates_rejected": 0,
    }

    if len(preserved_nodes) > 0:
        remain_pool = sorted(Vpool_set.difference(set(preserved_nodes)))
        r = k_size - len(preserved_nodes)
        if r <= 0:
            if len(preserved_nodes) == k_size:
                preserved_nodes = tuple(sorted(true_edge[:-1]))
                remain_pool = sorted(Vpool_set.difference(set(preserved_nodes)))
                r = 1
            else:
                raise ValueError("Invalid preserved size; must be < |em|.")
        total_all = math.comb(len(remain_pool), r)
        monitor["total_all_combinations"] = total_all

        def _gen_all_full():
            for comb in itertools.combinations(remain_pool, r):
                yield tuple(sorted(tuple(preserved_nodes) + tuple(comb)))
    else:
        total_all = math.comb(len(base_pool), k_size)
        monitor["total_all_combinations"] = total_all

        def _gen_all_full():
            for comb in itertools.combinations(base_pool, k_size):
                yield tuple(sorted(comb))

    if verbose >= 1:
        print(f"[Gen] |E|={k_size}, alpha={monitor['alpha_used']}, preserved={preserved_nodes}, "
              f"mode='{sample_mode}', total combos={monitor['total_all_combinations']:,}, "
              f"target negatives={monitor['target_negatives']:,}")

    cap_neg = monitor["target_negatives"]

    stage_it = _maybe_bar([0], desc="build negatives (full size)", level="stages")
    for _ in stage_it:
        if sample_mode == "exhaustive_if_small":
            negatives: List[Tuple] = []
            it = _maybe_bar(_gen_all_full(), total=monitor["total_all_combinations"],
                            desc="enumerate combos", level="stages")
            for cand in it:
                key = _to_key(cand)
                if key == true_key:
                    monitor["filtered_true"] += 1
                    continue
                if key in forbidden_keys:
                    monitor["filtered_forbidden"] += 1
                    continue
                negatives.append(cand)
                if cap_neg and len(negatives) >= cap_neg:
                    break
            if cap_neg and len(negatives) > cap_neg:
                negatives = negatives[:cap_neg]
            monitor.update({"attempts": None, "accepted_negatives": len(negatives)})
        else:
            negatives_set: set = set()
            target = min(cap_neg, monitor["total_all_combinations"]) if cap_neg else monitor["total_all_combinations"]
            it = _maybe_bar(range(target), total=target, desc="sample negatives", level="stages")
            attempts = 0
            filtered_forbidden = 0
            filtered_true = 0
            duplicates_rejected = 0
            max_attempts = max(500000, 10 * (target if target > 0 else 1) + 10000)
            while len(negatives_set) < target and attempts < max_attempts:
                attempts += 1
                if len(preserved_nodes) > 0:
                    r = k_size - len(preserved_nodes)
                    sample = tuple(sorted(tuple(preserved_nodes) + tuple(rng.sample(remain_pool, r))))
                else:
                    sample = tuple(sorted(rng.sample(base_pool, k_size)))
                key = _to_key(sample)
                if key == true_key:
                    filtered_true += 1
                    continue
                if key in forbidden_keys:
                    filtered_forbidden += 1
                    continue
                if sample in negatives_set:
                    duplicates_rejected += 1
                    continue
                negatives_set.add(sample)
                if it is None and verbose >= 2 and (attempts % log_every == 0):
                    print(f"[Gen] attempts={attempts:,} accepted={len(negatives_set):,} "
                          f"(forbidden={filtered_forbidden:,}, true={filtered_true:,}, dup={duplicates_rejected:,})")
            negatives = sorted(negatives_set)
            monitor.update({
                "attempts": attempts,
                "accepted_negatives": len(negatives_set),
                "filtered_forbidden": filtered_forbidden,
                "filtered_true": filtered_true,
                "duplicates_rejected": duplicates_rejected,
            })
    timings["build_negatives_full"] = time.perf_counter() - t0

    candidates = list(negatives)
    candidates.append(true_edge)
    true_idx = len(candidates) - 1

    # ---------------- STAGE: score full-size ----------------
    t1 = time.perf_counter()
    color_cycle = plt.rcParams['axes.prop_cycle'].by_key().get('color', [])
    n_colors = max(1, len(color_cycle))

    results: Dict[str, Any] = {
        "true_edge": true_edge,
        "preserved": preserved_nodes,
        "alpha_used": (None if preserved is not None else alpha),
        "candidates": candidates,
        "candidate_count": len(candidates),
        "negatives_count": len(negatives),
        "steps": steps,
        "ranks": {label_clique: [], label_hyper: []},
        "true_scores": {label_clique: [], label_hyper: []},
        "sorted_curves": {label_clique: {}, label_hyper: {}},
        "monitor": monitor,
        "timings": timings,

        "rank_matrix": {label_clique: None, label_hyper: None},  # NEW: ranks for ALL candidates

        "partials_neg": {"sizes": [], label_clique: {}, label_hyper: {}},
        "partials_vsEo": {"sizes": [], label_clique: {}, label_hyper: {}},
        "partials_scores_neg": {"sizes": [], label_clique: {}, label_hyper: {}},
        "partials_scores_vsEo": {"sizes": [], label_clique: {}, label_hyper: {}},
    }

    def _score_and_rank_full(S_steps, label):
        M = len(candidates)
        S_len = len(steps)
        rank_mat = np.zeros((M, S_len), dtype=float)  # rows=candidates, cols=steps

        it = _maybe_bar(steps, total=len(steps), desc=f"{label}: full-size scoring", level="stages")
        for j, k in enumerate(it):
            S_curr = S_steps[k - 1]
            scored = compute_hyperedge_scores(candidates, S_curr, node_map, methods=[method])
            scores = _extract_scores(scored, method)
            order = np.argsort(-scores)
            sorted_scores = scores[order]

            # ranks for ALL candidates at this k
            ranks_k = np.empty(M, dtype=float)
            ranks_k[order] = np.arange(1, M + 1)
            rank_mat[:, j] = ranks_k

            rank_true = int(ranks_k[true_idx])
            score_true = float(scores[true_idx])

            Mtot = len(candidates)
            mplot = min(Mtot, topN_to_show) if topN_to_show is not None else Mtot
            x = np.arange(1, mplot + 1)
            y = sorted_scores[:mplot]

            results["ranks"][label].append(rank_true)
            results["true_scores"][label].append(score_true)
            results["sorted_curves"][label][k] = (x, y)

        results["rank_matrix"][label] = rank_mat

    _score_and_rank_full(S_steps_clique, label_clique)
    _score_and_rank_full(S_steps_hyper, label_hyper)
    timings["score_full"] = time.perf_counter() - t1

    # ------- PLOTS (full size) -------
    plt.figure(figsize=(9.5, 5.6))
    for idx, k in enumerate(steps):
        color_k = color_cycle[idx % n_colors]
        xH, yH = results["sorted_curves"][label_hyper][k]
        plt.plot(xH, yH, '-', linewidth=1.8, color=color_k, label=f"{label_hyper} k={k}")
        rH = results["ranks"][label_hyper][idx]
        sH = results["true_scores"][label_hyper][idx]
        if annotate_true and rH <= len(xH):
            plt.scatter([rH], [sH], s=70, facecolors='none', edgecolors=color_k, linewidths=2, zorder=5)

        xC, yC = results["sorted_curves"][label_clique][k]
        plt.plot(xC, yC, '--', linewidth=1.8, color=color_k, label=f"{label_clique} k={k}")
        rC = results["ranks"][label_clique][idx]
        sC = results["true_scores"][label_clique][idx]
        if annotate_true and rC <= len(xC):
            plt.scatter([rC], [sC], s=70, facecolors='none', edgecolors=color_k, linewidths=2, zorder=5)

    plt.xlabel("Rank among candidates (1 = best)")
    plt.ylabel(f"Score ({method})")
    ttl = (f"True vs Non-true candidates (|E|={k_size}, negatives={len(negatives):,}, total={len(candidates):,})\n"
           f"{label_hyper} solid vs {label_clique} dashed — same color per k")
    if len(preserved_nodes) > 0:
        ttl += f" — preserved={preserved_nodes} (alpha={results['alpha_used']})"
    plt.title(ttl)
    plt.grid(True, alpha=0.3)
    plt.legend(ncol=3, frameon=False)
    if topN_to_show is not None:
        plt.xlim(1, topN_to_show)
    plt.tight_layout()
    plt.show()

    plt.figure(figsize=(7.5, 4.6))
    xs = np.array(steps)
    ysC = np.array(results["ranks"][label_clique], dtype=float)
    ysH = np.array(results["ranks"][label_hyper], dtype=float)
    plt.plot(xs, ysH, '-', marker="o", linewidth=2, label=label_hyper)
    plt.plot(xs, ysC, '--', marker="s", linewidth=2, label=label_clique)
    plt.xlabel("Walk step k")
    plt.ylabel("True-edge rank (↓ better)")
    plt.title("True-edge rank over k (non-true negatives only)")
    plt.grid(True, alpha=0.3)
    plt.legend(frameon=False)
    plt.tight_layout()
    plt.show()

    if verbose >= 1:
        summary = []
        for j, k in enumerate(steps):
            summary.append(
                f"k={k}: {label_hyper} rank={results['ranks'][label_hyper][j]}, "
                f"{label_clique} rank={results['ranks'][label_clique][j]}, "
                f"Δrank(H-C)={results['ranks'][label_hyper][j]-results['ranks'][label_clique][j]}"
            )
        print("[Summary ranks] " + " | ".join(summary))

    # ---------------- STAGE: partial-completion ----------------
    if not compute_partials:
        # jump directly to Top-N construction later
        sizes = []
    else:
        t2 = time.perf_counter()

        _partial_mode = partial_sample_mode or sample_mode
        _partial_cap = partial_max_candidates if partial_max_candidates is not None else max_candidates

        def gen_negatives_for_size(s: int, target_edge: Tuple, P: Tuple) -> List[Tuple]:
            base = sorted(Vpool_set)
            cap_neg_s = max(0, _partial_cap - 1)

            if len(P) > 0:
                P_eff = P if len(P) <= s else P[:s]
                remain = sorted(set(base).difference(set(P_eff)))
                r = s - len(P_eff)
                total_all_local = math.comb(len(remain), r) if r >= 0 else 0

                def _gen_all_s():
                    for comb in itertools.combinations(remain, r):
                        yield tuple(sorted(tuple(P_eff) + tuple(comb)))
            else:
                total_all_local = math.comb(len(base), s)

                def _gen_all_s():
                    for comb in itertools.combinations(base, s):
                        yield tuple(sorted(comb))

            negatives_s: List[Tuple] = []
            if _partial_mode == "exhaustive_if_small":
                it_loc = _maybe_bar(_gen_all_s(), total=total_all_local, desc=f"|T|={s}: enumerate", level="partials")
                for cand in it_loc:
                    key = _to_key(cand)
                    if key in forbidden_keys or cand == target_edge:
                        continue
                    negatives_s.append(cand)
                    if cap_neg_s and len(negatives_s) >= cap_neg_s:
                        break
                if cap_neg_s and len(negatives_s) > cap_neg_s:
                    negatives_s = negatives_s[:cap_neg_s]
            else:
                negset: set = set()
                target_local = min(cap_neg_s, total_all_local) if cap_neg_s else total_all_local
                it_loc = _maybe_bar(range(target_local), total=target_local, desc=f"|T|={s}: sample", level="partials")
                attempts = 0
                max_attempts_local = max(500000, 10 * (target_local if target_local > 0 else 1) + 10000)
                if len(P) > 0:
                    P_eff = P if len(P) <= s else P[:s]
                    remain = sorted(set(base).difference(set(P_eff)))
                while len(negset) < target_local and attempts < max_attempts_local:
                    attempts += 1
                    if len(P) > 0:
                        r = s - len(P_eff)
                        sample = tuple(sorted(tuple(P_eff) + tuple(rng.sample(remain, r))))
                    else:
                        sample = tuple(sorted(rng.sample(base, s)))
                    key = _to_key(sample)
                    if key in forbidden_keys or sample == target_edge or sample in negset:
                        continue
                    negset.add(sample)
                negatives_s = sorted(negset)

            cands_s = list(negatives_s)
            cands_s.append(target_edge)
            return cands_s

        sizes = list(range(max(m + 1, 2), k_size + 1))
        results["partials_neg"]["sizes"] = sizes
        results["partials_vsEo"]["sizes"] = sizes
        results["partials_scores_neg"]["sizes"] = sizes
        results["partials_scores_vsEo"]["sizes"] = sizes

        size_it = _maybe_bar(sizes, total=len(sizes), desc="partials: sizes", level="sizes")
        for s in size_it:
            missing = [u for u in true_edge if u not in preserved_nodes]
            add_r = s - m
            part_sets = [tuple(sorted(tuple(preserved_nodes) + tuple(comb)))
                         for comb in itertools.combinations(missing, add_r)]

            avg_ranks_neg = {label_clique: np.zeros(len(steps)), label_hyper: np.zeros(len(steps))}
            avg_ranks_eo  = {label_clique: np.zeros(len(steps)), label_hyper: np.zeros(len(steps))}
            avg_scores_neg = {label_clique: np.zeros(len(steps)), label_hyper: np.zeros(len(steps))}
            avg_scores_eo  = {label_clique: np.zeros(len(steps)), label_hyper: np.zeros(len(steps))}
            count_T = 0

            eo_pool_base = list(Eo_by_size.get(s, []))

            part_it = _maybe_bar(part_sets, total=len(part_sets), desc=f"|T|={s}: subsets", level="partials")
            for T in part_it:
                cands_neg_s = gen_negatives_for_size(s, T, preserved_nodes)
                idx_T_neg = len(cands_neg_s) - 1

                rH_neg = _rank_target_over_steps(S_steps_hyper,  cands_neg_s, idx_T_neg, steps)
                rC_neg = _rank_target_over_steps(S_steps_clique, cands_neg_s, idx_T_neg, steps)
                sH_neg = _score_target_over_steps(S_steps_hyper,  cands_neg_s, idx_T_neg, steps)
                sC_neg = _score_target_over_steps(S_steps_clique, cands_neg_s, idx_T_neg, steps)

                avg_ranks_neg[label_hyper] += rH_neg
                avg_ranks_neg[label_clique] += rC_neg
                avg_scores_neg[label_hyper] += sH_neg
                avg_scores_neg[label_clique] += sC_neg

                eo_pool = eo_pool_base
                if T not in eo_pool:
                    eo_pool = eo_pool + [T]
                idx_T_eo = eo_pool.index(T)

                rH_eo = _rank_target_over_steps(S_steps_hyper,  eo_pool, idx_T_eo, steps)
                rC_eo = _rank_target_over_steps(S_steps_clique, eo_pool, idx_T_eo, steps)
                sH_eo = _score_target_over_steps(S_steps_hyper,  eo_pool, idx_T_eo, steps)
                sC_eo = _score_target_over_steps(S_steps_clique, eo_pool, idx_T_eo, steps)

                avg_ranks_eo[label_hyper] += rH_eo
                avg_ranks_eo[label_clique] += rC_eo
                avg_scores_eo[label_hyper] += sH_eo
                avg_scores_eo[label_clique] += sC_eo

                count_T += 1

            if count_T > 0:
                for lab in (label_hyper, label_clique):
                    avg_ranks_neg[lab]  /= count_T
                    avg_ranks_eo[lab]   /= count_T
                    avg_scores_neg[lab] /= count_T
                    avg_scores_eo[lab]  /= count_T
            else:
                for lab in (label_hyper, label_clique):
                    avg_ranks_neg[lab]  = np.full(len(steps), np.nan)
                    avg_ranks_eo[lab]   = np.full(len(steps), np.nan)
                    avg_scores_neg[lab] = np.full(len(steps), np.nan)
                    avg_scores_eo[lab]  = np.full(len(steps), np.nan)

            results["partials_neg"][label_hyper][s]   = avg_ranks_neg[label_hyper].tolist()
            results["partials_neg"][label_clique][s]  = avg_ranks_neg[label_clique].tolist()
            results["partials_vsEo"][label_hyper][s]  = avg_ranks_eo[label_hyper].tolist()
            results["partials_vsEo"][label_clique][s] = avg_ranks_eo[label_clique].tolist()

            results["partials_scores_neg"][label_hyper][s]   = avg_scores_neg[label_hyper].tolist()
            results["partials_scores_neg"][label_clique][s]  = avg_scores_neg[label_clique].tolist()
            results["partials_scores_vsEo"][label_hyper][s]  = avg_scores_eo[label_hyper].tolist()
            results["partials_scores_vsEo"][label_clique][s] = avg_scores_eo[label_clique].tolist()

        results["timings"]["partials_total"] = time.perf_counter() - t2

        # --------- partial ranks: x = completion, each curve = fixed k, both models together ---------
        def _plot_completion_curves_both(pool_key: str, pool_label: str):
            """
            pool_key in {"partials_neg", "partials_vsEo"}.
            Plots Hyperwalk (solid) and Clique (dashed) on the same axes.
            x = completion size |T|, curves = fixed k.
            """
            xs_loc = np.array(sizes)  # completion levels |T|

            # Build matrices: rows=|T|, cols=k
            RH = np.vstack([np.array(results[pool_key][label_hyper][s], dtype=float) for s in sizes])
            RC = np.vstack([np.array(results[pool_key][label_clique][s], dtype=float) for s in sizes])

            colors = plt.rcParams['axes.prop_cycle'].by_key().get('color', [])
            n_colors_loc = max(1, len(colors))

            fig, ax = plt.subplots(figsize=(9.6, 5.8))

            # Plot both models for each k with the same color (style distinguishes model)
            k_handles_local = []
            for j, kk in enumerate(steps):
                c = colors[j % n_colors_loc]
                yH = RH[:, j]
                yC = RC[:, j]

                # Hyperwalk solid
                hH, = ax.plot(xs_loc, yH, '-', linewidth=2.2, marker='o', ms=4.5, color=c)
                # Clique dashed
                ax.plot(xs_loc, yC, '--', linewidth=2.2, marker='s', ms=4.0, color=c)

                k_handles_local.append(hH)

            ax.set_xlabel("Completion size |T| (preserved + added)")
            ax.set_ylabel("Avg. rank (↓ better)")
            ax.set_title(f"{pool_label}: Rank vs Completion — {label_hyper} (solid) vs {label_clique} (dashed)")
            ax.grid(True, alpha=0.3)

            # Legend 1: colors for k
            leg1 = ax.legend(k_handles_local, [f"k={kk}" for kk in steps],
                             ncol=3, frameon=False, title="Walk length", loc="upper right")

            # Legend 2: line styles for models
            from matplotlib.lines import Line2D
            style_handles = [
                Line2D([0], [0], color="black", lw=2.2, linestyle='-', marker='o', ms=5, label=label_hyper),
                Line2D([0], [0], color="black", lw=2.2, linestyle='--', marker='s', ms=5, label=label_clique),
            ]
            leg2 = ax.legend(handles=style_handles, frameon=False, loc="lower left", title="Model")
            ax.add_artist(leg1)  # keep both legends

            fig.tight_layout()
            plt.show()

        if sizes:
            _plot_completion_curves_both("partials_neg",  "Among negatives-only")
            _plot_completion_curves_both("partials_vsEo", "Among Eo_all (same size)")

    # --------- HEATMAPS (scores) ----------
    def _build_matrix(score_dict_for_label: Dict[int, List[float]], _sizes: List[int]) -> np.ndarray:
        return np.vstack([np.array(score_dict_for_label[s], dtype=float) for s in _sizes])

    def _plot_score_heatmap(title, steps_list, _sizes, score_dict_for_label, label):
        mat = _build_matrix(score_dict_for_label, _sizes)
        if heatmap_norm == "zscore_row":
            mat_plot = _zscore_rows(mat); cbar_label = f"Score z (row-wise) — {method}"
        else:
            mat_plot = mat; cbar_label = f"Score ({method})"
        plt.figure(figsize=(8.8, 5.6))
        im = plt.imshow(mat_plot, aspect='auto', origin='lower', cmap=cmap)
        plt.colorbar(im, label=cbar_label)
        plt.yticks(list(range(len(_sizes))), [str(s) for s in _sizes])
        plt.xticks(list(range(len(steps_list))), [str(k) for k in steps_list])
        plt.ylabel("|T| (completion level)"); plt.xlabel("Walk step k")
        plt.title(f"{title}\n{label}")
        plt.tight_layout(); plt.show()

    if draw_heatmaps and compute_partials and sizes:
        show_neg, show_eo = heatmap_pool
        if show_neg:
            _plot_score_heatmap("Partial-completion scores among negatives-only",
                                steps, sizes, results["partials_scores_neg"][label_hyper], label_hyper)
            _plot_score_heatmap("Partial-completion scores among negatives-only",
                                steps, sizes, results["partials_scores_neg"][label_clique], label_clique)
        if show_eo:
            _plot_score_heatmap("Partial-completion scores among Eo_all (same size)",
                                steps, sizes, results["partials_scores_vsEo"][label_hyper], label_hyper)
            _plot_score_heatmap("Partial-completion scores among Eo_all (same size)",
                                steps, sizes, results["partials_scores_vsEo"][label_clique], label_clique)

    if verbose >= 1:
        total = sum(results["timings"].values())
        print(f"[Timings] build_negatives_full={results['timings'].get('build_negatives_full',0):.2f}s | "
              f"score_full={results['timings'].get('score_full',0):.2f}s | "
              f"partials_total={results['timings'].get('partials_total',0):.2f}s | total~{total:.2f}s")

    # =====================================================================
    # NEW PART: Top-N guessed hyperedges based on multi-K rank GAP
    # =====================================================================
    # We use Hyperwalk's full-size rank matrix to define:
    #   gap(U) = mean_k |rank_k(U) - mean_rank(U)|
    # and score:
    #   J(U) = - gap(U)   (higher J => more consistent ranks over K)
    # Then construct a Top-N list in the same format as
    # guess_neighbors_retention_all_trials_TopN.
    # ---------------------------------------------------------------------
    rank_mat_hyper = results["rank_matrix"][label_hyper]  # shape: (M, |steps|)
    if rank_mat_hyper is None:
        raise RuntimeError("Hyperwalk rank matrix missing — something went wrong upstream.")

    M = rank_mat_hyper.shape[0]
    cand_indices = [i for i in range(M) if i != true_idx]  # exclude the true edge from guesses

    mean_ranks = rank_mat_hyper.mean(axis=1)              # shape (M,)
    # average absolute deviation from mean rank, a proxy for "average gap across K"
    gap_vals = np.mean(np.abs(rank_mat_hyper - mean_ranks[:, None]), axis=1)

    # how many guesses? reuse topN_to_show as knob (default 10 if None)
    default_topN = 10
    eff_topN = topN_to_show if topN_to_show is not None else default_topN
    eff_topN = max(1, int(eff_topN))
    eff_topN = min(eff_topN, len(cand_indices))

    # sort candidates (excluding true_idx) by ascending gap (i.e. descending J)
    cand_indices_sorted = sorted(cand_indices, key=lambda i: gap_vals[i])
    top_indices = cand_indices_sorted[:eff_topN]

    # define J(U) = -gap(U), mimic "maximization" structure
    J_vals = -gap_vals

    true_set = set(true_edge)
    preserved_set = set(preserved_nodes)
    target_missing = [u for u in true_edge if u not in preserved_set]

    topN_candidates = []
    topN_completed = []
    topN_J = []

    for idx in top_indices:
        edge = candidates[idx]
        edge_set = set(edge)
        guessed_nodes = list(edge_set.difference(preserved_set))

        J_u = float(J_vals[idx])

        topN_candidates.append({
            'guessed': guessed_nodes,
            'completed': tuple(edge),
            'J': J_u,
            'F_w': 0.0,     # not used here
            'G_w': 0.0      # not used here
        })
        topN_completed.append(tuple(edge))
        topN_J.append(J_u)

    # Top-1 alias fields (best by J = most consistent over K)
    best_idx = top_indices[0]
    best_edge = candidates[best_idx]
    best_edge_set = set(best_edge)
    best_guessed = list(best_edge_set.difference(preserved_set))
    best_J = float(J_vals[best_idx])

    # As a legacy hook, we can store the rank at the largest k as "score_lastK_best"
    score_lastK_best = float(rank_mat_hyper[best_idx, -1])

    true_missing_set = set(target_missing)
    correct = tuple(x for x in best_guessed if x in true_missing_set)
    correct_count = len(correct)
    denom = len(true_missing_set) if true_missing_set else 1
    correct_ratio = correct_count / denom

    trials_out: List[Dict[str, Any]] = []
    out_trial = {
        'trial_number': 0,
        'preserved': tuple(preserved_nodes),

        # Top-1 alias (best by J = -gap over K)
        'guessed': best_guessed,
        'completed': tuple(best_edge),

        # Scores (note: J here is -gap, larger is better = more consistent)
        'score_J_best': best_J,
        'score_lastK_best': score_lastK_best,

        # Truth alignment
        'target_missing': tuple(target_missing),
        'correct':   correct,
        'correct_count': int(correct_count),
        'correct_ratio': float(correct_ratio),

        # Meta (kept for compatibility, but not used here)
        'retention_k_min': 1,
        'retention_k_max': None,
        'lambda_retention': 0.0,

        # Full Top-N proposals ranked by J(U)
        'topN_candidates': topN_candidates,
        'topN_completed': topN_completed,
        'topN_J': topN_J,

        # Attach full diagnostic results (heatmaps, partials, etc.)
        'results_heatmap': results,
    }

    out_trial['trace'] = [
        {'stage': 'multiK_rank_gap', 'steps': list(steps),
         'objective': 'J(U) = -mean_k |rank_k(U) - mean_rank(U)|'}
    ]

    trials_out.append(out_trial)

    num_duplicates_skipped = 0
    return trials_out, num_duplicates_skipped


def compare_true_vs_nontrue_candidates_heatmap(
    em: Iterable[Any],
    Em_all: Iterable[Iterable[Any]],
    Eo_all: Iterable[Iterable[Any]],
    S_steps_clique: Sequence[Any],
    S_steps_hyper: Sequence[Any],
    Vpool: Sequence[Any],
    node_map: Mapping[Any, int],
    *,
    alpha: float = 0.0,
    label_clique: str = "Clique",
    label_hyper: str = "Hyperwalk",
    method: str = "js_generalized",
    preserved: Optional[Iterable[Any]] = None,
    max_candidates: int = 4000,
    sample_mode: str = "exhaustive_if_small",   # {"random","exhaustive_if_small"}
    seed: int = 123,
    topN_to_show: Optional[int] = 300,
    annotate_true: bool = True,
    k_list: Optional[Sequence[int]] = None,

    # visibility & monitoring
    progress: bool = True,                         # master switch
    progress_levels: Tuple[str, ...] = ("stages","sizes","partials","scoring"),
    verbose: int = 1,
    log_every: int = 25000,

    # partials
    compute_partials: bool = True,
    partial_sample_mode: Optional[str] = None,
    partial_max_candidates: Optional[int] = None,

    # heatmaps
    draw_heatmaps: bool = True,
    heatmap_pool: Tuple[bool, bool] = (True, True),  # (negatives-only, vs-Eo_all)
    heatmap_norm: str = "raw",   # {"raw","zscore_row"}
    cmap: str = "viridis",
) -> Dict[str, Any]:
    """
    Python 3.9–safe version (no `|` unions, no walrus).
    Adds partial-completion ranks & scores + progress bars + heatmaps.
    """
    rng = random.Random(seed)

    # ---------------- tqdm wrappers ----------------
    def _get_tqdm():
        if progress:
            try:
                from tqdm.auto import tqdm as _tqdm
                return _tqdm
            except Exception:
                pass
        def _noop(iterable=None, **kwargs):
            return iterable if iterable is not None else None
        return _noop

    tqdm = _get_tqdm()

    def _maybe_bar(iterable, total=None, desc="", level=None, **kw):
        if (not progress) or (level and level not in progress_levels):
            return iterable
        return tqdm(iterable, total=total, desc=desc, leave=False, **kw)

    # ---------------- helpers ----------------
    def _to_tuple_sorted(edge) -> Tuple:
        if isinstance(edge, (set, frozenset)):
            return tuple(sorted(edge))
        if isinstance(edge, (list, tuple, np.ndarray)):
            return tuple(sorted(edge))
        return tuple(sorted(list(edge)))

    def _to_key(edge) -> frozenset:
        if isinstance(edge, frozenset):
            return edge
        if isinstance(edge, (set, list, tuple, np.ndarray)):
            return frozenset(edge)
        return frozenset(list(edge))

    def _extract_scores(scored_obj, method_name: str) -> np.ndarray:
        if isinstance(scored_obj, dict) and method_name in scored_obj:
            return np.asarray(scored_obj[method_name]).reshape(-1)
        if isinstance(scored_obj, (tuple, list)) and len(scored_obj) >= 1:
            arr0 = np.asarray(scored_obj[0])
            if arr0.ndim == 1:
                return arr0
        arr = np.asarray(scored_obj)
        if arr.ndim == 1:
            return arr
        raise TypeError("Unrecognized return shape from compute_hyperedge_scores.")

    def _rank_target_over_steps(S_steps, cands_list, idx_target, steps):
        out = []
        it = _maybe_bar(steps, total=len(steps), desc="score/rank over k", level="scoring")
        for k in it:
            S_curr = S_steps[k - 1]
            scored = compute_hyperedge_scores(cands_list, S_curr, node_map, methods=[method])
            scores = _extract_scores(scored, method)
            order = np.argsort(-scores)
            out.append(int(np.where(order == idx_target)[0][0]) + 1)
        return np.array(out, dtype=float)

    def _score_target_over_steps(S_steps, cands_list, idx_target, steps):
        out = []
        it = _maybe_bar(steps, total=len(steps), desc="score value over k", level="scoring")
        for k in it:
            S_curr = S_steps[k - 1]
            scored = compute_hyperedge_scores(cands_list, S_curr, node_map, methods=[method])
            scores = _extract_scores(scored, method)
            out.append(float(scores[idx_target]))
        return np.array(out, dtype=float)

    def _zscore_rows(mat: np.ndarray) -> np.ndarray:
        mu = np.nanmean(mat, axis=1, keepdims=True)
        sd = np.nanstd(mat, axis=1, keepdims=True)
        sd = np.where(sd == 0, 1.0, sd)
        return (mat - mu) / sd

    # ---------------- normalize inputs ----------------
    true_edge = _to_tuple_sorted(em)
    k_size = len(true_edge)
    if k_size < 2:
        raise ValueError("True hyperedge must have size >= 2.")

    Vpool_set = set(Vpool)
    if any(u not in Vpool_set or u not in node_map for u in true_edge):
        raise ValueError("Some nodes of `em` are not in Vpool or node_map.")

    if preserved is None:
        a = max(0.0, min(1.0, float(alpha)))
        m = int(round(a * k_size))
        if m >= k_size:
            m = k_size - 1
        preserved_nodes = tuple(sorted(rng.sample(list(true_edge), m))) if m > 0 else tuple()
    else:
        preserved_nodes = tuple(sorted(preserved))
    m = len(preserved_nodes)

    forbidden_keys = set()
    for coll in (Em_all, Eo_all):
        if coll is None:
            continue
        for e in coll:
            try:
                forbidden_keys.add(_to_key(e))
            except Exception:
                continue
    true_key = _to_key(true_edge)

    # group Eo by size
    Eo_by_size: Dict[int, List[Tuple]] = {}
    if Eo_all is not None:
        for e in Eo_all:
            t = _to_tuple_sorted(e)
            Eo_by_size.setdefault(len(t), []).append(t)

    # steps
    K = min(len(S_steps_clique), len(S_steps_hyper))
    steps = list(range(1, K + 1)) if k_list is None else [k for k in k_list if 1 <= k <= K]
    if not steps:
        raise ValueError("k_list has no valid steps within both tensors' range.")

    timings: Dict[str, float] = {}
    t0 = time.perf_counter()

    # ---------------- STAGE: build negatives (full size) ----------------
    base_pool = sorted(Vpool_set)
    monitor = {
        "mode": sample_mode,
        "preserved": preserved_nodes,
        "alpha_used": (None if preserved is not None else alpha),
        "k_size": k_size,
        "total_all_combinations": 0,
        "target_negatives": max(0, max_candidates - 1),
        "attempts": 0,
        "accepted_negatives": 0,
        "filtered_forbidden": 0,
        "filtered_true": 0,
        "duplicates_rejected": 0,
    }

    if len(preserved_nodes) > 0:
        remain_pool = sorted(Vpool_set.difference(set(preserved_nodes)))
        r = k_size - len(preserved_nodes)
        if r <= 0:
            if len(preserved_nodes) == k_size:
                preserved_nodes = tuple(sorted(true_edge[:-1]))
                remain_pool = sorted(Vpool_set.difference(set(preserved_nodes)))
                r = 1
            else:
                raise ValueError("Invalid preserved size; must be < |em|.")
        total_all = math.comb(len(remain_pool), r)
        monitor["total_all_combinations"] = total_all

        def _gen_all_full():
            for comb in itertools.combinations(remain_pool, r):
                yield tuple(sorted(tuple(preserved_nodes) + tuple(comb)))
    else:
        total_all = math.comb(len(base_pool), k_size)
        monitor["total_all_combinations"] = total_all

        def _gen_all_full():
            for comb in itertools.combinations(base_pool, k_size):
                yield tuple(sorted(comb))

    if verbose >= 1:
        print(f"[Gen] |E|={k_size}, alpha={monitor['alpha_used']}, preserved={preserved_nodes}, "
              f"mode='{sample_mode}', total combos={monitor['total_all_combinations']:,}, "
              f"target negatives={monitor['target_negatives']:,}")

    cap_neg = monitor["target_negatives"]

    stage_it = _maybe_bar([0], desc="build negatives (full size)", level="stages")
    for _ in stage_it:
        if sample_mode == "exhaustive_if_small":
            negatives: List[Tuple] = []
            it = _maybe_bar(_gen_all_full(), total=monitor["total_all_combinations"],
                            desc="enumerate combos", level="stages")
            for cand in it:
                key = _to_key(cand)
                if key == true_key:
                    monitor["filtered_true"] += 1
                    continue
                if key in forbidden_keys:
                    monitor["filtered_forbidden"] += 1
                    continue
                negatives.append(cand)
                if cap_neg and len(negatives) >= cap_neg:
                    break
            if cap_neg and len(negatives) > cap_neg:
                negatives = negatives[:cap_neg]
            monitor.update({"attempts": None, "accepted_negatives": len(negatives)})
        else:
            negatives_set: set = set()
            target = min(cap_neg, monitor["total_all_combinations"]) if cap_neg else monitor["total_all_combinations"]
            it = _maybe_bar(range(target), total=target, desc="sample negatives", level="stages")
            attempts = 0
            filtered_forbidden = 0
            filtered_true = 0
            duplicates_rejected = 0
            max_attempts = max(500000, 10 * (target if target > 0 else 1) + 10000)
            while len(negatives_set) < target and attempts < max_attempts:
                attempts += 1
                if len(preserved_nodes) > 0:
                    r = k_size - len(preserved_nodes)
                    sample = tuple(sorted(tuple(preserved_nodes) + tuple(rng.sample(remain_pool, r))))
                else:
                    sample = tuple(sorted(rng.sample(base_pool, k_size)))
                key = _to_key(sample)
                if key == true_key:
                    filtered_true += 1
                    continue
                if key in forbidden_keys:
                    filtered_forbidden += 1
                    continue
                if sample in negatives_set:
                    duplicates_rejected += 1
                    continue
                negatives_set.add(sample)
                if it is None and verbose >= 2 and (attempts % log_every == 0):
                    print(f"[Gen] attempts={attempts:,} accepted={len(negatives_set):,} "
                          f"(forbidden={filtered_forbidden:,}, true={filtered_true:,}, dup={duplicates_rejected:,})")
            negatives = sorted(negatives_set)
            monitor.update({
                "attempts": attempts,
                "accepted_negatives": len(negatives_set),
                "filtered_forbidden": filtered_forbidden,
                "filtered_true": filtered_true,
                "duplicates_rejected": duplicates_rejected,
            })
    timings["build_negatives_full"] = time.perf_counter() - t0

    candidates = list(negatives)
    candidates.append(true_edge)
    true_idx = len(candidates) - 1

    # ---------------- STAGE: score full-size ----------------
    t1 = time.perf_counter()
    color_cycle = plt.rcParams['axes.prop_cycle'].by_key().get('color', [])
    n_colors = max(1, len(color_cycle))

    results: Dict[str, Any] = {
        "true_edge": true_edge,
        "preserved": preserved_nodes,
        "alpha_used": (None if preserved is not None else alpha),
        "candidates": candidates,
        "candidate_count": len(candidates),
        "negatives_count": len(negatives),
        "steps": steps,
        "ranks": {label_clique: [], label_hyper: []},
        "true_scores": {label_clique: [], label_hyper: []},
        "sorted_curves": {label_clique: {}, label_hyper: {}},
        "monitor": monitor,
        "timings": timings,

        "partials_neg": {"sizes": [], label_clique: {}, label_hyper: {}},
        "partials_vsEo": {"sizes": [], label_clique: {}, label_hyper: {}},
        "partials_scores_neg": {"sizes": [], label_clique: {}, label_hyper: {}},
        "partials_scores_vsEo": {"sizes": [], label_clique: {}, label_hyper: {}},
    }

    def _score_and_rank_full(S_steps, label):
        it = _maybe_bar(steps, total=len(steps), desc=f"{label}: full-size scoring", level="stages")
        for k in it:
            S_curr = S_steps[k - 1]
            scored = compute_hyperedge_scores(candidates, S_curr, node_map, methods=[method])
            scores = _extract_scores(scored, method)
            order = np.argsort(-scores)
            sorted_scores = scores[order]

            rank_true = int(np.where(order == true_idx)[0][0]) + 1
            score_true = float(scores[true_idx])

            M = len(candidates)
            mplot = min(M, topN_to_show) if topN_to_show is not None else M
            x = np.arange(1, mplot + 1)
            y = sorted_scores[:mplot]

            results["ranks"][label].append(rank_true)
            results["true_scores"][label].append(score_true)
            results["sorted_curves"][label][k] = (x, y)

    _score_and_rank_full(S_steps_clique, label_clique)
    _score_and_rank_full(S_steps_hyper, label_hyper)
    timings["score_full"] = time.perf_counter() - t1

    # ------- PLOTS (full size) -------
    plt.figure(figsize=(9.5, 5.6))
    for idx, k in enumerate(steps):
        color_k = color_cycle[idx % n_colors]
        xH, yH = results["sorted_curves"][label_hyper][k]
        plt.plot(xH, yH, '-', linewidth=1.8, color=color_k, label=f"{label_hyper} k={k}")
        rH = results["ranks"][label_hyper][idx]
        sH = results["true_scores"][label_hyper][idx]
        if annotate_true and rH <= len(xH):
            plt.scatter([rH], [sH], s=70, facecolors='none', edgecolors=color_k, linewidths=2, zorder=5)

        xC, yC = results["sorted_curves"][label_clique][k]
        plt.plot(xC, yC, '--', linewidth=1.8, color=color_k, label=f"{label_clique} k={k}")
        rC = results["ranks"][label_clique][idx]
        sC = results["true_scores"][label_clique][idx]
        if annotate_true and rC <= len(xC):
            plt.scatter([rC], [sC], s=70, facecolors='none', edgecolors=color_k, linewidths=2, zorder=5)

    plt.xlabel("Rank among candidates (1 = best)")
    plt.ylabel(f"Score ({method})")
    ttl = (f"True vs Non-true candidates (|E|={k_size}, negatives={len(negatives):,}, total={len(candidates):,})\n"
           f"{label_hyper} solid vs {label_clique} dashed — same color per k")
    if len(preserved_nodes) > 0:
        ttl += f" — preserved={preserved_nodes} (alpha={results['alpha_used']})"
    plt.title(ttl)
    plt.grid(True, alpha=0.3)
    plt.legend(ncol=3, frameon=False)
    if topN_to_show is not None:
        plt.xlim(1, topN_to_show)
    plt.tight_layout()
    plt.show()

    plt.figure(figsize=(7.5, 4.6))
    xs = np.array(steps)
    ysC = np.array(results["ranks"][label_clique], dtype=float)
    ysH = np.array(results["ranks"][label_hyper], dtype=float)
    plt.plot(xs, ysH, '-', marker="o", linewidth=2, label=label_hyper)
    plt.plot(xs, ysC, '--', marker="s", linewidth=2, label=label_clique)
    plt.xlabel("Walk step k")
    plt.ylabel("True-edge rank (↓ better)")
    plt.title("True-edge rank over k (non-true negatives only)")
    plt.grid(True, alpha=0.3)
    plt.legend(frameon=False)
    plt.tight_layout()
    plt.show()

    if verbose >= 1:
        summary = []
        for j, k in enumerate(steps):
            summary.append(
                f"k={k}: {label_hyper} rank={results['ranks'][label_hyper][j]}, "
                f"{label_clique} rank={results['ranks'][label_clique][j]}, "
                f"Δrank(H-C)={results['ranks'][label_hyper][j]-results['ranks'][label_clique][j]}"
            )
        print("[Summary ranks] " + " | ".join(summary))

    # ---------------- STAGE: partial-completion ----------------
    if not compute_partials:
        return results
    t2 = time.perf_counter()

    _partial_mode = partial_sample_mode or sample_mode
    _partial_cap = partial_max_candidates if partial_max_candidates is not None else max_candidates

    def gen_negatives_for_size(s: int, target_edge: Tuple, P: Tuple) -> List[Tuple]:
        base = sorted(Vpool_set)
        cap_neg_s = max(0, _partial_cap - 1)

        if len(P) > 0:
            P_eff = P if len(P) <= s else P[:s]
            remain = sorted(set(base).difference(set(P_eff)))
            r = s - len(P_eff)
            total_all_local = math.comb(len(remain), r) if r >= 0 else 0

            def _gen_all_s():
                for comb in itertools.combinations(remain, r):
                    yield tuple(sorted(tuple(P_eff) + tuple(comb)))
        else:
            total_all_local = math.comb(len(base), s)

            def _gen_all_s():
                for comb in itertools.combinations(base, s):
                    yield tuple(sorted(comb))

        negatives_s: List[Tuple] = []
        if _partial_mode == "exhaustive_if_small":
            it_loc = _maybe_bar(_gen_all_s(), total=total_all_local, desc=f"|T|={s}: enumerate", level="partials")
            for cand in it_loc:
                key = _to_key(cand)
                if key in forbidden_keys or cand == target_edge:
                    continue
                negatives_s.append(cand)
                if cap_neg_s and len(negatives_s) >= cap_neg_s:
                    break
            if cap_neg_s and len(negatives_s) > cap_neg_s:
                negatives_s = negatives_s[:cap_neg_s]
        else:
            negset: set = set()
            target_local = min(cap_neg_s, total_all_local) if cap_neg_s else total_all_local
            it_loc = _maybe_bar(range(target_local), total=target_local, desc=f"|T|={s}: sample", level="partials")
            attempts = 0
            max_attempts_local = max(500000, 10 * (target_local if target_local > 0 else 1) + 10000)
            if len(P) > 0:
                P_eff = P if len(P) <= s else P[:s]
                remain = sorted(set(base).difference(set(P_eff)))
            while len(negset) < target_local and attempts < max_attempts_local:
                attempts += 1
                if len(P) > 0:
                    r = s - len(P_eff)
                    sample = tuple(sorted(tuple(P_eff) + tuple(rng.sample(remain, r))))
                else:
                    sample = tuple(sorted(rng.sample(base, s)))
                key = _to_key(sample)
                if key in forbidden_keys or sample == target_edge or sample in negset:
                    continue
                negset.add(sample)
            negatives_s = sorted(negset)

        cands_s = list(negatives_s)
        cands_s.append(target_edge)
        return cands_s

    sizes = list(range(max(m + 1, 2), k_size + 1))
    results["partials_neg"]["sizes"] = sizes
    results["partials_vsEo"]["sizes"] = sizes
    results["partials_scores_neg"]["sizes"] = sizes
    results["partials_scores_vsEo"]["sizes"] = sizes

    size_it = _maybe_bar(sizes, total=len(sizes), desc="partials: sizes", level="sizes")
    for s in size_it:
        missing = [u for u in true_edge if u not in preserved_nodes]
        add_r = s - m
        part_sets = [tuple(sorted(tuple(preserved_nodes) + tuple(comb)))
                     for comb in itertools.combinations(missing, add_r)]

        avg_ranks_neg = {label_clique: np.zeros(len(steps)), label_hyper: np.zeros(len(steps))}
        avg_ranks_eo  = {label_clique: np.zeros(len(steps)), label_hyper: np.zeros(len(steps))}
        avg_scores_neg = {label_clique: np.zeros(len(steps)), label_hyper: np.zeros(len(steps))}
        avg_scores_eo  = {label_clique: np.zeros(len(steps)), label_hyper: np.zeros(len(steps))}
        count_T = 0

        eo_pool_base = list(Eo_by_size.get(s, []))

        part_it = _maybe_bar(part_sets, total=len(part_sets), desc=f"|T|={s}: subsets", level="partials")
        for T in part_it:
            cands_neg_s = gen_negatives_for_size(s, T, preserved_nodes)
            idx_T_neg = len(cands_neg_s) - 1

            rH_neg = _rank_target_over_steps(S_steps_hyper,  cands_neg_s, idx_T_neg, steps)
            rC_neg = _rank_target_over_steps(S_steps_clique, cands_neg_s, idx_T_neg, steps)
            sH_neg = _score_target_over_steps(S_steps_hyper,  cands_neg_s, idx_T_neg, steps)
            sC_neg = _score_target_over_steps(S_steps_clique, cands_neg_s, idx_T_neg, steps)

            avg_ranks_neg[label_hyper] += rH_neg
            avg_ranks_neg[label_clique] += rC_neg
            avg_scores_neg[label_hyper] += sH_neg
            avg_scores_neg[label_clique] += sC_neg

            eo_pool = eo_pool_base
            if T not in eo_pool:
                eo_pool = eo_pool + [T]
            idx_T_eo = eo_pool.index(T)

            rH_eo = _rank_target_over_steps(S_steps_hyper,  eo_pool, idx_T_eo, steps)
            rC_eo = _rank_target_over_steps(S_steps_clique, eo_pool, idx_T_eo, steps)
            sH_eo = _score_target_over_steps(S_steps_hyper,  eo_pool, idx_T_eo, steps)
            sC_eo = _score_target_over_steps(S_steps_clique, eo_pool, idx_T_eo, steps)

            avg_ranks_eo[label_hyper] += rH_eo
            avg_ranks_eo[label_clique] += rC_eo
            avg_scores_eo[label_hyper] += sH_eo
            avg_scores_eo[label_clique] += sC_eo

            count_T += 1

        if count_T > 0:
            for lab in (label_hyper, label_clique):
                avg_ranks_neg[lab]  /= count_T
                avg_ranks_eo[lab]   /= count_T
                avg_scores_neg[lab] /= count_T
                avg_scores_eo[lab]  /= count_T
        else:
            for lab in (label_hyper, label_clique):
                avg_ranks_neg[lab]  = np.full(len(steps), np.nan)
                avg_ranks_eo[lab]   = np.full(len(steps), np.nan)
                avg_scores_neg[lab] = np.full(len(steps), np.nan)
                avg_scores_eo[lab]  = np.full(len(steps), np.nan)

        results["partials_neg"][label_hyper][s]   = avg_ranks_neg[label_hyper].tolist()
        results["partials_neg"][label_clique][s]  = avg_ranks_neg[label_clique].tolist()
        results["partials_vsEo"][label_hyper][s]  = avg_ranks_eo[label_hyper].tolist()
        results["partials_vsEo"][label_clique][s] = avg_ranks_eo[label_clique].tolist()

        results["partials_scores_neg"][label_hyper][s]   = avg_scores_neg[label_hyper].tolist()
        results["partials_scores_neg"][label_clique][s]  = avg_scores_neg[label_clique].tolist()
        results["partials_scores_vsEo"][label_hyper][s]  = avg_scores_eo[label_hyper].tolist()
        results["partials_scores_vsEo"][label_clique][s] = avg_scores_eo[label_clique].tolist()

    results["timings"]["partials_total"] = time.perf_counter() - t2

    # --------- quick rank plots for partials ---------
    # --------- partial ranks: x = completion, each curve = fixed k, both models together ---------

    def _plot_completion_curves_both(pool_key: str, pool_label: str):
        """
        pool_key in {"partials_neg", "partials_vsEo"}.
        Plots Hyperwalk (solid) and Clique (dashed) on the same axes.
        x = completion size |T|, curves = fixed k.
        """
        import numpy as np
        import matplotlib.pyplot as plt
        xs = np.array(sizes)  # completion levels |T|

        # Build matrices: rows=|T|, cols=k
        RH = np.vstack([np.array(results[pool_key][label_hyper][s], dtype=float) for s in sizes])
        RC = np.vstack([np.array(results[pool_key][label_clique][s], dtype=float) for s in sizes])

        colors = plt.rcParams['axes.prop_cycle'].by_key().get('color', [])
        n_colors = max(1, len(colors))

        fig, ax = plt.subplots(figsize=(9.6, 5.8))

        # Plot both models for each k with the same color (style distinguishes model)
        k_handles = []
        for j, k in enumerate(steps):
            c = colors[j % n_colors]
            yH = RH[:, j]
            yC = RC[:, j]

            # Hyperwalk solid
            hH, = ax.plot(xs, yH, '-', linewidth=2.2, marker='o', ms=4.5, color=c)
            # Clique dashed
            hC, = ax.plot(xs, yC, '--', linewidth=2.2, marker='s', ms=4.0, color=c)

            # Keep one handle per k just once (we'll use a color legend for k)
            k_handles.append(hH)  # use hyper handle to represent this k's color

        ax.set_xlabel("Completion size |T| (preserved + added)")
        ax.set_ylabel("Avg. rank (↓ better)")
        ax.set_title(f"{pool_label}: Rank vs Completion — {label_hyper} (solid) vs {label_clique} (dashed)")
        ax.grid(True, alpha=0.3)

        # Legend 1: colors for k
        leg1 = ax.legend(k_handles, [f"k={k}" for k in steps], ncol=3, frameon=False, title="Walk length", loc="upper right")

        # Legend 2: line styles for models
        from matplotlib.lines import Line2D
        style_handles = [
            Line2D([0], [0], color="black", lw=2.2, linestyle='-', marker='o', ms=5, label=label_hyper),
            Line2D([0], [0], color="black", lw=2.2, linestyle='--', marker='s', ms=5, label=label_clique),
        ]
        leg2 = ax.legend(handles=style_handles, frameon=False, loc="lower left", title="Model")
        ax.add_artist(leg1)  # keep both legends

        fig.tight_layout()
        plt.show()

    # 1) Among negatives-only (same plot shows Hyper solid, Clique dashed)
    _plot_completion_curves_both("partials_neg",  "Among negatives-only")

    # 2) Among Eo_all (same plot shows Hyper solid, Clique dashed)
    _plot_completion_curves_both("partials_vsEo", "Among Eo_all (same size)")


    # --------- HEATMAPS (scores) ----------
    def _build_matrix(score_dict_for_label: Dict[int, List[float]], _sizes: List[int]) -> np.ndarray:
        return np.vstack([np.array(score_dict_for_label[s], dtype=float) for s in _sizes])

    def _plot_score_heatmap(title, steps_list, _sizes, score_dict_for_label, label):
        mat = _build_matrix(score_dict_for_label, _sizes)
        if heatmap_norm == "zscore_row":
            mat_plot = _zscore_rows(mat); cbar_label = f"Score z (row-wise) — {method}"
        else:
            mat_plot = mat; cbar_label = f"Score ({method})"
        plt.figure(figsize=(8.8, 5.6))
        im = plt.imshow(mat_plot, aspect='auto', origin='lower', cmap=cmap)
        plt.colorbar(im, label=cbar_label)
        plt.yticks(list(range(len(_sizes))), [str(s) for s in _sizes])
        plt.xticks(list(range(len(steps_list))), [str(k) for k in steps_list])
        plt.ylabel("|T| (completion level)"); plt.xlabel("Walk step k")
        plt.title(f"{title}\n{label}")
        plt.tight_layout(); plt.show()

    if draw_heatmaps:
        show_neg, show_eo = heatmap_pool
        if show_neg:
            _plot_score_heatmap("Partial-completion scores among negatives-only",
                                steps, sizes, results["partials_scores_neg"][label_hyper], label_hyper)
            _plot_score_heatmap("Partial-completion scores among negatives-only",
                                steps, sizes, results["partials_scores_neg"][label_clique], label_clique)
        if show_eo:
            _plot_score_heatmap("Partial-completion scores among Eo_all (same size)",
                                steps, sizes, results["partials_scores_vsEo"][label_hyper], label_hyper)
            _plot_score_heatmap("Partial-completion scores among Eo_all (same size)",
                                steps, sizes, results["partials_scores_vsEo"][label_clique], label_clique)

    if verbose >= 1:
        total = sum(results["timings"].values())
        print(f"[Timings] build_negatives_full={results['timings'].get('build_negatives_full',0):.2f}s | "
              f"score_full={results['timings'].get('score_full',0):.2f}s | "
              f"partials_total={results['timings'].get('partials_total',0):.2f}s | total~{total:.2f}s")

    return results



def compare_true_vs_nontrue_candidates(
    em: Iterable[Any],                     # a single true hyperedge
    Em_all: Iterable[Iterable[Any]],       # collection of true edges (e.g., Em)
    Eo_all: Iterable[Iterable[Any]],       # collection of observed/true edges (e.g., Eo)
    S_steps_clique: Sequence[Any],
    S_steps_hyper: Sequence[Any],
    Vpool: Sequence[Any],
    node_map: Mapping[Any, int],
    *,
    alpha: float = 0.0,                    # proportion of preserved nodes from `em` (0..1)
    label_clique: str = "Clique",
    label_hyper: str = "Hyperwalk",
    method: str = "js_generalized",
    preserved: Optional[Iterable[Any]] = None,   # explicit preserved subset; overrides alpha
    max_candidates: int = 4000,                  # total scored = negatives + 1 true
    sample_mode: str = "exhaustive_if_small",    # {"random","exhaustive_if_small"}
    seed: int = 123,
    topN_to_show: Optional[int] = 300,           # None -> show all
    annotate_true: bool = True,
    k_list: Optional[Sequence[int]] = None,      # 1-based; None -> all

    # --- monitoring knobs ---
    progress: bool = True,                       # show tqdm progress bars if available
    verbose: int = 1,                            # 0=silent, 1=summary, 2=detailed
    log_every: int = 25000,                      # sampling mode: print every N attempts if tqdm not available
) -> Dict[str, Any]:
    """
    Build candidates that are NOT true hyperedges (exclude Em_all ∪ Eo_all),
    then compare Clique vs Hyperwalk on the SAME candidate set, with the single true edge `em`
    appended for rank/score visualization.

    Preserved subset:
      - If `preserved` is None, pick m = round(alpha * |em|) nodes from `em` (seeded).
        m is capped at |em|-1 so at least one position can vary.

    Monitoring:
      - tqdm progress bar for exhaustive enumeration (over combinations) or random sampling (towards cap_neg).
      - Prints summary stats (attempts, filtered, accepted).
      - Returns a `monitor` dict with detailed counts.
    """
    rng = random.Random(seed)

    # -- lightweight tqdm wrapper
    if progress:
        try:
            from tqdm.auto import tqdm as _tqdm
        except Exception:
            def _tqdm(iterable=None, **kwargs):
                return iterable if iterable is not None else None
    else:
        def _tqdm(iterable=None, **kwargs):
            return iterable if iterable is not None else None

    # ----- helpers -----
    def _to_tuple_sorted(edge) -> Tuple:
        if isinstance(edge, (set, frozenset)):
            return tuple(sorted(edge))
        if isinstance(edge, (list, tuple, np.ndarray)):
            return tuple(sorted(edge))
        return tuple(sorted(list(edge)))

    def _to_key(edge) -> frozenset:
        # canonical, order-invariant membership key
        if isinstance(edge, frozenset):
            return edge
        if isinstance(edge, (set, list, tuple, np.ndarray)):
            return frozenset(edge)
        return frozenset(list(edge))

    def _extract_scores(scored_obj, method_name: str) -> np.ndarray:
        if isinstance(scored_obj, dict) and method_name in scored_obj:
            return np.asarray(scored_obj[method_name]).reshape(-1)
        if isinstance(scored_obj, (tuple, list)) and len(scored_obj) >= 1:
            arr0 = np.asarray(scored_obj[0])
            if arr0.ndim == 1:
                return arr0
        arr = np.asarray(scored_obj)
        if arr.ndim == 1:
            return arr
        raise TypeError("Unrecognized return shape from compute_hyperedge_scores.")

    # ----- normalize inputs -----
    true_edge = _to_tuple_sorted(em)
    k_size = len(true_edge)
    if k_size < 2:
        raise ValueError("True hyperedge must have size >= 2.")

    Vpool_set = set(Vpool)
    if any(u not in Vpool_set or u not in node_map for u in true_edge):
        raise ValueError("Some nodes of `em` are not in Vpool or node_map.")

    # Decide preserved subset
    if preserved is None:
        a = max(0.0, min(1.0, float(alpha)))
        m = int(round(a * k_size))
        if m >= k_size:
            m = k_size - 1
        preserved_nodes = tuple(sorted(rng.sample(list(true_edge), m))) if m > 0 else tuple()
    else:
        preserved_nodes = tuple(sorted(preserved))

    # forbid all known true edges
    forbidden_keys = set()
    for coll in (Em_all, Eo_all):
        if coll is None:
            continue
        for e in coll:
            try:
                forbidden_keys.add(_to_key(e))
            except Exception:
                continue
    true_key = _to_key(true_edge)

    # ----- candidate generation (negatives only) with monitoring -----
    base_pool = sorted(Vpool_set)
    monitor = {
        "mode": sample_mode,
        "preserved": preserved_nodes,
        "alpha_used": (None if preserved is not None else alpha),
        "k_size": k_size,
        "total_all_combinations": 0,
        "target_negatives": max(0, max_candidates - 1),
        "attempts": 0,
        "accepted_negatives": 0,
        "filtered_forbidden": 0,
        "filtered_true": 0,
        "duplicates_rejected": 0,
    }

    if len(preserved_nodes) > 0:
        remain_pool = sorted(Vpool_set.difference(set(preserved_nodes)))
        r = k_size - len(preserved_nodes)
        if r <= 0:
            if len(preserved_nodes) == k_size:
                preserved_nodes = tuple(sorted(true_edge[:-1]))
                remain_pool = sorted(Vpool_set.difference(set(preserved_nodes)))
                r = 1
            else:
                raise ValueError("Invalid preserved size; must be < |em|.")
        total_all = math.comb(len(remain_pool), r)
        monitor["total_all_combinations"] = total_all

        def _gen_all():
            for comb in itertools.combinations(remain_pool, r):
                yield tuple(sorted(tuple(preserved_nodes) + tuple(comb)))
    else:
        total_all = math.comb(len(base_pool), k_size)
        monitor["total_all_combinations"] = total_all

        def _gen_all():
            for comb in itertools.combinations(base_pool, k_size):
                yield tuple(sorted(comb))

    if verbose >= 1:
        print(f"[Gen] |E|={k_size}, alpha={monitor['alpha_used']}, preserved={preserved_nodes}, "
              f"mode='{sample_mode}', total combos={monitor['total_all_combinations']:,}, "
              f"target negatives={monitor['target_negatives']:,}")

    # Filter out any candidate that is a known true edge (Em/Eo)
    # Note: we will add the true edge `em` at the end explicitly.
    cap_neg = monitor["target_negatives"]

    if sample_mode == "exhaustive_if_small":
        negatives = []
        iter_gen = _gen_all()
        pb = _tqdm(iter_gen, total=total_all, desc="Enumerating combos", leave=False)
        for cand in pb:
            key = _to_key(cand)
            if key == true_key:
                monitor["filtered_true"] += 1
                continue
            if key in forbidden_keys:
                monitor["filtered_forbidden"] += 1
                continue
            negatives.append(cand)
            if cap_neg and len(negatives) >= cap_neg:
                # we can stop early once we hit the target in exhaustive mode
                break
        if cap_neg and len(negatives) > cap_neg:
            negatives = negatives[:cap_neg]
    else:
        negatives_set = set()
        # We don't know attempts needed; aim for cap_neg
        target = min(cap_neg, total_all) if cap_neg else total_all
        pb = _tqdm(range(target), total=target, desc="Sampling negatives", leave=False)
        attempts = 0
        filtered_forbidden = 0
        filtered_true = 0
        duplicates_rejected = 0

        # We will loop until we accept `target` negatives or reach a high attempt cap
        max_attempts = max(500000, 10 * (target if target > 0 else 1) + 10000)
        while len(negatives_set) < target and attempts < max_attempts:
            attempts += 1
            if len(preserved_nodes) > 0:
                r = k_size - len(preserved_nodes)
                sample = tuple(sorted(tuple(preserved_nodes) + tuple(rng.sample(remain_pool, r))))
            else:
                sample = tuple(sorted(rng.sample(base_pool, k_size)))
            key = _to_key(sample)
            if key == true_key:
                filtered_true += 1
                continue
            if key in forbidden_keys:
                filtered_forbidden += 1
                continue
            if sample in negatives_set:
                duplicates_rejected += 1
                continue
            negatives_set.add(sample)
            if pb is not None:
                pb.update(1)
            elif verbose >= 2 and (attempts % log_every == 0):
                print(f"[Gen] attempts={attempts:,} accepted={len(negatives_set):,} "
                      f"(forbidden={filtered_forbidden:,}, true={filtered_true:,}, dup={duplicates_rejected:,})")

        negatives = sorted(negatives_set)
        monitor.update({
            "attempts": attempts,
            "accepted_negatives": len(negatives_set),
            "filtered_forbidden": filtered_forbidden,
            "filtered_true": filtered_true,
            "duplicates_rejected": duplicates_rejected,
        })

    if sample_mode == "exhaustive_if_small":
        monitor.update({
            "attempts": None,  # not relevant
            "accepted_negatives": len(negatives),
        })

    # Final candidate list = negatives + [true_edge]
    candidates = list(negatives)
    candidates.append(true_edge)
    true_idx = len(candidates) - 1  # last position (by construction)

    if verbose >= 1:
        print(f"[Gen] Negatives={len(negatives):,} | Total candidates (incl. true)={len(candidates):,} "
              f"| filtered_forbidden={monitor['filtered_forbidden']:,} filtered_true={monitor['filtered_true']:,}")

    # ----- steps to consider -----
    K = min(len(S_steps_clique), len(S_steps_hyper))
    steps = list(range(1, K + 1)) if k_list is None else [k for k in k_list if 1 <= k <= K]
    if not steps:
        raise ValueError("k_list has no valid steps within both tensors' range.")

    # ----- compute ranks & curves -----
    results = {
        "true_edge": true_edge,
        "preserved": preserved_nodes,
        "alpha_used": (None if preserved is not None else alpha),
        "candidates": candidates,
        "candidate_count": len(candidates),
        "negatives_count": len(negatives),
        "steps": steps,
        "ranks": {label_clique: [], label_hyper: []},
        "true_scores": {label_clique: [], label_hyper: []},
        "sorted_curves": {label_clique: {}, label_hyper: {}},  # per k: (x, y_topN)
        "monitor": monitor,
    }

    def _score_and_rank(S_steps, label):
        for k in steps:
            S_curr = S_steps[k - 1]
            scored = compute_hyperedge_scores(candidates, S_curr, node_map, methods=[method])
            scores = _extract_scores(scored, method)
            order = np.argsort(-scores)
            sorted_scores = scores[order]

            rank_true = int(np.where(order == true_idx)[0][0]) + 1
            score_true = float(scores[true_idx])

            M = len(candidates)
            mplot = min(M, topN_to_show) if topN_to_show is not None else M
            x = np.arange(1, mplot + 1)
            y = sorted_scores[:mplot]

            results["ranks"][label].append(rank_true)
            results["true_scores"][label].append(score_true)
            results["sorted_curves"][label][k] = (x, y)

    _score_and_rank(S_steps_clique, label_clique)
    _score_and_rank(S_steps_hyper, label_hyper)

    # ----- PLOT 1: same color per k; Hyper solid, Clique dashed -----
    plt.figure(figsize=(9.5, 5.6))
    color_cycle = plt.rcParams['axes.prop_cycle'].by_key().get('color', [])
    n_colors = max(1, len(color_cycle))

    for idx, k in enumerate(steps):
        color_k = color_cycle[idx % n_colors]

        # Hyperwalk (solid)
        xH, yH = results["sorted_curves"][label_hyper][k]
        plt.plot(xH, yH, '-', linewidth=1.8, color=color_k, label=f"{label_hyper} k={k}")
        rH = results["ranks"][label_hyper][idx]
        sH = results["true_scores"][label_hyper][idx]
        if annotate_true and rH <= len(xH):
            plt.scatter([rH], [sH], s=70, facecolors='none',
                        edgecolors=color_k, linewidths=2, zorder=5)

        # Clique (dashed)
        xC, yC = results["sorted_curves"][label_clique][k]
        plt.plot(xC, yC, '--', linewidth=1.8, color=color_k, label=f"{label_clique} k={k}")
        rC = results["ranks"][label_clique][idx]
        sC = results["true_scores"][label_clique][idx]
        if annotate_true and rC <= len(xC):
            plt.scatter([rC], [sC], s=70, facecolors='none',
                        edgecolors=color_k, linewidths=2, zorder=5)

    plt.xlabel("Rank among candidates (1 = best)")
    plt.ylabel(f"Score ({method})")
    title1 = (f"True vs Non-true candidates (|E|={k_size}, negatives={len(negatives):,}, total={len(candidates):,})\n"
              f"{label_hyper} solid vs {label_clique} dashed — same color per k")
    if len(preserved_nodes) > 0:
        title1 += f" — preserved={preserved_nodes} (alpha={results['alpha_used']})"
    plt.title(title1)
    plt.grid(True, alpha=0.3)
    plt.legend(ncol=3, frameon=False)
    if topN_to_show is not None:
        plt.xlim(1, topN_to_show)
    plt.tight_layout()
    plt.show()

    # ----- PLOT 2: k vs true-edge rank summary -----
    plt.figure(figsize=(7.5, 4.6))
    xs = np.array(steps)
    ysC = np.array(results["ranks"][label_clique], dtype=float)
    ysH = np.array(results["ranks"][label_hyper], dtype=float)

    plt.plot(xs, ysH, '-', marker="o", linewidth=2, label=label_hyper)
    plt.plot(xs, ysC, '--', marker="s", linewidth=2, label=label_clique)

    plt.xlabel("Walk step k")
    plt.ylabel("True-edge rank (lower is better)")
    plt.title("True-edge rank over k (non-true negatives only)")
    plt.grid(True, alpha=0.3)
    plt.legend(frameon=False)
    plt.tight_layout()
    plt.show()

    # console summary
    if verbose >= 1:
        summary = []
        for j, k in enumerate(steps):
            summary.append(
                f"k={k}: {label_hyper} rank={results['ranks'][label_hyper][j]}, "
                f"{label_clique} rank={results['ranks'][label_clique][j]}, "
                f"Δrank(Hyper-Clique)={results['ranks'][label_hyper][j]-results['ranks'][label_clique][j]}"
            )
        print("[Summary ranks] " + " | ".join(summary))

    return results

import itertools, math, random
from typing import Sequence, Mapping, Any, Iterable, Optional, Tuple, List, Dict
import numpy as np
import itertools, math, random
from typing import Sequence, Mapping, Any, Iterable, Optional, Tuple, List, Dict
import numpy as np

import itertools, math, random
from typing import Sequence, Mapping, Any, Iterable, Optional, Tuple, List, Dict
import numpy as np

import itertools, math, random
from typing import Sequence, Mapping, Any, Iterable, Optional, Tuple, List, Dict
import numpy as np
import itertools, math, random
from typing import Sequence, Mapping, Any, Iterable, Optional, Tuple, List, Dict
import numpy as np



def ratios_over_trials_all_combinations(
    em: Iterable[Any],                     # true hyperedge
    S_steps_clique: Sequence[Any],
    S_steps_hyper: Sequence[Any],
    Vpool: Sequence[Any],
    node_map: Mapping[Any, int],
    *,
    alpha: float = 0.0,                    # proportion preserved from em (0..1)
    preserved: Optional[Iterable[Any]] = None,
    method: str = "js_generalized",
    n_trials: int = 10,
    select_k: "int|str" = "last",          # int (1..K) or "last"
    seed: int = 123,
    # --- greedy/beam knobs ---
    beam_width: int = 1,        # 1 = pure greedy; >1 = beam
    L_pool: Optional[int] = None,   # prefilter Vpool to top-L by marginal wrt preserved (per method)
    fill_L: Optional[int] = None,   # when completing a partial set, consider only top fill_L nodes
    one_swap_rounds: int = 1,       # local improvement rounds with 1-swap
    swap_L: int = 60,               # consider at most swap_L replacement nodes per swap
    # --- backward-compat sink (ignored) ---
    **kwargs,                       # swallows Eo_all or any unused kwargs
) -> Dict[str, List[float]]:
    """
    Greedy/beam version (no exhaustive enumeration).
    Returns:
      {"ratios_hyper": [...], "ratios_clique": [...]}  (one ratio per trial)

    Notes:
      - Any 'Eo_all' passed in kwargs is ignored (candidates are unrestricted).
      - Requires `compute_hyperedge_scores(cands, S_k, node_map, methods=[method])`.
    """
    # ---------------- small helpers ----------------
    def _scores(scores_obj, method_name: str) -> np.ndarray:
        if isinstance(scores_obj, dict):
            return np.asarray(scores_obj[method_name]).ravel()
        return np.asarray(scores_obj).ravel()

    def _topL_by_marginal(S_k: np.ndarray, preserved_set: set, Vpool_list: List[Any], L: int) -> List[Any]:
        """Return up to L nodes from Vpool with largest marginal mass wrt preserved_set."""
        idxP = [node_map[u] for u in preserved_set] if preserved_set else []
        Sk = np.asarray(S_k, dtype=float)
        if idxP:
            marg = Sk[idxP, :].sum(axis=0)
        else:
            marg = Sk.sum(axis=0)
        idxV = [node_map[u] for u in Vpool_list]
        marg_sub = np.asarray(marg)[idxV]
        order = np.argsort(-marg_sub)[: min(L, len(idxV))]
        chosen_idx = [idxV[j] for j in order]
        inv = {v: k for k, v in node_map.items()}
        return [inv[i] for i in chosen_idx]

    def _complete_with_top_marginal(S_k: np.ndarray, base_set: set, pool: List[Any], need: int) -> List[Any]:
        """Fill 'need' slots using top-marginal nodes wrt current base_set (considering fill_L cap)."""
        if need <= 0:
            return []
        idx_base = [node_map[u] for u in base_set] if base_set else []
        Sk = np.asarray(S_k, dtype=float)
        if idx_base:
            marg = Sk[idx_base, :].sum(axis=0)
        else:
            marg = Sk.sum(axis=0)
        pool_clean = [u for u in pool if u not in base_set]
        scored = [(u, float(marg[node_map[u]])) for u in pool_clean]
        scored.sort(key=lambda x: -x[1])
        if fill_L is not None:
            scored = scored[:fill_L]
        return [u for u, _ in scored[:need]]

    def _score_batch(S_k: np.ndarray, cands: List[Tuple[Any, ...]]) -> np.ndarray:
        Sc = compute_hyperedge_scores(cands, S_k, node_map, methods=[method])
        return _scores(Sc, method)

    def _greedy_beam_guess(
        S_k: np.ndarray,
        Vpool_list: List[Any],
        *,
        k_size: int,
        preserved_set: set,
    ) -> Tuple[Any, ...]:
        """Fast builder: beam/greedy grow to size k_size, then optional 1-swap improvement."""
        # optional prefilter
        if L_pool is not None and L_pool < len(Vpool_list):
            V_eff = list({* _topL_by_marginal(S_k, preserved_set, Vpool_list, L_pool), *preserved_set})
        else:
            V_eff = list(Vpool_list)

        target = k_size
        assert target >= len(preserved_set) + 1, "Need at least one free slot beyond preserved."
        beam_sets: List[set] = [set(preserved_set)]

        # grow until full
        while True:
            if all(len(s) >= target for s in beam_sets):
                break

            proposals: List[Tuple[Any, ...]] = []

            for partial in beam_sets:
                need = target - len(partial)
                if need <= 0:
                    proposals.append(tuple(sorted(partial)))
                    continue
                add_pool = [u for u in V_eff if u not in partial]
                for u in add_pool:
                    base = set(partial); base.add(u)
                    rem_need = target - len(base)
                    if rem_need > 0:
                        completion_pool = [v for v in V_eff if v not in base]
                        fillers = _complete_with_top_marginal(S_k, base, completion_pool, rem_need)
                        cand = tuple(sorted(base | set(fillers)))
                    else:
                        cand = tuple(sorted(base))
                    if len(cand) == target:
                        proposals.append(cand)

            if not proposals:
                # fallback (pool too small)
                for partial in beam_sets:
                    base = set(partial)
                    completion_pool = [v for v in V_eff if v not in base]
                    need = target - len(base)
                    fillers = completion_pool[:need]
                    proposals.append(tuple(sorted(base | set(fillers))))

            scores = _score_batch(S_k, proposals)
            order = np.argsort(-scores)
            new_beam: List[set] = []
            seen = set()
            for j in order:
                fs = frozenset(proposals[j])
                if fs in seen:
                    continue
                seen.add(fs)
                new_beam.append(set(proposals[j]))
                if len(new_beam) >= max(1, beam_width):
                    break
            beam_sets = new_beam

            if all(len(s) == target for s in beam_sets):
                break

        # pick best from beam
        final_cands = [tuple(sorted(s)) for s in beam_sets]
        final_scores = _score_batch(S_k, final_cands)
        jbest = int(np.argmax(final_scores))
        best_set = set(final_cands[jbest])
        best_score = float(final_scores[jbest])

        # 1-swap local improvement
        if one_swap_rounds > 0:
            movable = [u for u in best_set if u not in preserved_set]
            pool_set = set(V_eff)
            for _ in range(one_swap_rounds):
                improved = False
                rem_pool = list(pool_set - best_set)
                if not rem_pool:
                    break
                # prioritize replacements by marginal wrt current best
                idx_best = [node_map[u] for u in best_set]
                Sk = np.asarray(S_k, dtype=float)
                marg = Sk[idx_best, :].sum(axis=0) if idx_best else Sk.sum(axis=0)
                rem_scored = [(v, float(marg[node_map[v]])) for v in rem_pool]
                rem_scored.sort(key=lambda x: -x[1])
                repl = [v for v, _ in rem_scored[: min(swap_L, len(rem_scored))]]

                for u in movable:
                    base_wo = set(best_set); base_wo.remove(u)
                    props = [tuple(sorted(base_wo | {v})) for v in repl]
                    sc = _score_batch(S_k, props)
                    jj = int(np.argmax(sc))
                    if float(sc[jj]) > best_score + 1e-12:
                        best_set = set(props[jj])
                        best_score = float(sc[jj])
                        movable = [x for x in best_set if x not in preserved_set]
                        improved = True
                        break
                if not improved:
                    break

        return tuple(sorted(best_set))

    # ---------------- normalize inputs ----------------
    true_edge = tuple(sorted(em))
    k_size = len(true_edge)
    if k_size < 2:
        raise ValueError("True hyperedge must have size >= 2.")

    Vpool_set = set(Vpool)
    if not set(true_edge).issubset(Vpool_set):
        raise ValueError("All nodes of `em` must be in Vpool.")

    Kmax = min(len(S_steps_clique), len(S_steps_hyper))
    if isinstance(select_k, str):
        if select_k != "last":
            raise ValueError("select_k must be an int or 'last'.")
        k_sel = Kmax
    else:
        k_sel = int(select_k)
        if not (1 <= k_sel <= Kmax):
            raise ValueError(f"select_k={k_sel} out of range 1..{Kmax}")

    S_k_h = S_steps_hyper[k_sel - 1]
    S_k_c = S_steps_clique[k_sel - 1]

    ratios_hyper, ratios_clique = [], []
    rng = random.Random(seed)

    for t in range(n_trials):
        rng_local = random.Random(seed + 991 * t)

        # choose preserved nodes
        if preserved is None:
            m = int(round(max(0.0, min(1.0, float(alpha))) * k_size))
            if m >= k_size:
                m = k_size - 1  # keep at least 1 free slot
            pnodes = tuple(sorted(rng_local.sample(list(true_edge), m))) if m > 0 else tuple()
        else:
            pnodes = tuple(sorted(preserved))

        Pset = set(pnodes)
        # ---- Hyperwalk greedy/beam ----
        best_h = _greedy_beam_guess(S_k_h, list(Vpool_set), k_size=k_size, preserved_set=Pset)
        # ---- Clique greedy/beam  ----
        best_c = _greedy_beam_guess(S_k_c, list(Vpool_set), k_size=k_size, preserved_set=Pset)

        # ratios vs. true edge (only count missing wrt preserved)
        true_set = set(true_edge)
        missing_true = true_set - Pset
        if not missing_true:
            rh = rc = 1.0
        else:
            guessed_missing_h = set(best_h) - Pset
            guessed_missing_c = set(best_c) - Pset
            rh = len(guessed_missing_h & missing_true) / len(missing_true)
            rc = len(guessed_missing_c & missing_true) / len(missing_true)

        ratios_hyper.append(float(rh))
        ratios_clique.append(float(rc))

    return {"ratios_hyper": ratios_hyper, "ratios_clique": ratios_clique}

import random
import numpy as np
from typing import Iterable, Sequence, Mapping, Any, Optional, Dict, List
from typing import Optional, Union
def multiK_greedy_ratios_dual(
    em: Iterable[Any],
    S_steps_clique: Sequence[Any],
    S_steps_hyper: Sequence[Any],
    Vpool: Sequence[Any],
    node_map: Mapping[Any, int],
    *,
    n_trials: int = 8,
    alpha: float = 0.5,
    seed: int = 123,
    normalize: str = "minmax",       # {"minmax","rank"}
    method: str = "js_generalized",
    lam: float = 0.5,                # 0=maximin, 1=consistency (mean-std)
    gamma: float = 2,                # PENALTY on |u_1 - u_K|
    n_passes: int = 100,             # refinement passes
    pivot_strategy: str = "cycle",   # {"cycle","first"}
    early_stop: bool = True,
    patience: int = 1,
    eps: float = 1e-12,
) -> Dict[str, List[float]]:
    """
    Multi-K greedy (PAIRWISE) + refinement with explicit 1↔K gap penalty:
        obj_j = (1-lam)*min_k u_{k,j} + lam*(mean_k u_{k,j} - std_k u_{k,j}) - gamma*|u_{1,j}-u_{K,j}|.
    - Greedy adds 2 nodes at a time (best pair), with a final single-node pick if needed.
    - Refinement locks a pivot PAIR and rebuilds the rest greedily by pairs.
    Returns: {"ratios_hyper":[...], "ratios_clique":[...]}  (one ratio per trial).
    """
    import numpy as np, random

    lam = float(max(0.0, min(1.0, lam)))
    gamma = float(max(0.0, gamma))

    # ---------- helpers ----------
    def _extract_scores(scored_obj, method_name: str) -> np.ndarray:
        if isinstance(scored_obj, dict) and method_name in scored_obj:
            return np.asarray(scored_obj[method_name]).reshape(-1)
        if isinstance(scored_obj, (tuple, list)) and len(scored_obj) >= 1:
            arr0 = np.asarray(scored_obj[0])
            if arr0.ndim == 1:
                return arr0
        arr = np.asarray(scored_obj)
        if arr.ndim == 1:
            return arr
        raise TypeError("Unrecognized shape from compute_hyperedge_scores.")

    def _rank_util(x_desc: np.ndarray) -> np.ndarray:
        # 1=best .. 0=worst
        order = np.argsort(-x_desc)
        ranks = np.empty_like(order)
        ranks[order] = np.arange(1, x_desc.size + 1)
        if x_desc.size == 1:
            return np.array([1.0])
        return 1.0 - (ranks - 1) / (x_desc.size - 1)

    def _normalize_vec(v: np.ndarray) -> np.ndarray:
        if normalize == "rank":
            return _rank_util(v)
        mn, mx = float(np.min(v)), float(np.max(v))
        if mx > mn:
            return (v - mn) / (mx - mn)
        return np.zeros_like(v)

    def _objective_from_U(U: np.ndarray) -> np.ndarray:
        """
        U: (K, M) utilities in [0,1] for M candidates.
        Uses gap on utilities: gap_1K = |u1 - uK|.
        """
        u_min  = U.min(axis=0)
        u_mean = U.mean(axis=0)
        u_std  = U.std(axis=0, ddof=0)
        gap_1K = np.abs(U[0, :] - U[-1, :])  # penalize disagreement between first & last
        return (1.0 - lam) * u_min + lam * (u_mean - u_std) - gamma * gap_1K

    def _available(V_pool, preserved, chosen):
        used = set(preserved) | set(chosen)
        return [j for j in V_pool if j not in used]

    def _pick_next_node(preserved, chosen, V_pool, S_steps_seq, K_eff: int) -> Any:
        J = _available(V_pool, preserved, chosen)
        if not J:
            return None
        cand_edges = [list(preserved) + list(chosen) + [j] for j in J]
        per_k_utils = []
        for k in range(K_eff):
            v = _extract_scores(
                compute_hyperedge_scores(cand_edges, S_steps_seq[k], node_map, methods=[method]),
                method
            )
            per_k_utils.append(_normalize_vec(v))
        U = np.vstack(per_k_utils)
        obj = _objective_from_U(U)
        return J[int(np.argmax(obj))]

    def _pick_next_pair(preserved, chosen, V_pool, S_steps_seq, K_eff: int) -> Optional[tuple]:
        """
        Choose the best PAIR (j1, j2) to add next (unordered, j1<j2 in index order).
        """
        J = _available(V_pool, preserved, chosen)
        m = len(J)
        if m < 2:
            return None
        # build all unordered pairs
        cand_pairs = []
        cand_edges = []
        for a in range(m - 1):
            ja = J[a]
            for b in range(a + 1, m):
                jb = J[b]
                cand_pairs.append((ja, jb))
                cand_edges.append(list(preserved) + list(chosen) + [ja, jb])

        per_k_utils = []
        for k in range(K_eff):
            v = _extract_scores(
                compute_hyperedge_scores(cand_edges, S_steps_seq[k], node_map, methods=[method]),
                method
            )
            per_k_utils.append(_normalize_vec(v))
        U = np.vstack(per_k_utils)  # (K, #pairs)
        obj = _objective_from_U(U)
        return cand_pairs[int(np.argmax(obj))]

    def _complete_greedy_pairs(preserved_nodes, V_pool, S_steps_seq, K_eff: int, num_missing: int) -> List[Any]:
        chosen: List[Any] = []
        need = num_missing
        # add by PAIRS
        while need >= 2:
            pair = _pick_next_pair(preserved_nodes, chosen, V_pool, S_steps_seq, K_eff)
            if pair is None:
                break
            chosen.extend(list(pair))
            need -= 2
        # if odd leftover, add one node
        if need == 1:
            j = _pick_next_node(preserved_nodes, chosen, V_pool, S_steps_seq, K_eff)
            if j is not None:
                chosen.append(j)
        return chosen

    def _pairwise_completed_obj(edge_a, edge_b, S_steps_seq, K_eff: int) -> (float, float):
        """
        Compare two completed edges fairly: build utilities by normalizing across the PAIR,
        then compute the same objective on each; return (obj_a, obj_b).
        """
        cand = [list(edge_a), list(edge_b)]
        per_k_utils = []
        for k in range(K_eff):
            v = _extract_scores(
                compute_hyperedge_scores(cand, S_steps_seq[k], node_map, methods=[method]),
                method
            )
            per_k_utils.append(_normalize_vec(v))
        U = np.vstack(per_k_utils)  # (K, 2)
        obj = _objective_from_U(U)
        return float(obj[0]), float(obj[1])

    def _refine(preserved_nodes, guess_nodes, V_pool, S_steps_seq, K_eff: int, num_missing: int) -> List[Any]:
        """
        Pairwise refinement: lock a pivot PAIR (or single if needed), rebuild the rest
        greedily by pairs. Stops early after 'patience' non-improving passes.
        """
        if not guess_nodes:
            return guess_nodes

        best_guess = list(guess_nodes)
        best_completed = tuple(list(preserved_nodes) + best_guess)
        best_obj = _pairwise_completed_obj(best_completed, best_completed, S_steps_seq, K_eff)[0]

        def _pairs_from_guess(g):
            # consecutive, non-overlapping pairs
            ps = []
            i = 0
            while i + 1 < len(g):
                ps.append((g[i], g[i+1]))
                i += 2
            leftover = g[-1] if (len(g) % 2 == 1) else None
            return ps, leftover

        no_improve = 0
        for p in range(1, n_passes + 1):
            pairs, leftover = _pairs_from_guess(best_guess)

            # choose pivot
            if pairs:
                pivot_pair = pairs[(p - 1) % len(pairs)] if pivot_strategy == "cycle" else pairs[0]
                must_keep = list(pivot_pair)
            elif leftover is not None:
                must_keep = [leftover]
            else:
                must_keep = []

            # rebuild greedily by PAIRS with pivot locked
            need = max(0, num_missing - len(must_keep))
            new_guess = list(must_keep)

            # add pairs first
            while need >= 2:
                pair = _pick_next_pair(preserved_nodes, new_guess, Vpool, S_steps_seq, K_eff)
                if pair is None:
                    break
                new_guess.extend(list(pair))
                need -= 2

            # odd leftover
            if need == 1:
                j = _pick_next_node(preserved_nodes, new_guess, Vpool, S_steps_seq, K_eff)
                if j is not None:
                    new_guess.append(j)

            new_completed = tuple(list(preserved_nodes) + new_guess)
            old_obj, new_obj = _pairwise_completed_obj(best_completed, new_completed, S_steps_seq, K_eff)

            if new_obj > old_obj:
                best_guess = new_guess
                best_completed = new_completed
                best_obj = new_obj
                no_improve = 0
            else:
                no_improve += 1

            if early_stop and no_improve >= patience:
                break

        return best_guess

    def _ratio_for_model(S_steps_seq, K_eff: int, preserved_nodes, num_missing: int) -> float:
        guess = _complete_greedy_pairs(preserved_nodes, Vpool, S_steps_seq, K_eff, num_missing)
        guess = _refine(preserved_nodes, guess, Vpool, S_steps_seq, K_eff, num_missing)

        P = set(preserved_nodes)
        true_set = set(true_edge)
        missing_true = true_set - P
        if not missing_true:
            return 1.0
        guessed_missing = set(guess) - P
        correct = len(guessed_missing & missing_true)
        return correct / float(len(missing_true))

    # ---------- normalize inputs ----------
    rng = random.Random(seed)
    true_edge = tuple(em)
    k_size = len(true_edge)
    if k_size < 2:
        raise ValueError("True hyperedge must have size >= 2.")

    V_pool = list(dict.fromkeys(Vpool))  # stable unique
    K = min(len(S_steps_clique), len(S_steps_hyper))
    if K < 1:
        raise ValueError("S_steps_* must have at least one step.")

    # ---------- trials ----------
    ratios_hyper, ratios_clique = [], []
    for _ in range(n_trials):
        # preserved via alpha (ensure at least one to guess)
        m_preserve = max(1, int(round(alpha * k_size)))
        if m_preserve >= k_size:
            m_preserve = k_size - 1
        preserved_nodes = tuple(sorted(rng.sample(list(true_edge), m_preserve))) if m_preserve > 0 else tuple()
        num_missing = k_size - len(preserved_nodes)

        ratios_hyper.append(_ratio_for_model(S_steps_hyper,  K, preserved_nodes, num_missing))
        ratios_clique.append(_ratio_for_model(S_steps_clique, K, preserved_nodes, num_missing))

    return {"ratios_hyper": ratios_hyper, "ratios_clique": ratios_clique}


import matplotlib.pyplot as plt

import math
from collections import defaultdict
from typing import List, Dict, Tuple, Iterable, Optional
import numpy as np

# ---------------------------
# 1) Collect ratios per trial
# ---------------------------

def add_em_ratios_records(
    records: List[Dict],
    em: Iterable,
    ratios: Dict[str, List[float]],
    *,
    alpha: Optional[float] = None,
    em_id: Optional[str] = None,
    K:int = None,
):
    """
    Append per-trial ratio records for this em into 'records'.

    records: list of dicts to be appended to.
    em: the true hyperedge (to infer size).
    ratios: {"ratios_hyper": [...], "ratios_clique": [...]}
    alpha/em_id: optional metadata to keep.
    """
    size = len(em)
    for r in ratios.get("ratios_hyper", []):
        records.append({
            "method": "Hyperwalk",
            "size": size,
            "ratio": float(r),
            "alpha": alpha,
            "em_id": em_id,
            "K": K,
        })
    for r in ratios.get("ratios_clique", []):
        records.append({
            "method": "Clique",
            "size": size,
            "ratio": float(r),
            "alpha": alpha,
            "em_id": em_id,
            "K": K,
        })


# --------------------------------------------------
# 2) Summaries: mean & CI by size-bin (and overall)
# --------------------------------------------------

def _bin_label(lo: int, hi: Optional[int]) -> str:
    return f"{lo}+" if hi is None else (f"{lo}-{hi}" if lo != hi else f"{lo}")

def summarize_by_size_bins(
    records: List[Dict],
    *,
    bins: Optional[List[Tuple[int, Optional[int]]]] = None,
    confidence: float = 0.95,
) -> List[Dict]:
    """
    Compute mean, std, SE, margin-of-error, and CI by (method, size_bin).

    bins: list of (lo, hi) with hi inclusive; use None for open-ended top bin.
          If None, uses single-size bins from the data.
    Returns a list of dicts sorted by method then bin lower bound.
    """
    if not records:
        return []

    sizes = sorted({int(r["size"]) for r in records})
    if bins is None:
        bins = [(s, s) for s in sizes]  # one bin per exact size

    # choose z for the CI (normal approx; good for n >= ~30)
    z_map = {0.90: 1.645, 0.95: 1.96, 0.975: 2.24, 0.99: 2.576}
    z = z_map.get(confidence, 1.96)

    def assign_bin(s: int) -> Tuple[str, int]:
        for lo, hi in bins:
            if hi is None:
                if s >= lo:
                    return _bin_label(lo, hi), lo
            elif lo <= s <= hi:
                return _bin_label(lo, hi), lo
        return "other", 10**9  # catch-all at end

    groups = defaultdict(list)
    for r in records:
        label, lo = assign_bin(int(r["size"]))
        groups[(r["method"], label, lo)].append(float(r["ratio"]))

    out = []
    for (method, label, lo), vals in groups.items():
        arr = np.asarray(vals, float)
        n = arr.size
        mean = float(arr.mean()) if n else float("nan")
        std = float(arr.std(ddof=1)) if n > 1 else 0.0
        se = std / math.sqrt(n) if n > 1 else 0.0
        moe = z * se
        ci_low, ci_high = mean - moe, mean + moe
        out.append({
            "method": method,
            "size_bin": label,
            "bin_lo": lo,
            "n": n,
            "mean": mean,
            "std": std,
            "se": se,
            "moe": moe,
            "ci": (ci_low, ci_high),
            "confidence_level": confidence,
        })

    out.sort(key=lambda d: (d["method"], d["bin_lo"]))
    return out


def summarize_overall(
    records: List[Dict],
    *,
    confidence: float = 0.95,
) -> List[Dict]:
    """
    Overall mean & CI per method (ignoring size bins).
    """
    if not records:
        return []

    z_map = {0.90: 1.645, 0.95: 1.96, 0.975: 2.24, 0.99: 2.576}
    z = z_map.get(confidence, 1.96)

    groups = defaultdict(list)
    for r in records:
        groups[r["method"]].append(float(r["ratio"]))

    out = []
    for method, vals in groups.items():
        arr = np.asarray(vals, float)
        n = arr.size
        mean = float(arr.mean()) if n else float("nan")
        std = float(arr.std(ddof=1)) if n > 1 else 0.0
        se = std / math.sqrt(n) if n > 1 else 0.0
        moe = z * se
        out.append({
            "method": method,
            "n": n,
            "mean": mean,
            "std": std,
            "se": se,
            "moe": moe,
            "ci": (mean - moe, mean + moe),
            "confidence_level": confidence,
        })
    return out


def plot_bin_means_with_ci(summary: List[Dict], *, title: str = "Mean ratio by size-bin"):
    # organize by method
    by_method = defaultdict(list)
    for row in summary:
        by_method[row["method"]].append(row)
    plt.figure(figsize=(8.2, 4.8))

    for method, rows in by_method.items():
        rows = sorted(rows, key=lambda r: r["bin_lo"])
        xs = [r["size_bin"] for r in rows]
        idx = np.arange(len(xs))
        means = np.array([r["mean"] for r in rows], float)
        lows  = np.array([r["ci"][0] for r in rows], float)
        highs = np.array([r["ci"][1] for r in rows], float)

        plt.plot(idx, means, linewidth=3, marker="o", label=method)
        plt.fill_between(idx, lows, highs, alpha=0.2)

    plt.xticks(np.arange(len(xs)), xs, rotation=0)
    plt.ylabel("Mean ratio (correct / possible)")
    plt.title(title)
    plt.grid(True, alpha=0.3)
    plt.legend(frameon=False)
    plt.tight_layout()
    plt.show()


def plot_scores_evolution_from_records(
    records_per_K: dict,
    *,
    by_size: bool = False,
    size_bins=None,       # e.g. [(2,2,"2"), (3,6,"3–6"), (7,10,"7–10"), (11,999,"11+")]
    ci_level: float = 0.95,
    ylim=(0,1),
    title: str = "Recovery ratio vs walk length K",
):
    """
    Plot evolution of mean recovery ratios (with 95% CI) across K for each method.
    Input format expected:
        records_per_K[K] = [
            {"method": "Hyperwalk"/"Clique", "size": int, "ratio": float, "alpha": ..., "em_id": ..., "K": K},
            ...
        ]

    Args:
      by_size: if True, split each method by size-bins in the legend.
      size_bins: list of (lo, hi, label) used only if by_size=True. Inclusive ranges.
                 If None and by_size=True, a default set will be used.
      ci_level: currently supports {0.90, 0.95, 0.99}; default 0.95.
      ylim: y-axis limits.
    """
    # ---- choose z for CI ----
    z_map = {0.90: 1.645, 0.95: 1.96, 0.99: 2.576}
    z = z_map.get(round(ci_level, 2), 1.96)

    # ---- default bins if requested ----
    if by_size and not size_bins:
        size_bins = [(2,2,"2"), (3,6,"3–6"), (7,10,"7–10"), (11,10**9,"11+")]

    def _bin_label(sz: int):
        if not by_size:
            return "All sizes"
        for lo, hi, lab in size_bins:
            if lo <= sz <= hi:
                return lab
        return None  # skip if out of range

    # ---- gather per (method, bin) lists per K ----
    bucket = defaultdict(lambda: defaultdict(list))  # bucket[(method,bin)][K] -> [ratios...]
    for K, recs in records_per_K.items():
        for r in recs:
            method = r["method"]
            ratio  = float(r["ratio"])
            sz     = int(r["size"])
            lab    = _bin_label(sz)
            if lab is None:
                continue
            bucket[(method, lab)][K].append(ratio)

    # ---- compute summaries ----
    summaries = {}
    for key, perK in bucket.items():
        Ks_sorted = sorted(perK.keys())
        means, lows, highs = [], [], []
        Ns = []
        for K in Ks_sorted:
            arr = np.asarray(perK[K], dtype=float)
            N = arr.size
            m = float(arr.mean()) if N else np.nan
            s = float(arr.std(ddof=1)) if N > 1 else 0.0
            moe = z * s / np.sqrt(N) if N > 1 else np.nan
            means.append(m)
            lows.append(m - moe if N > 1 else np.nan)
            highs.append(m + moe if N > 1 else np.nan)
            Ns.append(N)
        summaries[key] = {"K": Ks_sorted, "mean": means, "low": lows, "high": highs, "n": Ns}

    # ---- plotting ----
    fig, ax = plt.subplots(figsize=(7.6, 4.6))
    # stable ordering: methods then bins
    order = sorted(summaries.keys(), key=lambda x: (x[0], x[1]))
    for (method, lab) in order:
        S = summaries[(method, lab)]
        Ks, mean, low, high = S["K"], S["mean"], S["low"], S["high"]
        label = f"{method}" if not by_size else f"{method} • {lab}"
        ax.plot(Ks, mean, linewidth=3, label=label)
        # only fill if we have CI numbers
        if np.isfinite(np.nanmean(low)) and np.isfinite(np.nanmean(high)):
            ax.fill_between(Ks, low, high, alpha=0.2)

    ax.set_xlabel("Walk length K")
    ax.set_ylabel("Mean recovery ratio")
    if ylim is not None:
        ax.set_ylim(*ylim)
    ax.set_title(title)
    ax.legend(frameon=False, ncols=1 if by_size else 2)
    ax.grid(True, alpha=0.15)
    fig.tight_layout()
    return fig, ax


def guess_neighbors_refine_all_trials_multiK(
    Em,                        # single true hyperedge (iterable of nodes)
    S_steps,                   # sequence length K of step matrices/tensors
    Vpool,
    node_map,
    trial,
    K=None,                    # optional; if None -> len(S_steps)
    alpha=0.5,
    seed=42,
    n_passes=5,
    pivot_strategy="cycle",    # "cycle" or "first"
    early_stop=True,
    patience=1,
    report_trace=True,
    dedupe_by="set",           # "set" or "ordered"

    # ---- multi-objective knobs ----
    aggregate_mode="maximin",  # {"maximin","rank_sum","lexi"}
    normalize="minmax",        # {"minmax","rank"}  (per-k normalization across candidates)
):
    """
    Multi-objective greedy+refine:
      - At each selection step, evaluate ALL remaining nodes against ALL k=1..K,
        batch-score the candidate edge for each k, normalize per-k, then choose the node
        that maximizes a compromise across k (default: MAXIMIN).
      - Refinement rebuilds the guess with the same multi-k greedy given a pivot.
    """
    import random, numpy as np

    rng = random.Random(seed)
    Em_list = list(Em)
    V_pool  = sorted(set(Vpool))
    if K is None:
        K = len(S_steps)
    K = max(1, min(K, len(S_steps)))

    m = len(Em_list)
    if m == 0:
        return [], 0
    num_preserve = max(1, int(alpha * m))
    num_missing  = m - num_preserve
    if num_missing <= 0:
        raise ValueError("alpha is too high; no nodes left to guess.")

    # ---------- helpers ----------
    def _extract_scores(scored_obj, method_name="js_generalized"):
        # supports dict with key or tuple/list
        if isinstance(scored_obj, dict) and method_name in scored_obj:
            return np.asarray(scored_obj[method_name]).reshape(-1)
        if isinstance(scored_obj, (tuple, list)) and len(scored_obj) >= 1:
            arr0 = np.asarray(scored_obj[0])
            if arr0.ndim == 1:
                return arr0
        arr = np.asarray(scored_obj)
        if arr.ndim == 1:
            return arr
        raise TypeError("Unrecognized return shape from compute_hyperedge_scores.")

    def _rank_util(x_desc: np.ndarray) -> np.ndarray:
        # 1=best ... 0=worst (scale-free)
        order = np.argsort(-x_desc)
        ranks = np.empty_like(order)
        ranks[order] = np.arange(1, x_desc.size + 1)
        if x_desc.size == 1:
            return np.array([1.0])
        return 1.0 - (ranks - 1) / (x_desc.size - 1)

    def _normalize_per_k(vec: np.ndarray, mode: str) -> np.ndarray:
        if mode == "rank":
            return _rank_util(vec)
        # minmax
        mn, mx = float(np.min(vec)), float(np.max(vec))
        if mx > mn:
            return (vec - mn) / (mx - mn)
        return np.zeros_like(vec)

    def _aggregate_over_k(per_k_list, mode: str):
        """
        per_k_list: list of arrays (len=K), each shape (M,) for M candidates.
        Returns agg of shape (M,)
        """
        S = np.vstack(per_k_list)  # (K, M)
        if mode == "maximin":
            return np.min(S, axis=0)
        if mode == "rank_sum":
            return np.sum(S, axis=0)
        if mode == "lexi":
            # lexicographic on (k=1..K) utilities, descending
            # numpy trick: sort columns by rows; here we just produce a structured view
            # but simplest: sort indices manually and pick the best; for argmax we can
            # compare tuples
            return np.array([tuple(S[:,j]) for j in range(S.shape[1])], dtype=object)
        raise ValueError("aggregate_mode must be 'maximin', 'rank_sum', or 'lexi'.")

    def _argmax_multi_k(cand_edges, S_steps, normalize_mode, agg_mode):
        """
        cand_edges: list of candidate edges (as lists)
        Returns index of chosen candidate.
        """
        # score all candidates for each k (batch)
        per_k_utils = []
        for k in range(K):
            scored = compute_hyperedge_scores(cand_edges, S_steps[k], node_map, methods=['js_generalized'])
            v = _extract_scores(scored, "js_generalized")
            u = _normalize_per_k(v, normalize_mode)
            per_k_utils.append(u)

        if agg_mode == "lexi":
            # choose argmax by lexicographic order on utilities (k=1..K)
            tuples = _aggregate_over_k(per_k_utils, "lexi")
            # Python's max with tuple comparison
            best_idx = max(range(len(cand_edges)), key=lambda j: tuples[j])
            return best_idx

        agg = _aggregate_over_k(per_k_utils, agg_mode)  # (M,)
        return int(np.argmax(agg))

    def greedy_fill_multiK(preserved, must_keep, need, S_steps, V_pool, node_map):
        chosen = list(must_keep)
        used = set(preserved) | set(must_keep)
        for _ in range(need):
            # build batch of candidate edges by appending each unused node
            J = [j for j in V_pool if j not in used]
            if not J:
                break
            cand_edges = [list(preserved) + chosen + [j] for j in J]
            best_pos = _argmax_multi_k(cand_edges, S_steps, normalize, aggregate_mode)
            best_j = J[best_pos]
            chosen.append(best_j)
            used.add(best_j)
        return chosen

    def score_edge_multiK(nodes_tuple, S_steps):
        # aggregate the single-edge scores across k with the same rule
        per_k = []
        for k in range(K):
            s = compute_hyperedge_scores([list(nodes_tuple)], S_steps[k], node_map, methods=['js_generalized'])
            v = _extract_scores(s, "js_generalized")
            per_k.append(_normalize_per_k(v, normalize))
        if aggregate_mode == "lexi":
            tup = tuple(u[0] for u in per_k)
            return tup  # comparable
        agg = _aggregate_over_k(per_k, "maximin" if aggregate_mode=="lexi" else aggregate_mode)
        return float(agg[0]) if np.ndim(agg) else float(agg)

    # ---------- main loop ----------
    trials_out = []
    seen = set()
    num_duplicates_skipped = 0

    for trial_idx in range(trial):
        preserved_list = rng.sample(Em_list, num_preserve)
        target_missing = [x for x in Em_list if x not in preserved_list]

        guessed = greedy_fill_multiK(
            preserved=preserved_list,
            must_keep=[],
            need=num_missing,
            S_steps=S_steps,
            V_pool=V_pool,
            node_map=node_map,
        )
        completed = tuple(list(preserved_list) + guessed)
        best_score = score_edge_multiK(completed, S_steps)

        trace = []
        if report_trace:
            trace.append({'pass': 0, 'pivot': None, 'completed': completed, 'score': best_score})

        # refinement passes (same multi-k greedy with a pivot locked in)
        no_improve = 0
        if pivot_strategy not in ("cycle", "first"):
            raise ValueError("pivot_strategy must be 'cycle' or 'first'.")

        for p in range(1, n_passes + 1):
            if not guessed:
                break
            pivot = guessed[(p - 1) % len(guessed)] if pivot_strategy == "cycle" else guessed[0]
            must_keep = [pivot]
            need = max(0, num_missing -  len(must_keep))

            new_guessed = greedy_fill_multiK(
                preserved=preserved_list,
                must_keep=must_keep,
                need=need,
                S_steps=S_steps,
                V_pool=V_pool,
                node_map=node_map,
            )
            new_completed = tuple(list(preserved_list) + new_guessed)
            new_score = score_edge_multiK(new_completed, S_steps)

            improved = (new_score > best_score) if not isinstance(best_score, tuple) else (new_score > best_score)
            if improved:
                guessed = list(new_guessed)
                completed = new_completed
                best_score = new_score
                no_improve = 0
            else:
                no_improve += 1

            if report_trace:
                trace.append({
                    'pass': p, 'pivot': pivot, 'completed': new_completed,
                    'score': new_score, 'accepted': bool(improved)
                })

            if early_stop and no_improve >= patience:
                break

        correct = tuple(g for g in guessed if g in target_missing)
        correct_count = len(correct)
        denom = len(target_missing)
        correct_ratio = (correct_count / denom) if denom > 0 else 1.0

        if dedupe_by == "set":
            key = (frozenset(preserved_list), frozenset(guessed))
        elif dedupe_by == "ordered":
            key = (tuple(preserved_list), tuple(guessed))
        else:
            raise ValueError("dedupe_by must be 'set' or 'ordered'.")

        if key in seen:
            num_duplicates_skipped += 1
            continue
        seen.add(key)

        trials_out.append({
            'trial_number': trial_idx,
            'preserved': tuple(preserved_list),
            'guessed':   list(guessed),
            'completed': completed,
            'score':     best_score,  # multi-k aggregate (float or tuple for 'lexi')
            'target_missing': tuple(target_missing),
            'correct':   correct,
            'correct_count': int(correct_count),
            'correct_ratio': float(correct_ratio),
            **({'trace': trace} if report_trace else {})
        })

    return trials_out, num_duplicates_skipped

def summarize_greedy_models(
    clique_guesses: dict,
    hyper_guesses: dict,
) -> dict:
    """
    Summarize performance of greedy guessing for TWO models:
        - Clique      (EDVW_clique_guesses)
        - Hyperwalk   (EDVW_hypergraph_guesses)

    Inputs
    ------
    clique_guesses : dict
        {edge_key -> list of trial dicts}, as returned by guess_neighbors_refine_all_trials
    hyper_guesses : dict
        {edge_key -> list of trial dicts}, same format

    Returns
    -------
    summary : dict
        {
          "overall": {
              "Clique":    {...},
              "Hyperwalk": {...},
          },
          "by_size": {
              size_k: {
                  "Clique":    {...},
                  "Hyperwalk": {...},
              },
              ...
          }
        }

    Each metrics dict has:
        - n_edges       : number of distinct hyperedges contributing
        - n_trials      : total number of trials
        - hit_rate      : fraction of trials with at least 1 correct node
        - mean_precision: avg over trials of (correct / guessed)
        - mean_recall   : avg over trials of (correct / target_missing)
        - mean_F1       : avg over trials of F1
    """

    import numpy as np

    def _flatten_guesses(guesses_dict):
        """Turn {edge_key -> [trials]} into a flat list with edge_size info."""
        flat = []
        for edge_key, trials in guesses_dict.items():
            for t in trials:
                # robust access
                guessed = list(t.get("guessed", []))
                target_missing = list(t.get("target_missing", []))

                n_target = len(target_missing)
                n_pred   = len(guessed)
                # use 'correct' if present, else recompute
                if "correct" in t:
                    n_correct = len(t["correct"])
                else:
                    n_correct = len(set(guessed) & set(target_missing))

                if n_pred > 0:
                    precision = n_correct / float(n_pred)
                else:
                    precision = 0.0

                if n_target > 0:
                    recall = n_correct / float(n_target)
                else:
                    # if nothing to recover, treat as 0 contribution
                    recall = 0.0

                if precision + recall > 0:
                    f1 = 2.0 * precision * recall / (precision + recall)
                else:
                    f1 = 0.0

                hit = 1.0 if n_correct > 0 else 0.0

                edge_size = len(t.get("completed", [])) or (n_target + len(t.get("preserved", [])))

                flat.append({
                    "edge_key": edge_key,
                    "edge_size": edge_size,
                    "n_target": n_target,
                    "n_pred": n_pred,
                    "n_correct": n_correct,
                    "precision": precision,
                    "recall": recall,
                    "f1": f1,
                    "hit": hit,
                })
        return flat

    def _aggregate(flat_trials):
        """Compute overall + per-size metrics from flat trial records."""
        if not flat_trials:
            return {
                "overall": {
                    "n_edges": 0,
                    "n_trials": 0,
                    "hit_rate": 0.0,
                    "mean_precision": 0.0,
                    "mean_recall": 0.0,
                    "mean_F1": 0.0,
                },
                "by_size": {},
            }

        # ---- overall ----
        n_trials = len(flat_trials)
        n_edges = len(set(t["edge_key"] for t in flat_trials))

        hits = np.array([t["hit"] for t in flat_trials], dtype=float)
        prec = np.array([t["precision"] for t in flat_trials], dtype=float)
        rec  = np.array([t["recall"] for t in flat_trials], dtype=float)
        f1   = np.array([t["f1"] for t in flat_trials], dtype=float)

        overall = {
            "n_edges": int(n_edges),
            "n_trials": int(n_trials),
            "hit_rate": float(hits.mean()),
            "mean_precision": float(prec.mean()),
            "mean_recall": float(rec.mean()),
            "mean_F1": float(f1.mean()),
        }

        # ---- by size ----
        by_size = {}
        sizes = sorted(set(t["edge_size"] for t in flat_trials))
        for s in sizes:
            subset = [t for t in flat_trials if t["edge_size"] == s]
            hits_s = np.array([t["hit"] for t in subset], dtype=float)
            prec_s = np.array([t["precision"] for t in subset], dtype=float)
            rec_s  = np.array([t["recall"] for t in subset], dtype=float)
            f1_s   = np.array([t["f1"] for t in subset], dtype=float)

            by_size[s] = {
                "n_edges": int(len(set(t["edge_key"] for t in subset))),
                "n_trials": int(len(subset)),
                "hit_rate": float(hits_s.mean()),
                "mean_precision": float(prec_s.mean()),
                "mean_recall": float(rec_s.mean()),
                "mean_F1": float(f1_s.mean()),
            }

        return {"overall": overall, "by_size": by_size}

    # ---- flatten and aggregate for both models ----
    flat_clique = _flatten_guesses(clique_guesses)
    flat_hyper  = _flatten_guesses(hyper_guesses)

    agg_clique = _aggregate(flat_clique)
    agg_hyper  = _aggregate(flat_hyper)

    summary = {
        "overall": {
            "Clique":    agg_clique["overall"],
            "Hyperwalk": agg_hyper["overall"],
        },
        "by_size": {},
    }

    # union of all sizes observed in either model
    all_sizes = set(agg_clique["by_size"].keys()) | set(agg_hyper["by_size"].keys())
    for s in sorted(all_sizes):
        summary["by_size"][s] = {
            "Clique":    agg_clique["by_size"].get(s, {
                "n_edges": 0,
                "n_trials": 0,
                "hit_rate": 0.0,
                "mean_precision": 0.0,
                "mean_recall": 0.0,
                "mean_F1": 0.0,
            }),
            "Hyperwalk": agg_hyper["by_size"].get(s, {
                "n_edges": 0,
                "n_trials": 0,
                "hit_rate": 0.0,
                "mean_precision": 0.0,
                "mean_recall": 0.0,
                "mean_F1": 0.0,
            }),
        }

    # ---- small pretty print ----
    print("\n=== Greedy top-1 summary (Clique vs Hyperwalk) ===")
    for model_name, agg in summary["overall"].items():
        print(
            f"{model_name:9s} | "
            f"n_edges={agg['n_edges']:4d}, n_trials={agg['n_trials']:5d}, "
            f"hit_rate={agg['hit_rate']:.3f}, "
            f"prec={agg['mean_precision']:.3f}, "
            f"recall={agg['mean_recall']:.3f}, "
            f"F1={agg['mean_F1']:.3f}"
        )
    print("=== By hyperedge size ===")
    for s in sorted(summary["by_size"].keys()):
        row = summary["by_size"][s]
        c = row["Clique"]
        h = row["Hyperwalk"]
        print(
            f"size={s:2d} | "
            f"Clique:    HR={c['hit_rate']:.3f}, P={c['mean_precision']:.3f}, R={c['mean_recall']:.3f}, F1={c['mean_F1']:.3f} "
            f"| Hyperwalk: HR={h['hit_rate']:.3f}, P={h['mean_precision']:.3f}, R={h['mean_recall']:.3f}, F1={h['mean_F1']:.3f}"
        )
    print("===============================================\n")

    return summary

def ranking_gap_based_guessing_constraint(
    em: Iterable[Any],
    Em_all: Iterable[Iterable[Any]],
    Eo_all: Iterable[Iterable[Any]],
    S_steps_clique: Sequence[Any],
    S_steps_hyper: Sequence[Any],
    Vpool: Sequence[Any],
    node_map: Mapping[Any, int],
    *,
    alpha: float = 0.0,
    label_clique: str = "Clique",
    label_hyper: str = "Hyperwalk",
    method: str = "js_generalized",
    preserved: Optional[Iterable[Any]] = None,
    max_candidates: int = 4000,
    sample_mode: str = "exhaustive_if_small",   # {"random","exhaustive_if_small"}
    seed: int = 123,
    topN_to_show: Optional[int] = 300,
    annotate_true: bool = True,                 # kept for API compat, not used
    k_list: Optional[Sequence[int]] = None,

    # visibility & monitoring
    progress: bool = True,
    progress_levels: Tuple[str, ...] = ("stages","sizes","partials","scoring"),
    verbose: int = 1,
    log_every: int = 25000,

    # partials / plots / heatmaps (kept for API symmetry, ignored here)
    compute_partials: bool = True,
    partial_sample_mode: Optional[str] = None,
    partial_max_candidates: Optional[int] = None,
    draw_plots: bool = True,
    draw_heatmaps: bool = True,
    heatmap_pool: Tuple[bool, bool] = (True, True),
    heatmap_norm: str = "raw",
    cmap: str = "viridis",
) -> Tuple[List[Dict[str, Any]], int]:
    """
    Simplified, plot-free version.

    Builds a pool of **fake candidates + the true hyperedge**, scores them
    over multi-step walks for both models (Clique & Hyperwalk), and uses
    a gap-based objective:

        gap(U) = mean_k | rank_k(U) - mean_rank(U) |
        J(U)   = - gap(U)

    Then for each model we:
      - rank candidates by J(U) (smaller gap = better),
      - select Top-N candidates,
      - build a trial dict in the same spirit as `greedy_based_guessing`:
            'model', 'preserved', 'guessed', 'completed',
            'target_missing', 'correct', 'correct_ratio',
            'topN_candidates', 'topN_completed', 'topN_J', ...

    The ranking is **only among fake candidates plus the true edge**.
    Eo_all is used only to forbid sampling real edges as negatives.
    """
    import random
    import itertools
    import math
    import time
    import numpy as np

    rng = random.Random(seed)

    # ---------------- tqdm wrappers ----------------
    def _get_tqdm():
        if progress:
            try:
                from tqdm.auto import tqdm as _tqdm
                return _tqdm
            except Exception:
                pass
        def _noop(iterable=None, **kwargs):
            return iterable if iterable is not None else None
        return _noop

    tqdm = _get_tqdm()

    def _maybe_bar(iterable, total=None, desc="", level=None, **kw):
        if (not progress) or (level and level not in progress_levels):
            return iterable
        return tqdm(iterable, total=total, desc=desc, leave=False, **kw)

    # ---------------- helpers ----------------
    def _to_tuple_sorted(edge) -> Tuple:
        if isinstance(edge, (set, frozenset)):
            return tuple(sorted(edge))
        if isinstance(edge, (list, tuple, np.ndarray)):
            return tuple(sorted(edge))
        return tuple(sorted(list(edge)))

    def _to_key(edge) -> frozenset:
        if isinstance(edge, frozenset):
            return edge
        if isinstance(edge, (set, list, tuple, np.ndarray)):
            return frozenset(edge)
        return frozenset(list(edge))

    def _extract_scores(scored_obj, method_name: str) -> np.ndarray:
        """
        Extract a 1D score array for the given method from
        compute_hyperedge_scores(...) output.
        """
        if isinstance(scored_obj, dict) and method_name in scored_obj:
            return np.asarray(scored_obj[method_name]).reshape(-1)
        if isinstance(scored_obj, (tuple, list)) and len(scored_obj) >= 1:
            arr0 = np.asarray(scored_obj[0])
            if arr0.ndim == 1:
                return arr0
        arr = np.asarray(scored_obj)
        if arr.ndim == 1:
            return arr
        raise TypeError("Unrecognized return shape from compute_hyperedge_scores.")

    # ---------------- normalize inputs ----------------
    true_edge = _to_tuple_sorted(em)
    k_size = len(true_edge)
    if k_size < 2:
        raise ValueError("True hyperedge must have size >= 2.")

    Vpool_set = set(Vpool)
    if any(u not in Vpool_set or u not in node_map for u in true_edge):
        raise ValueError("Some nodes of `em` are not in Vpool or node_map.")

    # preserved nodes (partial-observation setting)
    if preserved is None:
        a = max(0.0, min(1.0, float(alpha)))
        m = int(round(a * k_size))
        if m >= k_size:
            m = k_size - 1
        preserved_nodes = tuple(sorted(rng.sample(list(true_edge), m))) if m > 0 else tuple()
    else:
        preserved_nodes = tuple(sorted(preserved))
    m = len(preserved_nodes)

    # Build forbidden set (all known real edges Em_all + Eo_all)
    forbidden_keys = set()
    for coll in (Em_all, Eo_all):
        if coll is None:
            continue
        for e in coll:
            try:
                forbidden_keys.add(_to_key(e))
            except Exception:
                continue
    true_key = _to_key(true_edge)

    # steps K
    K_clique = len(S_steps_clique)
    K_hyper  = len(S_steps_hyper)
    K = min(K_clique, K_hyper)
    if K == 0:
        raise ValueError("Empty S_steps_* given.")

    if k_list is None:
        steps = list(range(1, K + 1))
    else:
        steps = [k for k in k_list if 1 <= k <= K]
    if not steps:
        raise ValueError("k_list has no valid steps within both tensors' range.")

    timings: Dict[str, float] = {}
    t0 = time.perf_counter()

    # ---------------- STAGE: build negatives (full size) ----------------
    base_pool = sorted(Vpool_set)
    monitor = {
        "mode": sample_mode,
        "preserved": preserved_nodes,
        "alpha_used": (None if preserved is not None else alpha),
        "k_size": k_size,
        "total_all_combinations": 0,
        "target_negatives": max(0, max_candidates - 1),  # -1 because we add true_edge
        "attempts": 0,
        "accepted_negatives": 0,
        "filtered_forbidden": 0,
        "filtered_true": 0,
        "duplicates_rejected": 0,
    }

    # combinatorial generator
    if len(preserved_nodes) > 0:
        remain_pool = sorted(Vpool_set.difference(set(preserved_nodes)))
        r = k_size - len(preserved_nodes)
        if r <= 0:
            # ensure we can still generate at least one missing node
            if len(preserved_nodes) == k_size:
                preserved_nodes = tuple(sorted(true_edge[:-1]))
                remain_pool = sorted(Vpool_set.difference(set(preserved_nodes)))
                r = 1
            else:
                raise ValueError("Invalid preserved size; must be < |em|.")
        total_all = math.comb(len(remain_pool), r)
        monitor["total_all_combinations"] = total_all

        def _gen_all_full():
            for comb in itertools.combinations(remain_pool, r):
                yield tuple(sorted(tuple(preserved_nodes) + tuple(comb)))
    else:
        total_all = math.comb(len(base_pool), k_size)
        monitor["total_all_combinations"] = total_all

        def _gen_all_full():
            for comb in itertools.combinations(base_pool, k_size):
                yield tuple(sorted(comb))

    if verbose >= 1:
        print(
            f"[Gen] |E|={k_size}, alpha={monitor['alpha_used']}, preserved={preserved_nodes}, "
            f"mode='{sample_mode}', total combos={monitor['total_all_combinations']:,}, "
            f"target negatives={monitor['target_negatives']:,}"
        )

    cap_neg = monitor["target_negatives"]

    # generate negatives
    stage_it = _maybe_bar([0], desc="build negatives (full size)", level="stages")
    for _ in stage_it:
        if sample_mode == "exhaustive_if_small":
            negatives: List[Tuple] = []
            it = _maybe_bar(
                _gen_all_full(),
                total=monitor["total_all_combinations"],
                desc="enumerate combos",
                level="stages",
            )
            for cand in it:
                key = _to_key(cand)
                if key == true_key:
                    monitor["filtered_true"] += 1
                    continue
                if key in forbidden_keys:
                    monitor["filtered_forbidden"] += 1
                    continue
                negatives.append(cand)
                if cap_neg and len(negatives) >= cap_neg:
                    break
            if cap_neg and len(negatives) > cap_neg:
                negatives = negatives[:cap_neg]
            monitor.update({"attempts": None, "accepted_negatives": len(negatives)})
        else:
            negatives_set: set = set()
            target = (
                min(cap_neg, monitor["total_all_combinations"])
                if cap_neg
                else monitor["total_all_combinations"]
            )
            it = _maybe_bar(
                range(target),
                total=target,
                desc="sample negatives",
                level="stages",
            )
            attempts = 0
            filtered_forbidden = 0
            filtered_true = 0
            duplicates_rejected = 0
            max_attempts = max(500000, 10 * (target if target > 0 else 1) + 10000)
            while len(negatives_set) < target and attempts < max_attempts:
                attempts += 1
                if len(preserved_nodes) > 0:
                    r = k_size - len(preserved_nodes)
                    sample = tuple(
                        sorted(
                            tuple(preserved_nodes)
                            + tuple(rng.sample(remain_pool, r))
                        )
                    )
                else:
                    sample = tuple(sorted(rng.sample(base_pool, k_size)))
                key = _to_key(sample)
                if key == true_key:
                    filtered_true += 1
                    continue
                if key in forbidden_keys:
                    filtered_forbidden += 1
                    continue
                if sample in negatives_set:
                    duplicates_rejected += 1
                    continue
                negatives_set.add(sample)
                if (
                    it is None
                    and verbose >= 2
                    and (attempts % log_every == 0)
                ):
                    print(
                        f"[Gen] attempts={attempts:,} accepted={len(negatives_set):,} "
                        f"(forbidden={filtered_forbidden:,}, true={filtered_true:,}, "
                        f"dup={duplicates_rejected:,})"
                    )
            negatives = sorted(negatives_set)
            monitor.update(
                {
                    "attempts": attempts,
                    "accepted_negatives": len(negatives_set),
                    "filtered_forbidden": filtered_forbidden,
                    "filtered_true": filtered_true,
                    "duplicates_rejected": duplicates_rejected,
                }
            )

    timings["build_negatives_full"] = time.perf_counter() - t0

    # candidate list = all negatives + the true edge
    candidates = list(negatives)
    candidates.append(true_edge)
    true_idx = len(candidates) - 1

    # ---------------- STAGE: score full-size for both models ----------------
    t1 = time.perf_counter()

    results: Dict[str, Any] = {
        "true_edge": true_edge,
        "preserved": preserved_nodes,
        "alpha_used": (None if preserved is not None else alpha),
        "candidates": candidates,
        "candidate_count": len(candidates),
        "negatives_count": len(negatives),
        "steps": steps,
        "ranks": {label_clique: [], label_hyper: []},
        "true_scores": {label_clique: [], label_hyper: []},
        "monitor": monitor,
        "timings": timings,
        "rank_matrix": {label_clique: None, label_hyper: None},
    }

    def _score_and_rank_full(S_steps, label):
        M = len(candidates)
        S_len = len(steps)
        rank_mat = np.zeros((M, S_len), dtype=float)

        it = _maybe_bar(
            steps,
            total=len(steps),
            desc=f"{label}: full-size scoring",
            level="stages",
        )
        for j, k in enumerate(it):
            S_curr = S_steps[k - 1]
            scored = compute_hyperedge_scores(
                candidates, S_curr, node_map, methods=[method]
            )
            scores = _extract_scores(scored, method)
            order = np.argsort(-scores)

            # ranks_k[u] = rank of candidate u at step k
            ranks_k = np.empty(M, dtype=float)
            ranks_k[order] = np.arange(1, M + 1)
            rank_mat[:, j] = ranks_k

            rank_true = int(ranks_k[true_idx])
            score_true = float(scores[true_idx])

            results["ranks"][label].append(rank_true)
            results["true_scores"][label].append(score_true)

        results["rank_matrix"][label] = rank_mat

    _score_and_rank_full(S_steps_clique, label_clique)
    _score_and_rank_full(S_steps_hyper, label_hyper)
    timings["score_full"] = time.perf_counter() - t1

    # =====================================================================
    # Top-N guessed hyperedges for BOTH models, based on J(U) = -gap
    # =====================================================================
    rank_mat_hyper = results["rank_matrix"][label_hyper]
    rank_mat_clique = results["rank_matrix"][label_clique]
    if rank_mat_hyper is None or rank_mat_clique is None:
        raise RuntimeError("Rank matrices missing — something went wrong upstream.")

    M = rank_mat_hyper.shape[0]
    cand_indices = [i for i in range(M) if i != true_idx]

    # how many guesses? reuse topN_to_show as a knob (default 10 if None)
    default_topN = 10
    eff_topN = topN_to_show if topN_to_show is not None else default_topN
    eff_topN = max(1, int(eff_topN))
    eff_topN = min(eff_topN, len(cand_indices))

    preserved_set = set(preserved_nodes)
    target_missing = [u for u in true_edge if u not in preserved_set]
    true_missing_set = set(target_missing)

    def _build_trial_for_model(label: str, rank_mat: np.ndarray) -> Dict[str, Any]:
        """
        Build a single trial dict for one model:
          - ranks candidates by J(U) = -gap(U),
          - selects Top-N candidates,
          - computes node-level correctness for top-1,
          - returns a record in the spirit of greedy_based_guessing.
        """
        # gap and J for this model
        mean_ranks = rank_mat.mean(axis=1)                         # (M,)
        gap_vals = np.mean(np.abs(rank_mat - mean_ranks[:, None]), axis=1)  # (M,)
        J_vals = -gap_vals                                         # higher is better

        # order candidates by increasing gap (or decreasing J)
        cand_idx_sorted = sorted(cand_indices, key=lambda i: gap_vals[i])
        top_indices = cand_idx_sorted[:eff_topN]

        topN_candidates = []
        topN_completed = []
        topN_J = []

        for idx in top_indices:
            edge = candidates[idx]
            edge_set = set(edge)
            guessed_nodes = list(edge_set.difference(preserved_set))
            J_u = float(J_vals[idx])

            topN_candidates.append(
                {
                    "guessed": guessed_nodes,
                    "completed": tuple(edge),
                    "J": J_u,
                    "F_w": 0.0,   # kept for API symmetry
                    "G_w": float(gap_vals[idx]),
                }
            )
            topN_completed.append(tuple(edge))
            topN_J.append(J_u)

        # top-1 for summary fields
        best_idx = top_indices[0]
        best_edge = candidates[best_idx]
        best_edge_set = set(best_edge)
        best_guessed = list(best_edge_set.difference(preserved_set))
        best_J = float(J_vals[best_idx])

        # node-level correctness for top-1
        correct = tuple(x for x in best_guessed if x in true_missing_set)
        correct_count = len(correct)
        denom = len(true_missing_set) if true_missing_set else 1
        correct_ratio = correct_count / denom

        trial = {
            "model": label,
            "trial_number": 0,   # single trial per (em, model) in this function

            "preserved": tuple(preserved_nodes),
            "guessed": best_guessed,
            "completed": tuple(best_edge),

            # objective value for top-1
            "score": best_J,              # J(U) = -gap(U)
            "score_J_best": best_J,
            "score_lastK_best": float(rank_mat[best_idx, -1]),  # rank at largest k

            # ground truth target nodes
            "target_missing": tuple(target_missing),
            "correct": correct,
            "correct_count": int(correct_count),
            "correct_ratio": float(correct_ratio),

            # we don't use retention here; keep for symmetry
            "retention_k_min": 1,
            "retention_k_max": None,
            "lambda_retention": 0.0,

            # Top-N payload (for compute_classic_topK_node_metrics)
            "topN_candidates": topN_candidates,
            "topN_completed": topN_completed,
            "topN_J": topN_J,

            # placeholder for heatmap-like info (not used here)
            "results_heatmap": {
                "ranks": rank_mat,
                "mean_ranks": mean_ranks,
                "gap_vals": gap_vals,
            },
        }

        # simple trace description, similar spirit to greedy_based_guessing
        trial["trace"] = [
            {
                "stage": "multiK_rank_gap",
                "steps": list(steps),
                "objective": "J(U) = -mean_k |rank_k(U) - mean_rank(U)|",
            }
        ]
        return trial

    trial_hyper = _build_trial_for_model(label_hyper, rank_mat_hyper)
    trial_clique = _build_trial_for_model(label_clique, rank_mat_clique)

    trials_out: List[Dict[str, Any]] = [trial_hyper, trial_clique]
    num_duplicates_skipped = 0
    return trials_out, num_duplicates_skipped

import matplotlib.pyplot as plt
import numpy as np

def compute_avg_true_and_bestK1_rank_among_negatives_over_K(
    Em_all,
    S_steps,
    Vpool,
    node_map,
    *,
    completion_sizes,
    n_trials_per_edge: int = 1,
    seed: int = 42,
    method: str = "js_generalized",
):
    """
    EXTENDED VERSION.

    For each true hyperedge em and each completion size |T|:

      - Sample a partial set T ⊂ em with |T| = completion_size.
      - Missing_true = em \ T                         (true continuations)
      - Fake_pool  = Vpool \ (T ∪ em)                (guaranteed fakes)

      - Tiny candidates (size |T|+1):
          True tiny  : T ∪ {u}  for u in Missing_true
          Fake tiny  : T ∪ {j}  for j in Fake_pool

    For each walk length k (S_steps[k-1]):

      (A) TRUE-RANK STAT
          For each true tiny candidate, compute its rank among fakes-only:
             rank_true = 1 + # {fake_score > true_score}.
          Store these ranks.

      (B) BEST-K1-FAKE STAT
          At k=1:
             pick the fake tiny candidate with highest score
             (argmax over fake_scores at K=1).
          Then, for each k, compute its rank among fakes-only:
             rank_bestK1(k) = 1 + # {fake_score_k > score_bestK1_k}.
          Store these ranks too.

    Returns
    -------
    results_true, results_bestK1

    Each is a dict:
        {
          completion_size: {
             k: {
                "avg_rank": float,
                "count": int,
             },
             ...
          },
          ...
        }
    """
    import random
    import numpy as np
    try:
        from tqdm.auto import tqdm
    except Exception:  # fallback if tqdm not available
        def tqdm(x, **kw):
            return x

    rng = random.Random(seed)

    # --- helper to score batch of hyperedges on one S ---
    def _score_edges_batch(edges, S):
        if not edges:
            return np.array([], dtype=float)
        scored = compute_hyperedge_scores(edges, S, node_map, methods=[method])
        arr = np.asarray(scored[method], dtype=float)
        return arr

    Vpool = list(Vpool)
    Vpool_set = set(Vpool)
    K_total = len(S_steps)
    completion_sizes = sorted(set(int(c) for c in completion_sizes))

    # storage: rank_store_true[c][k] and rank_store_bestK1[c][k] are lists of ranks
    rank_store_true = {
        c: {k: [] for k in range(1, K_total + 1)}
        for c in completion_sizes
    }
    rank_store_bestK1 = {
        c: {k: [] for k in range(1, K_total + 1)}
        for c in completion_sizes
    }

    for em in tqdm(Em_all, desc="Avg rank over K (true & bestK1)"):
        em_list = list(em)
        em_set = set(em_list)
        m = len(em_list)
        if m < 2:
            continue

        for c in completion_sizes:
            # |T| must be >=1 and < |em| to have missing true nodes
            if c <= 0 or c >= m:
                continue

            for _ in range(n_trials_per_edge):
                # sample a partial T of size c from em
                T = rng.sample(em_list, c)
                T_set = set(T)

                # true missing nodes for tiny continuation
                missing_true = [u for u in em_list if u not in T_set]
                if not missing_true:
                    continue

                # fake pool: nodes that are not in em and not already used
                fake_nodes = [u for u in Vpool if u not in em_set and u not in T_set]
                n_fakes = len(fake_nodes)
                if n_fakes == 0:
                    # nothing to rank against, skip this configuration
                    continue

                # build tiny candidate edges
                true_edges = [T + [u] for u in missing_true]
                fake_edges = [T + [j] for j in fake_nodes]

                best_fake_idx_k1 = None  # will be set at k_idx == 0

                for k_idx in range(K_total):
                    k = k_idx + 1
                    S_k = S_steps[k_idx]

                    scores_fake = _score_edges_batch(fake_edges, S_k)
                    scores_true = _score_edges_batch(true_edges, S_k)

                    if scores_fake.size == 0 or scores_true.size == 0:
                        continue

                    # ---- (A) rank of TRUE tiny among fakes-only ----
                    scores_fake_sorted = np.sort(scores_fake)[::-1]  # descending
                    for s_true in scores_true:
                        rank_true = int(np.sum(scores_fake_sorted > s_true)) + 1
                        rank_store_true[c][k].append(rank_true)

                    # ---- (B) rank over K of fake that wins at K=1 ----
                    if k_idx == 0:
                        # choose fake with best score at K=1
                        best_fake_idx_k1 = int(np.argmax(scores_fake))

                    if best_fake_idx_k1 is not None:
                        s_best = float(scores_fake[best_fake_idx_k1])
                        # rank among fakes-only at this K
                        rank_best = int(np.sum(scores_fake > s_best)) + 1
                        rank_store_bestK1[c][k].append(rank_best)

    # ---- aggregate helper ----
    def _aggregate(rank_store):
        out = {}
        for c in completion_sizes:
            out[c] = {}
            for k in range(1, K_total + 1):
                ranks = rank_store[c][k]
                if ranks:
                    arr = np.asarray(ranks, dtype=float)
                    out[c][k] = {
                        "avg_rank": float(arr.mean()),
                        "count": int(arr.size),
                    }
                else:
                    out[c][k] = {
                        "avg_rank": float("nan"),
                        "count": 0,
                    }
        return out

    results_true = _aggregate(rank_store_true)
    results_bestK1 = _aggregate(rank_store_bestK1)

    return results_true, results_bestK1
def compute_avg_true_and_bestK1_rank_among_negatives_over_K_CONSISTENCY(
    Em_all,
    S_steps,
    Vpool,
    node_map,
    *,
    completion_sizes,
    n_trials_per_edge: int = 1,
    seed: int = 42,
    method: str = "js_generalized",
    K_min: int = 1,
):
    """
    CONSISTENCY-BASED VERSION WITH K_min.

    For each true hyperedge em and each completion size |T|:

      - Sample a partial set T ⊂ em with |T| = completion_size.
      - Missing_true = em \ T                         (true continuations)
      - Fake_pool  = Vpool \ (T ∪ em)                (guaranteed fakes)

      - Tiny candidates (size |T|+1):
          True tiny  : T ∪ {u}  for u in Missing_true
          Fake tiny  : T ∪ {j}  for j in Fake_pool

    For each configuration (em, T):

      1) For EACH candidate U (true or fake), compute its score vector
         across all walk lengths k = 1..K_total:
             s(U) = ( s_1(U), s_2(U), ..., s_K(U) ).

      2) For EACH prefix length K_cut = K_min..K_total:

           - Consider only k ∈ [K_min, K_cut]:
                 s^{(K_min,K_cut)}(U) = (s_{K_min}, ..., s_{K_cut})

           - Define stability:
                 var_{K_min..K_cut}(U) = Var_k s_k(U),  k ∈ [K_min, K_cut]

             (lower variance ⇒ more stable ⇒ BETTER).

           (A) TRUE-RANK STAT (consistency-based)

               For each *true* tiny candidate U_true:

                 rank_true(K_cut) = 1
                     + # { fake U_f : var_{K_min..K_cut}(U_f)
                                       < var_{K_min..K_cut}(U_true) }

               Store these ranks for each K_cut.

           (B) BEST-K1-FAKE STAT (consistency-based)

               - At K=1, pick the fake tiny candidate with the HIGHEST score:
                    U_bestK1 = argmax_fake s_1(U_f)

               - For each K_cut, compute var_{K_min..K_cut}(U_bestK1), and its
                 rank among fakes-only according to variance:

                    rank_bestK1(K_cut) = 1
                       + # { fake U_f : var_{K_min..K_cut}(U_f)
                                          < var_{K_min..K_cut}(U_bestK1) }

               Store these ranks as well.

    Returns
    -------
    results_true, results_bestK1

    Each is a dict:
        {
          completion_size: {
             K_cut: {
                "avg_rank": float,
                "count": int,
             },
             ...
          },
          ...
        }

    where K_cut runs from K_min to K_total = len(S_steps).
    """
    import random
    import numpy as np
    try:
        from tqdm.auto import tqdm
    except Exception:  # fallback if tqdm not available
        def tqdm(x, **kw):
            return x

    rng = random.Random(seed)

    # --- helper to score batch of hyperedges on one S ---
    def _score_edges_batch(edges, S):
        if not edges:
            return np.array([], dtype=float)
        scored = compute_hyperedge_scores(edges, S, node_map, methods=[method])
        arr = np.asarray(scored[method], dtype=float)
        return arr

    Vpool = list(Vpool)
    Vpool_set = set(Vpool)
    K_total = len(S_steps)
    completion_sizes = sorted(set(int(c) for c in completion_sizes))

    # sanity check for K_min
    if K_min < 1 or K_min > K_total:
        raise ValueError(f"K_min must be in [1, {K_total}], got {K_min}.")

    # storage: rank_store_true[c][K_cut] & rank_store_bestK1[c][K_cut] are lists of ranks
    rank_store_true = {
        c: {K_cut: [] for K_cut in range(K_min, K_total + 1)}
        for c in completion_sizes
    }
    rank_store_bestK1 = {
        c: {K_cut: [] for K_cut in range(K_min, K_total + 1)}
        for c in completion_sizes
    }

    for em in tqdm(Em_all, desc="Consistency-based avg rank over K"):
        em_list = list(em)
        em_set = set(em_list)
        m = len(em_list)
        if m < 2:
            continue

        for c in completion_sizes:
            # |T| must be >=1 and < |em| to have missing true nodes
            if c <= 0 or c >= m:
                continue

            for _ in range(n_trials_per_edge):
                # 1) sample a partial T of size c from em
                T = rng.sample(em_list, c)
                T_set = set(T)

                # true missing nodes for tiny continuation
                missing_true = [u for u in em_list if u not in T_set]
                if not missing_true:
                    continue

                # fake pool: nodes that are not in em and not already used
                fake_nodes = [u for u in Vpool if u not in em_set and u not in T_set]
                n_fakes = len(fake_nodes)
                if n_fakes == 0:
                    continue

                # build tiny candidate edges
                true_edges = [T + [u] for u in missing_true]
                fake_edges = [T + [j] for j in fake_nodes]

                n_true = len(true_edges)
                n_fake = len(fake_edges)
                if n_true == 0 or n_fake == 0:
                    continue

                # 2) compute score vectors across ALL K for each candidate
                scores_fake_mat = np.zeros((n_fake, K_total), dtype=float)
                scores_true_mat = np.zeros((n_true, K_total), dtype=float)

                for k_idx in range(K_total):
                    S_k = S_steps[k_idx]
                    scores_fake_mat[:, k_idx] = _score_edges_batch(fake_edges, S_k)
                    scores_true_mat[:, k_idx] = _score_edges_batch(true_edges, S_k)

                # Best-K1 fake (by SCORE at k=1, NOT by stability)
                scores_fake_k1 = scores_fake_mat[:, 0]
                best_fake_idx_k1 = int(np.argmax(scores_fake_k1))

                # 3) For each prefix K_cut, compute variance-based ranks on [K_min..K_cut]
                for K_cut in range(K_min, K_total + 1):
                    # columns K_min-1 .. K_cut-1
                    fake_slice = scores_fake_mat[:, K_min-1:K_cut]
                    true_slice = scores_true_mat[:, K_min-1:K_cut]
                    # variance across k ∈ [K_min..K_cut]
                    var_fake = np.var(fake_slice, axis=1)
                    var_true = np.var(true_slice, axis=1)
                    # (A) ranks for ALL TRUE tiny candidates
                    for v_t in var_true:
                        # rank_true = 1 + #fakes with strictly lower variance
                        rank_true = int(np.sum(var_fake < v_t)) + 1
                        rank_store_true[c][K_cut].append(rank_true)

                    # (B) rank for the K=1-best fake candidate
                    v_best = float(var_fake[best_fake_idx_k1])
                    rank_best = int(np.sum(var_fake < v_best)) + 1
                    rank_store_bestK1[c][K_cut].append(rank_best)

    # ---- aggregate helper ----
    def _aggregate(rank_store):
        out = {}
        for c in completion_sizes:
            out[c] = {}
            for K_cut in range(K_min, K_total + 1):
                ranks = rank_store[c][K_cut]
                if ranks:
                    arr = np.asarray(ranks, dtype=float)
                    out[c][K_cut] = {
                        "avg_rank": float(arr.mean()),
                        "count": int(arr.size),
                    }
                else:
                    out[c][K_cut] = {
                        "avg_rank": float("nan"),
                        "count": 0,
                    }
        return out

    results_true = _aggregate(rank_store_true)
    results_bestK1 = _aggregate(rank_store_bestK1)

    return results_true, results_bestK1


def plot_avg_true_and_bestK1_rank_clique_vs_hyper(
    results_true_clique: dict,
    results_true_hyper: dict,
    results_bestK1_clique: dict,
    results_bestK1_hyper: dict,
    *,
    label_clique: str = "Clique",
    label_hyper: str = "Hyperwalk",
    base_title: str = "Among negatives-only: Rank vs Completion",
    xlabel: str = "Completion size |T| (preserved + added)",
    ylabel: str = "Avg. rank (↓ better)",
    logy: bool = False,
):
    """
    Make TWO plots:

    1) TRUE tiny continuation vs fakes (your original figure).
    2) Fake tiny candidate that wins at K=1 vs other fakes (same style).

    All four inputs should be outputs from
    compute_avg_true_and_bestK1_rank_among_negatives_over_K:

        results_true_*, results_bestK1_*
    """
    import numpy as np
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    # -------- helper to extract common completion sizes and Ks ----------
    def _common_C_and_K(res_clique, res_hyper):
        Cs_clique = set(res_clique.keys())
        Cs_hyper  = set(res_hyper.keys())
        completion_sizes = sorted(Cs_clique & Cs_hyper)
        if not completion_sizes:
            raise ValueError("No common completion sizes between clique and hyper results.")

        ks_common = None
        for c in completion_sizes:
            kc = set(res_clique[c].keys())
            kh = set(res_hyper[c].keys())
            inter = kc & kh
            ks_common = inter if ks_common is None else (ks_common & inter)

        ks = sorted(k for k in ks_common if k is not None)
        if not ks:
            raise ValueError("No common K between clique and hyper results.")
        return completion_sizes, ks

    completion_sizes, ks = _common_C_and_K(results_true_clique, results_true_hyper)

    # color cycle
    color_cycle = plt.rcParams["axes.prop_cycle"].by_key().get("color", [])
    if not color_cycle:
        color_cycle = ["C0", "C1", "C2", "C3", "C4", "C5", "C6", "C7", "C8", "C9"]

    # ------------------------------------------------------------------ #
    #  FIGURE 1: TRUE tiny continuation vs fakes
    # ------------------------------------------------------------------ #
    plt.figure(figsize=(9.5, 5.6))

    for idx, k in enumerate(ks):
        col = color_cycle[idx % len(color_cycle)]
        xs = np.array(completion_sizes, dtype=float)

        ys_h = []
        ys_c = []
        for c in completion_sizes:
            ys_h.append(results_true_hyper[c][k]["avg_rank"])
            ys_c.append(results_true_clique[c][k]["avg_rank"])
        ys_h = np.array(ys_h, dtype=float)
        ys_c = np.array(ys_c, dtype=float)

        # Hyperwalk: solid
        plt.plot(
            xs, ys_h,
            "-", marker="o", linewidth=2,
            color=col,
            label=f"{label_hyper} k={k}" if idx == 0 else None
        )
        # Clique: dashed
        plt.plot(
            xs, ys_c,
            "--", marker="s", linewidth=2,
            color=col,
            label=f"{label_clique} k={k}" if idx == 0 else None
        )

    if logy:
        plt.yscale("log")

    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.title(f"{base_title} — TRUE tiny vs fakes")
    plt.grid(True, alpha=0.3)

    # Legend layout (same as your original)
    model_lines = [
        Line2D([0], [0], color="black", linestyle="-", marker="o", label=label_hyper),
        Line2D([0], [0], color="black", linestyle="--", marker="s", label=label_clique),
    ]
    first_legend = plt.legend(handles=model_lines, loc="upper left", title="Model")
    plt.gca().add_artist(first_legend)

    color_lines = [
        Line2D([0], [0], color=color_cycle[idx % len(color_cycle)],
               linestyle="-", marker="o", label=f"k={k}")
        for idx, k in enumerate(ks)
    ]
    plt.legend(handles=color_lines, loc="upper right", title="Walk length")

    plt.tight_layout()
    plt.show()

    # ------------------------------------------------------------------ #
    #  FIGURE 2: Fake edge that is BEST at K=1 vs fakes (across K)
    # ------------------------------------------------------------------ #
    # recompute common Cs / Ks in case of NaNs / missing keys
    completion_sizes2, ks2 = _common_C_and_K(results_bestK1_clique, results_bestK1_hyper)

    plt.figure(figsize=(9.5, 5.6))

    for idx, k in enumerate(ks2):
        col = color_cycle[idx % len(color_cycle)]
        xs = np.array(completion_sizes2, dtype=float)

        ys_h = []
        ys_c = []
        for c in completion_sizes2:
            ys_h.append(results_bestK1_hyper[c][k]["avg_rank"])
            ys_c.append(results_bestK1_clique[c][k]["avg_rank"])
        ys_h = np.array(ys_h, dtype=float)
        ys_c = np.array(ys_c, dtype=float)

        # Hyperwalk: solid
        plt.plot(
            xs, ys_h,
            "-", marker="o", linewidth=2,
            color=col,
            label=f"{label_hyper} k={k}" if idx == 0 else None
        )
        # Clique: dashed
        plt.plot(
            xs, ys_c,
            "--", marker="s", linewidth=2,
            color=col,
            label=f"{label_clique} k={k}" if idx == 0 else None
        )

    if logy:
        plt.yscale("log")

    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.title(f"{base_title} — BEST fake at K=1 vs fakes (across K)")
    plt.grid(True, alpha=0.3)

    model_lines = [
        Line2D([0], [0], color="black", linestyle="-", marker="o", label=label_hyper),
        Line2D([0], [0], color="black", linestyle="--", marker="s", label=label_clique),
    ]
    first_legend = plt.legend(handles=model_lines, loc="upper left", title="Model")
    plt.gca().add_artist(first_legend)

    color_lines = [
        Line2D([0], [0], color=color_cycle[idx % len(color_cycle)],
               linestyle="-", marker="o", label=f"k={k}")
        for idx, k in enumerate(ks2)
    ]
    plt.legend(handles=color_lines, loc="upper right", title="Walk length")

    plt.tight_layout()
    plt.show()

def guess_neighbors_multik_rankvote(
    Em,
    S_steps,
    Vpool,
    node_map,
    trial,
    *,
    alpha: float = 0.5,
    seed: int = 42,
    K_use: int = None,          # how many K steps to use in the objective
    w_rank1: float = 1.0,       # weight on rank at K=1
    w_mean: float = 1.0,        # weight on average rank across K
    w_trend: float = 0.5,       # penalty weight on deterioration from K=1 -> K_use
    dedupe_by: str = "set",     # "set" or "ordered" (for cross-trial dedupe)
    report_trace: bool = True,
    model_label: str = "Hyperwalk",  # or "Clique"
):
    """
    Multi-K rank-based greedy completion.

    Idea from the 'rank vs completion vs K' plot:
    - True candidates tend to have:
        * very good rank at K=1,
        * good average rank across K,
        * and relatively stable rank as K increases.
    - Fakes may look good at K=1 but deteriorate rapidly or are unstable.

    At each greedy step:
      1) For each candidate node j not yet used, build partial edge
           T_j = preserved + chosen + [j].
      2) For K=1..K_use (same model S_steps), score all T_j, convert to ranks.
      3) For each j compute:
           rank1_j  = rank at K=1
           mean_j   = mean rank across K
           trend_j  = rank_Kuse_j - rank1_j   (how much it gets worse)
      4) Define objective to MAXIMIZE:
           obj_j = - [ w_rank1 * rank1_j
                      + w_mean  * mean_j
                      + w_trend * max(0, trend_j) ]

         (lower ranks => better, hence the minus sign)

      5) Pick the j with largest obj_j and add it to the edge.

    This uses ONLY one model (S_steps). To compare Clique vs Hyperwalk,
    call it separately with S_steps_clique or S_steps_hyper.

    Returns
    -------
    trials_out : list of dicts (one per non-duplicate trial)
        Each trial has:
          - 'model', 'trial_number'
          - 'preserved', 'guessed', 'completed'
          - 'target_missing', 'correct', 'correct_count', 'correct_ratio'
          - optional 'trace' (debug info per step)

    num_duplicates_skipped : int
        How many trials were skipped because final (preserved, guessed)
        duplicated a previous trial.
    """
    import random
    import numpy as np

    rng = random.Random(seed)

    # ---------- helpers ---------------------------------------------------
    def _score_edges_batch(edges, S):
        """Score a batch of hyperedges with a single matrix S."""
        if not edges:
            return []
        scored = compute_hyperedge_scores(edges, S, node_map, methods=['js_generalized'])
        arr = scored['js_generalized']
        return [float(x) for x in arr]

    def _dedupe_key(preserved_list, guessed_list):
        if dedupe_by == "set":
            return (frozenset(preserved_list), frozenset(guessed_list))
        elif dedupe_by == "ordered":
            return (tuple(preserved_list), tuple(guessed_list))
        else:
            raise ValueError("dedupe_by must be 'set' or 'ordered'.")

    # ---------- normalize inputs -----------------------------------------
    Em_list = list(Em)
    V_pool  = sorted(set(Vpool))

    m = len(Em_list)
    if m == 0:
        return [], 0

    num_preserve = max(1, int(alpha * m))
    num_missing  = m - num_preserve
    if num_missing <= 0:
        raise ValueError("alpha is too high; no nodes left to guess.")

    K_total = len(S_steps)
    if K_use is None:
        K_use = K_total
    else:
        K_use = max(1, min(K_use, K_total))

    trials_out = []
    seen = set()
    num_duplicates_skipped = 0

    # ---------- main loop over trials ------------------------------------
    for trial_idx in range(trial):

        # 1) split true edge into preserved + missing
        preserved_list = rng.sample(Em_list, num_preserve)
        target_missing = [x for x in Em_list if x not in preserved_list]
        true_missing_set = set(target_missing)
        denom = len(target_missing) if target_missing else 1

        chosen = []
        used = set(preserved_list)
        trace = []

        # 2) greedy completion using multi-K rank objective
        for step_idx in range(num_missing):
            candidates_nodes = [u for u in V_pool if u not in used]
            if not candidates_nodes:
                break

            # partial edges for this step
            partial_edges = [
                list(preserved_list + chosen + [j]) for j in candidates_nodes
            ]
            M = len(partial_edges)

            # score matrix S_mat[M, K_use], rank matrix R_mat[M, K_use]
            S_mat = np.zeros((M, K_use), dtype=float)
            R_mat = np.zeros((M, K_use), dtype=float)

            for k_idx in range(K_use):
                S_k = S_steps[k_idx]
                scores_k = np.asarray(_score_edges_batch(partial_edges, S_k))
                S_mat[:, k_idx] = scores_k

                order = np.argsort(-scores_k)          # best first
                ranks = np.empty(M, dtype=float)
                ranks[order] = np.arange(1, M + 1)     # 1..M
                R_mat[:, k_idx] = ranks

            # rank-based features
            rank1 = R_mat[:, 0]                    # rank at K=1
            mean_rank = R_mat.mean(axis=1)         # average rank across K
            trend = R_mat[:, K_use - 1] - rank1    # deterioration

            # multi-K objective (lower ranks, smaller deterioration => better)
            obj = -(
                w_rank1 * rank1
                + w_mean  * mean_rank
                + w_trend * np.maximum(0.0, trend)
            )

            best_idx = int(np.argmax(obj))
            best_node = candidates_nodes[best_idx]

            chosen.append(best_node)
            used.add(best_node)

            if report_trace:
                trace.append({
                    "step": step_idx,
                    "candidates": candidates_nodes,
                    "rank1": rank1.tolist(),
                    "mean_rank": mean_rank.tolist(),
                    "trend": trend.tolist(),
                    "obj": obj.tolist(),
                    "chosen": best_node,
                })

        # 3) final edge & correctness
        completed = tuple(preserved_list + chosen)
        correct_nodes = tuple(x for x in chosen if x in true_missing_set)
        correct_count = len(correct_nodes)
        correct_ratio = correct_count / denom if denom > 0 else 1.0

        # dedupe across trials
        k_final = _dedupe_key(preserved_list, chosen)
        if k_final in seen:
            num_duplicates_skipped += 1
            continue
        seen.add(k_final)

        trial_record = {
            "model": model_label,
            "trial_number": trial_idx,
            "preserved": tuple(preserved_list),
            "guessed":   list(chosen),
            "completed": completed,
            "target_missing": tuple(target_missing),
            "correct":   correct_nodes,
            "correct_count": int(correct_count),
            "correct_ratio": float(correct_ratio),
        }
        if report_trace:
            trial_record["trace"] = trace

        trials_out.append(trial_record)

    return trials_out, num_duplicates_skipped


def diagnose_true_rank_stability(
    Em_all,
    S_steps_clique,
    S_steps_hyper,
    Vpool,
    node_map,
    *,
    completion_size: int,
    K_min: int,
    K_max: int,
    method: str = "js_generalized",
    seed: int = 42,
    n_trials: int = 3,
):
    """
    Diagnose why Clique vs Hyperwalk differ (or not) when ranking tiny candidates
    by stability (variance over K).

    For a few random (em, T) pairs:
      - Build tiny candidates T ∪ {u} for true and fake nodes.
      - For K in [K_min, K_max], compute scores for all candidates.
      - Compute variance across K per candidate (var over columns).
      - Rank candidates by variance (lower var = better, rank 1 = most stable).
      - Report how true vs fake behave for Clique and Hyperwalk.

    This helps you see if:
      - Hyperwalk uses misaligned K indexing,
      - Hyperwalk scores have numerical noise,
      - or the models genuinely behave differently.

    Parameters
    ----------
    Em_all : iterable of iterables
        Collection of true hyperedges.
    S_steps_clique, S_steps_hyper : np.ndarray, shape (K_total, n, n)
        Step-based score matrices for Clique and Hyperwalk.
    Vpool : iterable
        Global pool of node IDs.
    node_map : mapping
        node -> matrix index.
    completion_size : int
        Size |T| for the partial set.
    K_min, K_max : int
        Range of steps (1-based) used for variance / stability.
        Must satisfy 1 <= K_min <= K_max <= K_total.
    method : str
        Score name for compute_hyperedge_scores.
    seed : int
        RNG seed.
    n_trials : int
        Number of (em, T) configurations to test.
    """
    import random
    import numpy as np

    rng = random.Random(seed)

    def _score_edges_batch(edges, S):
        if not edges:
            return np.array([], dtype=float)
        scored = compute_hyperedge_scores(edges, S, node_map, methods=[method])
        arr = np.asarray(scored[method], dtype=float)
        return arr

    Vpool = list(Vpool)
    Vpool_set = set(Vpool)

    K_tot_clique = S_steps_clique.shape[0]
    K_tot_hyper  = S_steps_hyper.shape[0]
    if not (1 <= K_min <= K_max <= min(K_tot_clique, K_tot_hyper)):
        raise ValueError(
            f"K_min,K_max must be within [1, min(K_clique={K_tot_clique}, "
            f"K_hyper={K_tot_hyper})], got K_min={K_min}, K_max={K_max}"
        )

    # pick a few usable edges
    Em_all = [list(em) for em in Em_all if len(em) > completion_size]
    if not Em_all:
        raise ValueError("No hyperedge in Em_all has size > completion_size.")

    print("=== DIAGNOSTIC: true vs fake tiny candidates, variance over K ===")
    print(f"completion_size = {completion_size}, K_min = {K_min}, K_max = {K_max}")
    print(f"Total usable hyperedges: {len(Em_all)}")
    print("---------------------------------------------------------------")

    for trial_idx in range(min(n_trials, len(Em_all))):
        em = rng.choice(Em_all)
        em_set = set(em)
        m = len(em)

        # sample partial T
        T = rng.sample(em, completion_size)
        T_set = set(T)
        missing_true = [u for u in em if u not in T_set]
        if not missing_true:
            continue

        fake_nodes = [u for u in Vpool if u not in em_set and u not in T_set]
        if not fake_nodes:
            continue

        # build tiny candidates: first all true, then all fakes
        true_edges = [T + [u] for u in missing_true]
        fake_edges = [T + [j] for j in fake_nodes]
        edges_all = true_edges + fake_edges

        labels = (["TRUE"] * len(true_edges)) + (["FAKE"] * len(fake_edges))
        M = len(edges_all)

        print(f"\n--- Trial {trial_idx} ---")
        print(f"|em| = {m}, |T| = {len(T)}, #true tiny = {len(true_edges)}, #fake tiny = {len(fake_edges)}")

        def _analyze_model(S_steps, model_name: str):
            K_range = K_max - K_min + 1
            score_mat = np.zeros((M, K_range), dtype=float)

            # fill score_mat: rows=candidates, cols=K_min..K_max
            for col_idx, k in enumerate(range(K_min, K_max + 1)):
                S_k = S_steps[k - 1]
                scores_k = _score_edges_batch(edges_all, S_k)
                if scores_k.size != M:
                    raise RuntimeError(
                        f"{model_name}: expected {M} scores at K={k}, got {scores_k.size}"
                    )
                score_mat[:, col_idx] = scores_k

            # variance across selected K
            var = np.var(score_mat, axis=1)
            # stability rank: lower variance => better rank (1 is best)
            order = np.argsort(var)  # ascending
            ranks = np.empty(M, dtype=int)
            ranks[order] = np.arange(1, M + 1)

            # some stats
            var_true  = var[:len(true_edges)]
            var_fake  = var[len(true_edges):]
            rank_true = ranks[:len(true_edges)]
            rank_fake = ranks[len(true_edges):]

            print(f"\n[{model_name}]")
            print(f"  K indices used = {list(range(K_min, K_max+1))}")
            print(f"  var(TRUE)  min={var_true.min():.3e}, max={var_true.max():.3e}, mean={var_true.mean():.3e}")
            print(f"  var(FAKE)  min={var_fake.min():.3e}, max={var_fake.max():.3e}, mean={var_fake.mean():.3e}")
            print(f"  rank(TRUE) min={rank_true.min()}, max={rank_true.max()}, mean={rank_true.mean():.2f}")
            print(f"  rank(FAKE) min={rank_fake.min()}, max={rank_fake.max()}, mean={rank_fake.mean():.2f}")

            # If K_min==K_max, variance SHOULD be identically zero if scores are constant over k
            if K_min == K_max:
                n_nonzero = int(np.sum(np.abs(var) > 1e-15))
                print(f"  (K_min == K_max → single-step variance)")
                print(f"    #candidates with var > 1e-15: {n_nonzero} / {M}")
                if n_nonzero > 0:
                    idx_bad = np.where(np.abs(var) > 1e-15)[0][:5]
                    print(f"    Example non-zero variances (first 5):")
                    for i in idx_bad:
                        print(
                            f"      cand {i}, label={labels[i]}, var={var[i]:.3e}, "
                            f"scores={score_mat[i, :].tolist()}"
                        )

            # also show top-5 most stable candidates
            print("  Top-5 most stable candidates by var (lower rank index = more stable):")
            for r in range(1, min(6, M + 1)):
                i = np.where(ranks == r)[0][0]
                print(f"    rank {r}: label={labels[i]}, var={var[i]:.3e}")

            return {
                "score_mat": score_mat,
                "var": var,
                "ranks": ranks,
                "labels": labels,
            }

        res_clique  = _analyze_model(S_steps_clique,  "Clique")
        res_hyper   = _analyze_model(S_steps_hyper,   "Hyperwalk")

        # quick sanity check: if K_min==K_max and Clique has all-zero var but Hyperwalk doesn't,
        # this points to indexing / normalization / numerical-noise issues in Hyperwalk.
        if K_min == K_max:
            vC = res_clique["var"]
            vH = res_hyper["var"]
            print("\nSanity check (K_min == K_max):")
            print(f"  Clique  non-zero var count (>1e-15): {np.sum(np.abs(vC) > 1e-15)} / {len(vC)}")
            print(f"  Hyper   non-zero var count (>1e-15): {np.sum(np.abs(vH) > 1e-15)} / {len(vH)}")
            print("  (If Hyperwalk has many non-zero, indexing/normalization/noise is the culprit.)")

    print("\n=== END DIAGNOSTIC ===")


from typing import Mapping, Hashable, Dict
import numpy as np
from infomap import Infomap


def infomap_partition_from_transition(
    P: np.ndarray,
    node_map: Mapping[Hashable, int],
    *,
    num_trials: int = 10,
    depth_level: int = 1,
    weight_tol: float = 0.0,
    silent: bool = True,
) -> Dict[Hashable, int]:
    """
    Run Infomap on a directed, weighted network whose edge weights are given by
    a row-stochastic transition matrix P, using `node_map` to map names -> indices.

    Parameters
    ----------
    P : (n, n) np.ndarray
        Row-stochastic transition matrix (your hyperwalk).
    node_map : dict
        Mapping {node_name -> index}, where index is the row/col index in P.
        Typically: {node: i for i, node in enumerate(nodes_sorted)}.
    num_trials : int
        Infomap num_trials.
    depth_level : int
        Which level of the hierarchy to return (1 = top level, -1 = finest).
    weight_tol : float
        Ignore edges with weight <= weight_tol.
    silent : bool
        If False, Infomap prints progress.

    Returns
    -------
    partition : dict
        {node_name -> module_id} at the requested depth_level.
    """
    if P.ndim != 2 or P.shape[0] != P.shape[1]:
        raise ValueError("P must be a square 2D array.")

    n = P.shape[0]

    # Sanity check: node_map indices should cover 0..n-1
    idxs = sorted(set(node_map.values()))
    if idxs != list(range(n)):
        raise ValueError(
            f"node_map indices {idxs[:10]}... do not match 0..{n-1}. "
            "Make sure node_map = {node: i for i, node in enumerate(nodes_sorted)} "
            "and P is ordered accordingly."
        )

    # Inverse map: index -> node_name
    inv_node_map = {idx: node for node, idx in node_map.items()}

    # Set up Infomap for a directed flow model
    im = Infomap(
        directed=True,          # shorthand for flow_model="directed"
        silent=silent,
        num_trials=num_trials,
    )

    # Make sure all nodes exist (including isolated ones)
    im.add_nodes(range(n))

    # Build edge list from P
    links = []
    for i in range(n):
        row = P[i]
        # Optional check for row-stochasticity:
        # if not np.isclose(row.sum(), 1.0, atol=1e-6):
        #     raise ValueError(f"Row {i} of P is not stochastic (sum={row.sum()})")

        for j in range(n):
            w = float(row[j])
            if w > weight_tol:
                links.append((i, j, w))

    im.add_links(links)
    im.run()

    # node_id -> module_id, at chosen depth level
    modules = im.get_modules(depth_level=depth_level)  # {int_idx -> module_id}

    # Map back to your node names
    partition = {
        inv_node_map[idx]: modules[idx]
        for idx in range(n)
    }

    return partition

from collections import Counter
from typing import Mapping, Hashable, Iterable, List, Dict, Any


def compare_partition_with_hyperedges(
    partition: Mapping[Hashable, int],
    Em: Iterable[Iterable[Hashable]],
) -> Dict[str, Any]:
    """
    Compare an Infomap partition with a list of hyperedges Em.

    Parameters
    ----------
    partition : dict-like
        Mapping {node_name -> module_id} from Infomap.
    Em : iterable of iterables
        Each element is a hyperedge: an iterable (list, set, etc.) of node names.

    Returns
    -------
    summary : dict
        {
          "n_edges": int,
          "n_pure_edges": int,              # all nodes in same module
          "pure_fraction": float,
          "mean_majority_fraction": float,  # avg over edges of (majority module size / edge size)
          "size_weighted_majority_fraction": float,
          "edges": [
             {
               "edge_id": int,
               "size": int,
               "n_modules": int,
               "module_counts": {module_id: count, ...},
               "majority_module": module_id or None,
               "majority_size": int,
               "majority_fraction": float,
               "is_pure": bool,
             },
             ...
          ],
        }
    """
    edges_stats: List[Dict[str, Any]] = []
    total_nodes = 0
    total_majority_nodes = 0

    n_edges = 0
    n_pure_edges = 0
    majority_fracs = []

    for edge_id, e in enumerate(Em):
        nodes = list(e)
        n_edges += 1
        size = len(nodes)

        if size == 0:
            # Empty hyperedge (just in case)
            edge_stats = {
                "edge_id": edge_id,
                "size": 0,
                "n_modules": 0,
                "module_counts": {},
                "majority_module": None,
                "majority_size": 0,
                "majority_fraction": 0.0,
                "is_pure": True,
            }
            edges_stats.append(edge_stats)
            continue

        # Get modules for each node; raise if something is missing
        modules = []
        missing = []
        for v in nodes:
            if v not in partition:
                missing.append(v)
            else:
                modules.append(partition[v])

        if missing:
            raise KeyError(
                f"The following nodes from edge {edge_id} are not in the partition: {missing}"
            )

        counts = Counter(modules)
        n_modules = len(counts)

        majority_module, majority_size = max(counts.items(), key=lambda kv: kv[1])
        majority_fraction = majority_size / size
        is_pure = (n_modules == 1)

        if is_pure:
            n_pure_edges += 1

        total_nodes += size
        total_majority_nodes += majority_size
        majority_fracs.append(majority_fraction)

        edge_stats = {
            "edge_id": edge_id,
            "size": size,
            "n_modules": n_modules,
            "module_counts": dict(counts),
            "majority_module": majority_module,
            "majority_size": majority_size,
            "majority_fraction": majority_fraction,
            "is_pure": is_pure,
        }
        edges_stats.append(edge_stats)

    mean_majority_fraction = (
        sum(majority_fracs) / len(majority_fracs) if majority_fracs else 0.0
    )
    size_weighted_majority_fraction = (
        total_majority_nodes / total_nodes if total_nodes > 0 else 0.0
    )

    summary = {
        "n_edges": n_edges,
        "n_pure_edges": n_pure_edges,
        "pure_fraction": n_pure_edges / n_edges if n_edges > 0 else 0.0,
        "mean_majority_fraction": mean_majority_fraction,
        "size_weighted_majority_fraction": size_weighted_majority_fraction,
        "edges": edges_stats,
    }
    return summary


def guess_neighbors_likehood(
    Em,
    S_steps,
    Vpool,
    node_map,
    trial,
    K,
    alpha=0.5,
    seed=42,
    n_passes=5,
    pivot_strategy="cycle",   # "cycle" or "first"
    early_stop=True,
    patience=1,
    report_trace=True,
    dedupe_by="set",          # "set" (order-independent) or "ordered"
    metascore_model=None,     # <<< NEW: pass your fitted model here
    method: str = "js_generalized",  # <<< NEW: score method
):
    """
    Iterative refinement with deduplication:
    - After building a completed guess (post-refinement), we only add it once
      per unique (preserved, guessed) pair, according to `dedupe_by`.
    - If `metascore_model` is provided, greedy filling uses a multi-K
      meta-score instead of a single-K score.
    - Returns (trials_out, num_duplicates_skipped).
    """
    import random
    import numpy as np

    rng = random.Random(seed)

    def greedy_fill(preserved, must_keep, need, S_steps, V_pool, node_map, K,
                    metascore_model=None, method: str = "js_generalized"):
        """
        If metascore_model is not None, use multi-K meta-score for tiny
        candidates T ∪ {u}. Otherwise, fall back to your original
        single-K greedy scoring.
        """
        chosen = list(must_keep)
        used = set(preserved) | set(must_keep)

        for t in range(need):
            candidates = [j for j in V_pool if j not in used]
            if not candidates:
                break

            if metascore_model is None:
                # --- original behavior: single-K score ---
                S_curr = S_steps[min(t, K - 1)]
                scores = []
                edges = []
                for j in candidates:
                    cand_edge = preserved + chosen + [j]
                    edges.append(cand_edge)
                if not edges:
                    break
                scored = compute_hyperedge_scores(
                    edges, S_curr, node_map, methods=[method]
                )
                scores = np.asarray(scored[method], dtype=float)
            else:
                # --- NEW: multi-K Gaussian meta-score ---
                T = list(preserved) + chosen
                scores = multik_loglik_scores_for_candidates(
                    T,
                    candidates,
                    S_steps,
                    node_map,
                    metascore_model,
                    method=method,
                    base_completion_size=len(T),
                )

            best_idx = int(np.argmax(scores))
            best_j = candidates[best_idx]
            chosen.append(best_j)
            used.add(best_j)

        return chosen

    def score_edge(nodes_tuple, S_last, node_map, method: str = "js_generalized"):
        import numpy as np

        # Safety: no nodes → invalid edge
        if not nodes_tuple:
            return float("-inf")

        scored_final = compute_hyperedge_scores(
            [list(nodes_tuple)],
            S_last,
            node_map,
            methods=[method],
        )

        # Convert to array and check size
        scores = np.asarray(scored_final[method], dtype=float)

        if scores.size == 0:
            # Optional: log something to debug which edges are problematic
            # print(f"[WARN] score_edge: empty score for edge {nodes_tuple}")
            return float("-inf")

        return float(scores[0])

    # Normalize
    Em_list = list(Em)
    V_pool  = sorted(set(Vpool))  # stable tie-breaking

    m = len(Em_list)
    if m == 0:
        return [], 0

    num_preserve = max(1, int(alpha * m))
    num_missing  = m - num_preserve
    if num_missing <= 0:
        raise ValueError("alpha is too high; no nodes left to guess.")

    S_last = S_steps[-1]
    trials_out = []

    # For deduplication
    seen = set()
    num_duplicates_skipped = 0

    for trial_idx in range(trial):
        # preserved subset
        preserved_list = rng.sample(Em_list, num_preserve)
        target_missing = [x for x in Em_list if x not in preserved_list]

        # initial greedy
        guessed = greedy_fill(
            preserved=preserved_list,
            must_keep=[],
            need=num_missing,
            S_steps=S_steps,
            V_pool=V_pool,
            node_map=node_map,
            K=K,
            metascore_model=metascore_model,  # <<< passes through
            method=method,
        )
        completed = tuple(list(preserved_list) + guessed)
        best_score = score_edge(completed, S_last, node_map, method=method)

        trace = []
        if report_trace:
            trace.append({
                'pass': 0,
                'pivot': None,
                'completed': completed,
                'score': best_score
            })

        # refinement
        no_improve_passes = 0
        if pivot_strategy not in ("cycle", "first"):
            raise ValueError("pivot_strategy must be 'cycle' or 'first'.")

        for p in range(1, n_passes + 1):
            if not guessed:
                break
            pivot = guessed[(p - 1) % len(guessed)] if pivot_strategy == "cycle" else guessed[0]
            must_keep = [pivot]
            need = max(0, num_missing - len(must_keep))

            new_guessed = greedy_fill(
                preserved=preserved_list,
                must_keep=must_keep,
                need=need,
                S_steps=S_steps,
                V_pool=V_pool,
                node_map=node_map,
                K=K,
                metascore_model=metascore_model,  # <<< here too
                method=method,
            )
            new_completed = tuple(list(preserved_list) + new_guessed)
            new_score = score_edge(new_completed, S_last, node_map, method=method)

            improved = new_score > best_score
            if improved:
                guessed = list(new_guessed)
                completed = new_completed
                best_score = new_score
                no_improve_passes = 0
            else:
                no_improve_passes += 1

            if report_trace:
                trace.append({
                    'pass': p,
                    'pivot': pivot,
                    'completed': new_completed,
                    'score': new_score,
                    'accepted': bool(improved),
                })

            if early_stop and no_improve_passes >= patience:
                break

        # correctness
        correct = tuple(g for g in guessed if g in target_missing)
        correct_count = len(correct)
        denom = len(target_missing)
        correct_ratio = (correct_count / denom) if denom > 0 else 1.0

        # ---- Deduplication key
        if dedupe_by == "set":
            key = (frozenset(preserved_list), frozenset(guessed))
        elif dedupe_by == "ordered":
            key = (tuple(preserved_list), tuple(guessed))
        else:
            raise ValueError("dedupe_by must be 'set' or 'ordered'.")

        if key in seen:
            num_duplicates_skipped += 1
            continue
        seen.add(key)

        trials_out.append({
            'trial_number': trial_idx,
            'preserved': tuple(preserved_list),
            'guessed':   list(guessed),
            'completed': completed,
            'score':     best_score,
            'target_missing': tuple(target_missing),
            'correct':   correct,
            'correct_count': int(correct_count),
            'correct_ratio': float(correct_ratio),
            **({'trace': trace} if report_trace else {})
        })

    return trials_out, num_duplicates_skipped

def _choose_completion_size_for_model(c, completion_sizes):
    """
    Helper: pick the closest completion size that we actually calibrated.
    You can replace this by `return c` if you enforce exact equality.
    """
    completion_sizes = list(completion_sizes)
    return min(completion_sizes, key=lambda x: abs(x - c))

def multik_loglik_scores_for_candidates(
    T,
    candidate_nodes,
    S_steps,
    node_map,
    metascore_model,
    *,
    method: str = "js_generalized",
    base_completion_size: int = None,
):
    """
    Compute multi-K log-likelihood scores for tiny candidates T ∪ {u},
    using the Gaussian meta-model.

    Score(e) ≈ sum_k [ -0.5 * ((s - mu_true)^2 / σ_true^2
                               - (s - mu_fake)^2 / σ_fake^2) ]
    (constant log(σ_f / σ_t) dropped since it doesn't affect ranking).
    """
    import numpy as np

    if base_completion_size is None:
        base_completion_size = len(list(T))

    c_used = _choose_completion_size_for_model(
        base_completion_size,
        metascore_model["completion_sizes"],
    )

    mu_true = metascore_model["mu_true"][c_used]
    sigma_true = metascore_model["sigma_true"][c_used]
    mu_fake = metascore_model["mu_fake"][c_used]
    sigma_fake = metascore_model["sigma_fake"][c_used]
    K_total = metascore_model["K_total"]
    eps = metascore_model["eps"]

    # Build tiny edges
    T_list = list(T)
    candidate_nodes = list(candidate_nodes)
    edges = [T_list + [u] for u in candidate_nodes]
    n_edges = len(edges)
    if n_edges == 0:
        return np.array([], dtype=float)

    scores_total = np.zeros(n_edges, dtype=float)

    def _score_edges_batch(edges, S):
        scored = compute_hyperedge_scores(edges, S, node_map, methods=[method])
        arr = np.asarray(scored[method], dtype=float)
        return arr

    for k_idx in range(K_total):
        k = k_idx + 1
        S_k = S_steps[k_idx]

        s = _score_edges_batch(edges, S_k)  # shape (n_edges,) ideally

        # --- ROBUSTNESS: if no scores returned, skip this k ---
        if s.size == 0:
            # nothing to add to scores_total for this K
            continue

        # Optional sanity check: if shape mismatch, truncate to common length
        if s.shape[0] != n_edges:
            n_common = min(n_edges, s.shape[0])
            s = s[:n_common]
            # also shrink scores_total the first time this happens
            scores_total = scores_total[:n_common]
            n_edges = n_common

        mu_t = mu_true[k]
        sig_t = max(sigma_true[k], eps)
        mu_f = mu_fake[k]
        sig_f = max(sigma_fake[k], eps)

        # vectorized log-likelihood ratio (up to constant)
        z_t2 = ((s - mu_t) / sig_t) ** 2
        z_f2 = ((s - mu_f) / sig_f) ** 2
        llr_k = -0.5 * (z_t2 - z_f2)

        scores_total += llr_k

    return scores_total



def rank_candidates_with_metascore(
    T,
    candidate_nodes,
    S_steps,
    node_map,
    metascore_model,
    *,
    method: str = "js_generalized",
    base_completion_size: int = None,
):
    """
    Convenience wrapper: return candidates sorted by multi-K meta-score.

    Returns
    -------
    ranked : list of (node_id, score) sorted by score descending.
    """
    import numpy as np

    scores = multik_loglik_scores_for_candidates(
        T,
        candidate_nodes,
        S_steps,
        node_map,
        metascore_model,
        method=method,
        base_completion_size=base_completion_size,
    )

    candidate_nodes = list(candidate_nodes)
    order = np.argsort(scores)[::-1]  # descending
    return [(candidate_nodes[i], float(scores[i])) for i in order]

import random
import numpy as np

def fit_multik_gaussian_metascore(
    Em_all,
    S_steps,
    Vpool,
    node_map,
    *,
    completion_sizes,
    n_trials_per_edge: int = 1,
    seed: int = 42,
    method: str = "js_generalized",
    max_fake_per_config: int = 200,
    min_samples_per_bin: int = 30,
    eps: float = 1e-9,
):
    """
    Calibrate a multi-K meta-score model using Gaussian true vs fake score
    distributions.

    For each completion size c and walk length k, we estimate:
        mu_true[c][k], sigma_true[c][k]
        mu_fake[c][k], sigma_fake[c][k]

    using tiny candidates T ∪ {u}, where:
        - T is a random subset of a true edge em of size |T| = c
        - u is either a missing true node (u in em \ T) or a guaranteed fake
          (u not in em and not in T).

    Parameters
    ----------
    Em_all : iterable of hyperedges
        Each em must be an iterable of node ids (list/tuple/set/...).
    S_steps : sequence
        List/tuple of score/transition matrices; S_steps[k_idx] is used as S_k.
    Vpool : iterable
        Pool of all candidate nodes (same ids as used in em).
    node_map : dict or callable
        Maps node_id -> row/column index in S_k.
    completion_sizes : iterable of int
        Values of |T| to calibrate on (e.g. [1,2,3,...]).
    n_trials_per_edge : int
        How many different T to sample per (em, c) pair.
    max_fake_per_config : int
        Limit #fake nodes sampled per configuration, to keep memory under control.
    min_samples_per_bin : int
        Minimum number of samples required to fit Gaussian parameters for a (c,k) bin.
        If fewer samples are present, we fall back to global (across-c) stats for that k.
    eps : float
        Small constant to avoid zero variance.

    Returns
    -------
    metascore_model : dict
        {
          "completion_sizes": [c1, c2, ...],
          "K_total": int,
          "method": method,
          "mu_true": {c: {k: float}},
          "sigma_true": {c: {k: float}},
          "mu_fake": {c: {k: float}},
          "sigma_fake": {c: {k: float}},
          "eps": eps
        }
    """
    try:
        from tqdm.auto import tqdm
    except Exception:
        def tqdm(x, **kw):
            return x

    rng = random.Random(seed)

    def _score_edges_batch(edges, S):
        if not edges:
            return np.array([], dtype=float)
        scored = compute_hyperedge_scores(edges, S, node_map, methods=[method])
        arr = np.asarray(scored[method], dtype=float)
        return arr

    Vpool = list(Vpool)
    Vpool_set = set(Vpool)
    K_total = len(S_steps)
    completion_sizes = sorted(set(int(c) for c in completion_sizes))

    # Accumulate raw scores
    scores_true = {c: {k: [] for k in range(1, K_total + 1)} for c in completion_sizes}
    scores_fake = {c: {k: [] for k in range(1, K_total + 1)} for c in completion_sizes}

    for em in tqdm(Em_all, desc="Fitting multi-K Gaussian metascore"):
        em_list = list(em)
        em_set = set(em_list)
        m = len(em_list)
        if m < 2:
            continue

        for c in completion_sizes:
            # Need 1 <= c < m to have at least one missing true node
            if c <= 0 or c >= m:
                continue

            for _ in range(n_trials_per_edge):
                # Sample partial T
                if c > len(em_list):
                    continue
                T = rng.sample(em_list, c)
                T_set = set(T)

                # True missing nodes
                missing_true = [u for u in em_list if u not in T_set]
                if not missing_true:
                    continue

                # Fake pool: nodes not in em and not already used
                fake_nodes = [u for u in Vpool if u not in em_set and u not in T_set]
                if not fake_nodes:
                    continue

                # Subsample fake nodes if too many
                if len(fake_nodes) > max_fake_per_config:
                    fake_nodes = rng.sample(fake_nodes, max_fake_per_config)

                # Build tiny candidates
                true_edges = [T + [u] for u in missing_true]
                fake_edges = [T + [j] for j in fake_nodes]

                for k_idx in range(K_total):
                    k = k_idx + 1
                    S_k = S_steps[k_idx]

                    st = _score_edges_batch(true_edges, S_k)
                    sf = _score_edges_batch(fake_edges, S_k)

                    if st.size:
                        scores_true[c][k].append(st)
                    if sf.size:
                        scores_fake[c][k].append(sf)

    # Convert lists of arrays -> single arrays & estimate Gaussian params
    mu_true = {c: {} for c in completion_sizes}
    mu_fake = {c: {} for c in completion_sizes}
    sigma_true = {c: {} for c in completion_sizes}
    sigma_fake = {c: {} for c in completion_sizes}

    # First, build global per-k pools (across all c) for fallback
    global_true = {k: [] for k in range(1, K_total + 1)}
    global_fake = {k: [] for k in range(1, K_total + 1)}

    for c in completion_sizes:
        for k in range(1, K_total + 1):
            if scores_true[c][k]:
                global_true[k].append(np.concatenate(scores_true[c][k]))
            if scores_fake[c][k]:
                global_fake[k].append(np.concatenate(scores_fake[c][k]))

    global_mu_true, global_sigma_true = {}, {}
    global_mu_fake, global_sigma_fake = {}, {}

    for k in range(1, K_total + 1):
        if global_true[k]:
            arr_t = np.concatenate(global_true[k])
            global_mu_true[k] = float(arr_t.mean())
            global_sigma_true[k] = float(max(arr_t.std(ddof=1), eps))
        else:
            global_mu_true[k] = 0.0
            global_sigma_true[k] = 1.0

        if global_fake[k]:
            arr_f = np.concatenate(global_fake[k])
            global_mu_fake[k] = float(arr_f.mean())
            global_sigma_fake[k] = float(max(arr_f.std(ddof=1), eps))
        else:
            global_mu_fake[k] = 0.0
            global_sigma_fake[k] = 1.0

    # Now fill per-(c,k) params, falling back to global if needed
    for c in completion_sizes:
        for k in range(1, K_total + 1):
            if scores_true[c][k]:
                arr_t = np.concatenate(scores_true[c][k])
            else:
                arr_t = np.array([])

            if scores_fake[c][k]:
                arr_f = np.concatenate(scores_fake[c][k])
            else:
                arr_f = np.array([])

            if arr_t.size >= min_samples_per_bin:
                mu_t = float(arr_t.mean())
                sigma_t = float(max(arr_t.std(ddof=1), eps))
            else:
                mu_t = global_mu_true[k]
                sigma_t = global_sigma_true[k]

            if arr_f.size >= min_samples_per_bin:
                mu_f = float(arr_f.mean())
                sigma_f = float(max(arr_f.std(ddof=1), eps))
            else:
                mu_f = global_mu_fake[k]
                sigma_f = global_sigma_fake[k]

            mu_true[c][k] = mu_t
            sigma_true[c][k] = sigma_t
            mu_fake[c][k] = mu_f
            sigma_fake[c][k] = sigma_f

    metascore_model = {
        "completion_sizes": completion_sizes,
        "K_total": K_total,
        "method": method,
        "mu_true": mu_true,
        "sigma_true": sigma_true,
        "mu_fake": mu_fake,
        "sigma_fake": sigma_fake,
        "eps": float(eps),
    }
    return metascore_model


from collections import defaultdict
import numpy as np

def analyze_topN_guesses_over_all_Em(
    guesses_dict: dict,
    max_rank: int = None,
) -> dict:
    """
    Analyze Top-N guessing results over ALL Em for ONE model.

    Parameters
    ----------
    guesses_dict : dict
        {edge_key -> [trial_dicts]}, as returned by guess_neighbors_likehood_topN
        or a similar function. Each trial dict is expected to have:
          - "target_missing": tuple/list of true missing nodes
          - "candidates_topN": list of candidate dicts, each with:
                "rank": int (1 = best),
                "guessed": list of nodes,
                "correct_count": int,
                "correct_ratio": float
        If "candidates_topN" is missing, the function falls back to the
        single best candidate in fields "guessed", "correct", "correct_count",
        "correct_ratio", "completed".

    max_rank : int, optional
        Maximum rank R to consider. If None, inferred as the maximum rank
        observed in any trial's candidates_topN.

    Returns
    -------
    summary : dict
        {
          "per_rank": {
             r: {
               "n_candidates": int,
               "hit_rate": float,          # P(correct_count>0)
               "exact_rate": float,        # P(correct_count==n_target>0)
               "mean_correct_ratio": float,
               "mean_correct_count": float,
               "mean_n_target": float,
             },
             ...
          },
          "cumulative": {
             R: {
               "n_trials": int,
               "hit_any_rate": float,      # P(∃ rank<=R with correct_count>0)
               "exact_any_rate": float,    # P(∃ rank<=R with exact completion)
               "mean_best_correct_ratio": float,  # avg over trials of max_{rank≤R} correct_ratio
               "mean_best_correct_count": float,  # avg over trials of max_{rank≤R} correct_count
             },
             ...
          },
          "meta": {
             "n_edges": int,
             "n_trials": int,
          }
        }
    """
    # -------- collect per-trial, per-rank metrics --------
    per_rank_stats = defaultdict(lambda: {
        "n_candidates": 0,
        "sum_hit": 0.0,
        "sum_exact": 0.0,
        "sum_correct_ratio": 0.0,
        "sum_correct_count": 0.0,
        "sum_n_target": 0.0,
    })

    # For cumulative stats, we need to keep track of metrics per trial
    trial_rank_metrics = {}   # trial_id -> {rank: {"correct_count", "correct_ratio", "n_target"}}
    trial_id = 0

    edge_keys_seen = set()

    for edge_key, trials in guesses_dict.items():
        edge_keys_seen.add(edge_key)

        for t in trials:
            target_missing = list(t.get("target_missing", []))
            n_target = len(target_missing)

            # Get candidate list; if missing, fall back to single best guess
            cand_list = t.get("candidates_topN")
            if not cand_list:  # None or empty
                guessed = list(t.get("guessed", []))
                correct = list(t.get("correct", []))
                n_correct = t.get("correct_count", len(set(guessed) & set(target_missing)))
                if n_target > 0:
                    correct_ratio = n_correct / float(n_target)
                else:
                    correct_ratio = 1.0  # if nothing to recover, treat as perfect
                cand_list = [{
                    "rank": 1,
                    "guessed": guessed,
                    "correct": correct,
                    "correct_count": n_correct,
                    "correct_ratio": correct_ratio,
                }]

            trial_rank_metrics[trial_id] = {}
            # Process candidates of this trial
            for cand in cand_list:
                rank = int(cand.get("rank", 1))

                if max_rank is not None and rank > max_rank:
                    continue

                n_correct = int(cand.get("correct_count", 0))
                correct_ratio = float(cand.get("correct_ratio", 0.0))

                hit = 1.0 if n_correct > 0 else 0.0
                exact = 1.0 if (n_target > 0 and n_correct == n_target) else 0.0

                # ---- update per-rank stats ----
                s = per_rank_stats[rank]
                s["n_candidates"] += 1
                s["sum_hit"] += hit
                s["sum_exact"] += exact
                s["sum_correct_ratio"] += correct_ratio
                s["sum_correct_count"] += n_correct
                s["sum_n_target"] += n_target

                # ---- store per-trial, per-rank metrics for cumulative stats ----
                trial_rank_metrics[trial_id][rank] = {
                    "correct_count": n_correct,
                    "correct_ratio": correct_ratio,
                    "n_target": n_target,
                }

            trial_id += 1

    # If no trials, return empty structure
    n_trials_total = len(trial_rank_metrics)
    if n_trials_total == 0:
        return {
            "per_rank": {},
            "cumulative": {},
            "meta": {
                "n_edges": 0,
                "n_trials": 0,
            },
        }

    # Determine max_rank if None
    if max_rank is None:
        all_ranks = set()
        for m in trial_rank_metrics.values():
            all_ranks.update(m.keys())
        if not all_ranks:
            R_max = 1
        else:
            R_max = max(all_ranks)
    else:
        R_max = max_rank

    # -------- aggregate per-rank stats --------
    per_rank_out = {}
    for r in sorted(per_rank_stats.keys()):
        s = per_rank_stats[r]
        n = s["n_candidates"]
        if n == 0:
            continue
        per_rank_out[r] = {
            "n_candidates": int(n),
            "hit_rate": float(s["sum_hit"] / n),
            "exact_rate": float(s["sum_exact"] / n),
            "mean_correct_ratio": float(s["sum_correct_ratio"] / n),
            "mean_correct_count": float(s["sum_correct_count"] / n),
            "mean_n_target": float(s["sum_n_target"] / n),
        }

    # -------- cumulative stats over ranks 1..R --------
    cumulative_out = {}
    # For each trial, we consider ranks 1..R and take the best candidate among those
    for R in range(1, R_max + 1):
        hit_any = []
        exact_any = []
        best_correct_ratio = []
        best_correct_count = []

        for tid, rank_dict in trial_rank_metrics.items():
            # metrics for this trial up to rank R
            best_ratio_R = 0.0
            best_count_R = 0
            hit_any_R = 0.0
            exact_any_R = 0.0

            for r, metrics in rank_dict.items():
                if r > R:
                    continue
                c_count = metrics["correct_count"]
                c_ratio = metrics["correct_ratio"]
                n_target = metrics["n_target"]

                if c_count > 0:
                    hit_any_R = 1.0
                if (n_target > 0) and (c_count == n_target):
                    exact_any_R = 1.0

                if c_ratio > best_ratio_R:
                    best_ratio_R = c_ratio
                    best_count_R = c_count

            hit_any.append(hit_any_R)
            exact_any.append(exact_any_R)
            best_correct_ratio.append(best_ratio_R)
            best_correct_count.append(best_count_R)

        hit_any = np.asarray(hit_any, dtype=float)
        exact_any = np.asarray(exact_any, dtype=float)
        best_correct_ratio = np.asarray(best_correct_ratio, dtype=float)
        best_correct_count = np.asarray(best_correct_count, dtype=float)

        cumulative_out[R] = {
            "n_trials": int(n_trials_total),
            "hit_any_rate": float(hit_any.mean()),
            "exact_any_rate": float(exact_any.mean()),
            "mean_best_correct_ratio": float(best_correct_ratio.mean()),
            "mean_best_correct_count": float(best_correct_count.mean()),
        }

    summary = {
        "per_rank": per_rank_out,
        "cumulative": cumulative_out,
        "meta": {
            "n_edges": int(len(edge_keys_seen)),
            "n_trials": int(n_trials_total),
        },
    }

    return summary


def guess_neighbors_consistency_based_topN(
    Em,
    S_steps,
    Vpool,
    node_map,
    trial,
    K,
    alpha=0.5,
    seed=42,
    n_passes=5,
    pivot_strategy="cycle",   # "cycle" or "first"
    early_stop=True,
    patience=1,
    report_trace=True,
    dedupe_by="set",          # "set" (order-independent) or "ordered"
    *,
    metascore_model=None,     # kept for compatibility but not used for ranking here
    method: str = "js_generalized",
    topN: int = 50,           # number of top candidates to keep per trial
    one_swap_cap: int = 1000, # max number of extra 1-swap neighbors to generate
    plot_gap_vs_rank: bool = False,  # OPTIONAL: plot gap-vs-rank at each step
    plot_gap_topN: int = 50,         # how many top candidates to show in gap plot
):
    """
    Greedy guessing with refinement + Top-N storage.

    NEW SELECTION RULE (multi-K Top-N consistency):
    -----------------------------------------------
    At each greedy step t, we choose the next node as the one that is
    MOST CONSISTENTLY in the Top-N (by score) across K walk lengths.

    For the current candidate set C:
      - Let K_eff = min(K, len(S_steps)).
      - For each k = 1..K_eff:
          * Score tiny edges T ∪ chosen ∪ {j} for all j ∈ C using S_steps[k-1].
          * Take the Top-N candidates at that k → TopN_k.
      - For each candidate j:
          * consistency(j) = # { k : j ∈ TopN_k }  (frequency in Top-N)
          * mean_score(j) = average over k of score_k(j).
      - Select the j that maximizes (consistency(j), mean_score(j)),
        i.e. highest frequency, tie-broken by highest mean score.

    Optional plotting (plot_gap_vs_rank=True):
      - Uses the same multi-K scores to compute avg |Δscore| across consecutive K
        for each candidate, and plots this "gap" vs rank (by mean score) for the
        top `plot_gap_topN` candidates at each greedy step.
    """
    import random
    import numpy as np

    rng = random.Random(seed)

    # ---------- Greedy tiny completion (one pass, single model over K) ----------
    def greedy_fill(
        preserved,
        must_keep,
        need,
        S_steps,
        V_pool,
        node_map,
        K,
        method: str,
        *,
        target_missing=None,
        trial_idx: int = 0,
        topN_consistency: int = 50,
        plot_gap_vs_rank: bool = False,
        plot_gap_topN: int = 50,
    ):
        """
        Greedy completion using multi-K Top-N consistency.

        Parameters
        ----------
        preserved : list
            Nodes that are already fixed (true preserved).
        must_keep : list
            Nodes that must be part of the guessed set (e.g. pivot).
        need : int
            Number of additional nodes to guess.
        S_steps : sequence
            [S^(1), S^(2), ..., S^(K_max)], score/transition matrices
            for walk lengths 1..K_max.
        V_pool : sequence
            Candidate node universe.
        """
        import numpy as np

        n_steps_available = len(S_steps)
        if n_steps_available == 0:
            raise ValueError("S_steps must contain at least one step matrix.")

        K_eff = min(K, n_steps_available)

        chosen = list(must_keep)
        used = set(preserved) | set(must_keep)

        for t in range(need):
            # -------------------------------------------------
            # Get remaining candidate nodes
            # -------------------------------------------------
            candidates = [j for j in V_pool if j not in used]
            if not candidates:
                break

            edges = [preserved + chosen + [j] for j in candidates]
            n_cand = len(candidates)

            # -------------------------------------------------
            # Multi-K scoring for each candidate
            # -------------------------------------------------
            all_scores = []

            for k_idx in range(K_eff):
                S_k = S_steps[k_idx]  # walk length k = k_idx+1
                scored_k = compute_hyperedge_scores(
                    edges, S_k, node_map, methods=[method]
                )
                scores_k = np.asarray(scored_k[method], dtype=float)
                if scores_k.size != n_cand:
                    raise RuntimeError(
                        f"Unexpected scores_k size at k={k_idx+1}: "
                        f"{scores_k.size} != {n_cand}"
                    )
                all_scores.append(scores_k)

            # shape: (n_candidates, K_eff)
            all_scores = np.stack(all_scores, axis=1)

            # -------------------------------------------------
            # Top-N membership per K and consistency per node
            # -------------------------------------------------
            N_cons = min(topN_consistency, n_cand)
            top_sets = []
            for k_idx in range(K_eff):
                scores_k = all_scores[:, k_idx]
                order_k = np.argsort(-scores_k)
                top_idx_k = order_k[:N_cons]
                top_sets.append(set(int(i) for i in top_idx_k))

            # frequency: how many K for which candidate i is in Top-N_k
            freq = np.zeros(n_cand, dtype=int)
            for s in top_sets:
                for idx in s:
                    freq[idx] += 1

            # mean score across K as tie-breaker
            mean_scores = np.mean(all_scores, axis=1)

            # -------------------------------------------------
            # Optional: plot gap vs rank using multi-K gaps
            # -------------------------------------------------
            if plot_gap_vs_rank:
                try:
                    import matplotlib.pyplot as plt
                except Exception:
                    plt = None

                if plt is not None:
                    if K_eff <= 1:
                        gaps = np.zeros(n_cand, dtype=float)
                    else:
                        # average absolute difference between consecutive K
                        gaps = np.mean(
                            np.abs(np.diff(all_scores, axis=1)), axis=1
                        )

                    # rank by mean_scores (descending) for plotting
                    order_plot = np.argsort(-mean_scores)
                    N_plot = min(plot_gap_topN, n_cand)
                    order_plot = order_plot[:N_plot]
                    ranks = np.arange(1, N_plot + 1)

                    gaps_sorted = gaps[order_plot]

                    plt.figure()
                    plt.plot(
                        ranks,
                        gaps_sorted,
                        marker="o",
                        linestyle="-",
                        label="Avg |Δscore| over K",
                    )

                    # highlight true missing nodes
                    if target_missing is not None:
                        tm_set = set(target_missing)
                        idx_true = [
                            i for i, idx in enumerate(order_plot)
                            if candidates[idx] in tm_set
                        ]
                        if idx_true:
                            plt.scatter(
                                ranks[idx_true],
                                gaps_sorted[idx_true],
                                s=80,
                                facecolors="none",
                                edgecolors="red",
                                linewidths=2,
                                label="true missing nodes",
                            )

                    plt.xlabel("Candidate rank (by mean score over K)")
                    plt.ylabel("Avg |Δscore| across K")
                    plt.title(f"Gap vs rank (trial={trial_idx}, step={t})")
                    plt.grid(True, alpha=0.3)
                    plt.legend()
                    plt.tight_layout()
                    plt.show()

            # -------------------------------------------------
            # Select best candidate: max freq, then max mean_score
            # -------------------------------------------------
            max_freq = np.max(freq)
            idx_best_candidates = np.where(freq == max_freq)[0]

            if idx_best_candidates.size == 1:
                best_idx = int(idx_best_candidates[0])
            else:
                # break ties by mean_scores
                best_idx_local = int(idx_best_candidates[0])
                best_mean = mean_scores[best_idx_local]
                for idx in idx_best_candidates[1:]:
                    if mean_scores[idx] > best_mean:
                        best_mean = mean_scores[idx]
                        best_idx_local = int(idx)
                best_idx = best_idx_local

            best_j = candidates[best_idx]
            chosen.append(best_j)
            used.add(best_j)

        return chosen, {}

    # ---------- Safe final edge scoring (last-step raw score) ----------
    def score_edge(nodes_tuple, S_last, node_map, method: str = "js_generalized"):
        import numpy as np

        if not nodes_tuple:
            return float("-inf")
        scored_final = compute_hyperedge_scores(
            [list(nodes_tuple)], S_last, node_map, methods=[method]
        )
        scores = np.asarray(scored_final[method], dtype=float)
        if scores.size == 0:
            return float("-inf")
        return float(scores[0])

    # ---------- 1-swap neighbor expansion ----------
    def add_one_swap_neighbors(
        preserved_list,
        guessed_ref,
        candidates_map,
        S_last,
        node_map,
        V_pool,
        topN,
        one_swap_cap,
        method: str = "js_generalized",
    ):
        """
        From a reference guessed list (guessed_ref), generate up to `one_swap_cap`
        new candidates by 1-swap and add them to candidates_map.
        """
        generated = 0
        base_preserved = list(preserved_list)
        base_preserved_set = set(base_preserved)

        if not guessed_ref:
            return

        for pos in range(len(guessed_ref)):
            base_guessed = list(guessed_ref)
            used_fixed = base_preserved_set | set(base_guessed)

            for alt in V_pool:
                if alt in used_fixed:
                    continue

                new_guessed = list(base_guessed)
                old_node = new_guessed[pos]
                if alt == old_node:
                    continue
                new_guessed[pos] = alt

                # avoid duplicates within guessed part
                if len(set(new_guessed)) != len(new_guessed):
                    continue

                new_completed = tuple(base_preserved + new_guessed)
                if new_completed in candidates_map:
                    continue

                new_score = score_edge(new_completed, S_last, node_map, method=method)
                candidates_map[new_completed] = {
                    "guessed": new_guessed,
                    "score": new_score,
                    "pass": -1,     # generated by 1-swap expansion
                    "pivot": None,
                }

                generated += 1
                if len(candidates_map) >= topN or generated >= one_swap_cap:
                    return

    # ---------- Normalize inputs ----------
    Em_list = list(Em)             # nodes of the true hyperedge
    V_pool = sorted(set(Vpool))    # stable tie-breaking

    m = len(Em_list)
    if m == 0:
        return [], 0

    num_preserve = max(1, int(alpha * m))
    num_missing = m - num_preserve
    if num_missing <= 0:
        raise ValueError("alpha is too high; no nodes left to guess.")

    if len(S_steps) == 0:
        raise ValueError("S_steps must contain at least one step matrix.")
    # last step used for final scoring; respect K if smaller than len(S_steps)
    S_last = S_steps[min(K, len(S_steps)) - 1]

    trials_out = []

    # Dedup across trials based on best candidate
    seen = set()
    num_duplicates_skipped = 0

    if pivot_strategy not in ("cycle", "first"):
        raise ValueError("pivot_strategy must be 'cycle' or 'first'.")

    # ---------- Main trials loop ----------
    for trial_idx in range(trial):
        # 1) Sample preserved subset
        preserved_list = rng.sample(Em_list, num_preserve)
        target_missing = [x for x in Em_list if x not in preserved_list]

        # ALL completed candidates for this trial
        candidates_map = {}  # completed -> {"guessed": [...], "score": float, "pass": int, "pivot": node or None}

        # 2) Initial greedy completion (multi-K Top-N consistency)
        guessed, _info0 = greedy_fill(
            preserved=preserved_list,
            must_keep=[],
            need=num_missing,
            S_steps=S_steps,
            V_pool=V_pool,
            node_map=node_map,
            K=K,
            method=method,
            target_missing=target_missing,
            trial_idx=trial_idx,
            topN_consistency=topN,
            plot_gap_vs_rank=plot_gap_vs_rank,
            plot_gap_topN=plot_gap_topN,
        )

        completed = tuple(list(preserved_list) + guessed)
        best_score = score_edge(completed, S_last, node_map, method=method)

        candidates_map[completed] = {
            "guessed": list(guessed),
            "score": best_score,
            "pass": 0,
            "pivot": None,
        }

        trace = []
        if report_trace:
            trace.append({
                "pass": 0,
                "pivot": None,
                "completed": completed,
                "score": best_score,
            })

        # 3) Refinement passes
        no_improve_passes = 0

        for p in range(1, n_passes + 1):
            if not guessed:
                break

            pivot = guessed[(p - 1) % len(guessed)] if pivot_strategy == "cycle" else guessed[0]
            must_keep = [pivot]
            need = max(0, num_missing - len(must_keep))

            new_guessed, _info_p = greedy_fill(
                preserved=preserved_list,
                must_keep=must_keep,
                need=need,
                S_steps=S_steps,
                V_pool=V_pool,
                node_map=node_map,
                K=K,
                method=method,
                target_missing=target_missing,
                trial_idx=trial_idx,
                topN_consistency=topN,
                plot_gap_vs_rank=plot_gap_vs_rank,
                plot_gap_topN=plot_gap_topN,
            )

            new_completed = tuple(list(preserved_list) + new_guessed)
            new_score = score_edge(new_completed, S_last, node_map, method=method)

            prev = candidates_map.get(new_completed)
            if (prev is None) or (new_score > prev["score"]):
                candidates_map[new_completed] = {
                    "guessed": list(new_guessed),
                    "score": new_score,
                    "pass": p,
                    "pivot": pivot,
                }

            improved = new_score > best_score
            if improved:
                guessed = list(new_guessed)
                completed = new_completed
                best_score = new_score
                no_improve_passes = 0
            else:
                no_improve_passes += 1

            if report_trace:
                trace.append({
                    "pass": p,
                    "pivot": pivot,
                    "completed": new_completed,
                    "score": new_score,
                    "accepted": bool(improved),
                })

            if early_stop and no_improve_passes >= patience:
                break

        if not candidates_map:
            continue

        # 3.5) Expand around the BEST candidate with 1-swap neighbors
        if len(candidates_map) < topN:
            add_one_swap_neighbors(
                preserved_list=preserved_list,
                guessed_ref=guessed,
                candidates_map=candidates_map,
                S_last=S_last,
                node_map=node_map,
                V_pool=V_pool,
                topN=topN,
                one_swap_cap=one_swap_cap,
                method=method,
            )

        # 4) Build Top-N candidates list, sorted by final score
        items = sorted(
            candidates_map.items(),
            key=lambda kv: kv[1]["score"],
            reverse=True,
        )
        top_items = items[:max(1, topN)]

        top_candidates = []
        for rank, (comp_tup, info) in enumerate(top_items, start=1):
            guessed_r = list(info["guessed"])
            score_r = float(info["score"])
            correct_r = tuple(g for g in guessed_r if g in target_missing)
            correct_count_r = len(correct_r)
            denom_r = len(target_missing)
            correct_ratio_r = (correct_count_r / denom_r) if denom_r > 0 else 1.0

            top_candidates.append({
                "rank": rank,
                "guessed": guessed_r,
                "completed": comp_tup,
                "score": score_r,
                "correct": correct_r,
                "correct_count": int(correct_count_r),
                "correct_ratio": float(correct_ratio_r),
                "pass": info["pass"],
                "pivot": info["pivot"],
            })

        # The best candidate = rank 1
        best_cand = top_candidates[0]
        guessed_best = best_cand["guessed"]
        completed_best = best_cand["completed"]
        best_score = best_cand["score"]
        correct_best = best_cand["correct"]
        correct_count_best = best_cand["correct_count"]
        correct_ratio_best = best_cand["correct_ratio"]

        # 5) Deduplication across trials based on BEST candidate
        if dedupe_by == "set":
            dedup_key = (frozenset(preserved_list), frozenset(guessed_best))
        elif dedupe_by == "ordered":
            dedup_key = (tuple(preserved_list), tuple(guessed_best))
        else:
            raise ValueError("dedupe_by must be 'set' or 'ordered'.")

        if dedup_key in seen:
            num_duplicates_skipped += 1
            continue
        seen.add(dedup_key)

        # 6) Store trial record
        trials_out.append({
            "trial_number": trial_idx,
            "preserved": tuple(preserved_list),
            "target_missing": tuple(target_missing),

            # best candidate (for backward compatibility)
            "guessed":   list(guessed_best),
            "completed": completed_best,
            "score":     best_score,
            "correct":   correct_best,
            "correct_count": int(correct_count_best),
            "correct_ratio": float(correct_ratio_best),

            # full Top-N list
            "candidates_topN": top_candidates,

            **({"trace": trace} if report_trace else {}),
        })

    return trials_out, num_duplicates_skipped


def guess_neighbors_likehood_topN(
    Em,
    S_steps,
    Vpool,
    node_map,
    trial,
    K,
    alpha=0.5,
    seed=42,
    n_passes=5,
    pivot_strategy="cycle",   # "cycle" or "first"
    early_stop=True,
    patience=1,
    report_trace=True,
    dedupe_by="set",          # "set" (order-independent) or "ordered"
    *,
    metascore_model=None,     # kept for compatibility but not used for ranking here
    method: str = "js_generalized",
    topN: int = 50,           # number of top candidates to keep per trial
    one_swap_cap: int = 1000, # max number of extra 1-swap neighbors to generate
    plot_gap_vs_rank: bool = False,  # NEW: produce gap-vs-rank plots at each step
    plot_gap_topN: int = 50,         # NEW: plot top-N candidates by raw score
):
    """
    Greedy guessing with refinement + Top-N storage + OPTIONAL plotting of
    average multi-K score gaps vs rank (by raw score) at each completion step.

    Plotting behaviour when plot_gap_vs_rank=True:
      - At each greedy step t, we:
          * compute raw single-K scores (S_curr) for all candidates,
          * compute scores across k=1..K and the average absolute gap
            between consecutive steps,
          * rank candidates by raw score at S_curr,
          * plot (rank, avg_gap) for top `plot_gap_topN` candidates,
          * highlight candidates whose node ∈ target_missing.
    """
    import random
    import numpy as np
    from collections import defaultdict

    rng = random.Random(seed)

    # ---------- Helper: gap vs rank plotting ----------
    def _plot_gap_vs_rank_multi(
        scores_raw,
        gaps_list,
        candidates,
        target_missing,
        t,
        trial_idx,
        topN_plot: int,
        labels=None,
    ):
        """
        Plot avg gap vs rank (by MAIN raw score) for multiple S_steps.

        scores_raw : array of raw scores from the MAIN model (used for ranking)
        gaps_list  : list of gap arrays, one per S_steps in S_steps_list
        labels     : list of curve labels (same length as gaps_list)
        """
        try:
            import matplotlib.pyplot as plt
        except Exception:
            # If matplotlib isn't available, silently skip plotting
            return

        import numpy as np

        scores_raw = np.asarray(scores_raw, dtype=float)
        n = len(candidates)
        if n == 0 or scores_raw.size != n:
            return

        # sort by MAIN raw score (descending)
        order = np.argsort(-scores_raw)
        N = min(topN_plot, n)
        order = order[:N]
        ranks = np.arange(1, N + 1)

        if labels is None:
            labels = [f"Model-{i+1}" for i in range(len(gaps_list))]
        else:
            labels = list(labels)
            if len(labels) < len(gaps_list):
                labels += [f"Model-{i+1}" for i in range(len(labels), len(gaps_list))]
            elif len(labels) > len(gaps_list):
                labels = labels[:len(gaps_list)]

        plt.figure()

        marker_cycle = ["o", "x", "^", "s", "D"]
        style_cycle  = ["-", "--", ":", "-.", "-"]

        for idx, gaps in enumerate(gaps_list):
            gaps = np.asarray(gaps, dtype=float)
            if gaps.size != n:
                continue
            gaps_sorted = gaps[order]

            marker = marker_cycle[idx % len(marker_cycle)]
            style  = style_cycle[idx % len(style_cycle)]

            plt.plot(
                ranks,
                gaps_sorted,
                marker=marker,
                linestyle=style,
                label=labels[idx],
            )

        # Highlight true possibilities on the MAIN curve (index 0)
        if target_missing is not None and len(gaps_list) > 0:
            gaps_main = np.asarray(gaps_list[0], dtype=float)
            if gaps_main.size == n:
                gaps_main_sorted = gaps_main[order]
                tm_set = set(target_missing)
                idx_true = [
                    i for i, idx in enumerate(order)
                    if candidates[idx] in tm_set
                ]
                if idx_true:
                    plt.scatter(
                        ranks[idx_true],
                        gaps_main_sorted[idx_true],
                        s=80,
                        facecolors="none",
                        edgecolors="red",
                        linewidths=2,
                        label="true missing nodes",
                    )

        plt.xlabel("Candidate rank (by MAIN raw score at this step)")
        plt.ylabel("Avg |Δscore| across K")
        plt.title(f"Gap vs rank (trial={trial_idx}, step t={t})")
        plt.grid(True, alpha=0.3)
        plt.legend()
        plt.tight_layout()
        plt.show()

    # ---------- Greedy tiny completion (one pass) ----------
    def greedy_fill(
        preserved,
        must_keep,
        need,
        S_steps_list,         # <--- LIST of models: [S_steps_clique, S_steps_hyper]
        V_pool,
        node_map,
        K,
        method: str,
        *,
        target_missing=None,
        trial_idx: int = 0,
        plot_gap_vs_rank: bool = False,
        plot_gap_topN: int = 50,
        labels=None,          # e.g. ["Clique","Hyperwalk"]
    ):
        """
        MULTI-MODEL greedy fill:
        For each S_steps in S_steps_list:
          * compute model-specific scores_raw
          * compute model-specific gaps across K
          * produce ONE PLOT PER MODEL

        Ranking and selection are based ONLY on model 0 (first in S_steps_list).
        """
        import numpy as np
        import matplotlib.pyplot as plt

        n_models = len(S_steps_list)
        if n_models == 0:
            raise ValueError("S_steps_list must contain at least one S_steps matrix.")

        # default labels
        if labels is None:
            labels_local = [f"Model-{i+1}" for i in range(n_models)]
        else:
            labels_local = list(labels)
            if len(labels_local) < n_models:
                labels_local += [f"Model-{i+1}" for i in range(len(labels_local), n_models)]
            elif len(labels_local) > n_models:
                labels_local = labels_local[:n_models]

        # MAIN model for greedy selection
        S_main = S_steps_list[0]

        chosen = list(must_keep)
        used   = set(preserved) | set(must_keep)

        for t in range(need):

            # -------------------------------------------------
            # Get remaining candidate nodes
            # -------------------------------------------------
            candidates = [j for j in V_pool if j not in used]
            if not candidates:
                break

            edges = [preserved + chosen + [j] for j in candidates]

            # ============================================================
            # MODEL 0: MAIN MODEL (for selection)
            # ============================================================
            S_curr_main = S_main[min(t, K - 1)]
            scored_curr_main = compute_hyperedge_scores(
                edges, S_curr_main, node_map, methods=[method]
            )
            scores_raw_main = np.asarray(scored_curr_main[method], dtype=float)

            # ============================================================
            # If plotting is ON → produce one figure PER MODEL
            # ============================================================
            if plot_gap_vs_rank:

                for model_idx, S_steps in enumerate(S_steps_list):

                    label = labels_local[model_idx]

                    # compute model-specific raw scores
                    S_curr = S_steps[min(t, K - 1)]
                    scored_curr = compute_hyperedge_scores(
                        edges, S_curr, node_map, methods=[method]
                    )
                    scores_raw = np.asarray(scored_curr[method], dtype=float)

                    # compute model-specific gaps
                    K_eff = min(K, len(S_steps))
                    if K_eff <= 1:
                        gaps = np.zeros(len(candidates), dtype=float)
                    else:
                        all_scores = []
                        for k_idx in range(K_eff):
                            S_k = S_steps[k_idx]
                            sc_k = compute_hyperedge_scores(
                                edges, S_k, node_map, methods=[method]
                            )
                            arr_k = np.asarray(sc_k[method], dtype=float)
                            all_scores.append(arr_k)
                        all_scores = np.stack(all_scores, axis=1)
                        gaps = np.mean(np.abs(np.diff(all_scores, axis=1)), axis=1)

                    # --------------------------------------------------------
                    # PLOT FOR THIS MODEL ONLY
                    # ranking by THIS model's score_raw
                    # --------------------------------------------------------
                    ranks = np.argsort(-scores_raw)
                    ranks = ranks[:min(plot_gap_topN, len(candidates))]
                    gaps_sorted = gaps[ranks]
                    rank_numbers = np.arange(1, len(ranks) + 1)

                    plt.figure()
                    plt.plot(rank_numbers, gaps_sorted, marker="o", label=label)

                    # highlight true missing nodes
                    if target_missing is not None:
                        tm_set = set(target_missing)
                        idx_true = [
                            i for i, idx in enumerate(ranks)
                            if candidates[idx] in tm_set
                        ]
                        if idx_true:
                            plt.scatter(
                                rank_numbers[idx_true],
                                gaps_sorted[idx_true],
                                s=80,
                                facecolors="none",
                                edgecolors="red",
                                linewidths=2,
                                label="true missing nodes",
                            )

                    plt.xlabel("Candidate rank (by THIS model raw score)")
                    plt.ylabel("Avg |Δscore| across K")
                    plt.title(f"{label}: Gap vs Rank (trial={trial_idx}, step={t})")
                    plt.grid(True, alpha=0.3)
                    plt.legend()
                    plt.tight_layout()
                    plt.show()

            # ============================================================
            # Select best candidate only based on the MAIN model
            # ============================================================
            if scores_raw_main.size == 0:
                break

            best_idx = int(np.argmax(scores_raw_main))
            best_j = candidates[best_idx]

            chosen.append(best_j)
            used.add(best_j)

        return chosen, {}


    # ---------- Safe final edge scoring (last-step raw score) ----------
    def score_edge(nodes_tuple, S_last, node_map, method: str = "js_generalized"):
        import numpy as np
        if not nodes_tuple:
            return float("-inf")
        scored_final = compute_hyperedge_scores(
            [list(nodes_tuple)], S_last, node_map, methods=[method]
        )
        scores = np.asarray(scored_final[method], dtype=float)
        if scores.size == 0:
            return float("-inf")
        return float(scores[0])

    # ---------- 1-swap neighbor expansion ----------
    def add_one_swap_neighbors(
        preserved_list,
        guessed_ref,
        candidates_map,
        S_last,
        node_map,
        V_pool,
        topN,
        one_swap_cap,
        method: str = "js_generalized",
    ):
        """
        From a reference guessed list (guessed_ref), generate up to `one_swap_cap`
        new candidates by 1-swap and add them to candidates_map.
        """
        generated = 0
        base_preserved = list(preserved_list)
        base_preserved_set = set(base_preserved)

        if not guessed_ref:
            return

        for pos in range(len(guessed_ref)):
            base_guessed = list(guessed_ref)
            used_fixed = base_preserved_set | set(base_guessed)

            for alt in V_pool:
                if alt in used_fixed:
                    continue

                new_guessed = list(base_guessed)
                old_node = new_guessed[pos]
                if alt == old_node:
                    continue
                new_guessed[pos] = alt

                if len(set(new_guessed)) != len(new_guessed):
                    continue

                new_completed = tuple(base_preserved + new_guessed)
                if new_completed in candidates_map:
                    continue

                new_score = score_edge(new_completed, S_last, node_map, method=method)
                candidates_map[new_completed] = {
                    "guessed": new_guessed,
                    "score": new_score,
                    "pass": -1,     # generated by 1-swap expansion
                    "pivot": None,
                }

                generated += 1
                if len(candidates_map) >= topN or generated >= one_swap_cap:
                    return

    # ---------- Normalize inputs ----------
    Em_list = list(Em)             # nodes of the true hyperedge
    V_pool  = sorted(set(Vpool))   # stable tie-breaking

    m = len(Em_list)
    if m == 0:
        return [], 0

    num_preserve = max(1, int(alpha * m))
    num_missing  = m - num_preserve
    if num_missing <= 0:
        raise ValueError("alpha is too high; no nodes left to guess.")

    S_last = S_steps[-1]
    trials_out = []

    # Dedup across trials based on best candidate
    seen = set()
    num_duplicates_skipped = 0

    if pivot_strategy not in ("cycle", "first"):
        raise ValueError("pivot_strategy must be 'cycle' or 'first'.")

    # ---------- Main trials loop ----------
    for trial_idx in range(trial):
        # 1) Sample preserved subset
        preserved_list = rng.sample(Em_list, num_preserve)
        target_missing = [x for x in Em_list if x not in preserved_list]

        # ALL completed candidates for this trial
        candidates_map = {}  # completed -> {"guessed": [...], "score": float, "pass": int, "pivot": node or None}

        # 2) Initial greedy completion
        guessed, _info0 = greedy_fill(
            preserved=preserved_list,
            must_keep=[],
            need=num_missing,
            S_steps_list=[S_steps_clique, S_steps_hyper],  # for example
            V_pool=V_pool,
            node_map=node_map,
            K=K,
            method=method,
            target_missing=target_missing,
            trial_idx=trial_idx,
            plot_gap_vs_rank=plot_gap_vs_rank,
            plot_gap_topN=plot_gap_topN,
            labels=["Clique", "Hyperwalk"],                # optional
        )

        completed = tuple(list(preserved_list) + guessed)
        best_score = score_edge(completed, S_last, node_map, method=method)

        candidates_map[completed] = {
            "guessed": list(guessed),
            "score": best_score,
            "pass": 0,
            "pivot": None,
        }

        trace = []
        if report_trace:
            trace.append({
                "pass": 0,
                "pivot": None,
                "completed": completed,
                "score": best_score,
            })

        # 3) Refinement passes
        no_improve_passes = 0

        for p in range(1, n_passes + 1):
            if not guessed:
                break

            pivot = guessed[(p - 1) % len(guessed)] if pivot_strategy == "cycle" else guessed[0]
            must_keep = [pivot]
            need = max(0, num_missing - len(must_keep))

            new_guessed, _info_p = greedy_fill(
                preserved=preserved_list,
                must_keep=must_keep,
                need=need,
                S_steps=S_steps,
                V_pool=V_pool,
                node_map=node_map,
                K=K,
                method=method,
                target_missing=target_missing,
                trial_idx=trial_idx,
                plot_gap_vs_rank=plot_gap_vs_rank,
                plot_gap_topN=plot_gap_topN,
            )

            new_completed = tuple(list(preserved_list) + new_guessed)
            new_score = score_edge(new_completed, S_last, node_map, method=method)

            prev = candidates_map.get(new_completed)
            if (prev is None) or (new_score > prev["score"]):
                candidates_map[new_completed] = {
                    "guessed": list(new_guessed),
                    "score": new_score,
                    "pass": p,
                    "pivot": pivot,
                }

            improved = new_score > best_score
            if improved:
                guessed = list(new_guessed)
                completed = new_completed
                best_score = new_score
                no_improve_passes = 0
            else:
                no_improve_passes += 1

            if report_trace:
                trace.append({
                    "pass": p,
                    "pivot": pivot,
                    "completed": new_completed,
                    "score": new_score,
                    "accepted": bool(improved),
                })

            if early_stop and no_improve_passes >= patience:
                break

        if not candidates_map:
            continue

        # 3.5) Expand around the BEST candidate with 1-swap neighbors
        if len(candidates_map) < topN:
            add_one_swap_neighbors(
                preserved_list=preserved_list,
                guessed_ref=guessed,
                candidates_map=candidates_map,
                S_last=S_last,
                node_map=node_map,
                V_pool=V_pool,
                topN=topN,
                one_swap_cap=one_swap_cap,
                method=method,
            )

        # 4) Build Top-N candidates list, sorted by final score
        items = sorted(
            candidates_map.items(),
            key=lambda kv: kv[1]["score"],
            reverse=True,
        )
        top_items = items[:max(1, topN)]

        top_candidates = []
        for rank, (comp_tup, info) in enumerate(top_items, start=1):
            guessed_r = list(info["guessed"])
            score_r = float(info["score"])
            correct_r = tuple(g for g in guessed_r if g in target_missing)
            correct_count_r = len(correct_r)
            denom_r = len(target_missing)
            correct_ratio_r = (correct_count_r / denom_r) if denom_r > 0 else 1.0

            top_candidates.append({
                "rank": rank,
                "guessed": guessed_r,
                "completed": comp_tup,
                "score": score_r,
                "correct": correct_r,
                "correct_count": int(correct_count_r),
                "correct_ratio": float(correct_ratio_r),
                "pass": info["pass"],
                "pivot": info["pivot"],
            })

        # The best candidate = rank 1
        best_cand = top_candidates[0]
        guessed_best = best_cand["guessed"]
        completed_best = best_cand["completed"]
        best_score = best_cand["score"]
        correct_best = best_cand["correct"]
        correct_count_best = best_cand["correct_count"]
        correct_ratio_best = best_cand["correct_ratio"]

        # 5) Deduplication across trials based on BEST candidate
        if dedupe_by == "set":
            dedup_key = (frozenset(preserved_list), frozenset(guessed_best))
        elif dedupe_by == "ordered":
            dedup_key = (tuple(preserved_list), tuple(guessed_best))
        else:
            raise ValueError("dedupe_by must be 'set' or 'ordered'.")

        if dedup_key in seen:
            num_duplicates_skipped += 1
            continue
        seen.add(dedup_key)

        # 6) Store trial record
        trials_out.append({
            "trial_number": trial_idx,
            "preserved": tuple(preserved_list),
            "target_missing": tuple(target_missing),

            # best candidate (for backward compatibility)
            "guessed":   list(guessed_best),
            "completed": completed_best,
            "score":     best_score,
            "correct":   correct_best,
            "correct_count": int(correct_count_best),
            "correct_ratio": float(correct_ratio_best),

            # NEW: list of top-N candidates
            "candidates_topN": top_candidates,

            **({"trace": trace} if report_trace else {}),
        })

    return trials_out, num_duplicates_skipped

def guess_neighbors_likehood_topN_compare(
    Em,
    S_steps,
    Vpool,
    node_map,
    trial,
    K,
    alpha=0.5,
    seed=42,
    n_passes=5,
    pivot_strategy="cycle",   # "cycle" or "first"
    early_stop=True,
    patience=1,
    report_trace=True,
    dedupe_by="set",          # "set" (order-independent) or "ordered"
    *,
    metascore_model=None,     # kept for compatibility but not used for ranking here
    method: str = "js_generalized",
    topN: int = 500,          # number of top candidates to keep per trial
    one_swap_cap: int = 1000, # max number of extra 1-swap neighbors to generate
    plot_gap_vs_rank: bool = False,  # produce gap-vs-rank plots at each step
    plot_gap_topN: int = 500,        # plot top-N candidates by raw score
    S_steps_list=None,               # list of S_steps for multiple models (first = main)
    model_labels=None,               # labels for models, same length as S_steps_list
):
    """
    Greedy guessing with refinement + Top-N storage + OPTIONAL plotting of
    average multi-K score gaps vs rank at each completion step.

    DIFFERENCE vs previous version:
      - When S_steps_list has multiple entries (e.g. [Clique, Hyperwalk]),
        we now produce ONE PLOT PER MODEL.
      - Each plot uses that model's OWN raw scores for ranking AND its own
        gap values, and highlights true nodes for that model.

    The FIRST model in S_steps_list (or S_steps if None) is used as the MAIN
    model for:
      - greedy selection,
      - final scoring of completed candidates.
    """
    import random
    import numpy as np

    rng = random.Random(seed)

    # ------------ Prepare list of models ------------
    if S_steps_list is None:
        S_main = S_steps
        S_models = [S_steps]
    else:
        S_models = list(S_steps_list)
        if len(S_models) == 0:
            S_main = S_steps
            S_models = [S_steps]
        else:
            S_main = S_models[0]

    n_models = len(S_models)

    # labels for curves
    if model_labels is None:
        model_labels = [f"Model-{i+1}" for i in range(n_models)]
    else:
        model_labels = list(model_labels)
        if len(model_labels) < n_models:
            model_labels += [
                f"Model-{i+1}" for i in range(len(model_labels), n_models)
            ]
        elif len(model_labels) > n_models:
            model_labels = model_labels[:n_models]

    # ---------- Helper: single-model gap vs rank plotting ----------
    def _plot_gap_vs_rank_single(
        scores_raw,
        gaps,
        candidates,
        target_missing,
        t,
        trial_idx,
        topN_plot: int,
        label: str,
    ):
        """
        Plot avg gap vs rank for ONE model:

          - ranking by this model's own scores_raw,
          - gaps from this model's own multi-K scores,
          - highlight true missing nodes for this model.
        """
        try:
            import matplotlib.pyplot as plt
        except Exception:
            return

        scores_raw = np.asarray(scores_raw, dtype=float)
        gaps = np.asarray(gaps, dtype=float)
        n = len(candidates)
        if n == 0 or scores_raw.size != n or gaps.size != n:
            return

        # sort by THIS model's raw score (descending)
        order = np.argsort(-scores_raw)
        N = min(topN_plot, n)
        order = order[:N]

        ranks = np.arange(1, N + 1)
        gaps_sorted = gaps[order]

        plt.figure()
        plt.plot(ranks, gaps_sorted, marker="o", linestyle="-", label=label)

        # highlight true candidates: node ∈ target_missing
        if target_missing is not None:
            tm_set = set(target_missing)
            idx_true = [
                i for i, idx in enumerate(order)
                if candidates[idx] in tm_set
            ]
            if idx_true:
                plt.scatter(
                    ranks[idx_true],
                    gaps_sorted[idx_true],
                    s=80,
                    facecolors="none",
                    edgecolors="red",
                    linewidths=2,
                    label="true missing nodes",
                )

        plt.xlabel("Candidate rank (by raw score of this model)")
        plt.ylabel("Avg |Δscore| across K")
        plt.title(f"{label}: Gap vs rank (trial={trial_idx}, step t={t})")
        plt.grid(True, alpha=0.3)
        plt.legend()
        plt.tight_layout()
        plt.show()

    # ---------- Greedy tiny completion (one pass) ----------
    def greedy_fill(
        preserved,
        must_keep,
        need,
        S_main,
        S_models,
        V_pool,
        node_map,
        K,
        method: str,
        *,
        target_missing=None,
        trial_idx: int = 0,
        plot_gap_vs_rank: bool = False,
        plot_gap_topN: int = 50,
        labels=None,
    ):
        """
        Greedy fill using MAIN model's single-K scores for selection.

        Plotting:
          - For EACH model in S_models:
              * compute s_k for k=1..K on candidate edges,
              * compute avg gap per candidate,
              * compute scores_raw for this model at step t,
              * produce ONE PLOT for this model:
                  gap vs rank, ranking by this model's scores_raw,
                  highlighting true missing nodes.
        """
        import numpy as np

        chosen = list(must_keep)
        used = set(preserved) | set(must_keep)

        n_models_local = len(S_models)
        if labels is None:
            _labels = [f"Model-{i+1}" for i in range(n_models_local)]
        else:
            _labels = labels

        for t in range(need):
            candidates = [j for j in V_pool if j not in used]
            if not candidates:
                break

            edges = [preserved + chosen + [j] for j in candidates]

            # --- MAIN model single-K scoring for SELECTION ---
            S_curr_main = S_main[min(t, K - 1)]
            scored_curr_main = compute_hyperedge_scores(
                edges, S_curr_main, node_map, methods=[method]
            )
            scores_raw_main = np.asarray(scored_curr_main[method], dtype=float)

            # --- PLOTTING for each model separately ---
            if plot_gap_vs_rank:
                for m_idx, S_model in enumerate(S_models):
                    label_m = _labels[m_idx]

                    # raw scores for THIS model at this step
                    S_curr_m = S_model[min(t, K - 1)]
                    scored_curr_m = compute_hyperedge_scores(
                        edges, S_curr_m, node_map, methods=[method]
                    )
                    scores_raw_m = np.asarray(scored_curr_m[method], dtype=float)

                    # compute gaps over K for THIS model
                    K_eff = min(K, len(S_model))
                    if K_eff <= 1:
                        gaps_m = np.zeros(len(candidates), dtype=float)
                    else:
                        all_scores_m = []
                        for k_idx in range(K_eff):
                            S_k = S_model[k_idx]
                            scored_k = compute_hyperedge_scores(
                                edges, S_k, node_map, methods=[method]
                            )
                            arr_k = np.asarray(scored_k[method], dtype=float)
                            if arr_k.size == 0:
                                arr_k = np.full(len(candidates), -np.inf, dtype=float)
                            all_scores_m.append(arr_k)
                        all_scores_m = np.stack(all_scores_m, axis=1)  # (n_candidates, K_eff)
                        diffs_m = np.abs(np.diff(all_scores_m, axis=1))
                        gaps_m = np.mean(diffs_m, axis=1)

                    # single-model plot: rank by THIS model's scores_raw_m
                    _plot_gap_vs_rank_single(
                        scores_raw=scores_raw_m,
                        gaps=gaps_m,
                        candidates=candidates,
                        target_missing=target_missing,
                        t=t,
                        trial_idx=trial_idx,
                        topN_plot=plot_gap_topN,
                        label=label_m,
                    )

            # --- Selection: BEST candidate by MAIN model ---
            if scores_raw_main.size == 0:
                break
            best_idx = int(np.argmax(scores_raw_main))
            best_j = candidates[best_idx]

            chosen.append(best_j)
            used.add(best_j)

        return chosen, {}

    # ---------- Safe final edge scoring (last-step raw score using MAIN) ----------
    def score_edge(nodes_tuple, S_last, node_map, method: str = "js_generalized"):
        import numpy as np
        if not nodes_tuple:
            return float("-inf")
        scored_final = compute_hyperedge_scores(
            [list(nodes_tuple)], S_last, node_map, methods=[method]
        )
        scores = np.asarray(scored_final[method], dtype=float)
        if scores.size == 0:
            return float("-inf")
        return float(scores[0])

    # ---------- 1-swap neighbor expansion ----------
    def add_one_swap_neighbors(
        preserved_list,
        guessed_ref,
        candidates_map,
        S_last,
        node_map,
        V_pool,
        topN,
        one_swap_cap,
        method: str = "js_generalized",
    ):
        """
        From a reference guessed list (guessed_ref), generate up to
        `one_swap_cap` new candidates by 1-swap and add them to candidates_map.
        """
        generated = 0
        base_preserved = list(preserved_list)
        base_preserved_set = set(base_preserved)

        if not guessed_ref:
            return

        for pos in range(len(guessed_ref)):
            base_guessed = list(guessed_ref)
            used_fixed = base_preserved_set | set(base_guessed)

            for alt in V_pool:
                if alt in used_fixed:
                    continue

                new_guessed = list(base_guessed)
                old_node = new_guessed[pos]
                if alt == old_node:
                    continue
                new_guessed[pos] = alt

                if len(set(new_guessed)) != len(new_guessed):
                    continue

                new_completed = tuple(base_preserved + new_guessed)
                if new_completed in candidates_map:
                    continue

                new_score = score_edge(new_completed, S_last, node_map, method=method)
                candidates_map[new_completed] = {
                    "guessed": new_guessed,
                    "score": new_score,
                    "pass": -1,     # generated by 1-swap expansion
                    "pivot": None,
                }

                generated += 1
                if len(candidates_map) >= topN or generated >= one_swap_cap:
                    return

    # ---------- Normalize inputs ----------
    Em_list = list(Em)             # nodes of the true hyperedge
    V_pool  = sorted(set(Vpool))   # stable tie-breaking

    m = len(Em_list)
    if m == 0:
        return [], 0

    num_preserve = max(1, int(alpha * m))
    num_missing  = m - num_preserve
    if num_missing <= 0:
        raise ValueError("alpha is too high; no nodes left to guess.")

    # last-step MAIN matrix for scoring
    S_last = S_main[-1]
    trials_out = []

    # Dedup across trials based on best candidate
    seen = set()
    num_duplicates_skipped = 0

    if pivot_strategy not in ("cycle", "first"):
        raise ValueError("pivot_strategy must be 'cycle' or 'first'.")

    # ---------- Main trials loop ----------
    for trial_idx in range(trial):
        # 1) Sample preserved subset
        preserved_list = rng.sample(Em_list, num_preserve)
        target_missing = [x for x in Em_list if x not in preserved_list]

        # ALL completed candidates for this trial
        candidates_map = {}

        # 2) Initial greedy completion
        guessed, _info0 = greedy_fill(
            preserved=preserved_list,
            must_keep=[],
            need=num_missing,
            S_main=S_main,
            S_models=S_models,
            V_pool=V_pool,
            node_map=node_map,
            K=K,
            method=method,
            target_missing=target_missing,
            trial_idx=trial_idx,
            plot_gap_vs_rank=plot_gap_vs_rank,
            plot_gap_topN=plot_gap_topN,
            labels=model_labels,
        )

        completed = tuple(list(preserved_list) + guessed)
        best_score = score_edge(completed, S_last, node_map, method=method)

        candidates_map[completed] = {
            "guessed": list(guessed),
            "score": best_score,
            "pass": 0,
            "pivot": None,
        }

        trace = []
        if report_trace:
            trace.append({
                "pass": 0,
                "pivot": None,
                "completed": completed,
                "score": best_score,
            })

        # 3) Refinement passes
        no_improve_passes = 0

        for p in range(1, n_passes + 1):
            if not guessed:
                break

            pivot = guessed[(p - 1) % len(guessed)] if pivot_strategy == "cycle" else guessed[0]
            must_keep = [pivot]
            need = max(0, num_missing - len(must_keep))

            new_guessed, _info_p = greedy_fill(
                preserved=preserved_list,
                must_keep=must_keep,
                need=need,
                S_main=S_main,
                S_models=S_models,
                V_pool=V_pool,
                node_map=node_map,
                K=K,
                method=method,
                target_missing=target_missing,
                trial_idx=trial_idx,
                plot_gap_vs_rank=plot_gap_vs_rank,
                plot_gap_topN=plot_gap_topN,
                labels=model_labels,
            )

            new_completed = tuple(list(preserved_list) + new_guessed)
            new_score = score_edge(new_completed, S_last, node_map, method=method)

            prev = candidates_map.get(new_completed)
            if (prev is None) or (new_score > prev["score"]):
                candidates_map[new_completed] = {
                    "guessed": list(new_guessed),
                    "score": new_score,
                    "pass": p,
                    "pivot": pivot,
                }

            improved = new_score > best_score
            if improved:
                guessed = list(new_guessed)
                completed = new_completed
                best_score = new_score
                no_improve_passes = 0
            else:
                no_improve_passes += 1

            if report_trace:
                trace.append({
                    "pass": p,
                    "pivot": pivot,
                    "completed": new_completed,
                    "score": new_score,
                    "accepted": bool(improved),
                })

            if early_stop and no_improve_passes >= patience:
                break

        if not candidates_map:
            continue

        # 3.5) Expand around the BEST candidate with 1-swap neighbors
        if len(candidates_map) < topN:
            add_one_swap_neighbors(
                preserved_list=preserved_list,
                guessed_ref=guessed,
                candidates_map=candidates_map,
                S_last=S_last,
                node_map=node_map,
                V_pool=V_pool,
                topN=topN,
                one_swap_cap=one_swap_cap,
                method=method,
            )

        # 4) Build Top-N candidates list, sorted by final MAIN score
        items = sorted(
            candidates_map.items(),
            key=lambda kv: kv[1]["score"],
            reverse=True,
        )
        top_items = items[:max(1, topN)]

        top_candidates = []
        for rank, (comp_tup, info) in enumerate(top_items, start=1):
            guessed_r = list(info["guessed"])
            score_r = float(info["score"])
            correct_r = tuple(g for g in guessed_r if g in target_missing)
            correct_count_r = len(correct_r)
            denom_r = len(target_missing)
            correct_ratio_r = (correct_count_r / denom_r) if denom_r > 0 else 1.0

            top_candidates.append({
                "rank": rank,
                "guessed": guessed_r,
                "completed": comp_tup,
                "score": score_r,
                "correct": correct_r,
                "correct_count": int(correct_count_r),
                "correct_ratio": float(correct_ratio_r),
                "pass": info["pass"],
                "pivot": info["pivot"],
            })

        # The best candidate = rank 1
        best_cand = top_candidates[0]
        guessed_best = best_cand["guessed"]
        completed_best = best_cand["completed"]
        best_score = best_cand["score"]
        correct_best = best_cand["correct"]
        correct_count_best = best_cand["correct_count"]
        correct_ratio_best = best_cand["correct_ratio"]

        # 5) Deduplication across trials based on BEST candidate
        if dedupe_by == "set":
            dedup_key = (frozenset(preserved_list), frozenset(guessed_best))
        elif dedupe_by == "ordered":
            dedup_key = (tuple(preserved_list), tuple(guessed_best))
        else:
            raise ValueError("dedupe_by must be 'set' or 'ordered'.")

        if dedup_key in seen:
            num_duplicates_skipped += 1
            continue
        seen.add(dedup_key)

        # 6) Store trial record
        trials_out.append({
            "trial_number": trial_idx,
            "preserved": tuple(preserved_list),
            "target_missing": tuple(target_missing),

            # best candidate (for backward compatibility)
            "guessed":   list(guessed_best),
            "completed": completed_best,
            "score":     best_score,
            "correct":   correct_best,
            "correct_count": int(correct_count_best),
            "correct_ratio": float(correct_ratio_best),

            # list of top-N candidates
            "candidates_topN": top_candidates,

            **({"trace": trace} if report_trace else {}),
        })

    return trials_out, num_duplicates_skipped


def guess_neighbors_likehood_topN_compare_to_investigate(
    Em,
    S_steps,
    Vpool,
    node_map,
    trial,
    K,
    alpha=0.5,
    seed=42,
    n_passes=5,
    pivot_strategy="cycle",   # "cycle" or "first"
    early_stop=True,
    patience=1,
    report_trace=True,
    dedupe_by="set",          # "set" (order-independent) or "ordered"
    *,
    metascore_model=None,     # kept for compatibility but not used for ranking here
    method: str = "js_generalized",
    topN: int = 500,           # number of top candidates to keep per trial
    one_swap_cap: int = 1000, # max number of extra 1-swap neighbors to generate
    plot_gap_vs_rank: bool = False,  # produce gap-vs-rank plots at each step
    plot_gap_topN: int = 500,         # plot top-N candidates by raw score
    S_steps_list=None,               # NEW: list of S_steps for multiple curves (first = main)
    model_labels=None,               # NEW: labels for curves (same length as S_steps_list)
):
    """
    Greedy guessing with refinement + Top-N storage + OPTIONAL plotting of
    average multi-K score gaps vs rank (by raw MAIN score) at each completion step.

    NEW:
      - Can take multiple walk families via `S_steps_list` (e.g. [Clique, Hyperwalk])
        and plot one gap-vs-rank curve per model.
      - The FIRST model in S_steps_list is treated as the MAIN model and is used
        for greedy selection and final scoring.

    Plotting behaviour when plot_gap_vs_rank=True:
      - At each greedy step t, we:
          * compute raw single-K scores with MAIN model:
                S_curr = S_main[min(t, K-1)]
          * compute scores across k=1..K and the average absolute gap
            between consecutive steps for EACH model in S_models,
          * rank candidates by raw MAIN score at S_curr,
          * plot (rank, avg_gap_model) for top `plot_gap_topN` candidates,
          * highlight candidates whose node ∈ target_missing using the MAIN curve.
    """
    import random
    import numpy as np

    rng = random.Random(seed)

    # ------------ Prepare list of models ------------
    # S_main: walk used for greedy ranking & final scoring
    # S_models: list of S_steps used for gap computation / plotting
    if S_steps_list is None:
        S_main = S_steps
        S_models = [S_steps]
    else:
        # assume S_steps_list[0] is the main model
        S_models = list(S_steps_list)
        if len(S_models) == 0:
            S_main = S_steps
            S_models = [S_steps]
        else:
            S_main = S_models[0]

    # labels for curves
    if model_labels is None:
        model_labels = [f"Model-{i+1}" for i in range(len(S_models))]
    else:
        # pad or trim to match number of models
        if len(model_labels) < len(S_models):
            model_labels = list(model_labels) + [
                f"Model-{i+1}" for i in range(len(model_labels), len(S_models))
            ]
        elif len(model_labels) > len(S_models):
            model_labels = list(model_labels[:len(S_models)])

    # ---------- Helper: gap vs rank plotting for MULTI-model ----------
    def _plot_gap_vs_rank_multi(
        scores_raw,
        gaps_list,
        candidates,
        target_missing,
        t,
        trial_idx,
        topN_plot: int,
        labels,
    ):
        """
        Plot avg gap vs rank (by MAIN raw score) for candidates at step t
        for multiple models.

        - scores_raw: array of raw MAIN scores (used for ranking)
        - gaps_list: list of gap arrays, one per model (same length as candidates)
        - labels: list of labels for curves
        """
        try:
            import matplotlib.pyplot as plt
        except Exception:
            # If matplotlib isn't available, silently skip plotting
            return

        scores_raw = np.asarray(scores_raw, dtype=float)
        n = len(candidates)
        if n == 0 or scores_raw.size != n:
            return

        # sort by MAIN raw score (descending)
        order = np.argsort(-scores_raw)
        N = min(topN_plot, n)
        order = order[:N]

        ranks = np.arange(1, N + 1)

        plt.figure()

        # simple cycle of markers/linestyles
        marker_cycle = ["o", "x", "^", "s", "D"]
        style_cycle = ["-", "--", ":", "-.", "-"]

        for idx, gaps in enumerate(gaps_list):
            gaps = np.asarray(gaps, dtype=float)
            if gaps.size != n:
                continue
            gaps_sorted = gaps[order]

            marker = marker_cycle[idx % len(marker_cycle)]
            style = style_cycle[idx % len(style_cycle)]
            plt.plot(
                ranks,
                gaps_sorted,
                marker=marker,
                linestyle=style,
                label=labels[idx],
            )

        # Highlight true possibilities on the MAIN curve (index 0)
        if target_missing is not None and len(gaps_list) > 0:
            gaps_main = np.asarray(gaps_list[0], dtype=float)
            if gaps_main.size == n:
                gaps_main_sorted = gaps_main[order]
                tm_set = set(target_missing)
                idx_true = [
                    i for i, idx in enumerate(order)
                    if candidates[idx] in tm_set
                ]
                if idx_true:
                    plt.scatter(
                        ranks[idx_true],
                        gaps_main_sorted[idx_true],
                        s=80,
                        facecolors="none",
                        edgecolors="red",
                        linewidths=2,
                        label="true missing nodes",
                    )

        plt.xlabel("Candidate rank (by MAIN raw score at this step)")
        plt.ylabel("Avg |Δscore| across K")
        plt.title(f"Gap vs rank (trial={trial_idx}, step t={t})")
        plt.grid(True, alpha=0.3)
        plt.legend()
        plt.tight_layout()
        plt.show()

    # ---------- Greedy tiny completion (one pass) ----------
    def greedy_fill(
        preserved,
        must_keep,
        need,
        S_main,
        S_models,
        V_pool,
        node_map,
        K,
        method: str,
        *,
        target_missing=None,
        trial_idx: int = 0,
        plot_gap_vs_rank: bool = False,
        plot_gap_topN: int = 50,
        labels=None,
    ):
        """
        Greedy fill using *MAIN model raw single-K scores* for selection:

            S_curr = S_main[min(t, K-1)]
            scores_raw = compute_hyperedge_scores(... on S_curr ...)

        Additionally, for diagnostics & plotting:
          - for each candidate edge, and for each model in S_models:
                compute scores s_k for k=1..K
                compute avg gap = mean |s_k - s_{k-1}| over k=2..K
          - if plot_gap_vs_rank=True, plot gap vs rank (by MAIN scores_raw),
            highlighting candidates whose node ∈ target_missing.
        """
        import numpy as np

        chosen = list(must_keep)
        used = set(preserved) | set(must_keep)

        n_models = len(S_models)
        if labels is None:
            _labels = [f"Model-{i+1}" for i in range(n_models)]
        else:
            _labels = labels

        for t in range(need):
            candidates = [j for j in V_pool if j not in used]
            if not candidates:
                break

            # Build candidate tiny edges
            edges = [preserved + chosen + [j] for j in candidates]

            # --- MAIN model: ORIGINAL single-K scoring ---
            S_curr = S_main[min(t, K - 1)]
            scored_curr = compute_hyperedge_scores(
                edges, S_curr, node_map, methods=[method]
            )
            scores_raw = np.asarray(scored_curr[method], dtype=float)

            # --- Multi-K scores & gaps for EACH model ---
            gaps_list = []
            for m_idx, S_model in enumerate(S_models):
                K_eff = min(K, len(S_model))
                if K_eff <= 0:
                    gaps_m = np.zeros(len(candidates), dtype=float)
                else:
                    all_scores_m = []
                    for k_idx in range(K_eff):
                        S_k = S_model[k_idx]
                        scored_k = compute_hyperedge_scores(
                            edges, S_k, node_map, methods=[method]
                        )
                        arr_k = np.asarray(scored_k[method], dtype=float)
                        if arr_k.size == 0:
                            # fallback: treat as very bad
                            arr_k = np.full(len(candidates), -np.inf, dtype=float)
                        all_scores_m.append(arr_k)
                    all_scores_m = np.stack(all_scores_m, axis=1)  # (n_candidates, K_eff)

                    if K_eff == 1:
                        gaps_m = np.zeros(len(candidates), dtype=float)
                    else:
                        diffs_m = np.abs(np.diff(all_scores_m, axis=1))  # |s2-s1|, ...
                        gaps_m = np.mean(diffs_m, axis=1)               # avg gap per candidate
                gaps_list.append(gaps_m)

            # --- Plot: gaps vs rank (by MAIN raw score) ---
            if plot_gap_vs_rank:
                _plot_gap_vs_rank_multi(
                    scores_raw=scores_raw,
                    gaps_list=gaps_list,
                    candidates=candidates,
                    target_missing=target_missing,
                    t=t,
                    trial_idx=trial_idx,
                    topN_plot=plot_gap_topN,
                    labels=_labels,
                )

            # --- Selection: BEST candidate by MAIN raw score ---
            if scores_raw.size == 0:
                break
            best_idx = int(np.argmax(scores_raw))
            best_j = candidates[best_idx]

            chosen.append(best_j)
            used.add(best_j)

        # You didn't need per-step info for output, so we just return chosen
        return chosen, {}

    # ---------- Safe final edge scoring (last-step raw score using MAIN) ----------
    def score_edge(nodes_tuple, S_last, node_map, method: str = "js_generalized"):
        import numpy as np
        if not nodes_tuple:
            return float("-inf")
        scored_final = compute_hyperedge_scores(
            [list(nodes_tuple)], S_last, node_map, methods=[method]
        )
        scores = np.asarray(scored_final[method], dtype=float)
        if scores.size == 0:
            return float("-inf")
        return float(scores[0])

    # ---------- 1-swap neighbor expansion ----------
    def add_one_swap_neighbors(
        preserved_list,
        guessed_ref,
        candidates_map,
        S_last,
        node_map,
        V_pool,
        topN,
        one_swap_cap,
        method: str = "js_generalized",
    ):
        """
        From a reference guessed list (guessed_ref), generate up to
        `one_swap_cap` new candidates by 1-swap and add them to candidates_map.
        """
        generated = 0
        base_preserved = list(preserved_list)
        base_preserved_set = set(base_preserved)

        if not guessed_ref:
            return

        for pos in range(len(guessed_ref)):
            base_guessed = list(guessed_ref)
            used_fixed = base_preserved_set | set(base_guessed)

            for alt in V_pool:
                if alt in used_fixed:
                    continue

                new_guessed = list(base_guessed)
                old_node = new_guessed[pos]
                if alt == old_node:
                    continue
                new_guessed[pos] = alt

                if len(set(new_guessed)) != len(new_guessed):
                    continue

                new_completed = tuple(base_preserved + new_guessed)
                if new_completed in candidates_map:
                    continue

                new_score = score_edge(new_completed, S_last, node_map, method=method)
                candidates_map[new_completed] = {
                    "guessed": new_guessed,
                    "score": new_score,
                    "pass": -1,     # generated by 1-swap expansion
                    "pivot": None,
                }

                generated += 1
                if len(candidates_map) >= topN or generated >= one_swap_cap:
                    return

    # ---------- Normalize inputs ----------
    Em_list = list(Em)             # nodes of the true hyperedge
    V_pool  = sorted(set(Vpool))   # stable tie-breaking

    m = len(Em_list)
    if m == 0:
        return [], 0

    num_preserve = max(1, int(alpha * m))
    num_missing  = m - num_preserve
    if num_missing <= 0:
        raise ValueError("alpha is too high; no nodes left to guess.")

    # last-step MAIN matrix for scoring
    S_last = S_main[-1]
    trials_out = []

    # Dedup across trials based on best candidate
    seen = set()
    num_duplicates_skipped = 0

    if pivot_strategy not in ("cycle", "first"):
        raise ValueError("pivot_strategy must be 'cycle' or 'first'.")

    # ---------- Main trials loop ----------
    for trial_idx in range(trial):
        # 1) Sample preserved subset
        preserved_list = rng.sample(Em_list, num_preserve)
        target_missing = [x for x in Em_list if x not in preserved_list]

        # ALL completed candidates for this trial
        candidates_map = {}  # completed -> {"guessed": [...], "score": float, "pass": int, "pivot": node or None}

        # 2) Initial greedy completion
        guessed, _info0 = greedy_fill(
            preserved=preserved_list,
            must_keep=[],
            need=num_missing,
            S_main=S_main,
            S_models=S_models,
            V_pool=V_pool,
            node_map=node_map,
            K=K,
            method=method,
            target_missing=target_missing,
            trial_idx=trial_idx,
            plot_gap_vs_rank=plot_gap_vs_rank,
            plot_gap_topN=plot_gap_topN,
            labels=model_labels,
        )

        completed = tuple(list(preserved_list) + guessed)
        best_score = score_edge(completed, S_last, node_map, method=method)

        candidates_map[completed] = {
            "guessed": list(guessed),
            "score": best_score,
            "pass": 0,
            "pivot": None,
        }

        trace = []
        if report_trace:
            trace.append({
                "pass": 0,
                "pivot": None,
                "completed": completed,
                "score": best_score,
            })

        # 3) Refinement passes
        no_improve_passes = 0

        for p in range(1, n_passes + 1):
            if not guessed:
                break

            pivot = guessed[(p - 1) % len(guessed)] if pivot_strategy == "cycle" else guessed[0]
            must_keep = [pivot]
            need = max(0, num_missing - len(must_keep))

            new_guessed, _info_p = greedy_fill(
                preserved=preserved_list,
                must_keep=must_keep,
                need=need,
                S_main=S_main,
                S_models=S_models,
                V_pool=V_pool,
                node_map=node_map,
                K=K,
                method=method,
                target_missing=target_missing,
                trial_idx=trial_idx,
                plot_gap_vs_rank=plot_gap_vs_rank,
                plot_gap_topN=plot_gap_topN,
                labels=model_labels,
            )

            new_completed = tuple(list(preserved_list) + new_guessed)
            new_score = score_edge(new_completed, S_last, node_map, method=method)

            prev = candidates_map.get(new_completed)
            if (prev is None) or (new_score > prev["score"]):
                candidates_map[new_completed] = {
                    "guessed": list(new_guessed),
                    "score": new_score,
                    "pass": p,
                    "pivot": pivot,
                }

            improved = new_score > best_score
            if improved:
                guessed = list(new_guessed)
                completed = new_completed
                best_score = new_score
                no_improve_passes = 0
            else:
                no_improve_passes += 1

            if report_trace:
                trace.append({
                    "pass": p,
                    "pivot": pivot,
                    "completed": new_completed,
                    "score": new_score,
                    "accepted": bool(improved),
                })

            if early_stop and no_improve_passes >= patience:
                break

        if not candidates_map:
            continue

        # 3.5) Expand around the BEST candidate with 1-swap neighbors
        if len(candidates_map) < topN:
            add_one_swap_neighbors(
                preserved_list=preserved_list,
                guessed_ref=guessed,
                candidates_map=candidates_map,
                S_last=S_last,
                node_map=node_map,
                V_pool=V_pool,
                topN=topN,
                one_swap_cap=one_swap_cap,
                method=method,
            )

        # 4) Build Top-N candidates list, sorted by final MAIN score
        items = sorted(
            candidates_map.items(),
            key=lambda kv: kv[1]["score"],
            reverse=True,
        )
        top_items = items[:max(1, topN)]

        top_candidates = []
        for rank, (comp_tup, info) in enumerate(top_items, start=1):
            guessed_r = list(info["guessed"])
            score_r = float(info["score"])
            correct_r = tuple(g for g in guessed_r if g in target_missing)
            correct_count_r = len(correct_r)
            denom_r = len(target_missing)
            correct_ratio_r = (correct_count_r / denom_r) if denom_r > 0 else 1.0

            top_candidates.append({
                "rank": rank,
                "guessed": guessed_r,
                "completed": comp_tup,
                "score": score_r,
                "correct": correct_r,
                "correct_count": int(correct_count_r),
                "correct_ratio": float(correct_ratio_r),
                "pass": info["pass"],
                "pivot": info["pivot"],
            })

        # The best candidate = rank 1
        best_cand = top_candidates[0]
        guessed_best = best_cand["guessed"]
        completed_best = best_cand["completed"]
        best_score = best_cand["score"]
        correct_best = best_cand["correct"]
        correct_count_best = best_cand["correct_count"]
        correct_ratio_best = best_cand["correct_ratio"]

        # 5) Deduplication across trials based on BEST candidate
        if dedupe_by == "set":
            dedup_key = (frozenset(preserved_list), frozenset(guessed_best))
        elif dedupe_by == "ordered":
            dedup_key = (tuple(preserved_list), tuple(guessed_best))
        else:
            raise ValueError("dedupe_by must be 'set' or 'ordered'.")

        if dedup_key in seen:
            num_duplicates_skipped += 1
            continue
        seen.add(dedup_key)

        # 6) Store trial record
        trials_out.append({
            "trial_number": trial_idx,
            "preserved": tuple(preserved_list),
            "target_missing": tuple(target_missing),

            # best candidate (for backward compatibility)
            "guessed":   list(guessed_best),
            "completed": completed_best,
            "score":     best_score,
            "correct":   correct_best,
            "correct_count": int(correct_count_best),
            "correct_ratio": float(correct_ratio_best),

            # NEW: list of top-N candidates
            "candidates_topN": top_candidates,

            **({"trace": trace} if report_trace else {}),
        })

    return trials_out, num_duplicates_skipped


def plot_topN_stability_over_K_for_models_old(
    Em,
    S_steps_models,
    Vpool,
    node_map,
    *,
    N_top: int = 10,
    alpha: float = 0.5,
    n_trials: int = 20,
    method: str = "js_generalized",
    labels=None,
    seed: int = 123,
    show_purity: bool = False,
):
    """
    For each model (e.g. Clique, Hyperwalk), measure how stable the Top-N
    candidate nodes are across walk lengths K.

    For each trial:
      - Randomly split Em into preserved T and missing_true (alpha controls |T|).
      - Candidate nodes = Vpool \ T.
      - For each model m and each walk length k:
          * Score tiny edges T ∪ {j} for all candidates j using S_steps_models[m][k-1].
          * Take Top-N nodes (by score) → TopN_k.
      - For each model m, and for each K:
          * Compute intersection I_K = ⋂_{k<=K} TopN_k.
          * Stability_K = |I_K| / N_top.
          * (Optionally) purity of TopN_k and I_K w.r.t true missing nodes.

    Then:
      - Average Stability_K over trials for each model.
      - Plot Stability_K vs K (one curve per model).

    Parameters
    ----------
    Em : iterable
        True hyperedge nodes (e.g. list of nodes in that edge).
    S_steps_models : list of sequences
        [S_steps_clique, S_steps_hyper, ...],
        where each S_steps is a sequence of score/transition matrices,
        S_steps[k_idx] is used for walk length k = k_idx+1.
    Vpool : iterable
        Pool of candidate nodes (e.g. list(node_map.keys())).
    node_map : mapping
        Node -> matrix index for compute_hyperedge_scores.
    N_top : int
        Top-N nodes per K to track.
    alpha : float
        Fraction of nodes in Em to preserve (used to define T).
    n_trials : int
        Number of random preserved/missing splits to average over.
    method : str
        Scoring method for compute_hyperedge_scores.
    labels : list of str or None
        Names for each model (e.g. ["Clique","Hyperwalk"]).
    seed : int
        Random seed.
    show_purity : bool
        If True, also produces a second figure with:
          - Top-N purity over K (fraction of Top-N that are true nodes),
          - Intersection purity over K (fraction of persistent nodes that are true).

    Returns
    -------
    results : dict
        {
          "K_values": [1,2,...,K_max],
          "stability": {
             model_label: [stab_K1, stab_K2, ...],
             ...
          },
          "topN_purity": { ... },          # only if show_purity=True
          "intersection_purity": { ... },  # only if show_purity=True
        }
    """
    import random
    import numpy as np

    try:
        import matplotlib.pyplot as plt
    except Exception:
        plt = None  # plotting will be skipped if matplotlib is unavailable

    rng = random.Random(seed)

    # --- normalize models and labels ---
    S_models = list(S_steps_models)
    n_models = len(S_models)
    if n_models == 0:
        raise ValueError("S_steps_models must contain at least one model (Clique/Hyper...).")

    if labels is None:
        labels = [f"Model-{i+1}" for i in range(n_models)]
    else:
        labels = list(labels)
        if len(labels) < n_models:
            labels += [f"Model-{i+1}" for i in range(len(labels), n_models)]
        elif len(labels) > n_models:
            labels = labels[:n_models]

    # assume all models have same K_max; otherwise use min length
    K_max = min(len(S) for S in S_models)
    if K_max == 0:
        raise ValueError("Each S_steps model must have at least one step (K >= 1).")

    Em_list = list(Em)
    m = len(Em_list)
    if m < 2:
        raise ValueError("Em must contain at least 2 nodes to define preserved/missing sets.")

    Vpool = list(Vpool)

    num_preserve = max(1, int(alpha * m))
    num_preserve = min(num_preserve, m - 1)  # ensure at least one missing
    num_missing = m - num_preserve

    # storage: model -> list over K: list of values across trials
    stability_values = {
        lbl: [[] for _ in range(K_max)] for lbl in labels
    }
    purity_topN_values = {
        lbl: [[] for _ in range(K_max)] for lbl in labels
    }
    purity_intersection_values = {
        lbl: [[] for _ in range(K_max)] for lbl in labels
    }

    # ---------- main trials loop ----------
    for trial_idx in range(n_trials):
        # random preserved/missing split
        preserved = rng.sample(Em_list, num_preserve)
        preserved_set = set(preserved)
        missing_true = [u for u in Em_list if u not in preserved_set]
        missing_true_set = set(missing_true)

        # candidate nodes = Vpool \ preserved
        candidates = [j for j in Vpool if j not in preserved_set]
        if not candidates or not missing_true:
            continue

        # For each model, we collect TopN_k sets over k = 1..K_max
        for model_idx, (S_steps, label) in enumerate(zip(S_models, labels)):
            # list of sets: TopN_k for each k
            topN_sets = []

            for k_idx in range(K_max):
                S_k = S_steps[k_idx]        # matrix for walk length k = k_idx+1
                edges = [preserved + [j] for j in candidates]

                scored = compute_hyperedge_scores(
                    edges, S_k, node_map, methods=[method]
                )
                scores = np.asarray(scored[method], dtype=float)
                if scores.size == 0:
                    # treat as all equal / bad; then TopN is arbitrary subset
                    order = np.arange(len(candidates))
                else:
                    order = np.argsort(-scores)

                N = min(N_top, len(candidates))
                order = order[:N]
                top_nodes_k = {candidates[i] for i in order}
                topN_sets.append(top_nodes_k)

                # purity of TopN at this K
                if show_purity:
                    if N > 0:
                        purity_top = len(top_nodes_k & missing_true_set) / float(N)
                    else:
                        purity_top = 0.0
                    purity_topN_values[label][k_idx].append(purity_top)

            # now compute intersection stability over K
            if not topN_sets:
                continue

            intersect_set = set(topN_sets[0])
            for k_idx in range(K_max):
                if k_idx > 0:
                    intersect_set &= topN_sets[k_idx]

                # stability_K = |intersection up to K| / N_top
                N = min(N_top, len(candidates))
                if N > 0:
                    stab = len(intersect_set) / float(N)
                else:
                    stab = 0.0
                stability_values[label][k_idx].append(stab)

                # intersection purity at this K
                if show_purity:
                    if len(intersect_set) > 0:
                        purity_int = len(intersect_set & missing_true_set) / float(len(intersect_set))
                    else:
                        purity_int = 0.0
                    purity_intersection_values[label][k_idx].append(purity_int)

    K_values = list(range(1, K_max + 1))

    # ---------- aggregate & plot ----------
    results = {"K_values": K_values, "stability": {},}

    if plt is not None:
        plt.figure()
    for label in labels:
        arr = np.array([
            np.mean(stability_values[label][k_idx]) if stability_values[label][k_idx] else 0.0
            for k_idx in range(K_max)
        ], dtype=float)
        results["stability"][label] = arr.tolist()

        if plt is not None:
            plt.plot(K_values, arr, marker="o", label=label)

    if plt is not None:
        plt.xlabel("Walk length K")
        plt.ylabel(f"Intersection size / Top-{N_top}")
        plt.title(f"Top-{N_top} stability across K")
        plt.grid(True, alpha=0.3)
        plt.legend()
        plt.tight_layout()
        plt.show()

    if show_purity:
        results["topN_purity"] = {}
        results["intersection_purity"] = {}

        # Top-N purity figure
        if plt is not None:
            plt.figure()
        for label in labels:
            arr_top = np.array([
                np.mean(purity_topN_values[label][k_idx]) if purity_topN_values[label][k_idx] else 0.0
                for k_idx in range(K_max)
            ], dtype=float)
            results["topN_purity"][label] = arr_top.tolist()
            if plt is not None:
                plt.plot(K_values, arr_top, marker="o", label=label)

        if plt is not None:
            plt.xlabel("Walk length K")
            plt.ylabel(f"Fraction of true nodes in Top-{N_top}")
            plt.title(f"Top-{N_top} true-node purity across K")
            plt.grid(True, alpha=0.3)
            plt.legend()
            plt.tight_layout()
            plt.show()

        # Intersection purity figure
        if plt is not None:
            plt.figure()
        for label in labels:
            arr_int = np.array([
                np.mean(purity_intersection_values[label][k_idx]) if purity_intersection_values[label][k_idx] else 0.0
                for k_idx in range(K_max)
            ], dtype=float)
            results["intersection_purity"][label] = arr_int.tolist()
            if plt is not None:
                plt.plot(K_values, arr_int, marker="o", label=label)

        if plt is not None:
            plt.xlabel("Walk length K")
            plt.ylabel("Fraction of true nodes in persistent set")
            plt.title(f"Persistent Top-{N_top} true-node purity across K")
            plt.grid(True, alpha=0.3)
            plt.legend()
            plt.tight_layout()
            plt.show()

    return results
from typing import Any, Mapping, Iterable, Sequence
from typing import Any, Dict, Iterable, Mapping, Optional, Sequence, Tuple
import numpy as np

def plot_topN_stability_over_K_for_models(
    Em,
    S_steps_models,
    Vpool,
    node_map,
    *,
    N_top: int = 10,
    alpha: float = 0.5,
    n_trials: int = 20,
    method: str = "js_generalized",
    labels=None,
    seed: int = 123,
    show_purity: bool = True,

    # one or many of: "topN" | "intersection" | "consecutive"
    common_nodes_source=("topN",),
    only_true_common: bool = False,
    do_plots: bool = True,
    max_common_nodes_to_plot: int = 50,

    # K-range controls (1-based inclusive)
    intersection_range=None,          # tuple (Kmin,Kmax) or iterable of K’s
    topN_range=None,                  # tuple/iterable -> limits Top-N(K) counting/pools
    consecutive_range=None,           # tuple/iterable -> limits K→K+1 transitions

    # subset-level / Apriori-style analysis
    analyze_subsets: bool = False,
    subset_size=None,
    subset_N_limit=None,
    max_common_subsets_to_plot: int = 50,

    # combinations inside the consecutive-stable pool
    size_comb=None,
    max_common_combos_to_plot: int = 50,

    # Re-ranked Top-N (built from Top-N bar pools by default)
    do_rerank_plots: bool = True,
    rerank_sources=("topN","consecutive","intersection"),
    rerank_normalize: str = "minmax",
    rerank_agg: str = "mean",
    rerank_topN=None,
    rerank_pool_from_bars: bool = True,
    K_use_rerank_scores=None,    # iterable of K (1-based) or None=all

    # Restrictive Top-N (compute Top-N by *frequency* over K, then remove overlaps)
    do_restrictive_plots: bool = True,
    restrictive_sources=("topN","consecutive","intersection"),
    restrictive_K_range=None,   # (Kmin,Kmax)
    restrictive_topN=None,
    restrictive_pool_from_bars: bool = True,
):
    """
    Adds `topN_range` and `consecutive_range` (like `intersection_range`):
      - topN_range: only counts/uses Top-N lists for K in this range
      - consecutive_range: only counts K→K+1 transitions where both K and K+1 are inside the range

    IMPORTANT (as requested):
      Restrictive_* computes Top-N *by frequency of appearance across K* (exactly
      like the blue bar chart) — both for the FULL range and the RESTRICTIVE range —
      then removes nodes that appear in the restrictive Top-N from the full-range Top-N.

    Returns includes:
      results['range_used'] = {'topN': [...], 'consecutive': [...], 'intersection': [...]}
      results['restrictive_topN'][label][src_key] = {
          'top_full': [{'node', 'value', 'is_true'}...],       # value = frequency in [0,1]
          'top_restrictive': [...],
          'kept': [...],
          'restrictive_K_range_used': (Kmin,Kmax),
          'N_used': N,
          'source': 'topN'|'consecutive'|'intersection',
          'rank_mode': 'freq'
      }
      results['reranked_topN'] ... (unchanged from your previous version)
    """
    import random
    from collections import Counter, defaultdict
    from itertools import combinations
    import numpy as np
    try:
        import matplotlib.pyplot as plt
        from matplotlib.patches import Patch
    except Exception:
        plt = None
        Patch = None

    # ---------------- helpers ----------------
    def _resolve_k_indices(K_max: int, K_range):
        """
        Return sorted 0-based indices selected by K_range.
        - None => all K
        - (Kmin,Kmax) => inclusive
        - iterable of K (1-based) => filter to [1..K_max]
        """
        if K_range is None:
            return list(range(K_max))
        if isinstance(K_range, tuple) and len(K_range) == 2:
            kmin, kmax = int(K_range[0]), int(K_range[1])
            kmin = max(1, kmin); kmax = min(K_max, kmax)
            if kmin > kmax: return []
            return [k-1 for k in range(kmin, kmax+1)]
        # iterable
        ks = sorted({int(k) for k in K_range if 1 <= int(k) <= K_max})
        return [k-1 for k in ks]

    def _src_key(s):
        s = str(s).lower()
        return "topn" if s in {"topn","top-n","top_n","top n"} else s

    def _pretty_src(s):
        return "topN" if s == "topn" else s

    # Build Top-N “sets per K” exactly like the bar charts do, respecting K-index list
    def _topN_sets_for_range(results, model_label, source_key, k_index_list):
        sets_by_k = []
        if source_key == "topn":
            for i in k_index_list:
                K = i + 1
                lst = results["topN_nodes"][model_label].get(K, [])
                sets_by_k.append(set(lst[0]) if lst else set())
        elif source_key == "consecutive":
            # First collect each K’s Top-N set, then intersect consecutive ones
            tmp = []
            for i in k_index_list:
                K = i + 1
                lst = results["topN_nodes"][model_label].get(K, [])
                tmp.append(set(lst[0]) if lst else set())
            for i in range(len(tmp) - 1):
                if ((i in k_index_list) and (i+1 in k_index_list)):
                    sets_by_k.append(tmp[i] & tmp[i+1])
        else:  # "intersection"
            sel = []
            for i in k_index_list:
                K = i + 1
                lst = results["topN_nodes"][model_label].get(K, [])
                sel.append(set(lst[0]) if lst else set())
            inter = set.intersection(*sel) if sel else set()
            sets_by_k = [inter]  # single set (same logic as bars)
        return sets_by_k

    # Rank nodes by frequency of appearance across the provided list of sets
    def _rank_by_freq(sets_by_k, N):
        c = Counter()
        for s in sets_by_k:
            c.update(s)
        total = float(len(sets_by_k)) if sets_by_k else 1.0
        items = [(n, c[n] / total) for n in c]     # frequency in [0,1]
        items.sort(key=lambda x: -x[1])
        return items[:N]

    rng = random.Random(seed)

    # normalize inputs
    S_models = list(Steps for Steps in S_steps_models)
    n_models = len(S_models)
    if n_models == 0:
        raise ValueError("S_steps_models must contain at least one model.")

    if labels is None:
        labels = [f"Model-{i+1}" for i in range(n_models)]
    else:
        labels = list(labels)
        if len(labels) < n_models:
            labels += [f"Model-{i+1}" for i in range(len(labels), n_models)]
        elif len(labels) > n_models:
            labels = labels[:n_models]

    K_max = min(len(S) for S in S_models)
    if K_max <= 0:
        raise ValueError("Each S_steps model must have K>=1.")

    # normalize source list
    if isinstance(common_nodes_source, str):
        sources = [_src_key(common_nodes_source)]
    else:
        sources = [_src_key(s) for s in common_nodes_source]
    valid = {"topn","intersection","consecutive"}
    for s in sources:
        if s not in valid:
            raise ValueError("sources must be among: 'topN','intersection','consecutive'.")

    # resolve K ranges (0-based indices) + pretty (1-based) lists
    k_idx_topn = _resolve_k_indices(K_max, topN_range)
    k_idx_cons = _resolve_k_indices(K_max, consecutive_range)
    k_idx_intr = _resolve_k_indices(K_max, intersection_range)

    K_vals = list(range(1, K_max+1))
    K_used_topn = [k+1 for k in k_idx_topn] if topN_range is not None else K_vals
    K_used_cons = [k+1 for k in k_idx_cons] if consecutive_range is not None else K_vals
    K_used_intr = [k+1 for k in k_idx_intr] if intersection_range is not None else K_vals

    # -------- prep data --------
    Em_list = list(Em)
    if len(Em_list) < 2:
        raise ValueError("Em must contain at least 2 nodes.")
    Em_set = set(Em_list)
    Vpool = list(Vpool)

    m = len(Em_list)
    num_preserve = max(1, int(alpha * m))
    num_preserve = min(num_preserve, m - 1)
    missing_size = m - num_preserve

    r_subset = None
    if analyze_subsets:
        r_subset = missing_size if subset_size is None else int(subset_size)
        if r_subset <= 0 or r_subset > missing_size:
            analyze_subsets = False
            r_subset = None
    subset_N_limit_eff = subset_N_limit if subset_N_limit is not None else N_top

    # -------- storage --------
    stability_values = {lbl: [[] for _ in range(K_max)] for lbl in labels}
    purity_topN_values = {lbl: [[] for _ in range(K_max)] for lbl in labels}
    purity_intersection_values = {lbl: [[] for _ in range(K_max)] for lbl in labels}
    hits_values = {lbl: [[] for _ in range(K_max)] for lbl in labels}

    common_node_counts = {src: {lbl: Counter() for lbl in labels} for src in sources}
    total_common_sets_per_model = {src: {lbl: 0 for lbl in labels} for src in sources}

    topN_nodes_raw = {lbl: [[] for _ in range(K_max)] for lbl in labels}
    topN_scores_raw = {lbl: [[] for _ in range(K_max)] for lbl in labels}

    from collections import Counter as Ctr
    transition_stays = {lbl: Ctr() for lbl in labels}
    transition_ops   = {lbl: Ctr() for lbl in labels}

    subset_counters = {lbl: Ctr() for lbl in labels}
    subset_transactions = {lbl: 0 for lbl in labels}
    true_subsets_per_label = {lbl: set() for lbl in labels}
    true_subset_hits_per_K = {lbl: [0] * K_max for lbl in labels}
    total_true_subsets_possible = 0

    missing_true_sets = []

    # -------- trials --------
    for _trial in range(n_trials):
        preserved = rng.sample(Em_list, num_preserve)
        preserved_set = set(preserved)
        missing_true = [u for u in Em_list if u not in preserved_set]
        missing_true_set = set(missing_true)
        missing_true_sets.append(missing_true_set)

        candidates = [j for j in Vpool if j not in preserved_set]
        if not candidates or not missing_true:
            continue

        if analyze_subsets and r_subset is not None and len(missing_true_set) >= r_subset:
            from itertools import combinations as _comb
            true_r_subsets_trial = [frozenset(c) for c in _comb(missing_true_set, r_subset)]
            for lbl in labels:
                true_subsets_per_label[lbl].update(true_r_subsets_trial)
            total_true_subsets_possible += len(true_r_subsets_trial)
        else:
            true_r_subsets_trial = []

        for S_steps, label in zip(S_models, labels):
            topN_sets = []

            for k_idx in range(K_max):
                S_k = S_steps[k_idx]
                edges = [preserved + [j] for j in candidates]
                scored = compute_hyperedge_scores(edges, S_k, node_map, methods=[method])
                scores = np.asarray(scored[method], dtype=float)

                # per-K min–max normalization
                if scores.size > 0:
                    smin = float(np.min(scores)); smax = float(np.max(scores))
                    rng_s = smax - smin
                    norm_scores = (scores - smin) / (rng_s + 1e-12) if rng_s > 0 else np.zeros_like(scores)
                else:
                    norm_scores = scores

                order = np.argsort(-scores) if scores.size else np.arange(len(candidates))
                N = min(N_top, len(candidates))
                order = order[:N]
                top_nodes_k_list = [candidates[i] for i in order]
                top_scores_k_list = [float(norm_scores[i]) for i in order]

                topN_nodes_raw[label][k_idx].append(top_nodes_k_list)
                topN_scores_raw[label][k_idx].append(top_scores_k_list)

                top_nodes_k = set(top_nodes_k_list)
                topN_sets.append(top_nodes_k)

                if show_purity:
                    purity_top = len(top_nodes_k & missing_true_set) / float(N) if N > 0 else 0.0
                    purity_topN_values[label][k_idx].append(purity_top)

                # subset mining (optional)
                if analyze_subsets and r_subset is not None and r_subset > 0 and true_r_subsets_trial:
                    subset_nodes = top_nodes_k_list[:min(subset_N_limit_eff, len(top_nodes_k_list))]
                    if len(subset_nodes) >= r_subset:
                        subset_transactions[label] += 1
                        seen_here = set()
                        for comb_nodes in combinations(subset_nodes, r_subset):
                            fcomb = frozenset(comb_nodes)
                            subset_counters[label][fcomb] += 1
                            if fcomb in true_r_subsets_trial:
                                seen_here.add(fcomb)
                        true_subset_hits_per_K[label][k_idx] += len(seen_here)

            if not topN_sets:
                continue

            # ---------- per-source counting with ranges ----------
            # consecutive: only transitions (k,k+1) with both in k_idx_cons
            if "consecutive" in sources and len(topN_sets) >= 2:
                cons_idx = k_idx_cons if consecutive_range is not None else list(range(K_max))
                cons_pairs = [(i, i+1) for i in cons_idx if (i+1) in cons_idx and i+1 < len(topN_sets)]
                for (i, j) in cons_pairs:
                    prev = topN_sets[i]
                    curr = topN_sets[j]
                    survivors = prev & curr
                    for node in prev: transition_ops[label][node] += 1
                    for node in survivors: transition_stays[label][node] += 1

                    nodes_iter = survivors if not only_true_common else {n for n in survivors if n in Em_set}
                    for node in nodes_iter:
                        common_node_counts["consecutive"][label][node] += 1
                    total_common_sets_per_model["consecutive"][label] += 1  # denominator = #valid transitions

            # topN: only K in k_idx_topn
            if "topn" in sources:
                tn_idx = k_idx_topn if topN_range is not None else list(range(K_max))
                for i in tn_idx:
                    if i >= len(topN_sets): break
                    top_nodes_k = topN_sets[i]
                    nodes_iter = top_nodes_k if not only_true_common else {n for n in top_nodes_k if n in Em_set}
                    for node in nodes_iter:
                        common_node_counts["topn"][label][node] += 1
                    total_common_sets_per_model["topn"][label] += 1

            # intersection: ⋂ over selected K’s (once per trial)
            if "intersection" in sources:
                intr_idx = k_idx_intr if intersection_range is not None else list(range(K_max))
                sets_sel = [topN_sets[i] for i in intr_idx if 0 <= i < len(topN_sets)]
                inter = set.intersection(*sets_sel) if sets_sel else set()
                if inter:
                    nodes_iter = inter if not only_true_common else {n for n in inter if n in Em_set}
                    for node in nodes_iter:
                        common_node_counts["intersection"][label][node] += 1
                total_common_sets_per_model["intersection"][label] += 1

            # ---------- stability C_K = TopN_1 ∩ TopN_K (unchanged) ----------
            base_set = topN_sets[0]
            for k_idx in range(K_max):
                current_set = topN_sets[k_idx]
                common_set = base_set & current_set
                N = min(N_top, len(candidates))
                stab = len(common_set) / float(N) if N > 0 else 0.0
                stability_values[label][k_idx].append(stab)

                correct = len(common_set & missing_true_set)
                hits_values[label][k_idx].append(correct)

                if show_purity:
                    purity_int = (len(common_set & missing_true_set) / float(len(common_set))) if len(common_set) > 0 else 0.0
                    purity_intersection_values[label][k_idx].append(purity_int)

    # -------- aggregate & plots --------
    results = {
        "K_values": K_vals,
        "stability": {},
        "persistent_hits": {},
        "topN_nodes": {},
        "missing_true_sets": missing_true_sets,
        "common_nodes": {},
        "intersection_range_used": K_used_intr,  # backward compat
        "reranked_topN": {},     # model -> src -> list[{node,score,is_true}]
        "by_source": {},         # compact per-model per-source view
        "range_used": {          # explicit ranges for all sources (1-based)
            "topN": K_used_topn,
            "consecutive": K_used_cons,
            "intersection": K_used_intr,
        },
    }

    # Stability curve
    if do_plots and plt is not None:
        plt.figure()
    for label in labels:
        arr = np.array([
            np.mean(stability_values[label][k_idx]) if stability_values[label][k_idx] else 0.0
            for k_idx in range(K_max)
        ], dtype=float)
        results["stability"][label] = arr.tolist()
        results["topN_nodes"][label] = {K_vals[k_idx]: topN_nodes_raw[label][k_idx] for k_idx in range(K_max)}
        if do_plots and plt is not None:
            plt.plot(K_vals, arr, marker="o", label=label)
    if do_plots and plt is not None:
        plt.xlabel("Walk length K")
        plt.ylabel(f"|Top-{N_top}(1) ∩ Top-{N_top}(K)| / Top-{N_top}")
        plt.title(f"Top-{N_top} stability between K=1 and K")
        plt.grid(True, alpha=0.3)
        plt.legend()
        plt.tight_layout()
        plt.show()

    # Correct guesses curve
    if do_plots and plt is not None:
        plt.figure()
    for label in labels:
        arr_hits = np.array([
            np.mean(hits_values[label][k_idx]) if hits_values[label][k_idx] else 0.0
            for k_idx in range(K_max)
        ], dtype=float)
        results["persistent_hits"][label] = arr_hits.tolist()
        if do_plots and plt is not None:
            plt.plot(K_vals, arr_hits, marker="o", label=label)
    if do_plots and plt is not None:
        plt.xlabel("Walk length K")
        plt.ylabel("# correctly guessed nodes in common Top-N")
        plt.title(f"Correct guesses from nodes stable between K=1 and K (Top-{N_top})")
        plt.grid(True, alpha=0.3)
        plt.legend()
        plt.tight_layout()
        plt.show()

    # ---------- Per-source bar data + (optional) plot ----------
    def _title_for_src(src):
        if src == "topn":
            return f"Top-N(K) — K∈{results['range_used']['topN']}"
        if src == "consecutive":
            return f"Consecutive K→K+1 — K∈{results['range_used']['consecutive']}"
        return f"Intersection — K∈{results['range_used']['intersection']}"

    for src in sources:
        results["common_nodes"][src] = {}
        for label in labels:
            counter = common_node_counts[src][label]
            if not counter:
                results["common_nodes"][src][label] = []
                continue
            denom = max(1, total_common_sets_per_model[src][label])
            most_common = counter.most_common(max_common_nodes_to_plot)
            nodes = [n for (n, _) in most_common]
            counts = np.array([c for (_, c) in most_common], dtype=float)
            freqs = counts / float(denom)
            is_true_flags = [n in Em_set for n in nodes]

            items = [
                {"node": nodes[i], "count": int(counts[i]), "freq": float(freqs[i]), "is_true": bool(is_true_flags[i])}
                for i in range(len(nodes))
            ]
            results["common_nodes"][src][label] = items

            if do_plots and plt is not None and max_common_nodes_to_plot > 0:
                x = np.arange(len(nodes))
                colors = ["tab:orange" if t else "tab:blue" for t in is_true_flags]
                plt.figure(figsize=(12, 4))
                plt.bar(x, freqs, color=colors)
                plt.xticks(x, [str(n) for n in nodes], rotation=90)
                if src == "topn":
                    ylabel = f"Fraction of Top-{N_top} sets containing node"
                elif src == "intersection":
                    ylabel = f"Fraction of trials where node is in ⋂ Top-N(K)"
                else:
                    ylabel = "Fraction of valid K→K+1 transitions where node survived"
                plt.ylabel(ylabel)
                plt.xlabel("Nodes (sorted by frequency)")
                plt.title(f"Most frequent nodes (model={label}, source={_title_for_src(src)})")
                if Patch is not None:
                    legend_elements = [
                        Patch(facecolor="tab:orange", label="True node (in Em)"),
                        Patch(facecolor="tab:blue", label="Fake node"),
                    ]
                    plt.legend(handles=legend_elements)
                plt.tight_layout()
                plt.show()

    # ---------- compact per-model per-source view ----------
    by_source = {label: {} for label in labels}
    for src in sources:
        pretty = _pretty_src(src)
        for label in labels:
            by_source[label][pretty] = {
                "source": pretty,
                "common_nodes": results["common_nodes"].get(src, {}).get(label, []),
                "denominator": int(max(1, total_common_sets_per_model[src][label])),
                "intersection_range_used": results["range_used"]["intersection"] if pretty == "intersection" else None,
                "topN_range_used": results["range_used"]["topN"] if pretty == "topN" else None,
                "consecutive_range_used": results["range_used"]["consecutive"] if pretty == "consecutive" else None,
            }
    results["by_source"] = by_source

    # -------------------- RERANKED TOP-N (pool restricted to Top-N nodes) --------------------
    if do_rerank_plots and plt is not None:
        # normalize requested rerank sources
        if isinstance(rerank_sources, str):
            rerank_srcs = [_src_key(rerank_sources)]
        else:
            rerank_srcs = [_src_key(s) for s in rerank_sources]

        # Preserved for trial 0
        if len(results["missing_true_sets"]) > 0:
            missing_true_0 = set(results["missing_true_sets"][0])
            preserved_0 = list(set(Em_list) - missing_true_0)
        else:
            preserved_0 = list(Em_list[:-1])

        all_k_idx = list(range(K_max))
        idx_topn = _resolve_k_indices(K_max, topN_range)
        idx_cons = _resolve_k_indices(K_max, consecutive_range)
        idx_intr = _resolve_k_indices(K_max, intersection_range)

        def _pool_from_bars(src_key: str, model_label: str) -> set:
            pretty = _pretty_src(src_key)
            bar_items = results["by_source"].get(model_label, {}).get(pretty, {}).get("common_nodes", [])
            return {d["node"] for d in bar_items}

        def _pool_from_lists(src_key: str, model_label: str) -> set:
            pool = set()
            if src_key == "topn":
                use_idx = idx_topn if topN_range is not None else all_k_idx
                for i in use_idx:
                    K = i+1
                    lst = results["topN_nodes"][model_label].get(K, [])
                    if lst: pool.update(lst[0])
            elif src_key == "consecutive":
                use_idx = idx_cons if consecutive_range is not None else all_k_idx
                sets_by_K = []
                for i in use_idx:
                    K = i+1
                    lst = results["topN_nodes"][model_label].get(K, [])
                    sets_by_K.append(set(lst[0]) if lst else set())
                for i in range(len(sets_by_K)-1):
                    pool.update(sets_by_K[i] & sets_by_K[i+1])
            else:  # intersection
                use_idx = idx_intr if intersection_range is not None else all_k_idx
                sets_sel = []
                for i in use_idx:
                    K = i+1
                    lst = results["topN_nodes"][model_label].get(K, [])
                    sets_sel.append(set(lst[0]) if lst else set())
                pool = set.intersection(*sets_sel) if sets_sel else set()
            return pool

        def _rerank_scores_for_pool(pool_nodes: set, S_steps, K_index_list):
            if not pool_nodes:
                return {}
            cand_list = list(pool_nodes)
            edges_by_cand = [preserved_0 + [j] for j in cand_list]
            scores_agg = np.zeros(len(cand_list), dtype=float)
            cnt = 0
            for k_idx in K_index_list:
                S_k = S_steps[k_idx]
                scored = compute_hyperedge_scores(edges_by_cand, S_k, node_map, methods=[method])
                vec = np.asarray(scored[method], dtype=float)
                vmin = float(np.min(vec)) if vec.size else 0.0
                vmax = float(np.max(vec)) if vec.size else 1.0
                norm = (vec - vmin) / (max(vmax - vmin, 1e-12))
                scores_agg += norm
                cnt += 1
            if cnt > 0:
                scores_agg /= cnt
            return dict(zip(cand_list, scores_agg))

        for label in labels:
            S_steps = S_models[labels.index(label)]
            for src_key in rerank_srcs:
                if src_key == "intersection":
                    k_use = idx_intr if intersection_range is not None else all_k_idx
                elif src_key == "consecutive":
                    k_use = idx_cons if consecutive_range is not None else all_k_idx
                else:
                    k_use = idx_topn if topN_range is not None else all_k_idx

                pool = _pool_from_bars(src_key, label) if rerank_pool_from_bars else set()
                if not pool:
                    pool = _pool_from_lists(src_key, label)
                if not pool:
                    continue

                scores_map = _rerank_scores_for_pool(pool, S_steps, [1,2,3])
                if not scores_map:
                    continue

                rrN = rerank_topN if isinstance(rerank_topN, int) else N_top
                top_items = sorted(scores_map.items(), key=lambda kv: -kv[1])[:rrN]
                nodes = [n for (n, _) in top_items]
                vals  = np.array([v for (_, v) in top_items], dtype=float)
                is_true_flags = [n in Em_set for n in nodes]

                results["reranked_topN"].setdefault(label, {})[src_key] = [
                    {"node": nodes[i], "score": float(vals[i]), "is_true": bool(is_true_flags[i])}
                    for i in range(len(nodes))
                ]

                if do_plots and plt is not None:
                    plt.figure(figsize=(12, 4))
                    x = np.arange(len(nodes))
                    colors = ["tab:orange" if t else "tab:blue" for t in is_true_flags]
                    plt.bar(x, vals, color=colors)
                    plt.xticks(x, [str(n) for n in nodes], rotation=90)
                    if src_key == "topn":
                        title_src = f"Top-N union over K∈{results['range_used']['topN']} (pool=bars)"
                    elif src_key == "consecutive":
                        title_src = f"Consecutive K∈{results['range_used']['consecutive']} (pool=bars)"
                    else:
                        title_src = f"Intersection K∈{results['range_used']['intersection']} (pool=bars)"
                    plt.ylabel("Re-ranked score (mean min–max across K)")
                    plt.xlabel("Candidates (from Top-N bars)")
                    plt.title(f"{label}: Re-ranked Top-{rrN} — {title_src}")
                    if Patch is not None:
                        legend_elements = [
                            Patch(facecolor="tab:orange", label="True node (in Em)"),
                            Patch(facecolor="tab:blue",   label="Fake node"),
                        ]
                        plt.legend(handles=legend_elements)
                    plt.tight_layout(); plt.show()

    # ---------------- Restrictive_* using FREQUENCY ranking + SCORE re-ranking ----------------
    results.setdefault("restrictive_topN", {})
    if do_restrictive_plots and restrictive_K_range is not None:
        # normalize sources
        if isinstance(restrictive_sources, str):
            rest_srcs = [_src_key(restrictive_sources)]
        else:
            rest_srcs = [_src_key(s) for s in restrictive_sources]

        # index lists for each source’s “full” selection (respect user ranges)
        all_idx = list(range(K_max))
        idx_topn_full = _resolve_k_indices(K_max, topN_range)
        idx_cons_full = _resolve_k_indices(K_max, consecutive_range)
        idx_intr_full = _resolve_k_indices(K_max, intersection_range)

        # build restrictive index list
        rKmin, rKmax = int(restrictive_K_range[0]), int(restrictive_K_range[1])
        rKmin = max(1, rKmin); rKmax = min(K_max, rKmax)
        idx_rest = [k-1 for k in range(rKmin, rKmax+1)] if rKmin <= rKmax else []

        rrN = restrictive_topN if isinstance(restrictive_topN, int) else N_top

        # preserved for trial 0 (same logic as your rerank section)
        if len(results["missing_true_sets"]) > 0:
            missing_true_0 = set(results["missing_true_sets"][0])
            preserved_0 = list(set(Em_list) - missing_true_0)
        else:
            preserved_0 = list(Em_list[:-1])

        # helper: build Top-N sets per-K exactly like the bars
        def _topN_sets_for_range(results, model_label, source_key, k_index_list):
            sets_by_k = []
            if source_key == "topn":
                for i in k_index_list:
                    K = i + 1
                    lst = results["topN_nodes"][model_label].get(K, [])
                    sets_by_k.append(set(lst[0]) if lst else set())
            elif source_key == "consecutive":
                tmp = []
                for i in k_index_list:
                    K = i + 1
                    lst = results["topN_nodes"][model_label].get(K, [])
                    tmp.append(set(lst[0]) if lst else set())
                for i in range(len(tmp) - 1):
                    if ((i in k_index_list) and (i+1 in k_index_list)):
                        sets_by_k.append(tmp[i] & tmp[i+1])
            else:  # "intersection"
                sel = []
                for i in k_index_list:
                    K = i + 1
                    lst = results["topN_nodes"][model_label].get(K, [])
                    sel.append(set(lst[0]) if lst else set())
                inter = set.intersection(*sel) if sel else set()
                sets_by_k = [inter]
            return sets_by_k

        # helper: rank nodes by frequency across the provided sets
        from collections import Counter as _Ctr
        def _rank_by_freq(sets_by_k, N):
            c = _Ctr()
            for s in sets_by_k: c.update(s)
            total = float(len(sets_by_k)) if sets_by_k else 1.0
            items = [(n, c[n] / total) for n in c]
            items.sort(key=lambda x: -x[1])
            return items[:N]

        # helper: score nodes (mean min–max across chosen K indices)
        def _score_nodes_mean_minmax(nodes, S_steps, K_index_list):
            import numpy as _np
            if not nodes: return {}
            cand_list = list(nodes)
            edges = [preserved_0 + [j] for j in cand_list]
            acc = _np.zeros(len(cand_list), dtype=float); c = 0
            for i in K_index_list:
                S_k = S_steps[i]
                scored = compute_hyperedge_scores(edges, S_k, node_map, methods=[method])
                vec = _np.asarray(scored[method], dtype=float)
                vmin = float(_np.min(vec)) if vec.size else 0.0
                vmax = float(_np.max(vec)) if vec.size else 1.0
                norm = (vec - vmin) / (max(vmax - vmin, 1e-12))
                acc += norm; c += 1
            if c: acc /= c
            return dict(zip(cand_list, acc))

        # reuse model labels & S_models
        for label in labels:
            S_steps = S_models[labels.index(label)]
            results["restrictive_topN"].setdefault(label, {})
            for src_key in rest_srcs:
                # choose the “full” K indices corresponding to this source
                if src_key == "topn":
                    idx_full = idx_topn_full if topN_range is not None else all_idx
                elif src_key == "consecutive":
                    idx_full = idx_cons_full if consecutive_range is not None else all_idx
                else:
                    idx_full = idx_intr_full if intersection_range is not None else all_idx

                # 1) Frequency-based Top-N (FULL vs RESTRICTIVE)
                sets_full = _topN_sets_for_range(results, label, src_key, idx_full)
                sets_rest = _topN_sets_for_range(results, label, src_key, idx_rest if idx_rest else idx_full)

                top_full_freq = _rank_by_freq(sets_full, rrN)     # [(node, freq)]
                top_rest_freq = _rank_by_freq(sets_rest, rrN)

                in_rest = {n for (n, _) in top_rest_freq}
                kept_freq = [(n, v) for (n, v) in top_full_freq if n not in in_rest]

                # 2) SCORE re-ranking for (full, restrictive, kept) — mean min–max across K
                full_nodes = [n for (n, _) in top_full_freq]
                rest_nodes = [n for (n, _) in top_rest_freq]
                kept_nodes = [n for (n, _) in kept_freq]

                scores_full = _score_nodes_mean_minmax(full_nodes, S_steps, idx_full)
                scores_rest = _score_nodes_mean_minmax(rest_nodes, S_steps, (idx_rest if idx_rest else idx_full))
                scores_kept = _score_nodes_mean_minmax(kept_nodes, S_steps, idx_full)

                # build ordered lists by score
                top_full_scored = sorted(scores_full.items(), key=lambda kv: -kv[1])[:rrN]
                top_rest_scored = sorted(scores_rest.items(), key=lambda kv: -kv[1])[:rrN]
                kept_scored     = sorted(scores_kept.items(), key=lambda kv: -kv[1])[:rrN]

                # store
                results["restrictive_topN"][label][src_key] = {
                    "top_full": [{"node": n, "value": float(v), "is_true": (n in Em_set)} for (n, v) in top_full_freq],
                    "top_restrictive": [{"node": n, "value": float(v), "is_true": (n in Em_set)} for (n, v) in top_rest_freq],
                    "kept": [{"node": n, "value": float(v), "is_true": (n in Em_set)} for (n, v) in kept_freq],
                    "restrictive_K_range_used": (rKmin, rKmax),
                    "N_used": int(rrN),
                    "source": _pretty_src(src_key),
                    "rank_mode": "freq",
                    # NEW: score-based reranks of those frequency-selected sets
                    "reranked": {
                        "top_full": [{"node": n, "score": float(s), "is_true": (n in Em_set)} for (n, s) in top_full_scored],
                        "top_restrictive": [{"node": n, "score": float(s), "is_true": (n in Em_set)} for (n, s) in top_rest_scored],
                        "kept": [{"node": n, "score": float(s), "is_true": (n in Em_set)} for (n, s) in kept_scored],
                    }
                }

                # quick diagnostics
                print(f"[Restrictive DIAG] {label} | source={_pretty_src(src_key)} | K_restrictive={rKmin}..{rKmax}")
                print("  (freq) Top-N FULL:        ", [n for (n, _) in top_full_freq])
                print("  (freq) Top-N RESTRICTIVE: ", [n for (n, _) in top_rest_freq])
                print("  (freq) Kept:              ", [n for (n, _) in kept_freq])
                print("  (score) Kept (desc):      ", [n for (n, _) in kept_scored])

                # optional plot: score-reranked KEPT list
                if do_plots and plt is not None:
                    if kept_scored:
                        nodes = [n for (n, _) in kept_scored]
                        vals  = np.array([s for (_, s) in kept_scored], float)
                        flags = [n in Em_set for n in nodes]
                        plt.figure(figsize=(12, 4))
                        x = np.arange(len(nodes))
                        colors = ["tab:orange" if t else "tab:blue" for t in flags]
                        plt.bar(x, vals, color=colors)
                        plt.xticks(x, [str(n) for n in nodes], rotation=90)
                        plt.ylabel("Re-ranked score (mean min–max across K)")
                        plt.xlabel("Restrictive-kept candidates (score rerank)")
                        plt.title(f"{label}: Restrictive_{_pretty_src(src_key)} — KEPT (score-reranked)\n"
                                  f"Full vs Restrictive (K={rKmin}..{rKmax})")
                        if Patch is not None:
                            plt.legend(handles=[
                                Patch(facecolor="tab:orange", label="True node (in Em)"),
                                Patch(facecolor="tab:blue", label="Fake node"),
                            ])
                        plt.tight_layout(); plt.show()
                    else:
                        plt.figure(figsize=(8, 2))
                        plt.title(f"{label}: Restrictive_{_pretty_src(src_key)} — no nodes kept (after removal)")
                        plt.axis('off'); plt.tight_layout(); plt.show()
    return results


from typing import Any, Dict, Iterable, Mapping, Sequence, Optional
def plot_topN_stability_over_K_for_models_tf(
    Em,
    S_steps_models,
    Vpool,
    node_map,
    *,
    N_top: int = 10,
    alpha: float = 0.5,
    n_trials: int = 20,
    method: str = "js_generalized",
    labels=None,
    seed: int = 123,
    show_purity: bool = True,
    show_common_nodes: bool = True,
    max_common_nodes_to_plot: int = 20,
    common_nodes_source: str = "topN",        # {"topN", "intersection"}
    only_true_common: bool = False,           # if True, only Em nodes counted
    tfidf_by_label=None,                      # {label -> DataFrame with "node","tfidf"[,"edge_index"]}
    tfidf_edge_index=None,                    # if not None, restrict tfidf to that edge_index
):
    """
    For each model (e.g. Clique, Hyperwalk), measure how stable the Top-N
    candidate nodes are across walk lengths K, but only via nodes that are
    common between K=1 and the current K. Optionally, for the Top-N most
    common nodes across walks, also show tf-idf values coming from external
    per-node/per-edge statistics (e.g. results of
    compute_local_vs_global_frequency_tf_idf).

    In addition to the usual stability & purity plots, when show_common_nodes=True,
    this function:
      - collects, for each model, the nodes that most often appear in Top-N(K)
        (or in the intersection across K),
      - prints a table for each model:

          node | freq | is_true | tfidf

      - plots a bar chart of freq for these nodes, coloring true vs fake.

    Parameters
    ----------
    (same as your previous version; only behaviour changed in the bottom block)
    """
    import random
    from collections import Counter

    import numpy as np

    try:
        import matplotlib.pyplot as plt
        from matplotlib.patches import Patch
    except Exception:
        plt = None
        Patch = None

    rng = random.Random(seed)

    # --- normalize models and labels ---
    S_models = list(S_steps_models)
    n_models = len(S_models)
    if n_models == 0:
        raise ValueError("S_steps_models must contain at least one model (Clique/Hyper...).")

    if labels is None:
        labels = [f"Model-{i+1}" for i in range(n_models)]
    else:
        labels = list(labels)
        if len(labels) < n_models:
            labels += [f"Model-{i+1}" for i in range(len(labels), n_models)]
        elif len(labels) > n_models:
            labels = labels[:n_models]

    # assume all models have same K_max; otherwise use min length
    K_max = min(len(S) for S in S_models)
    if K_max == 0:
        raise ValueError("Each S_steps model must have at least one step (K >= 1).")

    Em_list = list(Em)
    m = len(Em_list)
    if m < 2:
        raise ValueError("Em must contain at least 2 nodes to define preserved/missing sets.")
    Em_set = set(Em_list)

    Vpool = list(Vpool)

    num_preserve = max(1, int(alpha * m))
    num_preserve = min(num_preserve, m - 1)  # ensure at least one missing

    # storage: model -> list over K: list of values across trials
    stability_values = {lbl: [[] for _ in range(K_max)] for lbl in labels}
    purity_topN_values = {lbl: [[] for _ in range(K_max)] for lbl in labels}
    purity_intersection_values = {lbl: [[] for _ in range(K_max)] for lbl in labels}
    hits_values = {lbl: [[] for _ in range(K_max)] for lbl in labels}  # #correct in C_K

    # For "most frequent nodes"
    common_node_counts = {lbl: Counter() for lbl in labels}
    total_common_sets_per_model = {lbl: 0 for lbl in labels}

    # normalize & validate common_nodes_source
    common_nodes_source = common_nodes_source.lower()
    if common_nodes_source not in {"topn", "intersection"}:
        raise ValueError("common_nodes_source must be 'topN' or 'intersection'.")

    # ---------- main trials loop ----------
    for trial_idx in range(n_trials):
        # random preserved/missing split
        preserved = rng.sample(Em_list, num_preserve)
        preserved_set = set(preserved)
        missing_true = [u for u in Em_list if u not in preserved_set]
        missing_true_set = set(missing_true)

        # candidate nodes = Vpool \ preserved
        candidates = [j for j in Vpool if j not in preserved_set]
        if not candidates or not missing_true:
            continue

        # For each model, we collect TopN_k sets over k = 1..K_max
        for S_steps, label in zip(S_models, labels):
            topN_sets = []  # list of sets: TopN_k for each k

            for k_idx in range(K_max):
                S_k = S_steps[k_idx]        # matrix for walk length k = k_idx+1
                edges = [preserved + [j] for j in candidates]

                scored = compute_hyperedge_scores(
                    edges, S_k, node_map, methods=[method]
                )
                scores = np.asarray(scored[method], dtype=float)
                if scores.size == 0:
                    order = np.arange(len(candidates))
                else:
                    order = np.argsort(-scores)

                N = min(N_top, len(candidates))
                order = order[:N]
                top_nodes_k = {candidates[i] for i in order}
                topN_sets.append(top_nodes_k)

                # purity of TopN at this K
                if show_purity:
                    if N > 0:
                        purity_top = len(top_nodes_k & missing_true_set) / float(N)
                    else:
                        purity_top = 0.0
                    purity_topN_values[label][k_idx].append(purity_top)

            if not topN_sets:
                continue

            # --- record nodes for "common_nodes" barplot ---
            if show_common_nodes:
                if common_nodes_source == "topn":
                    # count nodes over all Top-N(K) sets
                    for top_nodes_k in topN_sets:
                        if only_true_common:
                            nodes_iter = (n for n in top_nodes_k if n in Em_set)
                        else:
                            nodes_iter = top_nodes_k
                        for node in nodes_iter:
                            common_node_counts[label][node] += 1
                        total_common_sets_per_model[label] += 1
                else:  # "intersection"
                    inter = set.intersection(*topN_sets)
                    if inter:
                        if only_true_common:
                            nodes_iter = (n for n in inter if n in Em_set)
                        else:
                            nodes_iter = inter
                        for node in nodes_iter:
                            common_node_counts[label][node] += 1
                        total_common_sets_per_model[label] += 1  # one core set per trial

            # ---------- stability based only on TopN_1 ∩ TopN_K ----------
            base_set = topN_sets[0]  # TopN at K=1
            for k_idx in range(K_max):
                current_set = topN_sets[k_idx]
                common_set = base_set & current_set  # C_K = TopN_1 ∩ TopN_K

                N = min(N_top, len(candidates))
                stab = len(common_set) / float(N) if N > 0 else 0.0
                stability_values[label][k_idx].append(stab)

                # #correct guesses in C_K
                correct = len(common_set & missing_true_set)
                hits_values[label][k_idx].append(correct)

                # intersection purity at this K
                if show_purity:
                    if len(common_set) > 0:
                        purity_int = len(common_set & missing_true_set) / float(len(common_set))
                    else:
                        purity_int = 0.0
                    purity_intersection_values[label][k_idx].append(purity_int)

    K_values = list(range(1, K_max + 1))

    # ---------- aggregate & plot ----------
    results = {
        "K_values": K_values,
        "stability": {},
        "persistent_hits": {},
    }

    # 1) Stability curves
    if plt is not None:
        plt.figure()
    for label in labels:
        arr = np.array([
            np.mean(stability_values[label][k_idx]) if stability_values[label][k_idx] else 0.0
            for k_idx in range(K_max)
        ], dtype=float)
        results["stability"][label] = arr.tolist()

        if plt is not None:
            plt.plot(K_values, arr, marker="o", label=label)

    if plt is not None:
        plt.xlabel("Walk length K")
        plt.ylabel(f"|Top-{N_top}(K=1) ∩ Top-{N_top}(K)| / Top-{N_top}")
        plt.title(f"Top-{N_top} stability between K=1 and K")
        plt.grid(True, alpha=0.3)
        plt.legend()
        plt.tight_layout()
        plt.show()

    # 2) Number of correctly guessed nodes in C_K
    if plt is not None:
        plt.figure()
    for label in labels:
        arr_hits = np.array([
            np.mean(hits_values[label][k_idx]) if hits_values[label][k_idx] else 0.0
            for k_idx in range(K_max)
        ], dtype=float)
        results["persistent_hits"][label] = arr_hits.tolist()

        if plt is not None:
            plt.plot(K_values, arr_hits, marker="o", label=label)

    if plt is not None:
        plt.xlabel("Walk length K")
        plt.ylabel("# correctly guessed nodes in common Top-N")
        plt.title(f"Correct guesses from nodes stable between K=1 and K (Top-{N_top})")
        plt.grid(True, alpha=0.3)
        plt.legend()
        plt.tight_layout()
        plt.show()

    # 3) Optional purity plots
    if show_purity:
        results["topN_purity"] = {}
        results["intersection_purity"] = {}

        if plt is not None:
            plt.figure()
        for label in labels:
            arr_top = np.array([
                np.mean(purity_topN_values[label][k_idx]) if purity_topN_values[label][k_idx] else 0.0
                for k_idx in range(K_max)
            ], dtype=float)
            results["topN_purity"][label] = arr_top.tolist()
            if plt is not None:
                plt.plot(K_values, arr_top, marker="o", label=label)

        if plt is not None:
            plt.xlabel("Walk length K")
            plt.ylabel(f"Fraction of true nodes in Top-{N_top}")
            plt.title(f"Top-{N_top} true-node purity across K")
            plt.grid(True, alpha=0.3)
            plt.legend()
            plt.tight_layout()
            plt.show()

        if plt is not None:
            plt.figure()
        for label in labels:
            arr_int = np.array([
                np.mean(purity_intersection_values[label][k_idx]) if purity_intersection_values[label][k_idx] else 0.0
                for k_idx in range(K_max)
            ], dtype=float)
            results["intersection_purity"][label] = arr_int.tolist()
            if plt is not None:
                plt.plot(K_values, arr_int, marker="o", label=label)

        if plt is not None:
            plt.xlabel("Walk length K")
            plt.ylabel("Fraction of true nodes in common set C_K")
            plt.title(f"True-node purity of nodes common to Top-{N_top}(1) and Top-{N_top}(K)")
            plt.grid(True, alpha=0.3)
            plt.legend()
            plt.tight_layout()
            plt.show()

    # 4) Optional: most frequent nodes across Top-N / intersections
    if show_common_nodes:
        results["common_nodes"] = {}

        for label in labels:
            counter = common_node_counts[label]
            if not counter:
                continue

            total_sets = max(1, total_common_sets_per_model[label])
            most_common = counter.most_common(max_common_nodes_to_plot)
            nodes = [n for (n, _) in most_common]
            counts = np.array([c for (_, c) in most_common], dtype=float)
            freqs = counts / float(total_sets)
            is_true_flags = [n in Em_set for n in nodes]

            # --- attach tfidf if available for this label ---
            tfidf_map = {}
            if tfidf_by_label is not None and label in tfidf_by_label and tfidf_by_label[label] is not None:
                df_t = tfidf_by_label[label]
                if tfidf_edge_index is not None and "edge_index" in df_t.columns:
                    df_t = df_t[df_t["edge_index"] == tfidf_edge_index]
                if "node" in df_t.columns and "tfidf" in df_t.columns:
                    tfidf_map = df_t.groupby("node")["tfidf"].mean().to_dict()

            # build common_nodes list + print table
            common_list = []
            print(f"\n=== {label}: Top-{len(nodes)} most frequent nodes across walks ===")
            print("node | freq | is_true | tfidf")
            for i, node in enumerate(nodes):
                tfidf_val = float(tfidf_map.get(node, np.nan)) if tfidf_map else float("nan")
                rec = {
                    "node": node,
                    "count": int(counts[i]),
                    "freq": float(freqs[i]),
                    "is_true": bool(is_true_flags[i]),
                    "tfidf": tfidf_val,
                }
                common_list.append(rec)
                # print one line in the requested format
                print(f"{str(node):30s} | {rec['freq']:.3f} | {rec['is_true']} | {rec['tfidf']:.4f}")

            results["common_nodes"][label] = common_list

            # bar plot for the most frequent nodes
            if plt is not None and Patch is not None:
                x = np.arange(len(nodes))
                colors = ["tab:orange" if t else "tab:blue" for t in is_true_flags]

                plt.figure(figsize=(12, 4))
                plt.bar(x, freqs, color=colors)
                plt.xticks(x, [str(n) for n in nodes], rotation=90)
                plt.ylabel(f"Fraction of Top-{N_top} sets containing node")
                plt.xlabel("Nodes (sorted by frequency)")
                src_label = "Top-N(K)" if common_nodes_source == "topn" else "intersection across K"
                plt.title(f"Most frequent Top-{N_top} nodes over K (model={label}, source={src_label})")

                legend_elements = [
                    Patch(facecolor="tab:orange", label="True node (in Em)"),
                    Patch(facecolor="tab:blue", label="Fake node (not in Em)"),
                ]
                plt.legend(handles=legend_elements)
                plt.tight_layout()
                plt.show()

    return results


from typing import Iterable, Sequence, Mapping, Any, Dict
from typing import Iterable, Sequence, Mapping, Any, Dict

def compute_local_vs_global_frequency_tf_idf(
    Em_all: Iterable[Iterable[Any]],
    S_steps: Sequence[Any],
    Vpool: Iterable[Any],
    node_map: Mapping[Any, int],
    *,
    N_top: int = 50,
    alpha: float = 0.5,
    n_trials: int = 10,
    method: str = "js_generalized",
    seed: int = 123,
    return_dataframe: bool = False,
    progress: bool = True,          # NEW: show progress
    log_every_edge: int = 10,       # NEW: print every N edges if no tqdm
    log_every_trial: int = 20,      # NEW: optional per-edge trial logging
) -> Dict[str, Any]:
    """
    Compare local vs global Top-N persistence frequencies (tf–idf-style) for nodes
    across a collection of true hyperedges.

    For each true hyperedge Em in Em_all:

      - Run `n_trials` of the usual preserved/missing split:
          * preserved T: random subset of Em of size ~alpha * |Em|
          * candidates = Vpool \\ T
      - For each walk length K (given by S_steps[k_idx]):
          * Score tiny edges T ∪ {j} for all candidates j.
          * Take Top-N candidates → TopN_K.
      - For that edge, we count for each node j how many Top-N(K) sets it
        appears in across all K and trials → local count.

    Then, globally across all edges:

      - df_j = number of distinct edges for which node j appears in at least
        one Top-N(K) set (document frequency).
      - N_edges_valid = number of edges that produced at least one Top-N set.
      - global_freq_j = df_j / N_edges_valid.

    For each edge e and node j that appears in any of its Top-N sets, we compute:

      - tf_local_{e,j} = local_count_{e,j} / total_sets_e,
        where total_sets_e = (#K * #successful_trials for edge e).
      - idf_j = log((1 + N_edges_valid) / (1 + df_j))  [with smoothing].
      - tfidf_{e,j} = tf_local_{e,j} * idf_j.

    Parameters
    ----------
    Em_all : iterable of iterables
        List (or other iterable) of true hyperedges.
    S_steps : sequence
        Sequence of score / transition matrices for a single model
        (e.g. Hyperwalk). S_steps[k_idx] corresponds to walk length k_idx+1.
    Vpool : iterable
        Pool of candidate nodes.
    node_map : mapping
        Node -> matrix index for compute_hyperedge_scores.
    N_top, alpha, n_trials, method, seed : as before.
    return_dataframe : bool, optional
        If True and pandas is available, also return a flattened DataFrame
        under result["dataframe"].
    progress : bool, optional
        If True, show progress over edges (using tqdm if available).
    log_every_edge : int, optional
        If tqdm is not available, print a progress message every this many edges.
    log_every_trial : int, optional
        If >0, print coarse trial progress inside each edge (only if tqdm is
        not handling the outer loop).

    Returns
    -------
    result : dict
        {
          "per_edge": [
             {
               "edge_index": int,
               "edge_nodes": list,
               "total_sets": int,
               "node_stats": [
                  {
                    "node": ...,
                    "tf_local": float,
                    "df_edges": int,
                    "global_freq": float,
                    "idf": float,
                    "tfidf": float,
                    "is_true": bool,
                  },
                  ...
               ],
             },
             ...
          ],
          "global": {
             "n_edges_valid": int,
             "df_counts": {node: df_j, ...},
             "global_freq": {node: global_freq_j, ...},
          },
          "dataframe": pandas.DataFrame or None
        }

    Notes
    -----
    - This function assumes a *single* model's steps `S_steps` (e.g. Hyperwalk);
      call it separately for Clique if you want a comparison.
    - It uses `compute_hyperedge_scores`, which must be defined/imported in the
      calling environment.
    """
    import random
    import math
    from collections import Counter

    import numpy as np

    try:
        import pandas as pd  # type: ignore
    except Exception:
        pd = None
        return_dataframe = False

    # Optional progress bar
    use_tqdm = False
    if progress:
        try:
            from tqdm.auto import tqdm  # type: ignore
            use_tqdm = True
        except Exception:
            use_tqdm = False

    # --- basic checks ---
    S_steps = list(S_steps)
    K_max = len(S_steps)
    if K_max == 0:
        raise ValueError("S_steps must contain at least one step (K >= 1).")

    Em_edges = [list(e) for e in Em_all]
    M = len(Em_edges)
    if M == 0:
        raise ValueError("Em_all must contain at least one hyperedge.")

    Vpool_list = list(Vpool)

    # local counts: per edge index -> Counter(node -> count of appearances in Top-N)
    local_counts_per_edge = [Counter() for _ in range(M)]
    total_sets_per_edge = [0 for _ in range(M)]  # # Top-N sets considered for that edge

    rng = random.Random(seed)

    # --- main loop over edges & trials ---
    edge_indices = range(M)
    if progress and use_tqdm:
        edge_indices = tqdm(edge_indices, desc="TF-IDF over edges")

    if progress and not use_tqdm:
        print(f"[tf-idf] Starting over {M} edges, n_trials={n_trials}, K_max={K_max}")

    for em_idx in edge_indices:
        Em = Em_edges[em_idx]
        Em_list = list(Em)
        m = len(Em_list)
        if m < 2:
            continue

        if progress and not use_tqdm and em_idx % log_every_edge == 0:
            print(f"[tf-idf] Edge {em_idx+1}/{M} (size={m})")

        for trial_idx in range(n_trials):
            # Optional per-edge trial logging
            if (progress and not use_tqdm and log_every_trial > 0
                    and trial_idx > 0 and trial_idx % log_every_trial == 0):
                print(f"  - trial {trial_idx}/{n_trials} for edge {em_idx}")

            # preserved / missing split
            num_preserve = max(1, int(alpha * m))
            num_preserve = min(num_preserve, m - 1)  # ensure at least one missing

            preserved = rng.sample(Em_list, num_preserve)
            preserved_set = set(preserved)
            missing_true = [u for u in Em_list if u not in preserved_set]
            if not missing_true:
                continue

            candidates = [j for j in Vpool_list if j not in preserved_set]
            if not candidates:
                continue

            # loop over K
            for k_idx in range(K_max):
                S_k = S_steps[k_idx]  # matrix for walk length k = k_idx+1
                edges = [preserved + [j] for j in candidates]

                scored = compute_hyperedge_scores(
                    edges, S_k, node_map, methods=[method]
                )
                scores = np.asarray(scored[method], dtype=float)
                if scores.size == 0:
                    order = np.arange(len(candidates))
                else:
                    order = np.argsort(-scores)

                N = min(N_top, len(candidates))
                order = order[:N]
                top_nodes_k = {candidates[i] for i in order}

                for node in top_nodes_k:
                    local_counts_per_edge[em_idx][node] += 1
                total_sets_per_edge[em_idx] += 1

    # --- global document frequencies (df) ---
    df_counts = Counter()
    n_edges_valid = 0
    for em_idx in range(M):
        if total_sets_per_edge[em_idx] == 0:
            continue
        n_edges_valid += 1
        for node in local_counts_per_edge[em_idx].keys():
            df_counts[node] += 1

    if n_edges_valid == 0:
        raise RuntimeError("No valid edges produced Top-N sets; check inputs.")

    global_freq = {
        node: df_counts[node] / float(n_edges_valid)
        for node in df_counts
    }

    # --- per-edge stats with tf / idf / tfidf ---
    per_edge_records = []
    for em_idx, Em in enumerate(Em_edges):
        total_sets = total_sets_per_edge[em_idx]
        if total_sets == 0:
            continue

        Em_set = set(Em)
        counts = local_counts_per_edge[em_idx]
        node_stats = []

        for node, cnt in counts.items():
            tf_local = cnt / float(total_sets)
            df_j = df_counts[node]
            idf = math.log((1.0 + n_edges_valid) / (1.0 + df_j))
            gfreq = global_freq[node]
            tfidf = tf_local * idf

            node_stats.append(
                {
                    "node": node,
                    "tf_local": tf_local,
                    "df_edges": int(df_j),
                    "global_freq": gfreq,
                    "idf": idf,
                    "tfidf": tfidf,
                    "is_true": node in Em_set,
                }
            )

        per_edge_records.append(
            {
                "edge_index": em_idx,
                "edge_nodes": Em,
                "total_sets": total_sets,
                "node_stats": node_stats,
            }
        )

    # --- optional flattened DataFrame ---
    df = None
    if return_dataframe and pd is not None:
        rows = []
        for edge_rec in per_edge_records:
            e_idx = edge_rec["edge_index"]
            for ns in edge_rec["node_stats"]:
                row = dict(ns)
                row["edge_index"] = e_idx
                rows.append(row)
        df = pd.DataFrame(rows)

    result = {
        "per_edge": per_edge_records,
        "global": {
            "n_edges_valid": n_edges_valid,
            "df_counts": dict(df_counts),
            "global_freq": global_freq,
        },
        "dataframe": df,
    }
    return result

def inspect_tf_idf_results(
    df_hyper,
    df_clique=None,
    *,
    label_hyper: str = "Hyperwalk",
    label_clique: str = "Clique",
    K_list=(1, 3, 5, 10),
    max_points_scatter: int = 5000,
    make_plots: bool = True,
):
    """
    Inspect the output of compute_local_vs_global_frequency_tf_idf for
    Hyperwalk (and optionally Clique).

    Parameters
    ----------
    df_hyper : pandas.DataFrame
        DataFrame from res_hyper["dataframe"].
    df_clique : pandas.DataFrame or None
        DataFrame from res_clique["dataframe"], optional.
    label_hyper, label_clique : str
        Labels to use in printouts / plots.
    K_list : iterable of int
        List of K values at which to compute Hits@K.
    max_points_scatter : int
        Max number of points to show in scatterplots (sample if larger).
    make_plots : bool
        If True, produce matplotlib plots.

    Returns
    -------
    result : dict
        {
          "summary": {
             label_hyper: {...},
             label_clique: {...}   # only if df_clique is provided
          },
          "hits_at_K": {
             label_hyper: {
                "tfidf": {K: hits_at_K, ...},
                "tf_local": {K: hits_at_K, ...},
             },
             label_clique: {...}
          }
        }
    """
    import numpy as np

    try:
        import matplotlib.pyplot as plt
    except Exception:
        plt = None
        make_plots = False

    # Helper: compute summary + hits@K for a single model
    def _analyze_single(df, label):
        out = {}

        # Basic sanity
        required_cols = {"edge_index", "node", "is_true",
                         "tf_local", "global_freq", "tfidf"}
        missing = required_cols - set(df.columns)
        if missing:
            raise ValueError(f"{label}: DataFrame missing columns: {missing}")

        # --- summary stats for true vs fake ---
        true_mask = df["is_true"].astype(bool)
        df_true = df[true_mask]
        df_fake = df[~true_mask]

        def _summ_stats(sub):
            return {
                "n": int(len(sub)),
                "tf_local_mean": float(sub["tf_local"].mean()),
                "tf_local_std": float(sub["tf_local"].std(ddof=0)),
                "global_freq_mean": float(sub["global_freq"].mean()),
                "global_freq_std": float(sub["global_freq"].std(ddof=0)),
                "tfidf_mean": float(sub["tfidf"].mean()),
                "tfidf_std": float(sub["tfidf"].std(ddof=0)),
            }

        summary = {
            "true": _summ_stats(df_true),
            "fake": _summ_stats(df_fake),
        }
        out["summary"] = summary

        print(f"\n=== {label}: summary stats ===")
        for kind in ["true", "fake"]:
            s = summary[kind]
            print(
                f"  {kind:>4} | n={s['n']:6d} | "
                f"tf_local={s['tf_local_mean']:.4f}±{s['tf_local_std']:.4f}, "
                f"global_freq={s['global_freq_mean']:.4f}±{s['global_freq_std']:.4f}, "
                f"tfidf={s['tfidf_mean']:.4f}±{s['tfidf_std']:.4f}"
            )

        # --- Hits@K based on tfidf and tf_local ---
        hits_at_K_tfidf = {K: [] for K in K_list}
        hits_at_K_tf = {K: [] for K in K_list}

        for e_idx in df["edge_index"].unique():
            df_e = df[df["edge_index"] == e_idx]
            if df_e.empty:
                continue

            # tfidf ranking
            df_e_tfidf = df_e.sort_values("tfidf", ascending=False)
            is_true = df_e_tfidf["is_true"].values.astype(bool)
            for K in K_list:
                K_eff = min(K, len(is_true))
                hits_at_K_tfidf[K].append(bool(is_true[:K_eff].any()))

            # tf_local ranking
            df_e_tf = df_e.sort_values("tf_local", ascending=False)
            is_true_tf = df_e_tf["is_true"].values.astype(bool)
            for K in K_list:
                K_eff = min(K, len(is_true_tf))
                hits_at_K_tf[K].append(bool(is_true_tf[:K_eff].any()))

        hits_tfidf_mean = {K: float(np.mean(hits_at_K_tfidf[K]) if hits_at_K_tfidf[K] else np.nan)
                           for K in K_list}
        hits_tf_mean = {K: float(np.mean(hits_at_K_tf[K]) if hits_at_K_tf[K] else np.nan)
                        for K in K_list}

        out["hits_at_K"] = {
            "tfidf": hits_tfidf_mean,
            "tf_local": hits_tf_mean,
        }

        print(f"\n--- {label}: Hits@K ---")
        for K in K_list:
            h_tfidf = hits_tfidf_mean[K]
            h_tf = hits_tf_mean[K]
            print(f"  K={K:2d} | hits@K (tfidf) = {h_tfidf:.3f}   hits@K (tf_local) = {h_tf:.3f}")

        # --- plots ---
        if make_plots and plt is not None:
            # scatter global_freq vs tf_local
            df_plot = df.copy()
            if len(df_plot) > max_points_scatter:
                df_plot = df_plot.sample(max_points_scatter, random_state=0)

            true_plot = df_plot[df_plot["is_true"]]
            fake_plot = df_plot[~df_plot["is_true"]]

            plt.figure(figsize=(6, 5))
            plt.scatter(fake_plot["global_freq"], fake_plot["tf_local"],
                        s=5, alpha=0.3, label="fake")
            plt.scatter(true_plot["global_freq"], true_plot["tf_local"],
                        s=8, alpha=0.7, label="true")
            plt.xlabel("global_freq")
            plt.ylabel("tf_local")
            plt.title(f"{label}: local vs global frequency")
            plt.legend()
            plt.grid(alpha=0.3)
            plt.tight_layout()
            plt.show()

            # histogram of tfidf for true vs fake
            plt.figure(figsize=(6, 5))
            plt.hist(fake_plot["tfidf"], bins=50, alpha=0.5, label="fake")
            plt.hist(true_plot["tfidf"], bins=50, alpha=0.5, label="true")
            plt.xlabel("tfidf")
            plt.ylabel("count")
            plt.title(f"{label}: tfidf distribution (true vs fake)")
            plt.legend()
            plt.tight_layout()
            plt.show()

        return out

    # Analyze Hyperwalk
    results = {
        "summary": {},
        "hits_at_K": {},
    }
    res_h = _analyze_single(df_hyper, label_hyper)
    results["summary"][label_hyper] = res_h["summary"]
    results["hits_at_K"][label_hyper] = res_h["hits_at_K"]

    # Analyze Clique if provided
    if df_clique is not None:
        res_c = _analyze_single(df_clique, label_clique)
        results["summary"][label_clique] = res_c["summary"]
        results["hits_at_K"][label_clique] = res_c["hits_at_K"]

        # Optional: joint comparison Hyper vs Clique on same (edge,node)
        if make_plots and plt is not None:
            import pandas as pd

            # Merge on (edge_index, node)
            df_h = df_hyper[["edge_index", "node", "tfidf", "tf_local", "is_true"]].copy()
            df_c = df_clique[["edge_index", "node", "tfidf", "tf_local", "is_true"]].copy()
            df_h.columns = ["edge_index", "node", "tfidf_h", "tf_local_h", "is_true"]
            df_c.columns = ["edge_index", "node", "tfidf_c", "tf_local_c", "is_true"]

            df_merge = pd.merge(df_h, df_c, on=["edge_index", "node", "is_true"], how="inner")

            if not df_merge.empty:
                # Sample if too big
                if len(df_merge) > max_points_scatter:
                    df_merge = df_merge.sample(max_points_scatter, random_state=0)

                true_merge = df_merge[df_merge["is_true"]]
                fake_merge = df_merge[~df_merge["is_true"]]

                # tfidf_h vs tfidf_c
                plt.figure(figsize=(6, 5))
                plt.scatter(fake_merge["tfidf_c"], fake_merge["tfidf_h"],
                            s=5, alpha=0.3, label="fake")
                plt.scatter(true_merge["tfidf_c"], true_merge["tfidf_h"],
                            s=8, alpha=0.7, label="true")
                plt.xlabel(f"{label_clique} tfidf")
                plt.ylabel(f"{label_hyper} tfidf")
                plt.title("tfidf: Hyperwalk vs Clique")
                plt.axline((0, 0), slope=1, color="grey", linestyle="--", linewidth=1)
                plt.legend()
                plt.grid(alpha=0.3)
                plt.tight_layout()
                plt.show()

    return results
def score_candidates_multiK_hyperwalk(
    topN_per_K,
    N_top,
    Em=None,           # NEW: true hyperedge (full or just missing_true)
    gamma=0.5,
    lambda_var=1.0,
):
    """
    Single-model multi-K scoring based ONLY on the Top-N trajectories.

    Parameters
    ----------
    topN_per_K : dict[int -> list[list[str]]]
        For each K, a list of Top-N node lists for each trial.
        Example:
            {
              1: [ ['A','B','C',...], ['A','C','D',...] ],
              2: [ ['A','B','E',...], ... ],
              ...
            }
        If you only ran 1 trial, it's just one list per K: {1: [[...]], 2: [[...]], ...}.

    N_top : int
        Top-N size (length of each list).

    Em : iterable or None, optional
        True hyperedge nodes. Typically you want to pass the *missing_true* set
        for that edge, so that any candidate in this set is marked as `is_true=True`.
        If None, `is_true` will always be False.

    gamma : float
        Decay parameter for early-vs-late weighting; larger gamma → early K more important.

    lambda_var : float
        Variance penalty; larger lambda_var heavily penalizes nodes with fluctuating ranks.

    Returns
    -------
    scores : dict[node -> dict]
        {
          node: {
             "K_min": ...,
             "K_span": ...,
             "freq_K": ...,
             "mean_rank": ...,
             "var_rank": ...,
             "rank_score": ...,
             "stab_score": ...,
             "early_score": ...,
             "freq_score": ...,
             "score": ...,
             "is_true": True/False,   # NEW
          },
          ...
        }
    """
    from collections import defaultdict
    import numpy as np

    # True nodes set (can be full Em or just missing_true)
    Em_set = set(Em) if Em is not None else set()

    # Collect all (K, rank) events per node
    node_events = defaultdict(list)   # node -> list of (K, rank)
    K_values = sorted(topN_per_K.keys())
    K_max = len(K_values)

    for K in K_values:
        lists_per_trial = topN_per_K[K]
        for lst in lists_per_trial:
            for pos, node in enumerate(lst):
                # rank is 1..N_top
                node_events[node].append((K, pos + 1))

    scores = {}

    for node, events in node_events.items():
        Ks = np.array([e[0] for e in events], dtype=float)
        ranks = np.array([e[1] for e in events], dtype=float)

        K_min = int(Ks.min())
        K_span = len(np.unique(Ks))
        freq_K = K_span / float(K_max) if K_max > 0 else 0.0

        # normalize rank to [0,1] (0 best, 1 worst)
        rank_norm = (ranks - 1.0) / float(max(1, N_top - 1))

        # weights for early vs late K
        w = np.exp(-gamma * (Ks - 1.0))
        w_sum = w.sum() if w.size > 0 else 1.0

        # rank_score: higher when often near the top
        rank_score = float((w * (1.0 - rank_norm)).sum() / w_sum)

        # stability term: penalize large variance
        var_rank = float(rank_norm.var()) if rank_norm.size > 1 else 0.0
        stab_score = float(np.exp(-lambda_var * var_rank))

        # early & frequency scores
        early_score = 1.0 / float(K_min) if K_min > 0 else 0.0
        freq_score = freq_K

        total_score = early_score * freq_score * rank_score * stab_score

        scores[node] = {
            "K_min": K_min,
            "K_span": K_span,
            "freq_K": freq_K,
            "mean_rank": float(ranks.mean()),
            "var_rank": var_rank,
            "rank_score": rank_score,
            "stab_score": stab_score,
            "early_score": early_score,
            "freq_score": freq_score,
            "score": total_score,
            "is_true": (node in Em_set),   # NEW
        }

    return scores

def greedy_guess_hyperedge_multiK(
    Em,
    S_steps_hyper,
    Vpool,
    node_map,
    *,
    T_init=None,              # if None, sample from Em using alpha
    alpha: float = 0.5,       # fraction of Em to preserve if T_init is None
    N_top_per_K: int = 50,    # Top-N per K used to build trajectories
    n_guesses: int = None,    # how many nodes to greedily pick
    method: str = "js_generalized",
    gamma: float = 0.5,       # hyperparameter in score_candidates_multiK_hyperwalk
    lambda_var: float = 1.0,  # idem
    max_K: int = None,        # if not None, use only first max_K steps
    seed: int = 123,
    verbose: bool = True,
    print_top: int = 10,      # how many candidates to print per step
):
    """
    Greedy neighbor guessing using ONLY Hyperwalk multi-K information.

    At each step:
      - given current preserved set T_cur,
      - for each K = 1..K_used:
          * score tiny edges T_cur ∪ {j} for all candidates j in Vpool \\ T_cur
          * keep Top-N_per_K candidates → TopN(K)
      - compute multi-K scores for candidates using score_candidates_multiK_hyperwalk
      - pick argmax_j score(j) and add it to T_cur

    Parameters
    ----------
    Em : iterable
        Full true hyperedge (for evaluation and to know missing_true).
    S_steps_hyper : sequence
        [S_1, S_2, ..., S_Kmax] score/transition matrices for Hyperwalk.
    Vpool : iterable
        Pool of all possible nodes.
    node_map : mapping
        Node -> index for compute_hyperedge_scores.
    T_init : iterable or None
        Initial preserved set T. If None, a random subset of Em of size
        max(1, int(alpha * len(Em))) is used.
    alpha : float
        Fraction of Em to preserve if T_init is None.
    N_top_per_K : int
        Number of Top-N candidates to track per K when building trajectories.
    n_guesses : int or None
        How many greedy picks to make. If None, uses len(Em) - len(T_init).
    method : str
        Scoring method for compute_hyperedge_scores.
    gamma, lambda_var : float
        Hyperparameters passed to score_candidates_multiK_hyperwalk.
    max_K : int or None
        If not None, use only the first max_K Hyperwalk steps.
    seed : int
        Random seed (used only when T_init is None).
    verbose : bool
        If True, print per-step summaries and rankings.
    print_top : int
        How many top candidates to print per step when verbose=True.

    Returns
    -------
    result : dict
        {
          "T_final": [...],             # final preserved+guessed set
          "guessed_sequence": [...],    # order in which nodes were picked
          "history": [                  # info per step
             {
               "step": t,
               "chosen_node": node,
               "chosen_stats": {...},   # output row from score_candidates_multiK_hyperwalk
               "T_current": [...],
               "is_true": bool or None,
             },
             ...
          ],
        }
    """
    import random
    import numpy as np

    Em_list = list(Em)
    Em_set = set(Em_list)
    if len(Em_list) < 2:
        raise ValueError("Em must contain at least 2 nodes.")

    # ----- initial preserved set T -----
    rng = random.Random(seed)
    if T_init is None:
        n_preserve = max(1, int(alpha * len(Em_list)))
        n_preserve = min(n_preserve, len(Em_list) - 1)  # keep at least one missing
        T_cur = rng.sample(Em_list, n_preserve)
    else:
        T_cur = list(T_init)
    T_set = set(T_cur)

    # number of guesses
    if n_guesses is None:
        n_guesses = max(1, len(Em_set - T_set))

    # how many K steps to use
    K_available = len(S_steps_hyper)
    if K_available == 0:
        raise ValueError("S_steps_hyper must have at least one step (K >= 1).")
    K_use = K_available if max_K is None else min(max_K, K_available)

    if verbose:
        print(f"Initial preserved set T (size={len(T_cur)}): {T_cur}")
        print(f"Will make up to {n_guesses} greedy guesses using K=1..{K_use}.")

    guessed_sequence = []
    history = []

    for step in range(1, n_guesses + 1):
        # candidates = Vpool \ T_cur
        candidates = [j for j in Vpool if j not in T_set]
        if not candidates:
            if verbose:
                print(f"\n[Step {step}] No more candidates. Stopping.")
            break

        # Build topN_per_K structure: {K -> [topN_list_for_this_step]}
        topN_per_K = {}
        for k_idx in range(K_use):
            k = k_idx + 1
            S_k = S_steps_hyper[k_idx]
            # tiny edges T_cur ∪ {j} for all candidates
            edges = [T_cur + [j] for j in candidates]

            scored = compute_hyperedge_scores(
                edges, S_k, node_map, methods=[method]
            )
            scores = np.asarray(scored[method], dtype=float)
            if scores.size == 0:
                order = np.arange(len(candidates))
            else:
                order = np.argsort(-scores)

            N_top = min(N_top_per_K, len(candidates))
            top_nodes_k = [candidates[i] for i in order[:N_top]]
            topN_per_K[k] = [top_nodes_k]  # one "trial" for this step

        # true missing nodes (for is_true evaluation)
        missing_true = list(Em_set - T_set)

        # Multi-K scoring using ONLY Hyperwalk
        N_top_effective = min(N_top_per_K, len(candidates))
        scores = score_candidates_multiK_hyperwalk(
            topN_per_K,
            N_top=N_top_effective,
            Em=missing_true,    # only missing_true are marked is_true
            gamma=gamma,
            lambda_var=lambda_var,
        )

        if not scores:
            if verbose:
                print(f"\n[Step {step}] No scores produced. Stopping.")
            break

        # Pick best candidate
        best_node, best_stats = max(scores.items(), key=lambda kv: kv[1]["score"])
        guessed_sequence.append(best_node)
        T_cur.append(best_node)
        T_set.add(best_node)

        step_info = {
            "step": step,
            "chosen_node": best_node,
            "chosen_stats": best_stats,
            "T_current": list(T_cur),
            "is_true": best_stats.get("is_true", None),
        }
        history.append(step_info)

        if verbose:
            print(f"\n[Step {step}] Chosen node: {best_node!r} "
                  f"(score={best_stats['score']:.4f}, is_true={best_stats['is_true']})")

            # print top few candidates
            ranked = sorted(scores.items(), key=lambda kv: kv[1]["score"], reverse=True)
            print(f"Top {min(print_top, len(ranked))} candidates at this step:")
            for node, s in ranked[:print_top]:
                print(
                    f"  {node:30s} | score={s['score']:.4f} | "
                    f"is_true={s['is_true']} | "
                    f"K_min={s['K_min']} | K_span={s['K_span']} | "
                    f"mean_rank={s['mean_rank']:.2f}"
                )

    return {
        "T_final": T_cur,
        "guessed_sequence": guessed_sequence,
        "history": history,
    }

def interpret_greedy_results(
    Em,
    res_greedy_hyper,
    res_greedy_clique=None,
    label_hyper="Hyperwalk",
    label_clique="EDVW Clique",
    verbose=True,
):
    """
    Interpret the output of greedy_guess_hyperedge_multiK for one true hyperedge Em.
    Optionally compare Hyperwalk vs Clique.

    Parameters
    ----------
    Em : iterable
        Full true hyperedge nodes.
    res_greedy_hyper : dict
        Output of greedy_guess_hyperedge_multiK for Hyperwalk.
    res_greedy_clique : dict or None
        Output of greedy_guess_hyperedge_multiK for Clique (same Em), or None
        if you only want to interpret Hyperwalk.
    label_hyper, label_clique : str
        Labels used in printed output and in the returned metrics.
    verbose : bool
        If True, prints a textual interpretation.

    Returns
    -------
    summary : dict
        {
          label_hyper: { ... metrics for Hyperwalk ... },
          label_clique: { ... metrics for Clique ... }  # only if provided
        }
    """
    def _summarize_single(Em, res, label):
        Em_set = set(Em)
        T_final = set(res.get("T_final", []))
        guessed_seq = list(res.get("guessed_sequence", []))
        guessed_set = set(guessed_seq)
        history = res.get("history", [])

        # infer preserved set: T_final = T_init ∪ guessed_sequence
        T_init_set = T_final - guessed_set

        # true counts
        n_total_true = len(Em_set)
        n_preserved_true = len(T_init_set & Em_set)   # should equal len(T_init_set)
        n_missing_true = max(0, n_total_true - n_preserved_true)

        n_steps = len(history)

        per_step = []
        cum_true = 0
        hit_positions = []

        for step_info in history:
            step = step_info["step"]
            node = step_info["chosen_node"]
            # robust check against Em_set rather than trusting chosen_stats["is_true"]
            is_true = (node in Em_set)
            if is_true:
                cum_true += 1
                hit_positions.append(step)
            precision = cum_true / step if step > 0 else 0.0
            recall = cum_true / n_missing_true if n_missing_true > 0 else 0.0

            per_step.append(
                {
                    "step": step,
                    "node": node,
                    "is_true": is_true,
                    "cum_true": cum_true,
                    "precision": precision,
                    "recall": recall,
                }
            )

        n_true_guessed = cum_true
        precision_final = n_true_guessed / n_steps if n_steps > 0 else 0.0
        recall_final = n_true_guessed / n_missing_true if n_missing_true > 0 else 0.0

        # Hits@K / Recall@K
        def recall_at_K(K):
            if n_missing_true == 0 or n_steps == 0:
                return 0.0
            true_up_to_K = sum(
                1 for ps in per_step if ps["step"] <= K and ps["is_true"]
            )
            return true_up_to_K / n_missing_true

        Ks_eval = [1, 3, 5, 10, n_missing_true]  # last one is K = |missing_true|
        hits_at_K = {K: recall_at_K(K) for K in Ks_eval if K > 0}

        # step where we achieve full recall (if ever)
        full_recall_step = None
        for ps in per_step:
            if ps["recall"] >= 1.0 - 1e-12 and n_missing_true > 0:
                full_recall_step = ps["step"]
                break

        summary = {
            "label": label,
            "n_total_true": n_total_true,
            "n_preserved_true": n_preserved_true,
            "n_missing_true": n_missing_true,
            "n_steps": n_steps,
            "n_true_guessed": n_true_guessed,
            "precision_final": precision_final,
            "recall_final": recall_final,
            "hit_positions": hit_positions,     # steps where a true node was picked
            "full_recall_step": full_recall_step,
            "hits_at_K": hits_at_K,             # K -> recall@K
            "per_step": per_step,               # detailed trajectory
            "T_init": sorted(T_init_set),
            "guessed_sequence": guessed_seq,
        }
        return summary

    summary = {}

    # Hyperwalk
    sum_h = _summarize_single(Em, res_greedy_hyper, label_hyper)
    summary[label_hyper] = sum_h

    # Clique (optional)
    sum_c = None
    if res_greedy_clique is not None:
        sum_c = _summarize_single(Em, res_greedy_clique, label_clique)
        summary[label_clique] = sum_c

    if verbose:
        def _print_single(s):
            print(f"\n=== {s['label']} greedy summary ===")
            print(f"  True nodes in Em        : {s['n_total_true']}")
            print(f"  Preserved true (T_init) : {s['n_preserved_true']}")
            print(f"  Missing true to recover : {s['n_missing_true']}")
            print(f"  # greedy steps (guesses): {s['n_steps']}")
            print(f"  # true nodes guessed    : {s['n_true_guessed']}")
            print(f"  Final precision         : {s['precision_final']:.3f}")
            print(f"  Final recall            : {s['recall_final']:.3f}")
            if s["hit_positions"]:
                print(f"  Hit positions (steps)   : {s['hit_positions']}")
            else:
                print(f"  Hit positions (steps)   : none")
            if s["full_recall_step"] is not None:
                print(f"  Full recall at step     : {s['full_recall_step']}")
            else:
                print(f"  Full recall at step     : not reached")

            # Hits@K
            if s["hits_at_K"]:
                print("  Recall@K over missing_true:")
                for K in sorted(s["hits_at_K"].keys()):
                    print(f"    K={K:2d}: recall={s['hits_at_K'][K]:.3f}")

        _print_single(sum_h)
        if sum_c is not None:
            _print_single(sum_c)

            # simple side-by-side comparison at key K
            Ks_all = sorted(set(sum_h["hits_at_K"]) | set(sum_c["hits_at_K"]))
            print("\n=== Hyperwalk vs Clique (Recall@K on this edge) ===")
            for K in Ks_all:
                rh = sum_h["hits_at_K"].get(K, 0.0)
                rc = sum_c["hits_at_K"].get(K, 0.0)
                print(f"  K={K:2d}: {label_hyper}={rh:.3f}  |  {label_clique}={rc:.3f}")

    return summary

def interpret_greedy_results_aggregate(
    all_summaries,
    label_hyper="Hyperwalk",
    label_clique="EDVW Clique",
    verbose=True,
):
    """
    Aggregate interpretation of greedy_guess_hyperedge_multiK results over many edges.

    Parameters
    ----------
    all_summaries : list of dict
        Each element is the output of `interpret_greedy_results(..., verbose=False)`
        for one edge, i.e. a dict like:
            {
              "Hyperwalk": { ... per-edge metrics ... },
              "EDVW Clique": { ... metrics ... },
            }
        The keys `label_hyper` and/or `label_clique` must be present.

    label_hyper, label_clique : str
        Labels used in the per-edge summaries and in the aggregate report.

    verbose : bool
        If True, prints a textual aggregate interpretation.

    Returns
    -------
    agg : dict
        {
          label_hyper: {
             "n_edges": ...,
             "n_edges_with_missing": ...,
             "total_true": ...,
             "total_preserved_true": ...,
             "total_missing_true": ...,
             "total_true_guessed": ...,
             "total_steps": ...,
             "precision_micro": ...,
             "recall_micro": ...,
             "precision_macro_mean": ...,
             "precision_macro_std": ...,
             "recall_macro_mean": ...,
             "recall_macro_std": ...,
             "recall_at_K": {
                 K: {
                    "micro": ...,
                    "macro_mean": ...,
                    "macro_std": ...,
                 },
                 ...
             },
             "full_recall_rate": ...,
             "full_recall_step_mean": ... or None,
             "full_recall_step_std": ... or None,
          },
          label_clique: { ... }  # if present
        }
    """
    import numpy as np
    from collections import defaultdict

    def _init_agg(label):
        return {
            "label": label,
            "n_edges": 0,
            "n_edges_with_missing": 0,
            "total_true": 0,
            "total_preserved_true": 0,
            "total_missing_true": 0,
            "total_true_guessed": 0,
            "total_steps": 0,
            # macro lists
            "macro_precision_list": [],
            "macro_recall_list": [],
            # hits@K aggregation
            "hits_weighted_sum": defaultdict(float),  # sum_e hits_at_K_e[K] * n_missing_e
            "hits_macro_list": defaultdict(list),     # K -> [hits_at_K_e[K], ...]
            "hits_total_missing": defaultdict(int),   # K -> sum_e n_missing_e
            # full recall stats
            "full_recall_steps": [],                  # steps where full recall reached
        }

    # figure out which models exist
    has_hyper = any(label_hyper in s for s in all_summaries)
    has_clique = any(label_clique in s for s in all_summaries)

    aggs = {}
    if has_hyper:
        aggs[label_hyper] = _init_agg(label_hyper)
    if has_clique:
        aggs[label_clique] = _init_agg(label_clique)

    # ---------- accumulate over edges ----------
    for edge_idx, edge_summary in enumerate(all_summaries):
        for label, agg in aggs.items():
            if label not in edge_summary:
                continue
            s = edge_summary[label]

            n_total_true = s["n_total_true"]
            n_preserved_true = s["n_preserved_true"]
            n_missing_true = s["n_missing_true"]
            n_steps = s["n_steps"]
            n_true_guessed = s["n_true_guessed"]
            prec_final = s["precision_final"]
            rec_final = s["recall_final"]
            hits_at_K = s.get("hits_at_K", {})
            full_step = s.get("full_recall_step", None)

            agg["n_edges"] += 1
            agg["total_true"] += n_total_true
            agg["total_preserved_true"] += n_preserved_true
            agg["total_missing_true"] += n_missing_true
            agg["total_true_guessed"] += n_true_guessed
            agg["total_steps"] += n_steps

            if n_missing_true > 0:
                agg["n_edges_with_missing"] += 1
                agg["macro_precision_list"].append(prec_final)
                agg["macro_recall_list"].append(rec_final)

                # hits@K aggregation
                for K, rec_at_K in hits_at_K.items():
                    # micro: reconstruct total true@K as rec_at_K * n_missing_true
                    agg["hits_weighted_sum"][K] += rec_at_K * n_missing_true
                    agg["hits_total_missing"][K] += n_missing_true
                    # macro: store recall@K per edge
                    agg["hits_macro_list"][K].append(rec_at_K)

                # full recall step
                if full_step is not None:
                    agg["full_recall_steps"].append(full_step)

    # ---------- finalize aggregates ----------
    result = {}

    for label, agg in aggs.items():
        total_missing = agg["total_missing_true"]
        total_true_guessed = agg["total_true_guessed"]
        total_steps = agg["total_steps"]
        n_edges_with_missing = agg["n_edges_with_missing"]

        # micro precision/recall over all edges
        precision_micro = (total_true_guessed / total_steps) if total_steps > 0 else 0.0
        recall_micro = (total_true_guessed / total_missing) if total_missing > 0 else 0.0

        # macro
        if agg["macro_precision_list"]:
            precision_macro_mean = float(np.mean(agg["macro_precision_list"]))
            precision_macro_std = float(np.std(agg["macro_precision_list"]))
        else:
            precision_macro_mean = precision_macro_std = 0.0

        if agg["macro_recall_list"]:
            recall_macro_mean = float(np.mean(agg["macro_recall_list"]))
            recall_macro_std = float(np.std(agg["macro_recall_list"]))
        else:
            recall_macro_mean = recall_macro_std = 0.0

        # Recall@K (micro + macro)
        recall_at_K = {}
        Ks_all = sorted(agg["hits_total_missing"].keys())
        for K in Ks_all:
            tot_missing_K = agg["hits_total_missing"][K]
            if tot_missing_K > 0:
                micro_rec_K = agg["hits_weighted_sum"][K] / float(tot_missing_K)
            else:
                micro_rec_K = 0.0

            macro_list_K = agg["hits_macro_list"][K]
            if macro_list_K:
                macro_mean_K = float(np.mean(macro_list_K))
                macro_std_K = float(np.std(macro_list_K))
            else:
                macro_mean_K = macro_std_K = 0.0

            recall_at_K[K] = {
                "micro": micro_rec_K,
                "macro_mean": macro_mean_K,
                "macro_std": macro_std_K,
            }

        # full recall stats
        if agg["full_recall_steps"]:
            full_recall_rate = len(agg["full_recall_steps"]) / float(n_edges_with_missing or 1)
            full_mean = float(np.mean(agg["full_recall_steps"]))
            full_std = float(np.std(agg["full_recall_steps"]))
        else:
            full_recall_rate = 0.0
            full_mean = None
            full_std = None

        res_label = {
            "label": label,
            "n_edges": agg["n_edges"],
            "n_edges_with_missing": n_edges_with_missing,
            "total_true": agg["total_true"],
            "total_preserved_true": agg["total_preserved_true"],
            "total_missing_true": total_missing,
            "total_true_guessed": total_true_guessed,
            "total_steps": total_steps,
            "precision_micro": precision_micro,
            "recall_micro": recall_micro,
            "precision_macro_mean": precision_macro_mean,
            "precision_macro_std": precision_macro_std,
            "recall_macro_mean": recall_macro_mean,
            "recall_macro_std": recall_macro_std,
            "recall_at_K": recall_at_K,
            "full_recall_rate": full_recall_rate,
            "full_recall_step_mean": full_mean,
            "full_recall_step_std": full_std,
        }

        result[label] = res_label

    # ---------- pretty printing ----------
    if verbose:
        for label, r in result.items():
            print(f"\n================= Aggregate greedy summary: {label} =================")
            print(f"  #edges processed              : {r['n_edges']}")
            print(f"  #edges with missing true      : {r['n_edges_with_missing']}")
            print(f"  Total true nodes              : {r['total_true']}")
            print(f"  Total preserved true (T_init) : {r['total_preserved_true']}")
            print(f"  Total missing true            : {r['total_missing_true']}")
            print(f"  Total true guessed            : {r['total_true_guessed']}")
            print(f"  Total guesses (steps)         : {r['total_steps']}")
            print(f"  Micro precision               : {r['precision_micro']:.3f}")
            print(f"  Micro recall                  : {r['recall_micro']:.3f}")
            print(f"  Macro precision (mean±std)    : {r['precision_macro_mean']:.3f} ± {r['precision_macro_std']:.3f}")
            print(f"  Macro recall (mean±std)       : {r['recall_macro_mean']:.3f} ± {r['recall_macro_std']:.3f}")
            print(f"  Full recall rate              : {r['full_recall_rate']:.3f}")
            if r["full_recall_step_mean"] is not None:
                print(f"  Full recall step (mean±std)   : {r['full_recall_step_mean']:.2f} ± {r['full_recall_step_std']:.2f}")
            else:
                print(f"  Full recall step (mean±std)   : n/a")

            if r["recall_at_K"]:
                print("\n  Recall@K over missing_true (micro + macro):")
                for K in sorted(r["recall_at_K"].keys()):
                    recK = r["recall_at_K"][K]
                    print(
                        f"    K={K:2d}: micro={recK['micro']:.3f} | "
                        f"macro_mean={recK['macro_mean']:.3f} ± {recK['macro_std']:.3f}"
                    )

        # If both models present, print a quick side-by-side Recall@K comparison
        if has_hyper and has_clique:
            r_h = result[label_hyper]
            r_c = result[label_clique]
            Ks_all = sorted(set(r_h["recall_at_K"].keys()) | set(r_c["recall_at_K"].keys()))
            print("\n================= Hyperwalk vs EDVW Clique: Recall@K (micro) =================")
            for K in Ks_all:
                rh = r_h["recall_at_K"].get(K, {}).get("micro", 0.0)
                rc = r_c["recall_at_K"].get(K, {}).get("micro", 0.0)
                print(f"  K={K:2d}: {label_hyper}={rh:.3f}  |  {label_clique}={rc:.3f}")

    return result


def guess_neighbors_pipeline_old_multiK(
    Em,
    S_steps,
    Vpool,
    node_map,
    trial,
    K,
    alpha=0.5,
    seed=42,
    n_passes=5,
    pivot_strategy="cycle",   # "cycle" or "first"
    early_stop=True,
    patience=1,
    report_trace=True,
    dedupe_by="set",          # "set" (order-independent) or "ordered"
    *,
    # NEW: multi-K Hyperwalk-style greedy option
    use_multiK: bool = False,
    N_top_per_K: int = 50,    # Top-N per K for multi-K scoring
    gamma: float = 0.5,       # hyperparameter for score_candidates_multiK_hyperwalk
    lambda_var: float = 1.0,  # idem
    max_K: int = None,        # if not None, limit # of K steps for multi-K
):
    """
    Iterative refinement with deduplication:
    - After building a completed guess (post-refinement), we only add it once
      per unique (preserved, guessed) pair, according to `dedupe_by`.
    - Returns (trials_out, num_duplicates_skipped).

    NEW:
      - If `use_multiK=False` (default): original single-K greedy is used.
      - If `use_multiK=True`:
          * At each greedy step, we build a {K -> Top-N candidates} structure
            and call `score_candidates_multiK_hyperwalk` to compute a multi-K
            score per candidate, then pick the argmax.
      - The OUTPUT FORMAT IS UNCHANGED: each trial dict still has
        'guessed', 'completed', 'score', 'correct', 'correct_ratio', etc.
    """
    import random
    import numpy as np

    rng = random.Random(seed)

    # Normalize & precompute some globals for inner functions
    Em_list = list(Em)
    Em_set = set(Em_list)
    V_pool  = sorted(set(Vpool))  # stable tie-breaking

    m = len(Em_list)
    if m == 0:
        return [], 0

    # how many K steps to use for multi-K scoring
    K_available = len(S_steps)
    if K_available == 0:
        raise ValueError("S_steps must contain at least one matrix.")
    if max_K is None:
        K_use_multiK = min(K_available, K) if K is not None else K_available
    else:
        K_use_multiK = min(K_available, max_K, K if K is not None else K_available)
    K_use_multiK = max(1, K_use_multiK)

    S_last = S_steps[-1]
    trials_out = []

    # For deduplication
    seen = set()
    num_duplicates_skipped = 0

    # ---------- Single-K greedy (original behavior) ----------
    def greedy_fill_singleK(preserved, must_keep, need, S_steps, V_pool, node_map, K):
        chosen = list(must_keep)
        used = set(preserved) | set(must_keep)
        for t in range(need):
            best_j, best_score = None, float("-inf")
            S_curr = S_steps[min(t, K - 1)]
            for j in V_pool:
                if j in used:
                    continue
                cand_edge = preserved + chosen + [j]
                scored = compute_hyperedge_scores(
                    [cand_edge], S_curr, node_map, methods=['js_generalized']
                )
                s = float(scored['js_generalized'][0])
                if s > best_score:
                    best_score, best_j = s, j
            if best_j is None:
                break
            chosen.append(best_j)
            used.add(best_j)
        return chosen

    # ---------- Multi-K Hyperwalk-style greedy (new behavior) ----------
    def greedy_fill_multiK(preserved, must_keep, need, S_steps, V_pool, node_map):
        """
        At each step:
          - candidates = Vpool \ (preserved ∪ chosen)
          - For each k=1..K_use_multiK:
              * score tiny edges preserved+chosen+{j} for all candidates
              * keep Top-N_per_K candidates → topN_per_K[k] (one "trial")
          - Compute multi-K scores via score_candidates_multiK_hyperwalk
          - Pick argmax and add to chosen
        """
        from collections import defaultdict

        chosen = list(must_keep)
        used = set(preserved) | set(must_keep)

        while len(chosen) < len(must_keep) + need:
            candidates = [j for j in V_pool if j not in used]
            if not candidates:
                break

            # Build Top-N-per-K structure: {K -> [top_nodes_list_for_this_step]}
            topN_per_K = {}
            for k_idx in range(K_use_multiK):
                k = k_idx + 1
                S_k = S_steps[k_idx]
                edges = [preserved + chosen + [j] for j in candidates]

                scored = compute_hyperedge_scores(
                    edges, S_k, node_map, methods=['js_generalized']
                )
                scores = np.asarray(scored['js_generalized'], dtype=float)
                if scores.size == 0:
                    order = np.arange(len(candidates))
                else:
                    order = np.argsort(-scores)

                N_top_eff = min(N_top_per_K, len(candidates))
                top_nodes_k = [candidates[i] for i in order[:N_top_eff]]
                topN_per_K[k] = [top_nodes_k]  # one "trial" for this step

            # true missing nodes (for is_true flag, not for scoring itself)
            T_set_local = set(preserved) | set(chosen)
            missing_true = list(Em_set - T_set_local)

            # Multi-K scoring using Hyperwalk meta-score
            N_top_effective = min(N_top_per_K, len(candidates))
            scores_dict = score_candidates_multiK_hyperwalk(
                topN_per_K,
                N_top=N_top_effective,
                Em=missing_true,
                gamma=gamma,
                lambda_var=lambda_var,
            )

            if not scores_dict:
                break

            # Pick best candidate by multi-K score
            best_node, best_stats = max(
                scores_dict.items(), key=lambda kv: kv[1]["score"]
            )
            chosen.append(best_node)
            used.add(best_node)

        return chosen

    # ---------- Wrapper to choose which greedy to use ----------
    def greedy_fill(preserved, must_keep, need, S_steps, V_pool, node_map, K):
        if use_multiK:
            return greedy_fill_multiK(preserved, must_keep, need, S_steps, V_pool, node_map)
        else:
            return greedy_fill_singleK(preserved, must_keep, need, S_steps, V_pool, node_map, K)

    # ---------- Final edge scoring (unchanged) ----------
    def score_edge(nodes_tuple, S_last, node_map):
        scored_final = compute_hyperedge_scores(
            [list(nodes_tuple)], S_last, node_map, methods=['js_generalized']
        )
        return float(scored_final['js_generalized'][0])

    # ---------- Main trials loop (unchanged logic) ----------
    if pivot_strategy not in ("cycle", "first"):
        raise ValueError("pivot_strategy must be 'cycle' or 'first'.")

    num_preserve = max(1, int(alpha * m))
    num_missing  = m - num_preserve
    if num_missing <= 0:
        raise ValueError("alpha is too high; no nodes left to guess.")

    for trial_idx in range(trial):
        # preserved subset
        preserved_list = rng.sample(Em_list, num_preserve)
        target_missing = [x for x in Em_list if x not in preserved_list]

        # initial greedy
        guessed = greedy_fill(
            preserved=preserved_list,
            must_keep=[],
            need=num_missing,
            S_steps=S_steps,
            V_pool=V_pool,
            node_map=node_map,
            K=K,
        )
        completed = tuple(list(preserved_list) + guessed)
        best_score = score_edge(completed, S_last, node_map)

        trace = []
        if report_trace:
            trace.append({
                'pass': 0,
                'pivot': None,
                'completed': completed,
                'score': best_score
            })

        # refinement
        no_improve_passes = 0

        for p in range(1, n_passes + 1):
            if not guessed:
                break
            pivot = (
                guessed[(p - 1) % len(guessed)]
                if pivot_strategy == "cycle"
                else guessed[0]
            )
            must_keep = [pivot]
            need = max(0, num_missing - len(must_keep))

            new_guessed = greedy_fill(
                preserved=preserved_list,
                must_keep=must_keep,
                need=need,
                S_steps=S_steps,
                V_pool=V_pool,
                node_map=node_map,
                K=K,
            )
            new_completed = tuple(list(preserved_list) + new_guessed)
            new_score = score_edge(new_completed, S_last, node_map)

            improved = new_score > best_score
            if improved:
                guessed = list(new_guessed)
                completed = new_completed
                best_score = new_score
                no_improve_passes = 0
            else:
                no_improve_passes += 1

            if report_trace:
                trace.append({
                    'pass': p,
                    'pivot': pivot,
                    'completed': new_completed,
                    'score': new_score,
                    'accepted': bool(improved)
                })

            if early_stop and no_improve_passes >= patience:
                break

        # correctness
        correct = tuple(g for g in guessed if g in target_missing)
        correct_count = len(correct)
        denom = len(target_missing)
        correct_ratio = (correct_count / denom) if denom > 0 else 1.0

        # ---- Deduplication key (unchanged) ----
        if dedupe_by == "set":
            key = (frozenset(preserved_list), frozenset(guessed))
        elif dedupe_by == "ordered":
            key = (tuple(preserved_list), tuple(guessed))
        else:
            raise ValueError("dedupe_by must be 'set' or 'ordered'.")

        if key in seen:
            num_duplicates_skipped += 1
            continue
        seen.add(key)

        trials_out.append({
            'trial_number': trial_idx,
            'preserved': tuple(preserved_list),
            'guessed':   list(guessed),
            'completed': completed,
            'score':     best_score,  # last-step score (still single-K S_last)
            'target_missing': tuple(target_missing),
            'correct':   correct,
            'correct_count': int(correct_count),
            'correct_ratio': float(correct_ratio),
            **({'trace': trace} if report_trace else {})
        })

    return trials_out, num_duplicates_skipped

def plot_greedy_summary_for_edge(
    Em,
    trials_by_model,
    title_prefix="",
    *,
    show=True,
):
    """
    For a single true hyperedge Em, summarize + plot performance of several
    models (e.g. baseline/multiK Hyperwalk/Clique).

    Parameters
    ----------
    Em : iterable
        True hyperedge nodes (used only for title).
    trials_by_model : dict[str, list[dict]]
        Mapping model label -> list of trial dicts (from guess_neighbors_pipeline).
        Example:
            {
              "Hyperwalk K=1":   trials_baseline_hyperwalk,
              "Hyperwalk multiK": trials_multiK_hyperwalk,
              "Clique K=1":      trials_baseline_clique,
              "Clique multiK":   trials_multiK_clique,
            }
    title_prefix : str
        Prefix for the plot title (e.g. f"|Em|={len(Em)}").
    show : bool
        If True, call plt.show().

    Returns
    -------
    summary_edge : dict
        model_label -> stats dict as returned by summarize_single_trials_list.
    """
    import matplotlib.pyplot as plt
    import numpy as np

    # ---- build per-model summaries ----
    summary_edge = {}
    for model_label, trials in trials_by_model.items():
        s = summarize_single_trials_list(trials, label=model_label)
        summary_edge[model_label] = s

    # ---- prepare data for plotting (skip models with no trials) ----
    labels = []
    means = []
    stds = []

    for model_label, s in summary_edge.items():
        if s is None:
            continue
        labels.append(model_label)
        means.append(s["mean_correct_ratio"])
        stds.append(s["std_correct_ratio"])

    if not labels:
        return summary_edge  # nothing to plot

    x = np.arange(len(labels))

    plt.figure(figsize=(8, 4))
    plt.bar(
        x,
        means,
        yerr=stds,
        capsize=4,
        alpha=0.8,
    )
    plt.xticks(x, labels, rotation=20, ha="right")
    plt.ylabel("Mean correct ratio (per trial)")
    edge_part = f"|Em|={len(list(Em))}"
    if title_prefix:
        title = f"{title_prefix} – {edge_part}"
    else:
        title = f"Greedy guessing summary for edge ({edge_part})"
    plt.title(title)
    plt.ylim(0, 1.05)

    # annotate bars
    for xi, m in zip(x, means):
        plt.text(xi, m + 0.02, f"{m:.2f}", ha="center", va="bottom")

    plt.tight_layout()
    if show:
        plt.show()

    return summary_edge


def summarize_single_trials_list(trials, label=None):
    """
    Summarize a list of trial dicts from guess_neighbors_pipeline(...).

    Each trial is expected to have keys:
      - 'correct_count'
      - 'correct_ratio'
      - 'target_missing'
      - 'guessed'

    Returns a dict with basic stats. If trials is empty, returns None.
    """
    import numpy as np

    if not trials:
        return None

    n_trials = len(trials)
    n_missing_true = len(trials[0]["target_missing"])
    n_guessed = len(trials[0]["guessed"])

    correct_counts = np.array([t["correct_count"] for t in trials], dtype=float)
    correct_ratios = np.array([t["correct_ratio"] for t in trials], dtype=float)

    mean_correct_count = float(correct_counts.mean())
    std_correct_count = float(correct_counts.std(ddof=0))
    mean_correct_ratio = float(correct_ratios.mean())
    std_correct_ratio = float(correct_ratios.std(ddof=0))
    hit_rate = float((correct_counts > 0).mean())  # fraction of trials with ≥1 hit

    return {
        "label": label,
        "n_trials": n_trials,
        "n_missing_true": n_missing_true,
        "n_guessed": n_guessed,
        "mean_correct_count": mean_correct_count,
        "std_correct_count": std_correct_count,
        "mean_correct_ratio": mean_correct_ratio,
        "std_correct_ratio": std_correct_ratio,
        "hit_rate": hit_rate,
        # keep raw arrays so we can aggregate across edges later
        "correct_counts": correct_counts,
        "correct_ratios": correct_ratios,
    }



def aggregate_greedy_summaries_all_edges(edge_summaries):
    """
    Combine per-edge summaries (returned by plot_greedy_summary_for_edge)
    into global metrics per model, across all edges.

    Parameters
    ----------
    edge_summaries : list[dict]
        Each dict: model_label -> stats dict (from summarize_single_trials_list).

    Returns
    -------
    global_summary : dict
        model_label -> {
           "n_edges": ...,
           "n_trials_total": ...,
           "mean_correct_count": ...,
           "std_correct_count": ...,
           "mean_correct_ratio": ...,
           "std_correct_ratio": ...,
           "hit_rate": ...,
        }
    """
    from collections import defaultdict
    import numpy as np

    model_to_counts = defaultdict(list)
    model_to_ratios = defaultdict(list)
    model_to_n_edges = defaultdict(int)

    for edge_summary in edge_summaries:
        for model_label, stats in edge_summary.items():
            if stats is None:
                continue
            model_to_counts[model_label].append(stats["correct_counts"])
            model_to_ratios[model_label].append(stats["correct_ratios"])
            model_to_n_edges[model_label] += 1

    global_summary = {}
    for model_label in model_to_counts:
        # flatten across edges
        arr_counts = np.concatenate(model_to_counts[model_label])
        arr_ratios = np.concatenate(model_to_ratios[model_label])

        n_trials_total = arr_counts.size
        mean_count = float(arr_counts.mean())
        std_count = float(arr_counts.std(ddof=0))
        mean_ratio = float(arr_ratios.mean())
        std_ratio = float(arr_ratios.std(ddof=0))
        hit_rate = float((arr_counts > 0).mean())

        global_summary[model_label] = {
            "n_edges": model_to_n_edges[model_label],
            "n_trials_total": int(n_trials_total),
            "mean_correct_count": mean_count,
            "std_correct_count": std_count,
            "mean_correct_ratio": mean_ratio,
            "std_correct_ratio": std_ratio,
            "hit_rate": hit_rate,
        }

    return global_summary

def guess_neighbors_pipeline(
    Em,
    S_steps,
    Vpool,
    node_map,
    trial,
    K,
    alpha=0.5,
    seed=42,
    n_passes=1,
    pivot_strategy="cycle",   # "cycle" or "first"
    early_stop=True,
    patience=1,
    report_trace=True,
    dedupe_by="set",          # "set" (order-independent) or "ordered"
    *,
    # multi-K ranking based on Top-N stability across K
    multiK_mode: str = "singleK",   # {"singleK","topN","intersection","common","consecutive"}
    N_top_per_K: int = 50,          # Top-N per K when multiK_mode != "singleK"
    max_K: int = None,              # if not None, limit # of K steps for multi-K
    # NEW: control whether we recompute ranking at each greedy step
    recompute_ranking_each_step: bool = True,
):
    """
    Iterative refinement with deduplication.

    - After building a completed guess (post-refinement), we only add it once
      per unique (preserved, guessed) pair, according to `dedupe_by`.
    - Returns (trials_out, num_duplicates_skipped).

    Modes
    -----
    multiK_mode = "singleK" (default):
        Single-K greedy using only one walk length at each step (up to K),
        i.e. we score candidates with S_steps[min(t, K-1)].

    multiK_mode in {"topN", "intersection", "common", "consecutive"}:
        Use ALL walk lengths up to K_use and build Top-N(K) candidate sets,
        then rank candidates according to:

          - "topN":
                For each K, take Top-N(K) of candidates by JS score.
                Primary score:
                    freq_j = # of K such that j ∈ Top-N(K).
                Tie-breaker: mean JS score over K.

          - "intersection":
                For each K, take Top-N(K).
                Let I = ⋂_K Top-N(K).
                Candidates in I get freq_j = 1, others 0.
                Tie-breaker: mean JS score over K.
                If I is empty, this reduces to ranking by mean JS score.

          - "common":
                For each K, define
                    C_K = Top-N(1) ∩ Top-N(K).
                Primary score:
                    freq_j = # of K such that j ∈ C_K.
                Tie-breaker: mean JS score over K.
                If all freq_j = 0, this reduces to ranking by mean JS score.

          - "consecutive":
                For each K, take Top-N(K).
                For each transition K→K+1:
                    ops_j   += 1  for all j ∈ Top-N(K)
                    stays_j += 1  for all j ∈ Top-N(K) ∩ Top-N(K+1)
                Define consecutive stability:
                    stability_j = stays_j / ops_j if ops_j > 0 else 0
                Primary score:
                    freq_j = stability_j
                Tie-breaker: mean JS score over K.
                If there is no K→K+1 transition (only K=1), this falls back
                to "topN" semantics.

    Ranking recomputation
    ---------------------
    recompute_ranking_each_step = True  (default):
        Greedy behavior: at each step t, scores / Top-N sets are recomputed
        using the current 'chosen' set.

    recompute_ranking_each_step = False:
        Static ranking within a greedy call:
          - For singleK: scores are computed once for edges
                preserved + must_keep + {j}
            and the top `need` candidates are taken in that fixed order.
          - For multiK modes: Top-N(K) sets, freq_j and mean scores are
            computed once with
                preserved + must_keep + {j}
            and the top `need` candidates are taken according to the fixed
            (freq_j, mean_score_j) order.

    The OUTPUT FORMAT IS UNCHANGED.
    """
    import random
    import numpy as np

    rng = random.Random(seed)

    # Normalize & precompute some globals for inner functions
    Em_list = list(Em)
    Em_set = set(Em_list)  # not used in scoring, but available if needed
    V_pool = sorted(set(Vpool))  # stable tie-breaking

    m = len(Em_list)
    if m == 0:
        return [], 0

    K_available = len(S_steps)
    if K_available == 0:
        raise ValueError("S_steps must contain at least one matrix.")

    # how many K steps to use for multi-K scoring
    if max_K is None:
        K_use_multiK = min(K_available, K) if K is not None else K_available
    else:
        K_use_multiK = min(K_available, max_K, K if K is not None else K_available)
    K_use_multiK = max(1, K_use_multiK)

    multiK_mode_norm = str(multiK_mode).lower()
    valid_modes = {"singlek", "topn", "intersection", "common", "consecutive"}
    if multiK_mode_norm not in valid_modes:
        raise ValueError(
            "multiK_mode must be one of {'singleK','topN','intersection','common','consecutive'}"
        )

    S_last = S_steps[-1]
    trials_out = []

    # For deduplication
    seen = set()
    num_duplicates_skipped = 0

    # ---------- Single-K greedy (supports static/dynamic ranking) ----------
    def greedy_fill_singleK(preserved, must_keep, need, S_steps, V_pool, node_map, K):
        chosen = list(must_keep)
        used_initial = set(preserved) | set(must_keep)

        # Static ranking: compute scores once, pick top `need` in that order.
        if not recompute_ranking_each_step:
            if need <= 0:
                return chosen

            if K is None:
                k_idx = 0
            else:
                k_idx = max(0, min(K - 1, len(S_steps) - 1))
            S_curr = S_steps[k_idx]

            candidates = [j for j in V_pool if j not in used_initial]
            if not candidates:
                return chosen

            edges = [preserved + chosen + [j] for j in candidates]  # chosen == must_keep
            scored = compute_hyperedge_scores(
                edges, S_curr, node_map, methods=["js_generalized"]
            )
            scores = np.asarray(scored["js_generalized"], dtype=float)
            if scores.size == 0:
                scores = np.zeros(len(candidates), dtype=float)

            order = np.argsort(-scores)
            N_take = min(need, len(candidates))
            for idx in order[:N_take]:
                chosen.append(candidates[idx])
            return chosen

        # Dynamic ranking: recompute at each greedy step (original behavior).
        used = set(used_initial)
        for t in range(need):
            best_j, best_score = None, float("-inf")
            # use S_steps[min(t, K-1)] up to K, then stay at K
            k_idx = min(t, max(0, K - 1)) if K is not None else t
            k_idx = max(0, min(k_idx, len(S_steps) - 1))
            S_curr = S_steps[k_idx]
            for j in V_pool:
                if j in used:
                    continue
                cand_edge = preserved + chosen + [j]
                scored = compute_hyperedge_scores(
                    [cand_edge], S_curr, node_map, methods=["js_generalized"]
                )
                s = float(scored["js_generalized"][0])
                if s > best_score:
                    best_score, best_j = s, j
            if best_j is None:
                break
            chosen.append(best_j)
            used.add(best_j)
        return chosen

    # ---------- Multi-K greedy using Top-N stability semantics ----------
    def greedy_fill_multiK(preserved, must_keep, need, S_steps, V_pool, node_map):
        """
        At each step (or once, if static ranking):
          - candidates = Vpool \\ (preserved ∪ chosen)
          - For each k = 1..K_use_multiK:
              * score tiny edges preserved+chosen+{j} for all candidates
              * obtain an ordering of candidates by JS score
              * keep Top-N_per_K candidates → TopN_k
          - Depending on multiK_mode_norm, compute a (freq_j, mean_score_j)
            pair for each candidate j.
          - If dynamic ranking: recompute this at every greedy step and
            pick a single argmax to add.
          - If static ranking: compute once and take the top `need` candidates
            in that fixed order.
        """
        chosen = list(must_keep)
        used_initial = set(preserved) | set(must_keep)

        # Helper: compute freq_dict and mean_score_dict for a given 'chosen' set
        def _compute_multiK_stats(chosen_local):
            candidates = [j for j in V_pool if j not in (set(preserved) | set(chosen_local))]
            if not candidates:
                return [], {}, {}

            n_cand = len(candidates)
            scores_per_k = []     # list of arrays, shape per k: (n_cand,)
            topN_sets = []        # sets of Top-N per k

            for k_idx in range(K_use_multiK):
                S_k = S_steps[k_idx]
                edges = [preserved + chosen_local + [j] for j in candidates]

                scored = compute_hyperedge_scores(
                    edges, S_k, node_map, methods=["js_generalized"]
                )
                scores = np.asarray(scored["js_generalized"], dtype=float)
                if scores.size == 0:
                    scores = np.zeros(len(candidates), dtype=float)

                scores_per_k.append(scores)

                order = np.argsort(-scores)
                N_eff = min(N_top_per_K, n_cand)
                top_nodes_k = [candidates[i] for i in order[:N_eff]]
                topN_sets.append(set(top_nodes_k))

            scores_per_k = np.vstack(scores_per_k)  # shape (K_use_multiK, n_cand)
            mean_scores = scores_per_k.mean(axis=0)
            mean_score_dict = {
                j: float(mean_scores[i]) for i, j in enumerate(candidates)
            }

            # --- compute freq_j according to multiK_mode_norm ---
            freq_dict = {j: 0.0 for j in candidates}

            if multiK_mode_norm in {"topn", "consecutive"}:
                # First compute plain Top-N frequency; for "consecutive" we
                # will possibly refine this into stays/ops below.
                for nodes_k in topN_sets:
                    for j in nodes_k:
                        freq_dict[j] += 1.0

            elif multiK_mode_norm == "intersection":
                inter = set.intersection(*topN_sets) if topN_sets else set()
                for j in inter:
                    freq_dict[j] = 1.0

            elif multiK_mode_norm == "common":
                # C_K = TopN_1 ∩ TopN_K
                if topN_sets:
                    base_set = topN_sets[0]
                    for nodes_k in topN_sets:
                        common_set = base_set & nodes_k
                        for j in common_set:
                            freq_dict[j] += 1.0

            # --- refine to consecutive stability if requested and possible ---
            if multiK_mode_norm == "consecutive" and len(topN_sets) >= 2:
                stays_dict = {j: 0 for j in candidates}
                ops_dict = {j: 0 for j in candidates}

                for k_idx in range(len(topN_sets) - 1):
                    prev = topN_sets[k_idx]
                    curr = topN_sets[k_idx + 1]
                    survivors = prev & curr

                    for j in prev:
                        ops_dict[j] += 1
                    for j in survivors:
                        stays_dict[j] += 1

                # Replace freq_j with stability_j = stays / ops where defined
                for j in candidates:
                    ops = ops_dict[j]
                    if ops > 0:
                        stability_j = stays_dict[j] / float(ops)
                        freq_dict[j] = stability_j
                    else:
                        # if a node never appears in Top-N(K), keep its freq
                        # (which should be 0.0 from the initial topN pass)
                        freq_dict[j] = float(freq_dict[j])

            return candidates, freq_dict, mean_score_dict

        # --- Static ranking: compute once, take top `need` ---
        if not recompute_ranking_each_step:
            if need <= 0:
                return chosen

            candidates, freq_dict, mean_score_dict = _compute_multiK_stats(chosen)
            if not candidates:
                return chosen

            ranked = sorted(
                candidates,
                key=lambda j: (freq_dict[j], mean_score_dict[j]),
                reverse=True,
            )
            for j in ranked:
                if len(chosen) >= len(must_keep) + need:
                    break
                chosen.append(j)
            return chosen

        # --- Dynamic ranking: recompute at each greedy step ---
        used = set(used_initial)
        while len(chosen) < len(must_keep) + need:
            candidates, freq_dict, mean_score_dict = _compute_multiK_stats(chosen)
            if not candidates:
                break

            best_j = max(
                candidates,
                key=lambda j: (freq_dict[j], mean_score_dict[j]),
            )
            chosen.append(best_j)
            used.add(best_j)

        return chosen

    # ---------- Wrapper to choose which greedy to use ----------
    def greedy_fill(preserved, must_keep, need, S_steps, V_pool, node_map, K):
        if multiK_mode_norm == "singlek":
            return greedy_fill_singleK(
                preserved, must_keep, need, S_steps, V_pool, node_map, K
            )
        else:
            return greedy_fill_multiK(
                preserved, must_keep, need, S_steps, V_pool, node_map
            )

    # ---------- Final edge scoring (unchanged) ----------
    def score_edge(nodes_tuple, S_last, node_map):
        scored_final = compute_hyperedge_scores(
            [list(nodes_tuple)], S_last, node_map, methods=["js_generalized"]
        )
        return float(scored_final["js_generalized"][0])

    # ---------- Main trials loop (unchanged logic) ----------
    if pivot_strategy not in ("cycle", "first"):
        raise ValueError("pivot_strategy must be 'cycle' or 'first'.")

    num_preserve = max(1, int(alpha * m))
    num_missing = m - num_preserve
    if num_missing <= 0:
        raise ValueError("alpha is too high; no nodes left to guess.")

    for trial_idx in range(trial):
        # preserved subset
        preserved_list = rng.sample(Em_list, num_preserve)
        target_missing = [x for x in Em_list if x not in preserved_list]

        # initial greedy
        guessed = greedy_fill(
            preserved=preserved_list,
            must_keep=[],
            need=num_missing,
            S_steps=S_steps,
            V_pool=V_pool,
            node_map=node_map,
            K=K,
        )
        completed = tuple(list(preserved_list) + guessed)
        best_score = score_edge(completed, S_last, node_map)

        trace = []
        if report_trace:
            trace.append(
                {
                    "pass": 0,
                    "pivot": None,
                    "completed": completed,
                    "score": best_score,
                }
            )

        # refinement
        no_improve_passes = 0

        for p in range(1, n_passes + 1):
            if not guessed:
                break
            pivot = (
                guessed[(p - 1) % len(guessed)]
                if pivot_strategy == "cycle"
                else guessed[0]
            )
            must_keep = [pivot]
            need = max(0, num_missing - len(must_keep))

            new_guessed = greedy_fill(
                preserved=preserved_list,
                must_keep=must_keep,
                need=need,
                S_steps=S_steps,
                V_pool=V_pool,
                node_map=node_map,
                K=K,
            )
            new_completed = tuple(list(preserved_list) + new_guessed)
            new_score = score_edge(new_completed, S_last, node_map)

            improved = new_score > best_score
            if improved:
                guessed = list(new_guessed)
                completed = new_completed
                best_score = new_score
                no_improve_passes = 0
            else:
                no_improve_passes += 1

            if report_trace:
                trace.append(
                    {
                        "pass": p,
                        "pivot": pivot,
                        "completed": new_completed,
                        "score": new_score,
                        "accepted": bool(improved),
                    }
                )

            if early_stop and no_improve_passes >= patience:
                break

        # correctness
        correct = tuple(g for g in guessed if g in target_missing)
        correct_count = len(correct)
        denom = len(target_missing)
        correct_ratio = (correct_count / denom) if denom > 0 else 1.0

        # ---- Deduplication key (unchanged) ----
        if dedupe_by == "set":
            key = (frozenset(preserved_list), frozenset(guessed))
        elif dedupe_by == "ordered":
            key = (tuple(preserved_list), tuple(guessed))
        else:
            raise ValueError("dedupe_by must be 'set' or 'ordered'.")

        if key in seen:
            num_duplicates_skipped += 1
            continue
        seen.add(key)

        trial_record = {
            "trial_number": trial_idx,
            "preserved": tuple(preserved_list),
            "guessed": list(guessed),
            "completed": completed,
            "score": best_score,
            "target_missing": tuple(target_missing),
            "correct": correct,
            "correct_count": int(correct_count),
            "correct_ratio": float(correct_ratio),
        }
        if report_trace:
            trial_record["trace"] = trace

        trials_out.append(trial_record)

    return trials_out, num_duplicates_skipped



def aggregate_stable_nodes_across_edges(
    Em_all: Iterable[Iterable[Any]],
    S_steps_models: Sequence[Sequence[Any]],
    Vpool: Iterable[Any],
    node_map: Mapping[Any, int],
    *,
    N_top: int = 10,
    alpha: float = 0.5,
    n_trials: int = 1,
    method: str = "js_generalized",
    labels: Optional[Sequence[str]] = None,
    seed: int = 123,
    common_nodes_source: str = "intersection",  # "intersection" or "topN"
    only_true_common: bool = False,
    min_edges_stable: int = 1,                 # filter: at least this many Em where stable
    max_nodes_to_show: int = 30,
    make_plots: bool = True,
) -> Dict[str, Any]:
    """
    Hypothesis test: Across all Em, which nodes are consistently stable in Top-N
    across K, and how many of them are fake vs true?

    'Stable in Top-N across K' is defined via `plot_topN_stability_over_K_for_models`,
    using `common_nodes_source` ("intersection" = intersection of TopN(K) over K).

    For each model:
      - For each edge Em:
          * Get nodes that are stable in Top-N across K (res["common_nodes"][label]).
          * Count how often each node appears as stable, and whether it was true or fake
            for that Em (true <=> node ∈ Em).
      - Aggregate across all Em, compute per-node stats.

    Returns
    -------
    summary : dict
        {
          "n_edges": int,
          "per_model": {
            label: {
              "nodes": [
                {
                  "node": ...,
                  "stable_edges": ...,
                  "stable_rate": ...,
                  "stable_true_edges": ...,
                  "stable_fake_edges": ...,
                  "total_true_edges": ...,
                  "share_true_when_stable": ...,
                },
                ...
              ],
              "n_nodes_kept": int,
            },
            ...
          },
        }
    """
    # --- normalize labels ---
    if labels is None:
        labels = [f"Model-{i+1}" for i in range(len(S_steps_models))]
    else:
        labels = list(labels)
        if len(labels) < len(S_steps_models):
            labels += [f"Model-{i+1}" for i in range(len(labels), len(S_steps_models))]
        elif len(labels) > len(S_steps_models):
            labels = labels[:len(S_steps_models)]

    # global_stats[label][node] = dict(...)
    global_stats: Dict[str, Dict[Any, Dict[str, float]]] = {
        lbl: defaultdict(
            lambda: {
                "stable_edges": 0,        # #Em where node is stable across K
                "stable_true_edges": 0,   # #Em where node is stable AND node ∈ Em
                "stable_fake_edges": 0,   # #Em where node is stable AND node ∉ Em
                "total_true_edges": 0,    # #Em where node ∈ Em (regardless of stability)
            }
        )
        for lbl in labels
    }

    Vpool_list = list(Vpool)
    n_edges_processed = 0

    for edge_idx, Em in tqdm(enumerate(Em_all)):
        Em_list = list(Em)
        if len(Em_list) < 2:
            # skip degenerate edges
            continue
        Em_set = set(Em_list)

        # vary seed slightly per edge to avoid identical preserved splits
        local_seed = seed + edge_idx

        # --- call your existing function for a single Em ---
        res = plot_topN_stability_over_K_for_models(
            Em=Em_list,
            S_steps_models=S_steps_models,
            Vpool=Vpool_list,
            node_map=node_map,
            N_top=N_top,
            alpha=alpha,
            n_trials=n_trials,
            method=method,
            labels=labels,
            seed=local_seed,
            show_purity=False,             # we don't need purity here
            show_common_nodes=True,
            max_common_nodes_to_plot=N_top,  # just a cap for that function
            common_nodes_source=common_nodes_source,
            only_true_common=only_true_common,
            do_plots=False,
        )

        n_edges_processed += 1

        # For each model, count appearances of true nodes in this Em
        for lbl in labels:
            for node in Em_set:
                global_stats[lbl][node]["total_true_edges"] += 1

        # Extract stable nodes for this Em from res["common_nodes"]
        common_per_model = res.get("common_nodes", {})
        for lbl, node_list in common_per_model.items():
            for entry in node_list:
                node = entry["node"]
                # rely on entry["is_true"], but make it robust to its absence
                is_true_here = entry.get("is_true", node in Em_set)

                stats = global_stats[lbl][node]
                stats["stable_edges"] += 1
                if is_true_here:
                    stats["stable_true_edges"] += 1
                else:
                    stats["stable_fake_edges"] += 1

    # ---------- build summary ----------
    summary: Dict[str, Any] = {
        "n_edges": n_edges_processed,
        "per_model": {},
    }

    for lbl in labels:
        model_stats = global_stats[lbl]
        nodes_summary: List[Dict[str, Any]] = []

        for node, stats in model_stats.items():
            stable_edges = stats["stable_edges"]
            if stable_edges < min_edges_stable:
                continue

            total_true_edges = stats["total_true_edges"]
            stable_true = stats["stable_true_edges"]
            stable_fake = stats["stable_fake_edges"]

            share_true_when_stable = (
                stable_true / stable_edges if stable_edges > 0 else 0.0
            )
            stable_rate = (
                stable_edges / n_edges_processed if n_edges_processed > 0 else 0.0
            )

            nodes_summary.append(
                {
                    "node": node,
                    "stable_edges": int(stable_edges),
                    "stable_rate": float(stable_rate),
                    "stable_true_edges": int(stable_true),
                    "stable_fake_edges": int(stable_fake),
                    "total_true_edges": int(total_true_edges),
                    "share_true_when_stable": float(share_true_when_stable),
                }
            )

        # sort by "how often stable"
        nodes_summary.sort(key=lambda d: d["stable_edges"], reverse=True)

        summary["per_model"][lbl] = {
            "nodes": nodes_summary,
            "n_nodes_kept": len(nodes_summary),
        }

    # ---------- plots ----------
    if make_plots and n_edges_processed > 0:
        for lbl in labels:
            model_info = summary["per_model"].get(lbl, {})
            nodes_summary = model_info.get("nodes", [])
            if not nodes_summary:
                continue

            top_nodes = nodes_summary[:max_nodes_to_show]
            names = [str(d["node"]) for d in top_nodes]
            stable_edges = np.array([d["stable_edges"] for d in top_nodes], dtype=float)
            stable_true = np.array(
                [d["stable_true_edges"] for d in top_nodes], dtype=float
            )
            stable_fake = np.array(
                [d["stable_fake_edges"] for d in top_nodes], dtype=float
            )

            x = np.arange(len(names))
            width = 0.8

            plt.figure(figsize=(min(14, 0.4 * len(names) + 4), 4))
            plt.bar(x, stable_true, width, label="stable & true")
            plt.bar(x, stable_fake, width, bottom=stable_true, label="stable & fake")
            plt.xticks(x, names, rotation=90)
            plt.ylabel("# Em where node is stable in Top-N across K")
            plt.xlabel("Node")
            plt.title(
                f"Most frequently stable nodes across edges (Top-{N_top}, model={lbl})"
            )
            plt.legend()
            plt.tight_layout()
            plt.show()

    return summary

def build_label_aware_node_penalties_from_summary(
    summary,
    labels,
    *,
    gamma: float = 2.0,
    beta: float = 1.0,
    min_weight: float = 0.2,
) -> dict:
    """
    Build per-node penalty weights based on the aggregate 'summary' table.

    For each model label, we read summary["per_model"][label]["nodes"], where each
    entry has (at least) the keys:
        - "node"
        - "stable_edges"
        - "share_true_when_stable"

    We define, for each node j in a model m:

        hubness_j = stable_edges_j / max_k stable_edges_k
        badness_j = hubness_j * (1 - share_true_when_stable_j)

    so nodes that are:
        - very often stable (hubby)  AND
        - often wrong when stable
      get large badness.

    Then we convert badness_j into a weight in (min_weight, 1]:

        raw_j = badness_j ** beta
        w_j   = 1 / (1 + gamma * raw_j)
        w_j   = max(min_weight, w_j)

    These weights are later multiplied into the candidate scores.
    """
    node_penalties = {}

    for label in labels:
        per_model = summary["per_model"][label]["nodes"]

        if not per_model:
            node_penalties[label] = {}
            continue

        s_max = max(d.get("stable_edges", 0) for d in per_model) or 1

        model_weights = {}
        for d in per_model:
            node = d["node"]
            s = float(d.get("stable_edges", 0))
            q = float(d.get("share_true_when_stable", 0.0))  # in [0,1]

            hubness = s / s_max
            badness = hubness * (1.0 - q)      # high if "stable & wrong"

            raw = badness ** beta
            w = 1.0 / (1.0 + gamma * raw)
            if w < min_weight:
                w = min_weight

            model_weights[node] = w

        node_penalties[label] = model_weights

    return node_penalties


def plot_topN_stability_over_K_for_models_hubs(
    Em,
    S_steps_models,
    Vpool,
    node_map,
    *,
    N_top: int = 10,
    alpha: float = 0.5,
    n_trials: int = 20,
    method: str = "js_generalized",
    labels=None,
    seed: int = 123,
    show_purity: bool = True,
    show_common_nodes: bool = True,
    max_common_nodes_to_plot: int = 50,
    common_nodes_source: str = "topN",       # {"topN", "intersection"}
    only_true_common: bool = False,
    do_plots: bool = True,
    node_penalties_per_model: None,  # NEW: label -> {node: weight}
):
    """
    For each model (e.g. Clique, Hyperwalk), measure how stable the Top-N
    candidate nodes are across walk lengths K, based on:
      - Stability of Top-N between K=1 and K (intersection),
      - Correct hits among those common nodes,
      - Purity of Top-N and intersection sets,
      - Most frequent nodes across Top-N / intersections (per model),
      - Node-level *consecutive* K→K+1 stability (unchanged).

    NEW:
    ----
    node_penalties_per_model : dict[label -> dict[node -> weight]]
        Optional label-aware penalty weights for nodes. If provided, at each
        step K and for each candidate j, the raw score s_j is multiplied by
        weight w_j = node_penalties_per_model[label].get(j, 1.0).

        Typical usage: build w_j from the 'summary' table produced by
        aggregate_stable_nodes_across_edges, so that globally stable-but-wrong
        hubs receive w_j << 1 and move down in the ranking.
    """
    import random
    from collections import Counter

    import numpy as np

    try:
        import matplotlib.pyplot as plt
        from matplotlib.patches import Patch
    except Exception:
        plt = None
        Patch = None

    rng = random.Random(seed)

    # --- normalize models and labels ---
    S_models = list(S_steps_models)
    n_models = len(S_models)
    if n_models == 0:
        raise ValueError("S_steps_models must contain at least one model (Clique/Hyper...).")

    if labels is None:
        labels = [f"Model-{i+1}" for i in range(n_models)]
    else:
        labels = list(labels)
        if len(labels) < n_models:
            labels += [f"Model-{i+1}" for i in range(len(labels), n_models)]
        elif len(labels) > n_models:
            labels = labels[:n_models]

    # normalize penalties dict
    node_penalties_per_model = node_penalties_per_model or {}
    # ensure every label has a dict
    penalties_by_label = {
        lbl: dict(node_penalties_per_model.get(lbl, {}))
        for lbl in labels
    }

    # assume all models have same K_max; otherwise use min length
    K_max = min(len(S) for S in S_models)
    if K_max == 0:
        raise ValueError("Each S_steps model must have at least one step (K >= 1).")

    Em_list = list(Em)
    m = len(Em_list)
    if m < 2:
        raise ValueError("Em must contain at least 2 nodes to define preserved/missing sets.")
    Em_set = set(Em_list)

    Vpool = list(Vpool)

    num_preserve = max(1, int(alpha * m))
    num_preserve = min(num_preserve, m - 1)  # ensure at least one missing

    # storage: model -> list over K: list of values across trials
    stability_values = {lbl: [[] for _ in range(K_max)] for lbl in labels}
    purity_topN_values = {lbl: [[] for _ in range(K_max)] for lbl in labels}
    purity_intersection_values = {lbl: [[] for _ in range(K_max)] for lbl in labels}
    hits_values = {lbl: [[] for _ in range(K_max)] for lbl in labels}  # #correct in C_K

    # For "most frequent nodes"
    common_node_counts = {lbl: Counter() for lbl in labels}
    total_common_sets_per_model = {lbl: 0 for lbl in labels}

    # store all Top-N lists per K & per trial
    topN_nodes_raw = {lbl: [[] for _ in range(K_max)] for lbl in labels}

    # consecutive K->K+1 stability counters per node
    transition_stays = {lbl: Counter() for lbl in labels}
    transition_ops   = {lbl: Counter() for lbl in labels}

    # normalize & validate common_nodes_source
    common_nodes_source_original = common_nodes_source
    common_nodes_source = common_nodes_source.lower()
    if common_nodes_source not in {"topn", "intersection"}:
        raise ValueError("common_nodes_source must be 'topN' or 'intersection'.")

    # ---------- main trials loop ----------
    for trial_idx in range(n_trials):
        # random preserved/missing split
        preserved = rng.sample(Em_list, num_preserve)
        preserved_set = set(preserved)
        missing_true = [u for u in Em_list if u not in preserved_set]
        missing_true_set = set(missing_true)

        # candidate nodes = Vpool \ preserved
        candidates = [j for j in Vpool if j not in preserved_set]
        if not candidates or not missing_true:
            continue

        # For each model, we collect TopN_k sets over k = 1..K_max
        for S_steps, label in zip(S_models, labels):
            penalties_for_label = penalties_by_label.get(label, {})
            topN_sets = []  # list of sets: TopN_k for each k

            for k_idx in range(K_max):
                S_k = S_steps[k_idx]        # matrix for walk length k = k_idx+1
                edges = [preserved + [j] for j in candidates]

                scored = compute_hyperedge_scores(
                    edges, S_k, node_map, methods=[method]
                )
                scores = np.asarray(scored[method], dtype=float)
                if scores.size == 0:
                    order = np.arange(len(candidates))
                else:
                    # --- APPLY LABEL-AWARE PENALTIES HERE ---
                    if penalties_for_label:
                        # one weight per candidate node (default 1.0)
                        weights = np.array(
                            [penalties_for_label.get(j, 1.0) for j in candidates],
                            dtype=float,
                        )
                        scores = scores * weights
                    # ----------------------------------------
                    order = np.argsort(-scores)

                N = min(N_top, len(candidates))
                order = order[:N]

                # keep the ORDERED Top-N list for this trial & K
                top_nodes_k_list = [candidates[i] for i in order]
                topN_nodes_raw[label][k_idx].append(top_nodes_k_list)

                # also keep as a set for intersection / purity / common-nodes accounting
                top_nodes_k = set(top_nodes_k_list)
                topN_sets.append(top_nodes_k)

                # purity of TopN at this K
                if show_purity:
                    if N > 0:
                        purity_top = len(top_nodes_k & missing_true_set) / float(N)
                    else:
                        purity_top = 0.0
                    purity_topN_values[label][k_idx].append(purity_top)

            if not topN_sets:
                continue

            # --- consecutive K->K+1 stability per node ---
            if len(topN_sets) >= 2:
                for k_idx in range(len(topN_sets) - 1):
                    prev = topN_sets[k_idx]       # TopN at K
                    curr = topN_sets[k_idx + 1]   # TopN at K+1
                    survivors = prev & curr       # nodes that stayed in TopN

                    # every node in prev had a chance to stay
                    for node in prev:
                        transition_ops[label][node] += 1

                    # every node in survivors actually stayed
                    for node in survivors:
                        transition_stays[label][node] += 1

            # --- record nodes for "common_nodes" barplot ---
            if show_common_nodes:
                if common_nodes_source == "topn":
                    # count nodes over all Top-N(K) sets
                    for top_nodes_k in topN_sets:
                        if only_true_common:
                            nodes_iter = (n for n in top_nodes_k if n in Em_set)
                        else:
                            nodes_iter = top_nodes_k
                        for node in nodes_iter:
                            common_node_counts[label][node] += 1
                        total_common_sets_per_model[label] += 1
                else:  # "intersection"
                    inter = set.intersection(*topN_sets)
                    if inter:
                        if only_true_common:
                            nodes_iter = (n for n in inter if n in Em_set)
                        else:
                            nodes_iter = inter
                        for node in nodes_iter:
                            common_node_counts[label][node] += 1
                        total_common_sets_per_model[label] += 1  # one core set per trial

            # ---------- stability based only on TopN_1 ∩ TopN_K ----------
            base_set = topN_sets[0]  # TopN at K=1
            for k_idx in range(K_max):
                current_set = topN_sets[k_idx]
                common_set = base_set & current_set  # C_K = TopN_1 ∩ TopN_K

                N = min(N_top, len(candidates))
                stab = len(common_set) / float(N) if N > 0 else 0.0
                stability_values[label][k_idx].append(stab)

                # #correct guesses in C_K
                correct = len(common_set & missing_true_set)
                hits_values[label][k_idx].append(correct)

                # intersection purity at this K
                if show_purity:
                    if len(common_set) > 0:
                        purity_int = len(common_set & missing_true_set) / float(len(common_set))
                    else:
                        purity_int = 0.0
                    purity_intersection_values[label][k_idx].append(purity_int)

    K_values = list(range(1, K_max + 1))

    # ---------- aggregate & plot ----------
    results = {
        "K_values": K_values,
        "stability": {},
        "persistent_hits": {},
        "topN_nodes": {},
    }

    # 1) Stability curves & topN_nodes structure
    if do_plots and plt is not None:
        plt.figure()
    for label in labels:
        # stability
        arr = np.array([
            np.mean(stability_values[label][k_idx]) if stability_values[label][k_idx] else 0.0
            for k_idx in range(K_max)
        ], dtype=float)
        results["stability"][label] = arr.tolist()

        # topN_nodes: map K -> list_of_topN_lists_over_trials
        results["topN_nodes"][label] = {
            K_values[k_idx]: topN_nodes_raw[label][k_idx]
            for k_idx in range(K_max)
        }

        if do_plots and plt is not None:
            plt.plot(K_values, arr, marker="o", label=label)

    if do_plots and plt is not None:
        plt.xlabel("Walk length K")
        plt.ylabel(f"|Top-{N_top}(K=1) ∩ Top-{N_top}(K)| / Top-{N_top}")
        plt.title(f"Top-{N_top} stability between K=1 and K")
        plt.grid(True, alpha=0.3)
        plt.legend()
        plt.tight_layout()
        plt.show()

    # 2) Number of correctly guessed nodes in C_K
    if do_plots and plt is not None:
        plt.figure()
    for label in labels:
        arr_hits = np.array([
            np.mean(hits_values[label][k_idx]) if hits_values[label][k_idx] else 0.0
            for k_idx in range(K_max)
        ], dtype=float)
        results["persistent_hits"][label] = arr_hits.tolist()

        if do_plots and plt is not None:
            plt.plot(K_values, arr_hits, marker="o", label=label)

    if do_plots and plt is not None:
        plt.xlabel("Walk length K")
        plt.ylabel("# correctly guessed nodes in common Top-N")
        plt.title(f"Correct guesses from nodes stable between K=1 and K (Top-{N_top})")
        plt.grid(True, alpha=0.3)
        plt.legend()
        plt.tight_layout()
        plt.show()

    # 3) Optional purity plots
    if show_purity:
        results["topN_purity"] = {}
        results["intersection_purity"] = {}

        # Top-N purity figure
        if do_plots and plt is not None:
            plt.figure()
        for label in labels:
            arr_top = np.array([
                np.mean(purity_topN_values[label][k_idx]) if purity_topN_values[label][k_idx] else 0.0
                for k_idx in range(K_max)
            ], dtype=float)
            results["topN_purity"][label] = arr_top.tolist()
            if do_plots and plt is not None:
                plt.plot(K_values, arr_top, marker="o", label=label)

        if do_plots and plt is not None:
            plt.xlabel("Walk length K")
            plt.ylabel(f"Fraction of true nodes in Top-{N_top}")
            plt.title(f"Top-{N_top} true-node purity across K")
            plt.grid(True, alpha=0.3)
            plt.legend()
            plt.tight_layout()
            plt.show()

        # Intersection purity figure (for C_K)
        if do_plots and plt is not None:
            plt.figure()
        for label in labels:
            arr_int = np.array([
                np.mean(purity_intersection_values[label][k_idx]) if purity_intersection_values[label][k_idx] else 0.0
                for k_idx in range(K_max)
            ], dtype=float)
            results["intersection_purity"][label] = arr_int.tolist()
            if do_plots and plt is not None:
                plt.plot(K_values, arr_int, marker="o", label=label)

        if do_plots and plt is not None:
            plt.xlabel("Walk length K")
            plt.ylabel("Fraction of true nodes in common set C_K")
            plt.title(f"True-node purity of nodes common to Top-{N_top}(1) and Top-{N_top}(K)")
            plt.grid(True, alpha=0.3)
            plt.legend()
            plt.tight_layout()
            plt.show()

    # 4) Optional: most frequent nodes across Top-N / intersections
    if show_common_nodes:
        results["common_nodes"] = {}

        for label in labels:
            counter = common_node_counts[label]
            if not counter:
                continue

            total_sets = max(1, total_common_sets_per_model[label])
            most_common = counter.most_common(max_common_nodes_to_plot)
            nodes = [n for (n, _) in most_common]
            counts = np.array([c for (_, c) in most_common], dtype=float)
            freqs = counts / float(total_sets)
            is_true_flags = [n in Em_set for n in nodes]

            # store in results
            results["common_nodes"][label] = [
                {
                    "node": nodes[i],
                    "count": int(counts[i]),
                    "freq": float(freqs[i]),
                    "is_true": bool(is_true_flags[i]),
                }
                for i in range(len(nodes))
            ]

            if do_plots and plt is not None and Patch is not None:
                x = np.arange(len(nodes))
                colors = ["tab:orange" if t else "tab:blue" for t in is_true_flags]

                plt.figure(figsize=(12, 4))
                plt.bar(x, freqs, color=colors)
                plt.xticks(x, [str(n) for n in nodes], rotation=90)
                plt.ylabel(f"Fraction of Top-{N_top} sets containing node")
                plt.xlabel("Nodes (sorted by frequency)")
                src_label = "Top-N(K)" if common_nodes_source_original == "topN" else "intersection across K"
                plt.title(f"Most frequent Top-{N_top} nodes over K (model={label}, source={src_label})")

                legend_elements = [
                    Patch(facecolor="tab:orange", label="True node (in Em)"),
                    Patch(facecolor="tab:blue", label="Fake node (not in Em)"),
                ]
                plt.legend(handles=legend_elements)
                plt.tight_layout()
                plt.show()

    # 5) NEW: nodes with highest consecutive K->K+1 stability
    results["consecutive_stable_nodes"] = {}

    for label in labels:
        stays_counter = transition_stays[label]
        ops_counter   = transition_ops[label]

        scored_nodes = []
        for node, ops in ops_counter.items():
            stays = stays_counter.get(node, 0)
            if ops <= 0:
                continue
            stability = stays / float(ops)
            scored_nodes.append({
                "node": node,
                "stability": float(stability),
                "stays": int(stays),
                "ops": int(ops),
                "is_true": (node in Em_set),
            })

        # sort by stability, then by #ops (more robust + many opportunities)
        scored_nodes.sort(key=lambda d: (d["stability"], d["ops"]), reverse=True)
        top_scored = scored_nodes[:max_common_nodes_to_plot]
        results["consecutive_stable_nodes"][label] = top_scored

        # OPTIONAL: barplot of stability
        if do_plots and plt is not None and top_scored:
            x = np.arange(len(top_scored))
            heights = [d["stability"] for d in top_scored]
            is_true_flags = [d["is_true"] for d in top_scored]
            colors = ["tab:orange" if t else "tab:blue" for t in is_true_flags]

            plt.figure(figsize=(12, 4))
            plt.bar(x, heights, color=colors)
            plt.xticks(x, [str(d["node"]) for d in top_scored], rotation=90)
            plt.ylabel("Consecutive stability (stays / opportunities)")
            plt.xlabel("Nodes (sorted by stability)")
            plt.title(f"Most stable Top-{N_top} nodes across K→K+1 transitions (model={label})")

            if Patch is not None:
                legend_elements = [
                    Patch(facecolor="tab:orange", label="True node (in Em)"),
                    Patch(facecolor="tab:blue", label="Fake node (not in Em)"),
                ]
                plt.legend(handles=legend_elements)
            plt.tight_layout()
            plt.show()

    return results

import math

def build_mle_node_priors_from_summary(
    summary,
    labels,
    *,
    alpha_prior: float = 1.0,
    beta_prior: float = 1.0,
    floor: float = 1e-3,
    ceil: float = 1.0 - 1e-3,
):
    """
    Build per-node PRIOR probabilities p_j using maximum likelihood + Beta smoothing.

    For each model label, we read:
        summary["per_model"][label]["nodes"] = [
           {
             "node": ...,
             "stable_true_edges": int,
             "stable_fake_edges": int,
             ...
           },
           ...
        ]

    For each node j we have t_j, f_j, and we estimate

        p_hat_j = (t_j + alpha_prior) / (t_j + f_j + alpha_prior + beta_prior)

    which is the MAP / smoothed MLE for a Bernoulli model with Beta(alpha, beta) prior.

    We also compute a *baseline* prior p0 for each model from the *global* counts.

    Returns
    -------
    priors : dict
        priors[label] = {
            "per_node": { node -> p_hat_j },
            "baseline": p0,   # used for nodes not present in the table
        }
    """
    priors = {}

    for label in labels:
        node_infos = summary["per_model"][label]["nodes"]

        per_node = {}
        total_true = 0
        total_fake = 0

        for d in node_infos:
            node = d["node"]
            t = int(d.get("stable_true_edges", 0))
            f = int(d.get("stable_fake_edges", 0))
            total_true += t
            total_fake += f

            if t + f <= 0:
                continue

            p_hat = (t + alpha_prior) / (t + f + alpha_prior + beta_prior)
            # clip to avoid degenerate 0 / 1
            p_hat = max(floor, min(ceil, p_hat))
            per_node[node] = float(p_hat)

        if total_true + total_fake > 0:
            p0 = (total_true + alpha_prior) / (total_true + total_fake + alpha_prior + beta_prior)
            p0 = max(floor, min(ceil, p0))
        else:
            p0 = 0.5

        priors[label] = {
            "per_node": per_node,
            "baseline": float(p0),
        }

    return priors

def plot_topN_stability_over_K_for_models_mle(
    Em,
    S_steps_models,
    Vpool,
    node_map,
    *,
    N_top: int = 10,
    alpha: float = 0.5,
    n_trials: int = 20,
    method: str = "js_generalized",
    labels=None,
    seed: int = 123,
    show_purity: bool = True,
    show_common_nodes: bool = True,          # existing
    max_common_nodes_to_plot: int = 50,      # existing
    common_nodes_source: str = "topN",       # {"topN", "intersection"}
    only_true_common: bool = False,
    do_plots: bool = True,
    node_priors_per_model: None,  # NEW: label -> {"per_node":..., "baseline":...}
    prior_strength: float = 1.0,                 # NEW: λ in p_j^λ
):
    """
    Same as before, but now we can incorporate label-aware node priors
    obtained via maximum likelihood from the global 'summary' table.

    For each candidate j and model 'label', at each K we now use:

        score_final_j ∝ score_rw_j * p_j^prior_strength,

    where p_j is the MLE / smoothed probability that node j is true
    when it appears in the stable Top-N sets (from the summary).
    """
    import random
    from collections import Counter

    import numpy as np

    try:
        import matplotlib.pyplot as plt
        from matplotlib.patches import Patch
    except Exception:
        plt = None
        Patch = None

    rng = random.Random(seed)

    # --- normalize models and labels ---
    S_models = list(S_steps_models)
    n_models = len(S_models)
    if n_models == 0:
        raise ValueError("S_steps_models must contain at least one model.")

    if labels is None:
        labels = [f"Model-{i+1}" for i in range(n_models)]
    else:
        labels = list(labels)
        if len(labels) < n_models:
            labels += [f"Model-{i+1}" for i in range(len(labels), n_models)]
        elif len(labels) > n_models:
            labels = labels[:n_models]

    # normalize priors dict
    node_priors_per_model = node_priors_per_model or {}
    priors_by_label = {
        lbl: node_priors_per_model.get(lbl, None)
        for lbl in labels
    }

    # assume all models have same K_max; otherwise use min length
    K_max = min(len(S) for S in S_models)
    if K_max == 0:
        raise ValueError("Each S_steps model must have at least one step (K >= 1).")

    Em_list = list(Em)
    m = len(Em_list)
    if m < 2:
        raise ValueError("Em must contain at least 2 nodes.")
    Em_set = set(Em_list)

    Vpool = list(Vpool)

    num_preserve = max(1, int(alpha * m))
    num_preserve = min(num_preserve, m - 1)

    # storage
    stability_values = {lbl: [[] for _ in range(K_max)] for lbl in labels}
    purity_topN_values = {lbl: [[] for _ in range(K_max)] for lbl in labels}
    purity_intersection_values = {lbl: [[] for _ in range(K_max)] for lbl in labels}
    hits_values = {lbl: [[] for _ in range(K_max)] for lbl in labels}

    common_node_counts = {lbl: Counter() for lbl in labels}
    total_common_sets_per_model = {lbl: 0 for lbl in labels}
    topN_nodes_raw = {lbl: [[] for _ in range(K_max)] for lbl in labels}
    transition_stays = {lbl: Counter() for lbl in labels}
    transition_ops   = {lbl: Counter() for lbl in labels}

    # validate common_nodes_source
    src_orig = common_nodes_source
    common_nodes_source = common_nodes_source.lower()
    if common_nodes_source not in {"topn", "intersection"}:
        raise ValueError("common_nodes_source must be 'topN' or 'intersection'.")

    # ---------- main trials loop ----------
    for trial_idx in range(n_trials):
        preserved = rng.sample(Em_list, num_preserve)
        preserved_set = set(preserved)
        missing_true = [u for u in Em_list if u not in preserved_set]
        missing_true_set = set(missing_true)

        candidates = [j for j in Vpool if j not in preserved_set]
        if not candidates or not missing_true:
            continue

        for S_steps, label in zip(S_models, labels):
            priors_info = priors_by_label.get(label, None)
            if priors_info is not None:
                per_node_prior = priors_info.get("per_node", {})
                baseline_prior = priors_info.get("baseline", 0.5)
            else:
                per_node_prior = {}
                baseline_prior = 0.5

            topN_sets = []

            for k_idx in range(K_max):
                S_k = S_steps[k_idx]
                edges = [preserved + [j] for j in candidates]

                scored = compute_hyperedge_scores(
                    edges, S_k, node_map, methods=[method]
                )
                scores = np.asarray(scored[method], dtype=float)

                if scores.size == 0:
                    order = np.arange(len(candidates))
                else:
                    # --- NEW: apply MLE priors ---
                    if priors_info is not None and prior_strength != 0.0:
                        priors_vec = np.array(
                            [per_node_prior.get(j, baseline_prior) for j in candidates],
                            dtype=float,
                        )
                        priors_vec = np.clip(priors_vec, 1e-6, 1.0)
                        if prior_strength != 1.0:
                            priors_vec = priors_vec ** prior_strength
                        scores = scores * priors_vec
                    # -----------------------------
                    order = np.argsort(-scores)

                N = min(N_top, len(candidates))
                order = order[:N]

                top_nodes_k_list = [candidates[i] for i in order]
                topN_nodes_raw[label][k_idx].append(top_nodes_k_list)

                top_nodes_k = set(top_nodes_k_list)
                topN_sets.append(top_nodes_k)

                if show_purity:
                    if N > 0:
                        purity_top = len(top_nodes_k & missing_true_set) / float(N)
                    else:
                        purity_top = 0.0
                    purity_topN_values[label][k_idx].append(purity_top)

            if not topN_sets:
                continue

            # consecutive K->K+1 stability per node
            if len(topN_sets) >= 2:
                for k_idx in range(len(topN_sets) - 1):
                    prev = topN_sets[k_idx]
                    curr = topN_sets[k_idx + 1]
                    survivors = prev & curr

                    for node in prev:
                        transition_ops[label][node] += 1
                    for node in survivors:
                        transition_stays[label][node] += 1

            # record nodes for "common_nodes"
            if show_common_nodes:
                if common_nodes_source == "topn":
                    for top_nodes_k in topN_sets:
                        if only_true_common:
                            nodes_iter = (n for n in top_nodes_k if n in Em_set)
                        else:
                            nodes_iter = top_nodes_k
                        for node in nodes_iter:
                            common_node_counts[label][node] += 1
                        total_common_sets_per_model[label] += 1
                else:  # intersection across K
                    inter = set.intersection(*topN_sets)
                    if inter:
                        if only_true_common:
                            nodes_iter = (n for n in inter if n in Em_set)
                        else:
                            nodes_iter = inter
                        for node in nodes_iter:
                            common_node_counts[label][node] += 1
                        total_common_sets_per_model[label] += 1

            # stability vs K=1
            base_set = topN_sets[0]
            N = min(N_top, len(candidates))
            for k_idx in range(K_max):
                current_set = topN_sets[k_idx]
                common_set = base_set & current_set

                stab = len(common_set) / float(N) if N > 0 else 0.0
                stability_values[label][k_idx].append(stab)

                correct = len(common_set & missing_true_set)
                hits_values[label][k_idx].append(correct)

                if show_purity:
                    if len(common_set) > 0:
                        purity_int = len(common_set & missing_true_set) / float(len(common_set))
                    else:
                        purity_int = 0.0
                    purity_intersection_values[label][k_idx].append(purity_int)

    K_values = list(range(1, K_max + 1))

    # ---------- aggregate & plot ----------
    results = {
        "K_values": K_values,
        "stability": {},
        "persistent_hits": {},
        "topN_nodes": {},
    }

    # 1) stability curves
    if do_plots and plt is not None:
        plt.figure()
    for label in labels:
        arr = np.array([
            np.mean(stability_values[label][k_idx]) if stability_values[label][k_idx] else 0.0
            for k_idx in range(K_max)
        ], dtype=float)
        results["stability"][label] = arr.tolist()
        results["topN_nodes"][label] = {
            K_values[k_idx]: topN_nodes_raw[label][k_idx]
            for k_idx in range(K_max)
        }
        if do_plots and plt is not None:
            plt.plot(K_values, arr, marker="o", label=label)

    if do_plots and plt is not None:
        plt.xlabel("Walk length K")
        plt.ylabel(f"|Top-{N_top}(1) ∩ Top-{N_top}(K)| / Top-{N_top}")
        plt.title(f"Top-{N_top} stability between K=1 and K")
        plt.grid(True, alpha=0.3)
        plt.legend()
        plt.tight_layout()
        plt.show()

    # 2) persistent hits
    if do_plots and plt is not None:
        plt.figure()
    for label in labels:
        arr_hits = np.array([
            np.mean(hits_values[label][k_idx]) if hits_values[label][k_idx] else 0.0
            for k_idx in range(K_max)
        ], dtype=float)
        results["persistent_hits"][label] = arr_hits.tolist()
        if do_plots and plt is not None:
            plt.plot(K_values, arr_hits, marker="o", label=label)

    if do_plots and plt is not None:
        plt.xlabel("Walk length K")
        plt.ylabel("# correctly guessed nodes in common Top-N")
        plt.title(f"Correct guesses from nodes stable between K=1 and K (Top-{N_top})")
        plt.grid(True, alpha=0.3)
        plt.legend()
        plt.tight_layout()
        plt.show()

    # 3) purity plots
    if show_purity:
        results["topN_purity"] = {}
        results["intersection_purity"] = {}

        if do_plots and plt is not None:
            plt.figure()
        for label in labels:
            arr_top = np.array([
                np.mean(purity_topN_values[label][k_idx]) if purity_topN_values[label][k_idx] else 0.0
                for k_idx in range(K_max)
            ], dtype=float)
            results["topN_purity"][label] = arr_top.tolist()
            if do_plots and plt is not None:
                plt.plot(K_values, arr_top, marker="o", label=label)

        if do_plots and plt is not None:
            plt.xlabel("Walk length K")
            plt.ylabel(f"Fraction of true nodes in Top-{N_top}")
            plt.title(f"Top-{N_top} true-node purity across K")
            plt.grid(True, alpha=0.3)
            plt.legend()
            plt.tight_layout()
            plt.show()

        if do_plots and plt is not None:
            plt.figure()
        for label in labels:
            arr_int = np.array([
                np.mean(purity_intersection_values[label][k_idx]) if purity_intersection_values[label][k_idx] else 0.0
                for k_idx in range(K_max)
            ], dtype=float)
            results["intersection_purity"][label] = arr_int.tolist()
            if do_plots and plt is not None:
                plt.plot(K_values, arr_int, marker="o", label=label)

        if do_plots and plt is not None:
            plt.xlabel("Walk length K")
            plt.ylabel("Fraction of true nodes in common set C_K")
            plt.title(f"True-node purity of nodes common to Top-{N_top}(1) and Top-{N_top}(K)")
            plt.grid(True, alpha=0.3)
            plt.legend()
            plt.tight_layout()
            plt.show()

    # 4) most frequent nodes
    if show_common_nodes:
        results["common_nodes"] = {}
        for label in labels:
            counter = common_node_counts[label]
            if not counter:
                continue
            total_sets = max(1, total_common_sets_per_model[label])
            most_common = counter.most_common(max_common_nodes_to_plot)
            nodes = [n for (n, _) in most_common]
            counts = np.array([c for (_, c) in most_common], dtype=float)
            freqs = counts / float(total_sets)
            is_true_flags = [n in Em_set for n in nodes]

            results["common_nodes"][label] = [
                {"node": nodes[i],
                 "count": int(counts[i]),
                 "freq": float(freqs[i]),
                 "is_true": bool(is_true_flags[i])}
                for i in range(len(nodes))
            ]

            if do_plots and plt is not None and Patch is not None:
                x = np.arange(len(nodes))
                colors = ["tab:orange" if t else "tab:blue" for t in is_true_flags]
                plt.figure(figsize=(12, 4))
                plt.bar(x, freqs, color=colors)
                plt.xticks(x, [str(n) for n in nodes], rotation=90)
                plt.ylabel(f"Fraction of Top-{N_top} sets containing node")
                plt.xlabel("Nodes (sorted by frequency)")
                src_label = "Top-N(K)" if src_orig == "topN" else "intersection across K"
                plt.title(f"Most frequent Top-{N_top} nodes over K (model={label}, source={src_label})")
                legend_elements = [
                    Patch(facecolor="tab:orange", label="True node (in Em)"),
                    Patch(facecolor="tab:blue", label="Fake node (not in Em)"),
                ]
                plt.legend(handles=legend_elements)
                plt.tight_layout()
                plt.show()

    # 5) consecutive stability
    results["consecutive_stable_nodes"] = {}
    for label in labels:
        stays_counter = transition_stays[label]
        ops_counter   = transition_ops[label]

        scored_nodes = []
        for node, ops in ops_counter.items():
            stays = stays_counter.get(node, 0)
            if ops <= 0:
                continue
            stability = stays / float(ops)
            scored_nodes.append({
                "node": node,
                "stability": float(stability),
                "stays": int(stays),
                "ops": int(ops),
                "is_true": (node in Em_set),
            })
        scored_nodes.sort(key=lambda d: (d["stability"], d["ops"]), reverse=True)
        top_scored = scored_nodes[:max_common_nodes_to_plot]
        results["consecutive_stable_nodes"][label] = top_scored

        if do_plots and plt is not None and top_scored:
            x = np.arange(len(top_scored))
            heights = [d["stability"] for d in top_scored]
            is_true_flags = [d["is_true"] for d in top_scored]
            colors = ["tab:orange" if t else "tab:blue" for t in is_true_flags]
            plt.figure(figsize=(12, 4))
            plt.bar(x, heights, color=colors)
            plt.xticks(x, [str(d["node"]) for d in top_scored], rotation=90)
            plt.ylabel("Consecutive stability (stays / opportunities)")
            plt.xlabel("Nodes (sorted by stability)")
            plt.title(f"Most stable Top-{N_top} nodes across K→K+1 transitions (model={label})")
            if Patch is not None:
                legend_elements = [
                    Patch(facecolor="tab:orange", label="True node (in Em)"),
                    Patch(facecolor="tab:blue", label="Fake node (not in Em)"),
                ]
                plt.legend(handles=legend_elements)
            plt.tight_layout()
            plt.show()

    return results


from itertools import combinations
import numpy as np

def choose_best_subset_exhaustive(
    preserved,
    candidate_pool,
    num_missing,
    S_last,
    node_map,
    *,
    method: str = "js_generalized",
):
    """
    Exhaustively search all subsets S ⊆ candidate_pool with |S| = num_missing
    and return the subset that maximizes the hyperedge score of
        preserved ∪ S.

    WARNING: combinatorial. Only use when len(candidate_pool) is small enough.
    """
    if num_missing <= 0:
        return [], float("-inf")

    best_subset = None
    best_score = float("-inf")

    for subset in combinations(candidate_pool, num_missing):
        edge = list(preserved) + list(subset)
        scored = compute_hyperedge_scores(
            [edge], S_last, node_map, methods=[method]
        )
        score = float(np.asarray(scored[method])[0])
        if score > best_score:
            best_score = score
            best_subset = subset

    return list(best_subset), best_score

from typing import Dict, Any, Iterable, Mapping, Sequence
from typing import Dict, Any, Iterable, Optional


from typing import Any, Dict, Optional, Iterable
from collections import defaultdict
from itertools import combinations
import numpy as np
import random

def plot_subset_evolution_over_K(
    Em,
    topN_nodes_for_label,
    *,
    alpha: float,
    n_trials: int,
    subset_size: int,
    seed: int = 123,
    subset_N_limit: Optional[int] = None,   # only use first subset_N_limit nodes of Top-N(K)
    max_subsets_to_show: Optional[int] = None,  # cap for HEATMAPS (not for ranking)
    label: str = "Model",
    do_plots: bool = True,
    node_pool: Optional[Iterable] = None,   # restrict ALL subsets to this pool
    missing_true_per_trial=None,           # now interpreted as a SINGLE set (or list with 1 element)
) -> Dict[str, Any]:
    """
    Single-trial version.

    Visualize how subsets of size `subset_size` evolve over walk lengths K,
    using only nodes inside Top-N(K), and derive a K=1-based prediction.

    ASSUMPTION
    ----------
    - There is EXACTLY ONE TRIAL.
      We enforce `n_trials == 1` and ignore any multi-trial structure.

    INPUT SHAPES
    ------------
    Em : iterable
        True hyperedge nodes.

    topN_nodes_for_label : dict
        Either:
          K -> list_of_nodes                (direct Top-N list for this single trial)
        or:
          K -> [list_of_nodes_for_trial_0]  (list-of-lists with length 1)
        We auto-detect both and always use ONLY the first list.

    missing_true_per_trial :
        - If None: we draw preserved/missing via `alpha` and `seed`.
        - If set/list-like: we interpret it as the SINGLE missing set:
              * if it's a list/tuple, we take the FIRST element;
              * otherwise we cast it directly to a set.

    GLOBAL RANK
    -----------
    For each subset S, we compute:
      - zeros_S = #K where S has freq 0 (here freq ∈ {0,1} because 1 trial)
      - support_S = total_support_fn(S) = sum over K of presence counts
    Then:
      global_rank_index[S] is the rank in the ordering:
          (zeros_S DESC, support_S DESC),  rank 1 = "best".
    This is used to order rows and to define "worse than best TRUE" in the CDF.

    PREDICTION (K=1)
    ----------------
    - Consider all subsets that appear at K=1 at least once.
    - Sort them by global rank (best at bottom in the heatmap).
    - For prediction, we scan them in VISUAL TOP order:
          i.e. from WORST rank to BEST rank (reverse of sorted list),
      record nodes as they appear, and stop once we have `num_missing` distinct nodes.
    - This gives `predicted_nodes_k1` (size = num_missing exactly).

    EVALUATION (single trial)
    -------------------------
    With a single true missing set M:

        n_correct = |predicted_nodes_k1 ∩ M|
        precision = n_correct / |predicted_nodes_k1|
        recall    = n_correct / |M|
        F1        = 2 * precision * recall / (precision + recall)

    We store:
        - precision_k1_micro = precision_k1_macro = precision
        - recall_k1_micro    = recall_k1_macro    = recall
        - f1_k1_micro        = f1_k1_macro        = F1
        - *_per_trial lists of length 1.

    DIAGNOSTIC PLOTS
    ----------------
    1. Heatmap #1: all (selected) subsets vs K
    2. Heatmap #2: true + low-frequency fakes (< min true support)
    3. Heatmap #3: subsets that appear at K=1 at least once
    4. Scatter: #zeros over K for ALL subsets (true highlighted + vertical bars)
    5. Histograms: distribution of #zeros for TRUE vs FAKE subsets
    6. CDF of zeros for:
         - TRUE subsets
         - FAKE subsets with worse global rank than the BEST TRUE
    """

    import random
    from collections import defaultdict
    from itertools import combinations
    import numpy as np

    # enforce single-trial usage
    if n_trials != 1:
        raise ValueError(
            f"This version of plot_subset_evolution_over_K assumes n_trials == 1, "
            f"but got n_trials={n_trials}."
        )

    # --- import matplotlib ---
    try:
        import matplotlib.pyplot as plt
        from matplotlib.lines import Line2D
    except Exception:
        plt = None
        do_plots = False
        Line2D = None

    # --- basic setup on Em ---
    Em_list = list(Em)
    m = len(Em_list)
    if m < 2:
        raise ValueError("Em must contain at least 2 nodes.")

    Em_set = set(Em_list)

    # Optional node pool restriction
    pool_set = set(node_pool) if node_pool is not None else None

    # K axis from topN_nodes dict
    K_values = sorted(topN_nodes_for_label.keys())
    K_max = len(K_values)

    def _subset_limit_for(top_list):
        if subset_N_limit is None:
            return len(top_list)
        return min(subset_N_limit, len(top_list))

    # helper: flatten topN_nodes for this single trial
    def _get_top_list_for_K(K):
        """
        Accepts both shapes:
          - topN_nodes_for_label[K] = [n1, n2, ...]
          - topN_nodes_for_label[K] = [[n1, n2, ...]]  (list-of-lists with len=1)
        """
        raw = topN_nodes_for_label[K]
        # if it's list/tuple of list/tuple → assume [trial_0_list]
        if isinstance(raw, (list, tuple)) and raw and isinstance(raw[0], (list, tuple, set)):
            return list(raw[0])
        else:
            return list(raw)

    # --- determine missing_true_set (single set) ---
    if missing_true_per_trial is not None:
        # if it's list/tuple, take first element; else cast to set
        if isinstance(missing_true_per_trial, (list, tuple)):
            if len(missing_true_per_trial) == 0:
                raise ValueError("missing_true_per_trial is empty.")
            mt0 = missing_true_per_trial[0]
        else:
            mt0 = missing_true_per_trial

        missing_true_set = set(mt0)
        if not missing_true_set <= Em_set:
            raise ValueError("missing_true_set contains nodes that are not in Em.")

        num_missing = len(missing_true_set)
        if subset_size <= 0 or subset_size > num_missing:
            raise ValueError(
                f"subset_size must be in [1, #missing={num_missing}] "
                f"given the provided missing_true_set."
            )
    else:
        # reconstruct from alpha and seed (single split)
        rng = random.Random(seed)
        num_preserve = max(1, int(alpha * m))
        num_preserve = min(num_preserve, m - 1)
        num_missing = m - num_preserve
        if subset_size <= 0 or subset_size > num_missing:
            raise ValueError(
                f"subset_size must be in [1, #missing={num_missing}] for this alpha."
            )

        preserved = rng.sample(Em_list, num_preserve)
        preserved_set = set(preserved)
        missing_true_set = set(Em_list) - preserved_set

    # --- true r-subsets (single trial) ---
    if pool_set is not None:
        mt_eff = missing_true_set & pool_set
    else:
        mt_eff = missing_true_set

    if len(mt_eff) >= subset_size:
        true_r_subsets = {frozenset(c) for c in combinations(mt_eff, subset_size)}
    else:
        true_r_subsets = set()

    # --- main: compute presence over K for each subset ---
    subset_presence_counts = defaultdict(
        lambda: [0] * K_max
    )  # S -> [count_at_K0, ..., count_at_K_{Kmax-1}]
    is_true_subset = {}  # S -> bool

    for k_idx, K in enumerate(K_values):
        top_list = _get_top_list_for_K(K)
        limit = _subset_limit_for(top_list)

        # restrict Top-N(K) to node_pool if given
        if pool_set is not None:
            subset_nodes = [n for n in top_list[:limit] if n in pool_set]
        else:
            subset_nodes = top_list[:limit]

        if len(subset_nodes) < subset_size:
            continue

        seen_here = set()  # avoid multiple counts at same K (not really needed for 1 trial, but safe)

        for comb_nodes in combinations(subset_nodes, subset_size):
            S = frozenset(comb_nodes)
            if S in seen_here:
                continue
            seen_here.add(S)
            subset_presence_counts[S][k_idx] += 1  # single trial → 0 or 1

            if S in true_r_subsets:
                is_true_subset[S] = True
            elif S not in is_true_subset:
                is_true_subset[S] = False

    # helper: total support (sum over K) for a subset
    def total_support_fn(S):
        return sum(subset_presence_counts[S])

    # convert counts -> frequencies per K (0..1); here it's 0 or 1 because 1 trial
    subset_presence_freq = {
        S: [float(c) for c in counts]
        for S, counts in subset_presence_counts.items()
    }

    # number of zeros over K (freq == 0) for each subset
    zeros_per_subset = {
        S: sum(1 for f in freq_vec if f == 0.0)
        for S, freq_vec in subset_presence_freq.items()
    }

    # --- GLOBAL RANKING over ALL subsets (no limit) ---
    all_subsets = list(subset_presence_counts.keys())
    all_subsets_sorted = sorted(
        all_subsets,
        key=lambda S: (-zeros_per_subset.get(S, 0), -total_support_fn(S)),
    )
    # rank 1 = best by (#zeros DESC, support DESC)
    global_rank_index = {S: i + 1 for i, S in enumerate(all_subsets_sorted)}

    # --- UNSUPERVISED GUESSING (subset_size == 2), still available if you want it ---
    guessed_nodes = set()
    chosen_subsets_for_guess = []

    if subset_size == 2 and subset_presence_counts:
        support_cache = {S: total_support_fn(S) for S in subset_presence_counts}

        # consider only subsets that appear at least once
        candidate_subsets = [S for S, supp in support_cache.items() if supp > 0]

        # sort by (#zeros DESC, total_support ASC) – same heuristic as before
        candidate_subsets.sort(
            key=lambda S: (zeros_per_subset[S], -support_cache[S]),
            reverse=True,
        )

        # greedy selection of subsets so that union size == num_missing (if possible)
        for S in candidate_subsets:
            new_nodes = set(S) - guessed_nodes
            if not new_nodes:
                continue
            # don't overshoot target
            if len(guessed_nodes) + len(new_nodes) > num_missing:
                continue
            guessed_nodes.update(new_nodes)
            chosen_subsets_for_guess.append(S)
            if len(guessed_nodes) == num_missing:
                break

        # fallback: if we still don't have enough nodes, fill by node-level zero scores
        if len(guessed_nodes) < num_missing and candidate_subsets:
            node_zero_score = {}
            for S in candidate_subsets:
                z = zeros_per_subset[S]
                for n in S:
                    node_zero_score[n] = max(node_zero_score.get(n, 0), z)
            # rank nodes by best zero score
            ranked_nodes = sorted(
                node_zero_score.keys(),
                key=lambda n: node_zero_score[n],
                reverse=True,
            )
            for n in ranked_nodes:
                if n in guessed_nodes:
                    continue
                guessed_nodes.add(n)
                if len(guessed_nodes) == num_missing:
                    break

    # --- true vs fake subsets (from labels we assigned above) ---
    true_subsets = [S for S, flag in is_true_subset.items() if flag]
    false_subsets = [S for S, flag in is_true_subset.items() if not flag]

    MAX_PLOT_ROWS = 10000  # high safety cap for plotting

    # ======================================================
    # HEATMAP #1: ALL true + ALL fake subsets (selection-wise)
    # ======================================================
    displayed_subsets = list(true_subsets + false_subsets)

    # optional cap (user-controlled) for HEATMAP #1
    if max_subsets_to_show is not None and len(displayed_subsets) > max_subsets_to_show:
        # keep all true subsets, then best fakes by global rank
        true_set = set(true_subsets)
        fake_in_display = [S for S in displayed_subsets if S not in true_set]
        fake_in_display.sort(key=lambda S: global_rank_index.get(S, float("inf")))
        keep_fake = fake_in_display[: max(0, max_subsets_to_show - len(true_subsets))]
        displayed_subsets = true_subsets + keep_fake

    # safety cap for plotting to avoid gigantic HEATMAP figures
    if do_plots and len(displayed_subsets) > MAX_PLOT_ROWS:
        print(
            f"[WARN] Heatmap#1: {len(displayed_subsets)} subsets selected; "
            f"clipping to top {MAX_PLOT_ROWS} by global rank."
        )
        true_set = set(true_subsets)
        fake_in_display = [S for S in displayed_subsets if S not in true_set]
        fake_in_display.sort(key=lambda S: global_rank_index.get(S, float("inf")))

        if len(true_subsets) >= MAX_PLOT_ROWS:
            true_sorted = sorted(
                true_subsets, key=lambda S: global_rank_index.get(S, float("inf"))
            )
            displayed_subsets = true_sorted[:MAX_PLOT_ROWS]
        else:
            keep_fake = fake_in_display[: max(0, MAX_PLOT_ROWS - len(true_subsets))]
            displayed_subsets = true_subsets + keep_fake

    # final ordering for HEATMAP #1: by global rank (1 = best at bottom row)
    displayed_subsets = list(dict.fromkeys(displayed_subsets))  # unique, preserve order
    displayed_subsets.sort(key=lambda S: global_rank_index.get(S, float("inf")))

    # matrix for HEATMAP #1
    if displayed_subsets:
        matrix = np.array(
            [subset_presence_freq[S] for S in displayed_subsets],
            dtype=float,
        )
    else:
        matrix = np.zeros((0, K_max), dtype=float)

    # ======================================================
    # HEATMAP #2: TRUE + low-frequency fakes (support < min true support)
    # ======================================================
    displayed_subsets_lowfreq = []
    matrix_lowfreq = None

    if (
        do_plots
        and plt is not None
        and true_subsets
        and max_subsets_to_show is not None
        and max_subsets_to_show > len(true_subsets)
    ):
        min_true_support = min(total_support_fn(S) for S in true_subsets)

        # fakes strictly less frequent than the WORST true subset
        low_freq_fakes = [
            S
            for S in false_subsets
            if 0 < total_support_fn(S) < min_true_support
        ]

        # sort by support DESC
        low_freq_fakes.sort(key=total_support_fn, reverse=True)

        n_fake_target = max_subsets_to_show - len(true_subsets)
        low_freq_fakes = low_freq_fakes[:n_fake_target]

        print(
            f"Heatmap#2: using {len(low_freq_fakes)} low-frequency fakes "
            f"(support < min_true_support={min_true_support})."
        )

        # combine all trues + selected low-frequency fakes
        displayed_subsets_lowfreq = list(set(true_subsets + low_freq_fakes))

        # order by GLOBAL RANK
        displayed_subsets_lowfreq.sort(
            key=lambda S: global_rank_index.get(S, float("inf"))
        )

        # safety cap
        if len(displayed_subsets_lowfreq) > MAX_PLOT_ROWS:
            print(
                f"[WARN] Heatmap#2: {len(displayed_subsets_lowfreq)} subsets selected; "
                f"clipping to top {MAX_PLOT_ROWS} by global rank."
            )
            true_set2 = set(true_subsets)
            fake2 = [S for S in displayed_subsets_lowfreq if S not in true_set2]
            fake2.sort(key=lambda S: global_rank_index.get(S, float("inf")))
            if len(true_subsets) >= MAX_PLOT_ROWS:
                true_sorted2 = sorted(
                    true_subsets, key=lambda S: global_rank_index.get(S, float("inf"))
                )
                displayed_subsets_lowfreq = true_sorted2[:MAX_PLOT_ROWS]
            else:
                keep_fake2 = fake2[: max(0, MAX_PLOT_ROWS - len(true_subsets))]
                displayed_subsets_lowfreq = true_subsets + keep_fake2
            displayed_subsets_lowfreq = list(set(displayed_subsets_lowfreq))
            displayed_subsets_lowfreq.sort(
                key=lambda S: global_rank_index.get(S, float("inf"))
            )

        matrix_lowfreq = np.array(
            [subset_presence_freq[S] for S in displayed_subsets_lowfreq],
            dtype=float,
        )

    # ======================================================
    # K=1 FILTERED SUBSETS (used for HEATMAP #3 AND prediction)
    # ======================================================
    subsets_k1 = []
    true_k1 = []
    fake_k1 = []
    displayed_subsets_k1 = []
    matrix_k1 = None

    if subset_presence_counts and (1 in K_values):
        k1_idx = K_values.index(1)

        # keep only subsets that appear at least once at K=1
        subsets_k1 = [
            S for S, counts in subset_presence_counts.items()
            if counts[k1_idx] > 0
        ]
        if subsets_k1:
            # sort for a consistent "heatmap order" (best rank at bottom row)
            subsets_k1_sorted = sorted(
                subsets_k1,
                key=lambda S: global_rank_index.get(S, float("inf")),
            )

            true_k1 = [S for S in subsets_k1_sorted if is_true_subset.get(S, False)]
            fake_k1 = [S for S in subsets_k1_sorted if not is_true_subset.get(S, False)]

            displayed_subsets_k1 = list(true_k1)

            # capacity for fakes (if max_subsets_to_show given)
            if max_subsets_to_show is not None:
                remaining_slots = max_subsets_to_show - len(true_k1)
            else:
                remaining_slots = len(fake_k1)

            if remaining_slots > 0:
                fake_k1_sorted = fake_k1  # already sorted by global rank
                displayed_subsets_k1.extend(fake_k1_sorted[:remaining_slots])

            # safety cap
            if len(displayed_subsets_k1) > MAX_PLOT_ROWS:
                print(
                    f"[WARN] Heatmap#3: {len(displayed_subsets_k1)} subsets selected; "
                    f"clipping to top {MAX_PLOT_ROWS} by global rank."
                )
                true_set_k1 = set(true_k1)
                fake_k1_disp = [S for S in displayed_subsets_k1 if S not in true_set_k1]
                fake_k1_disp.sort(
                    key=lambda S: global_rank_index.get(S, float("inf"))
                )
                if len(true_k1) >= MAX_PLOT_ROWS:
                    true_sorted_k1 = sorted(
                        true_k1,
                        key=lambda S: global_rank_index.get(S, float("inf")),
                    )
                    displayed_subsets_k1 = true_sorted_k1[:MAX_PLOT_ROWS]
                else:
                    keep_fake_k1 = fake_k1_disp[
                        : max(0, MAX_PLOT_ROWS - len(true_k1))
                    ]
                    displayed_subsets_k1 = true_k1 + keep_fake_k1

            # unique + order by global rank
            displayed_subsets_k1 = list(dict.fromkeys(displayed_subsets_k1))
            displayed_subsets_k1.sort(
                key=lambda S: global_rank_index.get(S, float("inf"))
            )

            matrix_k1 = np.array(
                [subset_presence_freq[S] for S in displayed_subsets_k1],
                dtype=float,
            )
        else:
            subsets_k1_sorted = []

    else:
        subsets_k1_sorted = []

    # ======================================================
    # PREDICTION based on K=1 subsets (subsets_k1_sorted)
    # ======================================================
    predicted_nodes_k1 = set()
    prediction_subsets_k1 = []

    if subsets_k1_sorted:
        node_sequence = []
        used_subsets = []

        # VISUAL TOP order of full K=1 ranking:
        # subsets_k1_sorted has best rank last → reverse it
        for S in reversed(subsets_k1_sorted):
            new_nodes_in_S = []
            for n in S:
                if n not in predicted_nodes_k1:
                    predicted_nodes_k1.add(n)
                    node_sequence.append(n)
                    new_nodes_in_S.append(n)
            if new_nodes_in_S:
                used_subsets.append(S)
            if len(node_sequence) >= num_missing:
                break

        node_sequence = node_sequence[:num_missing]
        predicted_nodes_k1 = set(node_sequence)

        contrib = set(predicted_nodes_k1)
        prediction_subsets_k1 = []
        seen_nodes_tmp = set()
        for S in reversed(subsets_k1_sorted):
            if any((n in contrib) for n in S):
                prediction_subsets_k1.append(S)
                seen_nodes_tmp.update(n for n in S if n in contrib)
                if seen_nodes_tmp == contrib:
                    break

    # ======================================================
    # EVALUATE PREDICTION: precision, recall, F1 (single trial)
    # ======================================================
    precision_micro = recall_micro = f1_micro = None
    precision_macro = recall_macro = f1_macro = None
    correct_counts_k1_per_trial = []
    precision_k1_per_trial = []
    recall_k1_per_trial = []
    f1_k1_per_trial = []

    if predicted_nodes_k1 and missing_true_set:
        n_correct = len(predicted_nodes_k1 & missing_true_set)
        P_size = len(predicted_nodes_k1)
        T_size = len(missing_true_set)

        precision = n_correct / P_size if P_size > 0 else 0.0
        recall = n_correct / T_size if T_size > 0 else 0.0
        if precision + recall > 0:
            f1 = 2 * precision * recall / (precision + recall)
        else:
            f1 = 0.0

        # single trial → micro == macro
        precision_micro = precision_macro = precision
        recall_micro = recall_macro = recall
        f1_micro = f1_macro = f1

        correct_counts_k1_per_trial = [n_correct]
        precision_k1_per_trial = [precision]
        recall_k1_per_trial = [recall]
        f1_k1_per_trial = [f1]

    # --- result dict ---
    result = {
        "K_values": K_values,
        "subset_presence": {
            tuple(S): subset_presence_freq[S] for S in displayed_subsets
        },
        "is_true_subset": {
            tuple(S): is_true_subset.get(S, False) for S in displayed_subsets
        },
        "displayed_subsets": [tuple(S) for S in displayed_subsets],          # heatmap #1
        "displayed_subsets_lowfreq": [tuple(S) for S in displayed_subsets_lowfreq],  # #2
        "displayed_subsets_k1": [tuple(S) for S in displayed_subsets_k1],    # heatmap #3

        "predicted_nodes_k1": list(predicted_nodes_k1),
        "prediction_subsets_k1": [tuple(S) for S in prediction_subsets_k1],
        "correct_counts_k1_per_trial": correct_counts_k1_per_trial,
        "precision_k1_per_trial": precision_k1_per_trial,
        "recall_k1_per_trial": recall_k1_per_trial,
        "f1_k1_per_trial": f1_k1_per_trial,
        "precision_k1_micro": precision_micro,
        "recall_k1_micro": recall_micro,
        "f1_k1_micro": f1_micro,
        "precision_k1_macro": precision_macro,
        "recall_k1_macro": recall_macro,
        "f1_k1_macro": f1_macro,

        "guessed_nodes": list(guessed_nodes),
        "chosen_subsets_for_guess": [tuple(S) for S in chosen_subsets_for_guess],
        "zeros_per_subset": {
            tuple(S): zeros_per_subset.get(S, 0)
            for S in subset_presence_counts.keys()
        },
        "global_rank_index": {
            tuple(S): global_rank_index[S]
            for S in subset_presence_counts.keys()
        },
    }

    # --- PLOT 1: HEATMAP of presence over K (all subsets selected) ---
    if do_plots and plt is not None and displayed_subsets:
        n_rows = len(displayed_subsets)
        fig_width = 1 + 0.3 * K_max
        fig_height = min(1 + 0.4 * n_rows, 20.0)

        fig, ax = plt.subplots(figsize=(fig_width, fig_height))
        im = ax.imshow(matrix, aspect="auto", origin="lower")

        ax.set_xticks(range(K_max))
        ax.set_xticklabels(K_values, rotation=90)
        ax.set_xlabel("Walk length K")

        y_labels = [
            "{" + ", ".join(str(n) for n in S) + "}" for S in displayed_subsets
        ]
        ax.set_yticks(range(len(displayed_subsets)))
        ax.set_yticklabels(y_labels)

        for idx, text in enumerate(ax.get_yticklabels()):
            S = displayed_subsets[idx]
            if is_true_subset.get(S, False):
                text.set_color("tab:orange")

        cbar = plt.colorbar(im, ax=ax)
        cbar.set_label("Presence (1 trial: 1 = present, 0 = absent)")

        ax.set_title(
            f"Heatmap #1 – Evolution of size-{subset_size} subsets in Top-N(K) (model={label})\n"
            f"Rows follow GLOBAL rank (1=bottom): key = (#zeros DESC, total_support DESC).\n"
            f"All true subsets + ALL fakes (selection-wise)."
        )
        fig.tight_layout()
        plt.show()

    # --- PLOT 2: HEATMAP of low-frequency fakes vs true subsets ---
    if do_plots and plt is not None and displayed_subsets_lowfreq:
        n_rows2 = len(displayed_subsets_lowfreq)
        fig_width2 = 1 + 0.3 * K_max
        fig_height2 = min(1 + 0.4 * n_rows2, 20.0)

        fig3, ax3 = plt.subplots(figsize=(fig_width2, fig_height2))
        im2 = ax3.imshow(matrix_lowfreq, aspect="auto", origin="lower")

        ax3.set_xticks(range(K_max))
        ax3.set_xticklabels(K_values, rotation=90)
        ax3.set_xlabel("Walk length K")

        y_labels2 = [
            "{" + ", ".join(str(n) for n in S) + "}" for S in displayed_subsets_lowfreq
        ]
        ax3.set_yticks(range(len(displayed_subsets_lowfreq)))
        ax3.set_yticklabels(y_labels2)

        for idx, text in enumerate(ax3.get_yticklabels()):
            S = displayed_subsets_lowfreq[idx]
            if is_true_subset.get(S, False):
                text.set_color("tab:orange")

        cbar2 = plt.colorbar(im2, ax=ax3)
        cbar2.set_label("Presence (1 trial: 1 = present, 0 = absent)")

        ax3.set_title(
            f"Heatmap #2 – TRUE subsets vs low-frequency fakes (model={label})\n"
            f"Includes ALL true subsets + fakes with support < min true support.\n"
            f"Rows ordered by the SAME global rank."
        )
        fig3.tight_layout()
        plt.show()

    # --- PLOT 3: HEATMAP of subsets that appear at K=1 at least once ---
    if do_plots and plt is not None and displayed_subsets_k1:
        n_rows3 = len(displayed_subsets_k1)
        fig_width3 = 1 + 0.3 * K_max
        fig_height3 = min(1 + 0.4 * n_rows3, 20.0)

        fig4, ax4 = plt.subplots(figsize=(fig_width3, fig_height3))
        im3 = ax4.imshow(matrix_k1, aspect="auto", origin="lower")

        ax4.set_xticks(range(K_max))
        ax4.set_xticklabels(K_values, rotation=90)
        ax4.set_xlabel("Walk length K")

        y_labels3 = [
            "{" + ", ".join(str(n) for n in S) + "}" for S in displayed_subsets_k1
        ]
        ax4.set_yticks(range(len(displayed_subsets_k1)))
        ax4.set_yticklabels(y_labels3)

        for idx, text in enumerate(ax4.get_yticklabels()):
            S = displayed_subsets_k1[idx]
            if is_true_subset.get(S, False):
                text.set_color("tab:orange")

        cbar3 = plt.colorbar(im3, ax=ax4)
        cbar3.set_label("Presence (1 trial: 1 = present, 0 = absent)")

        ax4.set_title(
            f"Heatmap #3 – Subsets that occur at least once at K=1 (model={label})\n"
            f"All subsets with 0 presence at K=1 are rejected by default.\n"
            f"Rows ordered by the SAME global rank."
        )
        fig4.tight_layout()
        plt.show()

    # --- PLOT 4: zeros-over-K for ALL subsets (true highlighted + vertical bars) ---
    if do_plots and plt is not None and subset_presence_counts:
        # sort all subsets by global rank, then index them 0..N-1 on x-axis
        all_subsets_sorted_for_plot = sorted(
            subset_presence_counts.keys(),
            key=lambda S: global_rank_index.get(S, float("inf")),
        )
        x_idx = np.arange(len(all_subsets_sorted_for_plot))
        zeros_all = [zeros_per_subset[S] for S in all_subsets_sorted_for_plot]

        # color-code true vs fake
        colors = [
            "tab:orange" if is_true_subset.get(S, False) else "tab:blue"
            for S in all_subsets_sorted_for_plot
        ]

        fig5, ax5 = plt.subplots(figsize=(10, 4))

        # vertical bars at true subsets (behind points)
        for i, S in enumerate(all_subsets_sorted_for_plot):
            if is_true_subset.get(S, False):
                ax5.axvline(
                    x=i,
                    ymin=0.0,
                    ymax=1.0,
                    color="tab:orange",
                    alpha=0.1,
                    linewidth=1.0,
                    zorder=0,
                )

        # scatter on top
        ax5.scatter(x_idx, zeros_all, c=colors, s=8, alpha=0.8, zorder=1)

        ax5.set_xlabel("Subsets (sorted by global rank; no labels)")
        ax5.set_ylabel("#zeros over K")
        ax5.set_title(
            "Number of zeros across K for ALL subsets\n"
            "True subsets in orange (points + vertical bars), fake subsets in blue."
        )

        if Line2D is not None:
            legend_elems = [
                Line2D([0], [0], marker="o", linestyle="None", color="tab:orange",
                       label="True subsets", markersize=6),
                Line2D([0], [0], marker="o", linestyle="None", color="tab:blue",
                       label="Fake subsets", markersize=6),
            ]
            ax5.legend(handles=legend_elems, loc="best")
        ax5.grid(alpha=0.2)

        fig5.tight_layout()
        plt.show()

    # --- Histograms: distributions of zeros for TRUE vs FAKE subsets ---
    if do_plots and plt is not None and subset_presence_counts:
        zeros_true = [zeros_per_subset[S] for S in true_subsets] if true_subsets else []
        zeros_fake = [zeros_per_subset[S] for S in false_subsets] if false_subsets else []

        bins = np.arange(-0.5, K_max + 1.5, 1.0)  # integer bins centered on 0..K_max

        if zeros_true:
            fig6, ax6 = plt.subplots(figsize=(6, 4))
            ax6.hist(zeros_true, bins=bins, edgecolor="black", alpha=0.8)
            ax6.set_xticks(range(0, K_max + 1))
            ax6.set_xlabel("#zeros over K")
            ax6.set_ylabel("#TRUE subsets")
            ax6.set_title(
                "Distribution of #zeros over K for TRUE subsets\n"
                f"(model={label}, subset_size={subset_size})"
            )
            ax6.grid(alpha=0.2)
            fig6.tight_layout()
            plt.show()

        if zeros_fake:
            fig7, ax7 = plt.subplots(figsize=(6, 4))
            ax7.hist(zeros_fake, bins=bins, edgecolor="black", alpha=0.8)
            ax7.set_xticks(range(0, K_max + 1))
            ax7.set_xlabel("#zeros over K")
            ax7.set_ylabel("#FAKE subsets")
            ax7.set_title(
                "Distribution of #zeros over K for FAKE subsets\n"
                f"(model={label}, subset_size={subset_size})"
            )
            ax7.grid(alpha=0.2)
            fig7.tight_layout()
            plt.show()

    # --- CDF of zeros for TRUE vs "worse-than-best-true" FAKE subsets ---
    if do_plots and plt is not None and subset_presence_counts and true_subsets:
        # sort all subsets by global rank
        all_sorted = sorted(
            subset_presence_counts.keys(),
            key=lambda S: global_rank_index.get(S, float("inf")),
        )

        # index of the left-most TRUE subset in this ranking
        true_indices = [i for i, S in enumerate(all_sorted) if is_true_subset.get(S, False)]
        if true_indices:
            idx_best_true = min(true_indices)

            # zeros for TRUE subsets (ordered by rank, but only values matter for CDF)
            zeros_true_vals = [zeros_per_subset[S] for S in all_sorted
                               if is_true_subset.get(S, False)]

            # zeros for FAKE subsets strictly to the RIGHT of that best TRUE
            zeros_fake_right = [
                zeros_per_subset[S]
                for i, S in enumerate(all_sorted)
                if i >= idx_best_true and not is_true_subset.get(S, False)
            ]

            # helper to build empirical CDF on integer 0..K_max
            def build_cdf(values, K_max):
                if not values:
                    return None, None
                counts = np.zeros(K_max + 1, dtype=int)
                for z in values:
                    if 0 <= z <= K_max:
                        counts[z] += 1
                cum = np.cumsum(counts) / float(len(values))
                xs = np.arange(0, K_max + 1)
                return xs, cum

            xs_true, cdf_true = build_cdf(zeros_true_vals, K_max)
            xs_fake, cdf_fake = build_cdf(zeros_fake_right, K_max)

            if xs_true is not None and xs_fake is not None:
                fig8, ax8 = plt.subplots(figsize=(6, 4))
                ax8.step(xs_true, cdf_true, where="post", label="TRUE subsets",
                         linewidth=2)
                ax8.step(xs_fake, cdf_fake, where="post", label="FAKE subsets\nworse than best TRUE",
                         linestyle="--", linewidth=2)

                ax8.set_xlim(0, K_max)
                ax8.set_ylim(0, 1.0)
                ax8.set_xticks(range(0, K_max + 1))
                ax8.set_xlabel("#zeros over K")
                ax8.set_ylabel("Cumulative fraction of subsets")
                ax8.set_title(
                    "CDF of #zeros over K\n"
                    "TRUE subsets vs FAKE subsets with worse global rank\n"
                    f"(threshold = left-most TRUE subset, index {idx_best_true})"
                )
                ax8.grid(alpha=0.2)
                ax8.legend()
                fig8.tight_layout()
                plt.show()

    return result

from typing import Dict, List, Tuple, Any, Iterable, Optional
import math
import numpy as np

# ───────────────────────────────────────────────────────────────────────────────
# Compatibility: popcount that works on Python 3.9 (no int.bit_count())
# ───────────────────────────────────────────────────────────────────────────────
try:
    _ = (1).bit_count()  # type: ignore[attr-defined]
    _HAS_BIT_COUNT = True
except AttributeError:
    _HAS_BIT_COUNT = False

def _popcount(x: int) -> int:
    """Count set bits in a non-negative integer, Py3.8+ compatible."""
    if _HAS_BIT_COUNT:
        return x.bit_count()  # type: ignore[attr-defined]
    c = 0
    while x:
        x &= x - 1
        c += 1
    return c

# ───────────────────────────────────────────────────────────────────────────────
# Helpers
# ───────────────────────────────────────────────────────────────────────────────
def _build_bitmasks_per_K(
    topN_nodes_for_label: Dict[int, List[List[Any]]],
    node_to_idx: None,
) -> Tuple[List[int], Dict[int, Dict[Any, int]], int]:
    """
    For each K, build a dict: node -> bitmask of trials where node is present in Top-N(K).
    Returns:
        K_values (sorted list),
        per_K_masks: {K: {node: bitmask(int)}},
        T: number of trials (inferred as max length across K; missing trials are treated as 0).
    """
    K_values = sorted(topN_nodes_for_label.keys())
    # Determine T as max number of trials across K
    T = 0
    for K in K_values:
        T = max(T, len(topN_nodes_for_label[K]))
    per_K_masks: Dict[int, Dict[Any, int]] = {K: {} for K in K_values}

    for K in K_values:
        lists_at_K = topN_nodes_for_label[K]
        for t, toplist in enumerate(lists_at_K):
            for n in toplist:
                per_K_masks[K][n] = per_K_masks[K].get(n, 0) | (1 << t)
    return K_values, per_K_masks, T

def _presence_curve_pair(
    u: Any, v: Any,
    per_K_masks: Dict[int, Dict[Any, int]],
    K_values: List[int],
    T: int
) -> np.ndarray:
    """
    p_k = fraction of trials where {u,v} pair co-appears in Top-N(K).
    Fast via bitmasks.
    """
    if T == 0:
        return np.zeros(len(K_values), dtype=float)
    p = np.zeros(len(K_values), dtype=float)
    for i, K in enumerate(K_values):
        m_u = per_K_masks[K].get(u, 0)
        m_v = per_K_masks[K].get(v, 0)
        hits = _popcount(int(m_u & m_v))
        p[i] = hits / T
    return p

def _safe_norm(x: np.ndarray) -> np.ndarray:
    s = x.sum()
    if s <= 0:
        return np.zeros_like(x)
    return x / s

def _normalized_entropy_over_K(p: np.ndarray) -> float:
    """
    Turn p_k (pair presence probabilities across K) into a distribution q_k ∝ p_k,
    then compute H(q)/log(K). If p is all zeros, return 1.0 (max uncertainty).
    """
    L = len(p)
    if L == 0:
        return 1.0
    q = _safe_norm(p)
    if q.sum() == 0:
        return 1.0
    # Shannon entropy
    eps = 1e-12
    H = -float(np.sum(q * np.log(q + eps)))
    H_max = math.log(L + eps)
    return H / (H_max if H_max > 0 else 1.0)

def _earlyness(p: np.ndarray, K_values: List[int]) -> float:
    """
    Parameter-free 'early mass': 1 - (E[K | presence] / max(K_values)),
    weighted by presence p_k. If p all zero => 0.
    """
    if p.sum() <= 0:
        return 0.0
    K_arr = np.asarray(K_values, dtype=float)
    w = _safe_norm(p)
    ek = float(np.sum(w * K_arr))
    kmax = float(np.max(K_arr)) if len(K_arr) else 1.0
    if kmax <= 0:
        return 0.0
    return 1.0 - ek / kmax

def _level(p: np.ndarray) -> float:
    """
    Overall level of presence (how often the pair appears across trials and K).
    Scale-invariant: mean of p_k.
    """
    if p.size == 0:
        return 0.0
    return float(np.mean(p))

def _geom_mean(a: float, b: float, c: float, eps: float = 1e-12) -> float:
    """Geometric mean of 3 nonnegative numbers."""
    a = max(a, 0.0) + eps
    b = max(b, 0.0) + eps
    c = max(c, 0.0) + eps
    return float((a * b * c) ** (1.0 / 3.0))

def _largest_drop_index(scores: List[float]) -> int:
    """
    Parameter-free cutoff via elbow: find index i with largest negative delta between
    successive sorted (descending) scores. Returns the inclusive index of the last
    'kept' item (i). If list is empty, returns -1.
    """
    if not scores:
        return -1
    if len(scores) == 1:
        return 0
    deltas = [scores[i] - scores[i+1] for i in range(len(scores)-1)]
    i_star = int(np.argmax(deltas))
    return i_star

# ───────────────────────────────────────────────────────────────────────────────
# Main: entropy-based identification via PAIRS only (fast)
# ───────────────────────────────────────────────────────────────────────────────
def identify_true_nodes_entropy_pairs(
    Em: Iterable[Any],
    topN_nodes_for_label: Dict[int, List[List[Any]]],
    *,
    do_plots: bool = True,
    show_top_pairs: int = 25,
) -> Dict[str, Any]:
    """
    Parameter-free (or nearly) identification of likely true nodes using ONLY PAIRS.

    INPUTS
    ------
    Em : iterable of 'true' nodes for the hyperedge (ground-truth set). We do NOT
         use these labels to train; they're only used to color plots if desired
         by the caller. (Here we don't color to keep it generic.)
    topN_nodes_for_label : {K -> [TopN_list_trial_0, TopN_list_trial_1, ...]}
         For a single model/label. Each TopN_list_trial_t is an ORDERED list of nodes.

    do_plots : if True, shows:
        - top pair presence curves p_k across K (for the top-N pairs)
        - per-node score bar

    show_top_pairs : how many top pairs to show in the evolution plot.

    METHOD (unsupervised)
    ---------------------
    1) Build per-K bitmasks across trials for fast set intersections.
    2) For every co-appearing pair {u,v} (observed in any K), compute p_k:
           p_k = (#trials where {u,v} ⊆ TopN(K)) / T
    3) Score each pair using a parameter-free composite:
           s_entropy = 1 - normalized_entropy_over_K(p)
           s_early   = earlyness(p)  ∈ [0,1]
           s_level   = mean(p_k)
       Final pair score: geometric mean of (s_entropy, s_early, s_level)
    4) Rank pairs by score. Convert to node scores by summing pair scores that
       involve the node (Borda-like). Rank nodes by node score.
    5) Suggest a parameter-free cutoff via largest drop ('elbow') on node scores.

    RETURNS
    -------
    {
      "K_values": list[int],
      "T": int,
      "pair_scores": List[{"pair": (u,v), "score": float, "entropy": float, "early": float, "level": float}],
      "node_scores": List[{"node": n, "score": float}],
      "suggested_nodes": List[Any],      # nodes up to elbow on node score curve
      "suggested_cut_index": int,        # index in node_scores of last kept node
      "pair_curves": Dict[(u,v), np.ndarray],  # presence curves for top pairs (limited)
    }
    """
    # 1) Bitmasks per K
    K_values, per_K_masks, T = _build_bitmasks_per_K(topN_nodes_for_label)
    if len(K_values) == 0:
        return {
            "K_values": [],
            "T": 0,
            "pair_scores": [],
            "node_scores": [],
            "suggested_nodes": [],
            "suggested_cut_index": -1,
            "pair_curves": {},
        }

    # 2) Enumerate candidate pairs from observed nodes (across all K)
    #    We only consider pairs that co-appeared at least once in some K (fast check via bit AND).
    from itertools import combinations

    # Collect the universe of nodes that ever appear in any TopN(K) across trials
    node_universe = set()
    for K in K_values:
        node_universe.update(per_K_masks[K].keys())
    node_universe = list(node_universe)

    # Quick index for masks per K per node
    def coappears_any_K(u: Any, v: Any) -> bool:
        for K in K_values:
            if (per_K_masks[K].get(u, 0) & per_K_masks[K].get(v, 0)) != 0:
                return True
        return False

    candidate_pairs: List[Tuple[Any, Any]] = []
    # If the universe is large, this can be heavy; but we prune by co-appearance quickly.
    for u, v in combinations(node_universe, 2):
        if coappears_any_K(u, v):
            candidate_pairs.append((u, v))

    # 3) Score pairs
    pair_scores: List[Tuple[Tuple[Any, Any], float, float, float, float]] = []
    pair_curves: Dict[Tuple[Any, Any], np.ndarray] = {}

    for (u, v) in candidate_pairs:
        p = _presence_curve_pair(u, v, per_K_masks, K_values, T)  # p_k across K
        pair_curves[(u, v)] = p
        s_ent = 1.0 - _normalized_entropy_over_K(p)  # high when concentrated at few K
        s_ear = _earlyness(p, K_values)              # high when mass is at small K
        s_lvl = _level(p)                            # overall prevalence
        s     = _geom_mean(s_ent, s_ear, s_lvl)
        pair_scores.append(((u, v), s, s_ent, s_ear, s_lvl))

    # Sort pairs by composite score (desc)
    pair_scores.sort(key=lambda x: x[1], reverse=True)

    # 4) Node scores = sum of pair scores that include the node
    node_score_map: Dict[Any, float] = {n: 0.0 for n in node_universe}
    for (u, v), s, _, _, _ in pair_scores:
        node_score_map[u] += s
        node_score_map[v] += s

    node_scores = [{"node": n, "score": float(sc)} for n, sc in node_score_map.items()]
    node_scores.sort(key=lambda d: d["score"], reverse=True)

    # Parameter-free elbow on node score list
    score_list = [d["score"] for d in node_scores]
    cut_idx = _largest_drop_index(score_list)  # inclusive index to keep
    suggested_nodes = [d["node"] for d in node_scores[:cut_idx+1]]

    # 5) Plots (optional)
    if do_plots:
        try:
            import matplotlib.pyplot as plt
            # Plot top pair curves
            top_pairs_to_show = pair_scores[:max(0, min(show_top_pairs, len(pair_scores)))]
            if top_pairs_to_show:
                plt.figure(figsize=(8, 4))
                for (u, v), s, _, _, _ in top_pairs_to_show:
                    p = pair_curves[(u, v)]
                    lbl = f"({u},{v}) s={s:.3f}"
                    plt.plot(K_values, p, marker="o", linewidth=1.2, alpha=0.8, label=lbl)
                plt.xlabel("Walk length K")
                plt.ylabel("Pair presence fraction across trials")
                plt.title(f"Top-{len(top_pairs_to_show)} pair curves (entropy+early+level score)")
                plt.grid(alpha=0.3)
                # If too many, skip legend to avoid clutter
                if len(top_pairs_to_show) <= 12:
                    plt.legend(ncol=2, fontsize=8)
                plt.tight_layout()
                plt.show()

            # Plot node scores with suggested elbow cut
            if node_scores:
                xs = np.arange(len(node_scores))
                ys = [d["score"] for d in node_scores]

                plt.figure(figsize=(8, 4))
                plt.plot(xs, ys, marker="o", linewidth=1.2)
                if cut_idx >= 0:
                    plt.axvline(cut_idx + 0.5, color="tab:red", linestyle="--", alpha=0.8,
                                label=f"elbow @ {cut_idx}")
                plt.xlabel("Nodes (sorted by composite score)")
                plt.ylabel("Composite node score (sum over pair scores)")
                plt.title("Node ranking from entropy-early-level pair scoring")
                plt.grid(alpha=0.3)
                if cut_idx >= 0:
                    plt.legend()
                plt.tight_layout()
                plt.show()

        except Exception:
            # plotting is optional; ignore any matplotlib issues
            pass

    # 6) Return structured results
    return {
        "K_values": K_values,
        "T": T,
        "pair_scores": [
            {
                "pair": pair,
                "score": float(score),
                "entropy_component": float(ent),
                "early_component": float(ear),
                "level_component": float(lvl),
            }
            for (pair, score, ent, ear, lvl) in pair_scores
        ],
        "node_scores": node_scores,  # sorted desc
        "suggested_nodes": suggested_nodes,
        "suggested_cut_index": int(cut_idx),
        "pair_curves": {pair: curve for pair, curve in pair_curves.items()},
    }


from typing import Any, Dict, Iterable, List, Tuple, Optional
from itertools import combinations
from collections import Counter, defaultdict
import math
import numpy as np

def identify_true_nodes_entropy_pairs_from_results(
    results: Dict[str, Any],
    label: str,
    *,
    top_pairs_to_plot: int = 20,
    do_plots: bool = True,
) -> Dict[str, Any]:
    """
    Parameter-free(ish) detector of true nodes using *pairs only* and the idea:
      - true pairs tend to be strong/consistent early and then DROP (vanish) later.
    It consumes `results` from plot_topN_stability_over_K_for_models(...).

    Inputs
    ------
    results : dict returned by plot_topN_stability_over_K_for_models
      Must contain:
        - results["K_values"] : List[int] of K
        - results["topN_nodes"][label] : Dict[int, List[List[Any]]]
            For each K, a list over trials of ORDERED Top-N lists (candidates at that K)
        - results["missing_true_sets"] : List[set] (one per trial), to infer target size & (optional) eval
    label   : which model to read from results["topN_nodes"]

    Outputs
    -------
    det : dict with
      - "K_values"                  : list of K
      - "pair_fractions"            : dict[(u,v)] -> list over K of fraction of trials where pair seen
      - "pair_scores"               : dict[(u,v)] -> final score S (see below)
      - "ranked_pairs"              : list of ((u,v), score) sorted desc
      - "selected_nodes"            : list of chosen nodes (greedy cover by pairs) with target size ~= #missing
      - "selected_pairs"            : the pairs that contributed to covering selected_nodes
      - "diagnostics_per_pair"      : dict[(u,v)] -> metrics {entropy, burstiness, tail_mass, k_peak, earlyness}
      - (optional) "eval"           : micro precision/recall/F1 against provided missing_true sets (if present)

    Scoring (parameter free):
      For each pair p, build f_k = (#trials where p appears in Top-N(K)) / (#trials at K).
      Let s = sum_k f_k. If s==0 => ignore.
      Normalize q_k = f_k / s.
      Entropy H = -sum_k q_k log(q_k) / log(K_max)  (0..1).  High H = spread, Low H = concentrated.
      Burstiness B = 1 - H (favor concentrated-in-K behavior).
      k_peak = argmax f_k (first peak).
      Tail mass T = (sum_{k > k_peak} f_k)/s  (want small if there's a drop).
      Earlyness E = 1 - (k_peak - 1)/(K_max - 1)  (favor early peak; E in (0,1], E=1 if peak at K=1).
      Final score S = B * (1 - T) * E.

      Intuition: large S when pair is strong early, then collapses (small tail), and concentrated (drop-like).
    """
    # ---- Pull essentials from results ----
    if "K_values" not in results or "topN_nodes" not in results:
        raise ValueError("results must include 'K_values' and 'topN_nodes'")

    K_values: List[int] = list(results["K_values"])
    K_values.sort()
    topN_nodes_for_label: Dict[int, List[List[Any]]] = results["topN_nodes"].get(label, {})
    if not topN_nodes_for_label:
        raise ValueError(f"No 'topN_nodes' found for label={label}")

    # Normalize to ordered lists per K
    perK_lists: List[List[List[Any]]] = []
    for K in K_values:
        lists_at_K = topN_nodes_for_label.get(K, [])
        perK_lists.append(lists_at_K)

    # Trials count per K (can vary if something went wrong; we use per-K)
    trials_per_K = [len(lists_at_K) for lists_at_K in perK_lists]
    if min(trials_per_K) == 0:
        raise ValueError("Some K have zero trials in 'topN_nodes' — cannot proceed.")

    # Infer target missing size from results["missing_true_sets"] if available (usually constant across trials)
    missing_true_sets = results.get("missing_true_sets", None)
    target_missing = None
    if missing_true_sets:
        sizes = [len(set(mt)) for mt in missing_true_sets if mt]
        target_missing = int(round(np.median(sizes))) if sizes else None

    # ---- Build pair presence fractions f_k ----
    # For each K, for each trial, we count all pairs in that Top-N list.
    # Complexity: O(K * T * N_top^2). Manageable for typical N_top.
    pair_counts_per_K: List[Counter] = []
    observed_pairs = set()

    for lists_at_K in perK_lists:
        c = Counter()
        for top_list in lists_at_K:
            # set is OK, but we want within-TopN co-occurrence, so combinations of unique nodes
            seen = list(dict.fromkeys(top_list))  # ensure uniqueness & stable order
            for u, v in combinations(seen, 2):
                if u <= v:
                    pair = (u, v)
                else:
                    pair = (v, u)
                c[pair] += 1
        pair_counts_per_K.append(c)
        observed_pairs.update(c.keys())

    # Convert to fractions per K
    pair_fractions: Dict[Tuple[Any, Any], List[float]] = {}
    for pair in observed_pairs:
        f = []
        for k_idx, c in enumerate(pair_counts_per_K):
            T_k = trials_per_K[k_idx]
            cnt = c.get(pair, 0)
            f.append(cnt / float(T_k))
        pair_fractions[pair] = f

    # ---- Score each pair with the entropy-drop-earlyness heuristic ----
    def _safe_log(x: float) -> float:
        return math.log(x) if x > 0 else 0.0

    K_max = len(K_values)
    pair_scores: Dict[Tuple[Any, Any], float] = {}
    diagnostics_per_pair: Dict[Tuple[Any, Any], Dict[str, float]] = {}

    for pair, fvec in pair_fractions.items():
        s = float(sum(fvec))
        if s <= 0:
            continue
        # Normalize
        q = [fk / s for fk in fvec]
        # Entropy (normalized to [0,1])
        H_raw = -sum(qk * _safe_log(qk) for qk in q if qk > 0.0)
        H = H_raw / _safe_log(K_max) if K_max > 1 else 0.0
        B = 1.0 - H  # burstiness

        # Peak & tail
        k_peak = int(np.argmax(fvec))  # index in 0..K_max-1
        tail_mass = float(sum(fvec[k_peak + 1:])) / s if k_peak + 1 < K_max else 0.0

        # Earlyness (favor early peak)
        earlyness = 1.0
        if K_max > 1:
            earlyness = 1.0 - (k_peak) / (K_max - 1)

        score = B * (1.0 - tail_mass) * earlyness
        pair_scores[pair] = score
        diagnostics_per_pair[pair] = {
            "entropy": H,
            "burstiness": B,
            "tail_mass": tail_mass,
            "k_peak_index": float(k_peak),   # 0-based
            "k_peak_value": float(K_values[k_peak]),
            "earlyness": earlyness,
            "sum_f": s,
        }

    # Rank pairs by score desc, tie-break by higher sum_f then lexicographic
    ranked_pairs = sorted(
        pair_scores.items(),
        key=lambda it: (it[1], diagnostics_per_pair[it[0]]["sum_f"], it[0]),
        reverse=True
    )

    # ---- Select nodes greedily from top-ranked pairs until target size is reached ----
    selected_nodes: List[Any] = []
    selected_nodes_set = set()
    selected_pairs: List[Tuple[Any, Any]] = []

    if target_missing is None:
        # Fallback: estimate target as mode of Top-N size minus preserved? Use a simple heuristic:
        # take number of distinct nodes that appear at K=1 across all trials, capped at median missing size if available.
        distinct_at_k1 = set()
        for top_list in perK_lists[0]:
            distinct_at_k1.update(top_list)
        target_missing = min(len(distinct_at_k1), 6)  # conservative fallback

    for (u, v), _ in ranked_pairs:
        new = []
        if u not in selected_nodes_set:
            new.append(u)
        if v not in selected_nodes_set:
            new.append(v)
        if not new:
            continue
        # don't overshoot too wildly; allow last step to exceed a bit if target is odd
        if len(selected_nodes_set) + len(new) > target_missing and len(selected_nodes_set) >= target_missing:
            break
        selected_nodes.extend(new)
        selected_nodes_set.update(new)
        selected_pairs.append((u, v))
        if len(selected_nodes_set) >= target_missing:
            break

    # ---- Optional evaluation against provided missing_true_sets (micro over trials) ----
    eval_res = None
    if missing_true_sets:
        # micro precision/recall/F1 across trials
        P = set(selected_nodes)
        if len(P) > 0:
            tot_tp = 0
            tot_t = 0
            for mt in missing_true_sets:
                Tset = set(mt)
                tot_tp += len(P & Tset)
                tot_t += len(Tset)
            precision_micro = tot_tp / (len(P) * len(missing_true_sets))
            recall_micro = tot_tp / tot_t if tot_t > 0 else 0.0
            f1_micro = (2 * precision_micro * recall_micro / (precision_micro + recall_micro)
                        if precision_micro + recall_micro > 0 else 0.0)
            eval_res = dict(precision_micro=precision_micro,
                            recall_micro=recall_micro,
                            f1_micro=f1_micro)

    # ---- Plots: evolution of top pairs (their f_k over K) + histogram of k_peak ----
    if do_plots:
        try:
            import matplotlib.pyplot as plt
        except Exception:
            plt = None
        if plt is not None and ranked_pairs:
            # 1) Evolution curves for top pairs
            show = min(top_pairs_to_plot, len(ranked_pairs))
            xs = K_values
            plt.figure(figsize=(8, 5))
            for i in range(show):
                pair, sc = ranked_pairs[i]
                f = pair_fractions[pair]
                plt.plot(xs, f, marker="o", linewidth=1.5, label=f"{pair}  S={sc:.3f}")
            plt.xlabel("Walk length K")
            plt.ylabel("Fraction of trials containing pair in Top-N(K)")
            plt.title(f"[{label}] Top-{show} entropy-drop pairs (evolution across K)")
            plt.grid(alpha=0.3)
            if show <= 12:
                plt.legend(fontsize=8)
            plt.tight_layout()
            plt.show()

            # 2) Histogram of peak K for top pairs (qualitative check: early peaks dominate)
            peaks = [int(diagnostics_per_pair[p][ "k_peak_value"]) for p, _ in ranked_pairs[:show]]
            plt.figure(figsize=(6, 4))
            bins = np.arange(min(K_values) - 0.5, max(K_values) + 1.5, 1.0)
            plt.hist(peaks, bins=bins, edgecolor="black", alpha=0.85)
            plt.xticks(K_values)
            plt.xlabel("Peak K (first argmax of f_k)")
            plt.ylabel(f"#pairs in top {show}")
            plt.title(f"[{label}] Peak locations of top entropy-drop pairs")
            plt.grid(alpha=0.2)
            plt.tight_layout()
            plt.show()

    # ---- Package result ----
    det = {
        "K_values": K_values,
        "pair_fractions": {pair: pair_fractions[pair] for pair, _ in ranked_pairs},  # only ranked
        "pair_scores": dict(ranked_pairs),
        "ranked_pairs": ranked_pairs,
        "selected_nodes": list(selected_nodes_set),
        "selected_pairs": selected_pairs,
        "diagnostics_per_pair": diagnostics_per_pair,
    }
    if eval_res is not None:
        det["eval"] = eval_res
    return det


from collections import defaultdict
from statistics import median
import numpy as np


def guess_true_nodes_single_trial(results,
                                  label: str,
                                  K_window=None,      # e.g. (1, 15). None => first 15% of K (>=5) or all if shorter
                                  ensure_nonempty: bool = True):
    """
    Use ONLY ONE TRIAL's Top-N(K) lists to guess true nodes.

    Inputs
    ------
    results : dict
        Output of plot_topN_stability_over_K_for_models(...).
        Must contain:
          results["K_values"]               -> list[int]
          results["topN_nodes"][label][K]   -> list of Top-N lists over trials; here length==1.

    label : str
        Model label to use (key into results["topN_nodes"]).

    K_window : (K_min, K_max) or None
        Range of walk lengths to use (inclusive). If None, use the first 15% of K
        (at least 5 steps; capped by available K).

    ensure_nonempty : bool
        If True, fall back to a small top set by score if strict thresholds pick none.

    Returns
    -------
    selected_nodes : list
        Guessed nodes (sorted by score descending).
    scored_rows : list[dict]
        Diagnostics: [{"node": u, "F": f, "S": s, "score": f*s, "ops": ops, "stays": stays}, ...]
        sorted by score descending.
    """

    K_values = results["K_values"]
    topN_nodes_label = results["topN_nodes"][label]  # dict: K -> [TopN_list_per_trial]; here each value is [topN_for_trial0]

    # --- choose K window automatically if not given ---
    K_all = list(sorted(K_values))
    if not K_all:
        return [], []
    if K_window is None:
        L = len(K_all)
        win_len = max(5, int(np.ceil(0.15 * L)))  # first 15% but at least 5
        win_len = min(win_len, L)
        K_use = K_all[:win_len]
    else:
        kmin, kmax = K_window
        K_use = [K for K in K_all if kmin <= K <= kmax]
        if not K_use:  # safety
            K_use = K_all

    # --- extract the single trial's Top-N lists across K ---
    top_lists_by_K = []
    for K in K_use:
        lists_at_K = topN_nodes_label.get(K, [])
        if not lists_at_K:
            # No data for that K; skip
            continue
        # single trial => take index 0
        top_lists_by_K.append(list(lists_at_K[0]))

    if len(top_lists_by_K) == 0:
        return [], []

    # universe of candidate nodes (those that ever appear in Top-N in this window)
    all_nodes = sorted(set().union(*map(set, top_lists_by_K)))
    idx_of = {u: i for i, u in enumerate(all_nodes)}

    # --- Presence (F) and consecutive survival (S) over K (single trial) ---
    T = len(top_lists_by_K)          # number of K snapshots
    transitions = max(0, T - 1)

    # presence count across K
    pres_counts = defaultdict(int)
    for lst in top_lists_by_K:
        for u in lst:
            pres_counts[u] += 1

    # consecutive survivals
    stay_counts = defaultdict(int)
    opp_counts  = defaultdict(int)
    for t in range(T - 1):
        prev = set(top_lists_by_K[t])
        curr = set(top_lists_by_K[t + 1])
        surv = prev & curr
        for u in prev:
            opp_counts[u] += 1
        for u in surv:
            stay_counts[u] += 1

    # compute F and S
    F = {}
    S = {}
    for u in all_nodes:
        F[u] = pres_counts.get(u, 0) / float(T)           # fraction of K where present
        ops = opp_counts.get(u, 0)
        stays = stay_counts.get(u, 0)
        S[u] = (stays / float(ops)) if ops > 0 else 0.0   # fraction of K->K+1 where it survives

    # --- data-driven thresholds (robust to single trial) ---
    F_vals = np.array(list(F.values()), dtype=float)
    S_vals = np.array(list(S.values()), dtype=float)

    if F_vals.size == 0:
        return [], []

    F_Q1, F_med, F_Q3 = np.quantile(F_vals, [0.25, 0.5, 0.75])
    F_IQR = F_Q3 - F_Q1
    F_max = float(F_vals.max())
    # keep this strict but achievable even with one trial:
    tau_F = max(F_Q3, F_max - F_IQR)

    S_med = float(np.median(S_vals))

    # --- primary selection ---
    rows = []
    selected = []
    for u in all_nodes:
        f = float(F[u]); s = float(S[u])
        score = f * s
        rows.append({"node": u,
                     "F": f, "S": s, "score": score,
                     "ops": int(opp_counts.get(u, 0)), "stays": int(stay_counts.get(u, 0))})
        if (f > tau_F) and (s >= S_med):   # note: >= on S is useful when S is discrete
            selected.append(u)

    # --- non-empty fallback(s), if requested ---
    if ensure_nonempty and len(selected) == 0:
        # 1) allow equality on F too
        selected = [u for u in all_nodes if (F[u] >= tau_F) and (S[u] >= S_med)]

    if ensure_nonempty and len(selected) == 0:
        # 2) percentile on score
        scores = np.array([r["score"] for r in rows], dtype=float)
        p95 = float(np.quantile(scores, 0.95)) if scores.size else 1.0
        selected = [r["node"] for r in rows if r["score"] >= p95]

    if ensure_nonempty and len(selected) == 0:
        # 3) top-k by score (k ~ 5% of candidates, at least 1)
        rows_sorted = sorted(rows, key=lambda d: d["score"], reverse=True)
        k = max(1, int(round(0.05 * len(rows_sorted))))
        selected = [r["node"] for r in rows_sorted[:k]]

    # final ranked diagnostics
    rows_sorted = sorted(rows, key=lambda d: d["score"], reverse=True)
    # keep only the selected in the final list, but sorted by score
    selected_sorted = [r["node"] for r in rows_sorted if r["node"] in set(selected)]

    return selected_sorted, rows_sorted



def guess_true_nodes_single_trial_pairs(results, label: str, N_pick: int = None):
    """
    Parameter-free (single-trial) true-node guessing using EARLY→LATE pair vanish.
    - Auto change-point K_c = argmax drop in |TopN(1) ∩ TopN(K)|.
    - Score(u) = (early_pair_deg[u] - late_pair_deg[u]) * F(u) * (1 - F_late(u)).
    - Returns top-|missing_true| if available, else a small top-k.

    Inputs
    ------
    results: dict from plot_topN_stability_over_K_for_models(...)
      needs:
        results["K_values"]
        results["topN_nodes"][label][K] -> [TopN_list]   # single trial -> length 1
        results["missing_true_sets"]    -> [set]         # optional

    label: which model to use.

    N_pick: override number to return. If None, uses |missing_true_sets[0]| if present,
            else max(1, round(0.05 * #candidates)).

    Returns
    -------
    guessed_nodes : list
    diagnostics   : dict with fields:
        K_c, early_pairs_count, late_pairs_count,
        rows (per-node scores & components, sorted by score desc)
    """

    K_values = sorted(results["K_values"])
    topN_byK_lists = results["topN_nodes"][label]  # dict: K -> [list_for_trial0]
    # single trial → extract per-K TopN list
    top_byK = []
    for K in K_values:
        lsts = topN_byK_lists.get(K, [])
        if not lsts:
            top_byK.append([])
        else:
            top_byK.append(list(lsts[0]))

    # If we have missing_true size, use it for N_pick
    if N_pick is None:
        mts = results.get("missing_true_sets", [])
        if mts and len(mts) >= 1 and isinstance(mts[0], (set, frozenset)):
            N_pick = len(mts[0])
        else:
            # 5% of candidates (≥1)
            all_nodes = sorted(set().union(*map(set, top_byK)))
            N_pick = max(1, int(round(0.05 * max(1, len(all_nodes)))))

    # --- 1) change-point from largest drop in |TopN(1) ∩ TopN(K)| ---
    if not top_byK or not top_byK[0]:
        return [], {"K_c": None, "rows": []}

    base = set(top_byK[0])
    inter_sizes = []
    for lst in top_byK:
        inter_sizes.append(len(base & set(lst)))
    # discrete derivative
    drops = [inter_sizes[t] - inter_sizes[t+1] for t in range(len(inter_sizes)-1)]
    if not drops:
        K_c_idx = 0
    else:
        K_c_idx = int(np.argmax(drops))  # index in [0..len(K)-2]
    K_c = K_values[K_c_idx]

    # --- 2) early & late pair sets and per-node pair degrees ---
    def pairs_of(lst):
        s = set()
        if len(lst) >= 2:
            for u, v in combinations(lst, 2):
                if u != v:
                    s.add((u, v) if u <= v else (v, u))
        return s

    early_pairs = set()
    late_pairs  = set()
    for iK, lst in enumerate(top_byK):
        if iK <= K_c_idx:
            early_pairs |= pairs_of(lst)
        else:
            late_pairs  |= pairs_of(lst)

    early_deg = defaultdict(int)
    late_deg  = defaultdict(int)
    for u, v in early_pairs:
        early_deg[u] += 1; early_deg[v] += 1
    for u, v in late_pairs:
        late_deg[u]  += 1; late_deg[v]  += 1

    # --- presence fractions across K and across LATE only ---
    T = len(top_byK)
    presence_all = defaultdict(int)
    presence_late = defaultdict(int)
    late_count = max(1, T - (K_c_idx + 1))  # avoid 0

    for iK, lst in enumerate(top_byK):
        s = set(lst)
        for u in s:
            presence_all[u] += 1
        if iK > K_c_idx:
            for u in s:
                presence_late[u] += 1

    all_nodes = sorted(set().union(*map(set, top_byK)))
    F = {u: presence_all.get(u,0)/float(T) for u in all_nodes}
    F_late = {u: presence_late.get(u,0)/float(late_count) for u in all_nodes}

    # --- 3) vanish score (parameter-free) ---
    rows = []
    for u in all_nodes:
        vanish = max(0, early_deg[u] - late_deg[u])
        score = vanish * F[u] * (1.0 - F_late[u])
        rows.append({
            "node": u,
            "score": float(score),
            "vanish_pairs": int(vanish),
            "early_pairs": int(early_deg[u]),
            "late_pairs": int(late_deg[u]),
            "F_all": float(F[u]),
            "F_late": float(F_late[u]),
        })

    rows.sort(key=lambda d: d["score"], reverse=True)

    guessed = [r["node"] for r in rows[:N_pick]]

    diags = {
        "K_c": K_c,
        "early_pairs_count": len(early_pairs),
        "late_pairs_count": len(late_pairs),
        "rows": rows,
    }
    return guessed, diags


def guess_true_nodes_from_bars(results_by_source, *, model_label, K_range=(1,10)):
    """
    results_by_source: dict like {
        "topN": results_topN,               # output dict for source='topN'
        "consecutive": results_consecutive, # output dict for source='consecutive'
        "intersection": results_intersect   # output dict for source='intersection', built with K_range
    }
    model_label: e.g. "Hyperwalk" or "Clique"
    K_range: the [Kmin,Kmax] you used for the intersection run
    Returns: set of guessed TRUE nodes (conservative).
    """
    # 1) Early-K intersection picks (bars shown in the 3rd plot)
    # In your plotting code the third plot is built from results["common_nodes"][label]
    inter_nodes = set()
    inter_res = results_by_source.get("intersection", {})
    if inter_res and "common_nodes" in inter_res and model_label in inter_res["common_nodes"]:
        # every entry there had freq=1 by construction; keep all listed nodes
        inter_nodes = {e["node"] for e in inter_res["common_nodes"][model_label]}

    # 2) Perfect stickiness = proof
    def _freq_map(res):
        out = {}
        for e in res.get("common_nodes", {}).get(model_label, []):
            out[e["node"]] = float(e["freq"])
        return out

    f_topN = _freq_map(results_by_source.get("topN", {}))            # fraction of K where in TopN
    f_cons = _freq_map(results_by_source.get("consecutive", {}))     # fraction of K->K+1 survivals

    sticky_nodes = {n for n in f_topN.keys() & f_cons.keys() if f_topN[n] == 1.0 and f_cons[n] == 1.0}

    # 3) Conservative union (within a model)
    guessed = inter_nodes | sticky_nodes
    return guessed


def _src_key_pretty_to_internal(src: str) -> str:
    """
    Normalize source key to internal keys used in results['reranked_topN']:
      - accepts 'topN', 'top_n', 'top-n' -> 'topn'
      - leaves 'consecutive' and 'intersection' unchanged
    """
    s = (src or "").strip().lower()
    if s in {"topn", "top_n", "top-n"}:
        return "topn"
    return s


def guess_missing_nodes_from_precomputed_rerank(
    Em,
    results,
    *,
    model_label: str,
    source: str = "topN",     # "topN" | "consecutive" | "intersection" (any case)
    trial_index: int = 0,
):
    """
    Picks the first m nodes from results['reranked_topN'][model_label][src_key],
    where m = |results['missing_true_sets'][trial_index]|.
    No rescoring is performed here.

    If no precomputed rerank is available, returns:
      {
        "guessed": [],
        "metrics": None,
        "missing_true_set": <set>,
        "status": "no_precomputed_rerank"
      }
    """
    # --- derive size m of the missing set for this trial ---
    mt_sets = results.get("missing_true_sets", [])
    if not mt_sets:
        return {
            "guessed": [],
            "metrics": None,
            "missing_true_set": set(),
            "status": "no_missing_true_sets",
        }
    if not (0 <= trial_index < len(mt_sets)):
        return {
            "guessed": [],
            "metrics": None,
            "missing_true_set": set(),
            "status": f"invalid_trial_index_{trial_index}",
        }

    missing_true = set(mt_sets[trial_index])
    m = len(missing_true)
    if m <= 0:
        return {
            "guessed": [],
            "metrics": None,
            "missing_true_set": missing_true,
            "status": "empty_missing_set",
        }

    # --- fetch precomputed rerank list (do not raise if missing) ---
    src_key = _src_key_pretty_to_internal(source)
    rr = results.get("reranked_topN", {}).get(model_label, {}).get(src_key, None)

    if not rr:
        # Not available (either missing entirely or empty list)
        return {
            "guessed": [],
            "metrics": None,
            "missing_true_set": missing_true,
            "status": "no_precomputed_rerank",
        }

    # rr is a list like [{'node': n, 'score': v, 'is_true': bool}, ...]
    nodes = [d.get("node") for d in rr][:m]

    hits = len(set(nodes) & missing_true)
    k = len(nodes)
    precision = (hits / k) if k else 0.0
    recall    = (hits / m) if m else 0.0
    f1        = (2 * precision * recall) / (precision + recall) if (precision + recall) > 0 else 0.0

    return {
        "guessed": nodes,
        "metrics": {
            "m_missing": m,
            "k_selected": k,
            "hits": hits,
            "precision": precision,
            "recall": recall,  # equals precision when k == m, kept for completeness
            "f1": f1,
            "source": src_key,
            "model": model_label,
        },
        "missing_true_set": missing_true,
        "status": "ok",
    }

import numpy as np
def evaluate_models_over_edges_precomputed(
    Em_list,                   # list of edges (each Em is an iterable)
    Vpool,
    node_map,
    *,
    models: dict,              # {"Hyperwalk": S_steps_hyper, "Clique": S_steps_clique, ...}
    make_results_fn,           # a callable that returns `results` for one Em
    sources=("topN","consecutive","intersection"),
    # --- NEW: greedy baseline options ---
    do_greedy_baseline: bool = False,
    K_greedy: int = 1,
    alpha: float = 0.5,
    seed: int = 123,
    method: str = "js_generalized",
):
    """
    For each Em:
      - call make_results_fn(...) to obtain a `results` that already contains
        results['reranked_topN'][label][src_key] (if you want to use them).
      - select m guesses from the precomputed reranked list.
      - optionally: run a greedy baseline that mimics your old greedy_fill.
      - aggregate micro/macro metrics per (model, source).
    """
    import numpy as np
    import random

    rng = random.Random(seed)

    # --------------- helper: source name normalizer ---------------
    def _src_key_pretty_to_internal(s: str) -> str:
        s = str(s).lower()
        if s in ("topn", "top_n", "top-n", "top n"):
            return "topn"
        return s

    # --------------- helper: use precomputed rerank ---------------
    def guess_missing_nodes_from_precomputed_rerank(
        Em,
        results,
        *,
        model_label: str,
        source: str = "topN",     # "topN" | "consecutive" | "intersection" (any case)
        trial_index: int = 0,
    ):
        """
        Picks the first m nodes from results['reranked_topN'][model_label][src_key],
        where m = |results['missing_true_sets'][trial_index]|.
        If no rerank is available, returns None.
        """
        mt_sets = results.get("missing_true_sets", [])
        if not mt_sets:
            return None

        if trial_index < 0 or trial_index >= len(mt_sets):
            return None

        missing_true = set(mt_sets[trial_index])
        m = len(missing_true)
        if m <= 0:
            return {
                "guessed": [],
                "metrics": {
                    "m_missing": 0,
                    "k_selected": 0,
                    "hits": 0,
                    "precision": 0.0,
                    "recall": 0.0,
                    "f1": 0.0,
                    "source": source,
                },
                "missing_true_set": missing_true,
            }

        src_key = _src_key_pretty_to_internal(source)
        rr = results.get("reranked_topN", {}).get(model_label, {}).get(src_key, None)
        if rr is None:
            # No precomputed rerank: signal "nothing"
            return None

        # rr is a list like [{'node': n, 'score': v, 'is_true': bool}, ...]
        nodes = [d["node"] for d in rr][:m]
        hits = len(set(nodes) & missing_true)
        k = len(nodes)
        prec = hits / k if k else 0.0
        rec  = hits / m if m else 0.0
        f1   = (2*prec*rec)/(prec+rec) if (prec+rec) > 0 else 0.0

        return {
            "guessed": nodes,
            "metrics": {
                "m_missing": m,
                "k_selected": k,
                "hits": hits,
                "precision": prec,
                "recall": rec,
                "f1": f1,
                "source": source,
            },
            "missing_true_set": missing_true,
        }

    # --------------- NEW helper: greedy like your old greedy_fill ---------------
    def greedy_guess_like_old(
        Em,
        S_steps,
        Vpool_local,
        *,
        alpha: float,
        seed_local: int,
        K_greedy: int,
        method: str = "js_generalized",
    ):
        """
        Single-trial greedy guess:

          - sample preserved using alpha
          - target_missing = Em \ preserved
          - then greedily choose |target_missing| nodes using your old greedy_fill:
              at each step t, pick j (not already used) that maximizes
              score(preserved + chosen + [j]) under S_steps[min(t, K_cap-1)]
        """
        import numpy as np

        rng_local = random.Random(seed_local)

        Em_list = list(Em)
        m = len(Em_list)
        if m <= 1:
            return None  # nothing to guess or trivial

        # stable candidate pool
        V_pool = sorted(set(Vpool_local))

        num_preserve = max(1, int(alpha * m))
        num_preserve = min(num_preserve, m - 1)
        num_missing  = m - num_preserve
        if num_missing <= 0:
            return None

        # choose preserved
        preserved_list = rng_local.sample(Em_list, num_preserve)
        preserved_set  = set(preserved_list)
        target_missing = [x for x in Em_list if x not in preserved_set]
        target_missing_set = set(target_missing)

        # cap K index to length of S_steps
        K_cap = max(1, min(int(K_greedy), len(S_steps)))

        def greedy_fill(preserved, must_keep, need, S_steps_inner, V_pool_inner, node_map_inner):
            chosen = list(must_keep)
            used = set(preserved) | set(must_keep)
            for t in range(need):
                best_j, best_score = None, float("-inf")
                # your original: S_curr = S_steps[min(t, K-1)]
                S_curr = S_steps_inner[min(t, K_cap - 1)]
                for j in V_pool_inner:
                    if j in used:
                        continue
                    cand_edge = preserved + chosen + [j]
                    scored = compute_hyperedge_scores(
                        [cand_edge],
                        S_curr,
                        node_map_inner,
                        methods=[method],
                    )
                    s = float(scored[method][0])
                    if s > best_score:
                        best_score, best_j = s, j
                if best_j is None:
                    break
                chosen.append(best_j)
                used.add(best_j)
            return chosen

        guessed = greedy_fill(
            preserved=preserved_list,
            must_keep=[],
            need=num_missing,
            S_steps_inner=S_steps,
            V_pool_inner=V_pool,
            node_map_inner=node_map,
        )

        guessed_set = set(guessed)
        hits = len(guessed_set & target_missing_set)
        k = len(guessed)
        m_true = len(target_missing_set)
        prec = hits / k if k else 0.0
        rec  = hits / m_true if m_true else 0.0
        f1   = (2*prec*rec)/(prec+rec) if (prec+rec) > 0 else 0.0

        return {
            "guessed": guessed,
            "preserved": preserved_list,
            "target_missing": target_missing,
            "metrics": {
                "m_missing": m_true,
                "k_selected": k,
                "hits": hits,
                "precision": prec,
                "recall": rec,
                "f1": f1,
                "source": f"greedy@K={K_greedy}",
            },
        }

    # --------------- MAIN: aggregate metrics ---------------
    per_model_source = {model: {s: [] for s in sources} for model in models.keys()}

    # If we also want greedy baselines in the summary:
    if do_greedy_baseline:
        for model_label in models.keys():
            greedy_key = f"greedy@K={K_greedy}"
            per_model_source[model_label][greedy_key] = []

    for Em in Em_list:
        # 1) Get precomputed Top-N / re-rank results for this edge
        results = make_results_fn(Em)

        # 2) TopN/consecutive/intersection from precomputed rerank
        for model_label in models.keys():
            for src in sources:
                out = guess_missing_nodes_from_precomputed_rerank(
                    Em,
                    results,
                    model_label=model_label,
                    source=src,
                    trial_index=0,
                )
                if out is None:
                    # no rerank or missing info for this (model, src, Em)
                    continue
                per_model_source[model_label][src].append(out["metrics"])

        # 3) Greedy baseline, if requested
        if do_greedy_baseline:
            for model_label, S_steps in models.items():
                g_out = greedy_guess_like_old(
                    Em,
                    S_steps,
                    Vpool,
                    alpha=alpha,
                    seed_local=rng.randint(0, 10**9),
                    K_greedy=K_greedy,
                    method=method,
                )
                if g_out is None:
                    continue
                per_model_source[model_label][f"greedy@K={K_greedy}"].append(g_out["metrics"])

    # 4) Aggregate micro/macro
    summary = {model: {} for model in models.keys()}
    for model_label in models.keys():
        for src, mets in per_model_source[model_label].items():
            if not mets:
                summary[model_label][src] = {
                    "macro_mean": {"precision": 0.0, "recall": 0.0, "f1": 0.0},
                    "micro": {
                        "precision": 0.0,
                        "recall": 0.0,
                        "f1": 0.0,
                        "hits": 0,
                        "selected": 0,
                        "missing": 0,
                        "n_edges": 0,
                    },
                    "n_edges": 0,
                    "n_valid": 0,
                    "n_skipped": 0,
                }
                continue

            total_hits = sum(m["hits"] for m in mets)
            total_k    = sum(m["k_selected"] for m in mets)
            total_m    = sum(m["m_missing"] for m in mets)

            micro_prec = (total_hits / total_k) if total_k else 0.0
            micro_rec  = (total_hits / total_m) if total_m else 0.0
            micro_f1   = (2*micro_prec*micro_rec)/(micro_prec+micro_rec) if (micro_prec+micro_rec)>0 else 0.0

            macro_prec = float(np.mean([m["precision"] for m in mets]))
            macro_rec  = float(np.mean([m["recall"]    for m in mets]))
            macro_f1   = float(np.mean([m["f1"]        for m in mets]))

            summary[model_label][src] = {
                "macro_mean": {
                    "precision": macro_prec,
                    "recall": macro_rec,
                    "f1": macro_f1,
                },
                "micro": {
                    "precision": micro_prec,
                    "recall": micro_rec,
                    "f1": micro_f1,
                    "hits": total_hits,
                    "selected": total_k,
                    "missing": total_m,
                    "n_edges": len(mets),
                },
                "n_edges": len(mets),
                "n_valid": len(mets),
                "n_skipped": 0,
            }

    return {"per_model_source_metrics": per_model_source, "summary": summary}



def make_results_for_edge(
    Em,
    S_steps_models,
    labels,
    Vpool,
    node_map,
    *,
    N_top=50,
    alpha=0.5,
    method="js_generalized",
    sources=("topN","consecutive","intersection"),
    intersection_range=None,                 # e.g. (1,5)
    rerank_sources=("topN","consecutive","intersection"),
):
    # IMPORTANT: do_rerank_plots=True to populate results['reranked_topN']
    return plot_topN_stability_over_K_for_models(
        Em,
        S_steps_models,
        Vpool,
        node_map,
        N_top=N_top,
        alpha=alpha,
        n_trials=1,
        method=method,
        labels=labels,
        seed=123,
        show_purity=False,
        common_nodes_source=list(sources),
        only_true_common=False,
        do_plots=False,
        max_common_nodes_to_plot=N_top,      # bars feed the pool (not strictly needed for reranked_topN)
        intersection_range=intersection_range,
        # re-rank settings:
        do_rerank_plots=True,
        rerank_sources=rerank_sources,
        rerank_topN=N_top,                   # how many to keep in the reranked list
        rerank_normalize="minmax",
        rerank_agg="mean",
        rerank_pool_from_bars=True,          # pool is small & consistent with bars
        # restrictive not needed here, can be left default
    )



import numpy as np

def _src_key_pretty_to_internal(source: str) -> str:
    s = source.strip().lower()
    return {"topn":"topn", "top-n":"topn", "top_n":"topn",
            "intersection":"intersection", "consecutive":"consecutive"}.get(s, s)

def greedy_baseline_guess_for_model(
    Em,
    results,
    *,
    model_label: str,
    S_steps_by_label: dict,   # e.g. {"Hyperwalk": S_steps_hyper, "Clique": S_steps_clique}
    Vpool,
    node_map,
    K_greedy: int = 1,
    trial_index: int = 0,
):
    """
    Greedy baseline:
      - Get preserved T from `results['missing_true_sets'][trial_index]`.
      - For m = |missing_true| rounds:
          score every candidate j with compute_hyperedge_scores([T ∪ {j}], S[K_greedy-1])
          pick argmax, add to T, continue.
      - Return the m picked nodes + precision/recall/F1.
    """
    # --- derive missing / preserved for the requested trial
    mt_sets = results.get("missing_true_sets", [])
    if not mt_sets:
        return {
            "status": "no_missing_true_sets",
            "guessed": [],
            "metrics": None,
            "missing_true_set": set(),
        }

    missing_true = set(mt_sets[trial_index])
    m = len(missing_true)
    if m <= 0:
        return {
            "status": "empty_missing_set",
            "guessed": [],
            "metrics": None,
            "missing_true_set": missing_true,
        }

    Em_set = set(Em)
    preserved = list(Em_set - missing_true)

    # --- inputs for this model
    if model_label not in S_steps_by_label:
        return {
            "status": f"missing_S_steps_for_model={model_label}",
            "guessed": [],
            "metrics": None,
            "missing_true_set": missing_true,
        }
    S_steps = S_steps_by_label[model_label]
    if not (1 <= K_greedy <= len(S_steps)):
        K_greedy = max(1, min(K_greedy, len(S_steps)))
    S_k = S_steps[K_greedy - 1]

    # --- candidate pool excludes preserved & already picked
    preserved_set = set(preserved)
    candidates_all = [j for j in Vpool if j not in preserved_set]
    guessed = []

    # --- greedy loop
    for _ in range(m):
        if not candidates_all:
            break
        edges = [preserved + guessed + [j] for j in candidates_all]

        scored = compute_hyperedge_scores(edges, S_k, node_map, methods=["js_generalized"])
        scores = np.asarray(scored["js_generalized"], dtype=float) if "js_generalized" in scored else np.zeros(len(edges))

        # tie-break by stable order of candidates_all
        best_idx = int(np.argmax(scores)) if scores.size else 0
        best_node = candidates_all[best_idx]

        guessed.append(best_node)
        # remove best_node from future candidates
        del candidates_all[best_idx]

    # --- metrics (k == m by design, unless pool exhausted early)
    k = len(guessed)
    hits = len(set(guessed) & missing_true)
    prec = hits / k if k else 0.0
    rec  = hits / m if m else 0.0
    f1   = (2 * prec * rec) / (prec + rec) if (prec + rec) > 0 else 0.0

    return {
        "status": "ok",
        "guessed": guessed,
        "metrics": {
            "m_missing": m,
            "k_selected": k,
            "hits": hits,
            "precision": prec,
            "recall": rec,   # == precision when k==m and k>0
            "f1": f1,
            "source": f"greedy@K={K_greedy}",
            "model": model_label,
        },
        "missing_true_set": missing_true,
    }


from typing import Dict, Tuple, Iterable, Optional, Sequence
import math
import numpy as np

def _intervals_1based(K_max: int,
                      candidate_starts: Sequence[int],
                      candidate_lengths: Sequence[int]) -> Sequence[Tuple[int,int]]:
    """
    Build inclusive 1-based intervals [Kmin, Kmax] clipped to [1, K_max].
    De-duplicate and keep Kmin<=Kmax.
    """
    ints = set()
    for s in candidate_starts:
        for L in candidate_lengths:
            a = max(1, int(s))
            b = min(K_max, int(s) + int(L) - 1)
            if a <= b:
                ints.add((a, b))
    return sorted(ints)

import csv
def grid_search_K_ranges_for_sources(
    *,
    Em_list,
    Vpool,
    node_map,
    models,                       # {"Hyperwalk": S_steps_hyper, "Clique": S_steps_clique}
    K_max,
    candidate_starts=(1,5,10,20,30,40,50,60,75,90),
    candidate_lengths=(5,10,15,20,30,40,50),
    sources=("topN","consecutive","intersection"),
    N_top=50,
    alpha=0.5,
    n_trials=1,
    method="js_generalized",
    seed=123,
    rerank_topN=None,
    rerank_pool_from_bars=True,
    do_greedy_baseline=True,
    K_greedy=1,
    K_rerank=None,
    show_greedy=True,            # <<< NEW: show/return greedy baseline
    verbose=True,
    write_log_path=None,
):
    import time, csv
    import numpy as np

    # --- helpers for consistent source keys ---
    def _src_key(s: str) -> str:
        s = str(s).lower()
        return "topn" if s in {"topn","top-n","top_n","top n"} else s

    def _pretty_src(s_internal: str) -> str:
        return "topN" if s_internal == "topn" else s_internal

    internal_sources = [_src_key(s) for s in sources]

    # --- best tracker: internal keys only ---
    best = {model: {src: None for src in internal_sources} for model in models.keys()}

    # --- optional CSV log ---
    log_writer = None
    f = None
    if write_log_path:
        f = open(write_log_path, "w", newline="")
        log_writer = csv.writer(f)
        log_writer.writerow([
            "ts","model","source","Kmin","Kmax",
            "micro_precision","micro_recall","micro_f1",
            "macro_precision","macro_recall","macro_f1",
            "hits","selected","missing","n_edges"
        ])

    # --- GREEDY BASELINE (once) ---
    greedy_metrics = None
    if do_greedy_baseline and show_greedy:
        greedy_report = evaluate_models_over_edges_precomputed(
            Em_list=Em_list,
            Vpool=Vpool,
            node_map=node_map,
            models=models,
            make_results_fn=lambda Em_single: {
                # minimal structure so the evaluator is happy; we won’t use it
                "missing_true_sets": [{u for u in Em_single}]  # placeholder
            },
            sources=(),                 # no rerank sources; greedy only
            do_greedy_baseline=True,
            K_greedy=K_greedy,
        )
        # collect per-model greedy micro metrics
        greedy_metrics = {}
        for model_label, per_source in greedy_report.get("summary", {}).items():
            # key looks like "greedy@K=1"
            gkey = next((k for k in per_source.keys() if str(k).startswith("greedy@K=")), None)
            greedy_metrics[model_label] = per_source.get(gkey, {}).get("micro", {})
        if verbose:
            print(f"[greedy] Baseline (greedy@K={K_greedy})")
            for m in models.keys():
                g = greedy_metrics.get(m, {})
                print(f"  {m}: F1={g.get('f1',0.0):.3f}  P={g.get('precision',0.0):.3f}  R={g.get('recall',0.0):.3f}  "
                      f"hits={g.get('hits',0)} / {g.get('missing',0)}")

    # --- grid over K windows ---
    for Kmin in candidate_starts:
        for L in candidate_lengths:
            Kmax_eff = min(K_max, Kmin + L - 1)
            if Kmin > Kmax_eff:
                continue

            # Build make_results_fn for this window
            def make_results_fn_for_range(Em_single):
                return plot_topN_stability_over_K_for_models(
                    Em_single,
                    S_steps_models=list(models.values()),
                    Vpool=Vpool,
                    node_map=node_map,
                    N_top=N_top,
                    alpha=alpha,
                    n_trials=n_trials,
                    method=method,
                    labels=list(models.keys()),
                    seed=seed,
                    show_purity=True,
                    common_nodes_source=("topN","consecutive","intersection"),
                    do_plots=True,
                    # SAME range for all sources during the search:
                    topN_range=(Kmin, Kmax_eff),
                    consecutive_range=(Kmin, Kmax_eff),
                    intersection_range=(Kmin, Kmax_eff),
                    # re-rank within this window from bar pools
                    do_rerank_plots=True,
                    rerank_sources=("topN","consecutive","intersection"),
                    rerank_topN=N_top if rerank_topN is None else rerank_topN,
                    rerank_pool_from_bars=rerank_pool_from_bars,
                    K_use_rerank_scores = K_rerank,
                    do_restrictive_plots=False,
                )

            report = evaluate_models_over_edges_precomputed(
                Em_list=Em_list,
                Vpool=Vpool,
                node_map=node_map,
                models=models,
                make_results_fn=make_results_fn_for_range,
                sources=("topN","consecutive","intersection"),
                do_greedy_baseline=False,   # already computed once
                K_greedy=K_greedy,
            )

            summary = report.get("summary", {})

            # update best per (model, source)
            for model_label, per_source in summary.items():
                for src_pretty, val in per_source.items():
                    if src_pretty not in {"topN","consecutive","intersection"}:
                        continue
                    if not val or "micro" not in val:
                        continue
                    new_metrics = val["micro"]

                    def _score(m):
                        return (float(m.get("f1", 0.0)), float(m.get("precision", 0.0)))

                    s_int = _src_key(src_pretty)
                    prev = best[model_label][s_int]
                    if (prev is None) or (_score(new_metrics) > _score(prev["metrics"])):
                        best[model_label][s_int] = {
                            "range": (Kmin, Kmax_eff),
                            "metrics": new_metrics,
                            "summary": val,
                        }

                    if log_writer:
                        macro = val.get("macro_mean", {})
                        mi = new_metrics
                        log_writer.writerow([
                            time.strftime("%Y-%m-%d %H:%M:%S"),
                            model_label, src_pretty, Kmin, Kmax_eff,
                            mi.get("precision",0.0), mi.get("recall",0.0), mi.get("f1",0.0),
                            macro.get("precision",0.0), macro.get("recall",0.0), macro.get("f1",0.0),
                            mi.get("hits",0), mi.get("selected",0), mi.get("missing",0), mi.get("n_edges",0),
                        ])

            # live progress (with greedy line)
            if verbose:
                print(f"[grid] Tested K∈[{Kmin},{Kmax_eff}]")
                for model_label in models.keys():
                    parts = []
                    for s_int in internal_sources:
                        entry = best[model_label][s_int]
                        if entry is None:
                            parts.append(f"{_pretty_src(s_int)}: –")
                        else:
                            kmn, kmx = entry["range"]
                            f1 = entry["metrics"].get("f1", 0.0)
                            parts.append(f"{_pretty_src(s_int)}: F1={f1:.3f} @ [{kmn},{kmx}]")
                    if show_greedy and greedy_metrics is not None:
                        g = greedy_metrics.get(model_label, {})
                        parts.append(f"greedy@K={K_greedy}: F1={g.get('f1',0.0):.3f}")
                    print(f"  {model_label} | " + " | ".join(parts))

    if f is not None:
        f.close()

    # prettyfied return
    best_pretty = {}
    for model_label, src_map in best.items():
        best_pretty[model_label] = {}
        for s_int, entry in src_map.items():
            best_pretty[model_label][_pretty_src(s_int)] = entry

    return {
        "best": best,                       # internal keys
        "best_pretty": best_pretty,         # pretty keys for display
        "greedy_baseline": greedy_metrics,  # <<< here it is
        "candidates": {"starts": list(candidate_starts), "lengths": list(candidate_lengths)},
    }

def _grid_worker_eval_one(args):
    """
    Process-safe worker for one (source, K_range) eval.
    Returns: (source_name, K_range, report_dict).
    """
    (source_name, K_range,
     Em_list, Vpool, node_map, models,
     N_top, alpha, n_trials, method, seed,
     rerank_topN, rerank_pool_from_bars,
     do_greedy_baseline, K_greedy) = args

    # local import to avoid pickling heavy modules at dispatch time
    from math import inf

    # We reconstruct the make_results_fn here to avoid pickling closures.
    def make_results_fn(Em_single):
        return plot_topN_stability_over_K_for_models(
            Em_single,
            S_steps_models=[models["Hyperwalk"], models["Clique"]],
            Vpool=Vpool,
            node_map=node_map,
            N_top=N_top,
            alpha=alpha,
            n_trials=n_trials,
            method=method,
            labels=["Hyperwalk", "Clique"],
            seed=seed,
            show_purity=False,
            common_nodes_source=["topN","consecutive","intersection"],
            do_plots=False,

            # apply tested range to exactly this source
            topN_range         = K_range if source_name.lower()=="topn"         else None,
            consecutive_range  = K_range if source_name.lower()=="consecutive"  else None,
            intersection_range = K_range if source_name.lower()=="intersection" else None,

            # precompute reranks from bar pools
            do_rerank_plots=True,
            rerank_sources=("topN","consecutive","intersection"),
            rerank_topN=(rerank_topN if rerank_topN is not None else N_top),
            rerank_pool_from_bars=rerank_pool_from_bars,

            # no Restrictive in grid search
            do_restrictive_plots=False,
            restrictive_sources=("topN","consecutive","intersection"),
            restrictive_K_range=None,
            restrictive_topN=None,
        )

    report = evaluate_models_over_edges_precomputed(
        Em_list=Em_list,
        Vpool=Vpool,
        node_map=node_map,
        models=models,
        make_results_fn=make_results_fn,
        sources=(source_name,),
        do_greedy_baseline=do_greedy_baseline,
        K_greedy=K_greedy,
    )
    return (source_name, K_range, report)



def plot_topN_scored_perK_panels(
    Em,
    S_steps_models,
    Vpool,
    node_map,
    *,
    labels=None,                 # e.g., ["Hyperwalk","Clique"]
    N_top: int = 10,
    alpha: float = 0.5,
    seed: int = 123,
    method: str = "js_generalized",
    K_group_size: int = 5,       # number of K's per panel
    do_plots: bool = True,
):
        
    import random
    import numpy as np

    try:
        import matplotlib.pyplot as plt
    except Exception:
        plt = None
        do_plots = False

    # --- normalize inputs / labels ---
    S_models = list(S_steps_models)
    if not S_models:
        raise ValueError("S_steps_models must contain at least one model.")
    if labels is None:
        labels = [f"Model-{i+1}" for i in range(len(S_models))]
    else:
        labels = list(labels)
        if len(labels) != len(S_models):
            raise ValueError("labels length must match S_steps_models length.")

    # K_max = min length across models
    K_max = min(len(S) for S in S_models)
    if K_max <= 0:
        raise ValueError("Each S_steps model must have K>=1.")
    K_values = list(range(1, K_max + 1))

    # --- preserved/missing split (single trial) ---
    rng = random.Random(seed)
    Em_list = list(Em)
    Em_set = set(Em_list)
    m = len(Em_list)
    if m < 2:
        raise ValueError("Em must contain at least 2 nodes.")
    num_preserve = max(1, min(m - 1, int(alpha * m)))
    preserved = rng.sample(Em_list, num_preserve)
    preserved_set = set(preserved)
    missing_true = [u for u in Em_list if u not in preserved_set]
    candidates = [j for j in Vpool if j not in preserved_set]
    if not candidates:
        raise ValueError("No candidates left after preservation.")

    # --- scoring helper (RAW score from S[K-1]) ---
    def topN_for_model_K(S_k, N):
        # build edges preserved + [cand]
        edges = [preserved + [j] for j in candidates]
        scored = compute_hyperedge_scores(edges, S_k, node_map, methods=[method])
        scores = np.asarray(scored[method], dtype=float)
        if scores.size == 0:
            return []
        order = np.argsort(-scores)[:min(N, len(candidates))]
        out = []
        for idx in order:
            node = candidates[idx]
            out.append({
                "node": node,
                "score": float(scores[idx]),
                "is_true": bool(node in Em_set),
            })
        return out

    # --- compute per model & per K ---
    topN_per_model = {lbl: {} for lbl in labels}
    for k in K_values:
        for S_steps, lbl in zip(S_models, labels):
            S_k = S_steps[k - 1]
            top_items = topN_for_model_K(S_k, N_top)
            topN_per_model[lbl][k] = top_items

    results = {
        "K_values": K_values,
        "topN_per_model": topN_per_model,
        "preserved": tuple(preserved),
        "missing_true": tuple(missing_true),
    }

    if not do_plots or plt is None:
        return results

    # --- plotting: panels of size (rows=K_group_size, cols=#models) ---
    n_models = len(labels)
    # chunk K's into groups of K_group_size
    def chunks(lst, size):
        for i in range(0, len(lst), size):
            yield lst[i:i+size]

    for K_chunk in chunks(K_values, K_group_size):
        n_rows = len(K_chunk)
        fig, axes = plt.subplots(
            n_rows, n_models,
            figsize=(max(8, 4 * n_models), max(2.0 * n_rows, 2 + 0.3 * N_top * n_rows)),
            squeeze=False
        )
        fig.suptitle(
            f"Top-{N_top} scored nodes per K (raw {method}) | preserved={len(preserved)} | missing={len(missing_true)}",
            fontsize=12
        )

        for r, K in enumerate(K_chunk):
            for c, lbl in enumerate(labels):
                ax = axes[r][c]
                items = topN_per_model[lbl].get(K, [])
                if not items:
                    ax.axis("off")
                    ax.set_title(f"{lbl} — K={K} (no data)")
                    continue

                nodes = [d["node"] for d in items][::-1]   # flip for horizontal bars (top at top)
                vals  = [d["score"] for d in items][::-1]
                flags = [d["is_true"] for d in items][::-1]

                # barh plot
                y = np.arange(len(nodes))
                colors = ["tab:orange" if t else "tab:blue" for t in flags]
                ax.barh(y, vals, color=colors)
                ax.set_yticks(y)
                ax.set_yticklabels([str(n) for n in nodes])
                ax.set_xlabel("raw score")
                ax.set_title(f"{lbl} — K={K}")
                ax.grid(axis="x", alpha=0.2)

        # legend once per figure
        from matplotlib.patches import Patch
        handles = [
            Patch(facecolor="tab:orange", label="True node (in Em)"),
            Patch(facecolor="tab:blue",   label="Other node"),
        ]
        fig.legend(handles=handles, loc="upper right")
        fig.tight_layout(rect=[0, 0, 0.98, 0.95])
        plt.show()

    return results



def best_K_combo_for_true_nodes(
    Em,
    S_steps,                   # list/seq of score matrices S_k for ONE model, k=1..K_max
    Vpool,
    node_map,
    *,
    method: str = "js_generalized",
    # define the ground truth split
    alpha: float = 0.5,        # if missing_true_set is None, use alpha to sample preserved/missing
    seed: int = 123,
    missing_true_set=None,     # optional set/list of the true missing nodes (no leakage across models)
    # what’s being optimized
    N_top: int = None,         # default = |missing_true_set|
    objective: str = "hits",   # {"hits","f1"} – “hits” maximizes count of true nodes in Top-N
    # which K to consider
    K_candidates=None,         # iterable of 1-based K to consider; default = all 1..K_max
    # normalization & aggregation across K
    normalize: str = "rank",   # {"rank","minmax"} per-K normalization
    agg: str = "mean",         # {"mean","median","max"}
    # search strategy
    search: str = "forward",   # {"exhaustive","forward","beam"}
    combo_sizes=(1,2,3,4),     # sizes of K-combos to try
    beam_width: int = 20,      # only for search="beam"
    max_exhaustive: int = 100000,  # safety cap on total combos
    # optional candidate restriction
    candidate_pool=None,       # iterable → restrict ranking to these nodes (e.g., Top-N union pool)
    # diagnostics
    return_log: bool = True,
):
    """
    Pick the combination(s) of K whose aggregated scores (across those K)
    maximize the number of TRUE nodes that appear in the Top-N list.

    Returns:
      {
        "best": {
          "Ks": tuple[int], "size": int,
          "topN": [node,...],
          "hits": int, "selected": int, "missing": int,
          "precision": float, "recall": float, "f1": float
        },
        "N_top": int,
        "missing_true_set": set(...),
        "log": [
          {"Ks": tuple, "size": int, "topN": [...],
           "hits": int, "selected": int, "missing": int,
           "precision": float, "recall": float, "f1": float},
          ...
        ]
      }
    """
    import numpy as np
    from itertools import combinations

    rng = np.random.default_rng(seed)

    # ---- basic setup & ground truth split ----
    Em_list = list(Em)
    Em_set  = set(Em_list)
    K_max   = len(S_steps)
    if K_max <= 0:
        raise ValueError("S_steps must have at least one step.")
    if K_candidates is None:
        K_candidates = list(range(1, K_max+1))
    else:
        K_candidates = [k for k in sorted(set(int(k) for k in K_candidates))
                        if 1 <= k <= K_max]

    # missing_true_set
    if missing_true_set is None:
        m = len(Em_list)
        n_pres = max(1, int(alpha*m))
        n_pres = min(n_pres, m-1)
        preserved = set(rng.choice(Em_list, size=n_pres, replace=False).tolist())
        missing_true = [u for u in Em_list if u not in preserved]
        missing_true_set = set(missing_true)
    else:
        missing_true_set = set(list(missing_true_set))
        if not missing_true_set <= Em_set:
            raise ValueError("missing_true_set includes nodes not in Em.")

    # candidates: everything not in preserved (i.e., Em \ missing_true are removed)
    candidates_all = [v for v in Vpool if v not in (Em_set - missing_true_set)]
    # optional restriction
    if candidate_pool is not None:
        allowed = set(candidate_pool)
        candidates_all = [c for c in candidates_all if c in allowed]

    if not candidates_all:
        return {
            "best": {
                "Ks": tuple(), "size": 0,
                "topN": [], "hits": 0, "selected": 0, "missing": len(missing_true_set),
                "precision": 0.0, "recall": 0.0, "f1": 0.0
            },
            "N_top": 0,
            "missing_true_set": set(missing_true_set),
            "log": []
        }

    # Top list size
    N = N_top if isinstance(N_top, int) and N_top > 0 else len(missing_true_set)
    N = max(1, min(N, len(candidates_all)))

    # ---- helper: score candidates at a single K ----
    def scores_at_K(K):
        """Return normalized score vector aligned with candidates_all order."""
        S_k = S_steps[K-1]
        edges = [list(Em_set - missing_true_set) + [j] for j in candidates_all]
        out = compute_hyperedge_scores(edges, S_k, node_map, methods=[method])
        vec = np.asarray(out[method], dtype=float)

        if normalize == "rank":
            order = np.argsort(-vec)
            rnk = np.empty_like(order)
            rnk[order] = np.arange(len(order)) + 1
            pct = 1.0 - (rnk - 1) / max(1, len(vec)-1)  # 1.0 = best
            return pct
        elif normalize == "minmax":
            vmin = float(np.min(vec)); vmax = float(np.max(vec))
            rngv = vmax - vmin
            return (vec - vmin) / (rngv + 1e-12) if rngv > 0 else np.zeros_like(vec)
        else:
            raise ValueError("normalize must be 'rank' or 'minmax'.")

    # cache per-K vectors
    perK = {K: scores_at_K(K) for K in K_candidates}

    # ---- aggregation across K in a combo ----
    def aggregate_combo(Ks):
        M = np.vstack([perK[K] for K in Ks])  # shape = (|Ks|, n_cand)
        if agg == "mean":
            v = M.mean(axis=0)
        elif agg == "median":
            v = np.median(M, axis=0)
        elif agg == "max":
            v = M.max(axis=0)
        else:
            raise ValueError("agg must be 'mean','median','max'")
        return v  # higher is better

    # ---- evaluate a combo ----
    def evaluate_combo(Ks):
        v = aggregate_combo(Ks)
        order = np.argsort(-v)
        top_idx = order[:N]
        top_nodes = [candidates_all[i] for i in top_idx]
        hits = sum(1 for x in top_nodes if x in missing_true_set)
        selected = N
        missing = len(missing_true_set)
        precision = hits / selected if selected else 0.0
        recall = hits / missing if missing else 0.0
        f1 = (2*precision*recall/(precision+recall)) if (precision+recall)>0 else 0.0
        score = hits if objective == "hits" else f1
        return score, hits, selected, missing, precision, recall, f1, top_nodes

    # ---- search space of combos ----
    log = []
    best = {
        "score": -1.0, "Ks": tuple(), "size": 0,
        "topN": [], "hits": 0, "selected": 0, "missing": len(missing_true_set),
        "precision": 0.0, "recall": 0.0, "f1": 0.0
    }

    def consider(Ks):
        sc, h, sel, miss, p, r, f, top_nodes = evaluate_combo(Ks)
        entry = {
            "Ks": tuple(Ks), "size": len(Ks),
            "topN": top_nodes,
            "hits": h, "selected": sel, "missing": miss,
            "precision": p, "recall": r, "f1": f,
        }
        log.append(entry)
        if sc > best["score"]:
            best.update({
                "score": sc, "Ks": tuple(Ks), "size": len(Ks),
                "topN": top_nodes, "hits": h, "selected": sel, "missing": miss,
                "precision": p, "recall": r, "f1": f
            })

    from itertools import combinations as _comb

    if search == "exhaustive":
        total = 0
        for s in combo_sizes:
            for Ks in _comb(K_candidates, s):
                consider(Ks)
                total += 1
                if total >= max_exhaustive:
                    break
            if total >= max_exhaustive:
                break

    elif search == "forward":
        # greedy forward selection per size; restarts at each target size
        for s in combo_sizes:
            chosen = []
            pool = list(K_candidates)
            for _ in range(s):
                best_local = None
                for K in pool:
                    trial = tuple(sorted(chosen + [K]))
                    sc, h, sel, miss, p, r, f, top_nodes = evaluate_combo(trial)
                    if (best_local is None) or (sc > best_local[0]):
                        best_local = (sc, trial, h, sel, miss, p, r, f, top_nodes)
                _, Ks, h, sel, miss, p, r, f, top_nodes = best_local
                consider(Ks)
                chosen = list(Ks)
                pool = [k for k in pool if k not in chosen]

    elif search == "beam":
        # beam over increasing sizes
        beams = [()]  # list of tuples
        for s in combo_sizes:
            candidates_beam = set()
            for base in beams:
                for K in K_candidates:
                    if K in base: continue
                    trial = tuple(sorted(base + (K,)))
                    candidates_beam.add(trial)
            # score all trials of this size
            scored = []
            for Ks in candidates_beam:
                sc, h, sel, miss, p, r, f, top_nodes = evaluate_combo(Ks)
                entry = {
                    "Ks": Ks, "size": len(Ks),
                    "topN": top_nodes,
                    "hits": h, "selected": sel, "missing": miss,
                    "precision": p, "recall": r, "f1": f,
                }
                log.append(entry)
                if sc > best["score"]:
                    best.update({
                        "score": sc, "Ks": Ks, "size": len(Ks),
                        "topN": top_nodes, "hits": h, "selected": sel, "missing": miss,
                        "precision": p, "recall": r, "f1": f
                    })
                scored.append((sc, Ks))
            scored.sort(key=lambda x: -x[0])
            beams = [Ks for (_, Ks) in scored[:beam_width]]
    else:
        raise ValueError("search must be 'exhaustive', 'forward', or 'beam'.")

    return {
        "best": {
            "Ks": best["Ks"],
            "size": best["size"],
            "topN": best["topN"],
            "hits": best["hits"],
            "selected": best["selected"],
            "missing": best["missing"],
            "precision": best["precision"],
            "recall": best["recall"],
            "f1": best["f1"],
        },
        "N_top": N,
        "missing_true_set": set(missing_true_set),
        "log": log if return_log else None,
    }


from typing import Dict, Any, Iterable, Sequence, Mapping, Optional, Tuple, List
import numpy as np
from tqdm import tqdm
import math
import random

def _safe_mean(xs: Sequence[float]) -> float:
    return float(np.mean(xs)) if len(xs) else float("nan")

def _bootstrap_ci_mean(vals: Sequence[float], n_boot: int = 2000, alpha: float = 0.05, seed: int = 1234) -> Tuple[float,float]:
    """Percentile bootstrap CI for the mean."""
    if not vals:
        return (float("nan"), float("nan"))
    rng = random.Random(seed)
    arr = list(vals)
    n = len(arr)
    boots = []
    for _ in range(n_boot):
        sample = [arr[rng.randrange(n)] for _ in range(n)]
        boots.append(float(np.mean(sample)))
    boots.sort()
    lo = boots[int((alpha/2)*n_boot)]
    hi = boots[int((1-alpha/2)*n_boot)-1]
    return lo, hi

def _f1(p: float, r: float) -> float:
    return (2*p*r/(p+r)) if (p+r) > 0 else 0.0
from typing import Any, Iterable, Sequence, Mapping, Dict, List, Tuple, Optional
import numpy as np
from collections import Counter

from typing import Dict, Any, Iterable, Sequence, Mapping, Optional, Tuple, List
import numpy as np
from tqdm import tqdm
import math
import random

def _safe_mean(xs: Sequence[float]) -> float:
    return float(np.mean(xs)) if len(xs) else float("nan")

def _bootstrap_ci_mean(vals: Sequence[float], n_boot: int = 2000, alpha: float = 0.05, seed: int = 1234) -> Tuple[float,float]:
    """Percentile bootstrap CI for the mean."""
    if not vals:
        return (float("nan"), float("nan"))
    rng = random.Random(seed)
    arr = list(vals)
    n = len(arr)
    boots = []
    for _ in range(n_boot):
        sample = [arr[rng.randrange(n)] for _ in range(n)]
        boots.append(float(np.mean(sample)))
    boots.sort()
    lo = boots[int((alpha/2)*n_boot)]
    hi = boots[int((1-alpha/2)*n_boot)-1]
    return lo, hi

def _f1(p: float, r: float) -> float:
    return (2*p*r/(p+r)) if (p+r) > 0 else 0.0

def summarize_best_K_combo_over_edges(
    Em_list: Iterable[Iterable[Any]],
    Vpool: Sequence[Any],
    node_map: Mapping[Any, int],
    *,
    S_steps_hyperwalk: Sequence[Any],
    S_steps_clique: Sequence[Any],
    method: str = "js_generalized",
    alpha: float = 0.5,
    seed: int = 42,
    K_candidates: Iterable[int] = range(1, 51),
    normalize: str = "rank",
    agg: str = "mean",
    search: str = "beam",          # {"exhaustive","forward","beam"}
    combo_sizes: Tuple[int, ...] = (1, 2, 3, 4),
    beam_width: int = 25,
    N_top_mode: str = "missing",   # {"missing", int}
    candidate_pool: Optional[Iterable[Any]] = None,
    verbose_edges: bool = True,

    # --- greedy baselines ---
    include_greedy_baseline: bool = True,
    K_greedy_hyperwalk: int = 1,
    K_greedy_clique: int = 1,
    greedy_trials: int = 1,
    greedy_passes: int = 5,
    greedy_pivot: str = "cycle",         # {"cycle","first"}
    greedy_early_stop: bool = True,
    greedy_patience: int = 1,
    greedy_dedupe_by: str = "set",
) -> Dict[str, Any]:
    """
    For each edge Em, find the best K-combo separately for Hyperwalk and Clique,
    then aggregate per-edge results and print macro/micro summaries with 95% CIs.
    Additionally, compute a GREEDY baseline (with fixed K_greedy_) for each model.
    Now also returns & prints the distribution of K's used in the best combos.
    """
    from collections import Counter
    from tqdm import tqdm

    # ---------------- helpers ----------------

    def _normalize_trials(trials):
        """Accept dict OR list/tuple[dict] OR empty, return list[dict]."""
        if trials is None:
            return []
        if isinstance(trials, dict):
            return [trials]
        if isinstance(trials, (list, tuple)):
            # ensure it's a list of dicts (ignore weird items defensively)
            return [t for t in trials if isinstance(t, dict)]
        return []

    def _pick_best_trial(trials):
        """
        Pick the best greedy trial: highest correct_count, then highest score.
        Accepts dict or list-of-dicts. Returns None if empty.
        """
        trials_norm = _normalize_trials(trials)
        if not trials_norm:
            return None
        return max(trials_norm, key=lambda t: (t.get("correct_count", 0),
                                            t.get("score", float("-inf"))))

    def _as_hits_prec_rec_f1(best_trial: Optional[Dict[str, Any]]) -> Tuple[int, int, int, float, float, float]:
        if best_trial is None:
            return 0, 0, 0, 0.0, 0.0, 0.0
        hits = int(best_trial.get("correct_count", 0))
        true_m = len(best_trial.get("target_missing", ()))
        selected = true_m
        prec = hits / selected if selected > 0 else 0.0
        rec = hits / true_m if true_m > 0 else 0.0
        return hits, selected, true_m, prec, rec, _f1(prec, rec)

    def _combo_size_hist(rows: List[Dict[str, Any]], key: str) -> Dict[int, int]:
        return dict(Counter(len(r[key]) for r in rows))

    # NEW: per-K usage histogram helper
    def _k_usage_hist(rows: List[Dict[str, Any]], key: str) -> Dict[int, int]:
        c = Counter()
        for r in rows:
            for k in r[key]:
                c[k] += 1
        # sort to keep output stable
        return dict(sorted(c.items(), key=lambda kv: kv[0]))

    # ------------- main per-edge loop -------------
    per_edge = []

    for em in tqdm(Em_list, desc="Best K-combo search (Hyperwalk & Clique) + Greedy baselines", unit="edge"):
        em = list(em)
        key = tuple(sorted(em))
        Em_sorted = tuple(sorted(em))
        rng = np.random.default_rng(seed)
        m = len(Em_sorted)
        n_pres = max(1, min(int(alpha*m), m-1))
        preserved = set(rng.choice(Em_sorted, size=n_pres, replace=False).tolist())
        missing_true = set(x for x in Em_sorted if x not in preserved)
        # ---------- model-specific best K-combo ----------
        res_h = best_K_combo_for_true_nodes(
            em, S_steps_hyperwalk, Vpool, node_map,
            method=method, alpha=alpha, seed=seed,
            K_candidates=K_candidates, normalize=normalize, agg=agg,
            search=search, beam_width=beam_width, combo_sizes=combo_sizes,
            N_top=N_top_mode, candidate_pool=candidate_pool, missing_true_set=missing_true,
        )
        res_c = best_K_combo_for_true_nodes(
            em, S_steps_clique, Vpool, node_map,
            method=method, alpha=alpha, seed=seed,
            K_candidates=K_candidates, normalize=normalize, agg=agg,
            search=search, beam_width=beam_width, combo_sizes=combo_sizes,
            N_top=N_top_mode, candidate_pool=candidate_pool, missing_true_set=missing_true,
        )

        # ---------- greedy baselines ----------
        if include_greedy_baseline:
            trials_h, _ = guess_neighbors_K_greedy(
                Em=em, S_steps=S_steps_hyperwalk, Vpool=Vpool, node_map=node_map,
                K=K_greedy_hyperwalk, alpha=alpha, seed=seed,
                n_passes=greedy_passes, pivot_strategy=greedy_pivot,
                early_stop=greedy_early_stop, patience=greedy_patience,
                report_trace=False, dedupe_by=greedy_dedupe_by, missing_true_set=missing_true,
            )
            best_h = _pick_best_trial(trials_h)
            H_g_hits, H_g_sel, H_g_true, H_g_prec, H_g_rec, H_g_f1 = _as_hits_prec_rec_f1(best_h)
            H_g_guess = list(best_h["guessed"]) if best_h else []

            trials_c, _ = guess_neighbors_K_greedy(
                Em=em, S_steps=S_steps_clique, Vpool=Vpool, node_map=node_map,
                K=K_greedy_clique, alpha=alpha, seed=seed,
                n_passes=greedy_passes, pivot_strategy=greedy_pivot,
                early_stop=greedy_early_stop, patience=greedy_patience,
                report_trace=False, dedupe_by=greedy_dedupe_by, missing_true_set=missing_true,
            )
            best_c = _pick_best_trial(trials_c)
            C_g_hits, C_g_sel, C_g_true, C_g_prec, C_g_rec, C_g_f1 = _as_hits_prec_rec_f1(best_c)
            C_g_guess = list(best_c["guessed"]) if best_c else []
        else:
            H_g_hits = H_g_sel = H_g_true = 0
            H_g_prec = H_g_rec = H_g_f1 = 0.0
            H_g_guess = []
            C_g_hits = C_g_sel = C_g_true = 0
            C_g_prec = C_g_rec = C_g_f1 = 0.0
            C_g_guess = []

        # ---------- per-edge row ----------
        row = {
            "edge": key,
            "m_true": len(res_h["missing_true_set"]),

            "H_Ks": tuple(res_h["best"]["Ks"]),
            "H_hits": int(res_h["best"]["hits"]),
            "H_prec": float(res_h["best"]["precision"]),
            "H_rec":  float(res_h["best"]["recall"]),
            "H_f1":   float(res_h["best"]["f1"]),
            "H_topN": list(res_h["best"]["topN"]),
            "H_N":    int(res_h["N_top"]),

            "C_Ks": tuple(res_c["best"]["Ks"]),
            "C_hits": int(res_c["best"]["hits"]),
            "C_prec": float(res_c["best"]["precision"]),
            "C_rec":  float(res_c["best"]["recall"]),
            "C_f1":   float(res_c["best"]["f1"]),
            "C_topN": list(res_c["best"]["topN"]),
            "C_N":    int(res_c["N_top"]),

            "H_greedy_K": int(K_greedy_hyperwalk),
            "H_greedy_hits": int(H_g_hits),
            "H_greedy_prec": float(H_g_prec),
            "H_greedy_rec":  float(H_g_rec),
            "H_greedy_f1":   float(H_g_f1),
            "H_greedy_guess": H_g_guess,

            "C_greedy_K": int(K_greedy_clique),
            "C_greedy_hits": int(C_g_hits),
            "C_greedy_prec": float(C_g_prec),
            "C_greedy_rec":  float(C_g_rec),
            "C_greedy_f1":   float(C_g_f1),
            "C_greedy_guess": C_g_guess,

            "H_log": res_h.get("log", []),
            "C_log": res_c.get("log", []),
        }
        per_edge.append(row)

        if verbose_edges:
            print(f"\nEdge {key} (|missing|={row['m_true']})")
            print(f"  Hyperwalk  Ks={row['H_Ks']} | hits={row['H_hits']} | P={row['H_prec']:.3f} R={row['H_rec']:.3f} F1={row['H_f1']:.3f}")
            print(f"  Clique     Ks={row['C_Ks']} | hits={row['C_hits']} | P={row['C_prec']:.3f} R={row['C_rec']:.3f} F1={row['C_f1']:.3f}")
            if include_greedy_baseline:
                print(f"  H-Greedy   K={row['H_greedy_K']} | hits={row['H_greedy_hits']} | P={row['H_greedy_prec']:.3f} R={row['H_greedy_rec']:.3f} F1={row['H_greedy_f1']:.3f}")
                print(f"  C-Greedy   K={row['C_greedy_K']} | hits={row['C_greedy_hits']} | P={row['C_greedy_prec']:.3f} R={row['C_greedy_rec']:.3f} F1={row['C_greedy_f1']:.3f}")

    # ---------------- aggregate (combo search) ----------------
    H_prec_macro = _safe_mean([r["H_prec"] for r in per_edge])
    H_rec_macro  = _safe_mean([r["H_rec"]  for r in per_edge])
    H_f1_macro   = _safe_mean([r["H_f1"]   for r in per_edge])

    C_prec_macro = _safe_mean([r["C_prec"] for r in per_edge])
    C_rec_macro  = _safe_mean([r["C_rec"]  for r in per_edge])
    C_f1_macro   = _safe_mean([r["C_f1"]   for r in per_edge])

    H_prec_macro_ci = _bootstrap_ci_mean([r["H_prec"] for r in per_edge])
    H_rec_macro_ci  = _bootstrap_ci_mean([r["H_rec"]  for r in per_edge])
    H_f1_macro_ci   = _bootstrap_ci_mean([r["H_f1"]   for r in per_edge])

    C_prec_macro_ci = _bootstrap_ci_mean([r["C_prec"] for r in per_edge])
    C_rec_macro_ci  = _bootstrap_ci_mean([r["C_rec"]  for r in per_edge])
    C_f1_macro_ci   = _bootstrap_ci_mean([r["C_f1"]   for r in per_edge])

    H_hits_sum = int(sum(r["H_hits"] for r in per_edge))
    H_sel_sum  = int(sum(r["H_N"]    for r in per_edge))
    H_true_sum = int(sum(r["m_true"] for r in per_edge))
    H_prec_micro = H_hits_sum / H_sel_sum if H_sel_sum > 0 else 0.0
    H_rec_micro  = H_hits_sum / H_true_sum if H_true_sum > 0 else 0.0
    H_f1_micro   = _f1(H_prec_micro, H_rec_micro)

    C_hits_sum = int(sum(r["C_hits"] for r in per_edge))
    C_sel_sum  = int(sum(r["C_N"]    for r in per_edge))
    C_true_sum = int(sum(r["m_true"] for r in per_edge))
    C_prec_micro = C_hits_sum / C_sel_sum if C_sel_sum > 0 else 0.0
    C_rec_micro  = C_hits_sum / C_true_sum if C_true_sum > 0 else 0.0
    C_f1_micro   = _f1(C_prec_micro, C_rec_micro)

    # ---------------- aggregate (greedy baseline) ----------------
    if include_greedy_baseline:
        HG_prec_macro = _safe_mean([r["H_greedy_prec"] for r in per_edge])
        HG_rec_macro  = _safe_mean([r["H_greedy_rec"]  for r in per_edge])
        HG_f1_macro   = _safe_mean([r["H_greedy_f1"]   for r in per_edge])

        CG_prec_macro = _safe_mean([r["C_greedy_prec"] for r in per_edge])
        CG_rec_macro  = _safe_mean([r["C_greedy_rec"]  for r in per_edge])
        CG_f1_macro   = _safe_mean([r["C_greedy_f1"]   for r in per_edge])

        HG_prec_macro_ci = _bootstrap_ci_mean([r["H_greedy_prec"] for r in per_edge])
        HG_rec_macro_ci  = _bootstrap_ci_mean([r["H_greedy_rec"]  for r in per_edge])
        HG_f1_macro_ci   = _bootstrap_ci_mean([r["H_greedy_f1"]   for r in per_edge])

        CG_prec_macro_ci = _bootstrap_ci_mean([r["C_greedy_prec"] for r in per_edge])
        CG_rec_macro_ci  = _bootstrap_ci_mean([r["C_greedy_rec"]  for r in per_edge])
        CG_f1_macro_ci   = _bootstrap_ci_mean([r["C_greedy_f1"]   for r in per_edge])

        HG_hits_sum = int(sum(r["H_greedy_hits"] for r in per_edge))
        HG_sel_sum  = int(sum(r["m_true"]        for r in per_edge))
        HG_true_sum = int(sum(r["m_true"]        for r in per_edge))
        HG_prec_micro = HG_hits_sum / HG_sel_sum if HG_sel_sum > 0 else 0.0
        HG_rec_micro  = HG_hits_sum / HG_true_sum if HG_true_sum > 0 else 0.0
        HG_f1_micro   = _f1(HG_prec_micro, HG_rec_micro)

        CG_hits_sum = int(sum(r["C_greedy_hits"] for r in per_edge))
        CG_sel_sum  = int(sum(r["m_true"]        for r in per_edge))
        CG_true_sum = int(sum(r["m_true"]        for r in per_edge))
        CG_prec_micro = CG_hits_sum / CG_sel_sum if CG_sel_sum > 0 else 0.0
        CG_rec_micro  = CG_hits_sum / CG_true_sum if CG_true_sum > 0 else 0.0
        CG_f1_micro   = _f1(CG_prec_micro, CG_rec_micro)

    # ---------------- NEW: histograms ----------------
    H_combo_sizes = _combo_size_hist(per_edge, "H_Ks")
    C_combo_sizes = _combo_size_hist(per_edge, "C_Ks")
    H_K_hist = _k_usage_hist(per_edge, "H_Ks")
    C_K_hist = _k_usage_hist(per_edge, "C_Ks")

    # ---------------- print compact summary ----------------
    n_edges = len(per_edge)
    print("\n================ SUMMARY: Best K-combo (no leakage) + Greedy ================")
    print(f"Edges evaluated: {n_edges}")

    print("\n--- Hyperwalk (Best K-combo) ---")
    print(f"Macro  P={H_prec_macro:.3f} [{H_prec_macro_ci[0]:.3f}, {H_prec_macro_ci[1]:.3f}]  "
          f"R={H_rec_macro:.3f} [{H_rec_macro_ci[0]:.3f}, {H_rec_macro_ci[1]:.3f}]  "
          f"F1={H_f1_macro:.3f} [{H_f1_macro_ci[0]:.3f}, {H_f1_macro_ci[1]:.3f}]")
    print(f"Micro  P={H_prec_micro:.3f}  R={H_rec_micro:.3f}  F1={H_f1_micro:.3f}  "
          f"|hits|={H_hits_sum}  |selected|={H_sel_sum}  |true|={H_true_sum}")

    print("\n--- Clique (Best K-combo) ---")
    print(f"Macro  P={C_prec_macro:.3f} [{C_prec_macro_ci[0]:.3f}, {C_prec_macro_ci[1]:.3f}]  "
          f"R={C_rec_macro:.3f} [{C_rec_macro_ci[0]:.3f}, {C_rec_macro_ci[1]:.3f}]  "
          f"F1={C_f1_macro:.3f} [{C_f1_macro_ci[0]:.3f}, {C_f1_macro_ci[1]:.3f}]")
    print(f"Micro  P={C_prec_micro:.3f}  R={C_rec_micro:.3f}  F1={C_f1_micro:.3f}  "
          f"|hits|={C_hits_sum}  |selected|={C_sel_sum}  |true|={C_true_sum}")

    if include_greedy_baseline:
        print(f"\n--- Hyperwalk (Greedy, K_greedy={K_greedy_hyperwalk}) ---")
        print(f"Macro  P={HG_prec_macro:.3f} [{HG_prec_macro_ci[0]:.3f}, {HG_prec_macro_ci[1]:.3f}]  "
              f"R={HG_rec_macro:.3f} [{HG_rec_macro_ci[0]:.3f}, {HG_rec_macro_ci[1]:.3f}]  "
              f"F1={HG_f1_macro:.3f} [{HG_f1_macro_ci[0]:.3f}, {HG_f1_macro_ci[1]:.3f}]")
        print(f"Micro  P={HG_prec_micro:.3f}  R={HG_rec_micro:.3f}  F1={HG_f1_micro:.3f}  "
              f"|hits|={HG_hits_sum}  |selected|={HG_sel_sum}  |true|={HG_true_sum}")

        print(f"\n--- Clique (Greedy, K_greedy={K_greedy_clique}) ---")
        print(f"Macro  P={CG_prec_macro:.3f} [{CG_prec_macro_ci[0]:.3f}, {CG_prec_macro_ci[1]:.3f}]  "
              f"R={CG_rec_macro:.3f} [{CG_rec_macro_ci[0]:.3f}, {CG_rec_macro_ci[1]:.3f}]  "
              f"F1={CG_f1_macro:.3f} [{CG_f1_macro_ci[0]:.3f}, {CG_f1_macro_ci[1]:.3f}]")
        print(f"Micro  P={CG_prec_micro:.3f}  R={CG_rec_micro:.3f}  F1={CG_f1_micro:.3f}  "
              f"|hits|={CG_hits_sum}  |selected|={CG_sel_sum}  |true|={CG_true_sum}")

    print("\nWinning combo-size distribution:")
    print("  Hyperwalk:", H_combo_sizes)
    print("  Clique   :", C_combo_sizes)

    # NEW: print per-K usage
    def _format_k_hist(h):
        return ", ".join([f"K={k}:{v}" for k, v in h.items()]) if h else "(none)"
    print("\nPer-K usage (count of edges whose best combo includes K):")
    print("  Hyperwalk:", _format_k_hist(H_K_hist))
    print("  Clique   :", _format_k_hist(C_K_hist))

    out = {
        "per_edge": per_edge,
        "summary": {
            "n_edges": n_edges,
            "Hyperwalk": {
                "macro": {"precision": H_prec_macro, "recall": H_rec_macro, "f1": H_f1_macro,
                          "precision_ci": H_prec_macro_ci, "recall_ci": H_rec_macro_ci, "f1_ci": H_f1_macro_ci},
                "micro": {"precision": H_prec_micro, "recall": H_rec_micro, "f1": H_f1_micro,
                          "hits": H_hits_sum, "selected": H_sel_sum, "true": H_true_sum},
                "winning_combo_sizes": H_combo_sizes,
                "best_K_hist": H_K_hist,     # NEW
            },
            "Clique": {
                "macro": {"precision": C_prec_macro, "recall": C_rec_macro, "f1": C_f1_macro,
                          "precision_ci": C_prec_macro_ci, "recall_ci": C_rec_macro_ci, "f1_ci": C_f1_macro_ci},
                "micro": {"precision": C_prec_micro, "recall": C_rec_micro, "f1": C_f1_micro,
                          "hits": C_hits_sum, "selected": C_sel_sum, "true": C_true_sum},
                "winning_combo_sizes": C_combo_sizes,
                "best_K_hist": C_K_hist,     # NEW
            },
        },
    }

    if include_greedy_baseline:
        out["summary"]["Hyperwalk_Greedy"] = {
            "K_greedy": K_greedy_hyperwalk,
            "macro": {"precision": HG_prec_macro, "recall": HG_rec_macro, "f1": HG_f1_macro,
                      "precision_ci": HG_prec_macro_ci, "recall_ci": HG_rec_macro_ci, "f1_ci": HG_f1_macro_ci},
            "micro": {"precision": HG_prec_micro, "recall": HG_rec_micro, "f1": HG_f1_micro,
                      "hits": HG_hits_sum, "selected": HG_sel_sum, "true": HG_true_sum},
        }
        out["summary"]["Clique_Greedy"] = {
            "K_greedy": K_greedy_clique,
            "macro": {"precision": CG_prec_macro, "recall": CG_rec_macro, "f1": CG_f1_macro,
                      "precision_ci": CG_prec_macro_ci, "recall_ci": CG_rec_macro_ci, "f1_ci": CG_f1_macro_ci},
            "micro": {"precision": CG_prec_micro, "recall": CG_rec_micro, "f1": CG_f1_micro,
                      "hits": CG_hits_sum, "selected": CG_sel_sum, "true": CG_true_sum},
        }

    return out

from typing import Any, Iterable, Sequence, Mapping, Dict, List, Tuple, Optional

def _rank_normalize(x: np.ndarray) -> np.ndarray:
    """Map scores to ranks in [0,1]; higher is better."""
    if x.size == 0:
        return x
    order = np.argsort(-x)                    # high score -> small rank index
    ranks = np.empty_like(order, dtype=float)
    ranks[order] = np.arange(1, len(x) + 1, dtype=float)
    # convert to [0,1] with 1 = best
    return 1.0 - (ranks - 1) / max(1, len(x) - 1)

def _minmax_normalize(x: np.ndarray) -> np.ndarray:
    if x.size == 0:
        return x
    lo, hi = float(np.min(x)), float(np.max(x))
    rng = hi - lo
    return (x - lo) / (rng + 1e-12) if rng > 0 else np.zeros_like(x)

def _zscore_normalize(x: np.ndarray) -> np.ndarray:
    if x.size == 0:
        return x
    mu, sd = float(np.mean(x)), float(np.std(x))
    return (x - mu) / (sd + 1e-12) if sd > 0 else np.zeros_like(x)

def _spearman_rho(a: np.ndarray, b: np.ndarray) -> float:
    """Spearman correlation via ranks; returns in [-1,1]."""
    ra = _rank_normalize(a)  # already in [0,1] monotone with rank
    rb = _rank_normalize(b)
    # fall back to Pearson on rank-normalized vectors
    if ra.size == 0:
        return 0.0
    ra_c = ra - np.mean(ra); rb_c = rb - np.mean(rb)
    num = float(np.dot(ra_c, rb_c))
    den = float(np.linalg.norm(ra_c) * np.linalg.norm(rb_c))
    return (num / den) if den > 0 else 0.0

def _compute_candidate_scores_per_K(
    Em: Iterable[Any],
    S_steps: Sequence[Any],
    Vpool: Sequence[Any],
    node_map: Mapping[Any, int],
    method: str,
    *,
    alpha: float = 0.5,
    seed: int = 42,
    missing_true_set: Optional[Iterable[Any]] = None,
) -> Tuple[List[Any], List[int], List[np.ndarray], List[np.ndarray]]:
    """
    Returns:
      candidates: list of candidate nodes
      K_vals:     list of K (1-based)
      raw_scores_per_K: list of arrays, len = K_max, each shape=(n_candidates,)
      norm_scores_per_K: rank-normalized arrays in [0,1]
    """
    import random
    rng = random.Random(seed)

    Em_list = list(Em)
    m = len(Em_list)
    assert m >= 2, "Em must have >=2 nodes"

    if missing_true_set is None:
        num_preserve = max(1, int(alpha * m))
        num_preserve = min(num_preserve, m - 1)
        preserved = rng.sample(Em_list, num_preserve)
        preserved_set = set(preserved)
    else:
        missing_true_set = set(missing_true_set)
        preserved_set = set(Em_list) - set(missing_true_set)
        preserved = list(preserved_set)

    candidates = [j for j in Vpool if j not in preserved_set]
    K_max = len(S_steps)
    K_vals = list(range(1, K_max + 1))

    raw_scores_per_K = []
    norm_scores_per_K = []

    # Build edges for all candidates once (preserved + j)
    edges_by_cand = [preserved + [j] for j in candidates]

    # compute scores for each K
    for k_idx in range(K_max):
        S_k = S_steps[k_idx]
        scored = compute_hyperedge_scores(edges_by_cand, S_k, node_map, methods=[method])
        vec = np.asarray(scored[method], dtype=float)

        # Rank normalization is robust across K
        rn = _rank_normalize(vec)

        raw_scores_per_K.append(vec)
        norm_scores_per_K.append(rn)

    return candidates, K_vals, raw_scores_per_K, norm_scores_per_K

def unsupervised_select_Ks_and_consensus_topN(
    Em: Iterable[Any],
    S_steps: Sequence[Any],
    Vpool: Sequence[Any],
    node_map: Mapping[Any, int],
    *,
    method: str = "js_generalized",
    alpha: float = 0.5,
    seed: int = 42,
    missing_true_set: Optional[Iterable[Any]] = None,   # keep None for unsupervised selection (no labels used)
    K_candidates: Iterable[int] = None,                # subset of K to consider (1-based); None => all
    normalize: str = "rank",                           # {"rank","minmax","zscore"}
    select_budget: int = 5,                            # how many K's to keep
    beta_diversity: float = 0.5,                       # weight on diversity (encourage uncorrelated K's)
    gamma_longwalk: float = 0.2,                       # prior toward longer K
    N_top: Optional[int] = None,                       # size of Top-N to return; None => |missing| (unsupervised uses |Em|-|preserved|)
) -> Dict[str, Any]:
    """
    Unsupervised K selection + weighted consensus (single model, no leakage).
    Objective over a chosen set A of K's:
        J(A) = sum_{K in A} stability(K) + beta * sum_{i<j in A} (1 - rho_ij) + gamma * sum_{K in A} prior(K)
    where:
        stability(K) = mean Spearman rho between K and other K' in the candidate pool
        rho_ij       = Spearman between score vectors at K_i and K_j
        prior(K)     = K / K_max  (favor longer walks if gamma>0)
    Weights for aggregation are proportional to stability(K) * prior(K), clipped to >= 0.

    Returns:
      {
        "selected_Ks": [K,...],
        "weights": {K: w, ...},                  # sum to 1 over selected Ks
        "consensus_scores": {node: score, ...},
        "topN": [node,...],
        "diagnostics": { "rho": <KxK>, "stability": <K>, "prior": <K>, "objective": float }
      }
    """
    # 1) per-K candidate scores (no labels used in any selection)
    candidates, K_vals_all, raw_scores, rank_scores = _compute_candidate_scores_per_K(
        Em, S_steps, Vpool, node_map, method, alpha=alpha, seed=seed, missing_true_set=missing_true_set
    )
    nK = len(K_vals_all)
    if nK == 0 or len(candidates) == 0:
        return {"selected_Ks": [], "weights": {}, "consensus_scores": {}, "topN": [], "diagnostics": {}}

    # restrict to user K_candidates if provided
    if K_candidates is not None:
        K_set = {int(k) for k in K_candidates}
        idx_keep = [i for i, K in enumerate(K_vals_all) if K in K_set]
        if not idx_keep:  # fallback to all
            idx_keep = list(range(nK))
    else:
        idx_keep = list(range(nK))

    K_vals = [K_vals_all[i] for i in idx_keep]
    score_mat = [rank_scores[i] for i in idx_keep]  # use rank-normalized vectors for correlation

    # (optional) replace normalization mode if requested
    if normalize in {"minmax", "zscore"}:
        normed = []
        for i, K in enumerate(K_vals):
            vec = raw_scores[idx_keep[i]]
            if normalize == "minmax":
                normed.append(_minmax_normalize(vec))
            else:
                normed.append(_zscore_normalize(vec))
        score_mat = normed

    K_max = max(K_vals)

    # 2) Spearman correlation matrix between K's (on normalized vectors)
    m = len(K_vals)
    rho = np.eye(m, dtype=float)
    for i in range(m):
        for j in range(i + 1, m):
            r = _spearman_rho(score_mat[i], score_mat[j])
            rho[i, j] = rho[j, i] = r

    # 3) Stability per K = mean rho to the others (excluding self)
    if m == 1:
        stability = np.array([1.0], dtype=float)
    else:
        stability = (np.sum(rho, axis=1) - 1.0) / (m - 1)

    # 4) Long-walk prior (scaled 0..1 with 1 at longest K)
    prior = np.array([K / float(K_max) for K in K_vals], dtype=float)

    # 5) Greedy selection of K’s (budget = select_budget)
    #    Objective gain of adding j to current set A:
    #      ΔJ = stability[j] + gamma*prior[j] + beta * sum_{i in A} (1 - rho[i,j])
    A_idx = []  # indices into K_vals
    taken = set()
    budget = min(select_budget, m)

    for _ in range(budget):
        best_gain, best_j = -1e18, None
        for j in range(m):
            if j in taken:
                continue
            gain = float(stability[j] + gamma_longwalk * prior[j])
            if A_idx:
                gain += sum((1.0 - rho[i, j]) for i in A_idx) * beta_diversity
            if gain > best_gain:
                best_gain, best_j = gain, j
        if best_j is None:
            break
        A_idx.append(best_j)
        taken.add(best_j)

    selected_Ks = [K_vals[i] for i in A_idx]

    # 6) Nonnegative weights from stability × prior, normalized
    w_raw = np.array([max(0.0, stability[i] * max(0.0, prior[i])) for i in A_idx], dtype=float)
    if np.allclose(w_raw.sum(), 0.0):
        # fallback: uniform weights
        w = np.ones(len(A_idx), dtype=float) / max(1, len(A_idx))
    else:
        w = w_raw / float(np.sum(w_raw))

    weights = {selected_Ks[t]: float(w[t]) for t in range(len(selected_Ks))}

    # 7) Consensus score per candidate
    #    consensus[j] = sum_{t} w_t * score_mat[idx_of_selectedK_t][j]
    if not selected_Ks:
        return {"selected_Ks": [], "weights": {}, "consensus_scores": {}, "topN": [], "diagnostics": {}}

    consensus = np.zeros(len(candidates), dtype=float)
    for wt, i in zip(w, A_idx):
        consensus += wt * score_mat[i]

    consensus_map = dict(zip(candidates, map(float, consensus)))

    # 8) Choose Top-N (unsupervised): default to |missing| inferred from alpha
    if N_top is None:
        # |missing| = |Em| - |preserved|
        Em_list = list(Em)
        m = len(Em_list)
        num_preserve = max(1, int(alpha * m))
        num_preserve = min(num_preserve, m - 1)
        N_top = m - num_preserve

    order = np.argsort(-consensus)
    topN_nodes = [candidates[i] for i in order[:max(0, N_top)]]

    # 9) Diagnostics and return
    objective = sum(stability[i] + gamma_longwalk * prior[i] for i in A_idx)
    if len(A_idx) >= 2:
        objective += beta_diversity * sum((1.0 - rho[i, j]) for u, i in enumerate(A_idx) for j in A_idx[u+1:])

    return {
        "selected_Ks": selected_Ks,
        "weights": weights,
        "consensus_scores": consensus_map,
        "topN": topN_nodes,
        "diagnostics": {
            "K_vals": K_vals,
            "rho": rho,                       # m x m Spearman matrix
            "stability": stability,           # length m
            "prior": prior,                   # length m
            "objective": float(objective),
            "normalize": normalize,
            "beta_diversity": float(beta_diversity),
            "gamma_longwalk": float(gamma_longwalk),
        }
    }




from pprint import pprint

def print_model_summary(name, summary):
    print(f"\n=== {name} — GLOBAL BEST COMBO ===")
    gb = summary["global_best"]
    print(f"  Ks={gb['Ks']} (size={gb['size']})")
    mic = gb["metrics"]["micro"]
    mac = gb["metrics"]["macro"]
    print(f"  micro: hits={mic['hits']} / missing={mic['missing']}, "
          f"P={mic['precision']:.3f}, R={mic['recall']:.3f}, F1={mic['f1']:.3f}")
    print(f"  macro: F1_mean={mac['f1_mean']:.3f}")
    print(f"  example Top-N under global best (first edge): {gb['topN_example'][:10]}")

    print(f"\n--- {name} — AGG SUMMARY OVER PER-EDGE BESTS ---")
    s = summary["summary"]
    print(f"  n_edges={s['n_edges']}")
    print(f"  micro: hits={s['micro']['hits']} / missing={s['micro']['missing']}, "
          f"P={s['micro']['precision']:.3f}, R={s['micro']['recall']:.3f}, F1={s['micro']['f1']:.3f}")
    print(f"  macro: F1_mean={s['macro']['f1_mean']:.3f}")
    print("  best combo size histogram:", s["best_size_hist"])
    print("  best K histogram (how often each K won per edge):")
    pprint(s["best_K_hist"])



import numpy as np
import random

def bootstrap_ci_over_edges(summary, metric="micro_f1", B=1000, seed=123):
    # Collect per-edge F1 (or precision/recall) from the *per-edge best* combos
    rng = random.Random(seed)
    vals = []
    for edge_key, res in summary["per_edge"].items():
        b = res["best"]  # best_K_combo_for_true_nodes() output for that edge
        if metric == "micro_f1":
            vals.append(float(b.get("f1", 0.0)))
        elif metric == "micro_precision":
            # recompute from hits/selected to be safe
            h, sel = int(b["hits"]), int(b["selected"])
            vals.append(h / max(1, sel))
        elif metric == "micro_recall":
            h, miss = int(b["hits"]), int(b["missing"])
            vals.append(h / max(1, miss))
        else:
            raise ValueError("metric must be one of {'micro_f1','micro_precision','micro_recall'}")

    if not vals:
        return (np.nan, np.nan, np.nan)

    vals = np.array(vals, dtype=float)
    means = []
    n = len(vals)
    for _ in range(B):
        idx = [rng.randrange(n) for _ in range(n)]
        means.append(float(np.mean(vals[idx])))
    lo, hi = np.percentile(means, [2.5, 97.5])
    return float(np.mean(vals)), float(lo), float(hi)





from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
import numpy as np
import os
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from tqdm.auto import tqdm
import numpy as np
import os

def _edge_key_tuple(em):
    return tuple(sorted(em))

def _worker_best_combo(em, kwargs):
    """
    Wrapper to call your per-edge optimizer inside processes.
    kwargs must contain:
      - func_name: "fast" -> best_K_combo_for_true_nodes_fast, else best_K_combo_for_true_nodes
      - all other keyword args expected by that function (S_steps, Vpool, node_map, ...)
    """
    func_name = kwargs.pop("func_name", "fast")
    if func_name == "fast":
        res = best_K_combo_for_true_nodes_fast(em, **kwargs)
    else:
        res = best_K_combo_for_true_nodes(em, **kwargs)
    b = res.get("best", {})
    if "size" not in b:
        b["size"] = len(b.get("Ks", []))
    res["best"] = b
    return _edge_key_tuple(em), res

def summarize_best_K_combo_over_edges_parallel(
    Em_list,
    S_steps,
    Vpool,
    node_map,
    *,
    method: str = "js_generalized",
    alpha: float = 0.5,
    seed: int = 42,
    K_candidates = None,           # e.g., range(1,51)
    normalize: str = "rank",
    agg: str = "mean",
    search: str = "beam",          # {"beam","exhaustive","forward"}
    beam_width: int = 25,
    combo_sizes = (1,2,3),
    global_objective: str = "micro_hits",  # {"micro_hits","micro_f1","macro_f1"}
    N_top_mode: str = "missing",   # or int
    # PARALLEL OPTIONS
    n_jobs: int = os.cpu_count(),  # set 1 to run single-process
    use_fast: bool = True,
    pool_topM_perK: int = 200,
    prune_upper_bound: bool = True,
    # GLOBAL COMBO (optional second-stage search across all edges)
    do_global_search: bool = True,
    global_beam_width: int = 25,
    global_combo_sizes = (1,2,3),
    # PROGRESS
    show_progress: bool = True,
    progress_desc: str = "Per-edge K-combo search",
):
    """
    Parallel per-edge K-combo search + (optional) global K-combo over all edges,
    with a tqdm progress bar.
    """
    Em_list = list(Em_list)
    per_edge = {}
    size_counter = Counter()
    k_counter = Counter()

    micro_hits = 0
    micro_selected = 0
    micro_missing = 0
    f1_list = []

    base_kwargs = dict(
        S_steps=S_steps,
        Vpool=Vpool,
        node_map=node_map,
        method=method,
        alpha=alpha,
        seed=seed,
        K_candidates=K_candidates,
        normalize=normalize,
        agg=agg,
        search=search,
        beam_width=beam_width,
        combo_sizes=combo_sizes,
    )
    if isinstance(N_top_mode, int):
        base_kwargs["N_top"] = int(N_top_mode)
    else:
        base_kwargs["N_top"] = None

    if use_fast:
        base_kwargs.update(dict(
            pool_topM_perK=pool_topM_perK,
            prune_upper_bound=prune_upper_bound,
        ))
    func_name = "fast" if use_fast else "std"

    total_edges = len(Em_list)

    # --------- PARALLEL / SEQUENTIAL with tqdm ----------
    if n_jobs is None or n_jobs < 1:
        n_jobs = 1

    if n_jobs == 1:
        iterator = Em_list
        if show_progress:
            iterator = tqdm(Em_list, total=total_edges, desc=progress_desc, unit="edge")
        for em in iterator:
            kwargs = dict(base_kwargs); kwargs["func_name"] = func_name
            key, res = _worker_best_combo(em, kwargs)
            per_edge[key] = res

            b = res["best"]
            size_counter[b["size"]] += 1
            for k in b.get("Ks", []): k_counter[k] += 1

            micro_hits     += int(b.get("hits", 0))
            micro_selected += int(b.get("selected", len(b.get("topN", []))))
            micro_missing  += int(b.get("missing", len(res.get("missing_true_set", set()))))
            f1_list.append(float(b.get("f1", 0.0)))
    else:
        with ProcessPoolExecutor(max_workers=n_jobs) as ex:
            futs = []
            for em in Em_list:
                kwargs = dict(base_kwargs); kwargs["func_name"] = func_name
                futs.append(ex.submit(_worker_best_combo, em, kwargs))

            if show_progress:
                pbar = tqdm(total=total_edges, desc=progress_desc, unit="edge")
            for fut in as_completed(futs):
                key, res = fut.result()
                per_edge[key] = res

                b = res["best"]
                size_counter[b["size"]] += 1
                for k in b.get("Ks", []): k_counter[k] += 1

                micro_hits     += int(b.get("hits", 0))
                micro_selected += int(b.get("selected", len(b.get("topN", []))))
                micro_missing  += int(b.get("missing", len(res.get("missing_true_set", set()))))
                f1_list.append(float(b.get("f1", 0.0)))

                if show_progress:
                    pbar.update(1)
            if show_progress:
                pbar.close()

    # --------- Summary (micro/macro) ----------
    micro_precision = micro_hits / max(1, micro_selected)
    micro_recall    = micro_hits / max(1, micro_missing)
    micro_f1        = (2*micro_precision*micro_recall) / max(1e-12, micro_precision+micro_recall)
    macro_f1        = float(np.mean(f1_list)) if f1_list else 0.0

    summary = {
        "n_edges": len(per_edge),
        "best_size_hist": dict(size_counter),
        "best_K_hist": dict(k_counter),
        "micro": {
            "hits": micro_hits,
            "selected": micro_selected,
            "missing": micro_missing,
            "precision": micro_precision,
            "recall": micro_recall,
            "f1": micro_f1,
        },
        "macro": {
            "f1_mean": macro_f1,
        }
    }

    # --------- Optional GLOBAL combo over all edges ----------
    global_best = {"Ks": [], "size": 0, "metrics": {"micro": {}, "macro": {}}, "topN_example": [], "_score": None}
    if do_global_search and len(per_edge) > 0:
        M = 15
        popular_Ks = [k for (k, _) in k_counter.most_common(M)]
        if K_candidates is not None:
            K_pool = sorted(set(popular_Ks) | set(int(k) for k in K_candidates))
        else:
            K_pool = sorted(set(popular_Ks))

        def _eval_combo(Ks):
            tot_hits = tot_sel = tot_miss = 0
            mac_f1s = []
            for em in Em_list:
                if use_fast:
                    forced = best_K_combo_for_true_nodes_fast(
                        em, S_steps, Vpool, node_map,
                        method=method, alpha=alpha, seed=seed,
                        K_candidates=Ks,
                        normalize=normalize, agg=agg,
                        search="exhaustive", beam_width=beam_width,
                        combo_sizes=(len(Ks),),
                        N_top=(None if N_top_mode == "missing" else int(N_top_mode)),
                        pool_topM_perK=pool_topM_perK,
                        prune_upper_bound=False
                    )
                else:
                    forced = best_K_combo_for_true_nodes(
                        em, S_steps, Vpool, node_map,
                        method=method, alpha=alpha, seed=seed,
                        K_candidates=Ks,
                        normalize=normalize, agg=agg,
                        search="exhaustive", beam_width=beam_width,
                        combo_sizes=(len(Ks),),
                        N_top=(None if N_top_mode == "missing" else int(N_top_mode)),
                    )
                b = forced["best"]
                tot_hits += int(b.get("hits", 0))
                tot_sel  += int(b.get("selected", len(b.get("topN", []))))
                tot_miss += int(b.get("missing", 0))
                mac_f1s.append(float(b.get("f1", 0.0)))

            mic_p = tot_hits / max(1, tot_sel)
            mic_r = tot_hits / max(1, tot_miss)
            mic_f = (2*mic_p*mic_r) / max(1e-12, mic_p+mic_r)
            mac_f = float(np.mean(mac_f1s)) if mac_f1s else 0.0
            return {
                "Ks": list(Ks),
                "micro": {"hits": tot_hits, "selected": tot_sel, "missing": tot_miss,
                          "precision": mic_p, "recall": mic_r, "f1": mic_f},
                "macro": {"f1_mean": mac_f},
            }

        frontier = [tuple()]
        best_g = None
        # Small progress bar for global search (optional)
        if show_progress:
            gbar = tqdm(total=sum(len(K_pool) for _ in global_combo_sizes),
                        desc="Global K-combo beam (eval)", unit="combo")

        for s in global_combo_sizes:
            cand_set = set()
            for pref in frontier:
                used = set(pref)
                for k in K_pool:
                    if k in used: 
                        continue
                    cand_set.add(tuple(sorted(pref + (k,))))
                    if show_progress:
                        gbar.update(1)
            scored = []
            for Ks in cand_set:
                ev = _eval_combo(Ks)
                score = (
                    ev["micro"]["hits"] if global_objective == "micro_hits" else
                    ev["micro"]["f1"]   if global_objective == "micro_f1"   else
                    ev["macro"]["f1_mean"]
                )
                scored.append((score, ev))
                if best_g is None or score > best_g["_score"]:
                    best_g = {**ev, "_score": score}
            scored.sort(key=lambda x: -x[0])
            frontier = [tuple(ev["Ks"]) for (_, ev) in scored[:max(1, global_beam_width)]]
        if show_progress:
            gbar.close()

        if best_g:
            if Em_list:
                em0 = Em_list[0]
                if use_fast:
                    forced0 = best_K_combo_for_true_nodes_fast(
                        em0, S_steps, Vpool, node_map,
                        method=method, alpha=alpha, seed=seed,
                        K_candidates=best_g["Ks"],
                        normalize=normalize, agg=agg,
                        search="exhaustive", beam_width=beam_width,
                        combo_sizes=(len(best_g["Ks"]),),
                        N_top=(None if N_top_mode == "missing" else int(N_top_mode)),
                        pool_topM_perK=pool_topM_perK,
                        prune_upper_bound=False
                    )
                else:
                    forced0 = best_K_combo_for_true_nodes(
                        em0, S_steps, Vpool, node_map,
                        method=method, alpha=alpha, seed=seed,
                        K_candidates=best_g["Ks"],
                        normalize=normalize, agg=agg,
                        search="exhaustive", beam_width=beam_width,
                        combo_sizes=(len(best_g["Ks"]),),
                        N_top=(None if N_top_mode == "missing" else int(N_top_mode)),
                    )
                best_g["topN_example"] = forced0["best"]["topN"]

        global_best = best_g if best_g else global_best

    return {
        "per_edge": per_edge,
        "summary": summary,
        "global_best": global_best
    }

def best_K_combo_for_true_nodes_fast(
    Em,
    S_steps,                   # list/seq of score matrices S_k for ONE model, k=1..K_max
    Vpool,
    node_map,
    *,
    method: str = "js_generalized",
    # define the ground truth split
    alpha: float = 0.5,        # if missing_true_set is None, use alpha to sample preserved/missing
    seed: int = 123,
    missing_true_set=None,     # optional set/list of the true missing nodes (no leakage across models)
    # what’s being optimized
    N_top: int = None,         # default = |missing_true_set|
    objective: str = "hits",   # {"hits","f1"}
    # which K to consider
    K_candidates=None,         # iterable of 1-based K to consider; default = all 1..K_max
    # normalization & aggregation across K
    normalize: str = "rank",   # {"rank","minmax"}
    agg: str = "mean",         # {"mean","median","max"}
    # search strategy (fast defaults)
    search: str = "beam",      # {"beam","forward","exhaustive"}
    combo_sizes=(1,2,3),       # keep small to stay fast
    beam_width: int = 10,      # smaller = faster
    max_exhaustive: int = 50000,
    # NEW speed knobs
    pool_topM_perK: int = 200, # restrict candidates to union of top-M per K (None disables)
    prune_upper_bound: bool = True,  # use quick UB to prune beams
    return_log: bool = True,
):
    """
    Faster variant:
      - Restricts candidate pool to union of per-K top-M (pool_topM_perK).
      - Uses argpartition for top-N selection.
      - Beam search + optional upper-bound pruning to avoid hopeless combos.

    Returns (same schema as the rich version you integrated):
      {
        "best": {
          "Ks": tuple[int], "size": int,
          "topN": [node,...],
          "hits": int, "selected": int, "missing": int,
          "precision": float, "recall": float, "f1": float
        },
        "N_top": int,
        "missing_true_set": set(...),
        "log": [ ... ]
      }
    """
    import numpy as np
    from itertools import combinations

    rng = np.random.default_rng(seed)

    # ---- setup & split ----
    Em_list = list(Em)
    Em_set  = set(Em_list)
    K_max   = len(S_steps)
    if K_max <= 0:
        raise ValueError("S_steps must have at least one step.")
    if K_candidates is None:
        K_candidates = list(range(1, K_max+1))
    else:
        K_candidates = [k for k in sorted(set(int(k) for k in K_candidates))
                        if 1 <= k <= K_max]

    if missing_true_set is None:
        m = len(Em_list)
        n_pres = max(1, int(alpha*m))
        n_pres = min(n_pres, m-1)
        preserved = set(rng.choice(Em_list, size=n_pres, replace=False).tolist())
        missing_true = [u for u in Em_list if u not in preserved]
        missing_true_set = set(missing_true)
    else:
        missing_true_set = set(list(missing_true_set))
        if not missing_true_set <= Em_set:
            raise ValueError("missing_true_set includes nodes not in Em.")

    # Full initial candidate pool (remove known preserved)
    candidates_all = [v for v in Vpool if v not in (Em_set - missing_true_set)]
    if not candidates_all:
        return {
            "best": {
                "Ks": tuple(), "size": 0,
                "topN": [], "hits": 0, "selected": 0, "missing": len(missing_true_set),
                "precision": 0.0, "recall": 0.0, "f1": 0.0
            },
            "N_top": 0,
            "missing_true_set": set(missing_true_set),
            "log": []
        }

    # Choose Top list size
    N = N_top if (isinstance(N_top, int) and N_top > 0) else len(missing_true_set)
    N = max(1, min(N, len(candidates_all)))

    preserved_list = list(Em_set - missing_true_set)

    # ---- helper: score a list of candidates at single K ----
    def _scores_for_candidates(S_k, cand_list):
        edges = [preserved_list + [j] for j in cand_list]
        out = compute_hyperedge_scores(edges, S_k, node_map, methods=[method])
        vec = np.asarray(out[method], dtype=float)
        if normalize == "rank":
            order = np.argsort(-vec)
            rnk = np.empty_like(order)
            rnk[order] = np.arange(len(order)) + 1
            pct = 1.0 - (rnk - 1) / max(1, len(vec)-1)  # 1.0 = best
            return pct
        elif normalize == "minmax":
            vmin = float(np.min(vec)); vmax = float(np.max(vec))
            rngv = vmax - vmin
            return (vec - vmin) / (rngv + 1e-12) if rngv > 0 else np.zeros_like(vec)
        else:
            raise ValueError("normalize must be 'rank' or 'minmax'.")

    # ---- 1) Optional candidate shrink: union of top-M per K ----
    if pool_topM_perK is not None and pool_topM_perK > 0:
        pool_set = set()
        for K in K_candidates:
            S_k = S_steps[K-1]
            # score quickly on full pool but only keep top-M indices
            vec = _scores_for_candidates(S_k, candidates_all)
            M = min(pool_topM_perK, len(candidates_all))
            if M == len(candidates_all):
                idx_keep = np.arange(M)
            else:
                # top-M via argpartition
                idx_keep = np.argpartition(-vec, M-1)[:M]
            for i in idx_keep:
                pool_set.add(candidates_all[i])
        cand_pool = [c for c in candidates_all if c in pool_set]
    else:
        cand_pool = list(candidates_all)

    # If pool got too small for N, cap N
    if len(cand_pool) < N:
        N = len(cand_pool)

    # ---- 2) Build per-K score vectors on *shrunk* pool & quick UB data ----
    perK = {}
    topN_masks = {}   # perK boolean mask: candidate in top-N at K
    # aligned order is cand_pool
    for K in K_candidates:
        S_k = S_steps[K-1]
        vec = _scores_for_candidates(S_k, cand_pool)
        perK[K] = vec
        # compute per-K top-N mask (argpartition)
        if N < len(cand_pool):
            idx_top = np.argpartition(-vec, N-1)[:N]
        else:
            idx_top = np.arange(len(cand_pool))
        mask = np.zeros(len(cand_pool), dtype=bool)
        mask[idx_top] = True
        topN_masks[K] = mask

    cand_index = {c: i for i, c in enumerate(cand_pool)}
    missing_idx = [cand_index[c] for c in missing_true_set if c in cand_index]

    # ---- 3) Combo evaluation helpers ----
    def _aggregate(Ks):
        M = np.vstack([perK[K] for K in Ks])  # (|Ks|, n_cand)
        if agg == "mean":
            v = M.mean(axis=0)
        elif agg == "median":
            v = np.median(M, axis=0)
        else:
            v = M.max(axis=0)
        return v

    def _eval_combo(Ks):
        v = _aggregate(Ks)
        # top-N via argpartition
        if N < len(v):
            top_idx = np.argpartition(-v, N-1)[:N]
            # optional: sort the top block for nicer determinism
            top_idx = top_idx[np.argsort(-v[top_idx])]
        else:
            top_idx = np.arange(len(v))
        top_nodes = [cand_pool[i] for i in top_idx]
        hits = sum(1 for i in top_idx if i in missing_idx)
        selected = N
        missing = len(missing_true_set)
        precision = hits / selected if selected else 0.0
        recall = hits / missing if missing else 0.0
        f1 = (2*precision*recall/(precision+recall)) if (precision+recall)>0 else 0.0
        score = hits if objective == "hits" else f1
        return score, hits, selected, missing, precision, recall, f1, top_nodes

    # quick UB: assume each missing node is counted if it is top-N in ANY K of the combo
    def _upper_bound_hits(Ks):
        if not prune_upper_bound or not missing_idx:
            return float("inf")
        mask_any = np.zeros(len(cand_pool), dtype=bool)
        for K in Ks:
            mask_any |= topN_masks[K]
        # UB = how many of the true-missing lie in union of per-K top-N sets
        return int(np.sum(mask_any[missing_idx]))

    # ---- 4) Search (beam w/ pruning) ----
    log = []
    best = {
        "score": -1.0, "Ks": tuple(), "size": 0,
        "topN": [], "hits": 0, "selected": 0, "missing": len(missing_true_set),
        "precision": 0.0, "recall": 0.0, "f1": 0.0
    }

    def _consider(Ks):
        sc, h, sel, miss, p, r, f, top_nodes = _eval_combo(Ks)
        entry = {
            "Ks": tuple(Ks), "size": len(Ks),
            "topN": top_nodes,
            "hits": h, "selected": sel, "missing": miss,
            "precision": p, "recall": r, "f1": f,
        }
        log.append(entry)
        if sc > best["score"]:
            best.update({
                "score": sc, "Ks": tuple(Ks), "size": len(Ks),
                "topN": top_nodes, "hits": h, "selected": sel, "missing": miss,
                "precision": p, "recall": r, "f1": f
            })

    from itertools import combinations as _comb

    if search == "exhaustive":
        total = 0
        for s in combo_sizes:
            for Ks in _comb(K_candidates, s):
                # UB prune
                if prune_upper_bound and _upper_bound_hits(Ks) <= best["hits"]:
                    continue
                _consider(Ks)
                total += 1
                if total >= max_exhaustive:
                    break
            if total >= max_exhaustive:
                break

    elif search == "forward":
        for s in combo_sizes:
            chosen = []
            pool = list(K_candidates)
            for _ in range(s):
                best_local = None
                for K in pool:
                    trial = tuple(sorted(chosen + [K]))
                    if prune_upper_bound and _upper_bound_hits(trial) <= best["hits"]:
                        continue
                    sc, h, sel, miss, p, r, f, top_nodes = _eval_combo(trial)
                    if (best_local is None) or (sc > best_local[0]):
                        best_local = (sc, trial, h, sel, miss, p, r, f, top_nodes)
                if best_local is None:
                    break
                _, Ks, h, sel, miss, p, r, f, top_nodes = best_local
                _consider(Ks)
                chosen = list(Ks)
                pool = [k for k in pool if k not in chosen]

    else:  # "beam"
        beams = [()]  # tuples of K
        for s in combo_sizes:
            # expand candidates
            cand_next = set()
            for base in beams:
                used = set(base)
                for K in K_candidates:
                    if K in used: continue
                    trial = tuple(sorted(base + (K,)))
                    # UB prune early
                    if prune_upper_bound and _upper_bound_hits(trial) <= best["hits"]:
                        continue
                    cand_next.add(trial)

            # score all viable trials of this size
            scored = []
            for Ks in cand_next:
                sc, h, sel, miss, p, r, f, top_nodes = _eval_combo(Ks)
                log.append({
                    "Ks": Ks, "size": len(Ks),
                    "topN": top_nodes,
                    "hits": h, "selected": sel, "missing": miss,
                    "precision": p, "recall": r, "f1": f,
                })
                if sc > best["score"]:
                    best.update({
                        "score": sc, "Ks": Ks, "size": len(Ks),
                        "topN": top_nodes, "hits": h, "selected": sel, "missing": miss,
                        "precision": p, "recall": r, "f1": f
                    })
                # heuristic for beam ordering: score + union-topN UB as tie-breaker
                ub = _upper_bound_hits(Ks)
                scored.append((sc, ub, Ks))

            # keep top beam_width by (score, UB)
            scored.sort(key=lambda t: (t[0], t[1]), reverse=True)
            beams = [Ks for (_, _, Ks) in scored[:max(1, beam_width)]]

    return {
        "best": {
            "Ks": best["Ks"],
            "size": best["size"],
            "topN": best["topN"],
            "hits": best["hits"],
            "	selected": best["selected"],
            "missing": best["missing"],
            "precision": best["precision"],
            "recall": best["recall"],
            "f1": best["f1"],
        },
        "N_top": N,
        "missing_true_set": set(missing_true_set),
        "log": log if return_log else None,
    }




def guess_neighbors_refine_all_trials_old(
    Em,
    S_steps,
    Vpool,
    node_map,
    trial,
    K,
    alpha=0.5,
    seed=42,
    n_passes=5,
    pivot_strategy="cycle",   # "cycle" or "first"
    early_stop=True,
    patience=1,
    report_trace=True,
    dedupe_by="set"           # "set" (order-independent) or "ordered"
):
    """
    Iterative refinement with deduplication:
    - After building a completed guess (post-refinement), we only add it once
      per unique (preserved, guessed) pair, according to `dedupe_by`.
    - Returns (trials_out, num_duplicates_skipped).
    """
    import random
    rng = random.Random(seed)

    def greedy_fill(preserved, must_keep, need, S_steps, V_pool, node_map, K):
        S_fixed = S_steps[K-1]            # fixed K for all greedy picks
        chosen = list(must_keep)
        used = set(preserved) | set(must_keep)
        for t in range(need):
            best_j, best_score = None, float("-inf")
            S_curr = S_steps[K - 1]
            for j in V_pool:
                if j in used:
                    continue
                cand_edge = preserved + chosen + [j]
                scored = compute_hyperedge_scores([cand_edge], S_fixed, node_map, methods=['js_generalized'])
                s = float(scored['js_generalized'][0])
                if s > best_score:
                    best_score, best_j = s, j
            if best_j is None:
                break
            chosen.append(best_j)
            used.add(best_j)
        return chosen

    def score_edge(nodes_tuple, K, node_map):
        S_fixed = S_steps[K-1]            # evaluate with the same K
        scored_final = compute_hyperedge_scores([list(nodes_tuple)], S_fixed, node_map, methods=['js_generalized'])
        return float(scored_final['js_generalized'][0])

    # Normalize
    Em_list = list(Em)
    V_pool  = sorted(set(Vpool))  # stable tie-breaking

    m = len(Em_list)
    if m == 0:
        return [], 0

    #K = len(S_steps)

    num_preserve = max(1, int(alpha * m))
    num_missing  = m - num_preserve
    if num_missing <= 0:
        raise ValueError("alpha is too high; no nodes left to guess.")

    S_last = S_steps[-1]
    trials_out = []

    # For deduplication
    seen = set()
    num_duplicates_skipped = 0

    for trial_idx in range(trial):
        # preserved subset
        
        preserved_list = rng.sample(Em_list, num_preserve)
        target_missing = [x for x in Em_list if x not in preserved_list]
        # initial greedy
        guessed = greedy_fill(
            preserved=preserved_list,
            must_keep=[],
            need=num_missing,
            S_steps=S_steps,
            V_pool=V_pool,
            node_map=node_map,
            K = K,
        )
        completed = tuple(list(preserved_list) + guessed)
        best_score = score_edge(completed, K, node_map)

        trace = []
        if report_trace:
            trace.append({'pass': 0, 'pivot': None, 'completed': completed, 'score': best_score})

        # refinement
        no_improve_passes = 0
        if pivot_strategy not in ("cycle", "first"):
            raise ValueError("pivot_strategy must be 'cycle' or 'first'.")

        for p in range(1, n_passes + 1):
            if not guessed:
                break
            pivot = guessed[(p - 1) % len(guessed)] if pivot_strategy == "cycle" else guessed[0]
            must_keep = [pivot]
            need = max(0, num_missing - len(must_keep))

            new_guessed = greedy_fill(
                preserved=preserved_list,
                must_keep=must_keep,
                need=need,
                S_steps=S_steps,
                V_pool=V_pool,
                node_map=node_map,
                K=K
            )
            new_completed = tuple(list(preserved_list) + new_guessed)
            new_score = score_edge(new_completed, S_last, node_map)

            improved = new_score > best_score
            if improved:
                guessed = list(new_guessed)
                completed = new_completed
                best_score = new_score
                no_improve_passes = 0
            else:
                no_improve_passes += 1

            if report_trace:
                trace.append({
                    'pass': p, 'pivot': pivot, 'completed': new_completed,
                    'score': new_score, 'accepted': bool(improved)
                })

            if early_stop and no_improve_passes >= patience:
                break

        # correctness
        correct = tuple(g for g in guessed if g in target_missing)
        correct_count = len(correct)
        denom = len(target_missing)
        correct_ratio = (correct_count / denom) if denom > 0 else 1.0

        # ---- Deduplication key
        if dedupe_by == "set":
            key = (frozenset(preserved_list), frozenset(guessed))
        elif dedupe_by == "ordered":
            key = (tuple(preserved_list), tuple(guessed))
        else:
            raise ValueError("dedupe_by must be 'set' or 'ordered'.")

        if key in seen:
            num_duplicates_skipped += 1
            continue
        seen.add(key)

        trials_out.append({
            'trial_number': trial_idx,
            'preserved': tuple(preserved_list),
            'guessed':   list(guessed),
            'completed': completed,
            'score':     best_score,  # last-step score
            'target_missing': tuple(target_missing),
            'correct':   correct,
            'correct_count': int(correct_count),
            'correct_ratio': float(correct_ratio),
            **({'trace': trace} if report_trace else {})
        })

    return trials_out, num_duplicates_skipped

def guess_neighbors_K_greedy(
    Em,
    S_steps,
    Vpool,
    node_map,
    *,
    K: int,
    missing_true_set,             # <-- NEW: required
    # the params below are kept for compatibility; trial is removed
    alpha: float = 0.5,           # ignored when missing_true_set is given
    seed: int = 42,
    n_passes: int = 5,
    pivot_strategy: str = "cycle",   # {"cycle","first"}
    early_stop: bool = True,
    patience: int = 1,
    report_trace: bool = True,
    dedupe_by: str = "set",          # ignored (no multi-trial dedupe anymore)
):
    """
    Single-run greedy+refine that uses a PROVIDED missing_true_set (no supervision leakage across models).
    - Preserved = Em \ missing_true_set
    - Greedy selection uses *fixed* K (S_steps[K-1]).
    - Final evaluation also uses the same K.
    - Returns (result_dict, 0) to stay compatible with previous caller unpacking.
    """
    import random
    rng = random.Random(seed)

    # ---- Basic checks & normalization ----
    Em_list = list(Em)
    if not Em_list:
        return {}, 0

    Em_set  = set(Em_list)
    # enforce consistent ordering for stability
    Em_list = sorted(Em_set)
    V_pool  = sorted(set(Vpool))  # stable tie-breaking

    if not (1 <= K <= len(S_steps)):
        raise ValueError(f"K={K} is out of bounds for S_steps of length {len(S_steps)}")

    # ---- Ground truth split from user-provided missing_true_set ----
    missing_true_set = set(missing_true_set)
    if not missing_true_set <= Em_set:
        raise ValueError("missing_true_set contains nodes not in Em.")
    preserved_list = [x for x in Em_list if x not in missing_true_set]
    target_missing = sorted(missing_true_set)

    num_missing = len(target_missing)
    if num_missing <= 0:
        # Nothing to guess
        completed = tuple(preserved_list)
        return {
            'trial_number': 0,
            'preserved': tuple(preserved_list),
            'guessed':   [],
            'completed': completed,
            'score':     0.0,
            'target_missing': tuple(target_missing),
            'correct':   tuple(),
            'correct_count': 0,
            'correct_ratio': 0.0,
            **({'trace': []} if report_trace else {})
        }, 0

    # ---- Fixed-K scoring helpers ----
    def greedy_fill(preserved, must_keep, need, S_steps, V_pool, node_map, K):
        S_fixed = S_steps[K-1]  # fixed K for all greedy picks
        chosen = list(must_keep)
        used = set(preserved) | set(must_keep)
        for _ in range(need):
            best_j, best_score = None, float("-inf")
            for j in V_pool:
                if j in used:
                    continue
                cand_edge = preserved + chosen + [j]
                scored = compute_hyperedge_scores([cand_edge], S_fixed, node_map, methods=['js_generalized'])
                s = float(scored['js_generalized'][0])
                if s > best_score:
                    best_score, best_j = s, j
            if best_j is None:
                break
            chosen.append(best_j)
            used.add(best_j)
        return chosen

    def score_edge(nodes_tuple, K, node_map):
        S_fixed = S_steps[K-1]  # evaluate with the same fixed K
        scored_final = compute_hyperedge_scores([list(nodes_tuple)], S_fixed, node_map, methods=['js_generalized'])
        return float(scored_final['js_generalized'][0])

    # ---- Initial greedy completion ----
    guessed = greedy_fill(
        preserved=preserved_list,
        must_keep=[],
        need=num_missing,
        S_steps=S_steps,
        V_pool=V_pool,
        node_map=node_map,
        K=K,
    )
    completed = tuple(list(preserved_list) + guessed)
    best_score = score_edge(completed, K, node_map)

    trace = []
    if report_trace:
        trace.append({'pass': 0, 'pivot': None, 'completed': completed, 'score': best_score})

    # ---- Refinement passes ----
    if pivot_strategy not in ("cycle", "first"):
        raise ValueError("pivot_strategy must be 'cycle' or 'first'.")

    no_improve_passes = 0
    for p in range(1, n_passes + 1):
        if not guessed:
            break
        pivot = guessed[(p - 1) % len(guessed)] if pivot_strategy == "cycle" else guessed[0]
        must_keep = [pivot]
        need = max(0, num_missing - len(must_keep))

        new_guessed = greedy_fill(
            preserved=preserved_list,
            must_keep=must_keep,
            need=need,
            S_steps=S_steps,
            V_pool=V_pool,
            node_map=node_map,
            K=K
        )
        new_completed = tuple(list(preserved_list) + new_guessed)
        new_score = score_edge(new_completed, K, node_map)  # FIX: same K, not S_last

        improved = new_score > best_score
        if improved:
            guessed = list(new_guessed)
            completed = new_completed
            best_score = new_score
            no_improve_passes = 0
        else:
            no_improve_passes += 1

        if report_trace:
            trace.append({
                'pass': p, 'pivot': pivot, 'completed': new_completed,
                'score': new_score, 'accepted': bool(improved)
            })

        if early_stop and no_improve_passes >= patience:
            break

    # ---- Correctness against provided missing_true_set ----
    correct = tuple(g for g in guessed if g in target_missing)
    correct_count = len(correct)
    denom = len(target_missing)
    correct_ratio = (correct_count / denom) if denom > 0 else 1.0

    result = {
        'trial_number': 0,
        'preserved': tuple(preserved_list),
        'guessed':   list(guessed),
        'completed': completed,
        'score':     best_score,
        'target_missing': tuple(target_missing),
        'correct':   correct,
        'correct_count': int(correct_count),
        'correct_ratio': float(correct_ratio),
        **({'trace': trace} if report_trace else {})
    }
    return result, 0


from typing import Any, Dict, List, Tuple, Optional, Iterable
from collections import Counter, defaultdict
import itertools
import math

def interpret_K_combo_summary(
    out: Dict[str, Any],
    *,
    # Plotting
    plot: bool = False,
    plot_model: str = "Hyperwalk",     # {"Hyperwalk","Clique"}
    vmax: Optional[float] = None,

    # Size-binning (by |missing| = m_true)
    size_bins: Optional[List[Tuple[int,int]]] = None,   # e.g., [(1,1),(2,2),(3,4),(5,10)]
    # If None, an automatic set of bins is created

    # Wins vs greedy threshold: combo must exceed greedy F1 by >= delta to count as a win
    win_delta: float = 0.0,

    # Whether to print a readable textual summary
    verbose: bool = True,
) -> Dict[str, Any]:
    """
    Interpret the results of summarize_best_K_combo_over_edges(...).

    Parameters
    ----------
    out : dict
        The full dict returned by summarize_best_K_combo_over_edges.
    plot : bool
        If True, shows a matplotlib heatmap for K co-occurrence (for plot_model).
    plot_model : {"Hyperwalk","Clique"}
        Which model to visualize in the co-occurrence heatmap if plot=True.
    vmax : float or None
        Optional fixed vmax for the heatmap color scaling.
    size_bins : list of (lo, hi), optional
        Bins over m_true (missing size). If None, bins are auto-generated.
    win_delta : float
        Minimum F1 margin (combo - greedy) to count as a "win" vs greedy.
    verbose : bool
        If True, prints a human-readable summary.

    Returns
    -------
    report : dict
        {
          "n_edges": int,
          "per_K_usage": {"Hyperwalk": Counter, "Clique": Counter},
          "cooccurrence": {"Hyperwalk": [[...]], "Clique": [[...]], "K_min": int, "K_max": int},
          "combo_size_gains": {
               "Hyperwalk": {2: {"mean_gain": float, "n": int}, 3: {...}, ...},
               "Clique": {...}
          },
          "overlap_between_models": {
               "jaccard_mean": float, "jaccard_std": float,
               "jaccard_list": [float, ...]
          },
          "win_vs_greedy": {
               "Hyperwalk": {"wins": int, "losses": int, "ties": int, "win_rate": float},
               "Clique":    {"wins": int, "losses": int, "ties": int, "win_rate": float}
          },
          "size_bin_analysis": {
               "bins": [(lo,hi), ...],
               "Hyperwalk": { (lo,hi): {"n": int, "mean_combo_size": float, "mean_f1": float}, ...},
               "Clique":    { (lo,hi): {...} }
          }
        }
    Notes
    -----
    - Expects `out["per_edge"]` rows to include:
        H_Ks, C_Ks (tuple of K’s)
        H_f1, C_f1 (best combo F1)
        H_greedy_f1, C_greedy_f1 (if greedy baseline included)
        m_true (size of missing set)
    - Gains by combo size are computed relative to *size-1* edges within the same model.
      (If a size has no edges, it’s skipped.)
    """

    rows = out.get("per_edge", [])
    n_edges = len(rows)

    # ------------------- helpers -------------------
    def _safe_mean(xs: Iterable[float]) -> float:
        xs = list(xs)
        return sum(xs)/len(xs) if xs else float("nan")

    def _safe_std(xs: Iterable[float]) -> float:
        xs = list(xs)
        if len(xs) < 2:
            return 0.0
        m = sum(xs)/len(xs)
        return (sum((x-m)**2 for x in xs)/(len(xs)-1))**0.5

    def _pairwise_cooccurrence(list_of_sets: List[Iterable[int]]) -> Tuple[List[List[int]], int, int]:
        """Build a KxK co-occurrence matrix over union of all K’s present."""
        all_Ks = sorted(set(k for ks in list_of_sets for k in ks))
        if not all_Ks:
            return [[]], 0, 0
        kmin, kmax = min(all_Ks), max(all_Ks)
        size = kmax - kmin + 1
        mat = [[0]*size for _ in range(size)]
        for Ks in list_of_sets:
            s = set(Ks)
            for i, a in enumerate(range(kmin, kmax+1)):
                if a not in s: 
                    continue
                for j, b in enumerate(range(kmin, kmax+1)):
                    if b in s:
                        mat[i][j] += 1
        return mat, kmin, kmax

    def _combo_size_gains(rows: List[Dict[str, Any]], prefix: str) -> Dict[int, Dict[str, float]]:
        """
        For each combo size m, compute mean(F1(m) - F1(size=1)) over edges where that size occurs.
        If size=1 has no edges, gains are undefined and skipped.
        """
        by_size = defaultdict(list)
        by_size1 = []
        for r in rows:
            Ks = r[f"{prefix}_Ks"]
            f1 = r[f"{prefix}_f1"]
            if not isinstance(Ks, tuple):
                continue
            m = len(Ks)
            by_size[m].append(f1)
            if m == 1:
                by_size1.append(f1)
        base = _safe_mean(by_size1)
        out = {}
        for m, vals in sorted(by_size.items()):
            if m == 1 or math.isnan(base):
                continue
            mean_gain = _safe_mean([v - base for v in vals])
            out[m] = {"mean_gain": mean_gain, "n": len(vals)}
        return out

    def _perK_usage(rows: List[Dict[str, Any]], prefix: str) -> Counter:
        c = Counter()
        for r in rows:
            for k in r.get(f"{prefix}_Ks", ()):
                c[k] += 1
        return c

    def _overlap_jaccard(rows: List[Dict[str, Any]]) -> Tuple[float, float, List[float]]:
        vals = []
        for r in rows:
            A = set(r.get("H_Ks", ()))
            B = set(r.get("C_Ks", ()))
            if not A and not B:
                continue
            inter = len(A & B)
            union = len(A | B)
            vals.append(0.0 if union == 0 else inter / union)
        return _safe_mean(vals), _safe_std(vals), vals

    def _win_vs_greedy(rows: List[Dict[str, Any]], prefix: str) -> Dict[str, Any]:
        """Count wins/losses/ties: best-combo F1 vs greedy F1 (with delta)."""
        wins = losses = ties = 0
        for r in rows:
            combo_f1 = r.get(f"{prefix}_f1", 0.0)
            greedy_f1 = r.get(f"{prefix}_greedy_f1", None)
            if greedy_f1 is None:
                # try legacy keys
                greedy_f1 = r.get(f"{prefix[0]}_greedy_f1", None)  # H_greedy_f1 / C_greedy_f1
            if greedy_f1 is None:
                continue
            diff = combo_f1 - float(greedy_f1)
            if diff >= win_delta:
                wins += 1
            elif diff <= -win_delta:
                losses += 1
            else:
                ties += 1
        total = wins + losses + ties
        win_rate = wins / total if total > 0 else float("nan")
        return {"wins": wins, "losses": losses, "ties": ties, "win_rate": win_rate}

    def _auto_bins(rows: List[Dict[str, Any]]) -> List[Tuple[int,int]]:
        sizes = sorted({int(r.get("m_true", 0)) for r in rows})
        if not sizes:
            return [(0,0)]
        # simple heuristic: singleton, pairs, triples, 4–5, 6+
        cuts = []
        if 1 in sizes: cuts.append((1,1))
        if 2 in sizes: cuts.append((2,2))
        if any(s in sizes for s in (3,)): cuts.append((3,3))
        if any(s in sizes for s in (4,5)): cuts.append((4,5))
        if any(s >= 6 for s in sizes): cuts.append((6, max(sizes)))
        # fallback: one wide bin if above logic yields nothing
        return cuts or [(min(sizes), max(sizes))]

    def _bin_stats(rows: List[Dict[str, Any]], prefix: str, bins: List[Tuple[int,int]]) -> Dict[Tuple[int,int], Dict[str, float]]:
        res = {}
        for lo, hi in bins:
            subset = [r for r in rows if lo <= int(r.get("m_true", 0)) <= hi]
            if not subset:
                res[(lo,hi)] = {"n": 0, "mean_combo_size": float("nan"), "mean_f1": float("nan")}
                continue
            mean_size = _safe_mean([len(r.get(f"{prefix}_Ks", ())) for r in subset])
            mean_f1   = _safe_mean([r.get(f"{prefix}_f1", 0.0) for r in subset])
            res[(lo,hi)] = {"n": len(subset), "mean_combo_size": mean_size, "mean_f1": mean_f1}
        return res

    # ------------------- core computations -------------------
    H_perK = _perK_usage(rows, "H")
    C_perK = _perK_usage(rows, "C")

    H_mat, H_kmin, H_kmax = _pairwise_cooccurrence([r.get("H_Ks", ()) for r in rows])
    C_mat, C_kmin, C_kmax = _pairwise_cooccurrence([r.get("C_Ks", ()) for r in rows])

    H_gains = _combo_size_gains(rows, "H")
    C_gains = _combo_size_gains(rows, "C")

    j_mean, j_std, j_list = _overlap_jaccard(rows)

    H_wins = _win_vs_greedy(rows, "H")
    C_wins = _win_vs_greedy(rows, "C")

    bins = size_bins or _auto_bins(rows)
    H_bins = _bin_stats(rows, "H", bins)
    C_bins = _bin_stats(rows, "C", bins)

    report = {
        "n_edges": n_edges,
        "per_K_usage": {"Hyperwalk": H_perK, "Clique": C_perK},
        "cooccurrence": {
            "Hyperwalk": H_mat, "Clique": C_mat,
            "K_min": min(H_kmin if H_mat!=[[]] else 0, C_kmin if C_mat!=[[]] else 0),
            "K_max": max(H_kmax if H_mat!=[[]] else 0, C_kmax if C_mat!=[[]] else 0),
            "H_range": (H_kmin, H_kmax),
            "C_range": (C_kmin, C_kmax),
        },
        "combo_size_gains": {"Hyperwalk": H_gains, "Clique": C_gains},
        "overlap_between_models": {"jaccard_mean": j_mean, "jaccard_std": j_std, "jaccard_list": j_list},
        "win_vs_greedy": {"Hyperwalk": H_wins, "Clique": C_wins},
        "size_bin_analysis": {"bins": bins, "Hyperwalk": H_bins, "Clique": C_bins},
    }

    # ------------------- textual summary -------------------
    if verbose:
        print("\n========== INTERPRETATION ==========")
        print(f"Edges analyzed: {n_edges}")

        # Per-K usage
        def _fmt_counter(c: Counter) -> str:
            if not c:
                return "(none)"
            parts = [f"K={k}:{v}" for k, v in sorted(c.items())]
            return ", ".join(parts)

        print("\nPer-K usage:")
        print("  Hyperwalk:", _fmt_counter(H_perK))
        print("  Clique   :", _fmt_counter(C_perK))

        # Co-occurrence: top pairs
        def _top_pairs(mat, kmin, kmax, top=8):
            if mat == [[]] or not mat:
                return []
            pairs = []
            for i, a in enumerate(range(kmin, kmax+1)):
                for j, b in enumerate(range(kmin, kmax+1)):
                    if j < i:  # only upper-triangle (or change to <= for diag)
                        pairs.append(((a,b), mat[i][j]))
            return sorted(pairs, key=lambda x: x[1], reverse=True)[:top]

        print("\nTop co-occurring K pairs (Hyperwalk):")
        for (a,b), cnt in _top_pairs(H_mat, H_kmin, H_kmax):
            print(f"  ({a},{b}) -> {cnt}")

        print("Top co-occurring K pairs (Clique):")
        for (a,b), cnt in _top_pairs(C_mat, C_kmin, C_kmax):
            print(f"  ({a},{b}) -> {cnt}")

        # Gains by combo size
        def _fmt_gains(g):
            if not g:
                return "none"
            return ", ".join(f"{m}→ΔF1≈{v['mean_gain']:.3f} (n={v['n']})" for m,v in sorted(g.items()))
        print("\nGains vs size-1 (mean ΔF1):")
        print("  Hyperwalk:", _fmt_gains(H_gains))
        print("  Clique   :", _fmt_gains(C_gains))

        # Overlap between models
        print(f"\nK-overlap (Jaccard) Hyperwalk vs Clique: mean={j_mean:.3f} ± {j_std:.3f}")

        # Win-rate vs greedy
        def _fmt_wins(w):
            return f"wins={w['wins']}, losses={w['losses']}, ties={w['ties']}, win-rate={w['win_rate']:.3f}"
        print("\nCombo vs Greedy (by F1, delta={:.3f}):".format(win_delta))
        print("  Hyperwalk:", _fmt_wins(H_wins))
        print("  Clique   :", _fmt_wins(C_wins))

        # Size-bin analysis
        print("\nSize-bin analysis (by |missing|):")
        for lo, hi in bins:
            Hb = H_bins[(lo,hi)]
            Cb = C_bins[(lo,hi)]
            print(f"  Bin [{lo},{hi}]: n={Hb['n']}/{Cb['n']} (H/C), "
                  f"H: mean combo size={Hb['mean_combo_size']:.2f}, mean F1={Hb['mean_f1']:.3f}; "
                  f"C: mean combo size={Cb['mean_combo_size']:.2f}, mean F1={Cb['mean_f1']:.3f}")

    # ------------------- optional plotting -------------------
    if plot:
        import matplotlib.pyplot as plt
        import numpy as np

        model_key = "H" if plot_model.lower().startswith("h") else "C"
        mat = H_mat if model_key == "H" else C_mat
        kmin = H_kmin if model_key == "H" else C_kmin
        kmax = H_kmax if model_key == "H" else C_kmax

        if mat != [[]] and mat:
            arr = np.array(mat, dtype=float)
            fig, ax = plt.subplots()
            im = ax.imshow(arr, vmin=0, vmax=(vmax if vmax is not None else arr.max()))
            ax.set_title(f"{plot_model} K co-occurrence")
            ax.set_xlabel("K")
            ax.set_ylabel("K")
            ticks = np.arange(0, arr.shape[0])
            labels = [str(k) for k in range(kmin, kmax+1)]
            ax.set_xticks(ticks)
            ax.set_yticks(ticks)
            ax.set_xticklabels(labels, rotation=0)
            ax.set_yticklabels(labels)
            fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
            plt.tight_layout()
            plt.show()

    return report
