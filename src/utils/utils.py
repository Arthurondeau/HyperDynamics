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


def generalized_js_divergence(distributions, weights=None):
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




def generate_connected_Em_Eo_split_from_H_old(H: xgi.Hypergraph, num_trials=10, ratio=0.2, seed=42):
    """
    Generate Em and Eo sets from a hypergraph by removing a portion of hyperedges to form Em,
    and retaining the rest in Eo, ensuring Eo is fully connected.

    Args:
        H (xgi.Hypergraph): Original hypergraph
        num_trials (int): Number of valid splits to return
        ratio (float): Proportion of hyperedges to remove for Em
        seed (int): Random seed for reproducibility

    Returns:
        all_splits (list of tuples): List of (Eo_edges, Em_edges) where each edge list contains node sets
    """

    random.seed(seed)  # Set the seed for reproducibility

    edge_ids = list(H.edges)
    all_splits = []
    print('num trials', num_trials)
    while len(all_splits) < num_trials:

        # Sample Em edges by ID
        num_to_remove = int(len(edge_ids) * ratio)
        Em_ids = set(random.sample(edge_ids, num_to_remove))

        # Create Eo as a copy of H and remove Em
        H_Eo = H.copy()
        H_Eo.remove_edges_from(Em_ids)

        Em = [H.edges.members(e) for e in Em_ids]
        Eo = [H.edges.members(e) for e in H_Eo.edges]
        # Check if Eo has isolated nodes : 
        isolated_nodes = H_Eo.nodes.isolates()
        print(f"Trial: {len(all_splits) + 1}, isolated nodes in Eo: {len(isolated_nodes)}")

        #Check that Eo has the same number of nodes as original hypergraph
        Eo_nodes = len(set(node for hedge in Eo for node in hedge))
        # Remove Em, Eo edges containing isolated nodes
        Em = [e for e in Em if not any(node in isolated_nodes for node in e)]
        Eo = [e for e in Eo if not any(node in isolated_nodes for node in e)]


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
        
        all_splits.append((Eo, Em))


    return all_splits, isolated_nodes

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


def random_walk_P_from_hyperedges(hyperedges, edge_role_mapping, node_map, edge_map, cfg, check_stochasticity=False):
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
                    W[idx,edge_idx] = len(hyperedge)           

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
                    R[edge_idx, idx] = 1.5 + np.random.uniform(0, 1) # 1.5
                elif direction == ['From']:
                    R[edge_idx, idx] = 2 + np.random.uniform(0, 1) # 2 
                elif direction == ['To']:
                    R[edge_idx, idx] = 1 + np.random.uniform(0, 1) # 1 
                if cfg.networks.EDVW_params.W_type == 'random_uniform':
                    W[idx,edge_idx] = np.random.uniform(0, 1)
                elif cfg.networks.EDVW_params.W_type == 'uniform':
                    W[idx,edge_idx] = 1
                elif cfg.networks.EDVW_params.W_type == 'size_ratio':
                    W[idx,edge_idx] = len(hyperedge)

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
    return P, R, W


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

# Create matrix A, where A_{u,v} is given in Eq 10 in main text
def compute_clique_P(R, W,check_stochasticity=False):

    E, V = R.shape
    A = np.zeros([V,V]) # to return
    
    # first, create edge weight vector
    WE = np.zeros(E)
    # for each edge, find first non-zero value that is >0
    for e in range(E):
        WE[e] = W[np.where(W[:,e] > 0)[0],e][0]
    
    # iterate over edges, add w(e) * gam_e(u) * gam_e(v) term
    # for each pair of vertices u,v \in e
    delta_e = np.array(R.sum(axis=1)).ravel() if sp.issparse(R) else R.sum(axis=1)

    for e in range(E):
        nodes_in_e = np.nonzero(R[e,:])[0]
        for u in nodes_in_e:
            for v in nodes_in_e:
                A[u,v] += (WE[e] * R[e,u] * R[e,v])/ delta_e[e]
    # create prob trans matrix by normalizing columns to sum to 1
    P_clique = A/A.sum(axis=1)[:,None]

    return P_clique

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
    


def compute_R_W_EDVW(hyperedges, edge_role_mapping, node_map, edge_map, cfg, normalized=True):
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
                    W[idx,edge_idx] = len(hyperedge)           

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
                    R[edge_idx, idx] = 1.5 + np.random.uniform(0, 1) # 1.5
                elif direction == ['From']:
                    R[edge_idx, idx] = 2 + np.random.uniform(0, 1) # 2 
                elif direction == ['To']:
                    R[edge_idx, idx] = 1 + np.random.uniform(0, 1) # 1 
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