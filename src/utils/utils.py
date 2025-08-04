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


def random_walk_P(R:np.ndarray,W:np.ndarray) -> int:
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




def generate_connected_Em_Eo_split_from_H(H: xgi.Hypergraph, num_trials=10, ratio=0.2, seed=42):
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
        all_splits.append((Eo, Em))


    return all_splits, isolated_nodes

def random_walk_P_from_hyperedges(hyperedges, edge_role_mapping, node_map, edge_ID_mapping, cfg):
    m = len(hyperedges)
    n = len(node_map)


    R = np.zeros([m, n])
    W = np.zeros([n, m])

    if cfg.networks.dataset_name in ['senate-bills', 'senate-committees']:
        for i, hyperedge in enumerate(hyperedges):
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
    P = random_walk_P(R, W)

    return P, R, W


from collections import defaultdict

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

    return P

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

    # Normalize rows to make w row-stochastic
    row_sums = np.sum(w, axis=1, keepdims=True)
    row_sums = np.where(row_sums == 0, 1, row_sums)  # avoid division by 0
    P = w / row_sums

    return csr_matrix(P)