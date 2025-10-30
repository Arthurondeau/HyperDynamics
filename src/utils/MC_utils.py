
import numpy as np
from scipy.linalg import eig
from scipy import sparse as sp
import warnings
from scipy.sparse.csgraph import connected_components
from omegaconf import DictConfig
import pandas as pd
from scipy.sparse import csr_matrix
from scipy.sparse import isspmatrix_csr
import os 

def compute_stationary_distribution(P, tol=1e-12,check_multiplicity=True):
    """
    Compute the stationary distribution of a transition matrix P.
    This gives the limit of P^n as n approaches infinity.
    
    Parameters:
    P: transition matrix (square, stochastic)
    tol: tolerance for eigenvalue comparison
    
    Returns:
    stationary: the stationary distribution (1D array)
    limit_matrix: the limit matrix P^∞ (2D array with all rows = stationary)
    """

    # Check if P is a sparse matrix and convert to dense if needed
    if sp.issparse(P):
        P = P.todense()

    # Ensure it's a NumPy array of floats
    P = np.array(P, dtype=np.float64)

    # Optional: safety checks
    if not np.all(np.isfinite(P)):
        raise ValueError("Transition matrix P contains NaNs or Infs.")
    
    # Check if P is row stochastic
    stochastic = is_row_stochastic(P)
    if not stochastic:
        raise ValueError("Transition matrix P is not row-stochastic. Each row must sum to 1.")
    
    n = P.shape[0]

    # Ensure P is square and stochastic
    if not np.allclose(P.sum(axis=1), 1.0, atol=tol):
        raise ValueError("P must be row-stochastic (rows must sum to 1)")

    # Compute left eigenvectors (transpose P)
    eigenvals, eigenvecs = eig(P.T)

    # Find all eigenvalues ≈ 1
    close_to_one = np.abs(eigenvals - 1.0) < tol
    num_close = np.sum(close_to_one)

    if num_close == 0:
        raise ValueError("No eigenvalue close to 1 found. Stationary distribution undefined.")
    elif check_multiplicity and num_close > 1:
        raise ValueError(f"Multiple eigenvalues ≈ 1 found ({num_close}). Stationary distribution may not be unique.")

    # Use the eigenvector corresponding to eigenvalue ≈ 1
    idx = np.argmin(np.abs(eigenvals - 1.0))
    stationary = np.real(eigenvecs[:, idx])

    # Normalize to get a probability distribution
    stationary = np.abs(stationary)
    stationary /= np.sum(stationary)

    # Build limit matrix with each row = stationary distribution
    limit_matrix = np.tile(stationary, (n, 1))

    return stationary, limit_matrix



def check_detailed_balance(P, stationary, tol=1e-6):
    """
    Check if the detailed balance condition is satisfied:
    π_i * P_ij = π_j * P_ji for all i, j
    
    This condition implies the Markov chain is reversible.
    
    Parameters:
    P: transition matrix
    stationary: stationary distribution
    tol: tolerance for numerical comparison
    
    Returns:
    is_balanced: boolean, True if detailed balance is satisfied
    balance_matrix: matrix showing π_i * P_ij - π_j * P_ji for all i,j
    max_violation: maximum absolute violation of detailed balance
    violations: list of (i, j, violation) tuples for significant violations
    """
    n = P.shape[0]
    balance_matrix = np.zeros((n, n))
    violations = []
    
    # Check detailed balance condition for all pairs (i,j)
    for i in range(n):
        for j in range(n):
            # Detailed balance: π_i * P_ij = π_j * P_ji
            left_side = stationary[i] * P[i, j]
            right_side = stationary[j] * P[j, i]
            violation = left_side - right_side
            balance_matrix[i, j] = violation
            
            # Record significant violations
            if abs(violation) > tol:
                violations.append((i, j, violation))
    
    max_violation = np.max(np.abs(balance_matrix))
    is_balanced = max_violation <= tol
    
    return is_balanced, balance_matrix, max_violation, violations

def analyze_detailed_balance(P, stationary, tol=1e-6, verbose=True):
    """
    Comprehensive analysis of detailed balance condition.
    
    Parameters:
    P: transition matrix
    stationary: stationary distribution
    tol: tolerance for numerical comparison
    verbose: whether to print detailed results
    
    Returns:
    analysis: dictionary with detailed balance analysis results
    """
    is_balanced, balance_matrix, max_violation, violations = check_detailed_balance(P, stationary, tol)
    
    # Additional analysis
    n = P.shape[0]
    
    # Check if matrix is symmetric (sufficient condition for detailed balance with uniform stationary)
    is_symmetric = np.allclose(P, P.T, atol=tol)
    
    # Compute the "balance ratio" matrix: (π_i * P_ij) / (π_j * P_ji) where denominators are non-zero
    balance_ratios = np.ones((n, n))
    for i in range(n):
        for j in range(n):
            denominator = stationary[j] * P[j, i]
            if abs(denominator) > tol:
                balance_ratios[i, j] = (stationary[i] * P[i, j]) / denominator
            else:
                balance_ratios[i, j] = np.inf if abs(stationary[i] * P[i, j]) > tol else 1.0
    
    # Count violations by severity
    severe_violations = [v for v in violations if abs(v[2]) > 10 * tol]
    moderate_violations = [v for v in violations if tol < abs(v[2]) <= 10 * tol]
    
    analysis = {
        'is_balanced': is_balanced,
        'max_violation': max_violation,
        'balance_matrix': balance_matrix,
        'balance_ratios': balance_ratios,
        'is_symmetric': is_symmetric,
        'total_violations': len(violations),
        'severe_violations': len(severe_violations),
        'moderate_violations': len(moderate_violations),
        'violation_details': violations
    }
    
    if verbose:
        print("=== Detailed Balance Analysis ===")
        print(f"Detailed balance satisfied: {is_balanced}")
        print(f"Maximum violation: {max_violation:.2e}")
        print(f"Min Balance Ratio: {np.min(balance_ratios):.2e}")
        print(f"Matrix is symmetric: {is_symmetric}")
        print(f"Total violations (> {tol:.0e}): {len(violations)}")
        print(f"Severe violations (> {10*tol:.0e}): {len(severe_violations)}")
        
        if violations and len(violations) <= 10:
            print("\nViolation details:")
            for i, j, viol in violations:
                print(f"  ({i},{j}): π_{i}*P_{i},{j} - π_{j}*P_{j},{i} = {viol:.6e}")
        elif len(violations) > 10:
            print(f"\nShowing first 5 violations (out of {len(violations)}):")
            for i, j, viol in violations[:5]:
                print(f"  ({i},{j}): π_{i}*P_{i},{j} - π_{j}*P_{j},{i} = {viol:.6e}")
        
        if is_balanced:
            print("\n✓ The Markov chain is REVERSIBLE (detailed balance holds)")
        else:
            print("\n✗ The Markov chain is NOT reversible (detailed balance violated)")
    
    return analysis



def analyze_detailed_balance_results_set(results_list, architecture, tol=1e-6, verbose=True):
    """
    Analyze a set of detailed balance results, each from check_detailed_balance(...).

    Parameters:
        results_list (list): Each item is a tuple:
            (is_balanced: bool, balance_matrix: np.ndarray, max_violation: float, violations: list of (i, j, diff))
        architecture (str): architecture of graph (e.g., 'hypergraph', 'clique').
        tol (float): Numerical tolerance threshold.
        verbose (bool): Whether to print detailed summary.

    Returns:
        summary (dict): Aggregated statistics.
    """
    total_violations = 0
    total_severe = 0
    total_moderate = 0
    max_violations = []
    is_balanced_flags = []
    all_violation_values = []

    for result in results_list:
        is_balanced, _, max_violation, violations = result
        is_balanced_flags.append(is_balanced)
        max_violations.append(max_violation)

        total_violations += len(violations)
        all_violation_values.extend([abs(v[2]) for v in violations])

        severe = [v for v in violations if abs(v[2]) > 10 * tol]
        moderate = [v for v in violations if tol < abs(v[2]) <= 10 * tol]
        total_severe += len(severe)
        total_moderate += len(moderate)

    num_results = len([r for r in results_list if r is not None])
    num_balanced = sum(is_balanced_flags)

    summary = {
        'architecture': architecture,
        'num_trials': num_results,
        'num_balanced': num_balanced,
        'num_unbalanced': num_results - num_balanced,
        'mean_max_violation': np.mean(max_violations) if max_violations else 0.0,
        'max_violation_overall': np.max(max_violations) if max_violations else 0.0,
        'total_violations': total_violations,
        'total_severe_violations': total_severe,
        'total_moderate_violations': total_moderate,
    }

    if verbose:
        print("=== Summary of Detailed Balance Checks ===")
        print(f"Reversible trials: {num_balanced} / {num_results}")
        print(f"Max violation (overall): {summary['max_violation_overall']:.2e}")
        print(f"Mean max violation: {summary['mean_max_violation']:.2e}")
        print(f"Total violations (> {tol:.0e}): {total_violations}")
        print(f"  - Moderate (> {tol:.0e}): {total_moderate}")
        print(f"  - Severe   (> {10*tol:.0e}): {total_severe}")

    return summary


def steps_to_stationary(P, pi_stationary, epsilon=1e-10, max_steps=1000, initial_dist=None):
    """
    Determine the number of steps needed to converge to the stationary distribution.
    
    Parameters:
    -----------
    P : numpy array
        Transition matrix (n x n)
    pi_stationary : numpy array
        Stationary distribution (must satisfy pi = pi * P)
    epsilon : float
        Convergence tolerance (default: 1e-6)
    max_steps : int
        Maximum number of steps to simulate (default: 1000)
    initial_dist : numpy array, optional
        Initial distribution. If None, uses uniform distribution.
    
    Returns:
    --------
    dict : Results containing:
        - steps_to_convergence: Number of steps to reach epsilon-convergence
        - theoretical_bound: Theoretical upper bound based on eigenvalues
        - second_eigenvalue: Second largest eigenvalue (absolute value)
        - spectral_gap: 1 - |second_eigenvalue|
        - converged: Boolean indicating if convergence was achieved
        - final_tv_distance: Final total variation distance
    """
    
    n = P.shape[0]
    
    # Validate inputs
    if not np.allclose(P.sum(axis=1), 1.0):
        raise ValueError("P must be a stochastic matrix (rows sum to 1)")
    
    if not np.allclose(pi_stationary.sum(), 1.0):
        raise ValueError("pi_stationary must be a probability distribution")
    
    if not np.allclose(pi_stationary @ P, pi_stationary):
        raise ValueError("pi_stationary must satisfy pi = pi * P")
    
    # Set initial distribution if not provided
    if initial_dist is None:
        initial_dist = np.ones(n) / n
    
    # Compute eigenvalues for theoretical analysis
    eigenvals, _ = eig(P.T)  # Transpose for left eigenvectors
    
    # Sort by absolute value (descending)
    eigenvals = eigenvals[np.argsort(np.abs(eigenvals))[::-1]]
    
    # Second largest eigenvalue (in absolute value)
    second_eigenval = eigenvals[1] if len(eigenvals) > 1 else 0
    spectral_gap = 1 - np.abs(second_eigenval)
    
    # Theoretical upper bound for convergence
    if spectral_gap > 0:
        theoretical_bound = int(np.ceil(np.log(1/epsilon) / spectral_gap))
    else:
        theoretical_bound = np.inf
    
    # Simulate convergence
    current_dist = initial_dist.copy()
    
    for step in range(1, max_steps + 1):
        # Update distribution
        current_dist = current_dist @ P
        
        # Compute total variation distance to stationary distribution
        tv_distance = 0.5 * np.sum(np.abs(current_dist - pi_stationary))
        
        # Check convergence
        if tv_distance < epsilon:
            return {
                'steps_to_convergence': step,
                'theoretical_bound': theoretical_bound,
                'second_eigenvalue': second_eigenval,
                'spectral_gap': spectral_gap,
                'converged': True,
                'final_tv_distance': tv_distance
            }
    
    # If we reach here, convergence wasn't achieved within max_steps
    return {
        'steps_to_convergence': None,
        'theoretical_bound': theoretical_bound,
        'second_eigenvalue': second_eigenval,
        'spectral_gap': spectral_gap,
        'converged': False,
        'final_tv_distance': tv_distance
    }


def check_irreducible(P):
    """
    Check if a Markov chain is irreducible.
    
    Parameters:
    -----------
    P : numpy array
        Transition matrix (n x n)
    
    Returns:
    --------
    bool : True if irreducible, False otherwise
    dict : Additional information about communicating classes
    """
    
    # Create adjacency matrix (states i->j if P[i,j] > 0)
    adjacency = (P > 0).astype(int)
    
    # Find strongly connected components
    n_components, labels = connected_components(adjacency, directed=True, connection='strong')
    
    # Chain is irreducible if there's only one strongly connected component
    is_irreducible = (n_components == 1)
    
    # Identify communicating classes
    communicating_classes = []
    for i in range(n_components):
        class_states = np.where(labels == i)[0].tolist()
        communicating_classes.append(class_states)
    
    info = {
        'is_irreducible': is_irreducible,
        'n_components': n_components,
        'communicating_classes': communicating_classes
    }
    
    return is_irreducible, info

def has_self_loop(P, tol=1e-10):
    """
    Check whether there is at least one self-loop in the Markov chain.

    Parameters:
    -----------
    P : np.ndarray
        Transition matrix (n x n)
    tol : float
        Tolerance for positivity check

    Returns:
    --------
    bool : True if any P[i, i] > tol, False otherwise
    """
    return np.all(np.diag(P) > tol) # Error in original code: np.any



def min_steps_to_convergence(P, pi, tolerance=1e-6, max_steps=10000):
    """
    Find the minimal number of steps for a Markov chain to converge to its stationary distribution.
    
    Parameters:
    -----------
    P : numpy.ndarray
        Transition matrix (n x n) where P[i,j] is the probability of transitioning from state i to state j
    pi : numpy.ndarray
        Stationary distribution (1D array of length n)
    tolerance : float, default=1e-6
        Convergence tolerance - maximum allowed difference between current and stationary distribution
    max_steps : int, default=10000
        Maximum number of steps to check before giving up
    
    Returns:
    --------
    int or None
        Minimal number of steps to reach convergence, or None if convergence not reached within max_steps
    
    Raises:
    -------
    ValueError
        If dimensions don't match or if P is not a valid transition matrix
    """
    
    # Input validation
    P = np.array(P)
    pi = np.array(pi)
    
    if P.ndim != 2 or P.shape[0] != P.shape[1]:
        raise ValueError("Transition matrix P must be square")
    
    n = P.shape[0]
    
    if len(pi) != n:
        raise ValueError("Stationary distribution pi must have same length as transition matrix dimension")
    
    if not np.allclose(np.sum(P, axis=1), 1.0):
        raise ValueError("Transition matrix rows must sum to 1")
    
    if not np.allclose(np.sum(pi), 1.0):
        raise ValueError("Stationary distribution must sum to 1")
    
    # We'll check convergence from the worst-case initial distribution
    # This is typically when we start from a single state (delta distribution)
    # We check all possible starting states and take the maximum
    
    max_steps_needed = 0
    
    for start_state in range(n):
        # Create initial distribution concentrated on start_state
        current_dist = np.zeros(n)
        current_dist[start_state] = 1.0
        
        steps = 0
        P_k = np.eye(n)  # P^0 = Identity matrix
        
        for step in range(1, max_steps + 1):
            P_k = P_k @ P  # P^k = P^(k-1) * P
            current_dist = P_k[start_state, :]  # k-step distribution starting from start_state
            
            # Check convergence using total variation distance
            # TV distance = 0.5 * ||current_dist - pi||_1
            tv_distance = 0.5 * np.sum(np.abs(current_dist - pi))
            
            if tv_distance <= tolerance:
                steps = step
                break
        else:
            # If we reach here, convergence wasn't achieved within max_steps
            return None
        
        max_steps_needed = max(max_steps_needed, steps)
    
    return max_steps_needed



def min_steps_to_convergence(P, pi, tolerance=1e-6, max_steps=10000):
    """
    Efficient sparse version using matrix powers.

    Computes the minimal number of steps k such that all rows of P^k
    are within total variation distance `tolerance` of the stationary distribution pi.

    Parameters:
        P : scipy.sparse.csr_matrix
            Row-stochastic transition matrix (n x n).
        pi : array-like
            Stationary distribution (length n).
        tolerance : float
            Convergence threshold for total variation distance.
        max_steps : int
            Maximum number of steps to check.

    Returns:
        int or None:
            Minimum number of steps to convergence, or None if not reached.
    """
    # Convert to sparse matrix if not already
    if not isspmatrix_csr(P):
        P = csr_matrix(P)

    pi = np.array(pi)
    n = P.shape[0]

    if pi.shape[0] != n:
        raise ValueError("Length of pi must match dimension of P")

    if not np.allclose(P.sum(axis=1), 1.0, atol=1e-10):
        raise ValueError("Rows of P must sum to 1")

    if not np.isclose(np.sum(pi), 1.0):
        raise ValueError("pi must sum to 1")

    P_k = P.copy()

    for step in range(1, max_steps + 1):
        # Efficient row-wise total variation distance calculation
        max_tv = 0.0
        for i in range(n):
            row = P_k.getrow(i).toarray().flatten()
            tv = 0.5 * np.sum(np.abs(row - pi))
            max_tv = max(max_tv, tv)

        if max_tv <= tolerance:
            return step

        # Update matrix power
        if step < max_steps:
            P_k = P_k @ P

    return None



def summarize_convergence_steps_to_csv(steps_list, cfg=DictConfig):
    """
    Compute summary statistics from a list of convergence steps and save to CSV.

    Parameters:
        cfg (DictConfig): Config file.
        csv_path (str): File path to save the summary CSV.

    Returns:
        summary (dict): Dictionary of computed statistics.
    """
    experiment_type = cfg.experiments.experiment_type
    architecture = cfg['experiments'][experiment_type]['architecture']
    n_trials = cfg['experiments'][experiment_type]['params']['num_trials']
    tol = cfg['experiments'][experiment_type]['params']['tol']

    csv_path = cfg['experiments'][experiment_type]['output_dir'] + '/convergence_summary.csv'
    # Ensure the output directory exists
    output_dir = os.path.dirname(csv_path)
    os.makedirs(output_dir, exist_ok=True)
    steps = np.array(steps_list)

    summary = {
        'experiment_type': experiment_type,
        'n_trials': n_trials,
        'architecture': architecture,
        'tolerance': tol,
        'count': len(steps),
        'min': int(np.min(steps)),
        'max': int(np.max(steps)),
        'mean': float(np.mean(steps)),
        'median': float(np.median(steps)),
        'std_dev': float(np.std(steps)),
        '25th_percentile': float(np.percentile(steps, 25)),
        '75th_percentile': float(np.percentile(steps, 75)),
    }

    # Save as single-row CSV
    df = pd.DataFrame([summary])
    df.to_csv(csv_path, index=False)

    return summary


def is_row_stochastic(P, tol=1e-10):
    """
    Check if a matrix is row-stochastic:
    - All entries non-negative
    - Square
    - Each row sums to 1 within tolerance
    Works for both dense and sparse matrices.
    """
    # Handle sparse matrix case
    if sp.issparse(P):
        # Check non-negativity
        if P.min() < 0:
            raise ValueError("Transition matrix P must be non-negative (all entries >= 0)")
        # Convert row sums to dense vector
        row_sums = np.array(P.sum(axis=1)).flatten()
    else:
        P = np.array(P)
        if np.any(P < 0):
            raise ValueError("Transition matrix P must be non-negative (all entries >= 0)")
        row_sums = P.sum(axis=1)

    # Check square
    if P.shape[0] != P.shape[1]:
        raise ValueError("Transition matrix P must be square")

    # Check if rows sum to 1
    return np.all(np.abs(row_sums - 1) < tol)