from statsbombpy import sb
import json
import pandas as pd
from typing import List, Tuple, Dict
from rich.console import Console
from rich.table import Table
import numpy as np
import warnings
warnings.filterwarnings("ignore")

#### UTILS ####


def print_nice_df(df, rows=5):
    console = Console()
    table = Table(show_header=True, header_style="bold magenta")
    
    # Add columns
    for col in df.columns:
        table.add_column(str(col))
        
    # Add rows
    for _, row in df.head(rows).iterrows():
        table.add_row(*[str(item) for item in row])
        
    console.print(table)
    
def load_match(data_path: int):

    # 2. Open the file in 'r' (read) mode
    with open(data_path, 'r', encoding='utf-8') as f:
        # 3. Load the data
        data = json.load(f)
    df = pd.json_normalize(data)
    print(df['team.name'])    
    return df


def create_node_maps_from_trajectories(trajectory_df):
    """
    Builds the team-specific node maps exclusively from the players 
    who successfully participated in a valid trajectory (length >= 2).
    
    Parameters:
        trajectory_df (pd.DataFrame): The output from `extract_strict_trajectories`
                                      containing the 'player_trajectory' lists.
    
    Returns:
        team_node_maps (dict): {'Team A': {'Player X': 0, ...}, ...}
        team_reverse_maps (dict): {'Team A': {0: 'Player X', ...}, ...}
    """
    unique_teams = trajectory_df['team'].unique()
    
    team_node_maps = {}
    team_reverse_maps = {}
    
    for team in unique_teams:
        # 1. Isolate the trajectories for this specific team
        team_trajs = trajectory_df[trajectory_df['team'] == team]['player_trajectory']
        
        # 2. Flatten all the lists into one giant set of unique players
        team_players = set()
        for traj in team_trajs:
            team_players.update(traj)
            
        # 3. Sort alphabetically for reproducible matrix indices
        team_players = sorted(list(team_players))
        
        print(f"[INFO] {team}: Found {len(team_players)} structurally connected players.")
        
        # 4. Create the isolated 0 to N-1 dictionaries
        node_map = {player_name: idx for idx, player_name in enumerate(team_players)}
        reverse_map = {idx: player_name for player_name, idx in node_map.items()}
        
        team_node_maps[team] = node_map
        team_reverse_maps[team] = reverse_map
        
    return team_node_maps, team_reverse_maps


#########

def extract_strict_trajectories(df):
    """
    Extracts strictly uninterrupted ball-handling trajectories.
    Breaks the sequence INSTANTLY if the opposing team touches the ball,
    or if the possession ID changes.
    """
    # 1. Sort the ENTIRE game chronologically
    df = df.sort_values('index').reset_index(drop=True)
    
    # 2. Define events that constitute physical control or interaction
    on_ball_events = [
        'Pass', 'Carry', 'Dribble', 'Recovery', 
        'Clearance', 'Shot', 'Miscontrol', 'Dispossessed', 
        'Ball Receipt*', 'Interception', 'Block', 'Duel'
    ]
    
    active_df = df[df['type.name'].isin(on_ball_events)].copy()
    
    trajectories = []
    
    current_trajectory = []
    current_team = None
    current_possession = None
    current_event_type = []
    
    # 3. Iterate through events one by one (The state machine approach)
    for idx, row in active_df.iterrows():
        player = row['player.name']
        team = row['team.name']
        possession = row['possession']
        event_type = row['type.name']
        
        # Skip if player is missing (e.g., some edge-case defensive events)
        if pd.isna(player):
            continue
            
        # CONDITION A: Is the sequence broken?
        # The sequence breaks if the possession ID changes, OR if the team changes
        if team != current_team or possession != current_possession:
            # Save the old trajectory if it's long enough
            if current_trajectory and len(current_trajectory) >= 2:
                trajectories.append({
                    'possession_id': current_possession,
                    'team': current_team,
                    'sequence_length': len(current_trajectory),
                    'player_trajectory': current_trajectory,
                    'event_type_trajectory': current_event_type,
                })
            
            # Start a new trajectory
            current_trajectory = [player]
            current_team = team
            current_possession = possession
            current_event_type = [event_type]
            
        # CONDITION B: The sequence continues
        else:
            # Continuous Deduplication (prevent self-loops)
            if player != current_trajectory[-1]:
                current_trajectory.append(player)
                current_event_type.append(event_type)
                
    # Don't forget to save the very last trajectory in the game
    if current_trajectory and len(current_trajectory) >= 2:
        trajectories.append({
            'possession_id': current_possession,
            'team': current_team,
            'sequence_length': len(current_trajectory),
            'player_trajectory': current_trajectory,
            'event_type_trajectory': current_event_type,
        })

    return pd.DataFrame(trajectories)


def extracting_passes_trajectories(df: pd.DataFrame):


    # 1. Filter strictly for 'Pass' events'
    passes_df = df[df['type.name'] == 'Pass'].copy()

    # 2. Keep only the columns necessary for the random walk
    cols_to_keep = [
        'index', 'possession', 'possession_team.name', 'team.name',
        'player.name', 'pass.recipient.name', 
        'location', 'pass.end_location', 'pass.outcome.name'
    ]
    passes_df = passes_df[[c for c in cols_to_keep if c in passes_df.columns]]

    # Extract the Trajectories (PER TEAM)
    trajectories = []

    # CRITICAL FIX: Group by BOTH possession ID and the team making the pass
    for (possession_id, passing_team), possession_group in passes_df.groupby(['possession', 'team.name']):
        
        # Ensure passes are in exact chronological order
        possession_group = possession_group.sort_values('index')
        
        # Keep only completed passes
        if 'pass.outcome.name' in possession_group.columns:
            completed_passes = possession_group[possession_group['pass.outcome.name'].isna()]
        else:
            completed_passes = possession_group
            
        # If the possession has less than 2 completed passes, it's not a group interaction
        if len(completed_passes) < 2:
            continue
            
        sequence_of_players = completed_passes['player.name'].tolist()
        final_recipient = completed_passes['pass.recipient.name'].iloc[-1]
        
        if pd.notna(final_recipient):
            sequence_of_players.append(final_recipient)
            
        trajectories.append({
            'possession_id': possession_id,
            'team': passing_team,  # Now strictly bound to the grouped team
            'sequence_length': len(sequence_of_players),
            'player_trajectory': sequence_of_players,
            'start_locations': completed_passes['location'].tolist()
        })

    # Convert to DataFrame
    trajectory_df = pd.DataFrame(trajectories)

    print(f"Extracted {len(trajectory_df)} multi-pass trajectories.")
    print(trajectory_df[['possession_id', 'team', 'sequence_length']].head())

    # Look at the actual random walk of players for the first trajectory
    print("\nFirst Trajectory (Random Walk):")
    print(" -> ".join(trajectory_df['player_trajectory'].iloc[0]))

    return trajectory_df


##### BUILDING EMPIRICAL TRANSITION MATRICES ##### 
def enforce_global_core_set(C_tensor):
    """
    Identifies the core set of active nodes at the maximum lag time
    and retroactively restricts all lower lag time matrices to this exact set.
    
    Parameters:
        C_tensor (np.ndarray): Tensor of shape (K, N, N) containing count matrices.
        
    Returns:
        np.ndarray: Sliced tensor of shape (K, M, M) where M is the core set size.
        np.ndarray: The integer IDs of the core players who survived.
    """
    K, N, _ = C_tensor.shape
    
    # 1. Look strictly at the maximum lag time (the last matrix in the tensor)
    C_max_lag = C_tensor[-1]
    
    # 2. Identify players active at this maximum lag (must have both inbound & outbound)
    out_degrees = C_max_lag.sum(axis=1)
    in_degrees = C_max_lag.sum(axis=0)
    
    core_indices = np.where((out_degrees > 0) & (in_degrees > 0))[0]
    print('core_indices',core_indices)
    M = len(core_indices)
    
    if M == 0:
        raise ValueError(f"[FATAL] No nodes are active at the maximum lag time (K={K}). "
                         "The empirical network has completely dissolved.")
        
    print(f"[INFO] Global Core Set identified: {M} out of {N} original nodes survive at lag K={K}.")
    print(f"[INFO] Retroactively applying {M}x{M} state space to all lower lag times.")
    
    # 3. Slice ALL matrices in the tensor to this exact core set
    # np.ix_ creates a meshgrid to safely slice rows and columns simultaneously
    C_tensor_core = np.stack([
        C[np.ix_(core_indices, core_indices)] for C in C_tensor
    ])
    
    return C_tensor_core, core_indices

def build_empirical_transition_matrices_per_team(trajectory_df, team_node_maps, K):
    unique_teams = trajectory_df['team'].unique()
    team_raw_traj = {team: [] for team in unique_teams}

    ## Store the converted trajectories for each team
    for traj, team in zip(trajectory_df['player_trajectory'], trajectory_df['team']):
        if len(traj) >= 2:
            current_node_map = team_node_maps[team] 
            int_traj = np.array([current_node_map[player] for player in traj], dtype=np.int32)
            team_raw_traj[team].append(int_traj)

    team_propagators = {}
    team_masks = {} 

    for team in unique_teams:
        raw_traj = team_raw_traj[team]
        current_node_map = team_node_maps[team]
        N = len(current_node_map)
        
        estimators_list = np.zeros((K, N, N), dtype=np.float64) # list of propagators for each 'lagtime'
        masks_list = np.zeros((K, N), dtype=bool) 
        
        for lagtime in range(1, K + 1):
            all_starts = []
            all_targets = []
            
            for traj in raw_traj:
                if len(traj) > lagtime:
                    all_starts.append(traj[:-lagtime])
                    all_targets.append(traj[lagtime:])
                    
            if not all_starts:
                break
                
            starts_arr = np.concatenate(all_starts)
            targets_arr = np.concatenate(all_targets)
            
            flat_indices = starts_arr * N + targets_arr
            C_flat = np.bincount(flat_indices, minlength=N * N)
            C = C_flat.reshape((N, N)).astype(np.float64)
            
            row_sums = C.sum(axis=1, keepdims=True)
            
            with np.errstate(divide='ignore', invalid='ignore'):
                P = np.where(row_sums > 0, C / row_sums, 0.0)
                
            estimators_list[lagtime - 1] = P
            
            masks_list[lagtime - 1] = (row_sums.flatten() > 0)
            
        team_propagators[team] = estimators_list
        team_masks[team] = masks_list 

    return team_propagators, team_masks



#### FULL PIPELINE #### 

"""
Soft-Membership Hyperedge HMM
==============================
Learns hyperedge structure H (|V| x K) and transition matrix T (K x K)
from observed passing trajectories via Baum-Welch EM.

Parameters learned: theta = {T, H}
S and B are deterministically computed from H.

Null model: P_null = SB (clique projection, zero free parameters)
Test statistic: Lambda = L_HMM - L_null
"""

import numpy as np
from scipy.special import softmax
from typing import List, Tuple, Dict
import warnings
warnings.filterwarnings("ignore")


# ─────────────────────────────────────────────────────────────────────────────
# 1. STRUCTURAL MATRICES FROM SOFT H
# ─────────────────────────────────────────────────────────────────────────────

def compute_S_B(H: np.ndarray, eps: float = 1e-10) -> Tuple[np.ndarray, np.ndarray]:
    """
    Compute switch matrix S (|V| x K) and emission matrix B (K x |V|)
    deterministically from soft membership matrix H (|V| x K).

    S_{v,e} = H_{v,e} / sum_e' H_{v,e'}   (row-normalized: dist over edges given vertex)
    B_{e,v} = H_{v,e} / sum_v' H_{v',e}   (col-normalized: dist over vertices given edge)

    Both are row-stochastic in their respective senses.
    """
    # S: |V| x K  — for each vertex, distribution over hyperedges
    row_sums = H.sum(axis=1, keepdims=True) + eps          # |V| x 1
    S = H / row_sums                                        # |V| x K

    # B: K x |V|  — for each hyperedge, distribution over vertices
    col_sums = H.sum(axis=0, keepdims=True) + eps          # 1 x K
    B = (H / col_sums).T                                   # K x |V|

    return S, B


def compute_null_transition_old(S: np.ndarray, B: np.ndarray) -> np.ndarray:
    """
    Null model: P_null = S @ B  (|V| x |V|)
    Weighted clique random walk — zero free parameters.
    Row-stochastic by construction.
    """
    P_null = S @ B                                          # |V| x |V|
    # Re-normalize rows for numerical safety
    row_sums = P_null.sum(axis=1, keepdims=True) + 1e-10
    return P_null / row_sums


def compute_null_transition(S: np.ndarray, B: np.ndarray, T: np.ndarray) -> np.ndarray:
    """
    Null model: Projects the HMM into a memoryless state by preserving 
    the global marginal frequencies of the hyperedges (the stationary distribution of T), 
    while destroying the row-dependence (memory).
    
    This evaluates the routing dynamics against a 'weighted clique graph'.
    """
    eps = 1e-10
    
    # 1. Extract the marginal frequencies (stationary distribution) of the groups
    # Solve pi * T = pi  =>  T^T * pi = pi
    evals, evecs = np.linalg.eig(T.T)
    
    # Find the eigenvector corresponding to eigenvalue 1
    idx = np.argmin(np.abs(evals - 1.0))
    pi = np.real(evecs[:, idx])
    
    # Ensure pi is positive and normalize to a valid probability distribution
    pi = np.maximum(pi, 0)
    pi /= pi.sum() + eps  # Shape: (K,)
    
    # 2. Create the memoryless transition kernel
    # The walker chooses the next hyperedge based on their local membership (S),
    # weighted by the global popularity of that hyperedge (pi).
    phi_unnorm = S * pi[np.newaxis, :]                     # (|V| x K)
    row_sums = phi_unnorm.sum(axis=1, keepdims=True) + eps
    phi_null = phi_unnorm / row_sums                       # Row-stochastic
    
    # 3. Emit to the next vertex
    P_null = phi_null @ B                                  # (|V| x |V|)
    
    # Re-normalize for numerical safety
    P_null /= P_null.sum(axis=1, keepdims=True) + eps
    
    return P_null

# ─────────────────────────────────────────────────────────────────────────────
# 2. FORWARD-BACKWARD ALGORITHM
# ─────────────────────────────────────────────────────────────────────────────

def forward(
    traj: List[int],
    S: np.ndarray,
    B: np.ndarray,
    T: np.ndarray,
    eps: float = 1e-10
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Forward algorithm.

    alpha_t(e) = P(v_2, ..., v_t, e_t = e | v_1)

    Initialization:
        alpha_1(e) = S[v_1, e]

    Recursion:
        alpha_{t+1}(e) = B[e, v_{t+1}] * sum_{e'} alpha_t(e') *
                         [T[e',e] * H[v_t, e] / sum_ẽ T[e',ẽ] * H[v_t, ẽ]]

    Note: H enters through the locally normalized phi kernel.
    Since S = H / row_sums, we use S directly for the local normalization.

    Returns:
        alpha: (T, K) scaled forward variables
        log_scales: (T,) log of scaling factors for numerical stability
    """
    T_len = len(traj)
    K = S.shape[1]

    alpha = np.zeros((T_len, K))
    log_scales = np.zeros(T_len)

    # Initialization
    v0 = traj[0]
    alpha[0] = S[v0]                                       # (K,)
    scale = alpha[0].sum() + eps
    alpha[0] /= scale
    log_scales[0] = np.log(scale)

    # Recursion
    for t in range(T_len - 1):
        v_curr = traj[t]
        v_next = traj[t + 1]

        # Locally normalized phi kernel: (K_prev, K_next)
        # phi[e', e] = T[e',e] * S[v_curr, e] / sum_ẽ T[e',ẽ] * S[v_curr, ẽ]
        # Using S[v_curr] as the local mask (soft membership at current vertex)
        local_mask = S[v_curr]                             # (K,)
        phi_unnorm = T * local_mask[np.newaxis, :]         # (K, K): T[e',e] * S[v,e]
        phi_denom = phi_unnorm.sum(axis=1, keepdims=True) + eps
        phi = phi_unnorm / phi_denom                       # (K, K) row-stochastic

        # Propagate: alpha_{t+1}(e) = B[e, v_next] * sum_{e'} alpha_t(e') * phi[e',e]
        alpha_new = B[:, v_next] * (alpha[t] @ phi)        # (K,)

        scale = alpha_new.sum() + eps
        alpha[t + 1] = alpha_new / scale
        log_scales[t + 1] = np.log(scale)

    return alpha, log_scales


def backward(
    traj: List[int],
    S: np.ndarray,
    B: np.ndarray,
    T: np.ndarray,
    eps: float = 1e-10
) -> np.ndarray:
    """
    Backward algorithm.

    beta_t(e) = P(v_{t+1}, ..., v_T | e_t = e, v_t)

    Initialization:
        beta_T(e) = 1

    Recursion:
        beta_t(e') = sum_e phi[e',e] * B[e, v_{t+1}] * beta_{t+1}(e)

    Returns:
        beta: (T, K) scaled backward variables
    """
    T_len = len(traj)
    K = S.shape[1]

    beta = np.zeros((T_len, K))
    beta[-1] = 1.0

    for t in range(T_len - 2, -1, -1):
        v_curr = traj[t]
        v_next = traj[t + 1]

        local_mask = S[v_curr]                             # (K,)
        phi_unnorm = T * local_mask[np.newaxis, :]         # (K, K)
        phi_denom = phi_unnorm.sum(axis=1, keepdims=True) + eps
        phi = phi_unnorm / phi_denom                       # (K, K)

        # beta_t(e') = sum_e phi[e',e] * B[e, v_next] * beta_{t+1}(e)
        beta[t] = phi @ (B[:, v_next] * beta[t + 1])      # (K,)

        scale = beta[t].sum() + eps
        beta[t] /= scale

    return beta


def compute_posteriors(
    alpha: np.ndarray,
    beta: np.ndarray,
    traj: List[int],
    S: np.ndarray,
    B: np.ndarray,
    T: np.ndarray,
    eps: float = 1e-10
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Compute:
        gamma_t(e)     = P(e_t = e | V_{1:T})          shape (T, K)
        xi_t(e', e)    = P(e_t=e', e_{t+1}=e | V_{1:T}) shape (T-1, K, K)
    """
    T_len = len(traj)
    K = S.shape[1]

    # gamma
    gamma = alpha * beta                                   # (T, K)
    gamma /= gamma.sum(axis=1, keepdims=True) + eps

    # xi
    xi = np.zeros((T_len - 1, K, K))
    for t in range(T_len - 1):
        v_curr = traj[t]
        v_next = traj[t + 1]

        local_mask = S[v_curr]
        phi_unnorm = T * local_mask[np.newaxis, :]
        phi_denom = phi_unnorm.sum(axis=1, keepdims=True) + eps
        phi = phi_unnorm / phi_denom                       # (K, K)

        # xi[t, e', e] = alpha[t,e'] * phi[e',e] * B[e,v_next] * beta[t+1,e]
        xi[t] = (alpha[t, :, np.newaxis]
                 * phi
                 * (B[:, v_next] * beta[t + 1])[np.newaxis, :])
        xi[t] /= xi[t].sum() + eps

    return gamma, xi


# ─────────────────────────────────────────────────────────────────────────────
# 3. LOG-LIKELIHOOD COMPUTATION
# ─────────────────────────────────────────────────────────────────────────────

def log_likelihood_hmm(
    trajectories: List[List[int]],
    S: np.ndarray,
    B: np.ndarray,
    T: np.ndarray
) -> float:
    """Normalized HMM log-likelihood across all trajectories."""
    total_ll = 0.0
    total_steps = 0
    for traj in trajectories:
        if len(traj) < 2:
            continue
        _, log_scales = forward(traj, S, B, T)
        total_ll += log_scales.sum()
        total_steps += len(traj) - 1
    return total_ll / max(total_steps, 1)


def log_likelihood_null(
    trajectories: List[List[int]],
    P_null: np.ndarray,
    eps: float = 1e-10
) -> float:
    """Normalized null model log-likelihood across all trajectories."""
    total_ll = 0.0
    total_steps = 0
    for traj in trajectories:
        for t in range(len(traj) - 1):
            v, w = traj[t], traj[t + 1]
            total_ll += np.log(P_null[v, w] + eps)
            total_steps += 1
    return total_ll / max(total_steps, 1)


# ─────────────────────────────────────────────────────────────────────────────
# 4. ENTROPY REGULARIZATION
# ─────────────────────────────────────────────────────────────────────────────

def h_entropy(H: np.ndarray, eps: float = 1e-10) -> float:
    """
    Row-entropy of the normalized H matrix (= S matrix).

    S[v,e] = H[v,e] / sum_e H[v,e]  is a distribution over hyperedges per player.

    High entropy = player spreads weight uniformly over all K hyperedges
                   (no meaningful structure, likely overfit)
    Low entropy  = player concentrates weight on a few hyperedges
                   (structured, interpretable memberships)

    Returns the mean entropy across all players:
        H_entropy = (1/V) * sum_v [ - sum_e S[v,e] * log S[v,e] ]

    Bounded in [0, log(K)].
    """
    row_sums = H.sum(axis=1, keepdims=True) + eps
    S = H / row_sums                                       # (V, K) row-normalized
    entropy = -np.sum(S * np.log(S + eps), axis=1)        # (V,) per-player entropy
    return float(entropy.mean())


def regularized_ll(
    ll_hmm: float,
    H: np.ndarray,
    lam: float,
    eps: float = 1e-10
) -> float:
    """
    Regularized log-likelihood:
        L_reg = L_HMM - lambda * H_entropy(H)

    The entropy penalty discourages H from spreading membership weights
    uniformly across all K hyperedges as K grows. This creates a natural
    elbow in the regularized likelihood curve, enabling principled K selection.

    lambda = 0   : no regularization, reverts to plain L_HMM
    lambda > 0   : penalizes diffuse memberships, favors structured H
    """
    return ll_hmm - lam * h_entropy(H, eps=eps)


# ─────────────────────────────────────────────────────────────────────────────
# 5. EM (BAUM-WELCH) LEARNING
# ─────────────────────────────────────────────────────────────────────────────

def m_step_T(
    all_xi: List[np.ndarray],
    eps: float = 1e-10
) -> np.ndarray:
    """
    Closed-form M-step update for T.
    T[e', e] proportional to sum over all trajectories and timesteps of xi_t(e',e).
    """
    # Use np.add.reduce to avoid Python's built-in sum() starting from int 0
    xi_sums = [xi.sum(axis=0) for xi in all_xi if xi is not None]
    if len(xi_sums) == 0:
        raise ValueError("No valid xi arrays found — all trajectories have length < 2.")
    T_new = np.add.reduce(xi_sums)                        # (K, K)
    T_new /= T_new.sum(axis=1, keepdims=True) + eps
    return T_new


def m_step_H_gradient(
    H: np.ndarray,
    trajectories: List[List[int]],
    all_gamma: List[np.ndarray],
    all_xi: List[np.ndarray],
    T: np.ndarray,
    lr: float = 0.01,
    eps: float = 1e-10
) -> np.ndarray:
    """
    Gradient-based M-step update for H (continuous, in [0,1]).

    H enters non-linearly through S and B, so no closed-form exists.
    We compute the gradient of the expected complete-data log-likelihood
    w.r.t. H and take a projected gradient step.

    The gradient has two contributions:
        dL/dH from B (emission): how well each hyperedge emits the right vertex
        dL/dH from S (transition): how well each hyperedge attracts the walker
    """
    V, K = H.shape
    grad = np.zeros_like(H)

    col_sums = H.sum(axis=0, keepdims=True) + eps          # 1 x K
    row_sums = H.sum(axis=1, keepdims=True) + eps          # V x 1

    for traj_idx, traj in enumerate(trajectories):
        if len(traj) < 2:
            continue
        gamma = all_gamma[traj_idx]                        # (T, K)
        xi    = all_xi[traj_idx]                           # (T-1, K, K)

        for t in range(len(traj) - 1):
            v_curr = traj[t]
            v_next = traj[t + 1]

            # ── Emission gradient (B term) ──────────────────────────────────
            for e in range(K):
                b_ev = H[v_next, e] / col_sums[0, e]
                grad[v_next, e] += gamma[t + 1, e] * (
                    1.0 / col_sums[0, e] - b_ev / col_sums[0, e]
                )

            # ── Switch gradient (S term) ────────────────────────────────────
            xi_sum_e = xi[t].sum(axis=1)
            for e_prime in range(K):
                grad[v_curr, e_prime] += xi_sum_e[e_prime] * (
                    1.0 / row_sums[v_curr, 0]
                    - H[v_curr, e_prime] / (row_sums[v_curr, 0] ** 2)
                )

    # Projected gradient step: clip to [eps, inf), re-normalize columns
    H_new = H + lr * grad
    H_new = np.clip(H_new, eps, None)
    H_new /= H_new.sum(axis=0, keepdims=True) + eps
    H_new *= V
    return H_new


def baum_welch(
    trajectories: List[List[int]],
    n_vertices: int,
    K: int,
    n_iter: int = 50,
    lr_H: float = 0.05,
    tol: float = 1e-4,
    lam: float = 0.1,
    seed: int = 42,
    verbose: bool = True
) -> Dict:
    """
    Full EM (Baum-Welch) learning of theta = {T, H}.

    H is continuous in (0, inf) — weighted incidence matrix.
    S and B are derived from H by row/column normalization.
    T is continuous row-stochastic.

    The convergence criterion uses the regularized likelihood:
        L_reg = L_HMM - lam * H_entropy(H)
    This penalizes diffuse membership distributions as K grows,
    creating a natural elbow in the K selection curve.

    Args:
        trajectories : list of vertex index sequences
        n_vertices   : |V|
        K            : number of hyperedges (hyperparameter)
        n_iter       : max EM iterations
        lr_H         : learning rate for H gradient step
        tol          : convergence tolerance on regularized LL
        lam          : entropy penalty weight (0 = no regularization)
        seed         : random seed
    """
    rng = np.random.default_rng(seed)

    # ── Initialization ───────────────────────────────────────────────────────
    H = rng.dirichlet(np.ones(K), size=n_vertices)        # (V, K)
    H *= n_vertices

    T = rng.dirichlet(np.ones(K), size=K)                 # (K, K)

    ll_history = []
    prev_ll    = -np.inf

    for iteration in range(n_iter):

        S, B = compute_S_B(H)

        # ── E-step ───────────────────────────────────────────────────────────
        all_gamma, all_xi = [], []
        for traj in trajectories:
            if len(traj) < 2:
                all_gamma.append(None)
                all_xi.append(None)
                continue
            alpha, log_scales = forward(traj, S, B, T)
            beta  = backward(traj, S, B, T)
            gamma, xi = compute_posteriors(alpha, beta, traj, S, B, T)
            all_gamma.append(gamma)
            all_xi.append(xi)

        valid_xi    = [xi for xi in all_xi    if xi is not None]
        valid_gamma = [g  for g  in all_gamma if g  is not None]
        valid_trajs = [t  for t  in trajectories if len(t) >= 2]

        # ── M-step T: closed-form ─────────────────────────────────────────────
        T = m_step_T(valid_xi)

        # ── M-step H: gradient step ───────────────────────────────────────────
        H = m_step_H_gradient(H, valid_trajs, valid_gamma, valid_xi, T, lr=lr_H)

        S, B = compute_S_B(H)

        # ── Log-likelihood ────────────────────────────────────────────────────
        ll = log_likelihood_hmm(valid_trajs, S, B, T)
        ll_history.append(ll)

        ent = h_entropy(H)
        ll_reg = ll - lam * ent
        if verbose:
            print(f"  Iter {iteration+1:3d} | LL={ll:.4f}  "
                  f"entropy={ent:.4f}  LL_reg={ll_reg:.4f}")

        if abs(ll_reg - prev_ll) < tol:
            if verbose:
                print(f"  Converged at iteration {iteration+1}")
            break
        prev_ll = ll_reg

    # ── Final null model ─────────────────────────────────────────────────────
    P_null  = compute_null_transition(S, B, T)
    ll_null = log_likelihood_null(valid_trajs, P_null)
    Lambda  = ll - ll_null
    ent     = h_entropy(H)
    ll_reg  = ll - lam * ent

    return {
        "T":          T,
        "H":          H,
        "S":          S,
        "B":          B,
        "P_null":     P_null,
        "ll_hmm":     ll,
        "ll_null":    ll_null,
        "Lambda":     Lambda,
        "ll_reg":     ll_reg,
        "entropy_H":  ent,
        "ll_history": ll_history,
    }


# ─────────────────────────────────────────────────────────────────────────────
# 6. MODEL SELECTION WITH K-FOLD CV + ENTROPY REGULARIZATION
# ─────────────────────────────────────────────────────────────────────────────

def select_K(
    trajectories: List[List[int]],
    n_vertices: int,
    K_range: List[int],
    n_iter: int = 50,
    lr_H: float = 0.05,
    lam: float = 0.1,
    seed: int = 42,
    verbose: bool = True
) -> Dict:
    """
    Run Baum-Welch for each K in K_range and select the best by:
        1. Lambda = L_HMM - L_null  (primary criterion)
        2. BIC-penalized likelihood  (to penalize K^2 parameters of T)

    BIC penalty: (K^2 + V*K) * log(total_steps) / total_steps
    """
    total_steps = sum(len(t) - 1 for t in trajectories if len(t) >= 2)
    results = {}

    for K in K_range:
        if verbose:
            print(f"\n{'='*50}")
            print(f"  Fitting K = {K} hyperedges")
            print(f"{'='*50}")

        res = baum_welch(
            trajectories, n_vertices, K,
            n_iter=n_iter, lr_H=lr_H, lam=lam,
            seed=seed, verbose=verbose
        )

        # BIC penalty: K^2 params for T, V*K params for H
        n_params = K ** 2 + n_vertices * K
        bic_penalty = n_params * np.log(total_steps) / total_steps
        res["bic"] = res["ll_hmm"] - bic_penalty
        res["K"] = K

        results[K] = res

        if verbose:
            print(f"  Lambda = {res['Lambda']:.4f} | "
                  f"LL_HMM = {res['ll_hmm']:.4f} | "
                  f"LL_null = {res['ll_null']:.4f} | "
                  f"BIC = {res['bic']:.4f}")

    best_K_lambda = max(results, key=lambda k: results[k]["Lambda"])
    best_K_bic = max(results, key=lambda k: results[k]["bic"])

    return {
        "results": results,
        "best_K_lambda": best_K_lambda,
        "best_K_bic": best_K_bic,
    }


# ─────────────────────────────────────────────────────────────────────────────
# 7. MAIN ENTRY POINT (NO TRAIN/TEST)
# ─────────────────────────────────────────────────────────────────────────────

def run_hyperedge_hmm(
    passes_trajectories,
    node_map: Dict,
    K_range: List[int] = None,
    n_iter: int = 50,
    lr_H: float = 0.05,
    seed: int = 42,
    verbose: bool = True
):
    """
    Full pipeline:
        1. Convert trajectories to integer index sequences
        2. Run model selection over K
        3. Report best hyperedge configuration and Lambda score

    Args:
        passes_trajectories : list of trajectories (player id sequences)
        node_map            : dict mapping player_id -> vertex index
        K_range             : list of K values to try (default: 2 to 8)
        n_iter              : max EM iterations per K
        lr_H                : learning rate for H
        min_members         : minimum players per hyperedge
    """
    if K_range is None:
        K_range = list(range(2, 9))

    n_vertices = len(node_map)

    # Handle DataFrame input — extract player_trajectory column
    import pandas as pd
    if isinstance(passes_trajectories, pd.DataFrame):
        raw_trajectories = passes_trajectories['player_trajectory'].tolist()
    else:
        raw_trajectories = passes_trajectories

    # Convert player id sequences to integer index sequences
    trajectories = []
    skipped = 0
    for traj in raw_trajectories:
        idx_traj = []
        valid = True
        for player_id in traj:
            if player_id not in node_map:
                valid = False
                skipped += 1
                break
            idx_traj.append(node_map[player_id])
        if valid and len(idx_traj) >= 2:
            trajectories.append(idx_traj)

    if verbose:
        if skipped > 0:
            print(f"Skipped {skipped} trajectories containing unknown player ids")
        print(f"Loaded {len(trajectories)} valid trajectories")
        print(f"Number of vertices (players): {n_vertices}")
        print(f"Testing K in {K_range}")

    # Run model selection
    selection = select_K(
        trajectories, n_vertices, K_range,
        n_iter=n_iter, lr_H=lr_H,
        seed=seed, verbose=verbose
    )

    # Report
    best_K = selection["best_K_lambda"]
    best = selection["results"][best_K]

    print(f"\n{'='*50}")
    print(f"  BEST K = {best_K} (by Lambda)")
    print(f"  Lambda   = {best['Lambda']:.4f}")
    print(f"  LL_HMM   = {best['ll_hmm']:.4f}")
    print(f"  LL_null  = {best['ll_null']:.4f}")
    print(f"{'='*50}\n")

    return selection

# ─────────────────────────────────────────────────────────────────────────────
# 8. TRAIN / TEST EVALUATION
# ─────────────────────────────────────────────────────────────────────────────

def evaluate_on_test(
    test_trajectories: List[List[int]],
    S: np.ndarray,
    B: np.ndarray,
    T: np.ndarray,
    P_null: np.ndarray,
) -> Dict:
    """
    Evaluate a fitted model (S, B, T) on held-out test trajectories.
    No parameters are updated — pure evaluation.

    Returns:
        dict with ll_hmm_test, ll_null_test, Lambda_test
    """
    ll_hmm_test  = log_likelihood_hmm(test_trajectories, S, B, T)
    ll_null_test = log_likelihood_null(test_trajectories, P_null)
    return {
        "ll_hmm_test":  ll_hmm_test,
        "ll_null_test": ll_null_test,
        "Lambda_test":  ll_hmm_test - ll_null_test,
    }


def select_K_with_test(
    trajectories: List[List[int]],
    n_vertices: int,
    K_range: List[int],
    test_ratio: float = 0.2,
    n_iter: int = 50,
    lr_H: float = 0.05,
    seed: int = 42,
    verbose: bool = True,
) -> Dict:
    """
    Train/test version of select_K.

    Splits trajectories into train (1 - test_ratio) and test (test_ratio),
    fits each K on train, evaluates on test.

    Metrics reported:
        Train : Lambda_train, LL_HMM_train, LL_null_train, BIC
        Test  : Lambda_test,  LL_HMM_test,  LL_null_test

    Model selection criteria:
        best_K_lambda_test : highest Lambda on test set (generalisation)
        best_K_bic         : highest BIC on train set   (penalised complexity)
    """
    rng = np.random.default_rng(seed)

    # ── Split ────────────────────────────────────────────────────────────────
    indices   = np.arange(len(trajectories))
    rng.shuffle(indices)
    n_test    = max(1, int(len(trajectories) * test_ratio))
    test_idx  = indices[:n_test]
    train_idx = indices[n_test:]

    train_trajs = [trajectories[i] for i in train_idx]
    test_trajs  = [trajectories[i] for i in test_idx]

    total_train_steps = sum(len(t) - 1 for t in train_trajs if len(t) >= 2)

    if verbose:
        print(f"\nTrain/test split: {len(train_trajs)} train / "
              f"{len(test_trajs)} test trajectories  "
              f"(test_ratio={test_ratio})")

    results = {}

    for K in K_range:
        if verbose:
            print(f"\n{'='*50}")
            print(f"  Fitting K = {K} hyperedges")
            print(f"{'='*50}")

        # ── Train ─────────────────────────────────────────────────────────────
        res = baum_welch(
            train_trajs, n_vertices, K,
            n_iter=n_iter, lr_H=lr_H, lam=lam,
            seed=seed, verbose=verbose
        )

        # BIC on train
        n_params    = K ** 2 + n_vertices * K
        bic_penalty = n_params * np.log(total_train_steps) / total_train_steps
        res["bic"]  = res["ll_hmm"] - bic_penalty
        res["K"]    = K

        # ── Test ──────────────────────────────────────────────────────────────
        test_metrics = evaluate_on_test(
            test_trajs, res["S"], res["B"], res["T"], res["P_null"]
        )
        res.update(test_metrics)

        results[K] = res

        if verbose:
            print(f"  TRAIN | Lambda={res['Lambda']:.4f}  "
                  f"LL_HMM={res['ll_hmm']:.4f}  "
                  f"LL_null={res['ll_null']:.4f}  "
                  f"BIC={res['bic']:.4f}")
            print(f"  TEST  | Lambda={res['Lambda_test']:.4f}  "
                  f"LL_HMM={res['ll_hmm_test']:.4f}  "
                  f"LL_null={res['ll_null_test']:.4f}")

    best_K_lambda_train = max(results, key=lambda k: results[k]["Lambda"])
    # Select K by argmax TEST LL — not Lambda (Lambda is monotone in K)
    best_K_test_ll      = max(results, key=lambda k: results[k]["ll_hmm_test"])
    best_K_lambda_test  = max(results, key=lambda k: results[k]["Lambda_test"])
    best_K_bic          = max(results, key=lambda k: results[k]["bic"])

    return {
        "results":              results,
        "best_K_lambda_train":  best_K_lambda_train,
        "best_K_lambda_test":   best_K_lambda_test,
        "best_K_test_ll":       best_K_test_ll,
        "best_K_bic":           best_K_bic,
        # PRIMARY selection key: argmax test LL
        "best_K_lambda":        best_K_test_ll,
        "n_train":              len(train_trajs),
        "n_test":               len(test_trajs),
    }


def kfold_select_K(
    trajectories: List[List[int]],
    n_vertices: int,
    K_range: List[int],
    n_folds: int = 5,
    n_iter: int = 50,
    lr_H: float = 0.05,
    lam: float = 0.1,
    seed: int = 42,
    verbose: bool = True,
) -> Dict:
    """
    K-fold cross-validation for K selection.

    For each K, fits on (n_folds-1) folds, evaluates on the held-out fold.
    Reports mean and std of:
        - L_HMM_test     : raw test likelihood
        - L_reg_test     : regularized test likelihood (primary criterion)
        - Lambda_test    : log-odds vs null on test set
        - entropy_H      : mean row-entropy of H (sparsity measure)

    K* = argmax mean L_reg_test — this peaks because entropy penalty
    grows with K (diffuse H) while L_HMM gain diminishes.
    """
    rng = np.random.default_rng(seed)
    indices = np.arange(len(trajectories))
    rng.shuffle(indices)
    folds = np.array_split(indices, n_folds)

    results = {}

    for K in K_range:
        if verbose:
            print(f"{'='*55}")
            print(f"  K-fold CV: K = {K}  ({n_folds} folds)")
            print(f"{'='*55}")

        fold_ll, fold_ll_reg, fold_lambda, fold_ent = [], [], [], []

        for fold_idx in range(n_folds):
            # Split
            test_idx  = folds[fold_idx]
            train_idx = np.concatenate([folds[i] for i in range(n_folds)
                                        if i != fold_idx])
            train_trajs = [trajectories[i] for i in train_idx]
            test_trajs  = [trajectories[i] for i in test_idx]

            # Fit on train
            res = baum_welch(
                train_trajs, n_vertices, K,
                n_iter=n_iter, lr_H=lr_H, lam=lam,
                seed=seed + fold_idx, verbose=False
            )

            # Evaluate on test
            ll_test  = log_likelihood_hmm(test_trajs, res["S"], res["B"], res["T"])
            null_test = log_likelihood_null(test_trajs, res["P_null"])
            ent_test  = h_entropy(res["H"])
            ll_reg_test = ll_test - lam * ent_test

            fold_ll.append(ll_test)
            fold_ll_reg.append(ll_reg_test)
            fold_lambda.append(ll_test - null_test)
            fold_ent.append(ent_test)

            if verbose:
                print(f"    Fold {fold_idx+1}/{n_folds} | "
                      f"LL_test={ll_test:.4f}  "
                      f"LL_reg_test={ll_reg_test:.4f}  "
                      f"Lambda={ll_test-null_test:.4f}  "
                      f"entropy={ent_test:.4f}")

        results[K] = {
            "mean_ll_test":     float(np.mean(fold_ll)),
            "std_ll_test":      float(np.std(fold_ll)),
            "mean_ll_reg_test": float(np.mean(fold_ll_reg)),
            "std_ll_reg_test":  float(np.std(fold_ll_reg)),
            "mean_lambda_test": float(np.mean(fold_lambda)),
            "std_lambda_test":  float(np.std(fold_lambda)),
            "mean_entropy":     float(np.mean(fold_ent)),
            "std_entropy":      float(np.std(fold_ent)),
            "K":                K,
        }

        if verbose:
            r = results[K]
            print(f"  >> K={K} | "
                  f"LL_reg={r['mean_ll_reg_test']:.4f}±{r['std_ll_reg_test']:.4f}  "
                  f"LL={r['mean_ll_test']:.4f}±{r['std_ll_test']:.4f}  "
                  f"entropy={r['mean_entropy']:.4f}±{r['std_entropy']:.4f}")

    best_K_ll     = max(results, key=lambda k: results[k]["mean_ll_test"])
    best_K_ll_reg = max(results, key=lambda k: results[k]["mean_ll_reg_test"])

    if verbose:
        print(f"Best K by mean test LL      : {best_K_ll}")
        print(f"  Best K by mean reg test LL  : {best_K_ll_reg}  << PRIMARY")

    return {
        "cv_results":       results,
        "best_K_ll":        best_K_ll,
        "best_K_ll_reg":    best_K_ll_reg,
        "best_K":           best_K_ll_reg,
        "lam":              lam,
        "n_folds":          n_folds,
    }


def run_hyperedge_hmm_with_test(
    passes_trajectories,
    node_map: Dict,
    K_range: List[int] = None,
    test_ratio: float = 0.2,
    n_iter: int = 50,
    lr_H: float = 0.05,
    seed: int = 42,
    verbose: bool = True,
) -> Dict:
    """
    Full pipeline with train/test split.

    Args:
        passes_trajectories : DataFrame with 'player_trajectory' column,
                              or list of player-id sequences
        node_map            : dict mapping player_id -> vertex index
        K_range             : list of K values to try (default: 2 to 8)
        test_ratio          : fraction of trajectories held out for test
        n_iter              : max EM iterations per K
        lr_H                : learning rate for H gradient step
        min_members         : minimum players per hyperedge (validity constraint)
        seed                : random seed for reproducibility
    """
    if K_range is None:
        K_range = list(range(2, 9))

    n_vertices = len(node_map)

    # Hard constraint: K cannot exceed |V| — more hyperedges than players is nonsensical
    K_range = [K for K in K_range if K <= n_vertices]
    if not K_range:
        raise ValueError(f"All K values exceed n_vertices={n_vertices}. "
                         f"Use K <= {n_vertices}.")

    # Handle DataFrame input
    import pandas as pd
    if isinstance(passes_trajectories, pd.DataFrame):
        raw_trajectories = passes_trajectories['player_trajectory'].tolist()
    else:
        raw_trajectories = passes_trajectories

    # Convert player id sequences to integer index sequences
    trajectories = []
    skipped = 0
    for traj in raw_trajectories:
        idx_traj = []
        valid = True
        for player_id in traj:
            if player_id not in node_map:
                valid = False
                skipped += 1
                break
            idx_traj.append(node_map[player_id])
        if valid and len(idx_traj) >= 2:
            trajectories.append(idx_traj)

    if verbose:
        if skipped > 0:
            print(f"Skipped {skipped} trajectories with unknown player ids")
        print(f"Loaded {len(trajectories)} valid trajectories")
        print(f"Number of vertices (players): {n_vertices}")
        print(f"Testing K in {K_range}")

    # Run model selection with train/test
    selection = select_K_with_test(
        trajectories, n_vertices, K_range,
        test_ratio=test_ratio,
        n_iter=n_iter, lr_H=lr_H,
        seed=seed, verbose=verbose
    )

    # Report
    best_K = selection["best_K_lambda_test"]
    best   = selection["results"][best_K]

    print(f"\n{'='*55}")
    print(f"  BEST K = {best_K}  (by Lambda on test set)")
    print(f"  Train | Lambda={best['Lambda']:.4f}  "
          f"LL_HMM={best['ll_hmm']:.4f}  "
          f"LL_null={best['ll_null']:.4f}")
    print(f"  Test  | Lambda={best['Lambda_test']:.4f}  "
          f"LL_HMM={best['ll_hmm_test']:.4f}  "
          f"LL_null={best['ll_null_test']:.4f}")
    print(f"  BIC   = {best['bic']:.4f}")
    print(f"{'='*55}\n")

    return selection


# ─────────────────────────────────────────────────────────────────────────────
# 9. MAIN ENTRY POINT WITH K-FOLD CV + ENTROPY REGULARIZATION
# ─────────────────────────────────────────────────────────────────────────────

def run_hyperedge_hmm_cv(
    passes_trajectories,
    node_map: Dict,
    K_range: List[int] = None,
    n_folds: int = 5,
    n_iter: int = 100,
    lr_H: float = 0.05,
    lam: float = 0.1,
    seed: int = 42,
    verbose: bool = True,
) -> Dict:
    """
    Full pipeline with K-fold CV + entropy regularization.

    K selection criterion:
        K* = argmax_K  mean_fold [ L_HMM_test - lam * H_entropy(H) ]

    The entropy penalty L_reg = L_HMM - lam * entropy(H) peaks at a finite K
    because:
        - L_HMM increases with K (more expressive)
        - entropy(H) also increases with K (more diffuse memberships)
        - lam controls the tradeoff

    Args:
        passes_trajectories : DataFrame with 'player_trajectory' column
                              or list of player-id sequences
        node_map            : dict mapping player_id -> vertex index
        K_range             : K values to try (default: 2..min(|V|, 12))
        n_folds             : number of CV folds (default: 5)
        n_iter              : max EM iterations per fold per K
        lr_H                : learning rate for H gradient step
        lam                 : entropy penalty weight
                              0   = no penalty (L_HMM, monotone in K)
                              0.1 = mild penalty (recommended starting point)
                              1.0 = strong penalty (very sparse H)
        seed                : random seed
    """
    import pandas as pd

    n_vertices = len(node_map)

    if K_range is None:
        K_range = list(range(2, min(n_vertices + 1, 13)))

    K_range = [K for K in K_range if K <= n_vertices]
    if not K_range:
        raise ValueError(f"All K values exceed n_vertices={n_vertices}.")

    # Parse trajectories
    if isinstance(passes_trajectories, pd.DataFrame):
        raw_trajectories = passes_trajectories['player_trajectory'].tolist()
    else:
        raw_trajectories = passes_trajectories

    trajectories = []
    skipped = 0
    for traj in raw_trajectories:
        idx_traj, valid = [], True
        for player_id in traj:
            if player_id not in node_map:
                valid = False; skipped += 1; break
            idx_traj.append(node_map[player_id])
        if valid and len(idx_traj) >= 2:
            trajectories.append(idx_traj)

    if verbose:
        if skipped:
            print(f"Skipped {skipped} trajectories with unknown player ids")
        print(f"Loaded    : {len(trajectories)} valid trajectories")
        print(f"Players   : {n_vertices}")
        print(f"K range   : {K_range}")
        print(f"CV folds  : {n_folds}")
        print(f"Lambda    : {lam}")

    # Run K-fold CV
    cv = kfold_select_K(
        trajectories, n_vertices, K_range,
        n_folds=n_folds, n_iter=n_iter, lr_H=lr_H,
        lam=lam, seed=seed, verbose=verbose
    )

    best_K = cv["best_K"]

    # Refit best K on ALL trajectories for final model
    if verbose:
        print(f"\n{'='*55}")
        print(f"  Refitting K* = {best_K} on all trajectories...")
        print(f"{'='*55}")

    final = baum_welch(
        trajectories, n_vertices, best_K,
        n_iter=n_iter * 2, lr_H=lr_H, lam=lam,
        seed=seed, verbose=verbose
    )

    r = cv["cv_results"][best_K]
    print(f"\n{'='*55}")
    print(f"  RESULT")
    print(f"  K*            = {best_K}  (by mean reg test LL)")
    print(f"  CV LL_reg     = {r['mean_ll_reg_test']:.4f} ± {r['std_ll_reg_test']:.4f}")
    print(f"  CV Lambda     = {r['mean_lambda_test']:.4f} ± {r['std_lambda_test']:.4f}")
    print(f"  CV entropy(H) = {r['mean_entropy']:.4f} ± {r['std_entropy']:.4f}")
    print(f"  Final Lambda  = {final['Lambda']:.4f}")
    print(f"{'='*55}\n")

    return {
        "cv":           cv,
        "final_model":  final,
        "best_K":       best_K,
        "trajectories": trajectories,
        "n_vertices":   n_vertices,
    }


##### VISUALISATION #####

"""
Plotting and Analysis for Hyperedge HMM Model Selection
=========================================================
Key design principle:
    K is selected by argmax L_HMM_test  (held-out likelihood)
    Lambda at K* is the evidence for hidden influence — computed ONCE
    Lambda must NOT be used to select K — it increases monotonically with K
"""

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict, List, Optional

COLORS = {
    "hmm":    "#2E86AB",
    "null":   "#E84855",
    "lambda": "#3BB273",
    "bic":    "#F18F01",
    "gray":   "#6C757D",
}

plt.rcParams.update({
    "font.family":       "sans-serif",
    "font.size":         11,
    "axes.spines.top":   False,
    "axes.spines.right": False,
    "axes.grid":         True,
    "grid.alpha":        0.3,
    "grid.linestyle":    "--",
    "figure.dpi":        130,
})


def plot_model_selection(selection, save_path=None):
    """
    Three-panel model selection plot.

    Panel 1 (LEFT)   PRIMARY   : test LL vs K — use this to select K
    Panel 2 (MIDDLE) EVIDENCE  : Lambda train+test vs K
                                 Monotone by construction — NOT for K selection
                                 Report Lambda at K* as the scientific claim
    Panel 3 (RIGHT)  COMPLEXITY: BIC vs K
    """
    results = selection["results"]
    K_vals  = sorted(results.keys())

    ll_train  = [results[k]["ll_hmm"]                 for k in K_vals]
    ll_test   = [results[k].get("ll_hmm_test", None)  for k in K_vals]
    lam_train = [results[k]["Lambda"]                 for k in K_vals]
    lam_test  = [results[k].get("Lambda_test", None)  for k in K_vals]
    bics      = [results[k]["bic"]                    for k in K_vals]
    has_test  = ll_test[0] is not None

    best_K = selection.get("best_K_lambda_test", selection.get("best_K_lambda"))
    best_K_bic = selection["best_K_bic"]

    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    fig.suptitle("Hyperedge HMM - Model Selection",
                 fontsize=14, fontweight="bold", y=1.02)

    # Panel 1: Test LL — PRIMARY selection criterion
    ax = axes[0]
    ax.plot(K_vals, ll_train, "o--", color=COLORS["hmm"],
            linewidth=2, markersize=6, alpha=0.45, label="Train LL")
    if has_test:
        ax.plot(K_vals, ll_test, "o-", color=COLORS["hmm"],
                linewidth=2.5, markersize=8, label="Test LL")
        ax.fill_between(K_vals, ll_train, ll_test,
                        alpha=0.12, color=COLORS["gray"], label="Overfit gap")
        ax.axvline(best_K, color=COLORS["hmm"], linewidth=1.5,
                   linestyle=":", alpha=0.9, label=f"K* = {best_K}")
        ax.scatter([best_K], [results[best_K]["ll_hmm_test"]],
                   color=COLORS["hmm"], s=140, zorder=6, marker="*")
    ax.set_xlabel("Number of hyperedges K", fontsize=12)
    ax.set_ylabel("Normalized log-likelihood", fontsize=12)
    ax.set_title("Model Selection\n(argmax test LL)", fontsize=12, fontweight="bold")
    ax.set_xticks(K_vals)
    ax.legend(fontsize=9)

    # Panel 2: Lambda — evidence, NOT selection
    ax2 = axes[1]
    ax2.plot(K_vals, lam_train, "o--", color=COLORS["lambda"],
             linewidth=2, markersize=6, alpha=0.45, label="Lambda train")
    if has_test:
        ax2.plot(K_vals, lam_test, "o-", color=COLORS["lambda"],
                 linewidth=2.5, markersize=7, label="Lambda test")
        ax2.fill_between(K_vals, lam_train, lam_test,
                         alpha=0.12, color=COLORS["gray"], label="Overfit gap")
        lam_star = results[best_K].get("Lambda_test", results[best_K]["Lambda"])
        ax2.axvline(best_K, color=COLORS["lambda"], linewidth=1.5,
                    linestyle=":", alpha=0.8, label=f"K* = {best_K}")
        ax2.annotate(
            f"  Lambda(K*)={lam_star:.3f}",
            xy=(best_K, lam_star),
            fontsize=10, color=COLORS["lambda"], fontweight="bold"
        )
    ax2.axhline(0, color=COLORS["gray"], linewidth=1, linestyle="--", alpha=0.6)
    ax2.text(0.97, 0.05,
             "Lambda increases with K\nby construction.\nUse test LL to select K.",
             transform=ax2.transAxes, fontsize=8.5, color=COLORS["null"],
             ha="right", va="bottom",
             bbox=dict(boxstyle="round,pad=0.3", facecolor="white",
                       edgecolor=COLORS["null"], alpha=0.85))
    ax2.set_xlabel("Number of hyperedges K", fontsize=12)
    ax2.set_ylabel("Lambda (log-odds vs null)", fontsize=12)
    ax2.set_title("Hidden Influence Evidence\n(monotone - not for K selection)",
                  fontsize=12)
    ax2.set_xticks(K_vals)
    ax2.legend(fontsize=9)

    # Panel 3: BIC
    ax3 = axes[2]
    ax3.plot(K_vals, bics, "s-", color=COLORS["bic"],
             linewidth=2, markersize=7, label="BIC")
    ax3.axvline(best_K_bic, color=COLORS["bic"], linewidth=1.5,
                linestyle=":", alpha=0.8, label=f"K* = {best_K_bic}")
    ax3.scatter([best_K_bic], [results[best_K_bic]["bic"]],
                color=COLORS["bic"], s=140, zorder=6, marker="*")
    ax3.set_xlabel("Number of hyperedges K", fontsize=12)
    ax3.set_ylabel("BIC", fontsize=12)
    ax3.set_title("BIC Penalized Likelihood\n(penalizes K^2 + |V|K params)", fontsize=12)
    ax3.set_xticks(K_vals)
    ax3.legend(fontsize=9)

    plt.tight_layout()
    if save_path:
        plt.savefig(f"{save_path}/model_selection.png", bbox_inches="tight")
        print(f"Saved: {save_path}/model_selection.png")
    plt.show()


def plot_convergence(selection, save_path=None):
    """LL_HMM convergence curve for each K."""
    results = selection["results"]
    K_vals  = sorted(results.keys())
    cmap    = plt.cm.viridis(np.linspace(0.15, 0.9, len(K_vals)))

    fig, ax = plt.subplots(figsize=(10, 5))
    for K, color in zip(K_vals, cmap):
        history = results[K]["ll_history"]
        ax.plot(range(1, len(history) + 1), history,
                linewidth=2, color=color, label=f"K = {K}")
        ax.scatter([len(history)], [history[-1]], color=color, s=40, zorder=5)

    ax.set_xlabel("EM Iteration", fontsize=12)
    ax.set_ylabel("LL_HMM (normalized)", fontsize=12)
    ax.set_title("Baum-Welch Convergence per K", fontsize=13, fontweight="bold")
    ax.legend(fontsize=10, ncol=2)

    plt.tight_layout()
    if save_path:
        plt.savefig(f"{save_path}/convergence.png", bbox_inches="tight")
        print(f"Saved: {save_path}/convergence.png")
    plt.show()


def plot_H_matrix(selection, K, reverse_node_map=None, save_path=None):
    """Heatmap of soft membership matrix H (|V| x K)."""
    H = selection["results"][K]["H"]
    V, K_dim = H.shape

    row_labels = (
        [str(reverse_node_map.get(i, i)) for i in range(V)]
        if reverse_node_map else [f"P{i}" for i in range(V)]
    )
    col_labels = [f"HE {k+1}" for k in range(K_dim)]
    H_norm = H / (H.sum(axis=1, keepdims=True) + 1e-10)

    fig, axes = plt.subplots(1, 2, figsize=(14, max(6, V * 0.35)),
                             gridspec_kw={"width_ratios": [2, 1]})
    fig.suptitle(f"Soft Hyperedge Memberships - K = {K}",
                 fontsize=13, fontweight="bold")

    sns.heatmap(H, ax=axes[0], cmap="YlOrRd",
                xticklabels=col_labels, yticklabels=row_labels,
                linewidths=0.5, linecolor="white",
                cbar_kws={"label": "Raw membership weight"})
    axes[0].set_title("Raw H matrix", fontsize=11)
    axes[0].set_xlabel("Hyperedge")
    axes[0].set_ylabel("Player")

    sns.heatmap(H_norm, ax=axes[1], cmap="Blues",
                xticklabels=col_labels, yticklabels=False,
                linewidths=0.5, linecolor="white", vmin=0, vmax=1,
                cbar_kws={"label": "Relative membership"})
    axes[1].set_title("Row-normalized H\n(per-player dist over HE)", fontsize=11)
    axes[1].set_xlabel("Hyperedge")

    plt.tight_layout()
    if save_path:
        plt.savefig(f"{save_path}/H_matrix_K{K}.png", bbox_inches="tight")
        print(f"Saved: {save_path}/H_matrix_K{K}.png")
    plt.show()

    print(f"\nDominant hyperedge per player (K={K}):")
    dominant = H_norm.argmax(axis=1)
    for i, d in enumerate(dominant):
        print(f"  {row_labels[i]:35s} -> HE {d+1}  ({H_norm[i,d]:.2f})")


def plot_T_matrix(selection, K, save_path=None):
    """Heatmap of learned transition matrix T (K x K)."""
    T      = selection["results"][K]["T"]
    labels = [f"HE {k+1}" for k in range(K)]

    fig, ax = plt.subplots(figsize=(max(5, K * 0.6), max(4, K * 0.6)))
    sns.heatmap(T, ax=ax, cmap="coolwarm", center=1/K,
                xticklabels=labels, yticklabels=labels,
                linewidths=0.5, linecolor="white",
                annot=(K <= 15), fmt=".2f", annot_kws={"size": 8},
                cbar_kws={"label": "Transition probability"})
    ax.set_title(f"Hyperedge Transition Matrix T - K = {K}",
                 fontsize=12, fontweight="bold")
    ax.set_xlabel("Target hyperedge e")
    ax.set_ylabel("Source hyperedge e'")

    plt.tight_layout()
    if save_path:
        plt.savefig(f"{save_path}/T_matrix_K{K}.png", bbox_inches="tight")
        print(f"Saved: {save_path}/T_matrix_K{K}.png")
    plt.show()

    uniform = np.ones_like(T) / K
    tv_dist = 0.5 * np.abs(T - uniform).sum(axis=1).mean()
    print(f"\nMean TV from uniform (K={K}): {tv_dist:.4f}")
    print(f"  0.0 = no memory  |  1.0 = maximal memory")


def plot_null_vs_hmm(selection, K, reverse_node_map=None, save_path=None):
    """P_null=SB vs P_HMM approx vs difference matrix."""
    res  = selection["results"][K]
    S, B, T = res["S"], res["B"], res["T"]
    P_null  = res["P_null"]
    V       = S.shape[0]

    P_hmm = S @ T @ B
    P_hmm /= P_hmm.sum(axis=1, keepdims=True) + 1e-10
    diff  = P_hmm - P_null

    labels = (
        [str(reverse_node_map.get(i, i)) for i in range(V)]
        if reverse_node_map else [f"P{i}" for i in range(V)]
    )

    fig, axes = plt.subplots(1, 3, figsize=(18, max(5, V * 0.35)))
    fig.suptitle(f"Null vs HMM Vertex Transition Matrices - K = {K}",
                 fontsize=13, fontweight="bold")

    vmax = max(P_null.max(), P_hmm.max())

    for ax, mat, title, yticks in [
        (axes[0], P_null, "P_null = SB\n(clique, no memory)", labels),
        (axes[1], P_hmm,  "P_HMM approx = STB\n(with memory)", False),
    ]:
        sns.heatmap(mat, ax=ax, cmap="Blues",
                    xticklabels=labels, yticklabels=yticks,
                    vmin=0, vmax=vmax, linewidths=0.3, linecolor="white",
                    cbar_kws={"label": "Transition prob"})
        ax.set_title(title, fontsize=11)
        ax.set_xlabel("Target player")
    axes[0].set_ylabel("Source player")

    abs_max = np.abs(diff).max()
    sns.heatmap(diff, ax=axes[2], cmap="RdBu_r", center=0,
                xticklabels=labels, yticklabels=False,
                vmin=-abs_max, vmax=abs_max,
                linewidths=0.3, linecolor="white",
                cbar_kws={"label": "Delta (HMM - null)"})
    axes[2].set_title("Delta = P_HMM - P_null\n(effect of memory)", fontsize=11)
    axes[2].set_xlabel("Target player")

    plt.tight_layout()
    if save_path:
        plt.savefig(f"{save_path}/null_vs_hmm_K{K}.png", bbox_inches="tight")
        print(f"Saved: {save_path}/null_vs_hmm_K{K}.png")
    plt.show()


def run_full_analysis(selection, reverse_node_map=None, save_path=None):
    """Run all five plots for the best K (by test LL)."""
    best_K = selection.get("best_K_lambda_test",
             selection.get("best_K_lambda"))
    best   = selection["results"][best_K]

    print(f"\n{'='*55}")
    print(f"  FULL ANALYSIS - Best K = {best_K} (by test LL)")
    print(f"  Lambda train = {best['Lambda']:.4f}")
    if best.get("Lambda_test") is not None:
        print(f"  Lambda test  = {best['Lambda_test']:.4f}")
    print(f"  LL_HMM train = {best['ll_hmm']:.4f}")
    if best.get("ll_hmm_test") is not None:
        print(f"  LL_HMM test  = {best['ll_hmm_test']:.4f}")
    print(f"  BIC          = {best['bic']:.4f}")
    print(f"{'='*55}\n")

    print("1/5  Model selection plot...")
    plot_model_selection(selection, save_path=save_path)
    print("2/5  Convergence curves...")
    plot_convergence(selection, save_path=save_path)
    print(f"3/5  H matrix (K={best_K})...")
    plot_H_matrix(selection, K=best_K, reverse_node_map=reverse_node_map,
                  save_path=save_path)
    print(f"4/5  T matrix (K={best_K})...")
    plot_T_matrix(selection, K=best_K, save_path=save_path)
    print(f"5/5  Null vs HMM comparison (K={best_K})...")
    plot_null_vs_hmm(selection, K=best_K, reverse_node_map=reverse_node_map,
                     save_path=save_path)
    print("\nDone.")







"""
Plotting and Analysis for Hyperedge HMM Model Selection
=========================================================
Key design principle:
    K is selected by argmax L_HMM_test  (held-out likelihood)
    Lambda at K* is the evidence for hidden influence — computed ONCE
    Lambda must NOT be used to select K — it increases monotonically with K
"""

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict, List, Optional

COLORS = {
    "hmm":    "#2E86AB",
    "null":   "#E84855",
    "lambda": "#3BB273",
    "bic":    "#F18F01",
    "gray":   "#6C757D",
}

plt.rcParams.update({
    "font.family":       "sans-serif",
    "font.size":         11,
    "axes.spines.top":   False,
    "axes.spines.right": False,
    "axes.grid":         True,
    "grid.alpha":        0.3,
    "grid.linestyle":    "--",
    "figure.dpi":        130,
})


def plot_model_selection(selection, save_path=None):
    """
    Three-panel model selection plot.

    Panel 1 (LEFT)   PRIMARY   : test LL vs K — use this to select K
    Panel 2 (MIDDLE) EVIDENCE  : Lambda train+test vs K
                                 Monotone by construction — NOT for K selection
                                 Report Lambda at K* as the scientific claim
    Panel 3 (RIGHT)  COMPLEXITY: BIC vs K
    """
    results = selection["results"]
    K_vals  = sorted(results.keys())

    ll_train  = [results[k]["ll_hmm"]                 for k in K_vals]
    ll_test   = [results[k].get("ll_hmm_test", None)  for k in K_vals]
    lam_train = [results[k]["Lambda"]                 for k in K_vals]
    lam_test  = [results[k].get("Lambda_test", None)  for k in K_vals]
    bics      = [results[k]["bic"]                    for k in K_vals]
    has_test  = ll_test[0] is not None

    # PRIMARY: use argmax test LL, not argmax Lambda
    best_K = selection.get("best_K_test_ll",
             selection.get("best_K_lambda_test",
             selection.get("best_K_lambda")))
    best_K_bic = selection["best_K_bic"]

    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    fig.suptitle("Hyperedge HMM - Model Selection",
                 fontsize=14, fontweight="bold", y=1.02)

    # Panel 1: Test LL — PRIMARY selection criterion
    ax = axes[0]
    ax.plot(K_vals, ll_train, "o--", color=COLORS["hmm"],
            linewidth=2, markersize=6, alpha=0.45, label="Train LL")
    if has_test:
        ax.plot(K_vals, ll_test, "o-", color=COLORS["hmm"],
                linewidth=2.5, markersize=8, label="Test LL")
        ax.fill_between(K_vals, ll_train, ll_test,
                        alpha=0.12, color=COLORS["gray"], label="Overfit gap")
        ax.axvline(best_K, color=COLORS["hmm"], linewidth=1.5,
                   linestyle=":", alpha=0.9, label=f"K* = {best_K}")
        ax.scatter([best_K], [results[best_K]["ll_hmm_test"]],
                   color=COLORS["hmm"], s=140, zorder=6, marker="*")
    ax.set_xlabel("Number of hyperedges K", fontsize=12)
    ax.set_ylabel("Normalized log-likelihood", fontsize=12)
    ax.set_title("Model Selection\n(argmax test LL)", fontsize=12, fontweight="bold")
    ax.set_xticks(K_vals)
    ax.legend(fontsize=9)

    # Panel 2: Lambda — evidence, NOT selection
    ax2 = axes[1]
    ax2.plot(K_vals, lam_train, "o--", color=COLORS["lambda"],
             linewidth=2, markersize=6, alpha=0.45, label="Lambda train")
    if has_test:
        ax2.plot(K_vals, lam_test, "o-", color=COLORS["lambda"],
                 linewidth=2.5, markersize=7, label="Lambda test")
        ax2.fill_between(K_vals, lam_train, lam_test,
                         alpha=0.12, color=COLORS["gray"], label="Overfit gap")
        lam_star = results[best_K].get("Lambda_test", results[best_K]["Lambda"])
        ax2.axvline(best_K, color=COLORS["lambda"], linewidth=1.5,
                    linestyle=":", alpha=0.8, label=f"K* = {best_K}")
        ax2.annotate(
            f"  Lambda(K*)={lam_star:.3f}",
            xy=(best_K, lam_star),
            fontsize=10, color=COLORS["lambda"], fontweight="bold"
        )
    ax2.axhline(0, color=COLORS["gray"], linewidth=1, linestyle="--", alpha=0.6)
    ax2.text(0.97, 0.05,
             "Lambda increases with K\nby construction.\nUse test LL to select K.",
             transform=ax2.transAxes, fontsize=8.5, color=COLORS["null"],
             ha="right", va="bottom",
             bbox=dict(boxstyle="round,pad=0.3", facecolor="white",
                       edgecolor=COLORS["null"], alpha=0.85))
    ax2.set_xlabel("Number of hyperedges K", fontsize=12)
    ax2.set_ylabel("Lambda (log-odds vs null)", fontsize=12)
    ax2.set_title("Hidden Influence Evidence\n(monotone - not for K selection)",
                  fontsize=12)
    ax2.set_xticks(K_vals)
    ax2.legend(fontsize=9)

    # Panel 3: BIC
    ax3 = axes[2]
    ax3.plot(K_vals, bics, "s-", color=COLORS["bic"],
             linewidth=2, markersize=7, label="BIC")
    ax3.axvline(best_K_bic, color=COLORS["bic"], linewidth=1.5,
                linestyle=":", alpha=0.8, label=f"K* = {best_K_bic}")
    ax3.scatter([best_K_bic], [results[best_K_bic]["bic"]],
                color=COLORS["bic"], s=140, zorder=6, marker="*")
    ax3.set_xlabel("Number of hyperedges K", fontsize=12)
    ax3.set_ylabel("BIC", fontsize=12)
    ax3.set_title("BIC Penalized Likelihood\n(penalizes K^2 + |V|K params)", fontsize=12)
    ax3.set_xticks(K_vals)
    ax3.legend(fontsize=9)

    plt.tight_layout()
    if save_path:
        plt.savefig(f"{save_path}/model_selection.png", bbox_inches="tight")
        print(f"Saved: {save_path}/model_selection.png")
    plt.show()


def plot_convergence(selection, save_path=None):
    """LL_HMM convergence curve for each K."""
    results = selection["results"]
    K_vals  = sorted(results.keys())
    cmap    = plt.cm.viridis(np.linspace(0.15, 0.9, len(K_vals)))

    fig, ax = plt.subplots(figsize=(10, 5))
    for K, color in zip(K_vals, cmap):
        history = results[K]["ll_history"]
        ax.plot(range(1, len(history) + 1), history,
                linewidth=2, color=color, label=f"K = {K}")
        ax.scatter([len(history)], [history[-1]], color=color, s=40, zorder=5)

    ax.set_xlabel("EM Iteration", fontsize=12)
    ax.set_ylabel("LL_HMM (normalized)", fontsize=12)
    ax.set_title("Baum-Welch Convergence per K", fontsize=13, fontweight="bold")
    ax.legend(fontsize=10, ncol=2)

    plt.tight_layout()
    if save_path:
        plt.savefig(f"{save_path}/convergence.png", bbox_inches="tight")
        print(f"Saved: {save_path}/convergence.png")
    plt.show()


def plot_H_matrix(selection, K, reverse_node_map=None, save_path=None):
    """Heatmap of soft membership matrix H (|V| x K)."""
    H = selection["results"][K]["H"]
    V, K_dim = H.shape

    row_labels = (
        [str(reverse_node_map.get(i, i)) for i in range(V)]
        if reverse_node_map else [f"P{i}" for i in range(V)]
    )
    col_labels = [f"HE {k+1}" for k in range(K_dim)]
    H_norm = H / (H.sum(axis=1, keepdims=True) + 1e-10)

    fig, axes = plt.subplots(1, 2, figsize=(14, max(6, V * 0.35)),
                             gridspec_kw={"width_ratios": [2, 1]})
    fig.suptitle(f"Soft Hyperedge Memberships - K = {K}",
                 fontsize=13, fontweight="bold")

    sns.heatmap(H, ax=axes[0], cmap="YlOrRd",
                xticklabels=col_labels, yticklabels=row_labels,
                linewidths=0.5, linecolor="white",
                cbar_kws={"label": "Raw membership weight"})
    axes[0].set_title("Raw H matrix", fontsize=11)
    axes[0].set_xlabel("Hyperedge")
    axes[0].set_ylabel("Player")

    sns.heatmap(H_norm, ax=axes[1], cmap="Blues",
                xticklabels=col_labels, yticklabels=False,
                linewidths=0.5, linecolor="white", vmin=0, vmax=1,
                cbar_kws={"label": "Relative membership"})
    axes[1].set_title("Row-normalized H\n(per-player dist over HE)", fontsize=11)
    axes[1].set_xlabel("Hyperedge")

    plt.tight_layout()
    if save_path:
        plt.savefig(f"{save_path}/H_matrix_K{K}.png", bbox_inches="tight")
        print(f"Saved: {save_path}/H_matrix_K{K}.png")
    plt.show()

    print(f"\nDominant hyperedge per player (K={K}):")
    dominant = H_norm.argmax(axis=1)
    for i, d in enumerate(dominant):
        print(f"  {row_labels[i]:35s} -> HE {d+1}  ({H_norm[i,d]:.2f})")


def plot_T_matrix(selection, K, save_path=None):
    """Heatmap of learned transition matrix T (K x K)."""
    T      = selection["results"][K]["T"]
    labels = [f"HE {k+1}" for k in range(K)]

    fig, ax = plt.subplots(figsize=(max(5, K * 0.6), max(4, K * 0.6)))
    sns.heatmap(T, ax=ax, cmap="coolwarm", center=1/K,
                xticklabels=labels, yticklabels=labels,
                linewidths=0.5, linecolor="white",
                annot=(K <= 15), fmt=".2f", annot_kws={"size": 8},
                cbar_kws={"label": "Transition probability"})
    ax.set_title(f"Hyperedge Transition Matrix T - K = {K}",
                 fontsize=12, fontweight="bold")
    ax.set_xlabel("Target hyperedge e")
    ax.set_ylabel("Source hyperedge e'")

    plt.tight_layout()
    if save_path:
        plt.savefig(f"{save_path}/T_matrix_K{K}.png", bbox_inches="tight")
        print(f"Saved: {save_path}/T_matrix_K{K}.png")
    plt.show()

    uniform = np.ones_like(T) / K
    tv_dist = 0.5 * np.abs(T - uniform).sum(axis=1).mean()
    print(f"\nMean TV from uniform (K={K}): {tv_dist:.4f}")
    print(f"  0.0 = no memory  |  1.0 = maximal memory")


def plot_null_vs_hmm(selection, K, reverse_node_map=None, save_path=None):
    """P_null=SB vs P_HMM approx vs difference matrix."""
    res  = selection["results"][K]
    S, B, T = res["S"], res["B"], res["T"]
    P_null  = res["P_null"]
    V       = S.shape[0]

    P_hmm = S @ T @ B
    P_hmm /= P_hmm.sum(axis=1, keepdims=True) + 1e-10
    diff  = P_hmm - P_null

    labels = (
        [str(reverse_node_map.get(i, i)) for i in range(V)]
        if reverse_node_map else [f"P{i}" for i in range(V)]
    )

    fig, axes = plt.subplots(1, 3, figsize=(18, max(5, V * 0.35)))
    fig.suptitle(f"Null vs HMM Vertex Transition Matrices - K = {K}",
                 fontsize=13, fontweight="bold")

    vmax = max(P_null.max(), P_hmm.max())

    for ax, mat, title, yticks in [
        (axes[0], P_null, "P_null = SB\n(clique, no memory)", labels),
        (axes[1], P_hmm,  "P_HMM approx = STB\n(with memory)", False),
    ]:
        sns.heatmap(mat, ax=ax, cmap="Blues",
                    xticklabels=labels, yticklabels=yticks,
                    vmin=0, vmax=vmax, linewidths=0.3, linecolor="white",
                    cbar_kws={"label": "Transition prob"})
        ax.set_title(title, fontsize=11)
        ax.set_xlabel("Target player")
    axes[0].set_ylabel("Source player")

    abs_max = np.abs(diff).max()
    sns.heatmap(diff, ax=axes[2], cmap="RdBu_r", center=0,
                xticklabels=labels, yticklabels=False,
                vmin=-abs_max, vmax=abs_max,
                linewidths=0.3, linecolor="white",
                cbar_kws={"label": "Delta (HMM - null)"})
    axes[2].set_title("Delta = P_HMM - P_null\n(effect of memory)", fontsize=11)
    axes[2].set_xlabel("Target player")

    plt.tight_layout()
    if save_path:
        plt.savefig(f"{save_path}/null_vs_hmm_K{K}.png", bbox_inches="tight")
        print(f"Saved: {save_path}/null_vs_hmm_K{K}.png")
    plt.show()


def run_full_analysis(selection, reverse_node_map=None, save_path=None):
    """Run all five plots for the best K (by test LL)."""
    best_K = selection.get("best_K_lambda_test",
             selection.get("best_K_lambda"))
    best   = selection["results"][best_K]

    print(f"\n{'='*55}")
    print(f"  FULL ANALYSIS - Best K = {best_K} (by test LL)")
    print(f"  Lambda train = {best['Lambda']:.4f}")
    if best.get("Lambda_test") is not None:
        print(f"  Lambda test  = {best['Lambda_test']:.4f}")
    print(f"  LL_HMM train = {best['ll_hmm']:.4f}")
    if best.get("ll_hmm_test") is not None:
        print(f"  LL_HMM test  = {best['ll_hmm_test']:.4f}")
    print(f"  BIC          = {best['bic']:.4f}")
    print(f"{'='*55}\n")

    print("1/5  Model selection plot...")
    plot_model_selection(selection, save_path=save_path)
    print("2/5  Convergence curves...")
    plot_convergence(selection, save_path=save_path)
    print(f"3/5  H matrix (K={best_K})...")
    plot_H_matrix(selection, K=best_K, reverse_node_map=reverse_node_map,
                  save_path=save_path)
    print(f"4/5  T matrix (K={best_K})...")
    plot_T_matrix(selection, K=best_K, save_path=save_path)
    print(f"5/5  Null vs HMM comparison (K={best_K})...")
    plot_null_vs_hmm(selection, K=best_K, reverse_node_map=reverse_node_map,
                     save_path=save_path)
    print("\nDone.")


# ─────────────────────────────────────────────────────────────────────────────
# 7. K-FOLD CV MODEL SELECTION PLOT
# ─────────────────────────────────────────────────────────────────────────────

def plot_cv_model_selection(result: Dict, save_path=None):
    """
    Three-panel CV model selection plot.

    Panel 1: mean LL_test vs K            (raw, still monotone)
    Panel 2: mean LL_reg_test vs K        (PRIMARY — peaks at K*)
    Panel 3: mean entropy(H) vs K         (sparsity — grows with K)

    Error bars = ± 1 std across folds.
    """
    cv      = result["cv"]
    cv_res  = cv["cv_results"]
    K_vals  = sorted(cv_res.keys())
    best_K  = cv["best_K"]
    lam     = cv["lam"]

    ll_mean  = [cv_res[k]["mean_ll_test"]     for k in K_vals]
    ll_std   = [cv_res[k]["std_ll_test"]      for k in K_vals]
    reg_mean = [cv_res[k]["mean_ll_reg_test"] for k in K_vals]
    reg_std  = [cv_res[k]["std_ll_reg_test"]  for k in K_vals]
    ent_mean = [cv_res[k]["mean_entropy"]     for k in K_vals]
    ent_std  = [cv_res[k]["std_entropy"]      for k in K_vals]

    fig, axes = plt.subplots(1, 3, figsize=(17, 5))
    fig.suptitle(
        f"K-Fold CV Model Selection  (lambda={lam}, {cv['n_folds']} folds)",
        fontsize=14, fontweight="bold", y=1.02
    )

    def _errbar(ax, x, y, err, color, label, marker="o", primary=False):
        lw = 2.5 if primary else 2
        ax.errorbar(x, y, yerr=err, fmt=f"{marker}-", color=color,
                    linewidth=lw, markersize=7, capsize=4, label=label)
        if primary:
            best_y = y[x.index(best_K)]
            ax.axvline(best_K, color=color, linewidth=1.5, linestyle=":",
                       alpha=0.8, label=f"K* = {best_K}")
            ax.scatter([best_K], [best_y], color=color,
                       s=160, zorder=6, marker="*")

    # Panel 1: raw LL
    _errbar(axes[0], K_vals, ll_mean, ll_std, COLORS["hmm"],
            "mean LL_test")
    axes[0].set_title("Raw Test LL\n(still monotone — not for K selection)",
                      fontsize=11)
    axes[0].set_xlabel("K"); axes[0].set_ylabel("LL_test")
    axes[0].set_xticks(K_vals); axes[0].legend(fontsize=9)

    # Panel 2: regularized LL — PRIMARY
    _errbar(axes[1], K_vals, reg_mean, reg_std, COLORS["lambda"],
            f"mean LL_reg (lam={lam})", primary=True)
    axes[1].set_title(
        f"Regularized Test LL = LL - {lam} * entropy(H)\n(PRIMARY — peaks at K*)",
        fontsize=11, fontweight="bold"
    )
    axes[1].set_xlabel("K"); axes[1].set_ylabel("LL_reg_test")
    axes[1].set_xticks(K_vals); axes[1].legend(fontsize=9)

    # Panel 3: entropy
    _errbar(axes[2], K_vals, ent_mean, ent_std, COLORS["bic"],
            "mean entropy(H)")
    axes[2].axhline(np.log(max(K_vals)), color=COLORS["gray"],
                    linewidth=1, linestyle="--", alpha=0.5,
                    label=f"max entropy = log(K_max)")
    axes[2].set_title("H Row-Entropy\n(grows with K — penalized by lambda)",
                      fontsize=11)
    axes[2].set_xlabel("K"); axes[2].set_ylabel("entropy(H)")
    axes[2].set_xticks(K_vals); axes[2].legend(fontsize=9)

    plt.tight_layout()
    if save_path:
        plt.savefig(f"{save_path}/cv_model_selection.png", bbox_inches="tight")
        print(f"Saved: {save_path}/cv_model_selection.png")
    plt.show()


def run_full_cv_analysis(result: Dict, reverse_node_map=None, save_path=None):
    """
    Full analysis for the CV pipeline output.
    Uses result['final_model'] (refitted on all data at K*).
    """
    best_K = result["best_K"]
    final  = result["final_model"]
    lam    = result["cv"]["lam"]
    r      = result["cv"]["cv_results"][best_K]

    print(f"\n{'='*55}")
    print(f"  FULL CV ANALYSIS — K* = {best_K}  (lambda={lam})")
    print(f"  CV LL_reg     = {r['mean_ll_reg_test']:.4f} ± {r['std_ll_reg_test']:.4f}")
    print(f"  CV Lambda     = {r['mean_lambda_test']:.4f} ± {r['std_lambda_test']:.4f}")
    print(f"  Final Lambda  = {final['Lambda']:.4f}")
    print(f"  entropy(H)    = {final['entropy_H']:.4f}")
    print(f"{'='*55}\n")

    # Wrap final model in selection-compatible dict for existing plot functions
    selection = {
        "results": {best_K: {
            "ll_hmm":    final["ll_hmm"],
            "ll_null":   final["ll_null"],
            "Lambda":    final["Lambda"],
            "ll_reg":    final["ll_reg"],
            "entropy_H": final["entropy_H"],
            "bic":       final["ll_hmm"],   # no BIC in CV mode
            "ll_history":final["ll_history"],
            "H": final["H"], "S": final["S"],
            "B": final["B"], "T": final["T"],
            "P_null": final["P_null"],
        }},
        "best_K_lambda":  best_K,
        "best_K_test_ll": best_K,
        "best_K_bic":     best_K,
    }

    print("1/5  CV model selection plot...")
    plot_cv_model_selection(result, save_path=save_path)

    print("2/5  Convergence (final refit)...")
    plot_convergence(selection, save_path=save_path)

    print(f"3/5  H matrix (K={best_K})...")
    plot_H_matrix(selection, K=best_K,
                  reverse_node_map=reverse_node_map, save_path=save_path)

    print(f"4/5  T matrix (K={best_K})...")
    plot_T_matrix(selection, K=best_K, save_path=save_path)

    print(f"5/5  Null vs HMM comparison (K={best_K})...")
    plot_null_vs_hmm(selection, K=best_K,
                     reverse_node_map=reverse_node_map, save_path=save_path)

    print("\nDone.")

# =============================================================================
# SYNTHETIC SANITY CHECK
# =============================================================================

def generate_clique_trajectories(
    n_vertices: int,
    n_trajectories: int,
    traj_length_mean: int = 8,
    traj_length_std: int = 3,
    transition_matrix: np.ndarray = None,
    seed: int = 42,
) -> List[List[int]]:
    """
    Generate trajectories from a first-order Markov chain on V vertices.

    This is the NULL ground truth: a process with NO hidden hyperedge memory.
    Lambda should be ~0 on these trajectories — if not, the test has false positives.

    If transition_matrix is None, uses uniform clique:
        P(w | v) = 1 / (|V| - 1)  for all w != v
    """
    rng = np.random.default_rng(seed)

    if transition_matrix is None:
        P = np.ones((n_vertices, n_vertices)) - np.eye(n_vertices)
        P /= P.sum(axis=1, keepdims=True)
    else:
        P = transition_matrix.copy()
        P /= P.sum(axis=1, keepdims=True) + 1e-10

    trajectories = []
    for _ in range(n_trajectories):
        length = max(2, int(rng.normal(traj_length_mean, traj_length_std)))
        traj = [int(rng.integers(n_vertices))]
        for _ in range(length - 1):
            traj.append(int(rng.choice(n_vertices, p=P[traj[-1]])))
        trajectories.append(traj)

    return trajectories


def generate_hmm_trajectories(
    n_vertices: int,
    K: int,
    n_trajectories: int,
    traj_length_mean: int = 8,
    traj_length_std: int = 3,
    T_concentration: float = 0.1,
    seed: int = 42,
) -> Tuple[List[List[int]], Dict]:
    """
    Generate trajectories from a TRUE hyperedge HMM with memory.

    Lambda should be > 0 on these trajectories.

    T_concentration controls Dirichlet concentration for T:
        Small (e.g. 0.1) -> peaked T -> strong memory -> large Lambda
        Large (e.g. 5.0) -> near-uniform T -> weak memory -> small Lambda

    Returns trajectories and the true generating parameters.
    """
    rng = np.random.default_rng(seed)

    H_true = rng.dirichlet(np.ones(K) * 0.5, size=n_vertices) * n_vertices
    S_true, B_true = compute_S_B(H_true)
    T_true = rng.dirichlet(np.ones(K) * T_concentration, size=K)

    trajectories = []
    for _ in range(n_trajectories):
        length = max(2, int(rng.normal(traj_length_mean, traj_length_std)))
        v0 = int(rng.integers(n_vertices))
        e  = int(rng.choice(K, p=S_true[v0]))
        traj = [v0]
        for _ in range(length - 1):
            v_next = int(rng.choice(n_vertices, p=B_true[e]))
            traj.append(v_next)
            local = S_true[v_next]
            phi   = T_true[e] * local
            phi  /= phi.sum() + 1e-10
            e = int(rng.choice(K, p=phi))
        trajectories.append(traj)

    return trajectories, {"H": H_true, "T": T_true, "S": S_true, "B": B_true}


def sanity_check(
    n_vertices: int = 14,
    K_fit: int = 5,
    n_trajectories: int = 300,
    traj_length_mean: int = 8,
    n_iter: int = 100,
    lr_H: float = 0.05,
    seed: int = 42,
    verbose: bool = True,
) -> Dict:
    """
    Synthetic sanity check for the HMM vs shared-H null test.

    THREE experiments:

    1. CLIQUE NULL    — Markov chain on V vertices, NO hidden memory
                        Expected: Lambda ~ 0  (false positive check)

    2. WEAK HMM       — True HMM with near-uniform T (T_conc=5.0, weak memory)
                        Expected: Lambda > 0 small

    3. STRONG HMM     — True HMM with peaked T (T_conc=0.1, strong memory)
                        Expected: Lambda > 0 large

    A well-calibrated result:
        Lambda(clique) ~ 0  <  Lambda(weak) < Lambda(strong)

    If Lambda(clique) >> 0: test has false positives — do not trust real results.
    If Lambda(strong) ~ 0 : test has no power.
    """
    results = {}

    experiments = [
        ("clique_null", {"memory": False, "T_conc": None}),
        ("weak_hmm",    {"memory": True,  "T_conc": 5.0}),
        ("strong_hmm",  {"memory": True,  "T_conc": 0.1}),
    ]

    for exp_name, cfg in experiments:
        if verbose:
            print(f"\n{'='*55}")
            print(f"  Sanity check: {exp_name}")
            print(f"{'='*55}")

        if not cfg["memory"]:
            trajs = generate_clique_trajectories(
                n_vertices=n_vertices,
                n_trajectories=n_trajectories,
                traj_length_mean=traj_length_mean,
                seed=seed,
            )
            true_params = None
        else:
            trajs, true_params = generate_hmm_trajectories(
                n_vertices=n_vertices,
                K=K_fit,
                n_trajectories=n_trajectories,
                traj_length_mean=traj_length_mean,
                T_concentration=cfg["T_conc"],
                seed=seed,
            )

        # Fit HMM
        hmm = baum_welch(
            trajs, n_vertices, K_fit,
            n_iter=n_iter, lr_H=lr_H,
            seed=seed, verbose=False
        )

        # Shared-H null: same H, no memory
        P_null = compute_null_transition(hmm["S"], hmm["B"], hmm["T"])
        ll_h   = hmm["ll_hmm"]
        ll_n   = log_likelihood_null(trajs, P_null)
        Lambda = ll_h - ll_n

        results[exp_name] = {
            "ll_hmm":      ll_h,
            "ll_null":     ll_n,
            "Lambda":      Lambda,
            "true_params": true_params,
        }

        if verbose:
            print(f"  LL_HMM  = {ll_h:.4f}")
            print(f"  LL_null = {ll_n:.4f}  (shared-H null)")
            print(f"  Lambda  = {Lambda:.4f}")
            if true_params is not None:
                K_ = true_params["T"].shape[0]
                tv = 0.5 * np.abs(
                    true_params["T"] - np.ones((K_, K_)) / K_
                ).sum(axis=1).mean()
                print(f"  True TV(T, uniform) = {tv:.4f}")

    # Summary table
    print(f"\n{'='*55}")
    print(f"  SANITY CHECK SUMMARY")
    print(f"{'='*55}")
    print(f"  {'Experiment':<20} {'Lambda':>10}  {'Check':>6}")
    print(f"  {'-'*40}")

    clique_lam = results["clique_null"]["Lambda"]
    weak_lam   = results["weak_hmm"]["Lambda"]
    strong_lam = results["strong_hmm"]["Lambda"]

    checks = {
        "clique_null": ("✅" if abs(clique_lam) < 0.05 else "❌",
                        "~ 0 (no false positives)"),
        "weak_hmm":    ("✅" if weak_lam > clique_lam else "❌",
                        "> clique (weak memory)"),
        "strong_hmm":  ("✅" if strong_lam > weak_lam else "❌",
                        "> weak (strong memory)"),
    }
    for k, r in results.items():
        flag, expected = checks[k]
        print(f"  {flag} {k:<20} {r['Lambda']:>10.4f}  {expected}")
    print(f"{'='*55}\n")

    return results