"""
Memory-Efficient Hyperedge HMM — Large K support
==================================================
Key change: FUSED E-step + M-step accumulation.
xi is never stored — sufficient statistics for T and H gradient
are accumulated on-the-fly, one timestep at a time.
 
Memory: O(N*L*K) for gamma, vs O(N*L*K²) for xi.
At K=100, L=10, N=6000: 36MB vs 3.6GB.
 
API identical to hmm_fast.py.
"""
from tqdm import tqdm 
import numpy as np
from numba import njit
from typing import List, Tuple, Dict, Optional
import warnings
warnings.filterwarnings("ignore")
import numpy as np
import json
from rich.console import Console
from rich.table import Table
from typing import List, Tuple, Dict, Optional
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import warnings
from src.utils.NMC_utils import simulate_random_walks_EDVW_hypergraph
warnings.filterwarnings("ignore")

## CLEAR CACHE 
import shutil, pathlib

# Delete all numba cache folders
for p in pathlib.Path('.').rglob('__pycache__'):
    shutil.rmtree(p)

 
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

def stratified_train_test_split(trajectories, test_ratio=0.2, seed=42):
    """
    Split trajectories such that every transition v→w appearing 
    in the test set also appears in the training set.
    
    Strategy:
      1. Build global count matrix from all trajectories
      2. For each transition v→w, ensure at least one trajectory 
         containing it stays in training
      3. Remaining trajectories are split randomly
    """
    rng = np.random.default_rng(seed)
    
    # Build transition → trajectory index mapping
    transition_to_trajs = {}  # (v, w) → [traj_indices]
    for i, traj in enumerate(trajectories):
        for t in range(len(traj) - 1):
            key = (traj[t], traj[t + 1])
            if key not in transition_to_trajs:
                transition_to_trajs[key] = []
            transition_to_trajs[key].append(i)
    
    # Greedily assign one trajectory per transition to the "must-train" set
    must_train = set()
    for (v, w), traj_indices in transition_to_trajs.items():
        # Pick a random trajectory that covers this transition
        # Prefer one already in must_train (to minimize locked trajectories)
        already_in = [i for i in traj_indices if i in must_train]
        if already_in:
            continue  # already covered
        must_train.add(rng.choice(traj_indices))
    
    # Remaining trajectories can be freely split
    free_indices = [i for i in range(len(trajectories)) if i not in must_train]
    rng.shuffle(free_indices)
    
    n_test_target = max(1, int(len(trajectories) * test_ratio))
    n_test_available = min(n_test_target, len(free_indices))
    
    test_idx = set(free_indices[:n_test_available])
    train_idx = must_train | set(free_indices[n_test_available:])
    
    train = [trajectories[i] for i in sorted(train_idx)]
    test = [trajectories[i] for i in sorted(test_idx)]
    
    # Verify coverage
    train_transitions = set()
    for traj in train:
        for t in range(len(traj) - 1):
            train_transitions.add((traj[t], traj[t + 1]))
    
    test_transitions = set()
    for traj in test:
        for t in range(len(traj) - 1):
            test_transitions.add((traj[t], traj[t + 1]))
    
    unseen = test_transitions - train_transitions
    coverage = 100 * (1 - len(unseen) / max(len(test_transitions), 1))
    
    print(f"  Split: {len(train)} train / {len(test)} test")
    print(f"  Transition coverage: {coverage:.1f}% "
          f"({len(test_transitions)} test transitions, "
          f"{len(unseen)} unseen)")
    
    return train, test


######### TRAJECTORIES EXTRACTION 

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

    return team_propagators, team_masks, team_raw_traj


###### FULL PIPELINE B FOR THE HMM MODEL ######

# ═══════════════════════════════════════════════════════════════════════════════
# 1. STRUCTURAL MATRICES
# ═══════════════════════════════════════════════════════════════════════════════
 
@njit(cache=True)
def compute_S_B_jit(H):
    V, K = H.shape
    S = np.empty((V, K))
    B = np.empty((K, V))
    for v in range(V):
        rs = 0.0
        for e in range(K):
            rs += H[v, e]
        for e in range(K):
            S[v, e] = H[v, e] / rs if rs > 0 else 1.0 / K
    for e in range(K):
        cs = 0.0
        for v in range(V):
            cs += H[v, e]
        for v in range(V):
            B[e, v] = H[v, e] / cs if cs > 0 else 1.0 / V
    return S, B
 
 
def compute_S_B(H):
    return compute_S_B_jit(H)
 
 
# ═══════════════════════════════════════════════════════════════════════════════
# 2. NULL MODELS
# ═══════════════════════════════════════════════════════════════════════════════
 
def compute_null_SB(S, B):
    return S @ B
 
 
def compute_null_empirical(trajectories, n_vertices):
    """
    Computes the empirical first-order Markov transition matrix 
    using Add-alpha smoothing to prevent log(0) on unseen test transitions.
    """
    # 1. Tally raw empirical counts
    C = np.zeros((n_vertices, n_vertices))
    for traj in trajectories:
        for t in range(len(traj) - 1):
            C[traj[t], traj[t + 1]] += 1.0
        
    
    # 2. Normalize to create valid probability distributions
    row_sums = C.sum(axis=1, keepdims=True)
    P_null_emp = C / row_sums
    
    return P_null_emp
 
 
# ═══════════════════════════════════════════════════════════════════════════════
# 3. FORWARD / BACKWARD (unchanged from hmm_fast)
# ═══════════════════════════════════════════════════════════════════════════════
 
@njit(cache=True)
def _forward(traj, S, B, T):
    T_len = len(traj)
    K = S.shape[1]
    alpha = np.zeros((T_len, K))
    log_scales = np.zeros(T_len)
 
    v0 = traj[0]
    for e in range(K):
        alpha[0, e] = S[v0, e]
    scale = 0.0
    for e in range(K):
        scale += alpha[0, e]
    if scale > 0:
        for e in range(K):
            alpha[0, e] /= scale
    log_scales[0] = np.log(scale) if scale > 0 else -1e10
 
    for t in range(T_len - 1):
        v_curr = traj[t]
        v_next = traj[t + 1]
 
        phi_denom = np.zeros(K)
        for ep in range(K):
            s = 0.0
            for ee in range(K):
                s += T[ep, ee] * S[v_curr, ee]
            phi_denom[ep] = s
 
        for e in range(K):
            acc = 0.0
            for ep in range(K):
                if phi_denom[ep] > 0:
                    phi_val = T[ep, e] * S[v_curr, e] / phi_denom[ep]
                else:
                    phi_val = 1.0 / K
                acc += alpha[t, ep] * phi_val
            alpha[t + 1, e] = B[e, v_next] * acc
 
        scale = 0.0
        for e in range(K):
            scale += alpha[t + 1, e]
        if scale > 0:
            for e in range(K):
                alpha[t + 1, e] /= scale
        log_scales[t + 1] = np.log(scale) if scale > 0 else -1e10
 
    return alpha, log_scales
 
 
@njit(cache=True)
def _backward(traj, S, B, T):
    T_len = len(traj)
    K = S.shape[1]
    beta = np.zeros((T_len, K))
    for e in range(K):
        beta[T_len - 1, e] = 1.0
 
    for t in range(T_len - 2, -1, -1):
        v_curr = traj[t]
        v_next = traj[t + 1]
 
        phi_denom = np.zeros(K)
        for ep in range(K):
            s = 0.0
            for ee in range(K):
                s += T[ep, ee] * S[v_curr, ee]
            phi_denom[ep] = s
 
        for ep in range(K):
            acc = 0.0
            for e in range(K):
                if phi_denom[ep] > 0:
                    phi_val = T[ep, e] * S[v_curr, e] / phi_denom[ep]
                else:
                    phi_val = 1.0 / K
                acc += phi_val * B[e, v_next] * beta[t + 1, e]
            beta[t, ep] = acc
 
        scale = 0.0
        for e in range(K):
            scale += beta[t, e]
        if scale > 0:
            for e in range(K):
                beta[t, e] /= scale
 
    return beta
 
 
# ═══════════════════════════════════════════════════════════════════════════════
# 4. FUSED E+M KERNEL: accumulate T_counts and H_grad without storing xi
# ═══════════════════════════════════════════════════════════════════════════════
@njit(cache=True)
def _fused_estep_mstep(traj, alpha, beta, S, B, T, H, col_sums, row_sums, n_total):
    T_len = len(traj)
    K = S.shape[1]
    V = S.shape[0]

    # Gamma
    gamma = np.zeros((T_len, K))
    for t in range(T_len):
        s = 0.0
        for e in range(K):
            gamma[t, e] = alpha[t, e] * beta[t, e]
            s += gamma[t, e]
        if s > 0:
            for e in range(K):
                gamma[t, e] /= s

    T_grad = np.zeros((K, K))
    H_grad = np.zeros((V, K))

    # ── Init ──
    v0 = traj[0]
    if row_sums[v0] > 0:
        for ehat in range(K):
            if H[v0, ehat] > 0:
                H_grad[v0, ehat] += gamma[0, ehat] / H[v0, ehat] - 1.0 / row_sums[v0]

    # ── Precompute global emission denominator ──
    gamma_sum = np.zeros(K)
    for t in range(1, T_len):
        for ehat in range(K):
            gamma_sum[ehat] += gamma[t, ehat]

    for t in range(T_len - 1):
        v_curr = traj[t]
        v_next = traj[t + 1]

        # phi_denom with raw H
        phi_denom = np.zeros(K)
        for ep in range(K):
            s = 0.0
            for ee in range(K):
                s += T[ep, ee] * H[v_curr, ee]
            phi_denom[ep] = s

        # Compute xi_t
        xi_t = np.zeros((K, K))
        total = 0.0
        for ep in range(K):
            for e in range(K):
                if phi_denom[ep] > 0:
                    phi_val = T[ep, e] * H[v_curr, e] / phi_denom[ep]
                else:
                    phi_val = 1.0 / K
                val = alpha[t, ep] * phi_val * B[e, v_next] * beta[t + 1, e]
                xi_t[ep, e] = val
                total += val

        if total > 0:
            for ep in range(K):
                for e in range(K):
                    xi_t[ep, e] /= total

        # ── T gradient ──
        # ∂Q/∂T_{e',ê} = ξ_t(e',ê)/T_{e',ê} - ξ_row[e']*H_{v,ê}/φ_denom[e']
        for ep in range(K):
            xi_row_ep = 0.0
            for e in range(K):
                xi_row_ep += xi_t[ep, e]
            for ehat in range(K):
                if T[ep, ehat] > 0:
                    T_grad[ep, ehat] += xi_t[ep, ehat] / T[ep, ehat]
                if phi_denom[ep] > 0:
                    T_grad[ep, ehat] -= xi_row_ep * H[v_curr, ehat] / phi_denom[ep]

        # ── H transition gradient ──
        xi_col = np.zeros(K)
        xi_row = np.zeros(K)
        for ep in range(K):
            for e in range(K):
                xi_col[e]  += xi_t[ep, e]
                xi_row[ep] += xi_t[ep, e]

        for ehat in range(K):
            if H[v_curr, ehat] > 0:
                H_grad[v_curr, ehat] += xi_col[ehat] / H[v_curr, ehat]
            denom_term = 0.0
            for ep in range(K):
                if phi_denom[ep] > 0:
                    denom_term += T[ep, ehat] * xi_row[ep] / phi_denom[ep]
            H_grad[v_curr, ehat] -= denom_term

        # ── Emission numerator ──
        for ehat in range(K):
            if H[v_next, ehat] > 0:
                H_grad[v_next, ehat] += gamma[t + 1, ehat] / H[v_next, ehat]

    # ── Emission denominator: global ──
    for v in range(V):
        for ehat in range(K):
            if col_sums[ehat] > 0:
                H_grad[v, ehat] -= gamma_sum[ehat] / col_sums[ehat]

    return gamma, T_grad, H_grad



@njit(cache=True)
def _fused_estep_mstep_fixed_T(traj, alpha, beta, S, B, T, H, col_sums, row_sums, n_total):
    T_len = len(traj)
    K = S.shape[1]
    V = S.shape[0]

    # Gamma
    gamma = np.zeros((T_len, K))
    for t in range(T_len):
        s = 0.0
        for e in range(K):
            gamma[t, e] = alpha[t, e] * beta[t, e]
            s += gamma[t, e]
        if s > 0:
            for e in range(K):
                gamma[t, e] /= s

    H_grad = np.zeros((V, K))

    # ── Init ──
    v0 = traj[0]
    if row_sums[v0] > 0:
        for ehat in range(K):
            if H[v0, ehat] > 0:
                H_grad[v0, ehat] += gamma[0, ehat] / H[v0, ehat] - 1.0 / row_sums[v0]

    # ── Precompute global emission denominator sum_{t=2}^{T} gamma_t(ehat) ──
    gamma_sum = np.zeros(K)
    for t in range(1, T_len):
        for ehat in range(K):
            gamma_sum[ehat] += gamma[t, ehat]

    for t in range(T_len - 1):
        v_curr = traj[t]
        v_next = traj[t + 1]

        # phi_denom with raw H
        phi_denom = np.zeros(K)
        for ep in range(K):
            s = 0.0
            for ee in range(K):
                s += T[ep, ee] * H[v_curr, ee]
            phi_denom[ep] = s

        # Compute xi_t
        xi_t = np.zeros((K, K))
        total = 0.0
        for ep in range(K):
            for e in range(K):
                if phi_denom[ep] > 0:
                    phi_val = T[ep, e] * H[v_curr, e] / phi_denom[ep]
                else:
                    phi_val = 1.0 / K
                val = alpha[t, ep] * phi_val * B[e, v_next] * beta[t + 1, e]
                xi_t[ep, e] = val
                total += val

        if total > 0:
            for ep in range(K):
                for e in range(K):
                    xi_t[ep, e] /= total

        # ── Transition gradient ──
        xi_col = np.zeros(K)
        xi_row = np.zeros(K)
        for ep in range(K):
            for e in range(K):
                xi_col[e]  += xi_t[ep, e]
                xi_row[ep] += xi_t[ep, e]

        for ehat in range(K):
            if H[v_curr, ehat] > 0:
                H_grad[v_curr, ehat] += xi_col[ehat] / H[v_curr, ehat]
            denom_term = 0.0
            for ep in range(K):
                if phi_denom[ep] > 0:
                    denom_term += T[ep, ehat] * xi_row[ep] / phi_denom[ep]
            H_grad[v_curr, ehat] -= denom_term

        # ── Emission numerator: fires only when v_t = v_next ──
        for ehat in range(K):
            if H[v_next, ehat] > 0:
                H_grad[v_next, ehat] += gamma[t + 1, ehat] / H[v_next, ehat]

    # ── Emission denominator: global over all V ──
    for v in range(V):
        for ehat in range(K):
            if col_sums[ehat] > 0:
                H_grad[v, ehat] -= gamma_sum[ehat] / col_sums[ehat]

    return gamma, H_grad


@njit(cache=True)
def _fused_estep_mstep_old(traj, alpha, beta, S, B, T, H, col_sums, row_sums, n_total):
    """
    For a single trajectory, compute:
      - gamma (T_len, K)
      - T_counts (K, K): accumulated xi sum for T update
      - H_grad (V, K): accumulated gradient for H update
 
    xi_t(e', e) is computed, used, and discarded at each t.
    Never stored as a full (T_len-1, K, K) tensor.
    """
    T_len = len(traj)
    K = S.shape[1]
    V = S.shape[0]
 
    # Gamma
    gamma = np.zeros((T_len, K))
    for t in range(T_len):
        s = 0.0
        for e in range(K):
            gamma[t, e] = alpha[t, e] * beta[t, e]
            s += gamma[t, e]
        if s > 0:
            for e in range(K):
                gamma[t, e] /= s
 
    # Accumulate T_counts and H_grad from xi, one timestep at a time
    T_counts = np.zeros((K, K))
    H_grad = np.zeros((V, K))
 
     # ── Init gradient: γ_1(e) contributes through S[v_0, e] ──
    v0 = traj[0]
    rs_v0 = row_sums[v0]
    if rs_v0 > 0:
        for e in range(K):
            if H[v0, e] > 0:
                H_grad[v0, e] += gamma[0, e] *(1/ H[v0, e] - 1.0 / rs_v0)
                
    for t in range(T_len - 1):
        v_curr = traj[t]
        v_next = traj[t + 1]
 
        # Compute phi
        phi_denom = np.zeros(K)
        for ep in range(K):
            s = 0.0
            for ee in range(K):
                s += T[ep, ee] * S[v_curr, ee]
            phi_denom[ep] = s
 
        # Compute xi_t, accumulate into T_counts, compute xi_t marginals for H_grad
        # xi_t[ep, e] = alpha[t, ep] * phi[ep, e] * B[e, v_next] * beta[t+1, e]
        xi_t = np.zeros((K, K))
        total = 0.0
        for ep in range(K):
            for e in range(K):
                if phi_denom[ep] > 0:
                    phi_val = T[ep, e] * S[v_curr, e] / phi_denom[ep]
                else:
                    phi_val = 1.0 / K
                val = alpha[t, ep] * phi_val * B[e, v_next] * beta[t + 1, e]
                xi_t[ep, e] = val
                total += val
 
        # Normalize
        if total > 0:
            for ep in range(K):
                for e in range(K):
                    xi_t[ep, e] /= total
 
        # Accumulate T_counts
        for ep in range(K):
            for e in range(K):
                T_counts[ep, e] += xi_t[ep, e]
 
        # H gradient: switch term at v_curr
        # Need xi_t.sum(axis=1) = marginal over target edge
        for ep in range(K):
            xi_sum_ep = 0.0
            for e in range(K):
                xi_sum_ep += xi_t[ep, e]
            rs = row_sums[v_curr]
            if rs > 0:
                H_grad[v_curr, ep] += xi_sum_ep * (1.0 / rs - H[v_curr, ep] / (rs * rs))
 
        # H gradient: emission term at v_next
        for e in range(K):
            cs = col_sums[e]
            if cs > 0:
                H_grad[v_next, e] += gamma[t + 1, e] * (1.0 / cs - H[v_next, e] / (cs * cs))
 
    return gamma, T_counts, H_grad


@njit(cache=True)
def _fused_estep_mstep_fixed_T_old(traj, alpha, beta, S, B, T, H, col_sums, row_sums, n_total):
    """
    For a single trajectory, compute:
      - gamma (T_len, K)
      - H_grad (V, K): accumulated gradient for H update
 
    xi_t(e', e) is computed, used, and discarded at each t.
    Never stored as a full (T_len-1, K, K) tensor.
    """
    T_len = len(traj)
    K = S.shape[1]
    V = S.shape[0]
 
    # Gamma
    gamma = np.zeros((T_len, K))
    for t in range(T_len):
        s = 0.0
        for e in range(K):
            gamma[t, e] = alpha[t, e] * beta[t, e]
            s += gamma[t, e]
        if s > 0:
            for e in range(K):
                gamma[t, e] /= s
 
    # Accumulate H_grad from xi, one timestep at a time
    H_grad = np.zeros((V, K))
 
     # ── Init gradient: γ_1(e) contributes through S[v_0, e] ──
    v0 = traj[0]
    rs_v0 = row_sums[v0]
    if rs_v0 > 0:
        for e in range(K):
            if H[v0, e] > 0:
                H_grad[v0, e] += gamma[0, e] *(1/ H[v0, e] - 1.0 / rs_v0)
                
    for t in range(T_len - 1):
        v_curr = traj[t]
        v_next = traj[t + 1]
 
        # Compute phi
        phi_denom = np.zeros(K)
        for ep in range(K):
            s = 0.0
            for ee in range(K):
                s += T[ep, ee] * S[v_curr, ee]
            phi_denom[ep] = s
 
        # Compute xi_t, accumulate into T_counts, compute xi_t marginals for H_grad
        # xi_t[ep, e] = alpha[t, ep] * phi[ep, e] * B[e, v_next] * beta[t+1, e]
        xi_t = np.zeros((K, K))
        total = 0.0
        for ep in range(K):
            for e in range(K):
                if phi_denom[ep] > 0:
                    phi_val = T[ep, e] * S[v_curr, e] / phi_denom[ep]
                else:
                    phi_val = 1.0 / K
                val = alpha[t, ep] * phi_val * B[e, v_next] * beta[t + 1, e]
                xi_t[ep, e] = val
                total += val
 
        # Normalize
        if total > 0:
            for ep in range(K):
                for e in range(K):
                    xi_t[ep, e] /= total
 
        # H gradient: switch term at v_curr
        # Need xi_t.sum(axis=1) = marginal over target edge
        for ep in range(K):
            xi_sum_ep = 0.0
            for e in range(K):
                xi_sum_ep += xi_t[ep, e]
            rs = row_sums[v_curr]
            if rs > 0:
                H_grad[v_curr, ep] += xi_sum_ep * (1.0 / rs - H[v_curr, ep] / (rs * rs))
 
        # H gradient: emission term at v_next
        for e in range(K):
            cs = col_sums[e]
            if cs > 0:
                H_grad[v_next, e] += gamma[t + 1, e] * (1.0 / cs - H[v_next, e] / (cs * cs))
 
    return gamma, H_grad

# ═══════════════════════════════════════════════════════════════════════════════
# 5. LOG-LIKELIHOODS (OK)
# ═══════════════════════════════════════════════════════════════════════════════
 
def log_likelihood_hmm(trajectories, S, B, T):
    total_ll, total_steps = 0.0, 0
    for traj in trajectories:
        if len(traj) < 2:
            continue
        _, log_scales = _forward(np.asarray(traj, dtype=np.int64), S, B, T)
        total_ll += log_scales.sum()
        total_steps += len(traj) - 1
    return total_ll / max(total_steps, 1)
 
 
def log_likelihood_null(trajectories, P_null, eps=1e-10, quiet=False):
    total_ll, total_steps = 0.0, 0
    n_unseen = 0
    for traj in trajectories:
        for t in range(len(traj) - 1):
            p = P_null[traj[t], traj[t + 1]]
            if p <= eps * 10:  # Flag true zeroes
                n_unseen += 1
            total_ll += np.log(p + eps)
            total_steps += 1
            
    unseen_frac = n_unseen / max(total_steps, 1)
    if n_unseen > 0 and not quiet:
        print(f"  ⚠ {n_unseen}/{total_steps} transitions unseen "
              f"in null ({100*unseen_frac:.1f}%)")
    return total_ll / max(total_steps, 1), unseen_frac
 
 
# ═══════════════════════════════════════════════════════════════════════════════
# 6. ENTROPY (OK)
# ═══════════════════════════════════════════════════════════════════════════════

@njit(cache=True)
def h_entropy_jit(H):
    V, K = H.shape
    total = 0.0
    for v in range(V):
        rs = 0.0
        for e in range(K):
            rs += H[v, e]
        for e in range(K):
            s = H[v, e] / rs if rs > 0 else 1.0 / K
            if s > 0:
                total -= s * np.log(s)
    return total / V
 
def h_entropy(H, eps=0):
    return float(h_entropy_jit(H))
 
 
# ═══════════════════════════════════════════════════════════════════════════════
# 7. BAUM-WELCH — FUSED (no xi storage)
# ═══════════════════════════════════════════════════════════════════════════════
def baum_welch(
    train_trajs: List[List[int]],
    n_vertices: int,
    K: int,
    test_trajs: Optional[List[List[int]]] = None,
    n_iter: int = 50,
    lr_H: float = 0.05,
    lr_T: float = 0.01,
    tol: float = 1e-4,
    lam: float = 0.1,
    seed: int = 42,
    verbose: bool = True,
) -> Dict:

    rng = np.random.default_rng(seed)
    H = rng.dirichlet(np.ones(K), size=n_vertices) * n_vertices
    T_mat = rng.dirichlet(np.ones(K), size=K)

    print('BAUM-WELCH Initialization Done')

    P_null_emp = compute_null_empirical(train_trajs, n_vertices)

    hist = {
        "train_ll_hmm": [], "train_ll_null_sb": [], "train_ll_null_emp": [],
        "test_ll_hmm": [],  "test_ll_null_sb": [],  "test_ll_null_emp": [],
    }
    prev_ll = -np.inf

    valid_trajs_all = [t for t in train_trajs if len(t) >= 2]
    ll_emp_train, _ = log_likelihood_null(valid_trajs_all, P_null_emp)
    print('Empirical Markovian Null Likelihood Estimated')
    if test_trajs is not None:
        valid_test_all = [t for t in test_trajs if len(t) >= 2]
        ll_emp_test, _ = log_likelihood_null(valid_test_all, P_null_emp)

    train_arrays = [np.asarray(t, dtype=np.int64) for t in valid_trajs_all]

    iter_bar = tqdm(range(n_iter), desc="EM", disable=not verbose)
    for iteration in iter_bar:
        S, B = compute_S_B(H)
        print()
        col_sums = H.sum(axis=0)
        row_sums = H.sum(axis=1)

        # ── Fused E-step + M-step accumulation ──────────────────────────
        T_grad_total = np.zeros((K, K))      # FIXED: was T_counts_total
        H_grad_total = np.zeros((n_vertices, K))
        total_ll = 0.0
        total_steps = 0
        n_total = len(train_arrays)

        for i, traj_arr in enumerate(train_arrays):
            if verbose and (i + 1) % max(1, n_total // 20) == 0:
                pct = 100 * (i + 1) / n_total
                print(f"\r  Iter {iteration+1:3d} | {pct:5.1f}% ({i+1}/{n_total})",
                    end="", flush=True)

            alpha, log_scales = _forward(traj_arr, S, B, T_mat)
            beta = _backward(traj_arr, S, B, T_mat)

            _, T_grad, H_grad = _fused_estep_mstep(
                traj_arr, alpha, beta, S, B, T_mat, H, col_sums, row_sums, n_total)

            T_grad_total += T_grad          # FIXED: was T_counts_total += T_counts
            H_grad_total += H_grad
            total_ll += log_scales.sum()
            total_steps += len(traj_arr) - 1

        if verbose:
            print()
        ll_hmm_train = total_ll / max(total_steps, 1)

        # ── M-step T: projected gradient ascent ──────────────────────
        T_mat = T_mat + lr_T * T_grad_total / n_total
        T_mat = np.clip(T_mat, 1e-10, None)
        T_mat = T_mat / T_mat.sum(axis=1, keepdims=True)

        # ── M-step H: projected gradient step ────────────────────────
        H = H + lr_H * H_grad_total / n_total
        H = np.clip(H, 1e-10, None)
        H = H / H.sum(axis=0, keepdims=True) * n_vertices

        # ── Evaluate ─────────────────────────────────────────────────
        S, B = compute_S_B(H)
        P_null_sb = compute_null_SB(S, B)
        ll_sb_train, _ = log_likelihood_null(valid_trajs_all, P_null_sb)

        hist["train_ll_hmm"].append(ll_hmm_train)
        hist["train_ll_null_sb"].append(ll_sb_train)
        hist["train_ll_null_emp"].append(ll_emp_train)

        if test_trajs is not None:
            ll_hmm_test = log_likelihood_hmm(valid_test_all, S, B, T_mat)
            ll_sb_test, _ = log_likelihood_null(valid_test_all, P_null_sb)
            hist["test_ll_hmm"].append(ll_hmm_test)
            hist["test_ll_null_sb"].append(ll_sb_test)
            hist["test_ll_null_emp"].append(ll_emp_test)

        ent = h_entropy(H)
        ll_reg = ll_hmm_train - lam * ent
        if verbose:
            print(f"  Iter {iteration+1:3d} | LL_HMM={ll_hmm_train:.4f}  "
                  f"LL_SB={ll_sb_train:.4f}  LL_emp={ll_emp_train:.4f}  "
                  f"ent={ent:.4f}")

        if abs(ll_reg - prev_ll) < tol:
            if verbose:
                print(f"  Converged at iteration {iteration+1}")
            break
        prev_ll = ll_reg

    S, B = compute_S_B(H)
    P_null_sb = compute_null_SB(S, B)
    if ll_hmm_train < -100:
        print(f"  ⚠ WARNING: LL_HMM = {ll_hmm_train:.1f} — "
            f"some trajectories have near-zero probability. "
            f"Check K or data quality.")
    return {
        "T": T_mat, "H": H, "S": S, "B": B,
        "P_null_sb": P_null_sb, "P_null_emp": P_null_emp,
        "ll_hmm": ll_hmm_train,
        "ll_null_sb": ll_sb_train, "ll_null_emp": ll_emp_train,
        "Lambda_sb": ll_hmm_train - ll_sb_train,
        "Lambda_emp": ll_hmm_train - ll_emp_train,
        "entropy_H": ent,
        "history": hist,
    }
 
 
def train_null_sb_model(
    train_trajs: List[List[int]],
    n_vertices: int,
    K: int,
    test_trajs: Optional[List[List[int]]] = None,
    n_iter: int = 50,
    lr_H: float = 0.05,
    tol: float = 1e-4,
    lam: float = 0.1,
    seed: int = 42,
    verbose: bool = True,
) -> Dict:
 
    
    rng = np.random.default_rng(seed)

    H = rng.dirichlet(np.ones(K), size=n_vertices) * n_vertices
    T_fixed = np.ones((K, K)) / K

    print('BAUM-WELCH Initialization Done')
  
    hist = {
        "train_ll_null_sb": [],
       "test_ll_null_sb": [],
    }
    prev_ll = -np.inf
 
    valid_trajs_all = [t for t in train_trajs if len(t) >= 2] 
    train_arrays = [np.asarray(t, dtype=np.int64) for t in valid_trajs_all]

    if test_trajs is not None:
        valid_test_all = [t for t in test_trajs if len(t) >= 2]

    iter_bar = tqdm(range(n_iter), desc="EM", disable=not verbose)
    for iteration in iter_bar:
        S, B = compute_S_B(H)
        col_sums = H.sum(axis=0)
        row_sums = H.sum(axis=1)
 
        # ── Fused E-step + M-step accumulation ──────────────────────────
        H_grad_total = np.zeros((n_vertices, K))
        total_ll = 0.0
        total_steps = 0
        n_total = len(train_arrays)

        for i, traj_arr in enumerate(train_arrays):
            if verbose and (i + 1) % max(1, n_total // 20) == 0:
                pct = 100 * (i + 1) / n_total
                print(f"\r  Iter {iteration+1:3d} | {pct:5.1f}% ({i+1}/{n_total})", 
                    end="", flush=True)
            
            alpha, log_scales = _forward(traj_arr, S, B, T_fixed)
            beta = _backward(traj_arr, S, B, T_fixed)
 
            _, H_grad = _fused_estep_mstep_fixed_T(
                traj_arr, alpha, beta, S, B, T_fixed, H, col_sums, row_sums, n_total)
 
            H_grad_total += H_grad
            total_ll += log_scales.sum()
            total_steps += len(traj_arr) - 1
 
        if verbose:
            print()  # newline after progress
        ll_hmm_train = total_ll / max(total_steps, 1)
 
        # ── M-step H: projected gradient step ─────────────────────────
        H = H + lr_H * H_grad_total / n_total
        H = np.clip(H, 1e-10, None)
        H = H / H.sum(axis=0, keepdims=True) * n_vertices
 
        # ── Evaluate ──────────────────────────────────────────────────
        S, B = compute_S_B(H)
        P_null_sb = compute_null_SB(S, B)
        ll_sb_train, _ = log_likelihood_null(valid_trajs_all, P_null_sb) 
        
        hist["train_ll_null_sb"].append(ll_sb_train)
 
        if test_trajs is not None:
            ll_sb_test, _ = log_likelihood_null(valid_test_all, P_null_sb)
            hist["test_ll_null_sb"].append(ll_sb_test)
 
        ent = h_entropy(H)
        ll_reg = ll_sb_train - lam * ent
        if verbose:
            print(f"  Iter {iteration+1:3d} |"
                  f"LL_SB={ll_sb_train:.4f}"
                  f"ent={ent:.4f}")
 
        if abs(ll_reg - prev_ll) < tol:
            if verbose:
                print(f"  Converged at iteration {iteration+1}")
            break
        prev_ll = ll_reg
 
    S, B = compute_S_B(H)
    P_null_sb = compute_null_SB(S, B)
    if ll_hmm_train < -100:
        print(f"  ⚠ WARNING: SB Model = {ll_hmm_train:.1f} — "
            f"some trajectories have near-zero probability. "
            f"Check K or data quality.")
    return {
        "H": H, "S": S, "B": B,
        "P_null_sb": P_null_sb,
        "ll_sb_train": ll_sb_train,
        "history": hist
    }
 

# ═══════════════════════════════════════════════════════════════════════════════
# 8. PIPELINE A: FIXED H
# ═══════════════════════════════════════════════════════════════════════════════
 
@njit(cache=True)
def _fused_estep_T_only(traj, alpha, beta, S, B, T):
    """Fused E-step for fixed H: only accumulate T_counts."""
    T_len = len(traj)
    K = S.shape[1]
    T_counts = np.zeros((K, K))
 
    for t in range(T_len - 1):
        v_curr = traj[t]
        v_next = traj[t + 1]
 
        phi_denom = np.zeros(K)
        for ep in range(K):
            s = 0.0
            for ee in range(K):
                s += T[ep, ee] * S[v_curr, ee]
            phi_denom[ep] = s
 
        total = 0.0
        xi_t = np.zeros((K, K))
        for ep in range(K):
            for e in range(K):
                if phi_denom[ep] > 0:
                    phi_val = T[ep, e] * S[v_curr, e] / phi_denom[ep]
                else:
                    phi_val = 1.0 / K
                val = alpha[t, ep] * phi_val * B[e, v_next] * beta[t + 1, e]
                xi_t[ep, e] = val
                total += val
 
        if total > 0:
            for ep in range(K):
                for e in range(K):
                    xi_t[ep, e] /= total
 
        for ep in range(K):
            for e in range(K):
                T_counts[ep, e] += xi_t[ep, e]
 
    return T_counts
 
def baum_welch_fixed_H(
    train_trajs: List[List[int]],
    H_fixed: np.ndarray,
    test_trajs: Optional[List[List[int]]] = None,
    n_iter: int = 50,
    tol: float = 1e-4,
    seed: int = 42,
    verbose: bool = True,
) -> Dict:
    
    n_vertices, K = H_fixed.shape
    rng = np.random.default_rng(seed)
 
    S, B = compute_S_B(H_fixed)
    
    # Initialize T uniformly or strictly random. 
    T_mat = rng.dirichlet(np.ones(K), size=K)
 
    P_null_sb = compute_null_SB(S, B)
    P_null_emp = compute_null_empirical(train_trajs, n_vertices)
 
    valid_trajs_all = [t for t in train_trajs if len(t) >= 2]
    
    # CORRECTED: Unpack the tuple returns from the updated log_likelihood_null
    ll_emp_train, _ = log_likelihood_null(valid_trajs_all, P_null_emp, quiet=True)
    ll_sb_train, _ = log_likelihood_null(valid_trajs_all, P_null_sb, quiet=True)
 
    if test_trajs is not None:
        valid_test_all = [t for t in test_trajs if len(t) >= 2]
        ll_emp_test, _ = log_likelihood_null(valid_test_all, P_null_emp, quiet=True)
        ll_sb_test, _ = log_likelihood_null(valid_test_all, P_null_sb, quiet=True)
 
    hist = {
        "train_ll_hmm": [], "train_ll_null_sb": [], "train_ll_null_emp": [],
        "test_ll_hmm": [],  "test_ll_null_sb": [],  "test_ll_null_emp": [],
    }
    prev_ll = -np.inf
 
    train_arrays = [np.asarray(t, dtype=np.int64) for t in valid_trajs_all]
 
    for iteration in range(n_iter):
        T_counts_total = np.zeros((K, K))
        total_ll = 0.0
        total_steps = 0
 
        for traj_arr in train_arrays:
            alpha, log_scales = _forward(traj_arr, S, B, T_mat)
            beta = _backward(traj_arr, S, B, T_mat)
            
            # Assuming you have a fused function for T only based on your snippet
            T_counts = _fused_estep_T_only(traj_arr, alpha, beta, S, B, T_mat)
            T_counts_total += T_counts
            total_ll += log_scales.sum()
            total_steps += len(traj_arr) - 1
 
        ll_hmm_train = total_ll / max(total_steps, 1)
 
        # M-Step for T
        T_row_sums = T_counts_total.sum(axis=1, keepdims=True)
        T_row_sums = np.where(T_row_sums > 0, T_row_sums, 1.0)
        T_mat = T_counts_total / T_row_sums
 
        hist["train_ll_hmm"].append(ll_hmm_train)
        hist["train_ll_null_sb"].append(ll_sb_train)
        hist["train_ll_null_emp"].append(ll_emp_train)
 
        if test_trajs is not None:
            ll_hmm_test = log_likelihood_hmm(valid_test_all, S, B, T_mat)
            hist["test_ll_hmm"].append(ll_hmm_test)
            hist["test_ll_null_sb"].append(ll_sb_test)
            hist["test_ll_null_emp"].append(ll_emp_test)
 
        if verbose:
            print(f"  Iter {iteration+1:3d} | LL_HMM={ll_hmm_train:.4f}  "
                  f"LL_SB={ll_sb_train:.4f}  LL_emp={ll_emp_train:.4f}")
 
        if abs(ll_hmm_train - prev_ll) < tol:
            if verbose:
                print(f"  Converged at iteration {iteration+1}")
            break
        prev_ll = ll_hmm_train
 
    return {
        "T": T_mat, "H": H_fixed, "S": S, "B": B,
        "P_null_sb": P_null_sb, "P_null_emp": P_null_emp,
        "ll_hmm": ll_hmm_train,
        "ll_null_sb": ll_sb_train, "ll_null_emp": ll_emp_train,
        "Lambda_sb": ll_hmm_train - ll_sb_train,
        "Lambda_emp": ll_hmm_train - ll_emp_train,
        "history": hist,
    }
 
 
# ═══════════════════════════════════════════════════════════════════════════════
# 9. K-FOLD CV
# ═══════════════════════════════════════════════════════════════════════════════
 
def kfold_select_K(
    trajectories, n_vertices, K_range,
    n_folds=5, n_iter=50, lr_H=0.05, lam=0.1, seed=42, verbose=True,
):
    rng = np.random.default_rng(seed)
    indices = np.arange(len(trajectories))
    rng.shuffle(indices)
    folds = np.array_split(indices, n_folds)
 
    results = {}
    for K in K_range:
        if verbose:
            print(f"\n{'='*55}\n  K-fold CV: K = {K}  ({n_folds} folds)\n{'='*55}")
 
        fold_metrics = []
        for fold_idx in range(n_folds):
            test_idx = folds[fold_idx]
            train_idx = np.concatenate([folds[i] for i in range(n_folds) if i != fold_idx])
            train_t = [trajectories[i] for i in train_idx]
            test_t = [trajectories[i] for i in test_idx]
 
            res = baum_welch(train_t, n_vertices, K,
                             test_trajs=test_t, n_iter=n_iter,
                             lr_H=lr_H, lam=lam,
                             seed=seed + fold_idx, verbose=True) # Suppressed to keep CV clean
 


            # ── 1. Extract Train Metrics (computed inside baum_welch) ──
            train_ll_h = res["ll_hmm"]
            train_lam_sb = res["Lambda_sb"]
            train_lam_emp = res["Lambda_emp"]

            # ── 2. Evaluate Test Metrics ──
            valid_test = [t for t in test_t if len(t) >= 2]
            test_ll_h = log_likelihood_hmm(valid_test, res["S"], res["B"], res["T"])
            test_ll_sb, _ = log_likelihood_null(valid_test, res["P_null_sb"])
 
                
            fold_metrics.append({
                "train_ll_hmm": train_ll_h,
                "train_Lambda_sb": train_lam_sb,
                "train_Lambda_emp": train_lam_emp,
                "test_ll_hmm": test_ll_h,
                "test_Lambda_sb": test_ll_h - test_ll_sb,
            })
            if verbose:
                print(f"  Fold {fold_idx+1}/{n_folds} | "
                      f"TRAIN: LL={train_ll_h:.4f} Λ_SB={train_lam_sb:.4f} | "
                      f"TEST: LL={test_ll_h:.4f} Λ_SB={test_ll_h-test_ll_sb:.4f}")



        results[K] = {
            # Train Stats
            "mean_train_ll_hmm":     float(np.mean([m["train_ll_hmm"] for m in fold_metrics])),
            "std_train_ll_hmm":      float(np.std([m["train_ll_hmm"] for m in fold_metrics])),
            "mean_train_Lambda_sb":  float(np.mean([m["train_Lambda_sb"] for m in fold_metrics])),
            "std_train_Lambda_sb":   float(np.std([m["train_Lambda_sb"] for m in fold_metrics])),

            # Test Stats
            "mean_test_ll_hmm":     float(np.mean([m["test_ll_hmm"] for m in fold_metrics])),
            "std_test_ll_hmm":      float(np.std([m["test_ll_hmm"] for m in fold_metrics])),
            "mean_test_Lambda_sb":  float(np.mean([m["test_Lambda_sb"] for m in fold_metrics])),
            "std_test_Lambda_sb":   float(np.std([m["test_Lambda_sb"] for m in fold_metrics])),
            
            "K": K,
        }
 
    # Selection criteria must remain rigorously tied to Test performance, never Train.
    best_K = max(results, key=lambda k: results[k]["mean_test_ll_hmm"])
    
    return {"cv_results": results, "best_K": best_K, "n_folds": n_folds}
 

def kfold_select_K_SB(
    trajectories, n_vertices, K_range,
    n_folds=5, n_iter=50, lr_H=0.05, lam=0.1, seed=42, verbose=True,
):
    rng = np.random.default_rng(seed)
    indices = np.arange(len(trajectories))
    rng.shuffle(indices)
    folds = np.array_split(indices, n_folds)
 
    results = {}
    for K in K_range:
        if verbose:
            print(f"\n{'='*55}\n  K-fold CV: K = {K}  ({n_folds} folds)\n{'='*55}")
 
        fold_metrics = []
        for fold_idx in range(n_folds):
            test_idx = folds[fold_idx]
            train_idx = np.concatenate([folds[i] for i in range(n_folds) if i != fold_idx])
            train_t = [trajectories[i] for i in train_idx]
            test_t = [trajectories[i] for i in test_idx]
 
            # ── 1. Train the Joint HMM ──
            if verbose: print(f"  [Fold {fold_idx+1}] Training Joint HMM...")
            hmm_res = baum_welch(
                train_trajs=train_t, n_vertices=n_vertices, K=K, test_trajs=test_t, 
                n_iter=n_iter, lr_H=lr_H, lam=lam, seed=seed + fold_idx, verbose=False
            ) 

            # ── 2. Train the Independent SB Baseline ──
            if verbose: print(f"  [Fold {fold_idx+1}] Training Independent SB...")
            sb_res = train_null_sb_model(
                train_trajs=train_t, n_vertices=n_vertices, K=K, test_trajs=test_t,
                n_iter=n_iter, lr_H=lr_H, lam=lam, seed=seed + fold_idx, verbose=False
            )

            # ── 3. Extract the Independent Metrics ──
            # (Assuming you updated train_null_sb_model to return test_ll_sb_history or ll_sb_train)
            # To be perfectly safe, we calculate the test likelihoods right here:
            valid_test = [t for t in test_t if len(t) >= 2]
            
            # HMM Test Score
            test_ll_hmm = log_likelihood_hmm(valid_test, hmm_res["S"], hmm_res["B"], hmm_res["T"])
            
            # TRUE Independent SB Test Score
            test_ll_sb_indep, _ = log_likelihood_null(valid_test, sb_res["P_null_sb"], quiet=True)
            
            # The True, Un-Masked Gap!
            true_test_lambda_sb = test_ll_hmm - test_ll_sb_indep

            fold_metrics.append({
                "train_ll_hmm": hmm_res["ll_hmm"],
                "train_ll_sb": sb_res["ll_sb_train"],
                "train_Lambda_sb": hmm_res["ll_hmm"] - sb_res["ll_sb_train"],
                
                "test_ll_hmm": test_ll_hmm,
                "test_ll_sb": test_ll_sb_indep,
                "test_Lambda_sb": true_test_lambda_sb,
            })
            
            if verbose:
                print(f"  Fold {fold_idx+1}/{n_folds} | "
                      f"TEST LL_HMM={test_ll_hmm:.4f} | "
                      f"TEST LL_SB(Indep)={test_ll_sb_indep:.4f} | "
                      f"TRUE Λ_SB={true_test_lambda_sb:.4f}")

        # Aggregate for this K
        results[K] = {
            "mean_train_ll_hmm":     float(np.mean([m["train_ll_hmm"] for m in fold_metrics])),
            "std_train_ll_hmm":      float(np.std([m["train_ll_hmm"] for m in fold_metrics])),
            
            "mean_train_Lambda_sb":  float(np.mean([m["train_Lambda_sb"] for m in fold_metrics])),
            "std_train_Lambda_sb":   float(np.std([m["train_Lambda_sb"] for m in fold_metrics])),

            "mean_test_ll_hmm":     float(np.mean([m["test_ll_hmm"] for m in fold_metrics])),
            "std_test_ll_hmm":      float(np.std([m["test_ll_hmm"] for m in fold_metrics])),
            
            # Save the Independent SB Test metrics for your plots!
            "mean_test_Lambda_sb":  float(np.mean([m["test_Lambda_sb"] for m in fold_metrics])),
            "std_test_Lambda_sb":   float(np.std([m["test_Lambda_sb"] for m in fold_metrics])),
            
            "K": K,
        }
 
    best_K = max(results, key=lambda k: results[k]["mean_test_ll_hmm"])
    return {"cv_results": results, "best_K": best_K, "n_folds": n_folds}
import numpy as np
import matplotlib.pyplot as plt

def run_chronological_micro_gaps(
    unshuffled_trajectories, 
    n_vertices, 
    best_K, 
    n_iter=50, 
    lr_H=0.05, 
    lam=0.1, 
    seed=42, 
    smoothing_window=2,
    save_path=None
):
    """
    Trains final models at K* and evaluates trajectories chronologically 
    to detect bursts of non-Markovian tactical memory in the match.
    """
    print(f"\n{'='*60}")
    print(f"  STEP 1: Training Final Models at K* = {best_K}")
    print(f"{'='*60}")
    
    # 1. Train HMM on all data
    print("Training Joint HMM...")
    hmm_res = baum_welch(
        train_trajs=unshuffled_trajectories, n_vertices=n_vertices, K=best_K, 
        n_iter=n_iter, lr_H=lr_H, lam=lam, seed=seed, verbose=False
    )
    
    # 2. Train Independent SB on all data
    print("Training Independent SB Baseline...")
    sb_res = train_null_sb_model(
        train_trajs=unshuffled_trajectories, n_vertices=n_vertices, K=best_K,
        n_iter=n_iter, lr_H=lr_H, lam=lam, seed=seed, verbose=False
    )
    
    # Extract final matrices
    hmm_S, hmm_B, hmm_T = hmm_res["S"], hmm_res["B"], hmm_res["T"]
    sb_P_null = sb_res["P_null_sb"]

    print(f"\n{'='*60}")
    print("  STEP 2: Evaluating Chronological Micro-Gaps")
    print(f"{'='*60}")
    
    micro_gaps = []
    valid_indices = []
    
    for i, traj in enumerate(unshuffled_trajectories):
        if len(traj) < 2:
            continue  # Skip 1-node artifacts
            
        single_traj = [traj]
        
        # Evaluate HMM
        ll_hmm = log_likelihood_hmm(single_traj, hmm_S, hmm_B, hmm_T)
        
        # Evaluate Independent SB
        ll_sb, _ = log_likelihood_null(single_traj, sb_P_null, quiet=True)
        
        # Calculate the micro-gap for this specific possession
        gap = ll_hmm - ll_sb
        micro_gaps.append(gap)
        valid_indices.append(i)

    micro_gaps = np.array(micro_gaps)
    
    # ── Calculate Moving Average (Tactical Phases) ──
    if len(micro_gaps) >= smoothing_window:
        box = np.ones(smoothing_window) / smoothing_window
        smoothed_gaps = np.convolve(micro_gaps, box, mode='same')
    else:
        smoothed_gaps = micro_gaps

    # ── Plotting ──
    plt.figure(figsize=(14, 6))
    
    # Scatter the raw possessions
    plt.scatter(valid_indices, micro_gaps, color='tab:gray', alpha=0.5, 
                edgecolors='none', label='Individual Possessions')
    
    # Plot the smoothed tactical trend
    plt.plot(valid_indices, smoothed_gaps, color='tab:blue', linewidth=3, 
             label=f'Tactical Trend ({smoothing_window}-Possession Avg)')
    
    # Baseline
    plt.axhline(y=0, color='tab:red', linestyle='--', linewidth=2, 
                label='Zero Memory (Structural Baseline Wins)')
    
    # Formatting
    plt.title(f'Chronological Memory Bursts (Final Model K*={best_K})', fontsize=14, pad=15)
    plt.xlabel('Chronological Possession Index (Match Timeline)', fontsize=12)
    plt.ylabel('Micro-Gap $\lambda$ (LL_HMM - LL_SB)', fontsize=12)
    
    # Highlight the "Memory" zone
    plt.fill_between(valid_indices, 0, max(micro_gaps.max(), 0.1), 
                     color='tab:green', alpha=0.05, label='Non-Markovian Memory Zone')
    
    plt.legend(loc='upper right')
    plt.grid(True, linestyle=':', alpha=0.6)
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"  Plot saved to: {save_path}")
        
    plt.show()
    
    return {
        "indices": valid_indices,
        "raw_gaps": micro_gaps,
        "smoothed_gaps": smoothed_gaps,
        "final_matrices": {
            "HMM_T": hmm_T,
            "HMM_H": hmm_res["H"],
            "SB_H": sb_res["H"]
        }
    }

# ═══════════════════════════════════════════════════════════════════════════════
# 2. FIXED K-FOLD EVALUATION
# ═══════════════════════════════════════════════════════════════════════════════

def kfold_evaluate_fixed_H(
    trajectories: List[List[int]], 
    H_fixed: np.ndarray,
    n_folds: int = 5, 
    n_iter: int = 50, 
    seed: int = 42, 
    verbose: bool = True,
) -> Dict:
    """
    Evaluates a strictly fixed physical H matrix across K-Folds.
    Does NOT iterate over a K_range because K is locked by H_fixed.shape[1].
    """
    n_vertices, K = H_fixed.shape
    rng = np.random.default_rng(seed)
    indices = np.arange(len(trajectories))
    rng.shuffle(indices)
    folds = np.array_split(indices, n_folds)
 
    if verbose:
        print(f"\n{'='*55}\n  K-fold CV Evaluation: Fixed H (K={K}, {n_folds} folds)\n{'='*55}")

    fold_metrics = []
    
    for fold_idx in range(n_folds):
        test_idx = folds[fold_idx]
        train_idx = np.concatenate([folds[i] for i in range(n_folds) if i != fold_idx])
        train_t = [trajectories[i] for i in train_idx]
        test_t = [trajectories[i] for i in test_idx]

        # Use the fixed_H version of baum_welch
        res = baum_welch_fixed_H(
            train_trajs=train_t, 
            H_fixed=H_fixed,
            test_trajs=test_t, 
            n_iter=n_iter,
            seed=seed + fold_idx, 
            verbose=False # Suppressed to keep CV clean
        ) 

        # ── 1. Extract Train Metrics ──
        train_ll_h = res["ll_hmm"]
        train_lam_sb = res["Lambda_sb"]
        # Purged Lambda_emp extraction here to match your cleaned results block

        # ── 2. Evaluate Test Metrics ──
        valid_test = [t for t in test_t if len(t) >= 2]
        test_ll_h = log_likelihood_hmm(valid_test, res["S"], res["B"], res["T"])
        test_ll_sb, _ = log_likelihood_null(valid_test, res["P_null_sb"], quiet=True)
            
        fold_metrics.append({
            "train_ll_hmm": train_ll_h,
            "train_Lambda_sb": train_lam_sb,
            "test_ll_hmm": test_ll_h,
            "test_Lambda_sb": test_ll_h - test_ll_sb,
        })
        
        if verbose:
            print(f"  Fold {fold_idx+1}/{n_folds} | "
                  f"TRAIN: LL={train_ll_h:.4f} Λ_SB={train_lam_sb:.4f} | "
                  f"TEST: LL={test_ll_h:.4f} Λ_SB={test_ll_h-test_ll_sb:.4f}")

    # Aggregate final results
    results = {
        "mean_train_ll_hmm":     float(np.mean([m["train_ll_hmm"] for m in fold_metrics])),
        "std_train_ll_hmm":      float(np.std([m["train_ll_hmm"] for m in fold_metrics])),
        "mean_train_Lambda_sb":  float(np.mean([m["train_Lambda_sb"] for m in fold_metrics])),
        "std_train_Lambda_sb":   float(np.std([m["train_Lambda_sb"] for m in fold_metrics])),

        "mean_test_ll_hmm":     float(np.mean([m["test_ll_hmm"] for m in fold_metrics])),
        "std_test_ll_hmm":      float(np.std([m["test_ll_hmm"] for m in fold_metrics])),
        "mean_test_Lambda_sb":  float(np.mean([m["test_Lambda_sb"] for m in fold_metrics])),
        "std_test_Lambda_sb":   float(np.std([m["test_Lambda_sb"] for m in fold_metrics])),
        
        "K": K,
    }

    return {"evaluation_results": results, "n_folds": n_folds}

# ═══════════════════════════════════════════════════════════════════════════════
# 10. FULL PIPELINE
# ═══════════════════════════════════════════════════════════════════════════════
 
def run_full_pipeline(
    trajectories, n_vertices,
    H=None,
    K_range=None, n_folds=5, test_ratio=0.2, # test_ratio kept for signature compatibility
    n_iter=50, lr_H=0.1, lam=0,
    seed=42, verbose=True, save_path=None,
):
    rng = np.random.default_rng(seed)

    if K_range is None:
        raise ValueError(" K range not defined")
    if verbose:
        print("█" * 65)
        print("  STEP 1: K-fold Cross-Validation for K* Selection")
        print("█" * 65)


    tune_lr(trajectories, n_vertices, K=11, n_iter=100,save_path="/home/rondeaua/PhD_AR/STAGE_1/HyperDynamics/experiments/statsbomb/watts_strogatz/star/MC")
    breakpoint()
    cv_res = kfold_select_K_SB(
        trajectories=trajectories, 
        n_vertices=n_vertices, 
        K_range=K_range,
        n_folds=n_folds, 
        n_iter=n_iter, 
        lr_H=lr_H,
        lam=lam, 
        seed=seed, 
        verbose=verbose
    )
    
    best_K = cv_res["best_K"]
    best_metrics = cv_res["cv_results"][best_K]
    cv_output = cv_res

    # ══════════════════════════════════════════════════════════════════
    # 2. PRINT UNBIASED, SCIENTIFICALLY RIGOROUS METRICS
    # ══════════════════════════════════════════════════════════════════
    if verbose:
        title_str = "FIXED H RESULTS" if H is not None else "CROSS-VALIDATED SELECTION RESULTS"
        print(f"\n{'='*65}")
        print(f"  FINAL {title_str} (K* = {best_K}, {n_folds} Folds)")
        print(f"{'='*65}")
        print(f"  TRAIN LL_HMM =  {best_metrics['mean_train_ll_hmm']:.4f} ± {best_metrics['std_train_ll_hmm']:.4f}")
        print(f"  TEST  LL_HMM =  {best_metrics['mean_test_ll_hmm']:.4f} ± {best_metrics['std_test_ll_hmm']:.4f}")
        print(f"{'-'*65}")
        print(f"  TRAIN Λ_SB   =  {best_metrics['mean_train_Lambda_sb']:.4f} ± {best_metrics['std_train_Lambda_sb']:.4f}")
        print(f"  TEST  Λ_SB   =  {best_metrics['mean_test_Lambda_sb']:.4f} ± {best_metrics['std_test_Lambda_sb']:.4f}")
        print(f"{'-'*65}")



    # 2. Run the chronological analysis
    chrono_results = run_chronological_micro_gaps(
        unshuffled_trajectories=trajectories, 
        n_vertices=n_vertices,
        best_K=best_K,
        smoothing_window=10,
        save_path="/home/rondeaua/PhD_AR/STAGE_1/HyperDynamics/experiments/statsbomb/watts_strogatz/chrono_gaps.png")

    # ══════════════════════════════════════════════════════════════════
    # 3. PLOT COMPLEXITY CURVE (ONLY IF IN DISCOVERY MODE)
    # ══════════════════════════════════════════════════════════════════
    if H is None:
        # We pass 'save_path' assuming you updated the plot function to accept it!
        plot_model_complexity_curve(cv_output, save_path=save_path)
    return {
        "cv": cv_output, 
        "best_K": best_K,
        "test_metrics": best_metrics  
    }

def run_full_pipeline_old(
    trajectories, n_vertices, null_mode="both",
    K_range=None, n_folds=5, test_ratio=0.2,
    n_iter=50, lr_H=0.05, lam=0.1,
    seed=42, verbose=True, save_path=None,
):
    if K_range is None:
        K_range = list(range(2, min(n_vertices + 1, 10)))
 
    rng = np.random.default_rng(seed)
 
    if verbose:
        print("█" * 60)
        print("  STEP 1: K-fold Cross-Validation for K*")
        print("█" * 60)
 
    cv = kfold_select_K(trajectories, n_vertices, K_range,
                        n_folds=n_folds, n_iter=n_iter, lr_H=lr_H,
                        lam=lam, seed=seed, verbose=verbose)
    best_K = cv["best_K"]
 
    best_metrics = cv["cv_results"][best_K]

    # 2. Print the unbiased, scientifically rigorous CV metrics
    if verbose:
        print(f"\n{'='*65}")
        print(f"  FINAL CROSS-VALIDATED RESULTS (K* = {best_K}, {n_folds} Folds)")
        print(f"{'='*65}")
        print(f"  TRAIN LL_HMM =  {best_metrics['mean_train_ll_hmm']:.4f} ± {best_metrics['std_train_ll_hmm']:.4f}")
        print(f"  TEST  LL_HMM =  {best_metrics['mean_test_ll_hmm']:.4f} ± {best_metrics['std_test_ll_hmm']:.4f}")
        print(f"{'-'*65}")
        print(f"  TRAIN Λ_SB   =  {best_metrics['mean_train_Lambda_sb']:.4f} ± {best_metrics['std_train_Lambda_sb']:.4f}")
        print(f"  TEST  Λ_SB   =  {best_metrics['mean_test_Lambda_sb']:.4f} ± {best_metrics['std_test_Lambda_sb']:.4f}")
        print(f"{'-'*65}")

    plot_model_complexity_curve(cv,save_path=save_path)


    return {
        "cv": cv, 
        "best_K": best_K,
        "test_metrics": best_metrics  # Report these exact numbers in your paper/write-up
    }

# ═══════════════════════════════════════════════════════════════════════════════
# 10. PLOTTING
# ═══════════════════════════════════════════════════════════════════════════════
 
 
def plot_model_complexity_curve(cv_output, save_path=None):
    """
    Plots the Train vs. Test Log-Likelihood for both the HMM and the Null SB Baseline
    across different values of K.
    """
    results = cv_output["cv_results"]
    best_K = cv_output["best_K"]
    
    # Ensure K values are sorted for the x-axis
    Ks = sorted(list(results.keys()))
    
    # ── Extract HMM Metrics ──
    train_hmm = np.array([results[k]["mean_train_ll_hmm"] for k in Ks])
    test_hmm  = np.array([results[k]["mean_test_ll_hmm"] for k in Ks])
    
    # ── Reconstruct SB Metrics (LL_SB = LL_HMM - Lambda_SB) ──
    train_sb = train_hmm - np.array([results[k]["mean_train_Lambda_sb"] for k in Ks])
    test_sb  = test_hmm  - np.array([results[k]["mean_test_Lambda_sb"] for k in Ks])
    
    # Setup plot
    plt.figure(figsize=(10, 6))
    
    # Plot HMM Curves (Blue)
    plt.plot(Ks, train_hmm, label='Train LL (HMM)', color='tab:blue', 
             linestyle='-', marker='o', linewidth=2)
    plt.plot(Ks, test_hmm, label='Test LL (HMM)', color='tab:blue', 
             linestyle='--', marker='s', linewidth=2)
    
    # Plot Null SB Baseline Curves (Orange)
    plt.plot(Ks, train_sb, label='Train LL (Null SB)', color='tab:orange', 
             linestyle='-', marker='o', linewidth=2, alpha=0.8)
    plt.plot(Ks, test_sb, label='Test LL (Null SB)', color='tab:orange', 
             linestyle='--', marker='s', linewidth=2, alpha=0.8)
    
    # Highlight the selected best K
    plt.axvline(x=best_K, color='tab:red', linestyle=':', linewidth=2,
                label=f'Selected K* = {best_K}')
    
    # Formatting
    plt.title('Model Complexity: HMM vs Null SB Baseline', fontsize=14, pad=15)
    plt.xlabel('Latent Dimension (K)', fontsize=12)
    plt.ylabel('Log-Likelihood (Higher is Better)', fontsize=12)
    plt.xticks(Ks)
    plt.grid(True, linestyle='--', alpha=0.5)
    
    # Place legend outside or neatly in the corner
    plt.legend(fontsize=11, loc='lower right')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path + "learning_curves_folds.png", dpi=300, bbox_inches='tight')
        print(f"  Plot successfully saved to: {save_path}")
        
    
def plot_training_curves(history: Dict, null_mode: str = "both",
                         best_K: int = None, save_path: str = None):
    """
    Train/test LL of HMM vs each null model across EM iterations.
 
    Left panel:  Log-likelihoods (HMM, Null SB, Null π) — train & test
    Right panel: Lambda (= LL_HMM - LL_null) — train & test
    """
    iters = np.arange(1, len(history["train_ll_hmm"]) + 1)
    has_test = len(history["test_ll_hmm"]) > 0
 
    nulls_to_plot = []
    if null_mode in ("sb", "both"):
        nulls_to_plot.append(("sb", "Null SB (clique)", COLORS["sb"]))
    if null_mode in ("emp", "both"):
        nulls_to_plot.append(("emp", "Null Emp (Markov)", COLORS["pi"]))
 
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    title = f"HMM Training Dynamics — K = {best_K}" if best_K else "HMM Training Dynamics"
    fig.suptitle(title, fontsize=14, fontweight="bold", y=1.02)
 
    # ── Panel 1: Log-likelihoods ──
    ax = axes[0]
    ax.plot(iters, history["train_ll_hmm"], "-", color=COLORS["hmm"],
            linewidth=2.5, label="HMM (train)")
    if has_test:
        ax.plot(iters, history["test_ll_hmm"], "--", color=COLORS["hmm"],
                linewidth=2, alpha=0.7, label="HMM (test)")
 
    for key, label, color in nulls_to_plot:
        ax.plot(iters, history[f"train_ll_null_{key}"], "-", color=color,
                linewidth=2, label=f"{label} (train)")
        if has_test:
            ax.plot(iters, history[f"test_ll_null_{key}"], "--", color=color,
                    linewidth=1.5, alpha=0.7, label=f"{label} (test)")
 
    ax.set_xlabel("EM Iteration")
    ax.set_ylabel("Normalized Log-Likelihood")
    ax.set_title("Log-Likelihoods")
    ax.legend(fontsize=9, loc="lower right")
 
    # ── Panel 2: Lambda curves ──
    ax2 = axes[1]
    for key, label, color in nulls_to_plot:
        train_lambda = np.array(history["train_ll_hmm"]) - np.array(history[f"train_ll_null_{key}"])
        ax2.plot(iters, train_lambda, "-", color=color, linewidth=2.5,
                 label=f"Λ {label} (train)")
        if has_test:
            test_lambda = np.array(history["test_ll_hmm"]) - np.array(history[f"test_ll_null_{key}"])
            ax2.plot(iters, test_lambda, "--", color=color, linewidth=2, alpha=0.7,
                     label=f"Λ {label} (test)")
 
    ax2.axhline(0, color=COLORS["gray"], linewidth=1, linestyle="--", alpha=0.6)
    ax2.set_xlabel("EM Iteration")
    ax2.set_ylabel("Λ = LL_HMM − LL_null")
    ax2.set_title("Log-Odds (Lambda)")
    ax2.legend(fontsize=9)
 
    plt.tight_layout()
    if save_path:
        plt.savefig(f"{save_path}/training_curves.png", bbox_inches="tight")
        print(f"Saved: {save_path}/training_curves.png")
    plt.show()
 
 
def plot_cv_results(cv: Dict, save_path: str = None):
    """CV results: mean test LL_HMM and both Lambdas vs K."""
    res = cv["cv_results"]
    K_vals = sorted(res.keys())
    best_K = cv["best_K"]
 
    fig, axes = plt.subplots(1, 3, figsize=(17, 5))
    fig.suptitle(f"K-Fold CV Model Selection  ({cv['n_folds']} folds)",
                 fontsize=14, fontweight="bold", y=1.02)
 
    # Panel 1: test LL_HMM
    means = [res[k]["mean_ll_hmm"] for k in K_vals]
    stds = [res[k]["std_ll_hmm"] for k in K_vals]
    ax = axes[0]
    ax.errorbar(K_vals, means, yerr=stds, fmt="o-", color=COLORS["hmm"],
                linewidth=2.5, markersize=7, capsize=4)
    ax.axvline(best_K, color=COLORS["hmm"], linestyle=":", alpha=0.8,
               label=f"K* = {best_K}")
    ax.set_xlabel("K"); ax.set_ylabel("Mean Test LL_HMM")
    ax.set_title("K Selection\n(argmax test LL_HMM)", fontweight="bold")
    ax.set_xticks(K_vals); ax.legend()
 
    # Panel 2: Lambda_SB
    means_sb = [res[k]["mean_Lambda_sb"] for k in K_vals]
    stds_sb = [res[k]["std_Lambda_sb"] for k in K_vals]
    ax2 = axes[1]
    ax2.errorbar(K_vals, means_sb, yerr=stds_sb, fmt="s-", color=COLORS["sb"],
                 linewidth=2, markersize=6, capsize=4, label="Λ_SB (test)")
    ax2.axhline(0, color=COLORS["gray"], linestyle="--", alpha=0.5)
    ax2.axvline(best_K, color=COLORS["sb"], linestyle=":", alpha=0.8)
    val = res[best_K]["mean_Lambda_sb"]
    ax2.annotate(f"Λ_SB(K*)={val:.3f}", xy=(best_K, val), fontsize=10,
                 color=COLORS["sb"], fontweight="bold")
    ax2.set_xlabel("K"); ax2.set_ylabel("Λ_SB")
    ax2.set_title("Null II: Higher-Order Test")
    ax2.set_xticks(K_vals); ax2.legend()
 
    # Panel 3: Lambda_emp
    means_emp = [res[k]["mean_Lambda_emp"] for k in K_vals]
    stds_emp = [res[k]["std_Lambda_emp"] for k in K_vals]
    ax3 = axes[2]
    ax3.errorbar(K_vals, means_emp, yerr=stds_emp, fmt="D-", color=COLORS["pi"],
                 linewidth=2, markersize=6, capsize=4, label="Λ_emp (test)")
    ax3.axhline(0, color=COLORS["gray"], linestyle="--", alpha=0.5)
    ax3.axvline(best_K, color=COLORS["pi"], linestyle=":", alpha=0.8)
    val = res[best_K]["mean_Lambda_emp"]
    ax3.annotate(f"Λ_emp(K*)={val:.3f}", xy=(best_K, val), fontsize=10,
                 color=COLORS["pi"], fontweight="bold")
    ax3.set_xlabel("K"); ax3.set_ylabel("Λ_emp")
    ax3.set_title("Null I: Empirical Markov Test")
    ax3.set_xticks(K_vals); ax3.legend()
 
    plt.tight_layout()
    if save_path:
        plt.savefig(f"{save_path}/cv_model_selection.png", bbox_inches="tight")
        print(f"Saved: {save_path}/cv_model_selection.png")
    plt.show()
 
 
# ═══════════════════════════════════════════════════════════════════════════════
# 11. SYNTHETIC SANITY CHECK
# ═══════════════════════════════════════════════════════════════════════════════
 # ═══════════════════════════════════════════════════════════════════════════════
# 11. SYNTHETIC SANITY CHECK (POSITIVE CONTROL)
# ═══════════════════════════════════════════════════════════════════════════════

def build_synthetic_matrices(V: int, K: int, edge_size: int, seed: int = 42):
    """Builds random W (VxK) and R (KxV) incidence matrices."""
    rng = np.random.default_rng(seed)
    W = np.zeros((V, K))
    R = np.zeros((K, V))
    
    for e in range(K):
        members = rng.choice(V, size=edge_size, replace=False)
        weights = rng.uniform(0.1, 1.0, size=edge_size)
        R[e, members] = weights
        W[members, e] = weights
        
    for v in range(V):
        if W[v].sum() == 0:
            random_edge = rng.integers(0, K)
            W[v, random_edge] = 0.5
            R[random_edge, v] = 0.5
            
    return W, R

def run_synthetic_positive_control():
    """
    Runs the Lazy EDVW walk.
    Expectation: 
      - Size 2: Lambda_emp <= 0 (Markovian)
      - Size 15: Lambda_emp > 0 (Non-Markovian Memory)
    """
    print("\n" + "█" * 60)
    print("  SYNTHETIC SANITY CHECK: POSITIVE CONTROL")
    print("  (Testing EDVW p_keep dynamics)")
    print("█" * 60)
    
    V = 20
    K_true = 25
    N_walks = 2000
    K_steps = 10
    
    experiments = [
        {"name": "Weak Memory (Size 2 -> p_keep = 0.0)", "edge_size": 2},
        {"name": "Strong Memory (Size 15 -> p_keep ~ 0.86)", "edge_size": 15}
    ]
    
    for exp in experiments:
        name = exp["name"]
        edge_size = exp["edge_size"]
        
        print(f"\n{'='*55}")
        print(f"  Simulating: {name}")
        print(f"{'='*55}")
        
        W, R = build_synthetic_matrices(V, K_true, edge_size, seed=42)
        node_map = {i: i for i in range(V)}
        
        # Using your EXACT provided function
        paths_by_start, _ = simulate_random_walks_EDVW_hypergraph(
            W, R, node_map, K=K_steps, N=N_walks, seed=42, progress=False
        )
        
        all_trajs = []
        for v0, paths in paths_by_start.items():
            all_trajs.extend(paths)
            
        rng = np.random.default_rng(99)
        idx = np.arange(len(all_trajs))
        rng.shuffle(idx)
        n_test = int(len(all_trajs) * 0.2)
        
        train = [all_trajs[i] for i in idx[n_test:]]
        test  = [all_trajs[i] for i in idx[:n_test]]
        
        print(f"  Training HMM...")
        
        # Fit the HMM
        res = baum_welch(
            train_trajs=train, 
            n_vertices=V, 
            K=K_true, 
            test_trajs=test,
            n_iter=50, 
            lr_H=0.05, 
            seed=42, 
            verbose=True
        )
        
        # Evaluate
        valid_test = [t for t in test if len(t) >= 2]
        ll_hmm  = log_likelihood_hmm(valid_test, res["S"], res["B"], res["T"])
        ll_sb, _   = log_likelihood_null(valid_test, res["P_null_sb"])
        ll_emp, _  = log_likelihood_null(valid_test, res["P_null_emp"])
        
        lam_sb = ll_hmm - ll_sb
        lam_emp = ll_hmm - ll_emp
        
        print(f"  RESULTS:")
        print(f"  LL_HMM (Test) : {ll_hmm:.4f}")
        print(f"  Λ_emp  (Test) : {lam_emp:.4f}")
        print(f"  Λ_SB   (Test) : {lam_sb:.4f}")








###### CHECKS 


import numpy as np

def q_full(H, gamma, xi_list, traj, T):
    """Correct full Q function with proper phi."""
    V, K = H.shape
    row_sums = H.sum(axis=1)
    col_sums = H.sum(axis=0)
    Q = 0.0

    # Init: gamma_0 log S_{v0, e}
    v0 = traj[0]
    for e in range(K):
        S_v0e = H[v0, e] / row_sums[v0] if row_sums[v0] > 0 else 1.0/K
        if S_v0e > 0:
            Q += gamma[0, e] * np.log(S_v0e)

    for t, (v_curr, v_next) in enumerate(zip(traj[:-1], traj[1:])):
        S_v = H[v_curr] / row_sums[v_curr] if row_sums[v_curr] > 0 else np.ones(K)/K

        # Switch: sum_{e',e} xi log phi — phi involves T AND S
        for ep in range(K):
            phi_denom = sum(T[ep, ee] * S_v[ee] for ee in range(K))
            for e in range(K):
                phi_val = T[ep, e] * S_v[e] / phi_denom if phi_denom > 0 else 1.0/K
                if phi_val > 0 and xi_list[t][ep, e] > 0:
                    Q += xi_list[t][ep, e] * np.log(phi_val)

        # Emission: sum_e gamma_{t+1}(e) log B_{e, v_next}
        for e in range(K):
            B_ev = H[v_next, e] / col_sums[e] if col_sums[e] > 0 else 0.0
            if B_ev > 0:
                Q += gamma[t+1, e] * np.log(B_ev)

    return Q


def finite_diff_grad(H, gamma, xi_list, traj, T, eps=1e-5):
    V, K = H.shape
    grad_fd = np.zeros((V, K))
    for v in range(V):
        for e in range(K):
            H_plus = H.copy(); H_plus[v, e] += eps
            H_minus = H.copy(); H_minus[v, e] -= eps
            grad_fd[v, e] = (q_full(H_plus,  gamma, xi_list, traj, T) -
                             q_full(H_minus, gamma, xi_list, traj, T)) / (2 * eps)
    return grad_fd

def analytical_grad_correct(H, gamma, xi_list, traj, T):
    V, K = H.shape
    row_sums = H.sum(axis=1)
    col_sums = H.sum(axis=0)
    grad = np.zeros((V, K))

    # FIXED: -1/r_v0 has no gamma factor
    v0 = traj[0]
    for e in range(K):
        if H[v0, e] > 0 and row_sums[v0] > 0:
            grad[v0, e] += gamma[0, e] / H[v0, e] - 1.0 / row_sums[v0]  # was: gamma*(1/H - 1/r)

    for t, (v_curr, v_next) in enumerate(zip(traj[:-1], traj[1:])):
        S_v = H[v_curr] / row_sums[v_curr]
        phi_denom = np.array([sum(T[ep, ee] * S_v[ee] for ee in range(K)) for ep in range(K)])

        xi_col = np.zeros(K)
        xi_row = np.zeros(K)
        for ep in range(K):
            for e in range(K):
                xi_col[e]  += xi_list[t][ep, e]
                xi_row[ep] += xi_list[t][ep, e]

        rv = row_sums[v_curr]
        for ehat in range(K):
            if H[v_curr, ehat] > 0 and rv > 0:
                term1 = xi_col[ehat] / H[v_curr, ehat]
                term2 = sum(T[ep, ehat] * xi_row[ep] / phi_denom[ep]
                            for ep in range(K) if phi_denom[ep] > 0) / rv
                grad[v_curr, ehat] += term1 - term2

        for e in range(K):
            if H[v_next, e] > 0 and col_sums[e] > 0:
                grad[v_next, e] += gamma[t+1, e] / H[v_next, e] - 1.0 / col_sums[e]  # same fix

    return grad


def run_gradient_check(V=6, K=3, traj_len=5, seed=42):
    rng = np.random.default_rng(seed)
    H = rng.dirichlet(np.ones(K), size=V) * V
    T = rng.dirichlet(np.ones(K), size=K)
    traj = rng.integers(0, V, size=traj_len).tolist()
    gamma = rng.dirichlet(np.ones(K), size=traj_len)
    xi_list = [rng.dirichlet(np.ones(K*K)).reshape(K, K) for _ in range(traj_len-1)]

    grad_fd      = finite_diff_grad(H, gamma, xi_list, traj, T)
    grad_correct = analytical_grad_correct(H, gamma, xi_list, traj, T)

    err = np.abs(grad_correct - grad_fd).max()
    print(f"Max absolute error — correct gradient: {err:.2e}")
    print(f"Finite diff (v0): {grad_fd[traj[0], :]}")
    print(f"Analytical  (v0): {grad_correct[traj[0], :]}")
    return grad_fd, grad_correct






def tune_lr(
    train_trajs, n_vertices, K,
    lr_H_candidates=[0.001, 0.005, 0.01, 0.05, 0.1],
    lr_T_candidates=[0.001, 0.005, 0.01],
    n_iter=30, seed=42, save_path=None
):
    import matplotlib.pyplot as plt

    # ── Panel 1: tune lr_H with fixed lr_T=0.01 ──
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    for lr_H in lr_H_candidates:
        res = baum_welch(
            train_trajs=train_trajs, n_vertices=n_vertices, K=K,
            n_iter=n_iter, lr_H=lr_H, lr_T=0.01, seed=seed, verbose=False
        )
        hist = res["history"]
        iters = range(1, len(hist["train_ll_hmm"]) + 1)

        axes[0, 0].plot(iters, hist["train_ll_hmm"], label=f"lr_H={lr_H}")
        axes[0, 1].plot(iters,
                        np.array(hist["train_ll_hmm"]) - np.array(hist["train_ll_null_sb"]),
                        label=f"lr_H={lr_H}")

    axes[0, 0].set_title("Train LL_HMM vs iterations (lr_T=0.01 fixed)")
    axes[0, 0].set_xlabel("Iteration")
    axes[0, 0].set_ylabel("LL_HMM")
    axes[0, 0].legend()

    axes[0, 1].set_title("Lambda_SB vs iterations (lr_T=0.01 fixed)")
    axes[0, 1].set_xlabel("Iteration")
    axes[0, 1].set_ylabel("Lambda_SB")
    axes[0, 1].axhline(0, color='black', linestyle='--')
    axes[0, 1].legend()

    # ── Panel 2: tune lr_T with fixed lr_H=0.05 ──
    for lr_T in lr_T_candidates:
        res = baum_welch(
            train_trajs=train_trajs, n_vertices=n_vertices, K=K,
            n_iter=n_iter, lr_H=0.05, lr_T=lr_T, seed=seed, verbose=False
        )
        hist = res["history"]
        iters = range(1, len(hist["train_ll_hmm"]) + 1)

        axes[1, 0].plot(iters, hist["train_ll_hmm"], label=f"lr_T={lr_T}")
        axes[1, 1].plot(iters,
                        np.array(hist["train_ll_hmm"]) - np.array(hist["train_ll_null_sb"]),
                        label=f"lr_T={lr_T}")

    axes[1, 0].set_title("Train LL_HMM vs iterations (lr_H=0.05 fixed)")
    axes[1, 0].set_xlabel("Iteration")
    axes[1, 0].set_ylabel("LL_HMM")
    axes[1, 0].legend()

    axes[1, 1].set_title("Lambda_SB vs iterations (lr_H=0.05 fixed)")
    axes[1, 1].set_xlabel("Iteration")
    axes[1, 1].set_ylabel("Lambda_SB")
    axes[1, 1].axhline(0, color='black', linestyle='--')
    axes[1, 1].legend()

    plt.tight_layout()
    plt.show()
    plt.savefig(save_path + "lr_curve.png")
    print('Figure Saved At',save_path + "lr_curve.png")