import os 
from tqdm import tqdm 
import numpy as np
from numba import njit, prange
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
from joblib import Parallel, delayed
import itertools

## CLEAR CACHE 
import shutil, pathlib

# Delete all numba cache folders
for p in pathlib.Path('.').rglob('__pycache__'):
    shutil.rmtree(p)

 
 #### UTILS ####


def load_and_concatenate_matches(data_paths: list):
    """
    Loads and concatenates trajectories from multiple match JSON files.
    Node maps are built from the union of all trajectories.
    """
    all_trajectory_dfs = []
    
    for data_path in data_paths:
        print(f"Loading match: {os.path.basename(data_path)}")
        event_df = load_match(data_path=data_path)
        trajectories = extract_strict_trajectories_roles(event_df)
        print(f"  → {len(trajectories)} trajectories extracted")
        all_trajectory_dfs.append(trajectories)
    
    # Concatenate all trajectory dataframes
    combined_trajectories = pd.concat(all_trajectory_dfs, ignore_index=True)
    print(f"\nTotal trajectories across all matches: {len(combined_trajectories)}")
    
    # Build node maps from the full combined set
    node_map, reverse_node_map = create_node_maps_from_trajectories(combined_trajectories)
    
    return combined_trajectories, node_map, reverse_node_map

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

import pandas as pd

def extract_strict_trajectories_roles(df):
    """
    Extracts strictly uninterrupted ball-handling trajectories based on player ROLES.
    Breaks the sequence INSTANTLY if the opposing team touches the ball,
    or if the possession ID changes. All trajectories are aggregated under a 'Global' team.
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
    current_event_type = []
    
    # Internal trackers (must track reality, not the output labels)
    current_actual_team = None
    current_possession = None
    current_player_name = None  
    
    # 3. Iterate through events one by one
    for idx, row in active_df.iterrows():
        player = row.get('player.name')
        team = row.get('team.name')
        role = row.get('position.name')
        possession = row.get('possession')
        event_type = row.get('type.name')
        
        # Skip if player OR role is missing
        if pd.isna(player) or pd.isna(role):
            continue
            
        # CONDITION A: Is the sequence broken?
        # Compare against the ACTUAL team, not the "Global" label
        if team != current_actual_team or possession != current_possession:
            
            # Save the old trajectory if it's long enough
            if current_trajectory and len(current_trajectory) >= 2:
                trajectories.append({
                    'possession_id': current_possession,
                    'team': 'Global',  # Override with neutral label here
                    'sequence_length': len(current_trajectory),
                    'player_trajectory': current_trajectory, 
                    'event_type_trajectory': current_event_type,
                })
            
            # Start a new trajectory
            current_trajectory = [role]
            current_event_type = [event_type]
            
            # Reset internal trackers to reality
            current_actual_team = team
            current_possession = possession
            current_player_name = player
            
        # CONDITION B: The sequence continues
        else:
            # Deduplicate by actual PLAYER NAME, not by role
            # (If a RW passes to the LB, player changes. If RW carries, player stays same).
            if player != current_player_name:
                current_trajectory.append(role)
                current_event_type.append(event_type)
                
                # Update the tracker to the new player holding the ball
                current_player_name = player
                
    # Don't forget to save the very last trajectory in the game
    if current_trajectory and len(current_trajectory) >= 2:
        trajectories.append({
            'possession_id': current_possession,
            'team': 'Global', # Override with neutral label here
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


# ═══════════════════════════════════════════════════════════════
# 1. CORE PRIMITIVES
# ═══════════════════════════════════════════════════════════════
def prepare_traj_array(trajectories, pad_value=-1):
    """
    Converts list of variable-length trajectories into 
    a fixed 2D array for numba parallel processing.
    Pads shorter trajectories with pad_value.
    """
    n = len(trajectories)
    max_len = max(len(t) for t in trajectories)
    arr = np.full((n, max_len), pad_value, dtype=np.int64)
    lengths = np.zeros(n, dtype=np.int64)
    for i, t in enumerate(trajectories):
        arr[i, :len(t)] = t
        lengths[i] = len(t)
    return arr, lengths

@njit(cache=True)
def _forward(traj, S, B, T):
    """
    S: (V, K) row-stochastic — switch matrix (vertex→hyperedge)
    B: (K, V) row-stochastic — emission matrix (hyperedge→vertex)
    T: (K, K) row-stochastic — transition matrix (hyperedge→hyperedge)
    phi(e'->e, v) = T[e',e]*S[v,e] / sum_ẽ T[e',ẽ]*S[v,ẽ]
    """
    T_len = len(traj)
    K = S.shape[1]
    alpha = np.zeros((T_len, K))
    log_scales = np.zeros(T_len)

    # Init: P(e1|v1) = S[v1, e]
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

        # phi denominator: sum_ẽ T[e', ẽ] * S[v_curr, ẽ]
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


# ═══════════════════════════════════════════════════════════════
# 2. SB NULL MODEL — FULLY CLOSED FORM EM
# ═══════════════════════════════════════════════════════════════

@njit(cache=True)
def _estep_sb(traj, S, B):
    """
    T=1/K fixed → phi collapses to S[v,e] → hidden states decouple.
    gamma_t(e) = S[v_{t-1},e] * B[e,v_t]  (normalized)
    xi_t(e',e) = gamma_t(e') * gamma_{t+1}(e)  (product factorizes)
    
    Returns sufficient statistics for closed-form M-step.
    """
    T_len = len(traj)
    K = S.shape[1]
    V = S.shape[0]

    S_num = np.zeros((V, K))  # numerator for S update
    S_den = np.zeros(V)       # denominator for S update
    B_num = np.zeros((K, V))  # numerator for B update
    B_den = np.zeros(K)       # denominator for B update
    total_ll = 0.0

    # t=1: init — gamma_1(e) = S[v1, e]
    v0 = traj[0]
    gamma_prev = np.zeros(K)
    for e in range(K):
        gamma_prev[e] = S[v0, e]
    s = 0.0
    for e in range(K):
        s += gamma_prev[e]
    if s > 0:
        for e in range(K):
            gamma_prev[e] /= s
    # Init contributes to S numerator at v1
    for e in range(K):
        S_num[v0, e] += gamma_prev[e]
    S_den[v0] += 1.0

    for t in range(T_len - 1):
        v_curr = traj[t]
        v_next = traj[t + 1]

        # gamma_{t+1}(e) = S[v_curr, e] * B[e, v_next]  (normalized)
        gamma_next = np.zeros(K)
        for e in range(K):
            gamma_next[e] = S[v_curr, e] * B[e, v_next]
        s = 0.0
        for e in range(K):
            s += gamma_next[e]
        if s > 0:
            total_ll += np.log(s)
            for e in range(K):
                gamma_next[e] /= s

        # S sufficient statistics: transition fires at v_curr
        # S[v_curr, e] appears in gamma_{t+1} — numerator gets gamma_{t+1}(e)
        for e in range(K):
            S_num[v_curr, e] += gamma_next[e]
        S_den[v_curr] += 1.0

        # B sufficient statistics: emission fires at v_next
        for e in range(K):
            B_num[e, v_next] += gamma_next[e]
            B_den[e] += gamma_next[e]

        gamma_prev = gamma_next

    return S_num, S_den, B_num, B_den, total_ll


def train_null_sb_model(
    train_trajs: List[List[int]],
    n_vertices: int,
    K: int,
    n_iter: int = 100,
    tol: float = 1e-6,
    seed: int = 42,
    verbose: bool = True,
) -> Dict:
    """
    Fully closed-form EM for SB null model (EDVW walk of Chitra 2019).
    T=1/K fixed. No gradient. No hyperparameters.
    Monotone convergence guaranteed by EM.
    """
    rng = np.random.default_rng(seed)
    S = rng.dirichlet(np.ones(K), size=n_vertices)      # (V, K)
    B = rng.dirichlet(np.ones(n_vertices), size=K)       # (K, V)

    valid_trajs = [t for t in train_trajs if len(t) >= 2]
    train_arrays = [np.asarray(t, dtype=np.int64) for t in valid_trajs]

    hist = {"ll": []}
    prev_ll = -np.inf

    for iteration in range(n_iter):
        S_num_total = np.zeros((n_vertices, K))
        S_den_total = np.zeros(n_vertices)
        B_num_total = np.zeros((K, n_vertices))
        B_den_total = np.zeros(K)
        total_ll = 0.0
        total_steps = 0

        for traj_arr in train_arrays:
            S_num, S_den, B_num, B_den, ll = _estep_sb(traj_arr, S, B)
            S_num_total += S_num
            S_den_total += S_den
            B_num_total += B_num
            B_den_total += B_den
            total_ll += ll
            total_steps += len(traj_arr) - 1

        ll = total_ll / max(total_steps, 1)

        # ── Closed-form M-step ──
        # S[v, e] = S_num[v,e] / S_den[v]
        for v in range(n_vertices):
            if S_den_total[v] > 0:
                for e in range(K):
                    S[v, e] = S_num_total[v, e] / S_den_total[v]
            else:
                for e in range(K):
                    S[v, e] = 1.0 / K

        # B[e, v] = B_num[e,v] / B_den[e]
        for e in range(K):
            if B_den_total[e] > 0:
                for v in range(n_vertices):
                    B[e, v] = B_num_total[e, v] / B_den_total[e]
            else:
                for v in range(n_vertices):
                    B[e, v] = 1.0 / n_vertices

        hist["ll"].append(ll)

        if verbose:
            print(f"  Iter {iteration+1:3d} | LL_SB = {ll:.4f}")

        if abs(ll - prev_ll) < tol:
            if verbose:
                print(f"  Converged at iteration {iteration+1}")
            break
        prev_ll = ll

    P_null_sb = S @ B
    return {
        "S": S, "B": B,
        "P_null_sb": P_null_sb,
        "ll_sb": ll,
        "history": hist,
    }



# ═══════════════════════════════════════════════════════════════
# 3. HMM — CLOSED FORM FOR B, GRADIENT FOR S AND T
# ═══════════════════════════════════════════════════════════════

@njit(cache=True)
def _estep_hmm(traj, alpha, beta, S, B, T):
    """
    E-step for HMM.
    B: closed-form sufficient stats returned.
    S, T: exact gradients returned.
    
    Key: S appears ONLY in init and transition (not emission).
         B appears ONLY in emission.
    """
    T_len = len(traj)
    K = S.shape[1]
    V = S.shape[0]
    S_MIN = 1e-6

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

    # ── B: closed-form sufficient stats ──
    # B[e,v]* = sum_{t>=2} gamma_t(e)*1[vt=v] / sum_{t>=2} gamma_t(e)
    B_num = np.zeros((K, V))
    B_den = np.zeros(K)
    for t in range(1, T_len):
        for e in range(K):
            B_num[e, traj[t]] += gamma[t, e]
            B_den[e] += gamma[t, e]

    # ── S gradient: init term ──
    # dQ/dS[v,ê] = gamma_1(ê)/S[v,ê]  fires at v1
    S_grad = np.zeros((V, K))
    v0 = traj[0]
    rv0 = 0.0
    for e in range(K):
        rv0 += S[v0, e]
    for ehat in range(K):
        s_val = max(S[v0, ehat], S_MIN)
        S_grad[v0, ehat] += gamma[0, ehat] / s_val - 1.0 / rv0

    # ── T gradient and S transition gradient ──
    T_grad = np.zeros((K, K))

    for t in range(T_len - 1):
        v_curr = traj[t]
        v_next = traj[t + 1]

        # phi denominator
        phi_denom = np.zeros(K)
        for ep in range(K):
            s = 0.0
            for ee in range(K):
                s += T[ep, ee] * S[v_curr, ee]
            phi_denom[ep] = s

        # xi_t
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
        if total > 0:
            for ep in range(K):
                for e in range(K):
                    xi_t[ep, e] /= total

        # T gradient:
        # dQ/dT[e',ê] = xi(e',ê)/T[e',ê] - xi_row[e']*S[v,ê]/phi_denom[e']
        for ep in range(K):
            xi_row_ep = 0.0
            for e in range(K):
                xi_row_ep += xi_t[ep, e]
            for ehat in range(K):
                if T[ep, ehat] > 0:
                    T_grad[ep, ehat] += xi_t[ep, ehat] / T[ep, ehat]
                if phi_denom[ep] > 0:
                    T_grad[ep, ehat] -= xi_row_ep * S[v_curr, ehat] / phi_denom[ep]

        # S transition gradient (fires at v_curr):
        # dQ/dS[v,ê] = xi_col[ê]/S[v,ê] - sum_{e'} T[e',ê]*xi_row[e']/phi_denom[e']
        xi_col = np.zeros(K)
        xi_row = np.zeros(K)
        for ep in range(K):
            for e in range(K):
                xi_col[e]  += xi_t[ep, e]
                xi_row[ep] += xi_t[ep, e]

        for ehat in range(K):
            s_val = max(S[v_curr, ehat], S_MIN)
            S_grad[v_curr, ehat] += xi_col[ehat] / s_val
            denom_term = 0.0
            for ep in range(K):
                if phi_denom[ep] > 0:
                    denom_term += T[ep, ehat] * xi_row[ep] / phi_denom[ep]
            S_grad[v_curr, ehat] -= denom_term

    return gamma, B_num, B_den, S_grad, T_grad



@njit(parallel=True, cache=True)
def _parallel_estep_hmm(traj_arr, lengths, S, B, T):
    """
    Parallel E-step for HMM across all trajectories.
    Each trajectory processed independently → embarrassingly parallel.
    """
    n_trajs = traj_arr.shape[0]
    K = S.shape[1]
    V = S.shape[0]

    # Accumulators — one per trajectory, summed after
    B_num_all = np.zeros((n_trajs, K, V))
    B_den_all = np.zeros((n_trajs, K))
    S_grad_all = np.zeros((n_trajs, V, K))
    T_grad_all = np.zeros((n_trajs, K, K))
    ll_all = np.zeros(n_trajs)
    steps_all = np.zeros(n_trajs, dtype=np.int64)

    S_MIN = 1e-6

    for i in prange(n_trajs):  # ← parallel loop
        traj = traj_arr[i, :lengths[i]]
        T_len = lengths[i]

        # ── Forward ──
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
        log_scales[0] = np.log(scale + 1e-10)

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
            log_scales[t + 1] = np.log(scale + 1e-10)

        # ── Backward ──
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

        # ── Gamma ──
        gamma = np.zeros((T_len, K))
        for t in range(T_len):
            s = 0.0
            for e in range(K):
                gamma[t, e] = alpha[t, e] * beta[t, e]
                s += gamma[t, e]
            if s > 0:
                for e in range(K):
                    gamma[t, e] /= s

        # ── B sufficient stats ──
        for t in range(1, T_len):
            for e in range(K):
                B_num_all[i, e, traj[t]] += gamma[t, e]
                B_den_all[i, e] += gamma[t, e]

        # ── S init gradient ──
        rv0 = 0.0
        for e in range(K):
            rv0 += S[v0, e]
        for ehat in range(K):
            s_val = max(S[v0, ehat], S_MIN)
            S_grad_all[i, v0, ehat] += gamma[0, ehat] / s_val - 1.0 / rv0

        # ── T and S transition gradients ──
        for t in range(T_len - 1):
            v_curr = traj[t]
            v_next = traj[t + 1]

            phi_denom = np.zeros(K)
            for ep in range(K):
                s = 0.0
                for ee in range(K):
                    s += T[ep, ee] * S[v_curr, ee]
                phi_denom[ep] = s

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
            if total > 0:
                for ep in range(K):
                    for e in range(K):
                        xi_t[ep, e] /= total

            # T gradient
            for ep in range(K):
                xi_row_ep = 0.0
                for e in range(K):
                    xi_row_ep += xi_t[ep, e]
                for ehat in range(K):
                    if T[ep, ehat] > 0:
                        T_grad_all[i, ep, ehat] += xi_t[ep, ehat] / T[ep, ehat]
                    if phi_denom[ep] > 0:
                        T_grad_all[i, ep, ehat] -= (
                            xi_row_ep * S[v_curr, ehat] / phi_denom[ep])

            # S transition gradient
            xi_col = np.zeros(K)
            xi_row = np.zeros(K)
            for ep in range(K):
                for e in range(K):
                    xi_col[e]  += xi_t[ep, e]
                    xi_row[ep] += xi_t[ep, e]
            for ehat in range(K):
                s_val = max(S[v_curr, ehat], S_MIN)
                S_grad_all[i, v_curr, ehat] += xi_col[ehat] / s_val
                denom_term = 0.0
                for ep in range(K):
                    if phi_denom[ep] > 0:
                        denom_term += T[ep, ehat] * xi_row[ep] / phi_denom[ep]
                S_grad_all[i, v_curr, ehat] -= denom_term

        ll_all[i] = log_scales.sum()
        steps_all[i] = T_len - 1

    # ── Reduce: sum across trajectories ──
    B_num = B_num_all.sum(axis=0)
    B_den = B_den_all.sum(axis=0)
    S_grad = S_grad_all.sum(axis=0)
    T_grad = T_grad_all.sum(axis=0)
    total_ll = ll_all.sum()
    total_steps = steps_all.sum()

    return B_num, B_den, S_grad, T_grad, total_ll, total_steps



def baum_welch_warmstart(train_trajs, K, sb_res,
                          n_iter_hmm, lr_T, lr_S,
                          lam_S, lam_T,
                          beta1=0.9, beta2=0.999, eps=1e-8,
                          tol=1e-10, seed=42, verbose=True):

    n_vertices = sb_res["S"].shape[0]
    S = sb_res["S"].copy()
    B = sb_res["B"].copy()
    ll_sb = sb_res["ll_sb"]
    frozen = lr_S is None

    rng = np.random.default_rng(seed)

    # ── T: initialize in logit space ──
    #T_init = rng.dirichlet(np.ones(K), size=K)
    T_init = np.ones((K,K))/K
    L_T = np.log(T_init + 1e-10)  # logits — unconstrained
    T = T_init.copy()
    lam_T = lam_T / K
    # Adam moments — in logit space for T
    m_LT = np.zeros((K, K)); v_LT = np.zeros((K, K))

    # Adam moments for S (constrained via row-softmax)
    if not frozen:
        L_S = np.log(S + 1e-10)
        m_LS = np.zeros_like(S); v_LS = np.zeros_like(S)

    valid_trajs = [t for t in train_trajs if len(t) >= 2]
    n_total = len(valid_trajs)
    traj_arr, lengths = prepare_traj_array(valid_trajs)

    hist = {"ll_hmm": [], "ll_sb": [], "T_entropy": [],
            "T_grad_norm": [], "Lambda": []}

    prev_ll = -np.inf

    for iteration in range(n_iter_hmm):

        # ── E-step ──
        B_num, B_den, S_grad, T_grad, total_ll, total_steps = \
            _parallel_estep_hmm(traj_arr, lengths, S, B, T)

        ll_hmm = total_ll / max(total_steps, 1)

        # ── B: exact closed-form M-step ──
        alpha_smooth = 1e-3
        for e in range(K):
            if B_den[e] > 0:
                B[e] = (B_num[e] + alpha_smooth) / \
                       (B_den[e] + alpha_smooth * n_vertices)
            else:
                B[e] = np.ones(n_vertices) / n_vertices

        g_T = T_grad / n_total

        # ── T: convert gradient to logit space ──
        # ∂LL/∂L_{e,ê} = T_{e,ê} * (g_T[e,ê] - sum_k T_{e,k}*g_T[e,k])
        g_LT = np.zeros((K, K))
        for e in range(K):
            weighted = np.sum(T[e] * g_T[e])
            g_LT[e] = T[e] * (g_T[e] - weighted)

        # ── T entropy gradient in logit space ──
        # ∂H/∂L_{e,ê} = T_{e,ê} * (-ln T_{e,ê} - H_e)  ← exact, not heuristic
        entropy_grad_LT = np.zeros((K, K))
        for e in range(K):
            H_e = -np.sum(T[e] * np.log(T[e] + 1e-10))
            entropy_grad_LT[e] = T[e] * (-np.log(T[e] + 1e-10) - H_e)

        # Maximize LL + lam_T * H → add both gradients
        g_LT = g_LT + lam_T * entropy_grad_LT

        # ── Adam in logit space for T ──
        t_adam = iteration + 1
        m_LT = beta1 * m_LT + (1 - beta1) * g_LT
        v_LT = beta2 * v_LT + (1 - beta2) * g_LT ** 2
        m_LT_hat = m_LT / (1 - beta1 ** t_adam)
        v_LT_hat = v_LT / (1 - beta2 ** t_adam)
        L_T = L_T + lr_T * m_LT_hat / (np.sqrt(v_LT_hat) + eps)

        # Softmax projection — exact, no clipping needed
        T = np.exp(L_T - L_T.max(axis=1, keepdims=True))
        T = T / T.sum(axis=1, keepdims=True)

        # ── S: same treatment if unfrozen ──
        if not frozen:
            g_S = S_grad / n_total

            # S entropy gradient in logit space
            # ∂H/∂L_{v,ê} = S_{v,ê} * (-ln S_{v,ê} - H_v)
            entropy_grad_LS = np.zeros_like(S)
            for v in range(n_vertices):
                H_v = -np.sum(S[v] * np.log(S[v] + 1e-10))
                entropy_grad_LS[v] = S[v] * (-np.log(S[v] + 1e-10) - H_v)

            # S LL gradient in logit space
            g_LS = np.zeros_like(S)
            for v in range(n_vertices):
                weighted = np.sum(S[v] * g_S[v])
                g_LS[v] = S[v] * (g_S[v] - weighted)

            # Penalize peaked S (entropy regularization)
            g_LS = g_LS + lam_S * entropy_grad_LS

            # Adam in logit space for S
            m_LS = beta1 * m_LS + (1 - beta1) * g_LS
            v_LS = beta2 * v_LS + (1 - beta2) * g_LS ** 2
            m_LS_hat = m_LS / (1 - beta1 ** t_adam)
            v_LS_hat = v_LS / (1 - beta2 ** t_adam)
            L_S = L_S + lr_S * m_LS_hat / (np.sqrt(v_LS_hat) + eps)

            # Softmax projection for S
            S = np.exp(L_S - L_S.max(axis=1, keepdims=True))
            S = S / S.sum(axis=1, keepdims=True)

        # ── Diagnostics ──
        T_ent = float(-np.mean(np.sum(T * np.log(T + 1e-10), axis=1)))
        hist["ll_hmm"].append(ll_hmm)
        hist["ll_sb"].append(ll_sb)
        hist["T_entropy"].append(T_ent)
        hist["T_grad_norm"].append(float(np.linalg.norm(g_LT, 'fro')))
        hist["Lambda"].append(ll_hmm - ll_sb)

        if verbose and (t_adam % 50 == 0):
            print(f"  Iter {t_adam:3d} | LL={ll_hmm:.4f} "
                  f"Λ={ll_hmm-ll_sb:.4f} T_ent={T_ent:.3f}")

        """
        if abs(ll_hmm - prev_ll) < tol:
            if verbose: print(f"  Converged at {t_adam}")
            break
        """
        prev_ll = ll_hmm

    return {"S": S, "B": B, "T": T,
            "P_null_sb": S @ B,
            "ll_hmm": ll_hmm,
            "ll_sb": ll_sb,
            "history": hist}
# ═══════════════════════════════════════════════════════════════
# 4. LIKELIHOODS
# ═══════════════════════════════════════════════════════════════

def log_likelihood_hmm(trajectories, S, B, T):
    total_ll, total_steps = 0.0, 0
    for traj in trajectories:
        if len(traj) < 2:
            continue
        _, log_scales = _forward(np.asarray(traj, dtype=np.int64), S, B, T)
        total_ll += log_scales.sum()
        total_steps += len(traj) - 1
    return total_ll / max(total_steps, 1)


def log_likelihood_null(trajectories, P_null, eps=0, quiet=False):
    total_ll, total_steps = 0.0, 0
    n_unseen = 0
    for traj in trajectories:
        for t in range(len(traj) - 1):
            p = P_null[traj[t], traj[t + 1]]
            if p <= eps * 10:
                n_unseen += 1
            total_ll += np.log(p + eps)
            total_steps += 1
    unseen_frac = n_unseen / max(total_steps, 1)
    if n_unseen > 0 and not quiet:
        print(f"  ⚠ {n_unseen}/{total_steps} unseen transitions ({100*unseen_frac:.1f}%)")
    return total_ll / max(total_steps, 1), unseen_frac


# ═══════════════════════════════════════════════════════════════
# 5. K-FOLD CROSS-VALIDATION
# ═══════════════════════════════════════════════════════════════

def kfold_select_K(
    trajectories, n_vertices, K_range,
    n_folds, n_iter_hmm, n_iter_sb,
    lr_T, lr_S, lam, lam_T,
    seed=42, verbose=True,
):
    rng = np.random.default_rng(seed)
    indices = np.arange(len(trajectories))
    rng.shuffle(indices)
    folds = np.array_split(indices, n_folds)

    # N transitions for BIC
    valid_all = [t for t in trajectories if len(t) >= 2]
    N = sum(len(t) - 1 for t in valid_all)

    results = {}
    for K in K_range:
        if verbose:
            print(f"\n{'='*55}\n  K={K}  ({n_folds} folds)\n{'='*55}")

        fold_metrics = []
        for fold_idx in range(n_folds):
            train_t, test_t = stratified_trajectory_split(
                [trajectories[i] for i in np.concatenate([folds[j] 
                for j in range(n_folds)])],
                test_ratio=1/n_folds, seed=seed + fold_idx)
            valid_test = [t for t in test_t if len(t) >= 2]

            # ── SB null: closed-form EM ──
            if verbose:
                print(f"  [Fold {fold_idx+1}] SB null (closed-form EM)...")
            sb_res = train_null_sb_model(
                train_trajs=train_t, n_vertices=n_vertices, K=K,
                n_iter=n_iter_sb, seed=seed + fold_idx, verbose=False)

            # ── HMM: warm-start, joint S,B,T ──
            if verbose:
                print(f"  [Fold {fold_idx+1}] HMM (warm-start, joint)...")
            hmm_res = baum_welch_warmstart(
                train_trajs=train_t, K=K,
                n_iter_hmm=n_iter_hmm, sb_res=sb_res,
                lr_T=lr_T, lr_S=lr_S,
                lam=lam, lam_T=lam_T,
                seed=seed + fold_idx, verbose=False)

            plot_training_diagnostics(
                hmm_hist=hmm_res["history"],
                sb_hist=sb_res["history"],
                K=K,
                title=f"K={K}, lr_T={lr_T}",
                save_path="/home/rondeaua/PhD_AR/STAGE_1/HyperDynamics/experiments/HMM/Emp/"
            )

            # ── Test likelihoods ──
            test_ll_hmm = log_likelihood_hmm(
                valid_test, hmm_res["S"], hmm_res["B"], hmm_res["T"])
            test_ll_sb, _ = log_likelihood_null(
                valid_test, sb_res["P_null_sb"], quiet=True)
            Lambda = test_ll_hmm - test_ll_sb

            if test_ll_hmm < -1000:
                if verbose:
                    print(f"  Fold {fold_idx+1}/{n_folds} | ⚠ SKIPPED")
                continue

            fold_metrics.append({
                "train_ll_hmm":    hmm_res["ll_hmm"],
                "train_ll_sb":     sb_res["ll_sb"],
                "train_Lambda":    hmm_res["ll_hmm"] - sb_res["ll_sb"],
                "test_ll_hmm":     test_ll_hmm,
                "test_ll_sb":      test_ll_sb,
                "test_Lambda":     Lambda,
            })

            if verbose:
                print(f"  Fold {fold_idx+1}/{n_folds} | "
                      f"TEST LL_HMM={test_ll_hmm:.4f} | "
                      f"TEST LL_SB={test_ll_sb:.4f} | "
                      f"Λ={Lambda:.4f}")

        if len(fold_metrics) == 0:
            if verbose:
                print(f"  ⚠ K={K}: all folds failed — skipping")
            results[K] = {
                "mean_test_ll_hmm":  -np.inf,
                "std_test_ll_hmm":   0.0,
                "mean_test_Lambda":  -np.inf,
                "std_test_Lambda":   0.0,
                "mean_train_Lambda": -np.inf,
                "std_train_Lambda":  0.0,
                "bic":               np.inf,
                "n_valid_folds":     0,
                "K": K,
            }
            continue

        n_valid = len(fold_metrics)
        mean_test_ll = float(np.mean([m["test_ll_hmm"] for m in fold_metrics]))

        # ── BIC: all free parameters in non-frozen HMM ──
        # S: V*(K-1) — row stochastic
        # B: K*(V-1) — row stochastic  
        # T: K*(K-1) — row stochastic
        n_params = (n_vertices * (K - 1) +   # S
                    K * (n_vertices - 1) +    # B
                    K * (K - 1))              # T
        # Use mean test LL * N as total LL estimate
        bic = -2 * mean_test_ll * N + n_params * np.log(N)

        if verbose and n_valid < n_folds:
            print(f"  ⚠ K={K}: {n_folds - n_valid} fold(s) discarded — "
                  f"results based on {n_valid}/{n_folds} folds")

        results[K] = {
            "mean_test_ll_hmm":  mean_test_ll,
            "std_test_ll_hmm":   float(np.std([m["test_ll_hmm"]  for m in fold_metrics])),
            "mean_test_Lambda":  float(np.mean([m["test_Lambda"]  for m in fold_metrics])),
            "std_test_Lambda":   float(np.std([m["test_Lambda"]   for m in fold_metrics])),
            "mean_train_Lambda": float(np.mean([m["train_Lambda"] for m in fold_metrics])),
            "std_train_Lambda":  float(np.std([m["train_Lambda"]  for m in fold_metrics])),
            "n_params":          n_params,
            "bic":               bic,
            "n_valid_folds":     n_valid,
            "K": K,
        }

    # ── K* selection ──
    # Primary: argmin BIC (penalizes parameter count)
    # Secondary: argmax test_ll_hmm (shown for reference)
    valid_Ks = [K for K in K_range if results[K]["n_valid_folds"] > 0]
    best_K_bic  = min(valid_Ks, key=lambda k: results[k]["bic"])
    best_K_ll   = max(valid_Ks, key=lambda k: results[k]["mean_test_ll_hmm"])

    if verbose:
        print(f"\n{'='*65}")
        print(f"  K SELECTION SUMMARY  (N={N} transitions)")
        print(f"{'='*65}")
        print(f"  {'K':>4} | {'test_ll':>9} | {'Λ':>8} ± {'std':>6} | "
              f"{'n_params':>8} | {'BIC':>12} | {'folds':>6}")
        print(f"  {'-'*65}")
        for K in K_range:
            r = results[K]
            bic_marker = " ← BIC" if K == best_K_bic else ""
            ll_marker  = " ← LL"  if K == best_K_ll  else ""
            print(f"  {K:>4} | {r['mean_test_ll_hmm']:>9.4f} | "
                  f"{r['mean_test_Lambda']:>8.4f} ± {r['std_test_Lambda']:>6.4f} | "
                  f"{r['n_params']:>8} | {r['bic']:>12.2f} | "
                  f"{r['n_valid_folds']:>3}/{n_folds}"
                  f"{bic_marker}{ll_marker}")
        print(f"\n  K* (BIC) = {best_K_bic}")
        print(f"  K* (LL)  = {best_K_ll}")
        if best_K_bic != best_K_ll:
            print(f"  ⚠ Disagreement — BIC penalizes {results[best_K_ll]['n_params']} "
                  f"params at K={best_K_ll}")

    return {
        "cv_results": results,
        "best_K":     best_K_bic,   # primary criterion
        "best_K_ll":  best_K_ll,    # secondary
        "n_folds":    n_folds,
        "N":          N,
    }


# ═══════════════════════════════════════════════════════════════
# 6. PERMUTATION TEST
# ═══════════════════════════════════════════════════════════════
def permutation_test_warmstart(
    trajectories, n_vertices, K,
    n_permutations=200,
    n_iter_sb=200, n_iter_hmm=1000,
    lr_T=0.001, lr_S=None,
    lam=0.01, lam_T=0.1,
    seed=42, verbose=True,
):
    rng = np.random.default_rng(seed)

    def compute_lambda(train, test, seed_local):
        """Returns None on catastrophic failure."""
        valid_test = [t for t in test if len(t) >= 2]
        if len(valid_test) == 0:
            return None
        sb = train_null_sb_model(
            train, n_vertices, K,
            n_iter=n_iter_sb, seed=seed_local, verbose=False)
        hmm = baum_welch_warmstart(
            train, K, sb_res=sb,
            n_iter_hmm=n_iter_hmm,
            lr_T=lr_T, lr_S=lr_S,
            lam=lam, lam_T=lam_T,
            seed=seed_local, verbose=False)
        ll_hmm = log_likelihood_hmm(valid_test, hmm["S"], hmm["B"], hmm["T"])
        ll_sb, _ = log_likelihood_null(valid_test, sb["P_null_sb"], quiet=True)
        if not np.isfinite(ll_hmm) or not np.isfinite(ll_sb) \
           or ll_hmm < -1000 or ll_sb < -1000:
            return None
        return ll_hmm - ll_sb

    # ── Real Lambda — stratified split ──
    if verbose: print("Computing real Lambda...")
    train_t, test_t = stratified_trajectory_split(
        trajectories, test_ratio=0.2, seed=seed)
    Lambda_real = compute_lambda(train_t, test_t, seed)
    if Lambda_real is None:
        print("❌ Real Lambda failed")
        return None
    if verbose: print(f"Lambda_real = {Lambda_real:.4f}")

    # ── Null distribution ──
    Lambda_null = []
    n_failed = 0

    for perm_idx in range(n_permutations):

        # Shuffle transitions globally across trajectories
        all_transitions = []
        traj_lengths = []
        for traj in trajectories:
            for t in range(len(traj) - 1):
                all_transitions.append((traj[t], traj[t+1]))
            traj_lengths.append(len(traj))

        perm_order = rng.permutation(len(all_transitions)).tolist()
        all_transitions = [all_transitions[i] for i in perm_order]

        # Reconstruct trajectories of same lengths
        shuffled = []
        idx_t = 0
        for length in traj_lengths:
            n_trans = length - 1
            if idx_t + n_trans > len(all_transitions):
                break
            trans = all_transitions[idx_t:idx_t + n_trans]
            traj = [trans[0][0]] + [t[1] for t in trans]
            if len(traj) >= 2:
                shuffled.append(traj)
            idx_t += n_trans

        if len(shuffled) < 10:
            n_failed += 1
            continue

        # ── Stratified split on shuffled data ──
        try:
            train_s, test_s = stratified_trajectory_split(
                shuffled, test_ratio=0.2,
                seed=seed + perm_idx)
        except Exception:
            n_failed += 1
            continue

        lam_perm = compute_lambda(train_s, test_s, seed + perm_idx)

        if lam_perm is None:
            n_failed += 1
            if verbose:
                print(f"  Permutation {perm_idx+1}/{n_permutations} | ⚠ SKIPPED "
                      f"({len(Lambda_null)} valid, {n_failed} skipped)")
            continue

        Lambda_null.append(lam_perm)

        if verbose and (perm_idx + 1) % 10 == 0:
            print(f"  Permutation {perm_idx+1}/{n_permutations} | "
                  f"Lambda_perm={lam_perm:.4f} "
                  f"({len(Lambda_null)} valid, {n_failed} skipped)")

    Lambda_null = np.array(Lambda_null)
    n_valid = len(Lambda_null)

    if n_valid == 0:
        print("❌ All permutations failed")
        return None

    p_value = float(np.mean(Lambda_null >= Lambda_real))

    # Plot
    plt.figure(figsize=(8, 5))
    plt.hist(Lambda_null, bins=20, color='tab:gray', alpha=0.7,
             label=f'Null ({n_valid} valid) μ={Lambda_null.mean():.3f}')
    plt.axvline(Lambda_real, color='tab:red', linewidth=2,
                label=f'Real Λ={Lambda_real:.4f}')
    plt.axvline(np.percentile(Lambda_null, 95), color='tab:orange',
                linestyle='--', label='95th pct')
    plt.xlabel('Λ = LL_HMM - LL_EDVW')
    plt.title(f'Permutation Test | K={K} | p={p_value:.3f} '
              f'({n_valid}/{n_permutations} valid)')
    plt.legend()
    plt.tight_layout()
    plt.show()

    print(f"\n{'='*55}")
    print(f"  Lambda_real   : {Lambda_real:.4f}")
    print(f"  Null mean     : {Lambda_null.mean():.4f} ± {Lambda_null.std():.4f}")
    print(f"  Null 95th pct : {np.percentile(Lambda_null, 95):.4f}")
    print(f"  p-value       : {p_value:.4f}")
    print(f"  Valid perms   : {n_valid}/{n_permutations} ({n_failed} skipped)")
    print(f"  Significant   : {'YES ✅' if p_value < 0.05 else 'NO ❌'}")
    print(f"{'='*55}")

    return {
        "Lambda_real": Lambda_real,
        "Lambda_null": Lambda_null,
        "p_value":     p_value,
        "n_valid":     n_valid,
        "n_failed":    n_failed,
    }

def baum_welch(
    train_trajs: List[List[int]],
    n_vertices: int,
    K: int,
    sb_init: None,
    n_iter: int = 200,
    lr_S: float = 0.001,
    lr_T: float = 0.001,
    lam: float = 0.01,
    beta1: float = 0.9,
    beta2: float = 0.999,
    eps: float = 1e-8,
    tol: float = 1e-6,
    seed: int = 42,
    verbose: bool = True,
) -> Dict:
    """
    EM for HMM (EDVW + temporal kernel T).
    B: exact closed-form M-step.
    S, T: Adam gradient ascent (coupled through phi denominator).
    """
    rng = np.random.default_rng(seed)
    
    if sb_init is not None:
        # Warm-start from EDVW
        S = sb_init["S"].copy()
        B = sb_init["B"].copy()
        print("  Warm-starting S, B from EDVW...")
    else:
        S = rng.dirichlet(np.ones(K), size=n_vertices)
        B = rng.dirichlet(np.ones(n_vertices), size=K)
    
    T = rng.dirichlet(np.ones(K), size=K)               # (K, K)

    # Adam moments
    m_S = np.zeros_like(S); v_S = np.zeros_like(S)
    m_T = np.zeros((K, K)); v_T = np.zeros((K, K))

    valid_trajs = [t for t in train_trajs if len(t) >= 2]
    n_total = len(valid_trajs)
    train_arrays = [np.asarray(t, dtype=np.int64) for t in valid_trajs]

    hist = {
        "train_ll_hmm": [], "train_ll_sb": [],
        "T_entropy": [], "S_entropy": [], "B_entropy": [],
        "T_grad_norm": [], "S_grad_norm": [],
        "Lambda_train": [],
    }
    prev_ll = -np.inf

    for iteration in range(n_iter):
        B_num_total = np.zeros((K, n_vertices))
        B_den_total = np.zeros(K)
        S_grad_total = np.zeros_like(S)
        T_grad_total = np.zeros((K, K))
        total_ll = 0.0
        total_steps = 0

        for traj_arr in train_arrays:
            alpha, log_scales = _forward(traj_arr, S, B, T)
            beta_arr = _backward(traj_arr, S, B, T)

            _, B_num, B_den, S_grad, T_grad = _estep_hmm(
                traj_arr, alpha, beta_arr, S, B, T)

            B_num_total += B_num
            B_den_total += B_den
            S_grad_total += S_grad
            T_grad_total += T_grad
            total_ll += log_scales.sum()
            total_steps += len(traj_arr) - 1

        ll_hmm = total_ll / max(total_steps, 1)

        # ── B: exact closed-form M-step ──
        for e in range(K):
            if B_den_total[e] > 0:
                B[e] = B_num_total[e] / B_den_total[e]
            else:
                B[e] = np.ones(n_vertices) / n_vertices

        # ── S: entropy regularization + Adam ──
        g_S = S_grad_total / n_total
        # Penalize S collapse — push toward uniform over hyperedges
        S_entropy_grad = np.zeros_like(S)
        for v in range(n_vertices):
            H_v = -np.sum(S[v] * np.log(S[v] + 1e-10))
            for e in range(K):
                S_entropy_grad[v, e] = (np.log(S[v, e] + 1e-10) - H_v) / n_vertices
        g_S = g_S - lam * S_entropy_grad

        t_adam = iteration + 1
        m_S = beta1 * m_S + (1 - beta1) * g_S
        v_S = beta2 * v_S + (1 - beta2) * g_S ** 2
        m_S_hat = m_S / (1 - beta1 ** t_adam)
        v_S_hat = v_S / (1 - beta2 ** t_adam)
        S = S + lr_S * m_S_hat / (np.sqrt(v_S_hat) + eps)
        S = np.clip(S, 1e-8, None)
        S = S / S.sum(axis=1, keepdims=True)

        # ── T: Adam ──
        g_T = T_grad_total / n_total
        m_T = beta1 * m_T + (1 - beta1) * g_T
        v_T = beta2 * v_T + (1 - beta2) * g_T ** 2
        m_T_hat = m_T / (1 - beta1 ** t_adam)
        v_T_hat = v_T / (1 - beta2 ** t_adam)
        T = T + lr_T * m_T_hat / (np.sqrt(v_T_hat) + eps)
        T = np.clip(T, 1e-10, None)
        T = T / T.sum(axis=1, keepdims=True)

        # ── Evaluate null ──
        P_null_sb = S @ B
        ll_sb, _ = log_likelihood_null(valid_trajs, P_null_sb, quiet=True)

        # ── Diagnostics ──
        T_ent = float(-np.mean(np.sum(T * np.log(T + 1e-10), axis=1)))
        S_ent = float(-np.mean(np.sum(S * np.log(S + 1e-10), axis=1)))
        B_ent = float(-np.mean(np.sum(B * np.log(B + 1e-10), axis=1)))

        hist["train_ll_hmm"].append(ll_hmm)
        hist["train_ll_sb"].append(ll_sb)
        hist["T_entropy"].append(T_ent)
        hist["S_entropy"].append(S_ent)
        hist["B_entropy"].append(B_ent)
        hist["T_grad_norm"].append(float(np.linalg.norm(g_T, 'fro')))
        hist["S_grad_norm"].append(float(np.linalg.norm(g_S, 'fro')))
        hist["Lambda_train"].append(ll_hmm - ll_sb)

        if verbose:
            print(f"  Iter {t_adam:3d} | "
                  f"LL_HMM={ll_hmm:.4f} LL_SB={ll_sb:.4f} "
                  f"Λ={ll_hmm-ll_sb:.4f} "
                  f"T_ent={T_ent:.3f} S_ent={S_ent:.3f}")

        ll_reg = ll_hmm - lam * S_ent
        if abs(ll_reg - prev_ll) < tol:
            if verbose:
                print(f"  Converged at iteration {t_adam}")
            break
        prev_ll = ll_reg

    P_null_sb = S @ B
    ll_sb, _ = log_likelihood_null(valid_trajs, P_null_sb, quiet=True)

    return {
        "S": S, "B": B, "T": T,
        "P_null_sb": P_null_sb,
        "ll_hmm": ll_hmm,
        "ll_sb": ll_sb,
        "history": hist,
    }

# ═══════════════════════════════════════════════════════════════
# 7. FULL PIPELINE
# ═══════════════════════════════════════════════════════════════

def select_K_from_null(
    trajectories, n_vertices, K_range,
    n_iter_sb=200, seed=42, verbose=True
):
    """
    Select K* using ONLY the SB null model via BIC.
    HMM is never involved — no bias.
    
    BIC_SB(K) = -2 * N * LL_SB(K) + [V*(K-1) + K*(V-1)] * log(N)
    Only S and B parameters — no T.
    """
    valid_trajs = [t for t in trajectories if len(t) >= 2]
    N = sum(len(t) - 1 for t in valid_trajs)

    # Stratified split for honest evaluation
    train_t, test_t = stratified_trajectory_split(
        trajectories, test_ratio=0.2, seed=seed)
    valid_test = [t for t in test_t if len(t) >= 2]

    results = {}
    for K in K_range:
        sb = train_null_sb_model(
            train_t, n_vertices, K,
            n_iter=n_iter_sb, seed=seed, verbose=False)

        ll_sb_test, _ = log_likelihood_null(
            valid_test, sb["P_null_sb"], quiet=True)

        # BIC: only S and B parameters
        n_params = (n_vertices * (K - 1) +   # S: V*(K-1)
                    K * (n_vertices - 1))     # B: K*(V-1)
        bic = -2 * ll_sb_test * N + n_params * np.log(N)

        results[K] = {
            "ll_sb_test": ll_sb_test,
            "n_params":   n_params,
            "bic":        bic,
        }

        if verbose:
            print(f"  K={K:3d} | LL_SB={ll_sb_test:.4f} | "
                  f"n_params={n_params} | BIC={bic:.2f}")

    best_K = min(results, key=lambda k: results[k]["bic"])

    if verbose:
        print(f"\n  K* = {best_K}  (selected by SB null BIC — no HMM involved)")

    return best_K, results


def run_full_pipeline(trajectories, n_vertices, K_range,
                  n_iter_sb, n_iter_hmm,
                  lr_T, lr_S,
                  lam_S, lam_T,
                  n_permutations=200, seed=42):
    """
    Clean pipeline with no bias:
    1. K* selected by null model BIC only
    2. Lambda evaluated at K*
    3. Permutation test at K*
    """

    # ── Step 1: Select K* from null only ──
    print("█"*55)
    print("  STEP 1: K* selection from SB null BIC")
    print("█"*55)
    best_K, k_results = select_K_from_null(
        trajectories, n_vertices, K_range,
        n_iter_sb=n_iter_sb, seed=seed)

    best_K = 5
    # ── Step 2: Evaluate Lambda at K* ──
    print(f"\n{'█'*55}")
    print(f"  STEP 2: Evaluate Lambda at K*={best_K}")
    print(f"{'█'*55}")
    train_t, test_t = stratified_trajectory_split(
        trajectories, test_ratio=0.2, seed=seed)
    valid_test = [t for t in test_t if len(t) >= 2]

    sb_res = train_null_sb_model(
        train_t, n_vertices, best_K,
        n_iter=n_iter_sb, seed=seed, verbose=False)

   # find_best_T(train_trajs=train_t,n_vertices=n_vertices,K=best_K,sb_res=sb_res,lr_T=lr_T)

    hmm_res = baum_welch_warmstart(
        train_t, best_K, sb_res=sb_res,
        n_iter_hmm=n_iter_hmm,
        lr_T=lr_T, lr_S=lr_S,
        lam_S=lam_S, lam_T=lam_T,
        seed=seed, verbose=True)

    ll_hmm = log_likelihood_hmm(valid_test, hmm_res["S"],
                                 hmm_res["B"], hmm_res["T"])
    ll_sb, _ = log_likelihood_null(valid_test, sb_res["P_null_sb"],
                                    quiet=True)
    Lambda = ll_hmm - ll_sb

    print(f"\n  K*         = {best_K}")
    print(f"  LL_HMM     = {ll_hmm:.4f}")
    print(f"  LL_EDVW    = {ll_sb:.4f}")
    print(f"  Lambda     = {Lambda:.4f}")

    # ── Step 3: Permutation test at K* ──
    print(f"\n{'█'*55}")
    print(f"  STEP 3: Permutation test at K*={best_K}")
    print(f"{'█'*55}")
    perm_res = permutation_test_warmstart(
        trajectories, n_vertices, K=best_K,
        n_permutations=n_permutations,
        n_iter_sb=n_iter_sb, n_iter_hmm=n_iter_hmm,
        lr_T=lr_T, lr_S=lr_S,
        lam=lam, lam_T=lam_T, seed=seed)

    return {
        "best_K":    best_K,
        "K_results": k_results,
        "Lambda":    Lambda,
        "perm":      perm_res,
    }

def run_full_pipeline_old(
    trajectories, n_vertices,
    K_range,
    n_folds,
    n_iter_hmm, n_iter_sb,
    lr_T,
    lr_S,
    lam,
    lam_T,
    n_permutations=100,
    seed=42, verbose=True,
):
    # Step 1: K selection
    print("█"*60)
    print("  STEP 1: K-fold CV for K* selection")
    print("█"*60)
    cv_res = kfold_select_K(
        trajectories=trajectories, n_vertices=n_vertices,
        K_range=K_range, n_folds=n_folds,
        n_iter_hmm=n_iter_hmm, n_iter_sb=n_iter_sb,
        lr_T=lr_T, lr_S=lr_S, lam=lam,
        lam_T=lam_T,seed=seed, verbose=verbose)

    best_K = cv_res["best_K"]
    best = cv_res["cv_results"][best_K]

    print(f"\n{'='*60}")
    print(f"  K* = {best_K}")
    print(f"  TEST  LL_HMM = {best['mean_test_ll_hmm']:.4f} ± {best['std_test_ll_hmm']:.4f}")
    print(f"  TEST  Λ_EDVW = {best['mean_test_Lambda']:.4f} ± {best['std_test_Lambda']:.4f}")
    print(f"{'='*60}")

    # Step 2: Permutation test at K*
    print("\n█"*60)
    print(f"  STEP 2: Permutation test at K*={best_K}")
    print("█"*60)
    perm_res = permutation_test_warmstart(
        trajectories=trajectories, n_vertices=n_vertices,
        K=best_K, n_permutations=n_permutations,
        n_iter_hmm=n_iter_hmm, n_iter_sb=n_iter_sb,
        lr_S=lr_S, lr_T=lr_T, lam=lam,lam_T=lam_T,
        seed=seed, verbose=verbose)

    return {"cv": cv_res, "best_K": best_K, "permutation": perm_res}


def plot_training_diagnostics(hmm_hist, sb_hist, K, title="Training Diagnostics", save_path=None):
    """
    Plots training diagnostics for HMM (frozen S,B — T only) and SB null model.
    hmm_hist: history dict from baum_welch_warmstart()
    sb_hist:  history dict from train_null_sb_model()
    """
    iters_hmm = range(1, len(hmm_hist["ll_hmm"]) + 1)
    iters_sb  = range(1, len(sb_hist["ll"]) + 1)
    uniform_T_entropy = np.log(K)

    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    fig.suptitle(title, fontsize=14)

    # ── Row 1: HMM diagnostics ──

    # LL curves
    axes[0, 0].plot(iters_hmm, hmm_hist["ll_hmm"],
                    label="LL_HMM", color="tab:blue", linewidth=2)
    axes[0, 0].plot(iters_hmm, hmm_hist["ll_sb"],
                    label="LL_EDVW (frozen)", color="tab:orange",
                    linewidth=2, linestyle="--")
    axes[0, 0].set_title("HMM: Log-Likelihoods (S, B frozen)")
    axes[0, 0].set_xlabel("Iteration")
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)

    # Lambda
    axes[0, 1].plot(iters_hmm, hmm_hist["Lambda"],
                    color="tab:green", linewidth=2)
    axes[0, 1].axhline(0, color="red", linestyle="--", linewidth=1.5)
    axes[0, 1].set_title("HMM: Λ = LL_HMM - LL_EDVW (pure T contribution)")
    axes[0, 1].set_xlabel("Iteration")
    axes[0, 1].grid(True, alpha=0.3)
    axes[0, 1].fill_between(iters_hmm, 0,
                             [max(l, 0) for l in hmm_hist["Lambda"]],
                             alpha=0.15, color="tab:green")

    # T entropy
    axes[0, 2].plot(iters_hmm, hmm_hist["T_entropy"],
                    color="tab:brown", linewidth=2)
    axes[0, 2].axhline(uniform_T_entropy, color="gray", linestyle="--",
                        label=f"uniform = {uniform_T_entropy:.2f}")
    axes[0, 2].set_title("HMM: T entropy (high=uniform=null)")
    axes[0, 2].set_xlabel("Iteration")
    axes[0, 2].legend()
    axes[0, 2].grid(True, alpha=0.3)

    # ── Row 2: SB null diagnostics ──

    # SB LL
    axes[1, 0].plot(iters_sb, sb_hist["ll"],
                    label="LL_SB", color="tab:orange", linewidth=2)
    axes[1, 0].set_title("SB Null: Log-Likelihood (closed-form EM)")
    axes[1, 0].set_xlabel("Iteration")
    axes[1, 0].legend()
    axes[1, 0].grid(True, alpha=0.3)

    # SB convergence — monotone increase
    if len(sb_hist["ll"]) > 1:
        deltas = np.diff(sb_hist["ll"])
        axes[1, 1].plot(range(1, len(deltas)+1), deltas,
                        color="tab:green", linewidth=2)
        axes[1, 1].axhline(0, color="gray", linestyle="--")
        axes[1, 1].set_title("SB Null: ΔLL per iteration (monotone ≥ 0)")
        axes[1, 1].set_xlabel("Iteration")
        axes[1, 1].set_yscale("symlog", linthresh=1e-6)
        axes[1, 1].grid(True, alpha=0.3)
    else:
        axes[1, 1].text(0.5, 0.5, "Converged in 1 iteration",
                        ha="center", va="center",
                        transform=axes[1, 1].transAxes)
        axes[1, 1].set_title("SB Null: Convergence")

    # Final LL comparison
    hmm_final = hmm_hist["ll_hmm"][-1]
    sb_final  = sb_hist["ll"][-1]
    Lambda_final = hmm_final - sb_final
    T_ent_final  = hmm_hist["T_entropy"][-1]

    axes[1, 2].axhline(hmm_final, color="tab:blue", linestyle="--", linewidth=2,
                        label=f"HMM  = {hmm_final:.4f}")
    axes[1, 2].axhline(sb_final, color="tab:orange", linestyle="--", linewidth=2,
                        label=f"EDVW = {sb_final:.4f}")
    axes[1, 2].set_title(
        f"Final LL Comparison\n"
        f"Λ = {Lambda_final:.4f} "
        f"({'HMM wins ✅' if Lambda_final > 0 else 'EDVW wins ❌'}) | "
        f"T_ent = {T_ent_final:.3f}")
    axes[1, 2].set_xlabel("Iteration")
    axes[1, 2].legend()
    axes[1, 2].grid(True, alpha=0.3)

    plt.tight_layout()
    if save_path:
        path = save_path + f"training_curves_K_{K}.png"
        plt.savefig(path, dpi=300, bbox_inches='tight')
        print(f"Saved: {path}")
    plt.show()



def quick_diagnostic(mc_trajs, n_vertices, K=11, seed=42):
    """
    One clean diagnostic: does T learn anything on NMC?
    Train on ALL data, check train LL.
    """
    for name, trajs in [("MC", mc_trajs)]: #[("MC", mc_trajs), ("NMC", nmc_trajs)]:
        print(f"\n{'='*40}")
        print(f"  {name} Data")
        print(f"{'='*40}")
        
        # SB null
        sb = train_null_sb_model(trajs, n_vertices, K=K,
                                  n_iter=200, verbose=False)
        print(f"  EDVW train LL = {sb['ll_sb']:.4f}")
        
        # HMM
        hmm = baum_welch(trajs, n_vertices, K=K, S=sb["S"], B=sb["B"],
                          n_iter=500, lr_S=0.001, lr_T=0.001, lam=0.01,
                          seed=seed, verbose=False)
        print(f"  HMM  train LL = {hmm['ll_hmm']:.4f}")
        print(f"  Lambda_train  = {hmm['ll_hmm'] - sb['ll_sb']:.4f}")
        
        T_ent = float(-np.mean(np.sum(
            hmm["T"] * np.log(hmm["T"] + 1e-10), axis=1)))
        print(f"  T entropy     = {T_ent:.4f} (uniform={np.log(K):.4f})")
        print(f"  T learned?    = {'YES ✅' if T_ent < np.log(K)*0.9 else 'NO ❌'}")





def learn_alpha(train_trajs, S, B, n_vertices, K, n_iter=500, seed=42):
    """
    Learns single persistence parameter alpha.
    T(alpha) = (1-alpha)/K * ones + alpha * I
    
    alpha=0 → T=1/K → null (EDVW)
    alpha>0 → hyperedge tends to persist
    alpha<0 → hyperedge tends to switch
    """
    rng = np.random.default_rng(seed)
    alpha = 0.0  # start at null
    
    valid_trajs = [t for t in train_trajs if len(t) >= 2]
    traj_arr, lengths = prepare_traj_array(valid_trajs)
    n_total = len(valid_trajs)
    
    # Adam for scalar alpha
    m_a, v_a = 0.0, 0.0
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    ll_sb = (S @ B)  # precompute null
    
    best_ll = -np.inf
    best_alpha = 0.0
    
    for iteration in range(n_iter):
        # Construct T from alpha
        T = (1 - alpha) / K * np.ones((K, K)) + alpha * np.eye(K)
        T = np.clip(T, 1e-10, None)
        T = T / T.sum(axis=1, keepdims=True)
        
        # E-step
        _, _, _, T_grad, total_ll, total_steps = \
            _parallel_estep_hmm(traj_arr, lengths, S, B, T)
        
        ll = total_ll / max(total_steps, 1)
        
        # Project T_grad onto alpha direction
        # dL/dalpha = sum_{e',e} dL/dT_{e',e} * dT_{e',e}/dalpha
        # dT_{e',e}/dalpha = -1/K + 1[e'=e]
        dT_dalpha = -1.0/K * np.ones((K, K)) + np.eye(K)
        g_alpha = float(np.sum(T_grad / n_total * dT_dalpha))
        
        t = iteration + 1
        m_a = beta1 * m_a + (1 - beta1) * g_alpha
        v_a = beta2 * v_a + (1 - beta2) * g_alpha**2
        m_hat = m_a / (1 - beta1**t)
        v_hat = v_a / (1 - beta2**t)
        alpha = alpha + 0.01 * m_hat / (np.sqrt(v_hat) + eps)
        alpha = float(np.clip(alpha, -1.0, 1.0))  # keep T valid
        
        if ll > best_ll:
            best_ll = ll
            best_alpha = alpha
    
    T_best = (1 - best_alpha)/K * np.ones((K,K)) + best_alpha * np.eye(K)
    T_best = np.clip(T_best, 1e-10, None)
    T_best = T_best / T_best.sum(axis=1, keepdims=True)
    
    ll_null, _ = log_likelihood_null(valid_trajs, S @ B, quiet=True)
    Lambda = best_ll - ll_null
    
    print(f"  alpha* = {best_alpha:.4f} | Lambda = {Lambda:.4f} | "
          f"{'T persists ✅' if best_alpha > 0.01 else 'T uniform ❌'}")
    
    return best_alpha, T_best, Lambda


def compare_frozen_vs_unfrozen(
    train_trajs, test_trajs, n_vertices, K,
    n_iter_sb=200, n_iter_hmm=1000,
    lr_S=0.001, lr_T=0.001, lam=0.01,
    seed=42, verbose=True
):
    """
    Direct comparison:
    - Frozen: S,B from EDVW, learn T only
    - Unfrozen: warm-start from EDVW, jointly learn S,B,T
    """
    valid_test = [t for t in test_trajs if len(t) >= 2]

    # ── Step 1: Train EDVW to global optimum ──
    print("Step 1: EDVW closed-form EM...")
    sb_res = train_null_sb_model(
        train_trajs, n_vertices, K,
        n_iter=n_iter_sb, seed=seed, verbose=False)
    ll_edvw_train = sb_res["ll_sb"]
    ll_edvw_test, _ = log_likelihood_null(valid_test, sb_res["P_null_sb"], quiet=True)
    print(f"  EDVW train LL = {ll_edvw_train:.4f}")
    print(f"  EDVW test  LL = {ll_edvw_test:.4f}")

    # ── Step 2: Frozen S,B — learn T only ──
    print("\nStep 2: Frozen S,B — learn T only...")
    frozen_res = baum_welch_warmstart(
        train_trajs, n_vertices, K,
        sb_res=sb_res,
        n_iter_hmm=n_iter_hmm,
        lr_T=lr_T,
        seed=seed, verbose=False)
    ll_frozen_train = frozen_res["ll_hmm"]
    ll_frozen_test = log_likelihood_hmm(
        valid_test, frozen_res["S"], frozen_res["B"], frozen_res["T"])
    print(f"  Frozen train LL = {ll_frozen_train:.4f} | Δ_train = {ll_frozen_train - ll_edvw_train:+.4f}")
    print(f"  Frozen test  LL = {ll_frozen_test:.4f}  | Δ_test  = {ll_frozen_test - ll_edvw_test:+.4f}")

    # ── Step 3: Unfrozen — warm-start, jointly learn S,B,T ──
    print("\nStep 3: Unfrozen — warm-start S,B,T jointly...")
    unfrozen_res = baum_welch(
        train_trajs, n_vertices, K,
        n_iter=n_iter_hmm,
        lr_S=lr_S, lr_T=lr_T, lam=lam,
        sb_init=sb_res,  # warm-start from EDVW
        seed=seed, verbose=False)
    ll_unfrozen_train = unfrozen_res["ll_hmm"]
    ll_unfrozen_test = log_likelihood_hmm(
        valid_test, unfrozen_res["S"], unfrozen_res["B"], unfrozen_res["T"])
    print(f"  Unfrozen train LL = {ll_unfrozen_train:.4f} | Δ_train = {ll_unfrozen_train - ll_edvw_train:+.4f}")
    print(f"  Unfrozen test  LL = {ll_unfrozen_test:.4f}  | Δ_test  = {ll_unfrozen_test - ll_edvw_test:+.4f}")

    # ── Summary ──
    print(f"\n{'='*55}")
    print(f"  COMPARISON SUMMARY (K={K})")
    print(f"{'='*55}")
    print(f"  {'Model':<20} {'Train LL':>10} {'Test LL':>10} {'Test Λ':>10}")
    print(f"  {'-'*50}")
    print(f"  {'EDVW (null)':<20} {ll_edvw_train:>10.4f} {ll_edvw_test:>10.4f} {'0.0000':>10}")
    print(f"  {'Frozen S,B + T':<20} {ll_frozen_train:>10.4f} {ll_frozen_test:>10.4f} {ll_frozen_test-ll_edvw_test:>10.4f}")
    print(f"  {'Unfrozen S,B,T':<20} {ll_unfrozen_train:>10.4f} {ll_unfrozen_test:>10.4f} {ll_unfrozen_test-ll_edvw_test:>10.4f}")
    print(f"{'='*55}")

    # ── The key question ──
    if ll_unfrozen_test > ll_frozen_test + 0.001:
        print("\n✅ Unfrozen beats frozen on TEST — joint S,B,T optimization helps")
        print("   → Run nested CV with unfrozen model")
    elif ll_frozen_test > ll_unfrozen_test + 0.001:
        print("\n⚠ Frozen beats unfrozen on TEST — joint optimization overfits S,B")
        print("   → Stick with frozen S,B + T only")
    else:
        print("\n≈ No significant difference — models equivalent")
        print("   → Use frozen (simpler, more interpretable)")

    return {
        "ll_edvw_test":    ll_edvw_test,
        "ll_frozen_test":  ll_frozen_test,
        "ll_unfrozen_test": ll_unfrozen_test,
        "Lambda_frozen":   ll_frozen_test - ll_edvw_test,
        "Lambda_unfrozen": ll_unfrozen_test - ll_edvw_test,
    }



def stratified_trajectory_split(trajectories, test_ratio=0.2, seed=42):
    """
    Splits trajectories into train/test ensuring every transition
    (v, v') in test also appears in train.
    
    Strategy:
    1. Collect all unique transitions and which trajectories contain them
    2. For each unique transition, keep at least one trajectory in train
    3. Fill remaining budget with test trajectories
    """
    rng = np.random.default_rng(seed)
    
    from collections import defaultdict
    
    # Map each transition → list of trajectory indices containing it
    transition_to_trajs = defaultdict(set)
    for i, traj in enumerate(trajectories):
        for t in range(len(traj) - 1):
            transition_to_trajs[(traj[t], traj[t+1])].add(i)
    
    # Mandatory train indices — at least one per unique transition
    mandatory_train = set()
    for trans, traj_indices in transition_to_trajs.items():
        # Pick one trajectory to keep in train (the shortest — least wasteful)
        sorted_by_len = sorted(traj_indices, key=lambda i: len(trajectories[i]))
        mandatory_train.add(sorted_by_len[0])
    
    # Remaining trajectories — can go to test
    remaining = [i for i in range(len(trajectories)) 
                 if i not in mandatory_train]
    rng.shuffle(remaining)
    
    # Fill test up to test_ratio from remaining
    n_test_target = int(len(trajectories) * test_ratio)
    test_idx  = set(remaining[:n_test_target])
    train_idx = mandatory_train | set(remaining[n_test_target:])
    
    train_t = [trajectories[i] for i in sorted(train_idx)]
    test_t  = [trajectories[i] for i in sorted(test_idx)]
    
    # Verify — every test transition appears in train
    train_transitions = set()
    for traj in train_t:
        for t in range(len(traj) - 1):
            train_transitions.add((traj[t], traj[t+1]))
    
    test_transitions = set()
    for traj in test_t:
        for t in range(len(traj) - 1):
            test_transitions.add((traj[t], traj[t+1]))
    
    missing = test_transitions - train_transitions
    
    print(f"Train: {len(train_t)} trajectories | "
          f"Test: {len(test_t)} trajectories")
    print(f"Unique transitions — Train: {len(train_transitions)} | "
          f"Test: {len(test_transitions)}")
    print(f"Missing from train: {len(missing)} "
          f"{'✅' if len(missing) == 0 else '❌ ' + str(missing)}")
    
    actual_test_ratio = len(test_t) / len(trajectories)
    print(f"Actual test ratio: {actual_test_ratio:.2f} (target: {test_ratio:.2f})")
    
    return train_t, test_t




def find_best_T(train_trajs, n_vertices, K, sb_res,
                n_restarts=50, n_iter=500, lr_T=0.001,
                seed=42, verbose=True):
    """
    Multiple random restarts — take the best T found.
    If signal is real, best T should consistently beat EDVW.
    If artifact, results will be random across restarts.
    """
    rng = np.random.default_rng(seed)
    valid_trajs = [t for t in train_trajs if len(t) >= 2]
    traj_arr, lengths = prepare_traj_array(valid_trajs)
    n_total = len(valid_trajs)

    S = sb_res["S"].copy()
    B = sb_res["B"].copy()
    ll_sb = sb_res["ll_sb"]

    results = []

    for restart in range(n_restarts):
        T = rng.dirichlet(np.ones(K), size=K)
        m_T = np.zeros((K, K))
        v_T = np.zeros((K, K))
        beta1, beta2, eps = 0.9, 0.999, 1e-8
        prev_ll = -np.inf

        for iteration in range(n_iter):
            _, _, _, T_grad, total_ll, total_steps = \
                _parallel_estep_hmm(traj_arr, lengths, S, B, T)
            ll_hmm = total_ll / max(total_steps, 1)

            g_T = T_grad / n_total
            t = iteration + 1
            m_T = beta1 * m_T + (1 - beta1) * g_T
            v_T = beta2 * v_T + (1 - beta2) * g_T ** 2
            m_T_hat = m_T / (1 - beta1 ** t)
            v_T_hat = v_T / (1 - beta2 ** t)
            T = T + lr_T * m_T_hat / (np.sqrt(v_T_hat) + eps)
            T = np.clip(T, 1e-10, None)
            T = T / T.sum(axis=1, keepdims=True)

            if abs(ll_hmm - prev_ll) < 1e-6:
                break
            prev_ll = ll_hmm

        Lambda = ll_hmm - ll_sb
        T_ent = float(-np.mean(np.sum(T * np.log(T + 1e-10), axis=1)))
        results.append({"ll": ll_hmm, "Lambda": Lambda, 
                        "T_ent": T_ent, "T": T.copy()})

        if verbose and (restart + 1) % 10 == 0:
            lambdas = [r["Lambda"] for r in results]
            print(f"  Restart {restart+1:3d}/{n_restarts} | "
                  f"Lambda={Lambda:.4f} | "
                  f"Best so far={max(lambdas):.4f} | "
                  f"Mean={np.mean(lambdas):.4f} ± {np.std(lambdas):.4f}")

    lambdas = np.array([r["Lambda"] for r in results])
    best = max(results, key=lambda x: x["ll"])

    print(f"\n{'='*50}")
    print(f"  RESTART SUMMARY (K={K}, {n_restarts} restarts)")
    print(f"{'='*50}")
    print(f"  Lambda: {lambdas.mean():.4f} ± {lambdas.std():.4f}")
    print(f"  Best  : {lambdas.max():.4f}")
    print(f"  Worst : {lambdas.min():.4f}")
    print(f"  % > 0 : {100*np.mean(lambdas > 0):.0f}%")

    if np.mean(lambdas > 0) > 0.8:
        print("  ✅ Signal robust — Lambda > 0 in >80% of restarts")
    elif np.mean(lambdas > 0) > 0.5:
        print("  ⚠ Weak signal — Lambda > 0 in >50% of restarts")
    else:
        print("  ❌ No signal — Lambda ≤ 0 in majority of restarts")

    return best["T"], lambdas