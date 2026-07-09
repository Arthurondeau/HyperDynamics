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
        trajectories = extract_strict_trajectories(event_df)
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



def baum_welch(
    train_trajs: List[List[int]],
    n_vertices: int,
    K: int,
    S: None,
    B: None,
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
    if S is None:
        S = rng.dirichlet(np.ones(K), size=n_vertices)      # (V, K)
    if B is None:
        B = rng.dirichlet(np.ones(n_vertices), size=K)       # (K, V)
    T = rng.dirichlet(np.ones(K), size=K)                # (K, K)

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
# ── Single inner fold evaluation (parallelizable unit) ──
def _evaluate_hp_inner_fold(
    inner_train, inner_valid, n_vertices, K,
    lr_S, lr_T, lam, n_iter_hmm, seed
):
    """Evaluates one (HP, inner_fold) combination."""
    try:
        hmm_res = baum_welch(
            inner_train, n_vertices, K,
            n_iter=n_iter_hmm,
            lr_S=lr_S, lr_T=lr_T, lam=lam,
            seed=seed, verbose=False)
        ll = log_likelihood_hmm(
            inner_valid, hmm_res["S"], hmm_res["B"], hmm_res["T"])
        return ll if ll > -1000 else None
    except Exception:
        return None


# ── Single outer fold (parallelizable unit) ──
def _evaluate_outer_fold(
    outer_idx, train_t, test_t, n_vertices, K,
    n_inner_folds, lr_S_grid, lr_T_grid, lam_grid,
    n_iter_hmm, n_iter_sb, seed, n_jobs_inner, verbose
):
    """Evaluates one outer fold — HP search + final evaluation."""
    valid_test = [t for t in test_t if len(t) >= 2]
    rng = np.random.default_rng(seed + outer_idx * 1000)

    # ── Inner split ──
    inner_indices = np.arange(len(train_t))
    rng.shuffle(inner_indices)
    inner_folds = np.array_split(inner_indices, n_inner_folds)

    # ── Build all (HP, fold) jobs ──
    hp_grid = list(itertools.product(lr_S_grid, lr_T_grid, lam_grid))

    def eval_hp(lr_S, lr_T, lam):
        """Evaluate one HP combo across all inner folds."""
        lls = []
        for inner_idx in range(n_inner_folds):
            inner_test_idx  = inner_folds[inner_idx]
            inner_train_idx = np.concatenate([
                inner_folds[i] for i in range(n_inner_folds)
                if i != inner_idx])
            inner_train = [train_t[i] for i in inner_train_idx]
            inner_valid = [train_t[i] for i in inner_test_idx]
            inner_valid = [t for t in inner_valid if len(t) >= 2]

            ll = _evaluate_hp_inner_fold(
                inner_train, inner_valid, n_vertices, K,
                lr_S, lr_T, lam, n_iter_hmm,
                seed=seed + outer_idx * 1000 + inner_idx)
            if ll is None:
                return -np.inf
            lls.append(ll)
        return float(np.mean(lls))

    # ── Parallel HP search ──
    hp_scores = Parallel(n_jobs=n_jobs_inner, backend="loky")(
        delayed(eval_hp)(lr_S, lr_T, lam)
        for lr_S, lr_T, lam in hp_grid
    )

    best_idx = int(np.argmax(hp_scores))
    best_lr_S, best_lr_T, best_lam = hp_grid[best_idx]
    best_inner_ll = hp_scores[best_idx]

    if verbose:
        print(f"  [Outer {outer_idx+1}] Best HP: "
              f"lr_S={best_lr_S}, lr_T={best_lr_T}, lam={best_lam} "
              f"→ inner_ll={best_inner_ll:.4f}")

    if best_inner_ll == -np.inf:
        return None

    # ── Final evaluation with best HP ──
    sb_res = train_null_sb_model(
        train_t, n_vertices, K,
        n_iter=n_iter_sb, seed=seed, verbose=False)

    hmm_res = baum_welch(
        train_t, n_vertices, K,
        n_iter=n_iter_hmm,
        lr_S=best_lr_S, lr_T=best_lr_T, lam=best_lam,
        seed=seed, verbose=False)

    test_ll_hmm = log_likelihood_hmm(
        valid_test, hmm_res["S"], hmm_res["B"], hmm_res["T"])
    test_ll_sb, _ = log_likelihood_null(
        valid_test, sb_res["P_null_sb"], quiet=True)
    Lambda = test_ll_hmm - test_ll_sb

    if test_ll_hmm < -1000:
        if verbose:
            print(f"  [Outer {outer_idx+1}] SKIPPED — catastrophe")
        return None

    if verbose:
        print(f"  [Outer {outer_idx+1}] "
              f"LL_HMM={test_ll_hmm:.4f} | "
              f"LL_SB={test_ll_sb:.4f} | Λ={Lambda:.4f}")

    return {
        "test_ll_hmm": test_ll_hmm,
        "test_ll_sb":  test_ll_sb,
        "Lambda":      Lambda,
        "best_lr_S":   best_lr_S,
        "best_lr_T":   best_lr_T,
        "best_lam":    best_lam,
    }


def nested_kfold_parallel(
    trajectories, n_vertices, K,
    n_outer_folds=5,
    n_inner_folds=3,
    lr_S_grid=[0.0001, 0.001, 0.01],
    lr_T_grid=[0.0001, 0.001, 0.01],
    lam_grid=[0.001, 0.01, 0.1],
    n_iter_hmm=200, n_iter_sb=100,
    n_jobs_outer=-1,   # -1 = all CPUs for outer folds
    n_jobs_inner=1,    # 1 = sequential for inner (outer already parallel)
    seed=42, verbose=True,
):
    """
    Parallelized nested cross-validation.
    
    Strategy:
    - Outer folds run in parallel (n_jobs_outer)
    - Inner HP grid runs in parallel within each outer fold (n_jobs_inner)
    - Set n_jobs_outer=-1 and n_jobs_inner=1 for best efficiency
      (avoids nested parallelism overhead)
    """
    rng = np.random.default_rng(seed)
    indices = np.arange(len(trajectories))
    rng.shuffle(indices)
    outer_folds = np.array_split(indices, n_outer_folds)

    # Build train/test splits upfront
    splits = []
    for outer_idx in range(n_outer_folds):
        test_idx  = outer_folds[outer_idx]
        train_idx = np.concatenate([outer_folds[i] for i in range(n_outer_folds)
                                    if i != outer_idx])
        train_t = [trajectories[i] for i in train_idx]
        test_t  = [trajectories[i] for i in test_idx]
        splits.append((train_t, test_t))

    n_hp = len(lr_S_grid) * len(lr_T_grid) * len(lam_grid)
    n_total = n_outer_folds * n_hp * n_inner_folds
    print(f"{'='*60}")
    print(f"  Nested CV: K={K}")
    print(f"  Outer folds:  {n_outer_folds}")
    print(f"  Inner folds:  {n_inner_folds}")
    print(f"  HP combos:    {n_hp}  ({len(lr_S_grid)}×{len(lr_T_grid)}×{len(lam_grid)})")
    print(f"  Total trains: {n_total}")
    print(f"  Parallel jobs (outer): {n_jobs_outer}")
    print(f"{'='*60}")

    # ── Parallel outer folds ──
    results = Parallel(n_jobs=n_jobs_outer, backend="loky", verbose=10)(
        delayed(_evaluate_outer_fold)(
            outer_idx,
            splits[outer_idx][0],
            splits[outer_idx][1],
            n_vertices, K,
            n_inner_folds,
            lr_S_grid, lr_T_grid, lam_grid,
            n_iter_hmm, n_iter_sb,
            seed, n_jobs_inner, verbose
        )
        for outer_idx in range(n_outer_folds)
    )

    # Filter failed folds
    outer_metrics = [r for r in results if r is not None]
    n_valid = len(outer_metrics)

    if n_valid == 0:
        print("All outer folds failed.")
        return None

    mean_Lambda = float(np.mean([m["Lambda"] for m in outer_metrics]))
    std_Lambda  = float(np.std([m["Lambda"]  for m in outer_metrics]))
    mean_ll_hmm = float(np.mean([m["test_ll_hmm"] for m in outer_metrics]))
    mean_ll_sb  = float(np.mean([m["test_ll_sb"]  for m in outer_metrics]))

    print(f"\n{'='*60}")
    print(f"  NESTED CV RESULTS (K={K}, {n_valid}/{n_outer_folds} valid folds)")
    print(f"{'='*60}")
    print(f"  TEST LL_HMM  = {mean_ll_hmm:.4f}")
    print(f"  TEST LL_EDVW = {mean_ll_sb:.4f}")
    print(f"  TEST Λ       = {mean_Lambda:.4f} ± {std_Lambda:.4f}")
    print(f"  HP selected per fold:")
    for i, m in enumerate(outer_metrics):
        print(f"    Fold {i+1}: lr_S={m['best_lr_S']}, "
              f"lr_T={m['best_lr_T']}, lam={m['best_lam']}")

    return {
        "mean_Lambda":   mean_Lambda,
        "std_Lambda":    std_Lambda,
        "mean_ll_hmm":   mean_ll_hmm,
        "mean_ll_sb":    mean_ll_sb,
        "fold_metrics":  outer_metrics,
        "n_valid_folds": n_valid,
        "K": K,
    }

def kfold_select_K(
    trajectories, n_vertices, K_range,
    n_folds=5, n_iter_hmm=200, n_iter_sb=100,
    lr_S=0.001, lr_T=0.001, lam=0.01,
    seed=42, verbose=True,
):
    rng = np.random.default_rng(seed)
    indices = np.arange(len(trajectories))
    rng.shuffle(indices)
    folds = np.array_split(indices, n_folds)

    results = {}
    for K in K_range:
        if verbose:
            print(f"\n{'='*55}\n  K={K}  ({n_folds} folds)\n{'='*55}")

        fold_metrics = []
        for fold_idx in range(n_folds):
            test_idx  = folds[fold_idx]
            train_idx = np.concatenate([folds[i] for i in range(n_folds)
                                        if i != fold_idx])
            train_t = [trajectories[i] for i in train_idx]
            test_t  = [trajectories[i] for i in test_idx]
            valid_test = [t for t in test_t if len(t) >= 2]

            # ── SB null: closed-form EM ──
            if verbose:
                print(f"  [Fold {fold_idx+1}] SB null (closed-form EM)...")
            sb_res = train_null_sb_model(
                train_trajs=train_t, n_vertices=n_vertices, K=K,
                n_iter=n_iter_sb, seed=seed + fold_idx, verbose=False)

            # ── HMM: B closed-form, S and T gradient ──
            if verbose:
                print(f"  [Fold {fold_idx+1}] HMM (mixed EM)...")
            hmm_res = baum_welch(
                train_trajs=train_t, n_vertices=n_vertices, K=K,
                S=sb_res["S"], B=sb_res["B"],
                n_iter=n_iter_hmm, lr_S=lr_S, lr_T=lr_T, lam=lam,
                seed=seed + fold_idx, verbose=False)

            plot_training_diagnostics(
                hmm_hist=hmm_res["history"],
                sb_hist=sb_res["history"],
                K=K,
                title=f"K={K}, lr_S={lr_S}, lr_T={lr_T}, lam={lam}",
                save_path="/home/rondeaua/PhD_AR/STAGE_1/HyperDynamics/experiments/HMM/Emp/"
            )

            # ── Test likelihoods ──
            test_ll_hmm = log_likelihood_hmm(
                valid_test, hmm_res["S"], hmm_res["B"], hmm_res["T"])
            test_ll_sb, _ = log_likelihood_null(
                valid_test, sb_res["P_null_sb"], quiet=True)
            Lambda = test_ll_hmm - test_ll_sb

            # Guard: discard fold if HMM hit numerical catastrophe
            if test_ll_hmm < -1000:
                if verbose:
                    print(f"  Fold {fold_idx+1}/{n_folds} | ⚠ SKIPPED — numerical catastrophe "
                        f"(test_ll_hmm={test_ll_hmm:.1f})")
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

        # After fold loop, before aggregating:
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
                "n_valid_folds":     0,
                "K": K,
            }
            continue

        # Report how many folds were valid
        n_valid = len(fold_metrics)
        if verbose and n_valid < n_folds:
            print(f"  ⚠ K={K}: {n_folds - n_valid} fold(s) discarded — "
                f"results based on {n_valid}/{n_folds} folds")

        results[K] = {
            "mean_test_ll_hmm":  float(np.mean([m["test_ll_hmm"]  for m in fold_metrics])),
            "std_test_ll_hmm":   float(np.std([m["test_ll_hmm"]   for m in fold_metrics])),
            "mean_test_Lambda":  float(np.mean([m["test_Lambda"]   for m in fold_metrics])),
            "std_test_Lambda":   float(np.std([m["test_Lambda"]    for m in fold_metrics])),
            "mean_train_Lambda": float(np.mean([m["train_Lambda"]  for m in fold_metrics])),
            "std_train_Lambda":  float(np.std([m["train_Lambda"]   for m in fold_metrics])),
            "n_valid_folds":     n_valid,
            "K": K,
        }

    # K* by argmax test_ll_hmm (natural complexity penalty)
    best_K = max(results, key=lambda k: results[k]["mean_test_ll_hmm"])
    if verbose:
        print(f"\n{'='*55}")
        for K in K_range:
            print(f"K={K:3d} | test_ll={results[K]['mean_test_ll_hmm']:.4f} | "
                  f"Λ={results[K]['mean_test_Lambda']:.4f} ± "
                  f"{results[K]['std_test_Lambda']:.4f}")
        print(f"K* = {best_K}")

    return {"cv_results": results, "best_K": best_K, "n_folds": n_folds}


# ═══════════════════════════════════════════════════════════════
# 6. PERMUTATION TEST
# ═══════════════════════════════════════════════════════════════
def permutation_test(
    trajectories, n_vertices, K,
    n_permutations=200,
    n_iter_sb=200, n_iter_hmm=500,
    lr_T=0.001,
    test_ratio=0.2,
    seed=42, verbose=True,
):
    rng = np.random.default_rng(seed)
    n = len(trajectories)
    idx = rng.permutation(n)
    train_t = [trajectories[i] for i in idx[:int(0.8*n)]]
    test_t  = [trajectories[i] for i in idx[int(0.8*n):]]
    valid_test = [t for t in test_t if len(t) >= 2]

    # Real Lambda
    if verbose: print("Computing real Lambda (warm-start)...")
    Lambda_real = compute_lambda_warmstart(
        train_t, valid_test, n_vertices, K,
        n_iter_sb, n_iter_hmm, lr_T, seed)
    if verbose: print(f"Lambda_real = {Lambda_real:.4f}")

    # Null distribution — same warm-start protocol on shuffled data
    Lambda_null = []
    for perm_idx in range(n_permutations):
        shuffled = []
        for traj in trajectories:
            perm = rng.permutation(len(traj)).tolist()
            shuffled.append([traj[i] for i in perm])

        train_s = [shuffled[i] for i in idx[:int(0.8*n)]]
        test_s  = [shuffled[i] for i in idx[int(0.8*n):]]
        valid_s = [t for t in test_s if len(t) >= 2]

        lam = compute_lambda_warmstart(
            train_s, valid_s, n_vertices, K,
            n_iter_sb, n_iter_hmm, lr_T, seed + perm_idx)
        Lambda_null.append(lam)

        if verbose and (perm_idx + 1) % 10 == 0:
            print(f"  Permutation {perm_idx+1}/{n_permutations} | "
                  f"Lambda_perm={lam:.4f}")

    Lambda_null = np.array(Lambda_null)
    p_value = float(np.mean(Lambda_null >= Lambda_real))

    # Plot
    plt.figure(figsize=(8, 5))
    plt.hist(Lambda_null, bins=20, color='tab:gray', alpha=0.7,
             label=f'Null (permuted) μ={Lambda_null.mean():.3f}')
    plt.axvline(Lambda_real, color='tab:red', linewidth=2,
                label=f'Real Λ={Lambda_real:.4f}')
    plt.axvline(np.percentile(Lambda_null, 95), color='tab:orange',
                linestyle='--', label='95th pct')
    plt.xlabel('Λ = LL_HMM - LL_EDVW')
    plt.title(f'Permutation Test (warm-start) | K={K} | p={p_value:.3f}')
    plt.legend()
    plt.tight_layout()
    plt.show()

    print(f"\n{'='*50}")
    print(f"K*             : {K}")
    print(f"Lambda_real    : {Lambda_real:.4f}")
    print(f"Null mean      : {Lambda_null.mean():.4f} ± {Lambda_null.std():.4f}")
    print(f"Null 95th pct  : {np.percentile(Lambda_null, 95):.4f}")
    print(f"p-value        : {p_value:.4f}")
    print(f"Significant    : {'YES ✅' if p_value < 0.05 else 'NO ❌'}")

    return {"Lambda_real": Lambda_real,
            "Lambda_null": Lambda_null,
            "p_value": p_value}

# ═══════════════════════════════════════════════════════════════
# 7. FULL PIPELINE
# ═══════════════════════════════════════════════════════════════

def run_full_pipeline(
    trajectories, n_vertices,
    K_range,
    n_folds,
    n_iter_hmm, n_iter_sb,
    lr_S, lr_T, lam,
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
        lr_S=lr_S, lr_T=lr_T, lam=lam,
        seed=seed, verbose=verbose)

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
    perm_res = permutation_test(
        trajectories=trajectories, n_vertices=n_vertices,
        K=best_K, n_permutations=n_permutations,
        n_iter_hmm=n_iter_hmm, n_iter_sb=n_iter_sb,
        lr_S=lr_S, lr_T=lr_T, lam=lam,
        seed=seed, verbose=verbose)

    return {"cv": cv_res, "best_K": best_K, "permutation": perm_res}



def plot_training_diagnostics(hmm_hist, sb_hist, K, title="Training Diagnostics", save_path=None):
    """
    Plots training diagnostics for HMM and SB null model.
    
    hmm_hist: history dict from baum_welch()
    sb_hist:  history dict from train_null_sb_model()
    """
    iters_hmm = range(1, len(hmm_hist["train_ll_hmm"]) + 1)
    iters_sb  = range(1, len(sb_hist["ll"]) + 1)
    uniform_T_entropy = np.log(K)
    uniform_S_entropy = np.log(K)

    fig, axes = plt.subplots(3, 3, figsize=(18, 15))
    fig.suptitle(title, fontsize=14)

    # ── Row 1: Likelihoods and Lambda ──

    # LL curves
    axes[0, 0].plot(iters_hmm, hmm_hist["train_ll_hmm"], 
                    label="LL_HMM", color="tab:blue", linewidth=2)
    axes[0, 0].plot(iters_hmm, hmm_hist["train_ll_sb"],  
                    label="LL_SB (EDVW null)", color="tab:orange", linewidth=2)
    axes[0, 0].set_title("HMM: Log-Likelihoods")
    axes[0, 0].set_xlabel("Iteration")
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)

    # Lambda
    axes[0, 1].plot(iters_hmm, hmm_hist["Lambda_train"], 
                    color="tab:green", linewidth=2)
    axes[0, 1].axhline(0, color="red", linestyle="--", linewidth=1.5)
    axes[0, 1].set_title("HMM: Λ = LL_HMM - LL_EDVW")
    axes[0, 1].set_xlabel("Iteration")
    axes[0, 1].grid(True, alpha=0.3)
    axes[0, 1].fill_between(iters_hmm, 0,
                             [max(l, 0) for l in hmm_hist["Lambda_train"]],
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

    # ── Row 2: Gradient norms and matrix entropies ──

    # T gradient norm
    axes[1, 0].plot(iters_hmm, hmm_hist["T_grad_norm"], 
                    color="tab:red", linewidth=2)
    axes[1, 0].set_title("HMM: |∇T| Frobenius norm")
    axes[1, 0].set_xlabel("Iteration")
    axes[1, 0].set_yscale("log")
    axes[1, 0].grid(True, alpha=0.3)

    # S gradient norm
    axes[1, 1].plot(iters_hmm, hmm_hist["S_grad_norm"], 
                    color="tab:purple", linewidth=2)
    axes[1, 1].set_title("HMM: |∇S| Frobenius norm")
    axes[1, 1].set_xlabel("Iteration")
    axes[1, 1].set_yscale("log")
    axes[1, 1].grid(True, alpha=0.3)

    # S and B entropy
    axes[1, 2].plot(iters_hmm, hmm_hist["S_entropy"], 
                    label="S entropy (switch)", color="tab:cyan", linewidth=2)
    axes[1, 2].plot(iters_hmm, hmm_hist["B_entropy"], 
                    label="B entropy (emission)", color="tab:olive", linewidth=2)
    axes[1, 2].axhline(uniform_S_entropy, color="gray", linestyle="--",
                        label=f"uniform S = {uniform_S_entropy:.2f}")
    axes[1, 2].set_title("HMM: S and B entropy")
    axes[1, 2].set_xlabel("Iteration")
    axes[1, 2].legend(fontsize=8)
    axes[1, 2].grid(True, alpha=0.3)

    # ── Row 3: SB null diagnostics ──

    # SB LL
    axes[2, 0].plot(iters_sb, sb_hist["ll"],
                    label="LL_SB", color="tab:orange", linewidth=2)
    axes[2, 0].set_title("SB Null: Log-Likelihood (closed-form EM)")
    axes[2, 0].set_xlabel("Iteration")
    axes[2, 0].legend()
    axes[2, 0].grid(True, alpha=0.3)

    # SB convergence — show monotone increase
    if len(sb_hist["ll"]) > 1:
        deltas = np.diff(sb_hist["ll"])
        axes[2, 1].plot(range(1, len(deltas)+1), deltas, 
                        color="tab:green", linewidth=2)
        axes[2, 1].axhline(0, color="gray", linestyle="--")
        axes[2, 1].set_title("SB Null: ΔLL per iteration (monotone ≥ 0)")
        axes[2, 1].set_xlabel("Iteration")
        axes[2, 1].set_yscale("symlog", linthresh=1e-6)
        axes[2, 1].grid(True, alpha=0.3)
    else:
        axes[2, 1].text(0.5, 0.5, "Converged in 1 iteration",
                        ha="center", va="center", transform=axes[2, 1].transAxes)
        axes[2, 1].set_title("SB Null: Convergence")

    # Final LL comparison
    hmm_final = hmm_hist["train_ll_hmm"][-1]
    sb_final  = sb_hist["ll"][-1]
    Lambda_final = hmm_final - sb_final

    axes[2, 2].axhline(hmm_final, color="tab:blue", linestyle="--", linewidth=2,
                        label=f"HMM  = {hmm_final:.4f}")
    axes[2, 2].axhline(sb_final,  color="tab:orange", linestyle="--", linewidth=2,
                        label=f"EDVW = {sb_final:.4f}")
    axes[2, 2].set_title(
        f"Final LL Comparison\nΛ = {Lambda_final:.4f} "
        f"({'HMM wins ✅' if Lambda_final > 0 else 'EDVW wins ❌'})")
    axes[2, 2].set_xlabel("Iteration")
    axes[2, 2].legend()
    axes[2, 2].grid(True, alpha=0.3)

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



