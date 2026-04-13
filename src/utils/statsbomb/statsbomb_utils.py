"""
Hyperedge HMM Pipeline — Two Null Models
==========================================
Null I  : π-marginalization  (memory test)
Null II : SB clique projection (higher-order structure test)
 
Pipeline:
    1. K-fold CV to select K*
    2. Refit on full training data at K*
    3. Evaluate on held-out test set
    4. Plots: train/test LL of HMM vs each null across EM iterations
 
Usage:
    python hmm_pipeline.py --null sb        # Null II (clique projection)
    python hmm_pipeline.py --null pi        # Null I  (π-marginalization)
    python hmm_pipeline.py --null both      # Both nulls side by side
"""
 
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
# 1. STRUCTURAL MATRICES FROM H
# ═══════════════════════════════════════════════════════════════════════════════
 
def compute_S_B(H: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """
    S_{v,e} = H_{v,e} / Σ_{e'} H_{v,e'}   — switch matrix  (|V| x K)
    B_{e,v} = H_{v,e} / Σ_{v'} H_{v',e}   — emission matrix (K x |V|)
    """
    S = H / (H.sum(axis=1, keepdims=True))
    B = (H / (H.sum(axis=0, keepdims=True))).T
    return S, B
 
 
# ═══════════════════════════════════════════════════════════════════════════════
# 2. NULL MODELS
# ═══════════════════════════════════════════════════════════════════════════════
 
def compute_null_SB(S: np.ndarray, B: np.ndarray) -> np.ndarray:
    """
    Null II: P_null^{SB} = S @ B   (|V| x |V|)
    Weighted clique random walk — zero free parameters.
    Row-stochastic by construction (no eps added).
    """
    return S @ B

 
def compute_null_empirical(
    trajectories: List[List[int]],
    n_vertices: int,
    eps: float = 1e-10,
) -> np.ndarray:
    """
    Null I: Empirical first-order Markov chain on vertices.
 
    P_null[v, w] = #(v → w) / #(v → .)
 
    Estimated directly from the training trajectories by counting
    consecutive node-to-node transitions. Zero free parameters beyond
    the data itself — makes no reference to hyperedges.
 
    Any Λ > 0 proves the HMM explains structure BEYOND what the raw
    observed Markov chain already captures.
    """
    C = np.zeros((n_vertices, n_vertices))
    for traj in trajectories:
        for t in range(len(traj) - 1):
            C[traj[t], traj[t + 1]] += 1.0
    row_sums = C.sum(axis=1, keepdims=True)
    # Only add eps to rows with zero counts to avoid division by zero
    row_sums = np.where(row_sums > 0, row_sums, eps)
    return C / row_sums
 
 
# ═══════════════════════════════════════════════════════════════════════════════
# 3. FORWARD / BACKWARD
# ═══════════════════════════════════════════════════════════════════════════════
 
def forward(traj, S, B, T, eps=0):
    T_len = len(traj)
    K = S.shape[1]
    alpha = np.zeros((T_len, K))
    log_scales = np.zeros(T_len)
 
    alpha[0] = S[traj[0]]
    scale = alpha[0].sum() + eps
    alpha[0] /= scale
    log_scales[0] = np.log(scale)
 
    for t in range(T_len - 1):
        v_curr, v_next = traj[t], traj[t + 1]
        local_mask = S[v_curr] # Mask to which edge the current node belongs
        phi_unnorm = T * local_mask[np.newaxis, :]
        phi = phi_unnorm / (phi_unnorm.sum(axis=1, keepdims=True) + eps) # Memory Kernel
        alpha_new = B[:, v_next] * (alpha[t] @ phi)
        scale = alpha_new.sum() + eps
        alpha[t + 1] = alpha_new / scale
        log_scales[t + 1] = np.log(scale)
 
    return alpha, log_scales
 
 
def backward(traj, S, B, T, eps=0):
    T_len = len(traj)
    K = S.shape[1]
    beta = np.zeros((T_len, K))
    beta[-1] = 1.0
 
    for t in range(T_len - 2, -1, -1):
        v_curr, v_next = traj[t], traj[t + 1]
        local_mask = S[v_curr]
        phi_unnorm = T * local_mask[np.newaxis, :]
        phi = phi_unnorm / (phi_unnorm.sum(axis=1, keepdims=True) + eps)
        beta[t] = phi @ (B[:, v_next] * beta[t + 1])
        scale = beta[t].sum() + eps
        beta[t] /= scale
 
    return beta
 
 
def compute_posteriors(alpha, beta, traj, S, B, T, eps=0):
    T_len = len(traj)
    K = S.shape[1]
 
    gamma = alpha * beta
    gamma /= gamma.sum(axis=1, keepdims=True) + eps
 
    xi = np.zeros((T_len - 1, K, K))
    for t in range(T_len - 1):
        v_curr, v_next = traj[t], traj[t + 1]
        local_mask = S[v_curr]
        phi_unnorm = T * local_mask[np.newaxis, :]
        phi = phi_unnorm / (phi_unnorm.sum(axis=1, keepdims=True) + eps)
        xi[t] = (alpha[t, :, np.newaxis] * phi
                 * (B[:, v_next] * beta[t + 1])[np.newaxis, :])
        xi[t] /= xi[t].sum() + eps
 
    return gamma, xi
 
 
# ═══════════════════════════════════════════════════════════════════════════════
# 4. LOG-LIKELIHOODS
# ═══════════════════════════════════════════════════════════════════════════════
 
def log_likelihood_hmm(trajectories, S, B, T):
    total_ll, total_steps = 0.0, 0
    for traj in trajectories:
        if len(traj) < 2:
            continue
        _, log_scales = forward(traj, S, B, T)
        total_ll += log_scales.sum()
        total_steps += len(traj) - 1
    return total_ll / max(total_steps, 1)
 
 
def log_likelihood_null(trajectories, P_null, eps=1e-10):
    total_ll, total_steps = 0.0, 0
    for traj in trajectories:
        for t in range(len(traj) - 1):
            total_ll += np.log(P_null[traj[t], traj[t + 1]] + eps)
            total_steps += 1
    return total_ll / max(total_steps, 1)
 
 
# ═══════════════════════════════════════════════════════════════════════════════
# 5. ENTROPY REGULARIZATION
# ═══════════════════════════════════════════════════════════════════════════════
def h_entropy(H, eps=0):
    S = H / (H.sum(axis=1, keepdims=True) + eps)
    return float(-np.sum(S * np.log(S + eps), axis=1).mean())
 
 
# ═══════════════════════════════════════════════════════════════════════════════
# 6. M-STEPS
# ═══════════════════════════════════════════════════════════════════════════════
 
def m_step_T(all_xi, eps=0):
    xi_sums = [xi.sum(axis=0) for xi in all_xi if xi is not None]
    T_new = np.add.reduce(xi_sums)
    T_new /= T_new.sum(axis=1, keepdims=True) + eps
    return T_new
 
 
def m_step_H_gradient(H, trajectories, all_gamma, all_xi, T, lr=0.01, eps=0):
    V, K = H.shape
    grad = np.zeros_like(H)
    col_sums = H.sum(axis=0, keepdims=True) + eps
    row_sums = H.sum(axis=1, keepdims=True) + eps
    

    for traj_idx, traj in enumerate(trajectories):
        if len(traj) < 2:
            continue
        gamma = all_gamma[traj_idx]
        xi = all_xi[traj_idx]
       # ── Init gradient: γ_1(e) contributes through S[v_0, e] ──
        v0 = traj[0]
        rs_v0 = row_sums[v0]
        if rs_v0 > 0:
            for e in range(K):
                if H[v0, e] > 0:
                    grad[v0, e] += gamma[0, e] *(1/ H[v0, e] - 1.0 / rs_v0)
            
        for t in range(len(traj) - 1):
            v_curr, v_next = traj[t], traj[t + 1]
            for e in range(K):
                b_ev = H[v_next, e] / col_sums[0, e]
                grad[v_next, e] += gamma[t + 1, e] * (
                    1.0 / col_sums[0, e] - b_ev / col_sums[0, e])
 
            xi_sum_e = xi[t].sum(axis=1)
            for e_prime in range(K):
                grad[v_curr, e_prime] += xi_sum_e[e_prime] * (
                    1.0 / row_sums[v_curr, 0]
                    - H[v_curr, e_prime] / (row_sums[v_curr, 0] ** 2))
 
    H_new = H + lr * (grad/len(trajectories)) 
    H_new = np.clip(H_new, eps, None)
    H_new /= H_new.sum(axis=0, keepdims=True) + eps
    H_new *= V
    return H_new
 
 
# ═══════════════════════════════════════════════════════════════════════════════
# 7. BAUM-WELCH EM  (tracks per-iteration train AND test LL for both nulls)
# ═══════════════════════════════════════════════════════════════════════════════
 
def baum_welch(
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
    """
    Baum-Welch EM. Learns θ = {T, H}.
 
    If test_trajs is provided, evaluates on test at every iteration
    and records histories for plotting.
 
    Two null models tracked:
        - Null SB: P_null = S @ B (clique projection, changes with H each iter)
        - Null Emp: empirical v→w transition counts (fixed, computed once from train)
    """

    ### Initialisation Matrices to learn
    rng = np.random.default_rng(seed)
    H = rng.dirichlet(np.ones(K), size=n_vertices) * n_vertices
    T_mat = rng.dirichlet(np.ones(K), size=K)
 
    # Empirical null: computed ONCE from training trajectories (constant)
    P_null_emp = compute_null_empirical(train_trajs, n_vertices) ## OK 
 
    # Histories
    hist = {
        "train_ll_hmm": [], "train_ll_null_sb": [], "train_ll_null_emp": [],
        "test_ll_hmm": [],  "test_ll_null_sb": [],  "test_ll_null_emp": [],
    }
    prev_ll = -np.inf
 
    # Pre-compute empirical null LL (constant across iterations)
    valid_trajs_all = [t for t in train_trajs if len(t) >= 2]
    ll_emp_train = log_likelihood_null(valid_trajs_all, P_null_emp)
    if test_trajs is not None:
        valid_test_all = [t for t in test_trajs if len(t) >= 2]
        ll_emp_test = log_likelihood_null(valid_test_all, P_null_emp)
 
    for iteration in range(n_iter):
        S, B = compute_S_B(H)
 
        # E-step
        all_gamma, all_xi = [], []
        for traj in train_trajs:
            if len(traj) < 2:
                all_gamma.append(None); all_xi.append(None); continue
            alpha, _ = forward(traj, S, B, T_mat)
            beta = backward(traj, S, B, T_mat)
            gamma, xi = compute_posteriors(alpha, beta, traj, S, B, T_mat)
            all_gamma.append(gamma); all_xi.append(xi)
 
        valid_xi = [x for x in all_xi if x is not None]
        valid_gamma = [g for g in all_gamma if g is not None]
        valid_trajs = [t for t in train_trajs if len(t) >= 2]
 
        # M-step
        T_mat = m_step_T(valid_xi)
        H = m_step_H_gradient(H, valid_trajs, valid_gamma, valid_xi, T_mat, lr=lr_H)
        S, B = compute_S_B(H)
 
        # ── Evaluate: train ──
        ll_hmm_train = log_likelihood_hmm(valid_trajs, S, B, T_mat)
        P_null_sb = compute_null_SB(S, B)
        ll_sb_train = log_likelihood_null(valid_trajs, P_null_sb)
 
        hist["train_ll_hmm"].append(ll_hmm_train)
        hist["train_ll_null_sb"].append(ll_sb_train)
        hist["train_ll_null_emp"].append(ll_emp_train)
 
        # ── Evaluate: test ──
        if test_trajs is not None:
            ll_hmm_test = log_likelihood_hmm(valid_test_all, S, B, T_mat)
            ll_sb_test = log_likelihood_null(valid_test_all, P_null_sb)
            hist["test_ll_hmm"].append(ll_hmm_test)
            hist["test_ll_null_sb"].append(ll_sb_test)
            hist["test_ll_null_emp"].append(ll_emp_test)
 
        ent = h_entropy(H)
        print('entropy',ent)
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
 
    return {
        "T": T_mat, "H": H, "S": S, "B": B,
        "P_null_sb": P_null_sb, "P_null_emp": P_null_emp,
        "ll_hmm": ll_hmm_train,
        "ll_null_sb": ll_sb_train, "ll_null_emp": ll_emp_train,
        "Lambda_sb": ll_hmm_train - ll_sb_train,
        "Lambda_emp": ll_hmm_train - ll_emp_train,
        "entropy_H": h_entropy(H),
        "history": hist,
    }
 
 
# ═══════════════════════════════════════════════════════════════════════════════
# 8. K-FOLD CROSS-VALIDATION
# ═══════════════════════════════════════════════════════════════════════════════
 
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
    rng = np.random.default_rng(seed)
    indices = np.arange(len(trajectories))
    rng.shuffle(indices)
    folds = np.array_split(indices, n_folds)
 
    results = {}
    for K in K_range:
        if verbose:
            print(f"\n{'='*55}")
            print(f"  K-fold CV: K = {K}  ({n_folds} folds)")
            print(f"{'='*55}")
 
        fold_metrics = []
        for fold_idx in range(n_folds):
            test_idx = folds[fold_idx]
            train_idx = np.concatenate([folds[i] for i in range(n_folds) if i != fold_idx])
            train_t = [trajectories[i] for i in train_idx]
            test_t = [trajectories[i] for i in test_idx]
 
            res = baum_welch(train_t, n_vertices, K,
                             test_trajs=test_t, n_iter=n_iter,
                             lr_H=lr_H, lam=lam,
                             seed=seed + fold_idx, verbose=False)
 
            valid_test = [t for t in test_t if len(t) >= 2]
            ll_h = log_likelihood_hmm(valid_test, res["S"], res["B"], res["T"])
            ll_sb = log_likelihood_null(valid_test, res["P_null_sb"])
            ll_emp = log_likelihood_null(valid_test, res["P_null_emp"])
 
            fold_metrics.append({
                "ll_hmm": ll_h, "ll_null_sb": ll_sb, "ll_null_emp": ll_emp,
                "Lambda_sb": ll_h - ll_sb, "Lambda_emp": ll_h - ll_emp,
            })
 
            if verbose:
                print(f"  Fold {fold_idx+1}/{n_folds} | "
                      f"LL_HMM={ll_h:.4f}  Λ_SB={ll_h-ll_sb:.4f}  Λ_emp={ll_h-ll_emp:.4f}")
 
        results[K] = {
            "mean_ll_hmm":      float(np.mean([m["ll_hmm"] for m in fold_metrics])),
            "std_ll_hmm":       float(np.std([m["ll_hmm"] for m in fold_metrics])),
            "mean_Lambda_sb":   float(np.mean([m["Lambda_sb"] for m in fold_metrics])),
            "std_Lambda_sb":    float(np.std([m["Lambda_sb"] for m in fold_metrics])),
            "mean_Lambda_emp":  float(np.mean([m["Lambda_emp"] for m in fold_metrics])),
            "std_Lambda_emp":   float(np.std([m["Lambda_emp"] for m in fold_metrics])),
            "K": K,
        }
 
    best_K = max(results, key=lambda k: results[k]["mean_ll_hmm"])
    return {"cv_results": results, "best_K": best_K, "n_folds": n_folds}
 
 
# ═══════════════════════════════════════════════════════════════════════════════
# 9. FULL PIPELINE
# ═══════════════════════════════════════════════════════════════════════════════
 
def run_full_pipeline(
    trajectories: List[List[int]],
    n_vertices: int,
    null_mode: str = "both",
    K_range: List[int] = None,
    n_folds: int = 5,
    test_ratio: float = 0.2,
    n_iter: int = 50,
    lr_H: float = 0.05,
    lam: float = 0.1,
    seed: int = 42,
    verbose: bool = True,
    save_path: str = None,
) -> Dict:
    """
    Full pipeline:
        1. K-fold CV → select K*
        2. Train/test split
        3. Refit at K* on training data
        4. Evaluate on test
        5. Plot train/test performance of HMM vs null(s) across EM iterations
 
    Args:
        null_mode: "sb" (Null II: clique), "emp" (Null I: empirical Markov), or "both"
    """

    ### SAFETY CHECKS UP ###
    unique_nodes = set(node for traj in trajectories for node in traj)

    print(f"[INFO] Data Check: Expected {n_vertices} vertices. Found {len(unique_nodes)} unique entities in trajectories.")

    # 1. Count Check: You cannot have more unique entities than your matrix size
    if len(unique_nodes) > n_vertices:
        raise ValueError(f"CRITICAL: Found {len(unique_nodes)} unique nodes in data, but n_vertices is {n_vertices}. Your node map is leaking.")

    # 2. Bounds Check: The highest integer ID must be strictly less than n_vertices
    if unique_nodes and max(unique_nodes) >= n_vertices:
        raise IndexError(f"CRITICAL: Max node index is {max(unique_nodes)}, which is out of bounds for a {n_vertices}x{n_vertices} matrix. Your node map is 1-indexed or misaligned.")
    ### ###


    if K_range is None:
        K_range = list(range(2, min(n_vertices + 1, 10)))
 
    rng = np.random.default_rng(seed)
 
    # ── Step 1: K-fold CV ────────────────────────────────────────────────────
    if verbose:
        print("\n" + "█" * 60)
        print("  STEP 1: K-fold Cross-Validation for K*")
        print("█" * 60)
 
    cv = kfold_select_K(trajectories, n_vertices, K_range,
                        n_folds=n_folds, n_iter=n_iter, lr_H=lr_H,
                        lam=lam, seed=seed, verbose=verbose)
    best_K = cv["best_K"]
 
    if verbose:
        print(f"\n  ➜ K* = {best_K}  (argmax mean test LL_HMM)")
 
    # ── Step 2: Train/test split ─────────────────────────────────────────────
    indices = np.arange(len(trajectories))
    rng.shuffle(indices)
    n_test = max(1, int(len(trajectories) * test_ratio))
    train_trajs = [trajectories[i] for i in indices[n_test:]]
    test_trajs = [trajectories[i] for i in indices[:n_test]]
 
    if verbose:
        print(f"\n  Train: {len(train_trajs)} trajectories")
        print(f"  Test:  {len(test_trajs)} trajectories")
 
    # ── Step 3: Refit at K* on training data (with per-iter test eval) ───────
    if verbose:
        print("\n" + "█" * 60)
        print(f"  STEP 2: Training HMM at K* = {best_K}")
        print("█" * 60)
 
    final = baum_welch(train_trajs, n_vertices, best_K,
                       test_trajs=None,
                       n_iter=n_iter * 2, lr_H=lr_H, lam=lam,
                       seed=seed, verbose=verbose)
 
    # ── Step 4: Final test evaluation ────────────────────────────────────────
    valid_test = [t for t in test_trajs if len(t) >= 2]
    ll_hmm_test = log_likelihood_hmm(valid_test, final["S"], final["B"], final["T"])
    ll_sb_test = log_likelihood_null(valid_test, final["P_null_sb"])
    ll_emp_test = log_likelihood_null(valid_test, final["P_null_emp"])
 
    if verbose:
        print(f"\n{'='*55}")
        print(f"  FINAL RESULTS  (K* = {best_K})")
        print(f"{'='*55}")
        print(f"  TRAIN | LL_HMM = {final['ll_hmm']:.4f}")
        print(f"        | Λ_SB   = {final['Lambda_sb']:.4f}  (higher-order test)")
        print(f"        | Λ_emp  = {final['Lambda_emp']:.4f}  (vs empirical Markov)")
        print(f"  TEST  | LL_HMM = {ll_hmm_test:.4f}")
        print(f"        | Λ_SB   = {ll_hmm_test - ll_sb_test:.4f}")
        print(f"        | Λ_emp  = {ll_hmm_test - ll_emp_test:.4f}")
        print(f"{'='*55}")
 
    # ── Step 5: Plots ────────────────────────────────────────────────────────
    plot_training_curves(final["history"], null_mode=null_mode,
                         best_K=best_K, save_path=save_path)
    plot_cv_results(cv, save_path=save_path)
 
    return {
        "cv": cv,
        "final_model": final,
        "best_K": best_K,
        "test_metrics": {
            "ll_hmm": ll_hmm_test,
            "ll_null_sb": ll_sb_test, "ll_null_emp": ll_emp_test,
            "Lambda_sb": ll_hmm_test - ll_sb_test,
            "Lambda_emp": ll_hmm_test - ll_emp_test,
        },
    }
 
 
# ═══════════════════════════════════════════════════════════════════════════════
# 10. PLOTTING
# ═══════════════════════════════════════════════════════════════════════════════
 
COLORS = {
    "hmm": "#2E86AB", "sb": "#E84855", "pi": "#F18F01",
    "lambda": "#3BB273", "gray": "#6C757D",
}
 
plt.rcParams.update({
    "font.family": "sans-serif", "font.size": 11,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.alpha": 0.3, "grid.linestyle": "--",
    "figure.dpi": 130,
})
 
 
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
            verbose=False
        )
        
        # Evaluate
        valid_test = [t for t in test if len(t) >= 2]
        ll_hmm  = log_likelihood_hmm(valid_test, res["S"], res["B"], res["T"])
        ll_sb   = log_likelihood_null(valid_test, res["P_null_sb"])
        ll_emp  = log_likelihood_null(valid_test, res["P_null_emp"])
        
        lam_sb = ll_hmm - ll_sb
        lam_emp = ll_hmm - ll_emp
        
        print(f"  RESULTS:")
        print(f"  LL_HMM (Test) : {ll_hmm:.4f}")
        print(f"  Λ_emp  (Test) : {lam_emp:.4f}")
        print(f"  Λ_SB   (Test) : {lam_sb:.4f}")



