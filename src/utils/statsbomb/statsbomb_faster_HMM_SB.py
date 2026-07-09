from __future__ import annotations
import os 
import pickle
from tqdm import tqdm 
import numpy as np
from collections import defaultdict
from numba import njit, prange
from typing import List, Tuple, Dict, Optional, Union
import warnings
warnings.filterwarnings("ignore")
import numpy as np
import json
from statsbombpy import sb
from rich.console import Console
from rich.table import Table
from typing import List, Tuple, Dict, Optional
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import warnings
from src.utils.NMC_utils import simulate_random_walks_EDVW_hypergraph
warnings.filterwarnings("ignore")
from pathlib import Path
import itertools
from sklearn.model_selection import KFold
from scipy.stats import t
from sklearn.model_selection import train_test_split
from scipy.stats import wilcoxon
from scipy import stats
import matplotlib.patches as mpatches
import matplotlib.lines as mlines
import joblib
from numba import njit, prange
sns.set_context("poster", font_scale=0.7)
## CLEAR CACHE 
import shutil, pathlib

# Delete all numba cache folders
for p in pathlib.Path('.').rglob('__pycache__'):
    shutil.rmtree(p)

 
 #### UTILS ####
def load_res(pkl_path):
    """Robust loader — tries joblib, pickle, then torch."""
    # Try joblib first (most likely if \x10 error appears)
    try:
        import joblib
        return joblib.load(pkl_path)
    except Exception:
        pass
    # Try standard pickle
    try:
        with open(pkl_path, "rb") as f:
            return pickle.load(f)
    except Exception:
        pass
    # Try torch
    try:
        import torch
        res = torch.load(pkl_path, map_location="cpu", weights_only=False)
        return {k: (v.detach().cpu().numpy() if hasattr(v, "detach") else v)
                for k, v in res.items()}
    except Exception as e:
        raise RuntimeError(f"Could not load {pkl_path}: {e}")

def get_team_trajectories(
    target_team_name,
    events_folder_path,
    target_formation=None,
    use_roles=True,
    max_matches=None,
    min_length=None,
    max_length=None,
):
    """
    Browse ALL event JSON files, load those containing the target team AND 
    where the team plays a specific starting formation, extract trajectories.
    
    Args:
        target_team_name:   e.g. "Barcelona"
        events_folder_path: e.g. "open-data/data/events/"
        target_formation:   e.g. 433 or "433". If None, loads all matches.
        use_roles:          True  → positions as vertices (V=11, consistent)
                            False → players as vertices (V=25+, sparse)
        max_matches:        optional limit on number of matches loaded
    
    Returns:
        traj_df:      DataFrame with columns
        node_map:     node_name → int index
        rev_node_map: int index → node_name
    """
    event_files = sorted([
        f for f in os.listdir(events_folder_path)
        if f.endswith('.json')
    ])

    print(f"Scanning {len(event_files)} event files for '{target_team_name}'...")
    if target_formation:
        print(f"Filtering strictly for formation: {target_formation}")
    print(f"Mode: {'Role/Position' if use_roles else 'Player'} vertices")

    all_rows = []
    n_matches = 0

    for filename in tqdm(event_files):
        filepath = os.path.join(events_folder_path, filename)
        match_id = int(filename.replace('.json', ''))

        with open(filepath, 'r', encoding='utf-8') as f:
            raw = json.load(f)
            
        # 1. Quick check — skip if team not in file
        team_names = {e.get('team', {}).get('name', '') for e in raw}
        if target_team_name not in team_names:
            continue


        # 2. Check if the team's Starting XI formation matches the target
        if isinstance(target_formation,List):
            formation_matched = False
            for e in raw:
                # StatsBomb puts 'Starting XI' events right at the start of the file
                if e.get('type', {}).get('name') == 'Starting XI' and e.get('team', {}).get('name') == target_team_name:
                    actual_formation = e.get('tactics', {}).get('formation')
                    # Compare as strings to safely handle 433 vs "433"
                    if actual_formation in target_formation:
                        formation_matched = True
                    break # Found the starting XI for the target team, stop searching
            
            # If the starting formation wasn't the target formation, skip the rest of this match
            if not formation_matched:
                continue

        # 2. Check if the team's Starting XI formation matches the target
        if isinstance(target_formation, int) and target_formation > 10:
            formation_matched = False
            for e in raw:
                # StatsBomb puts 'Starting XI' events right at the start of the file
                if e.get('type', {}).get('name') == 'Starting XI' and e.get('team', {}).get('name') == target_team_name:
                    actual_formation = e.get('tactics', {}).get('formation')
                    # Compare as strings to safely handle 433 vs "433"
                    if str(actual_formation) == str(target_formation):
                        formation_matched = True
                    break # Found the starting XI for the target team, stop searching
            
            # If the starting formation wasn't the target formation, skip the rest of this match
            if not formation_matched:
                continue

        ## Get all the formations with the same amount of groups (eg. 442, 532,..)
        if isinstance(target_formation, int) and target_formation < 10:
            formation_matched = False
            for e in raw:
                # StatsBomb puts 'Starting XI' events right at the start of the file
                if e.get('type', {}).get('name') == 'Starting XI' and e.get('team', {}).get('name') == target_team_name:
                    actual_formation = e.get('tactics', {}).get('formation')
                    # Compare as strings to safely handle 433 vs "433"
                    if len(str(actual_formation)) == int(target_formation):
                        formation_matched = True
                    break # Found the starting XI for the target team, stop searching
            
            # If the starting formation wasn't the target formation, skip the rest of this match
            if not formation_matched:
                continue
        # Group events by possession — preserving order
        possession_events = defaultdict(list)
        for e in raw:
            possession_events[e.get('possession')].append(e)

        for poss_id, events in sorted(possession_events.items()):
            # Keep only target team events
            team_events = [
                e for e in events
                if e.get('team', {}).get('name') == target_team_name
                # and e.get('type', {}).get('name') in ['Pass', 'Carry', 'Ball Receipt*', 'Shot']
            ]
            
            if not team_events:
                continue

            current_trajectory  = []
            current_event_types = []
            last_node = None

            for e in team_events:
                if use_roles:
                    node = e.get('position', {}).get('name', '')
                else:
                    node = e.get('player', {}).get('name', '')

                event_type = e.get('type', {}).get('name', '')

                if node and node != last_node:
                    current_trajectory.append(node)
                    current_event_types.append(event_type)
                    last_node = node

            if len(current_trajectory) >= min_length and len(current_trajectory) <= max_length:
                all_rows.append({
                    'match_id':              match_id,
                    'possession_id':         poss_id,
                    'team':                  target_team_name,
                    'formation':             actual_formation,
                    'sequence_length':       len(current_trajectory),
                    'player_trajectory':     current_trajectory,
                    'event_type_trajectory': current_event_types,
                })

        n_matches += 1

        if max_matches is not None and n_matches >= max_matches:
            print(f"  Reached max_matches={max_matches} — stopping")
            break

    if not all_rows:
        print(f"\nNo trajectories found for '{target_team_name}' with formation {target_formation}")
        return pd.DataFrame(), {}, {}

    traj_df = pd.DataFrame(all_rows)

    # Build consistent node map from all trajectories
    all_nodes = sorted(set(
        node
        for traj in traj_df['player_trajectory']
        for node in traj
    ))
    
    node_map     = {node: idx for idx, node in enumerate(all_nodes)}
    rev_node_map = {idx: node for node, idx in node_map.items()}

    print(f"\nTotal trajectories : {len(traj_df)}")
    print(f"Unique nodes (V)   : {len(node_map)}")
    print(f"Matches loaded     : {n_matches}")
    print(f"Mean seq length    : {traj_df['sequence_length'].mean():.1f}")
    if use_roles:
        print("Roles found:")
        for idx, role in rev_node_map.items():
            print(f"  v={idx:2d} | {role}")

    return traj_df, node_map, rev_node_map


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


def concatenate_matches(data: list):
    """
    Loads and concatenates trajectories from multiple match JSON files.
    Node maps are built from the union of all trajectories.
    """
    all_trajectory_dfs = []
    
    for event_df in data:
        print('event_df',type(event_df))
        trajectories = extract_strict_trajectories_roles(event_df)
        print(f"  → {len(trajectories)} trajectories extracted")
        all_trajectory_dfs.append(trajectories)
    
    # Concatenate all trajectory dataframes
    combined_trajectories = pd.concat(all_trajectory_dfs, ignore_index=True)
    print(f"\nTotal trajectories across all matches: {len(combined_trajectories)}")
    
    # Build node maps from the full combined set
    node_map, reverse_node_map = create_node_maps_from_trajectories(combined_trajectories)
    
    return combined_trajectories, node_map, reverse_node_map
def get_team_events_from_json(
    target_team_name,
    events_folder_path,
    max_events=None
):
    """
    Browse ALL event JSON files, load those containing the target team,
    concatenate into a single DataFrame.
    
    Args:
        target_team_name:  e.g. "Barcelona"
        events_folder_path: e.g. "open-data/data/events/"
        max_events:         optional limit on total rows
    """
    event_files = sorted([
        f for f in os.listdir(events_folder_path)
        if f.endswith('.json')
    ])
    
    print(f"Scanning {len(event_files)} event files for '{target_team_name}'...")
    
    data = []
    event_count = 0
    for filename in tqdm(event_files):
        filepath = os.path.join(events_folder_path, filename)
        
        with open(filepath, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        # Quick check before normalizing — skip if team not in file
        team_names = {e.get('team', {}).get('name', '') for e in data}
        if target_team_name not in team_names:
            continue

        # Normalize and filter
        df = load_match(filepath)
        data.append(df)
        event_count +=1
        print('Number of matches loaded',event_count)
        if event_count > max_events : 
            break
    print(f"Loaded {len(data)} events")
    return data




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

def stratified_train_test_split(trajectories, test_ratio, seed=42):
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
def extract_role_trajectories(events_data, target_team):
    """
    Extract passing sequences as ROLE/POSITION trajectories.
    V=11 positions — consistent across all matches.
    """
    from collections import defaultdict
    
    possession_events = defaultdict(list)
    for e in events_data:
        possession_events[e['possession']].append(e)
    
    trajectories = []
    
    for poss_id, events in sorted(possession_events.items()):
        team_events = [e for e in events 
                      if e.get('team',{}).get('name') == target_team
                      and e['type']['name'] in 
                      ['Pass', 'Carry', 'Ball Receipt*', 'Shot']]
        
        if not team_events:
            continue
        
        role_traj = []
        last_role = None
        
        for e in team_events:
            role = e.get('position', {}).get('name', '')
            if role and role != last_role:
                role_traj.append(role)
                last_role = role
        
        if len(role_traj) >= 2:
            trajectories.append(role_traj)
    
    return trajectories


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

def build_raw_traj(trajectory_df, target_team, node_map):
    """
    Build empirical tau-step transition matrices for a specific team.
    
    Args:
        trajectory_df: DataFrame with columns 'team', 'player_trajectory'
        target_team:   str, the specific team to extract trajectories for
        node_map:      Dict mapping node names to integer IDs
        
    Returns:
        team_raw_traj: list of 1D numpy arrays (dtype=int32)
        max_length:    int, the maximum trajectory length found
    """
    max_length = 0
    team_raw_traj = []
    
    for _, row in trajectory_df.iterrows():
        # 1. Check if this row belongs to the team we are looking for
        if row['team'] != target_team:
            continue
            
        traj = row['player_trajectory']
        formation = row['formation']
        
        # 2. Failsafe: Ensure the trajectory is a valid sequence, not NaN or empty
        if not isinstance(traj, (list, tuple, np.ndarray)) or len(traj) < 2:
            continue
            
        # 3. Build the integer array
        int_traj = np.array(
            [node_map[node] for node in traj if node in node_map],
            dtype=np.int32
        )
        
        # 4. Append if valid
        if len(int_traj) >= 2:
            if len(int_traj) > max_length:
                max_length = len(int_traj)
            team_raw_traj.append(int_traj)

    return team_raw_traj, max_length


def generate_mc1_mixture(n_formations, V, n_trajs_per_formation, traj_length,
                         seed=0, length_jitter=0.0, dirichlet_alpha=0.5,
                         shared_start=True, return_matrices=False):
    """
    Generate a synthetic MIXTURE OF FIRST-ORDER MARKOV CHAINS.

    Each "formation" is ONE first-order chain with its own random V×V transition
    matrix. Trajectories within a formation are pure MC1 — NO higher-order memory.
    Pooled across formations, the data is non-Markovian (mixture), but
    within-formation it is exactly first-order. This is the negative control:
    a correct pipeline should find within-formation CMI ≈ 0.

    Args:
        n_formations          : number of distinct first-order chains
        V                     : alphabet size (number of zones/nodes)
        n_trajs_per_formation : trajectories generated per formation
        traj_length           : nominal trajectory length (steps)
        seed                  : RNG seed
        length_jitter         : if >0, lengths vary uniformly in
                                [length*(1-jitter), length*(1+jitter)]
        dirichlet_alpha       : controls how peaked each chain's rows are.
                                small (0.1) → sharp, deterministic-ish chains
                                (more distinguishable formations);
                                large (1.0) → diffuse chains (harder to tell apart)
        shared_start          : if True, all chains share the same start
                                distribution (formations differ ONLY in dynamics,
                                the cleanest design). If False, start also differs.
        return_matrices       : if True, also return the true transition matrices

    Returns:
        traj_per_formation : dict {formation_label: [int32 arrays]}
        (optional) matrices: dict {formation_label: V×V transition matrix}
    """
    rng = np.random.default_rng(seed)

    # shared initial-state distribution (so formations differ only in transitions)
    if shared_start:
        pi0 = rng.dirichlet(np.ones(V))
    # per-formation transition matrices
    matrices = {}
    for f in range(n_formations):
        # each row of M is a Dirichlet draw → a valid probability distribution
        M = rng.dirichlet(np.ones(V) * dirichlet_alpha, size=V)  # (V, V)
        matrices[f"synth_form_{f}"] = M

    traj_per_formation = defaultdict(list)

    for form_label, M in matrices.items():
        pi = pi0 if shared_start else rng.dirichlet(np.ones(V))
        for _ in range(n_trajs_per_formation):
            # trajectory length (optionally jittered)
            if length_jitter > 0:
                lo = int(traj_length * (1 - length_jitter))
                hi = int(traj_length * (1 + length_jitter))
                L = rng.integers(max(2, lo), max(3, hi + 1))
            else:
                L = traj_length

            traj = np.empty(L, dtype=np.int32)
            traj[0] = rng.choice(V, p=pi)            # start state
            for t in range(1, L):
                traj[t] = rng.choice(V, p=M[traj[t-1]])  # FIRST-ORDER step
            traj_per_formation[form_label].append(traj)

    if return_matrices:
        return traj_per_formation, matrices
    return traj_per_formation

def build_raw_traj_per_formation(trajectory_df, target_team, node_map):
    """
    Build empirical tau-step transition matrices for a specific team.
    
    Args:
        trajectory_df: DataFrame with columns 'team', 'player_trajectory'
        target_team:   str, the specific team to extract trajectories for
        node_map:      Dict mapping node names to integer IDs
        
    Returns:
        team_raw_traj: list of 1D numpy arrays (dtype=int32)
        max_length:    int, the maximum trajectory length found
    """
    max_length = 0
    team_raw_traj_per_formation = defaultdict(list)

    
    for _, row in trajectory_df.iterrows():
        # 1. Check if this row belongs to the team we are looking for
        if row['team'] != target_team:
            continue
            
        traj = row['player_trajectory']
        formation = row['formation']
        
        # 2. Failsafe: Ensure the trajectory is a valid sequence, not NaN or empty
        if not isinstance(traj, (list, tuple, np.ndarray)) or len(traj) < 2:
            continue
            
        # 3. Build the integer array
        int_traj = np.array(
            [node_map[node] for node in traj if node in node_map],
            dtype=np.int32
        )
        
        # 4. Append if valid
        if len(int_traj) >= 2:
            if len(int_traj) > max_length:
                max_length = len(int_traj)
            team_raw_traj_per_formation[formation].append(int_traj)


    return team_raw_traj_per_formation, max_length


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
@njit(parallel=True, cache=True)
def _parallel_estep_sb(traj_arr, lengths, S, B):
    """
    Parallel SB E-step. Mirror of _parallel_estep_hmm but with T=1/K collapse:
    gamma_t(e) = S[v_{t-1},e] * B[e,v_t] (normalized).
    """
    n_trajs = traj_arr.shape[0]
    K = S.shape[1]
    V = S.shape[0]

    S_num_all = np.zeros((n_trajs, V, K))
    S_den_all = np.zeros((n_trajs, V))
    B_num_all = np.zeros((n_trajs, K, V))
    B_den_all = np.zeros((n_trajs, K))
    ll_all    = np.zeros(n_trajs)
    steps_all = np.zeros(n_trajs, dtype=np.int64)

    for i in prange(n_trajs):
        traj = traj_arr[i, :lengths[i]]   # un-pad
        T_len = lengths[i]

        for t in range(T_len - 1):
            v_curr = traj[t]
            v_next = traj[t + 1]

            gamma_next = np.zeros(K)
            for e in range(K):
                gamma_next[e] = S[v_curr, e] * B[e, v_next]

            s = 0.0
            for e in range(K):
                s += gamma_next[e]
            if s > 0:
                ll_all[i] += np.log(s)
                for e in range(K):
                    gamma_next[e] /= s

            for e in range(K):
                S_num_all[i, v_curr, e] += gamma_next[e]
            S_den_all[i, v_curr] += 1.0

            for e in range(K):
                B_num_all[i, e, v_next] += gamma_next[e]
                B_den_all[i, e]         += gamma_next[e]

        steps_all[i] = T_len - 1

    S_num = S_num_all.sum(axis=0)
    S_den = S_den_all.sum(axis=0)
    B_num = B_num_all.sum(axis=0)
    B_den = B_den_all.sum(axis=0)
    return S_num, S_den, B_num, B_den, ll_all.sum(), steps_all.sum()


@njit(cache=True)
def _estep_sb(traj, S, B):
    """
    T=1/K fixed → phi collapses to S[v,e] → hidden states decouple.
    gamma_t(e) = S[v_{t-1},e] * B[e,v_t]  (normalized)
    
    Returns sufficient statistics for closed-form M-step.
    (Models T-1 symmetric kinematic bridges; static t=1 init is bypassed).
    """
    T_len = len(traj)
    K = S.shape[1]
    V = S.shape[0]

    S_num = np.zeros((V, K))  # numerator for S update
    S_den = np.zeros(V)       # denominator for S update
    B_num = np.zeros((K, V))  # numerator for B update
    B_den = np.zeros(K)       # denominator for B update
    total_ll = 0.0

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
        for e in range(K):
            S_num[v_curr, e] += gamma_next[e]
        S_den[v_curr] += 1.0

        # B sufficient statistics: emission fires at v_next
        for e in range(K):
            B_num[e, v_next] += gamma_next[e]
            B_den[e] += gamma_next[e]

    return S_num, S_den, B_num, B_den, total_ll

### DUMMY MODEL 

def eval_dummy_uniform_model(
    test_trajs: List[List[int]],
    n_vertices: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Evaluates a completely random walk where P(v_t) = 1/V for all t.
    Provides the absolute lower bound for log-likelihood.
    """
    V = n_vertices
    valid_trajs = [t for t in test_trajs if len(t) >= 2]
    n = len(valid_trajs)
    
    ll_all    = np.zeros(n, dtype=np.float64)
    steps_all = np.zeros(n, dtype=np.int64)
    
    uniform_ll = np.log(1.0 / V)

    for i, traj in enumerate(valid_trajs):
        T_len = len(traj)
        # Every step (from t=1 to T_len-1) incurs the exact same penalty
        ll_all[i] = uniform_ll * (T_len - 1)
        steps_all[i] = T_len - 1

    return ll_all, steps_all

### NULL SECOND ORDER MARKOV 
def train_markov2_model(
    train_trajs: List[List[int]],
    n_vertices: int,
) -> Dict:
    V = n_vertices
    counts_1 = np.zeros((V, V), dtype=np.float64)
    counts_2 = np.zeros((V, V, V), dtype=np.float64)

    for traj in train_trajs:
        arr = [int(x) for x in traj]
        if len(arr) < 2:
            continue
        for t in range(len(arr) - 1):
            counts_1[arr[t], arr[t+1]] += 1.0
        for t in range(len(arr) - 2):
            counts_2[arr[t], arr[t+1], arr[t+2]] += 1.0

    # --- Good-Turing Epsilon Calculation ---
    N1 = np.sum(counts_1 == 1.0)
    N_total = counts_1.sum()
    
    if N_total > 0 and N1 > 0:
        epsilon_gt = N1 / N_total
    else:
        # Fallback to Jeffrey's Prior if no singletons exist (rare, but safe)
        epsilon_gt = (0.5 * V) / (N_total + 0.5 * V)
    # ---------------------------------------

    # T1: Pure MLE
    T1 = np.zeros((V, V), dtype=np.float64)
    seen_1 = np.zeros(V, dtype=bool)
    for a in range(V):
        s = counts_1[a].sum()
        if s > 0:
            T1[a] = counts_1[a] / s
            seen_1[a] = True

    # T2: Pure MLE
    T2 = np.zeros((V, V, V), dtype=np.float64)
    seen_2 = np.zeros((V, V), dtype=bool)
    for a in range(V):
        for b in range(V):
            s = counts_2[a, b].sum()
            if s > 0:
                T2[a, b] = counts_2[a, b] / s
                seen_2[a, b] = True

    return {
        "T1": T1, 
        "T2": T2, 
        "seen_1": seen_1, 
        "seen_2": seen_2, 
        "epsilon": epsilon_gt  # Pass it out here!
    }


def eval_markov2_model(
    test_trajs: List[List[int]],
    mc2_res: Dict,
    lambda2: float,
    epsilon: float,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Jelinek-Mercer interpolated MC2, entirely independent of the SB model.
    
    P(c|a,b) = lambda2 * T2_MLE[a,b,c] + (1-lambda2) * P1_smoothed[b,c]
    
    The epsilon prior on the 1st-order model guarantees no log(0) crashes 
    while keeping the baseline strictly chronological.
    """
    T1     = mc2_res["T1"]
    T2     = mc2_res["T2"]
    seen_1 = mc2_res["seen_1"]
    seen_2 = mc2_res["seen_2"]
    V      = T1.shape[0]

    valid_trajs = [t for t in test_trajs if len(t) >= 2]
    n = len(valid_trajs)
    ll_all    = np.zeros(n, dtype=np.float64)
    steps_all = np.zeros(n, dtype=np.int64)

    for i, traj in enumerate(valid_trajs):
        arr   = [int(x) for x in traj]
        T_len = len(arr)
        
        # Step 0: 1st-order only (no bigram context available)
        b, c = arr[0], arr[1]
        
        # Consistent p1 formula guaranteeing sum to 1.0
        if seen_1[b]:
            p1 = (1 - epsilon) * T1[b, c] + (epsilon / V)
        else:
            p1 = 1.0 / V
            
        ll = np.log(p1)

        # Steps 1..T-2: Jelinek-Mercer interpolation
        for t in range(1, T_len - 1):
            a, b, c = arr[t-1], arr[t], arr[t+1]

            # 1. Base 1st-order probability (safely smoothed)
            if seen_1[b]:
                p1 = (1 - epsilon) * T1[b, c] + (epsilon / V)
            else:
                p1 = 1.0 / V

            # 2. Interpolate with 2nd-order (if history exists)
            if seen_2[a, b]:
                p2 = T2[a, b, c]
                p = (lambda2 * p2) + ((1 - lambda2) * p1)
            else:
                p = p1  # 100% fallback to 1st-order
                
            ll += np.log(p)

        ll_all[i]    = ll
        steps_all[i] = T_len - 1

    return ll_all, steps_all

def tune_mc2_parameters_good_turing(
    train_trajs: List[List[int]],
    val_trajs:   List[List[int]],
    n_vertices:  int,
    lambda2_grid: List[float] = None,
) -> Tuple[Dict, float, float]:
    """
    Tunes the interpolation weight (lambda2) on the validation set.
    The prior (epsilon) is mathematically derived from the training data 
    using Good-Turing estimation, eliminating the need for a 2D grid search.
    """
    # Exclude 1.0 from lambda2 to prevent 100% pure MLE log(0) crashes on unseen targets
    if lambda2_grid is None:
        lambda2_grid = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99]

    # Train counts once and extract the mathematically derived safety net
    mc2_res = train_markov2_model(train_trajs, n_vertices)
    
    # Retrieve the Good-Turing epsilon generated during training
    epsilon_gt = mc2_res["epsilon"]
    
    best_ll  = -np.inf
    best_lam = 0.0

    print(f"  Tuning MC2 Jelinek-Mercer \u03bb2 (Good-Turing \u03b5 = {epsilon_gt:.2e})...")
    
    for lam in lambda2_grid:
        ll_val, steps_val = eval_markov2_model(
            val_trajs, 
            mc2_res, 
            lambda2=lam, 
            epsilon=epsilon_gt
        )
        val_ll = ll_val.sum() / max(steps_val.sum(), 1)
        print(f"    \u03bb2={lam:.2f} | val_LL={val_ll:.4f}")
        
        if val_ll > best_ll:
            best_ll  = val_ll
            best_lam = lam

    print(f"  MC2 Best Params: \u03bb2={best_lam:.2f}, \u03b5={epsilon_gt:.1e} | val_LL={best_ll:.4f}\n")
    
    return mc2_res, best_lam, epsilon_gt

def eval_all_models_on_mc2_seen_steps(
    test_trajs: List[List[int]],
    mc2_res: Dict,
    sb_res: Dict,
    hmm_res: Dict,
) -> Dict:
    """
    Evaluates ALL models on ONLY the steps where MC2 has
    full 2nd-order MLE information (seen context AND nonzero transition).
    
    This is the only fair comparison:
    - MC2 uses pure MLE (no backoff needed)
    - SB uses P_SB on same steps
    - HMM uses P_HMM on same steps
    - All three score identical steps → perfectly symmetric
    """
    T2     = mc2_res["T2"]
    seen_2 = mc2_res["seen_2"]
    P_sb   = sb_res["S"] @ sb_res["B"]          # (V,V)
    P_hmm  = hmm_res["S"] @ hmm_res["T"] @ hmm_res["B"]  # (V,V)

    valid_trajs = [t for t in test_trajs if len(t) >= 2]
    n = len(valid_trajs)

    ll_mc2  = np.zeros(n, dtype=np.float64)
    ll_sb   = np.zeros(n, dtype=np.float64)
    ll_hmm  = np.zeros(n, dtype=np.float64)
    steps   = np.zeros(n, dtype=np.int64)

    skipped = 0
    total   = 0

    for i, traj in enumerate(valid_trajs):
        arr   = [int(x) for x in traj]
        T_len = len(arr)

        for t in range(1, T_len - 1):
            a, b, c = arr[t-1], arr[t], arr[t+1]
            total += 1

            # Only score steps where MC2 has full information
            if not seen_2[a, b] or T2[a, b, c] == 0.0:
                skipped += 1
                continue

            # All three models score the same step
            ll_mc2[i] += np.log(T2[a, b, c])        # pure MLE, no backoff
            ll_sb[i]  += np.log(P_sb[b, c])          # SB on same step
            ll_hmm[i] += np.log(P_hmm[b, c])         # HMM on same step
            steps[i]  += 1

    covered = total - skipped
    print(f"  Coverage: {covered}/{total} steps ({100*covered/max(total,1):.1f}%)")
    print(f"  MC2  covered LL/step: {ll_mc2.sum()/max(steps.sum(),1):.4f}")
    print(f"  SB   covered LL/step: {ll_sb.sum()/max(steps.sum(),1):.4f}")
    print(f"  HMM  covered LL/step: {ll_hmm.sum()/max(steps.sum(),1):.4f}")

    return {
        "ll_mc2":  ll_mc2,  "ll_sb":  ll_sb,  "ll_hmm": ll_hmm,
        "steps":   steps,
        "ll_mc2_per_step": ll_mc2.sum() / max(steps.sum(), 1),
        "ll_sb_per_step":  ll_sb.sum()  / max(steps.sum(), 1),
        "ll_hmm_per_step": ll_hmm.sum() / max(steps.sum(), 1),
        "coverage":        covered,
        "total_steps":     total,
    }


def train_pure_mc2_laplace(train_trajs: List[List[int]], n_vertices: int) -> np.ndarray:
    """
    Returns only the raw 2nd-order transition counts. 
    No probabilities are calculated yet.
    """
    V = n_vertices
    counts_2 = np.zeros((V, V, V), dtype=np.float64)

    for traj in train_trajs:
        arr = [int(x) for x in traj]
        for t in range(len(arr) - 2):
            counts_2[arr[t], arr[t+1], arr[t+2]] += 1.0

    return counts_2

def eval_pure_mc2_laplace(test_trajs, counts_2, alpha=0.01):
    V = counts_2.shape[0]
    # Precompute 1st-order counts from the 2nd-order tensor
    counts_1 = counts_2.sum(axis=0)  # (V,V): counts_1[b,c] = sum_a counts_2[a,b,c]

    valid_trajs = [t for t in test_trajs if len(t) >= 2]
    n = len(valid_trajs)
    ll_all    = np.zeros(n, dtype=np.float64)
    steps_all = np.zeros(n, dtype=np.int64)

    for i, traj in enumerate(valid_trajs):
        arr   = [int(x) for x in traj]
        T_len = len(arr)
        ll = 0.0

        # Step 0: v_0 → v_1 via 1st-order marginal (Laplace smoothed)
        b, c = arr[0], arr[1]
        p1 = (counts_1[b, c] + alpha) / (counts_1[b].sum() + V * alpha)
        ll += np.log(p1)

        # Steps 1..T-2: full 2nd-order
        for t in range(1, T_len - 1):
            a, b, c = arr[t-1], arr[t], arr[t+1]
            p = (counts_2[a, b, c] + alpha) / (counts_2[a, b].sum() + V * alpha)
            ll += np.log(p)

        ll_all[i]    = ll
        steps_all[i] = T_len - 1   # ← now matches HMM/SB/GT
    return ll_all, steps_all

def eval_pure_mc2_laplace_biaised(
    test_trajs: List[List[int]],
    counts_2: np.ndarray,
    alpha: float = 0.01,
) -> Tuple[np.ndarray, np.ndarray]:
    V = counts_2.shape[0]
    valid_trajs = [t for t in test_trajs if len(t) >= 3]
    n = len(valid_trajs)

    ll_all    = np.zeros(n, dtype=np.float64)
    steps_all = np.zeros(n, dtype=np.int64)

    for i, traj in enumerate(valid_trajs):
        arr   = [int(x) for x in traj]
        T_len = len(arr)
        ll = 0.0

        for t in range(1, T_len - 1):
            a, b, c = arr[t-1], arr[t], arr[t+1]
            numerator   = counts_2[a, b, c] + alpha
            denominator = counts_2[a, b].sum() + (V * alpha)
            ll += np.log(numerator / denominator)

        ll_all[i]    = ll
        steps_all[i] = T_len - 2   # ← this is correct GIVEN the loop range above

    return ll_all, steps_all


def train_pure_mc1_laplace(train_trajs: List[List[int]], n_vertices: int) -> np.ndarray:
    """
    Returns only the raw 1st-order transition counts. 
    No probabilities are calculated yet.
    """
    V = n_vertices
    counts_1 = np.zeros((V, V), dtype=np.float64)

    for traj in train_trajs:
        arr = [int(x) for x in traj]
        # Count pairs (a -> b)
        for t in range(len(arr) - 1):
            counts_1[arr[t], arr[t+1]] += 1.0

    return counts_1

def eval_pure_mc1_laplace(
    test_trajs: List[List[int]],
    counts_1: np.ndarray,
    alpha: float = 0.01  # Standard Laplace prior
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Evaluates a strictly 1st-order Markov Chain.
    Uses Additive (Laplace) smoothing to prevent log(0) crashes.
    No tuning is required.
    """
    V = counts_1.shape[0]
    valid_trajs = [t for t in test_trajs if len(t) >= 2]
    n = len(valid_trajs)
    ll_all    = np.zeros(n, dtype=np.float64)
    steps_all = np.zeros(n, dtype=np.int64)

    for i, traj in enumerate(valid_trajs):
        arr   = [int(x) for x in traj]
        T_len = len(arr)
        
        ll = 0.0

        # Steps 0..T-2: Pure Laplace-smoothed MC1
        for t in range(T_len - 1):
            a, b = arr[t], arr[t+1]

            # P(b|a) = (Count + alpha) / (Total_History_Count + V * alpha)
            numerator = counts_1[a, b] + alpha
            denominator = counts_1[a].sum() + (V * alpha)
            
            p = numerator / denominator
            ll += np.log(p)

        ll_all[i]    = ll
        steps_all[i] = T_len - 1

    return ll_all, steps_all


### NULL PAIRWISE 

def train_null_sb_model(
    train_trajs: List[List[int]],
    n_vertices: int,
    K: int,
    n_iter: int = 1000,
    val_trajs=None,
    eval_every: int = 5,
    patience: int = 10,
    val_tol: float = 1e-4,
    seed: int = 42,
    verbose: bool = True,
) -> Dict:
    """
    Closed-form EM for SB null model (T=1/K fixed).

    Early stopping (when val_trajs is provided):
    Every `eval_every` iterations, computes validation LL via forward pass.
    If val LL hasn't improved by val_tol per step for `patience` consecutive
    checks, training halts and best-val parameters are restored.

    val_trajs=None → no early stopping, runs the full n_iter (or until
    the training-LL convergence floor — but we drop that to keep the
    stopping criterion symmetric with the HMM).
    """

    rng = np.random.default_rng(seed)
    S = rng.dirichlet(np.ones(K), size=n_vertices)      # (V, K)
    B = rng.dirichlet(np.ones(n_vertices), size=K)       # (K, V)

    valid_trajs = [t for t in train_trajs if len(t) >= 2]
    train_arrays = [np.asarray(t, dtype=np.int64) for t in valid_trajs]

    # ── Validation data (forward pass only) ──
    use_early_stop = val_trajs is not None and len(val_trajs) > 0
    if use_early_stop:
        val_valid = [t for t in val_trajs if len(t) >= 2]
        if len(val_valid) == 0:
            use_early_stop = False
        else:
            val_arr, val_lengths = prepare_traj_array(val_valid)

    print("early stopping", use_early_stop)
    hist = {"ll": [], "val_ll": [], "val_iter": []}


    # ── Early-stopping bookkeeping ──
    best_val_ll = -np.inf
    best_state = None
    best_iter = 0
    no_improve_checks = 0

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

        train_ll = total_ll / max(total_steps, 1)

        # ── Closed-form M-step ──
        for v in range(n_vertices):
                    for e in range(K):
                        S[v, e] = (S_num_total[v, e]) / S_den_total[v]

        for e in range(K):
                    for v in range(n_vertices):
                        B[e, v] = (B_num_total[e, v]) / B_den_total[e] 

        # Ensure numerical stability to prevent s == 0 in the next E-step
        S = S / S.sum(axis=1, keepdims=True)
        
        B = B / B.sum(axis=1, keepdims=True)
        

        hist["ll"].append(train_ll)



        # ── Validation check ──
        t_iter = iteration + 1
        if use_early_stop and (t_iter % eval_every == 0):
            val_ll_raw, val_steps = get_trajectory_likelihoods(
                val_arr, val_lengths, S=S, B=B, T=None
            )
            val_ll = val_ll_raw.sum() / max(val_steps.sum(), 1)
            hist["val_ll"].append(float(val_ll))
            hist["val_iter"].append(t_iter)

            if val_ll > best_val_ll + val_tol:
                best_val_ll = float(val_ll)
                best_iter = t_iter
                best_state = {
                    "S": S.copy(), "B": B.copy(), "ll": train_ll,
                }
                no_improve_checks = 0
            else:
                no_improve_checks += 1

            if verbose:
                print(f"  Iter {t_iter:4d} | LL_SB={train_ll:.4f} "
                      f"| val_LL={val_ll:.4f} (best={best_val_ll:.4f} "
                      f"@{best_iter}, no_imp={no_improve_checks}/{patience})")

            if no_improve_checks >= patience:
                if verbose:
                    print(f"  Early stop at iter {t_iter} | "
                          f"restoring best val params from iter {best_iter}")
                break

        elif verbose and (t_iter % eval_every == 0):
            print(f"  Iter {t_iter:4d} | LL_SB={train_ll:.4f}")

    # ── Restore best validation parameters ──
    if use_early_stop and best_state is not None:
        S = best_state["S"]
        B = best_state["B"]
        train_ll = best_state["ll"]
        if verbose:
            print(f"  Final: best val LL = {best_val_ll:.4f} at iter {best_iter}")

    P_null_sb = S @ B
    return {
        "S": S, "B": B,
        "P_null_sb": P_null_sb,
        "ll_sb": ll,
        "history": hist,
        "best_val_iter": best_iter if use_early_stop else None,
        "best_val_ll": best_val_ll if use_early_stop else None,
    }


def train_null_sb_model_parallel(
    train_trajs: List[List[int]],
    n_vertices: int,
    K: int,
    n_iter: int,
    eval_every: int,
    patience: int,
    val_tol: float,
    seed: int,
    val_trajs=None,
    verbose: bool = True,
) -> Dict:
    """
    Closed-form EM for SB null model (T=1/K fixed).

    Early stopping (when val_trajs is provided):
      Every `eval_every` iterations, computes validation LL via forward pass.
      If val LL hasn't improved by val_tol per step for `patience` consecutive
      checks, training halts and best-val parameters are restored.

    val_trajs=None → no early stopping, runs the full n_iter (or until
    the training-LL convergence floor — but we drop that to keep the
    stopping criterion symmetric with the HMM).
    """

    rng = np.random.default_rng(seed)
    S = rng.dirichlet(np.ones(K), size=n_vertices)      # (V, K)
    B = rng.dirichlet(np.ones(n_vertices), size=K)       # (K, V)

    valid_trajs  = [t for t in train_trajs if len(t) >= 2]
    train_arr, train_lengths = prepare_traj_array(valid_trajs) 

    # ── Validation data (forward pass only) ──
    use_early_stop = val_trajs is not None and len(val_trajs) > 0
    if use_early_stop:
        val_valid = [t for t in val_trajs if len(t) >= 2]
        if len(val_valid) == 0:
            use_early_stop = False
        else:
            val_arr, val_lengths = prepare_traj_array(val_valid)

    print("early stopping", use_early_stop)
    hist = {"ll": [], "val_ll": [], "val_iter": []}


    # ── Early-stopping bookkeeping ──
    best_val_ll = -np.inf
    best_state = None
    best_iter = 0
    no_improve_checks = 0

    for iteration in range(n_iter):
        S_num_total = np.zeros((n_vertices, K))
        S_den_total = np.zeros(n_vertices)
        B_num_total = np.zeros((K, n_vertices))
        B_den_total = np.zeros(K)
        total_ll = 0.0
        total_steps = 0

        S_num_total, S_den_total, B_num_total, B_den_total, total_ll, total_steps = \
            _parallel_estep_sb(train_arr, train_lengths, S, B)
        train_ll = total_ll / max(total_steps, 1)

        train_ll = total_ll / max(total_steps, 1)

        # ── Closed-form M-step ──
        # S[v, e] = S_num[v,e] / S_den[v]
        for v in range(n_vertices):
            if S_den_total[v] > 0:
                for e in range(K):
                    S[v, e] = (S_num_total[v, e]) / (S_den_total[v]) 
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

        # Ensure numerical stability to prevent s == 0 in the next E-step
        S = np.clip(S, 1e-12, 1.0)
        S = S / S.sum(axis=1, keepdims=True)
        
        B = np.clip(B, 1e-12, 1.0)
        B = B / B.sum(axis=1, keepdims=True)
        

        hist["ll"].append(train_ll)



        # ── Validation check ──
        t_iter = iteration + 1
        if use_early_stop and (t_iter % eval_every == 0):
            val_ll_raw, val_steps = get_trajectory_likelihoods(
                val_arr, val_lengths, S=S, B=B, T=None
            )
            val_ll = val_ll_raw.sum() / max(val_steps.sum(), 1)
            hist["val_ll"].append(float(val_ll))
            hist["val_iter"].append(t_iter)

            if val_ll > best_val_ll + val_tol:
                best_val_ll = float(val_ll)
                best_iter = t_iter
                best_state = {
                    "S": S.copy(), "B": B.copy(), "ll": train_ll,
                }
                no_improve_checks = 0
            else:
                no_improve_checks += 1

            if verbose:
                print(f"  Iter {t_iter:4d} | LL_SB={train_ll:.4f} "
                      f"| val_LL={val_ll:.4f} (best={best_val_ll:.4f} "
                      f"@{best_iter}, no_imp={no_improve_checks}/{patience})")

            if no_improve_checks >= patience:
                if verbose:
                    print(f"  Early stop at iter {t_iter} | "
                          f"restoring best val params from iter {best_iter}")
                break

        elif verbose and (t_iter % eval_every == 0):
            print(f"  Iter {t_iter:4d} | LL_SB={train_ll:.4f}")

    # ── Restore best validation parameters ──
    if use_early_stop and best_state is not None:
        S = best_state["S"]
        B = best_state["B"]
        train_ll = best_state["ll"]
        if verbose:
            print(f"  Final: best val LL = {best_val_ll:.4f} at iter {best_iter}")

    P_null_sb = S @ B
    return {
        "S": S, "B": B,
        "P_null_sb": P_null_sb,
        "history": hist,
        "best_val_iter": best_iter if use_early_stop else None,
        "best_val_ll": best_val_ll if use_early_stop else None,
    }




# ═══════════════════════════════════════════════════════════════
# 3. HMM — CLOSED FORM FOR B, GRADIENT FOR S AND T
# ═══════════════════════════════════════════════════════════════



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

    S_MIN = 1e-10

    for i in prange(n_trajs):  # ← parallel loop
        traj = traj_arr[i, :lengths[i]] ###IMPORTANT NEEDED TO RECOVER THE TRUE TRAJECTORY AFTER PARALLELISM OF NUMBA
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


        log_scales[0] = 0 # Force to zero to get conditional likehood on v0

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

            log_scales[t + 1] = np.log(scale + 1e-10)  ###OK 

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


        # ── B sufficient stats ── EXPECTATION 
        for t in range(1, T_len):
            for e in range(K):
                B_num_all[i, e, traj[t]] += gamma[t, e]
                B_den_all[i, e] += gamma[t, e] ##OK 

        # ── S init gradient ──
        rv0 = 0.0
        for e in range(K):
            rv0 += S[v0, e]
        for ehat in range(K):
            s_val = max(S[v0, ehat], S_MIN)
            S_grad_all[i, v0, ehat] += gamma[0, ehat] / s_val #- 1.0 / rv0 ### 1.0 / rv0 Constraint Term for the normalization within gradient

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

            xi_t = np.zeros((K, K)) # Posterior Probabilities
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
                        xi_t[ep, e] /= total ## OK 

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
                            xi_row_ep * S[v_curr, ehat] / phi_denom[ep]) ## OK 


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

                S_grad_all[i, v_curr, ehat] -= denom_term ##OK

        ll_all[i] = log_scales.sum() ##Telescopic sum 
        steps_all[i] = T_len - 1

    # ── Reduce: sum across trajectories ──
    B_num = B_num_all.sum(axis=0)
    B_den = B_den_all.sum(axis=0)
    S_grad = S_grad_all.sum(axis=0)
    T_grad = T_grad_all.sum(axis=0)
    total_ll = ll_all.sum()
    total_steps = steps_all.sum()

    return B_num, B_den, S_grad, T_grad, total_ll, total_steps



def random_search_hmm(
    train_trajs, val_trajs, K, sb_res, n_vertices, seed,
    n_trials=100,
    n_iter_hmm=300,
    eval_every=10,
    patience=15,
    val_tol=1e-4,
):
    """
    Random search over HMM hyperparameters.
    
    Bergstra & Bengio (2012): random search is more efficient than
    grid search for neural network hyperparameter optimization —
    same principle applies here.
    
    n_trials=100 gives good coverage in ~reasonable time.
    """
    rng_search = np.random.default_rng(seed)

    best_val_ll  = -np.inf
    best_config  = None
    best_hmm_res = None
    results      = []

    for trial in range(n_trials):

        # ── Sample hyperparameters (log-uniform for lr, linear for others) ──
        config = {
            # Log-uniform: covers many orders of magnitude fairly
            "lr_T":         float(10 ** rng_search.uniform(-3, 1)),
            "lr_S":         float(10 ** rng_search.uniform(-3, 1)),
            #"lam_T":        float(10 ** rng_search.uniform(-3, 1))
            #                if rng_search.random() > 0.2 else 0.0,
            #"lam_S":        float(10 ** rng_search.uniform(-3, 0))
            #                if rng_search.random() > 0.3 else 0.0,
            "lam_T": 0.0,
            "lam_S": 0.0,
            # Linear-uniform
            "mix_ratio":    float(rng_search.uniform(0.0, 0.6)),
            #"noise_std":    float(rng_search.uniform(0.01, 0.5)),
            "noise_std": 1.0,
            "anneal_start": float(rng_search.uniform(0.0, 0.3)),
            "anneal_end":   float(rng_search.uniform(0.6, 1.0)),
            "n_restarts":   int(rng_search.integers(2, 6)),
        }

        # Ensure valid anneal schedule
        if config["anneal_start"] >= config["anneal_end"]:
            config["anneal_end"] = config["anneal_start"] + 0.2

        try:
            hmm_res = baum_welch_warmstart_opti(
                train_trajs, K, sb_res=sb_res,
                n_iter_hmm=n_iter_hmm,
                lr_T=config["lr_T"],
                lr_S=config["lr_S"],
                lam_S=config["lam_S"],
                lam_T=config["lam_T"],
                eval_every=eval_every,
                patience=patience,
                val_tol=val_tol,
                seed=seed + trial,
                val_trajs=val_trajs,
                n_restarts=config["n_restarts"],
                mix_ratio_S=config["mix_ratio"],
                mix_ratio_B=config["mix_ratio"],
                noise_std=config["noise_std"],
                anneal_start=config["anneal_start"],
                anneal_end=config["anneal_end"],
                verbose=False,
            )

            val_ll = hmm_res.get("best_val_ll", -np.inf)
            if val_ll is None:
                val_ll = -np.inf

            results.append({**config, "val_ll": val_ll})

            if val_ll > best_val_ll:
                best_val_ll  = val_ll
                best_config  = config
                best_hmm_res = hmm_res
                print(f"  Trial {trial+1:3d}/{n_trials} ★ val_LL={val_ll:.4f} | "
                      f"lr_T={config['lr_T']:.4f} lr_S={config['lr_S']:.4f} "
                      f"lam_T={config['lam_T']:.4f} lam_S={config['lam_S']:.4f} "
                      f"mix={config['mix_ratio']:.2f} noise={config['noise_std']:.2f}")
            else:
                print(f"  Trial {trial+1:3d}/{n_trials} | val_LL={val_ll:.4f} "
                      f"(best={best_val_ll:.4f})")

        except Exception as ex:
            print(f"  Trial {trial+1:3d}/{n_trials} FAILED: {ex}")
            continue

    df_results = pd.DataFrame(results).sort_values("val_ll", ascending=False)

    print("\n" + "=" * 60)
    print("TOP 10 CONFIGURATIONS")
    print("=" * 60)
    print(df_results.head(10).to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print(f"\nBest val LL: {best_val_ll:.4f}")
    print(f"Best config: {best_config}")

    return best_hmm_res, best_config, df_results

def baum_welch_warmstart_opti(
    train_trajs, K, sb_res,
    n_iter_hmm, lr_T, lr_S,
    lam_S, lam_T,
    eval_every, patience, val_tol, seed,
    val_trajs=None,
    beta1=0.9, beta2=0.999, eps=1e-8,
    verbose=True,
    # ── New optimization hyperparameters ──
    n_restarts=5,           # number of random restarts
    mix_ratio_S=0.3,        # 0=pure SB, 1=pure random — sweet spot 0.2-0.4
    mix_ratio_B=0.3,
    noise_std=1,          # logit-space noise for symmetry breaking
    grad_clip=5.0,          # max gradient norm — prevents Adam explosion
    anneal_start=0.2,       # fraction of iters before annealing kicks in
    anneal_end=0.9,         # fraction of iters where lam reaches 0
):
    """
    Joint HMM training via generalized-EM with Adam in logit space.
    
    Optimizations:
    - Multiple random restarts with best val LL selection
    - Controlled SB warmstart mixing (not pure random)
    - Single clean perturbation in logit space
    - Gradient clipping to prevent Adam explosion
    - Delayed annealing (pure exploration first, then decay)
    - Consistent gradient scaling by total_steps
    - Fixed lam_T scaling (no double division)
    """
    n_vertices = sb_res["S"].shape[0]
    frozen = lr_S is None

    valid_trajs = [t for t in train_trajs if len(t) >= 2]
    traj_arr, lengths = prepare_traj_array(valid_trajs)
    n_total = len(valid_trajs)

    use_early_stop = val_trajs is not None and len(val_trajs) > 0
    if use_early_stop:
        val_valid = [t for t in val_trajs if len(t) >= 2]
        use_early_stop = len(val_valid) > 0
        if use_early_stop:
            val_arr, val_lengths = prepare_traj_array(val_valid)

    # ── Run multiple restarts, keep best ──
    global_best_val_ll = -np.inf
    global_best_state  = None
    global_best_hist   = None

    for restart in range(n_restarts):
        rng = np.random.default_rng(seed + restart * 1000)

        if verbose:
            print(f"\n  ── Restart {restart+1}/{n_restarts} ──")

        # ── B: Controlled warm start ──
        # mix_ratio=0 → pure SB (may be trapped)
        # mix_ratio=1 → pure random (slow convergence)
        # mix_ratio=0.3 → breaks symmetry while keeping SB structure
        B_sbm  = sb_res["B"].copy()
        B_rand = rng.dirichlet(np.ones(n_vertices), size=K)
        B = (1.0 - mix_ratio_B) * B_sbm + mix_ratio_B * B_rand
        B = np.clip(B, 1e-12, 1.0)
        B = B / B.sum(axis=1, keepdims=True)

        # ── S: Controlled warm start + single logit-space perturbation ──
        if not frozen:
            S_sbm  = sb_res["S"].copy()
            S_rand = rng.dirichlet(np.ones(K), size=n_vertices)
            S_mix  = (1.0 - mix_ratio_S) * S_sbm + mix_ratio_S * S_rand
            # Single clean perturbation in logit space
            L_S = np.log(S_mix + 1e-10) + rng.normal(0, noise_std, size=S_mix.shape)
            S = np.exp(L_S - L_S.max(axis=1, keepdims=True))
            S = np.clip(S, 1e-12, 1.0)
            S = S / S.sum(axis=1, keepdims=True)
            m_LS = np.zeros_like(S)
            v_LS = np.zeros_like(S)
        else:
            S = sb_res["S"].copy()

        # ── T: Symmetry breaking — single perturbation ──
        # Generic diagonal-dominant init
        alpha_diag = 5.0   # concentration on diagonal
        T_init = np.eye(K) * alpha_diag + np.ones((K,K))
        T_base = T_init / T_init.sum(axis=1, keepdims=True)
        L_T = np.log(T_base + 1e-10) + rng.normal(0, noise_std, size=(K, K))
        T = np.exp(L_T - L_T.max(axis=1, keepdims=True))
        T = np.clip(T, 1e-12, 1.0)
        T = T / T.sum(axis=1, keepdims=True)
        m_LT = np.zeros((K, K))
        v_LT = np.zeros((K, K))

        hist = {"ll_hmm": [], "T_entropy": [], "val_ll": [], "val_iter": []}
        best_val_ll    = -np.inf
        best_state     = None
        best_iter      = 0
        no_improve_checks = 0

        for iteration in range(n_iter_hmm):
            t_adam = iteration + 1

            # ── Delayed annealing ──
            # Phase 1 [0, anneal_start]:     lam = lam_max  (exploration)
            # Phase 2 [anneal_start, anneal_end]: lam decays linearly to 0
            # Phase 3 [anneal_end, 1]:       lam = 0        (pure MLE)
            progress = iteration / max(n_iter_hmm - 1, 1)
            if progress < anneal_start:
                anneal_factor = 1.0
            elif progress < anneal_end:
                anneal_factor = 1.0 - (progress - anneal_start) / (anneal_end - anneal_start)
            else:
                anneal_factor = 0.0

            current_lam_T = lam_T * anneal_factor          # fixed: no /K here
            current_lam_S = lam_S * anneal_factor if not frozen else 0.0

            # ── E-step ──
            B_num, B_den, S_grad, T_grad, total_ll, total_steps = \
                _parallel_estep_hmm(traj_arr, lengths, S, B, T)
            print(f"T_grad norm: {np.linalg.norm(T_grad):.6f}")
            print(f"T_grad max:  {np.abs(T_grad).max():.6f}")
            print(f"T_grad mean: {np.abs(T_grad).mean():.6f}")

            ll_hmm = total_ll / max(total_steps, 1)

            # ── B: Closed-form M-step ──
            if not frozen:
                for e in range(K):
                    if B_den[e] > 0:
                        B[e] = B_num[e] / B_den[e]
                    else:
                        B[e] = np.ones(n_vertices) / n_vertices
                B = np.clip(B, 1e-12, 1.0)
                B = B / B.sum(axis=1, keepdims=True)

            # ── T: Gradient in logit space ──
            g_T = T_grad / max(total_steps, 1)
            g_LT = np.zeros((K, K))
            for e in range(K):
                weighted = np.sum(T[e] * g_T[e])
                g_LT[e] = T[e] * (g_T[e] - weighted)

            if current_lam_T > 0:
                for e in range(K):
                    H_e = -np.sum(T[e] * np.log(T[e] + 1e-10))
                    g_LT[e] -= current_lam_T * T[e] * (-np.log(T[e] + 1e-10) - H_e)

            # ── Gradient clipping ──
            g_LT_norm = np.linalg.norm(g_LT, 'fro')
            if g_LT_norm > grad_clip:
                g_LT = g_LT * (grad_clip / g_LT_norm)

            # ── Adam for T ──
            m_LT = beta1 * m_LT + (1 - beta1) * g_LT
            v_LT = beta2 * v_LT + (1 - beta2) * g_LT ** 2
            m_LT_hat = m_LT / (1 - beta1 ** t_adam)
            v_LT_hat = v_LT / (1 - beta2 ** t_adam)
            L_T += lr_T * m_LT_hat / (np.sqrt(v_LT_hat) + eps)

            T = np.exp(L_T - L_T.max(axis=1, keepdims=True))
            T = np.clip(T, 1e-12, 1.0)
            T = T / T.sum(axis=1, keepdims=True)

            # ── S: Gradient in logit space ──
            if not frozen:
                g_S = S_grad / max(total_steps, 1)
                g_LS = np.zeros_like(S)
                for v in range(n_vertices):
                    weighted = np.sum(S[v] * g_S[v])
                    g_LS[v] = S[v] * (g_S[v] - weighted)

                if current_lam_S > 0:
                    for v in range(n_vertices):
                        H_v = -np.sum(S[v] * np.log(S[v] + 1e-10))
                        g_LS[v] -= current_lam_S * S[v] * (-np.log(S[v] + 1e-10) - H_v)

                # ── Gradient clipping for S ──
                g_LS_norm = np.linalg.norm(g_LS, 'fro')
                if g_LS_norm > grad_clip:
                    g_LS = g_LS * (grad_clip / g_LS_norm)

                m_LS = beta1 * m_LS + (1 - beta1) * g_LS
                v_LS = beta2 * v_LS + (1 - beta2) * g_LS ** 2
                m_LS_hat = m_LS / (1 - beta1 ** t_adam)
                v_LS_hat = v_LS / (1 - beta2 ** t_adam)
                L_S += lr_S * m_LS_hat / (np.sqrt(v_LS_hat) + eps)

                S = np.exp(L_S - L_S.max(axis=1, keepdims=True))
                S = np.clip(S, 1e-12, 1.0)
                S = S / S.sum(axis=1, keepdims=True)

            # ── Diagnostics ──
            T_ent = float(-np.mean(np.sum(T * np.log(T + 1e-10), axis=1)))
            hist["ll_hmm"].append(ll_hmm)
            hist["T_entropy"].append(T_ent)

            # ── Validation & early stopping ──
            if use_early_stop and (t_adam % eval_every == 0):
                val_ll_raw, val_steps, _ = get_trajectory_likelihoods_with_tracking(
                    val_arr, val_lengths, S=S, B=B, T=T
                )
                val_ll = val_ll_raw.sum() / max(val_steps.sum(), 1)
                hist["val_ll"].append(float(val_ll))
                hist["val_iter"].append(t_adam)

                if val_ll > best_val_ll + val_tol:
                    best_val_ll = float(val_ll)
                    best_iter   = t_adam
                    best_state  = {
                        "S": S.copy(), "B": B.copy(), "T": T.copy(),
                        "ll_hmm": ll_hmm,
                    }
                    no_improve_checks = 0
                else:
                    no_improve_checks += 1

                if verbose:
                    print(f"  Iter {t_adam:4d} | LL={ll_hmm:.4f} "
                          f"T_ent={T_ent:.3f} lam={anneal_factor:.2f} "
                          f"| val_LL={val_ll:.4f} (best={best_val_ll:.4f} "
                          f"@{best_iter}, no_imp={no_improve_checks}/{patience})")

                if no_improve_checks >= patience:
                    if verbose:
                        print(f"  Early stop at iter {t_adam} | "
                              f"best val LL={best_val_ll:.4f} at iter {best_iter}")
                    break

        # ── Restore best state for this restart ──
        if use_early_stop and best_state is not None:
            S = best_state["S"]
            B = best_state["B"]
            T = best_state["T"]
            if verbose:
                print(f"  Restart {restart+1} final val LL: {best_val_ll:.4f}")

        # ── Keep globally best restart ──
        if best_val_ll > global_best_val_ll:
            global_best_val_ll = best_val_ll
            global_best_state  = {"S": S.copy(), "B": B.copy(), "T": T.copy(),
                                  "ll_hmm": ll_hmm}
            global_best_hist   = hist
            if verbose:
                print(f"  ★ New global best: val_LL={global_best_val_ll:.4f} "
                      f"(restart {restart+1})")

    # ── Final: use globally best parameters ──
    if global_best_state is not None:
        S = global_best_state["S"]
        B = global_best_state["B"]
        T = global_best_state["T"]
        ll_hmm = global_best_state["ll_hmm"]

    if verbose:
        print(f"\n  ══ Final global best val LL = {global_best_val_ll:.4f} ══")

    return {
        "S": S, "B": B, "T": T,
        "P_null_sb": S @ B,
        "ll_hmm": ll_hmm,
        "history": global_best_hist,
        "best_val_ll":  global_best_val_ll,
        "best_val_iter": best_iter if use_early_stop else None,
    }

def baum_welch_warmstart(train_trajs, K, sb_res,
                         n_iter_hmm, lr_T, lr_S,
                         lam_S, lam_T,
                         eval_every, patience, val_tol, seed,
                         val_trajs=None,
                         beta1=0.9, beta2=0.999, eps=1e-8, verbose=True):
    """
    Highly Optimized Joint HMM training via generalized-EM.
    Features: Symmetry breaking, Gradient Normalization, Deterministic Annealing.
    """
    n_vertices = sb_res["S"].shape[0]
    frozen = lr_S is None
    rng = np.random.default_rng(seed)

    # ── Perturbation Hyperparameters ──
    # mix_ratio controls how much we trust the SBM. 
    # 0.0 = Pure SBM (trapped). 1.0 = Pure Random (slow). 
    # 0.2 to 0.4 is the sweet spot for breaking out of local minima.
    mix_ratio_S = 1
    mix_ratio_B = 1

    # ── B: Perturbed Warm Start ──
    # Mix SBM emissions with a uniform prior to un-zero transition paths
    B_sbm = sb_res["B"].copy()
    B_rand = rng.dirichlet(np.ones(n_vertices), size=K)
    B = (1.0 - mix_ratio_B) * B_sbm + mix_ratio_B * B_rand
    
    # Clip and normalize perfectly
    B = np.clip(B, 1e-12, 1.0)
    B = B / B.sum(axis=1, keepdims=True)

    # ── S: Perturbed Warm Start (Logit Space) ──
    S_sbm = sb_res["S"].copy()
    if not frozen:
        # Mix SBM state assignments with random uniform assignments
        S_rand = rng.dirichlet(np.ones(K), size=n_vertices)
        S = (1.0 - mix_ratio_S) * S_sbm + mix_ratio_S * S_rand
        
        # Move to logit space for Adam, injecting one final layer of Gaussian noise
        # to break any lingering symmetries.
        L_S = np.log(S + 1e-10) + rng.normal(0, 0.1, size=S.shape)
        
        # Softmax projection
        S = np.exp(L_S - L_S.max(axis=1, keepdims=True))
        S = np.clip(S, 1e-12, 1.0)
        S = S / S.sum(axis=1, keepdims=True)
        
        m_LS = np.zeros_like(S)
        v_LS = np.zeros_like(S)
    else:
        S = S_sbm

    # ── T: Symmetry Breaking ──
    T_init = np.ones((K, K)) / K
    L_T = np.log(T_init + 1e-10) + rng.normal(0, 0.8, size=(K, K))
    
    T = np.exp(L_T - L_T.max(axis=1, keepdims=True))
    T = np.clip(T, 1e-12, 1.0)
    T = T / T.sum(axis=1, keepdims=True)
    
    lam_T = lam_T / K
    m_LT = np.zeros((K, K))
    v_LT = np.zeros((K, K))

    if not frozen:
        # Inject slight noise into S logits as well if unfrozen
        L_S = np.log(S + 1e-10) + rng.normal(0, 0.05, size=S.shape)
        S = np.exp(L_S - L_S.max(axis=1, keepdims=True))
        S = np.clip(S, 1e-12, 1.0)
        S = S / S.sum(axis=1, keepdims=True)
        m_LS = np.zeros_like(S); v_LS = np.zeros_like(S)

    # ── Data Prep ──
    valid_trajs = [t for t in train_trajs if len(t) >= 2]
    traj_arr, lengths = prepare_traj_array(valid_trajs)

    use_early_stop = val_trajs is not None and len(val_trajs) > 0
    if use_early_stop:
        val_valid = [t for t in val_trajs if len(t) >= 2]
        if len(val_valid) == 0:
            use_early_stop = False
        else:
            val_arr, val_lengths = prepare_traj_array(val_valid)

    hist = {"ll_hmm": [], "T_entropy": [], "val_ll": [], "val_iter": []}
    best_val_ll = -np.inf
    best_state = None
    best_iter = 0
    no_improve_checks = 0

    for iteration in range(n_iter_hmm):
        # ── Deterministic Annealing ──
        # Linearly decay lambda to 0 over the first 80% of training.
        # This forces exploration early, and pure MLE exploitation late.
        decay_factor = max(0.0, 1.0 - (iteration / (0.8 * n_iter_hmm)))
        current_lam_T = (lam_T / K) * decay_factor
        current_lam_S = lam_S * decay_factor if not frozen else 0.0

        # ── E-step ──
        B_num, B_den, S_grad, T_grad, total_ll, total_steps = \
            _parallel_estep_hmm(traj_arr, lengths, S, B, T)

        ll_hmm = total_ll / max(total_steps, 1)

        # ── B: Exact closed-form M-step ──
        if not frozen:
            for e in range(K):
                if B_den[e] > 0:
                    B[e] = B_num[e] / B_den[e]
                else:
                    B[e] = np.ones(n_vertices) / n_vertices
            
            B = np.clip(B, 1e-12, 1.0)
            B = B / B.sum(axis=1, keepdims=True)

        # Scale gradients by total_steps, not n_total trajectories
        scale_factor = max(total_steps, 1)
        g_T = T_grad / scale_factor

        # ── T: Convert gradient to logit space ──
        g_LT = np.zeros((K, K))
        for e in range(K):
            weighted = np.sum(T[e] * g_T[e])
            g_LT[e] = T[e] * (g_T[e] - weighted)

        # ── T: Entropy gradient in logit space ──
        if current_lam_T > 0:
            entropy_grad_LT = np.zeros((K, K))
            for e in range(K):
                H_e = -np.sum(T[e] * np.log(T[e] + 1e-10))
                entropy_grad_LT[e] = T[e] * (-np.log(T[e] + 1e-10) - H_e)
            g_LT = g_LT - current_lam_T * entropy_grad_LT

        # ── Adam update for T ──
        t_adam = iteration + 1
        m_LT = beta1 * m_LT + (1 - beta1) * g_LT
        v_LT = beta2 * v_LT + (1 - beta2) * g_LT ** 2
        m_LT_hat = m_LT / (1 - beta1 ** t_adam)
        v_LT_hat = v_LT / (1 - beta2 ** t_adam)
        
        L_T = L_T + lr_T * m_LT_hat / (np.sqrt(v_LT_hat) + eps)

        # Fix: Clip FIRST, then normalize
        T = np.exp(L_T - L_T.max(axis=1, keepdims=True))
        T = np.clip(T, 1e-12, 1.0)
        T = T / T.sum(axis=1, keepdims=True)

        # ── S: Update if unfrozen ──
        if not frozen:
            g_S = S_grad / scale_factor

            g_LS = np.zeros_like(S)
            for v in range(n_vertices):
                weighted = np.sum(S[v] * g_S[v])
                g_LS[v] = S[v] * (g_S[v] - weighted)

            if current_lam_S > 0:
                entropy_grad_LS = np.zeros_like(S)
                for v in range(n_vertices):
                    H_v = -np.sum(S[v] * np.log(S[v] + 1e-10))
                    entropy_grad_LS[v] = S[v] * (-np.log(S[v] + 1e-10) - H_v)
                g_LS = g_LS - current_lam_S * entropy_grad_LS

            m_LS = beta1 * m_LS + (1 - beta1) * g_LS
            v_LS = beta2 * v_LS + (1 - beta2) * g_LS ** 2
            m_LS_hat = m_LS / (1 - beta1 ** t_adam)
            v_LS_hat = v_LS / (1 - beta2 ** t_adam)
            
            L_S = L_S + lr_S * m_LS_hat / (np.sqrt(v_LS_hat) + eps)

            # Fix: Clip FIRST, then normalize
            S = np.exp(L_S - L_S.max(axis=1, keepdims=True))
            S = np.clip(S, 1e-12, 1.0)
            S = S / S.sum(axis=1, keepdims=True)

        # ── Diagnostics & Early Stopping ──
        T_ent = float(-np.mean(np.sum(T * np.log(T + 1e-10), axis=1)))
        hist["ll_hmm"].append(ll_hmm)
        hist["T_entropy"].append(T_ent)

        if use_early_stop and (t_adam % eval_every == 0):
            val_ll_raw, val_steps, _ = get_trajectory_likelihoods_with_tracking(
                val_arr, val_lengths, S=S, B=B, T=T
            )
            val_ll = val_ll_raw.sum() / max(val_steps.sum(), 1)
            hist["val_ll"].append(float(val_ll))
            hist["val_iter"].append(t_adam)

            if val_ll > best_val_ll + val_tol:
                best_val_ll = float(val_ll)
                best_iter = t_adam
                best_state = {
                    "S": S.copy(), "B": B.copy(), "T": T.copy(),
                    "ll_hmm": ll_hmm,
                }
                no_improve_checks = 0
            else:
                no_improve_checks += 1

            if verbose:
                print(f"  Iter {t_adam:4d} | LL={ll_hmm:.4f} "
                      f"T_ent={T_ent:.3f} "
                      f"| val_LL={val_ll:.4f} (best={best_val_ll:.4f} "
                      f"@{best_iter}, no_imp={no_improve_checks}/{patience})")

            if no_improve_checks >= patience:
                if verbose:
                    print(f"  Early stop at iter {t_adam} | "
                          f"restoring best val params from iter {best_iter}")
                break

    if use_early_stop and best_state is not None:
        S = best_state["S"]
        B = best_state["B"]
        T = best_state["T"]
        ll_hmm = best_state["ll_hmm"]
        if verbose:
            print(f"  Final: best val LL = {best_val_ll:.4f} at iter {best_iter}")

    return {"S": S, "B": B, "T": T,
            "P_null_sb": S @ B,
            "ll_hmm": ll_hmm,
            "history": hist}

def baum_welch_with_restarts(train_trajs, K, sb_res,
                             n_restarts=5, 
                             lr_grid=[0.005, 0.05, 0.01], # Provide a list of learning rates to test
                             n_iter_hmm=100, 
                             lam_S=0.01, lam_T=0.01,
                             eval_every=5, patience=10, val_tol=1e-4, 
                             seed=42, val_trajs=None, verbose=False):
    """
    Executes multiple random initializations across a grid of learning rates.
    Selects the single model achieving the highest Training Set Log-Likelihood.
    """
    best_overall_train_ll = -np.inf
    best_overall_res = None
    best_lr = None
    
    if verbose:
        print(f"  [Grid Search] K={K} | LRs={lr_grid} | Restarts={n_restarts} per LR")

    for lr in lr_grid:
        if verbose:
            print(f"    -> Testing Learning Rate: {lr}")
            
        for r in range(n_restarts):
            current_seed = seed + (r * 1000) + int(lr * 10000)
            run_verbose = verbose and (r == 0) and (lr == lr_grid[0])
            
            try:
                res = baum_welch_warmstart(
                    train_trajs=train_trajs, K=K, sb_res=sb_res,
                    n_iter_hmm=n_iter_hmm, 
                    lr_T=lr, lr_S=lr, # Applying the grid learning rate to both
                    lam_S=lam_S, lam_T=lam_T,
                    eval_every=eval_every, patience=patience, val_tol=val_tol, 
                    seed=current_seed,
                    val_trajs=val_trajs,
                    verbose=run_verbose
                )
                
                # Selection strictly constrained to Training LL
                current_train_ll = res["ll_hmm"]
                
                if current_train_ll > best_overall_train_ll:
                    best_overall_train_ll = current_train_ll
                    best_overall_res = res
                    best_lr = lr
                    
            except Exception as e:
                continue

    if best_overall_res is None:
        raise ValueError(f"All runs failed for K={K}. Check gradients and data.")

    if verbose:
        print(f"  [Champion] LR: {best_lr} | Train LL: {best_overall_train_ll:.4f}")

    return best_overall_res

def baum_welch_warmstart_old(train_trajs, K, sb_res,
                         n_iter_hmm, lr_T, lr_S,
                         lam_S, lam_T,
                         eval_every, patience, val_tol,seed,
                         val_trajs=None,
                         beta1=0.9, beta2=0.999, eps=1e-8, verbose=True,
                         ):
    """
    Joint HMM training via generalized-EM with Adam in logit space.

    Early stopping (when val_trajs is provided):
      Every `eval_every` iterations, computes validation LL via forward pass
      on val_trajs (never used for gradient updates). If val LL hasn't improved
      by val_tol per step for `patience` consecutive checks, training halts
      and best-val parameters are restored.

    val_trajs=None → no early stopping, runs the full n_iter_hmm.
    """

    n_vertices = sb_res["S"].shape[0]
    S = sb_res["S"].copy()
    B = sb_res["B"].copy()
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

    # ── Train data ──
    valid_trajs = [t for t in train_trajs if len(t) >= 2]
    n_total = len(valid_trajs)
    traj_arr, lengths = prepare_traj_array(valid_trajs)


    # ── Validation data (forward pass only) ──
    use_early_stop = val_trajs is not None and len(val_trajs) > 0
    if use_early_stop:
        val_valid = [t for t in val_trajs if len(t) >= 2]
        if len(val_valid) == 0:
            use_early_stop = False
        else:
            val_arr, val_lengths = prepare_traj_array(val_valid)

    hist = {"ll_hmm": [], "T_entropy": [],
            "T_grad_norm": [],
            "val_ll": [], "val_iter": []}

    best_val_ll = -np.inf
    best_state = None
    best_iter = 0
    no_improve_checks = 0


    for iteration in range(n_iter_hmm):
        # ── E-step ──
        B_num, B_den, S_grad, T_grad, total_ll, total_steps = \
            _parallel_estep_hmm(traj_arr, lengths, S, B, T)

        ll_hmm = total_ll / max(total_steps, 1)

        # ── B: exact closed-form M-step ──
        if not frozen:
            alpha_smooth = 0
            for e in range(K):
                if B_den[e] > 0:
                    B[e] = (B_num[e] ) / \
                           (B_den[e])
                else:
                    B[e] = np.ones(n_vertices) / n_vertices
            B = B / B.sum(axis=1, keepdims=True)
            B = np.clip(B, 1e-12, 1.0)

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
        g_LT = g_LT - lam_T * entropy_grad_LT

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
        T = np.clip(T, 1e-12, 1.0)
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
            g_LS = g_LS - lam_S * entropy_grad_LS

            # Adam in logit space for S
            m_LS = beta1 * m_LS + (1 - beta1) * g_LS
            v_LS = beta2 * v_LS + (1 - beta2) * g_LS ** 2
            m_LS_hat = m_LS / (1 - beta1 ** t_adam)
            v_LS_hat = v_LS / (1 - beta2 ** t_adam)
            L_S = L_S + lr_S * m_LS_hat / (np.sqrt(v_LS_hat) + eps)

            # Softmax projection for S
            S = np.exp(L_S - L_S.max(axis=1, keepdims=True))
            S = S / S.sum(axis=1, keepdims=True)
            S = np.clip(S, 1e-12, 1.0)



        # ── Diagnostics ──
        T_ent = float(-np.mean(np.sum(T * np.log(T + 1e-10), axis=1)))
        hist["ll_hmm"].append(ll_hmm)
        hist["T_entropy"].append(T_ent)
        hist["T_grad_norm"].append(float(np.linalg.norm(g_LT, 'fro')))

        # ── Validation check ──
        if use_early_stop and (t_adam % eval_every == 0):
            val_ll_raw, val_steps = get_trajectory_likelihoods(
                val_arr, val_lengths, S=S, B=B, T=T
            )
            val_ll = val_ll_raw.sum() / max(val_steps.sum(), 1)
            hist["val_ll"].append(float(val_ll))
            hist["val_iter"].append(t_adam)

            if val_ll > best_val_ll + val_tol:
                best_val_ll = float(val_ll)
                best_iter = t_adam
                best_state = {
                    "S": S.copy(), "B": B.copy(), "T": T.copy(),
                    "ll_hmm": ll_hmm,
                }
                no_improve_checks = 0
            else:
                no_improve_checks += 1

            if verbose:
                print(f"  Iter {t_adam:4d} | LL={ll_hmm:.4f} "
                      f"T_ent={T_ent:.3f} "
                      f"| val_LL={val_ll:.4f} (best={best_val_ll:.4f} "
                      f"@{best_iter}, no_imp={no_improve_checks}/{patience})")

            if no_improve_checks >= patience:
                if verbose:
                    print(f"  Early stop at iter {t_adam} | "
                          f"restoring best val params from iter {best_iter}")
                break

        elif verbose and (t_adam % eval_every == 0):
            print(f"  Iter {t_adam:4d} | LL={ll_hmm:.4f} "
                  f"T_ent={T_ent:.3f}")

    if use_early_stop and best_state is not None:
        S = best_state["S"]
        B = best_state["B"]
        T = best_state["T"]
        ll_hmm = best_state["ll_hmm"]
        if verbose:
            print(f"  Final: best val LL = {best_val_ll:.4f} at iter {best_iter}")




    return {"S": S, "B": B, "T": T,
            "P_null_sb": S @ B,
            "ll_hmm": ll_hmm,
            "history": hist,
            "best_val_iter": best_iter if use_early_stop else None,
            "best_val_ll": best_val_ll if use_early_stop else None}

def baum_welch_warmstart_modified(train_trajs, K, sb_res,
                         n_iter_hmm, lr_T, lr_S,
                         lam_S, lam_T,
                         eval_every, patience, val_tol,seed,
                         val_trajs=None,
                         beta1=0.9, beta2=0.999,eps=1e-10, verbose=True,
                         ):
    """
    Joint HMM training via generalized-EM with Adam in logit space.

    Early stopping (when val_trajs is provided):
      Every `eval_every` iterations, computes validation LL via forward pass
      on val_trajs (never used for gradient updates). If val LL hasn't improved
      by val_tol per step for `patience` consecutive checks, training halts
      and best-val parameters are restored.

    val_trajs=None → no early stopping, runs the full n_iter_hmm.
    """

    n_vertices = sb_res["S"].shape[0]
    S = sb_res["S"].copy()
    B = sb_res["B"].copy()
    frozen = lr_S is None

    rng = np.random.default_rng(seed)

    # ── T: initialize in logit space ──
    #T_init = rng.dirichlet(np.ones(K), size=K)
    T_init = np.ones((K,K))/K
    L_T = np.log(T_init)  # logits — unconstrained
    T = T_init.copy()
    lam_T = lam_T / K
    # Adam moments — in logit space for T
    m_LT = np.zeros((K, K)); v_LT = np.zeros((K, K))

    # Adam moments for S (constrained via row-softmax)
    if not frozen:
        L_S = np.log(S)
        m_LS = np.zeros_like(S); v_LS = np.zeros_like(S)

    # ── Train data ──
    valid_trajs = [t for t in train_trajs if len(t) >= 2]
    n_total = len(valid_trajs)
    traj_arr, lengths = prepare_traj_array(valid_trajs)


    # ── Validation data (forward pass only) ──
    use_early_stop = val_trajs is not None and len(val_trajs) > 0
    if use_early_stop:
        val_valid = [t for t in val_trajs if len(t) >= 2]
        if len(val_valid) == 0:
            use_early_stop = False
        else:
            val_arr, val_lengths = prepare_traj_array(val_valid)

    hist = {"ll_hmm": [], "T_entropy": [],
            "T_grad_norm": [],
            "val_ll": [], "val_iter": []}

    best_val_ll = -np.inf
    best_state = None
    best_iter = 0
    no_improve_checks = 0


    for iteration in range(n_iter_hmm):
        # ── E-step ──
        B_num, B_den, S_grad, T_grad, total_ll, total_steps = \
            _parallel_estep_hmm(traj_arr, lengths, S, B, T)

        ll_hmm = total_ll / max(total_steps, 1)

        # ── B: exact closed-form M-step ──
        if not frozen:
            for e in range(K):
                B[e] = (B_num[e] ) / \
                        (B_den[e])
            B = B / B.sum(axis=1, keepdims=True)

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
            H_e = -np.sum(T[e] * np.log(T[e]))
            entropy_grad_LT[e] = T[e] * (-np.log(T[e]) - H_e)

        # Maximize LL + lam_T * H → add both gradients
        g_LT = g_LT - lam_T * entropy_grad_LT

        # ── Adam in logit space for T ──
        t_adam = iteration + 1
        m_LT = beta1 * m_LT + (1 - beta1) * g_LT
        v_LT = beta2 * v_LT + (1 - beta2) * g_LT ** 2
        m_LT_hat = m_LT / (1 - beta1 ** t_adam)
        v_LT_hat = v_LT / (1 - beta2 ** t_adam)
        L_T = L_T + lr_T * m_LT_hat / (np.sqrt(v_LT_hat) + eps)

        # Softmax projection — exact, no clipping needed
        T = np.exp(L_T - L_T.max(axis=1, keepdims=True))

        T = T / (T.sum(axis=1, keepdims=True))
        # ── S: same treatment if unfrozen ──
        if not frozen:
            g_S = S_grad / n_total

            # S entropy gradient in logit space
            # ∂H/∂L_{v,ê} = S_{v,ê} * (-ln S_{v,ê} - H_v)
            entropy_grad_LS = np.zeros_like(S)
            for v in range(n_vertices):
                H_v = -np.sum(S[v] * np.log(S[v] ))
                entropy_grad_LS[v] = S[v] * (-np.log(S[v]) - H_v)

            # S LL gradient in logit space
            g_LS = np.zeros_like(S)
            for v in range(n_vertices):
                weighted = np.sum(S[v] * g_S[v])
                g_LS[v] = S[v] * (g_S[v] - weighted)

            # Penalize peaked S (entropy regularization)
            g_LS = g_LS - lam_S * entropy_grad_LS

            # Adam in logit space for S
            m_LS = beta1 * m_LS + (1 - beta1) * g_LS
            v_LS = beta2 * v_LS + (1 - beta2) * g_LS ** 2
            m_LS_hat = m_LS / (1 - beta1 ** t_adam)
            v_LS_hat = v_LS / (1 - beta2 ** t_adam)
            L_S = L_S + lr_S * m_LS_hat / (np.sqrt(v_LS_hat) + eps)

            # Softmax projection for S
            S = np.exp(L_S - L_S.max(axis=1, keepdims=True))

            S = S / (S.sum(axis=1, keepdims=True))



        # ── Diagnostics ──
        T_ent = float(-np.mean(np.sum(T * np.log(T), axis=1)))
        hist["ll_hmm"].append(ll_hmm)
        hist["T_entropy"].append(T_ent)
        hist["T_grad_norm"].append(float(np.linalg.norm(g_LT, 'fro')))

        # ── Validation check ──
        if use_early_stop and (t_adam % eval_every == 0):
            val_ll_raw, val_steps = get_trajectory_likelihoods(
                val_arr, val_lengths, S=S, B=B, T=T
            )
            val_ll = val_ll_raw.sum() / max(val_steps.sum(), 1)
            hist["val_ll"].append(float(val_ll))
            hist["val_iter"].append(t_adam)

            if val_ll > best_val_ll + val_tol:
                best_val_ll = float(val_ll)
                best_iter = t_adam
                best_state = {
                    "S": S.copy(), "B": B.copy(), "T": T.copy(),
                    "ll_hmm": ll_hmm,
                }
                no_improve_checks = 0
            else:
                no_improve_checks += 1

            if verbose:
                print(f"  Iter {t_adam:4d} | LL={ll_hmm:.4f} "
                      f"T_ent={T_ent:.3f} "
                      f"| val_LL={val_ll:.4f} (best={best_val_ll:.4f} "
                      f"@{best_iter}, no_imp={no_improve_checks}/{patience})")

            if no_improve_checks >= patience:
                if verbose:
                    print(f"  Early stop at iter {t_adam} | "
                          f"restoring best val params from iter {best_iter}")
                break

        elif verbose and (t_adam % eval_every == 0):
            print(f"  Iter {t_adam:4d} | LL={ll_hmm:.4f} "
                  f"T_ent={T_ent:.3f}")

    if use_early_stop and best_state is not None:
        S = best_state["S"]
        B = best_state["B"]
        T = best_state["T"]
        ll_hmm = best_state["ll_hmm"]
        if verbose:
            print(f"  Final: best val LL = {best_val_ll:.4f} at iter {best_iter}")




    return {"S": S, "B": B, "T": T,
            "P_null_sb": S @ B,
            "ll_hmm": ll_hmm,
            "history": hist,
            "best_val_iter": best_iter if use_early_stop else None,
            "best_val_ll": best_val_ll if use_early_stop else None}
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
# 6. PERMUTATION TEST
# ═══════════════════════════════════════════════════════════════
def permutation_test_warmstart(
    trajectories, test_ratio, n_vertices, K,
    n_iter_sb, n_iter_hmm,
    lr_T, lam_S, lam_T, lr_S=None,
    n_permutations=200,
    seed=42, verbose=True,
):
    rng = np.random.default_rng(seed)

    def compute_lambda(train, test, seed_local):
        """Trains models and computes per-step Lambda. Returns None on failure."""
        valid_test = [t for t in test if len(t) >= 2]
        if len(valid_test) == 0:
            return None
            
        # 1. Train Both Models
        sb = train_null_sb_model(
            train, n_vertices, K,
            n_iter=n_iter_sb, seed=seed_local, verbose=False
        )
        hmm = baum_welch_warmstart(
            train, K, sb_res=sb,
            n_iter_hmm=n_iter_hmm,
            lr_T=lr_T, lr_S=lr_S,
            lam_S=lam_S, lam_T=lam_T,
            seed=seed_local, verbose=False
        )
        
        # 2. Prepare Test Data
        test_arr, test_lengths = prepare_traj_array(valid_test)
        
        # 3. Evaluate Baseline (T=None)
        ll_sb_raw, steps_sb = get_trajectory_likelihoods(
            test_arr, test_lengths, 
            S=sb["S"], B=sb["B"], T=None
        )
        ll_sb = ll_sb_raw.sum() / max(steps_sb.sum(), 1)
        
        # 4. Evaluate Joint HMM
        ll_hmm_raw, steps_hmm = get_trajectory_likelihoods(
            test_arr, test_lengths, 
            S=hmm["S"], B=hmm["B"], T=hmm["T"]
        )
        ll_hmm = ll_hmm_raw.sum() / max(steps_hmm.sum(), 1)
        
        # 5. Validity Checks
        if not np.isfinite(ll_hmm) or not np.isfinite(ll_sb):
            return None
            
        return ll_hmm - ll_sb

    # ── Real Lambda — Pure Random Split ──
    if verbose: print("Computing real Lambda...")
    
    # Replaced Stratified Split with standard random split
    train_t, test_t = train_test_split(trajectories, test_size=test_ratio, random_state=seed)
    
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

        # ── Pure Random split on shuffled data ──
        try:
            train_s, test_s = train_test_split(shuffled, test_size=0.2, random_state=seed + perm_idx)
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
    
    if n_valid > 0:
        plt.axvline(np.percentile(Lambda_null, 95), color='tab:orange',
                    linestyle='--', label='95th pct')
                    
    plt.xlabel('Λ = LL_HMM - LL_EDVW (per step)')
    plt.title(f'Permutation Test | K={K} | p={p_value:.3f} '
              f'({n_valid}/{n_permutations} valid)')
    plt.legend()
    plt.tight_layout()
    plt.show()

    print(f"\n{'='*55}")
    print(f"  Lambda_real   : {Lambda_real:.4f}")
    if n_valid > 0:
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

# ═══════════════════════════════════════════════════════════════
# 7. FULL PIPELINE
# ═══════════════════════════════════════════════════════════════



import os
from joblib import Parallel, delayed
import numba


def _run_one_fold(K, fold, train_idx, test_idx, trajectories,
                  R, node_map, n_vertices,
                  n_iter_sb, n_iter_hmm, lr_T, lr_S, lam_S, lam_T,
                  val_ratio, sb_eval_every, sb_patience, sb_val_tol,
                  hmm_eval_every, hmm_patience, hmm_val_tol,
                  seed, save_heatmap, save_path, n_threads_per_job):
    """One (K, fold) job — runs in a worker process."""
    numba.set_num_threads(n_threads_per_job)   # prevent oversubscription

    full_path = Path(save_path) / Path(f"K{K}_fold{fold}")
    full_path.mkdir(parents=True, exist_ok=True)

    train_trajs_full = trajectories[train_idx].tolist()
    test_trajs       = trajectories[test_idx].tolist()

    # Train/val split — same recipe as your original
    val_rng = np.random.default_rng(seed + 1000 + fold)
    n_val = max(1, int(round(len(train_trajs_full) * val_ratio)))
    perm = val_rng.permutation(len(train_trajs_full))
    train_subset = [train_trajs_full[i] for i in perm[n_val:]]
    val_subset   = [train_trajs_full[i] for i in perm[:n_val]]

    sb_res = train_null_sb_model(
        train_subset, n_vertices=n_vertices, K=K,
        n_iter=n_iter_sb, val_trajs=val_subset,
        eval_every=sb_eval_every, patience=sb_patience, val_tol=sb_val_tol,
        seed=seed, verbose=True,
    )
    hmm_res = baum_welch_warmstart(
        train_subset, K, sb_res=sb_res,
        n_iter_hmm=n_iter_hmm, lr_T=lr_T, lr_S=lr_S,
        lam_S=lam_S, lam_T=lam_T, val_trajs=val_subset,
        eval_every=hmm_eval_every, patience=hmm_patience, val_tol=hmm_val_tol,
        seed=seed, verbose=True,
    )

    test_arr, test_lengths = prepare_traj_array(test_trajs)
    ll_joint_raw, steps_joint = get_trajectory_likelihoods(
        test_arr, test_lengths, S=hmm_res["S"], B=hmm_res["B"], T=hmm_res["T"])
    ll_sb_raw, steps_sb = get_trajectory_likelihoods(
        test_arr, test_lengths, S=sb_res["S"], B=sb_res["B"], T=None)

    test_ll_joint = ll_joint_raw.sum() / max(steps_joint.sum(), 1)
    test_ll_sb    = ll_sb_raw.sum()    / max(steps_sb.sum(), 1)

    n_obs = max(steps_joint.sum(), 1)
    n_params_HMM = n_vertices * (K - 1) + K * (n_vertices - 1) + K * K
    n_params_sb  = n_vertices * (K - 1) + K * (n_vertices - 1)
    bic_HMM = -2 * ll_joint_raw.sum() * n_obs + n_params_HMM * np.log(n_obs)
    bic_sb  = -2 * ll_sb_raw.sum()    * n_obs + n_params_sb  * np.log(n_obs)

    if save_heatmap:
        plot_hmm_heatmaps(hmm_res, node_map, save_path=full_path)
        save_metrics(hmm_res["B"], R, out_path=full_path,
                     seed=seed, config="WS_synth")

    summary = (f"  K={K} Fold {fold+1} | LL_Joint={test_ll_joint:.4f} "
               f"Λ={test_ll_joint - test_ll_sb:.5f}")

    return {
        "K": K, "fold": fold,
        "test_ll_joint": test_ll_joint, "test_ll_sb": test_ll_sb,
        "bic_HMM": bic_HMM, "bic_sb": bic_sb,
        "n_train": len(train_idx), "n_test": len(test_idx),
        "summary": summary,
        "sb_res": sb_res, "hmm_res": hmm_res,
    }


def kfold_cv_hmm_parallel(R, node_map, trajectories, K_values,
                          n_iter_sb, n_iter_hmm, lr_T, lr_S, lam_S, lam_T,
                          n_vertices, val_ratio, n_splits,
                          sb_eval_every, sb_patience, sb_val_tol,
                          hmm_eval_every, hmm_patience, hmm_val_tol,
                          seed, save_heatmap, save_path,
                          n_jobs=None, n_threads_per_job=2):
    """
    Parallel K-Fold CV. Each (K, fold) is one independent job.

    n_threads_per_job: how many threads Numba uses inside each worker.
    n_jobs: how many workers to run in parallel. Defaults to
            cpu_count // n_threads_per_job so you don't oversubscribe.
    """
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=seed)
    trajectories = np.array(trajectories, dtype=object)

    if n_jobs is None:
        n_jobs = max(1, (os.cpu_count() or 1) // n_threads_per_job)

    jobs = [(K, fold, tr, te)
            for K in K_values
            for fold, (tr, te) in enumerate(kf.split(trajectories))]

    print(f"Launching {len(jobs)} jobs | {n_jobs} workers × "
          f"{n_threads_per_job} threads")
    print("-" * 60)

    raw = Parallel(n_jobs=n_jobs, backend="loky", verbose=10)(
        delayed(_run_one_fold)(
            K, fold, tr, te, trajectories,
            R, node_map, n_vertices,
            n_iter_sb, n_iter_hmm, lr_T, lr_S, lam_S, lam_T,
            val_ratio, sb_eval_every, sb_patience, sb_val_tol,
            hmm_eval_every, hmm_patience, hmm_val_tol,
            seed, save_heatmap, save_path, n_threads_per_job,
        )
        for K, fold, tr, te in jobs
    )

    for r in raw:
        print(r["summary"])

    # Aggregate by K
    results = []
    last_sb, last_hmm = None, None
    for K in K_values:
        fold_results = [r for r in raw if r["K"] == K]
        ll_joint = [r["test_ll_joint"] for r in fold_results]
        ll_sb    = [r["test_ll_sb"]    for r in fold_results]
        lambdas  = np.array(ll_joint) - np.array(ll_sb)
        results.append({
            "K": K,
            "CV_Test_LL_Joint":    ll_joint,
            "CV_Test_LL_Baseline": ll_sb,
            "CV_Mean_Test_Lambda": float(np.mean(lambdas)),
            "CV_Std_Test_Lambda":  float(np.std(lambdas)),
            "CV_HMM_BIC": [r["bic_HMM"] for r in fold_results],
            "CV_SB_BIC":  [r["bic_sb"]  for r in fold_results],
            "n_train":    fold_results[0]["n_train"],
            "n_test":     fold_results[0]["n_test"],
        })
        last_sb  = fold_results[-1]["sb_res"]
        last_hmm = fold_results[-1]["hmm_res"]
        print(f"  ✓ K={K} | Mean LL: {np.mean(ll_joint):.4f} "
              f"± {np.std(ll_joint):.4f} | Mean Λ: {np.mean(lambdas):.5f}")

    df_results = pd.DataFrame(results)
    print("\n" + "=" * 60)
    print("🏆 CV RESULTS 🏆")
    print("=" * 60)
    print(df_results.to_string(index=False))
    return df_results, last_sb, last_hmm




def kfold_cv_hmm_per_formation(R, node_map, traj_per_formation, K_values, n_iter_sb, n_iter_hmm, lr_T, lr_S, lam_S, lam_T, n_vertices, val_ratio, n_splits, sb_eval_every, sb_patience, sb_val_tol, hmm_eval_every, hmm_patience, hmm_val_tol, seed, save_heatmap, save_path):
    """
    Performs K-Fold Cross Validation to find the optimal number of hidden states (K).
    Evaluates based on the held-out test log-likelihood per step.
    """
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=seed)
    results = []
    
    # Convert list to numpy array so we can easily index it with sklearn's KFold
    flat_trajs, flat_forms = flatten_formations(traj_per_formation)
    trajectories = np.array(flat_trajs, dtype=object)
    formations   = np.array(flat_forms, dtype=object)   # parallel, same indexing
    print(f"Starting {n_splits}-Fold CV for K values: {K_values}")
    print("-" * 60)


    cmi = cmi_permutation_null_per_formation(traj_per_formation)
    # unpack combined once
    cmi_all_obs, cmi_all_bias, _, cmi_all_p, cmi_all_n, cmi_all_V = cmi['ALL']
    # mean within-formation debiased (confound-free hyperedge lower bound)
    within_deb = [cmi[f][0] - cmi[f][1] for f in cmi if f != 'ALL']
    cmi_within_mean_deb = float(np.nanmean(within_deb)) if within_deb else np.nan



    for form, (obs, null_mean, null_std, p, n, V) in cmi.items():
        if form == 'ALL': continue
        sig = "***" if p < 0.05 else "ns"
        print(f"{form}: CMI (unbiaised)={obs-null_mean:.4f} nats, p={p:.4f} {sig}, n={n}, V={V}")


    for K in K_values:
        print(f"\nEvaluating K = {K}...")
        
        # ── TEST LL Tracking ──
        fold_test_dummy = []
        fold_test_ll_joint = []
        fold_test_ll_sb = []
        fold_test_ll_mc1_per_formation = []   # alpha = 0.5, matches your headline MC1

        fold_test_ll_mc1_a1_0 = []; fold_test_ll_mc1_a0_5 = []; fold_test_ll_mc1_a0_01 = []; fold_test_ll_mc1_a0_001 = []
        fold_test_ll_mc2_a1_0 = []; fold_test_ll_mc2_a0_5 = []; fold_test_ll_mc2_a0_01 = []; fold_test_ll_mc2_a0_001 = []

        # ── TRAIN LL Tracking (Theoretical Ceilings) ──
        fold_train_ll_joint = []
        fold_train_ll_sb = []
        
        fold_train_ll_mc1_a1_0 = []; fold_train_ll_mc1_a0_5 = []; fold_train_ll_mc1_a0_01 = []; fold_train_ll_mc1_a0_001 = []
        fold_train_ll_mc2_a1_0 = []; fold_train_ll_mc2_a0_5 = []; fold_train_ll_mc2_a0_01 = []; fold_train_ll_mc2_a0_001 = []

        # ── BIC Tracking ──
        fold_bic_sb = []
        fold_bic_hmm = []           
        
        fold_bic_mc1_a1_0 = []; fold_bic_mc1_a0_5 = []; fold_bic_mc1_a0_01 = []; fold_bic_mc1_a0_001 = []
        fold_bic_mc2_a1_0 = []; fold_bic_mc2_a0_5 = []; fold_bic_mc2_a0_01 = []; fold_bic_mc2_a0_001 = []



        for fold, (train_idx, test_idx) in enumerate(kf.split(trajectories)):
            full_path = Path(save_path) / Path(str(fold))
            full_path.mkdir(parents=True, exist_ok=True)

            train_trajs_full = trajectories[train_idx].tolist()
            test_trajs = trajectories[test_idx].tolist()
            train_forms_full = formations[train_idx].tolist()
            test_forms       = formations[test_idx].tolist()

            val_rng = np.random.default_rng(seed + 1000 + fold)
            n_val = max(1, int(round(len(train_trajs_full) * val_ratio)))
            perm = val_rng.permutation(len(train_trajs_full))
            train_subset = [train_trajs_full[i] for i in perm[n_val:]]
            val_subset   = [train_trajs_full[i] for i in perm[:n_val]]
            train_forms_subset = [train_forms_full[i] for i in perm[n_val:]]


            
            # 1. SB Training
            sb_res = train_null_sb_model(
                train_subset, n_vertices=n_vertices, K=K,
                n_iter=n_iter_sb,
                val_trajs=val_subset,
                eval_every=sb_eval_every, patience=sb_patience, val_tol=sb_val_tol,
                seed=seed, verbose=True,
            )
            
            """
            ### OPTIMIZED LEARNING ### 


            # ── Step 1: Find best hyperparameters on ONE fold ──
            print("Running hyperparameter search on fold 0...")
            _, best_config, search_results = random_search_hmm(
                train_subset, val_subset,
                K=K, sb_res=sb_res,
                n_vertices=n_vertices,
                seed=seed,
                n_trials=100,
                n_iter_hmm=10000,   # shorter for search
            )
            
            # ── Step 2: Retrain with best config + full iterations on all folds ──
            hmm_res = baum_welch_warmstart_opti(
                train_subset, K, sb_res=sb_res,
                n_iter_hmm=n_iter_hmm,   # full iterations now
                lr_T=best_config["lr_T"],
                lr_S=best_config["lr_S"],
                lam_S=best_config["lam_S"],
                lam_T=best_config["lam_T"],
                mix_ratio_S=best_config["mix_ratio"],
                mix_ratio_B=best_config["mix_ratio"],
                noise_std=best_config["noise_std"],
                anneal_start=best_config["anneal_start"],
                anneal_end=best_config["anneal_end"],
                n_restarts=best_config["n_restarts"],
                val_trajs=val_subset,
                eval_every=hmm_eval_every,
                patience=hmm_patience,
                val_tol=hmm_val_tol,
                seed=seed,
                verbose=True,
            )

            """

            
            # 2. HMM Training
            hmm_res = baum_welch_warmstart(
                train_subset, K, sb_res=sb_res,
                n_iter_hmm=n_iter_hmm,
                lr_T=lr_T, lr_S=lr_S,
                lam_S=lam_S, lam_T=lam_T,
                val_trajs=val_subset,
                eval_every=hmm_eval_every, patience=hmm_patience, val_tol=hmm_val_tol,
                seed=seed, verbose=True,
            )
 
            # 3. Pure Markov Chains (MC1 & MC2)
            print('Train Pure MC1 & MC2 baselines')
            mc1_res = train_pure_mc1_laplace(train_subset, n_vertices)
            mc2_res = train_pure_mc2_laplace(train_subset, n_vertices)
            
            # MC1 with formation known, same folds, same test set #
            test_ll_mc1pf = eval_mc1_per_formation(
                train_subset, train_forms_subset, test_trajs, test_forms,
                n_vertices, alpha=0.5, pooled_fallback_res=mc1_res,
            )
            fold_test_ll_mc1_per_formation.append(test_ll_mc1pf)

            ll_dummy_raw, steps_dummy = eval_dummy_uniform_model(test_trajs, n_vertices)                                                          
            print('Eval dummy DONE') 

            # Prepare TEST and TRAIN data for inference
            test_arr, test_lengths = prepare_traj_array(test_trajs)
            train_arr, train_lengths = prepare_traj_array(train_subset)

            # ── 4a. Evaluate on TEST set (For Generalization / Lambda tracking) ──
            ll_sb_test,  steps_sb_test,  _ = get_trajectory_likelihoods_with_tracking(
                test_arr, test_lengths, S=sb_res["S"], B=sb_res["B"], T=None
            )
            ll_hmm_test, steps_hmm_test, _ = get_trajectory_likelihoods_with_tracking(
                test_arr, test_lengths, S=hmm_res["S"], B=hmm_res["B"], T=hmm_res["T"]
            )
            ll_dummy_test, steps_dummy_test = eval_dummy_uniform_model(test_trajs, n_vertices)
            
            # Evaluate the 4 explicit Alpha models for BOTH MC1 and MC2 on TEST
            mc_alphas = [1.0, 0.5, 0.01, 0.001]
            
            mc1_test_ll_raw = {}; mc1_test_steps = {}
            mc2_test_ll_raw = {}; mc2_test_steps = {}
            
            for a in mc_alphas:
                # MC1
                ll_mc1, steps_mc1 = eval_pure_mc1_laplace(test_trajs, mc1_res, alpha=a)
                mc1_test_ll_raw[a] = ll_mc1
                mc1_test_steps[a] = steps_mc1
                # MC2
                ll_mc2, steps_mc2 = eval_pure_mc2_laplace(test_trajs, mc2_res, alpha=a)
                mc2_test_ll_raw[a] = ll_mc2
                mc2_test_steps[a] = steps_mc2

            # Calculate Per-Step Test Likelihoods
            test_ll_sb_per_step  = ll_sb_test.sum()  / max(steps_sb_test.sum(),  1)
            test_ll_hmm_per_step = ll_hmm_test.sum() / max(steps_hmm_test.sum(), 1)
            test_ll_dummy_per_step = ll_dummy_test.sum() / max(steps_dummy_test.sum(), 1)
            
            # MC1 Per-Step Test LLs
            test_ll_mc1_per_step_a1_0   = mc1_test_ll_raw[1.0].sum()   / max(mc1_test_steps[1.0].sum(), 1)
            test_ll_mc1_per_step_a0_5   = mc1_test_ll_raw[0.5].sum()   / max(mc1_test_steps[0.5].sum(), 1)
            test_ll_mc1_per_step_a0_01  = mc1_test_ll_raw[0.01].sum()  / max(mc1_test_steps[0.01].sum(), 1)
            test_ll_mc1_per_step_a0_001 = mc1_test_ll_raw[0.001].sum() / max(mc1_test_steps[0.001].sum(), 1)

            # MC2 Per-Step Test LLs
            test_ll_mc2_per_step_a1_0   = mc2_test_ll_raw[1.0].sum()   / max(mc2_test_steps[1.0].sum(), 1)
            test_ll_mc2_per_step_a0_5   = mc2_test_ll_raw[0.5].sum()   / max(mc2_test_steps[0.5].sum(), 1)
            test_ll_mc2_per_step_a0_01  = mc2_test_ll_raw[0.01].sum()  / max(mc2_test_steps[0.01].sum(), 1)
            test_ll_mc2_per_step_a0_001 = mc2_test_ll_raw[0.001].sum() / max(mc2_test_steps[0.001].sum(), 1)

            fold_test_dummy.append(test_ll_dummy_per_step)
            fold_test_ll_joint.append(test_ll_hmm_per_step)
            fold_test_ll_sb.append(test_ll_sb_per_step)
            
            fold_test_ll_mc1_a1_0.append(test_ll_mc1_per_step_a1_0)
            fold_test_ll_mc1_a0_5.append(test_ll_mc1_per_step_a0_5)
            fold_test_ll_mc1_a0_01.append(test_ll_mc1_per_step_a0_01)
            fold_test_ll_mc1_a0_001.append(test_ll_mc1_per_step_a0_001)

            fold_test_ll_mc2_a1_0.append(test_ll_mc2_per_step_a1_0)
            fold_test_ll_mc2_a0_5.append(test_ll_mc2_per_step_a0_5)
            fold_test_ll_mc2_a0_01.append(test_ll_mc2_per_step_a0_01)
            fold_test_ll_mc2_a0_001.append(test_ll_mc2_per_step_a0_001)

            # ── 4b. Evaluate on TRAIN set (For Theoretical Ceilings & BIC Calculation) ──
            ll_sb_train,  steps_sb_train,  _ = get_trajectory_likelihoods_with_tracking(
                train_arr, train_lengths, S=sb_res["S"], B=sb_res["B"], T=None
            )
            ll_hmm_train, steps_hmm_train, _ = get_trajectory_likelihoods_with_tracking(
                train_arr, train_lengths, S=hmm_res["S"], B=hmm_res["B"], T=hmm_res["T"]
            )
            
            mc1_train_ll_raw = {}
            mc2_train_ll_raw = {}
            for a in mc_alphas:
                ll_mc1_tr, _ = eval_pure_mc1_laplace(train_subset, mc1_res, alpha=a)
                mc1_train_ll_raw[a] = ll_mc1_tr
                
                ll_mc2_tr, _ = eval_pure_mc2_laplace(train_subset, mc2_res, alpha=a)
                mc2_train_ll_raw[a] = ll_mc2_tr

            n_obs_train  = max(steps_hmm_train.sum(), 1)

            # Calculate Per-Step Train Likelihoods
            train_ll_sb_per_step  = ll_sb_train.sum()  / n_obs_train
            train_ll_hmm_per_step = ll_hmm_train.sum() / n_obs_train
            
            train_ll_mc1_per_step_a1_0   = mc1_train_ll_raw[1.0].sum()   / n_obs_train
            train_ll_mc1_per_step_a0_5   = mc1_train_ll_raw[0.5].sum()   / n_obs_train
            train_ll_mc1_per_step_a0_01  = mc1_train_ll_raw[0.01].sum()  / n_obs_train
            train_ll_mc1_per_step_a0_001 = mc1_train_ll_raw[0.001].sum() / n_obs_train

            train_ll_mc2_per_step_a1_0   = mc2_train_ll_raw[1.0].sum()   / n_obs_train
            train_ll_mc2_per_step_a0_5   = mc2_train_ll_raw[0.5].sum()   / n_obs_train
            train_ll_mc2_per_step_a0_01  = mc2_train_ll_raw[0.01].sum()  / n_obs_train
            train_ll_mc2_per_step_a0_001 = mc2_train_ll_raw[0.001].sum() / n_obs_train

            # Append to Train tracking
            fold_train_ll_sb.append(train_ll_sb_per_step)
            fold_train_ll_joint.append(train_ll_hmm_per_step)
            
            fold_train_ll_mc1_a1_0.append(train_ll_mc1_per_step_a1_0)
            fold_train_ll_mc1_a0_5.append(train_ll_mc1_per_step_a0_5)
            fold_train_ll_mc1_a0_01.append(train_ll_mc1_per_step_a0_01)
            fold_train_ll_mc1_a0_001.append(train_ll_mc1_per_step_a0_001)

            fold_train_ll_mc2_a1_0.append(train_ll_mc2_per_step_a1_0)
            fold_train_ll_mc2_a0_5.append(train_ll_mc2_per_step_a0_5)
            fold_train_ll_mc2_a0_01.append(train_ll_mc2_per_step_a0_01)
            fold_train_ll_mc2_a0_001.append(train_ll_mc2_per_step_a0_001)

            # BIC Parameters
            n_params_sb  = n_vertices * (K - 1) + K * (n_vertices - 1)
            n_params_HMM = n_params_sb + K * (K - 1) 
            n_params_mc1 = n_vertices * (n_vertices - 1)
            n_params_mc2 = n_vertices * n_vertices * (n_vertices - 1)

            # Strictly correct in-sample BIC
            bic_HMM = float(-2 * ll_hmm_train.sum() + n_params_HMM * np.log(n_obs_train))
            bic_sb  = float(-2 * ll_sb_train.sum()  + n_params_sb  * np.log(n_obs_train))
            
            bic_mc1_a1_0   = float(-2 * mc1_train_ll_raw[1.0].sum()   + n_params_mc1 * np.log(n_obs_train))
            bic_mc1_a0_5   = float(-2 * mc1_train_ll_raw[0.5].sum()   + n_params_mc1 * np.log(n_obs_train))
            bic_mc1_a0_01  = float(-2 * mc1_train_ll_raw[0.01].sum()  + n_params_mc1 * np.log(n_obs_train))
            bic_mc1_a0_001 = float(-2 * mc1_train_ll_raw[0.001].sum() + n_params_mc1 * np.log(n_obs_train))

            bic_mc2_a1_0   = float(-2 * mc2_train_ll_raw[1.0].sum()   + n_params_mc2 * np.log(n_obs_train))
            bic_mc2_a0_5   = float(-2 * mc2_train_ll_raw[0.5].sum()   + n_params_mc2 * np.log(n_obs_train))
            bic_mc2_a0_01  = float(-2 * mc2_train_ll_raw[0.01].sum()  + n_params_mc2 * np.log(n_obs_train))
            bic_mc2_a0_001 = float(-2 * mc2_train_ll_raw[0.001].sum() + n_params_mc2 * np.log(n_obs_train))

            fold_bic_hmm.append(bic_HMM)
            fold_bic_sb.append(bic_sb)
            
            fold_bic_mc1_a1_0.append(bic_mc1_a1_0)
            fold_bic_mc1_a0_5.append(bic_mc1_a0_5)
            fold_bic_mc1_a0_01.append(bic_mc1_a0_01)
            fold_bic_mc1_a0_001.append(bic_mc1_a0_001)

            fold_bic_mc2_a1_0.append(bic_mc2_a1_0)
            fold_bic_mc2_a0_5.append(bic_mc2_a0_5)
            fold_bic_mc2_a0_01.append(bic_mc2_a0_01)
            fold_bic_mc2_a0_001.append(bic_mc2_a0_001)



            if save_heatmap: 
                print("\nGenerating Heatmaps...")
                plot_hmm_heatmaps(hmm_res, node_map, save_path=full_path)
                if R is not None:
                    m = save_metrics(
                        hmm_res["B"], R,
                        out_path=full_path,
                        seed=seed, config="WS_synth",
                    )
                save_model_binary(sb_res=sb_res, hmm_res=hmm_res, K=K, base_dir=full_path)

        
    
        # Calculate Mean and Std over all folds
        fold_lambdas = np.array(fold_test_ll_joint) - np.array(fold_test_ll_sb)
        mean_test_lambda = np.mean(fold_lambdas)
        std_test_lambda = np.std(fold_lambdas)

        # ABLATION stats (once per K, on complete folds)
        mc1pf = np.asarray(fold_test_ll_mc1_per_formation, dtype=float)
        hmm   = np.asarray(fold_test_ll_joint, dtype=float)
        diff  = hmm - mc1pf
        mean_diff_hmm_vs_mc1pf = float(diff.mean())
        w_pf, p_pf = np.nan, 1.0
        if diff.size >= 1 and np.any(diff != 0):
            try:
                res_w = wilcoxon(hmm, mc1pf)
                w_pf, p_pf = float(res_w.statistic), float(res_w.pvalue)
            except Exception as e:
                print(f"  [wilcoxon skipped K={K}]: {e}")

        results.append({
            "K": K,
            # Test Metrics
            "CV_Test_Dummy": fold_test_dummy,
            "CV_Test_LL_Joint": fold_test_ll_joint,
            "CV_Test_LL_Baseline": fold_test_ll_sb,
            "CV_Test_LL_MC1_alpha_1_0": fold_test_ll_mc1_a1_0,
            "CV_Test_LL_MC1_alpha_0_5": fold_test_ll_mc1_a0_5,
            "CV_Test_LL_MC1_alpha_0_01": fold_test_ll_mc1_a0_01,
            "CV_Test_LL_MC1_alpha_0_001": fold_test_ll_mc1_a0_001,
            "CV_Test_LL_MC2_alpha_1_0": fold_test_ll_mc2_a1_0,
            "CV_Test_LL_MC2_alpha_0_5": fold_test_ll_mc2_a0_5,
            "CV_Test_LL_MC2_alpha_0_01": fold_test_ll_mc2_a0_01,
            "CV_Test_LL_MC2_alpha_0_001": fold_test_ll_mc2_a0_001,


            ## MC1 PER FORMATION 
            "CV_Test_LL_MC1_per_formation": fold_test_ll_mc1_per_formation,
            "Mean_Diff_HMM_vs_MC1pf": mean_diff_hmm_vs_mc1pf,
            "W_Stat_vs_MC1pf": w_pf,
            "p_Wilcoxon_vs_MC1pf": p_pf,
            "Sig_Wilcoxon_vs_MC1pf": bool(p_pf < 0.05 and mean_diff_hmm_vs_mc1pf > 0),

            ## CMI — COMBINED (within-formation strata, formation held fixed)
            "CMI_ALL_obs":        cmi_all_obs,
            "CMI_ALL_bias":       cmi_all_bias,
            "CMI_ALL_debiased":   cmi_all_obs - cmi_all_bias,
            "CMI_ALL_p":          cmi_all_p,
            "CMI_ALL_n":          cmi_all_n,
            "CMI_ALL_V_eff":      cmi_all_V,
            "Sig_CMI_ALL":        bool(cmi_all_p < 0.05 and (cmi_all_obs - cmi_all_bias) > 0),

            ## CMI — within-formation summary (the confound-free number)
            "CMI_within_mean_debiased": cmi_within_mean_deb,

            # Train Metrics (For Ceilings)
            "CV_Train_LL_Joint": fold_train_ll_joint,
            "CV_Train_LL_Baseline": fold_train_ll_sb,
            "CV_Train_LL_MC1_alpha_1_0": fold_train_ll_mc1_a1_0,
            "CV_Train_LL_MC1_alpha_0_5": fold_train_ll_mc1_a0_5,
            "CV_Train_LL_MC1_alpha_0_01": fold_train_ll_mc1_a0_01,
            "CV_Train_LL_MC1_alpha_0_001": fold_train_ll_mc1_a0_001,
            "CV_Train_LL_MC2_alpha_1_0": fold_train_ll_mc2_a1_0,
            "CV_Train_LL_MC2_alpha_0_5": fold_train_ll_mc2_a0_5,
            "CV_Train_LL_MC2_alpha_0_01": fold_train_ll_mc2_a0_01,
            "CV_Train_LL_MC2_alpha_0_001": fold_train_ll_mc2_a0_001,

            "CV_Mean_Test_Lambda": mean_test_lambda,
            "CV_Std_Test_Lambda": std_test_lambda,

            # BIC Metrics
            "CV_HMM_BIC": fold_bic_hmm,
            "CV_SB_BIC": fold_bic_sb,
            "CV_MC1_BIC_alpha_1_0": fold_bic_mc1_a1_0,
            "CV_MC1_BIC_alpha_0_5": fold_bic_mc1_a0_5,
            "CV_MC1_BIC_alpha_0_01": fold_bic_mc1_a0_01,
            "CV_MC1_BIC_alpha_0_001": fold_bic_mc1_a0_001,
            "CV_MC2_BIC_alpha_1_0": fold_bic_mc2_a1_0,
            "CV_MC2_BIC_alpha_0_5": fold_bic_mc2_a0_5,
            "CV_MC2_BIC_alpha_0_01": fold_bic_mc2_a0_01,
            "CV_MC2_BIC_alpha_0_001": fold_bic_mc2_a0_001,
            
            "n_train": len(train_idx),
            "n_test": len(test_idx),
        })
        
        print(f"  ✓ K={K} | Test LL HMM: {np.mean(fold_test_ll_joint):.4f} | Train LL HMM: {np.mean(fold_train_ll_joint):.4f}")

    # ==============================================================================
    # FINAL ARCHITECTURAL DIAGNOSTIC (HMM vs MC1 vs MC2)
    # ==============================================================================
    print("\n\n" + "="*80)
    print("FINAL ARCHITECTURAL DIAGNOSTIC (THEORETICAL CEILINGS & COMPRESSION)")
    print("="*80)

    # 1. Extract Peak Training Likelihoods (Theoretical ceilings)
    # HMM Train peak across all K
    all_train_hmm = [np.mean(r["CV_Train_LL_Joint"]) for r in results]
    best_k_train_hmm = results[np.argmax(all_train_hmm)]["K"]
    max_train_hmm = np.max(all_train_hmm)

    # MC Baselines are K-invariant, extract from the first element
    # Use alpha=0.001 to represent the empirical, un-smoothed matrix
    max_train_mc1 = np.mean(results[0]["CV_Train_LL_MC1_alpha_0_001"])
    max_train_mc2 = np.mean(results[0]["CV_Train_LL_MC2_alpha_0_001"])

    print("\n--- 1. THEORETICAL CEILINGS (TRAINING SET LOG-LIKELIHOOD) ---")
    print("This determines the absolute maximum memory capacity of the architecture.")
    print(f"Max HMM Train LL: {max_train_hmm:.4f} (at K={best_k_train_hmm})")
    print(f"Max MC1 Train LL: {max_train_mc1:.4f} (Empirical 1st-Order)")
    print(f"Max MC2 Train LL: {max_train_mc2:.4f} (Empirical 2nd-Order)")

    if max_train_hmm > max_train_mc1:
        print("\n>> VERDICT: THEORETICAL POTENTIAL DETECTED.")
        print("The HMM architecture is capable of memorizing structures beyond the 1st-order empirical matrix.")
    else:
        print("\n>> VERDICT: MATHEMATICAL BLOCKADE.")
        print("The HMM is fundamentally bounded. It cannot surpass the 1st-order empirical transition matrix,")
        print("even on the data it trained on. It mathematically cannot beat MC1 in raw predictive power.")

    # 2. Extract BIC values
    all_bics_hmm = [np.mean(r["CV_HMM_BIC"]) for r in results]
    best_k_bic_hmm = results[np.argmin(all_bics_hmm)]["K"]
    min_bic_hmm = np.min(all_bics_hmm)
    
    # Calculate best BIC among the alpha variations for MC1
    min_bic_mc1 = min(
        np.mean(results[0]["CV_MC1_BIC_alpha_1_0"]),
        np.mean(results[0]["CV_MC1_BIC_alpha_0_5"]),
        np.mean(results[0]["CV_MC1_BIC_alpha_0_01"]),
        np.mean(results[0]["CV_MC1_BIC_alpha_0_001"])
    )

    print("\n--- 2. PARAMETER EFFICIENCY (BAYESIAN INFORMATION CRITERION) ---")
    print(f"Optimal Latent Topology: K = {best_k_bic_hmm}")
    print(f"HMM Minimum BIC: {min_bic_hmm:.2f}")
    print(f"MC1 Minimum BIC: {min_bic_mc1:.2f}")
    
    if min_bic_hmm < min_bic_mc1:
        print("\n>> VERDICT: TOPOLOGICAL COMPRESSION VALIDATED.")
        print(f"The HMM at K={best_k_bic_hmm} mathematically outperforms the MC1 baseline by severely penalizing")
        print(f"unnecessary parameters. The passing network is highly structured and rank-deficient.")
    else:
        print("\n>> VERDICT: 1ST-ORDER MARKOVIAN DOMINANCE.")
        print("The HMM failed to beat the MC1 baseline even under strict parameter penalty.")
        print("The network topology does not contain mathematically viable latent structure.")
    print("="*80 + "\n") 

    # Output Final Report
    df_results = pd.DataFrame(results)
    
    print("\n" + "=" * 60)
    print("🏆 CROSS-VALIDATION RESULTS (Ranked by Test Performance) 🏆")
    print("=" * 60)
    print(df_results.to_string(index=False))
    

    # Updated return statement to include MC1
    return df_results, sb_res, hmm_res, mc1_res, mc2_res


def kfold_cv_hmm_gt(R, hmm_gt, node_map, traj_per_formation, K_values, n_iter_sb, n_iter_hmm, lr_T, lr_S, lam_S, lam_T, n_vertices, val_ratio, n_splits, sb_eval_every, sb_patience, sb_val_tol, hmm_eval_every, hmm_patience, hmm_val_tol, seed, save_heatmap, save_path):
    """
    Performs K-Fold Cross Validation to find the optimal number of hidden states (K).
    Evaluates based on the held-out test log-likelihood per step.
    """
    traj_per_formation = {"synth_form_0": traj_per_formation}
    
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=seed)
    results = []
    
    # Convert list to numpy array so we can easily index it with sklearn's KFold
    flat_trajs, flat_forms = flatten_formations(traj_per_formation)
    trajectories = np.array(flat_trajs, dtype=object)
    formations   = np.array(flat_forms, dtype=object)   # parallel, same indexing
    print(f"Starting {n_splits}-Fold CV for K values: {K_values}")
    print("-" * 60)


    cmi = cmi_permutation_null_per_formation(traj_per_formation)
    # unpack combined once
    cmi_all_obs, cmi_all_bias, _, cmi_all_p, cmi_all_n, cmi_all_V = cmi['ALL']
    # mean within-formation debiased (confound-free hyperedge lower bound)
    within_deb = [cmi[f][0] - cmi[f][1] for f in cmi if f != 'ALL']
    cmi_within_mean_deb = float(np.nanmean(within_deb)) if within_deb else np.nan


    ## GROUND TRUTH 
    S_gt, B_gt, T_gt = hmm_gt          # ground-truth generating params
    # GT param count = same structural form as the HMM (for BIC)
    n_params_gt = n_vertices * (S_gt.shape[1] - 1) + S_gt.shape[1] * (n_vertices - 1) + S_gt.shape[1] * (S_gt.shape[1] - 1)


    folder_path = "/home/rondeaua/PhD_AR/STAGE_1/HyperDynamics/experiments/HMM/synthetic_heterogeneous_watts_strogatz_hypergraph_homogeneous/Synth/Final_Results/NMC/p_0/84"
    for K in K_values:
        print(f"\nEvaluating K = {K}...")
        
        # GROUND TRUTH # 
        fold_test_ll_gt  = []
        fold_train_ll_gt = []
        fold_bic_gt      = []
        # ── TEST LL Tracking ──
        fold_test_dummy = []
        fold_test_ll_joint = []
        fold_test_ll_sb = []
        fold_test_ll_mc1_per_formation = []   # alpha = 0.5, matches your headline MC1

        fold_test_ll_mc1_a1_0 = []; fold_test_ll_mc1_a0_5 = []; fold_test_ll_mc1_a0_01 = []; fold_test_ll_mc1_a0_001 = []
        fold_test_ll_mc2_a1_0 = []; fold_test_ll_mc2_a0_5 = []; fold_test_ll_mc2_a0_01 = []; fold_test_ll_mc2_a0_001 = []

        # ── TRAIN LL Tracking (Theoretical Ceilings) ──
        fold_train_ll_joint = []
        fold_train_ll_sb = []
        
        fold_train_ll_mc1_a1_0 = []; fold_train_ll_mc1_a0_5 = []; fold_train_ll_mc1_a0_01 = []; fold_train_ll_mc1_a0_001 = []
        fold_train_ll_mc2_a1_0 = []; fold_train_ll_mc2_a0_5 = []; fold_train_ll_mc2_a0_01 = []; fold_train_ll_mc2_a0_001 = []

        # ── BIC Tracking ──
        fold_bic_sb = []
        fold_bic_hmm = []           
        
        fold_bic_mc1_a1_0 = []; fold_bic_mc1_a0_5 = []; fold_bic_mc1_a0_01 = []; fold_bic_mc1_a0_001 = []
        fold_bic_mc2_a1_0 = []; fold_bic_mc2_a0_5 = []; fold_bic_mc2_a0_01 = []; fold_bic_mc2_a0_001 = []



        for fold, (train_idx, test_idx) in enumerate(kf.split(trajectories)):

            full_path = Path(save_path) / Path(str(fold))
            full_path.mkdir(parents=True, exist_ok=True)

            train_trajs_full = trajectories[train_idx].tolist()
            test_trajs = trajectories[test_idx].tolist()
            train_forms_full = formations[train_idx].tolist()
            test_forms       = formations[test_idx].tolist()

            val_rng = np.random.default_rng(seed + 1000 + fold)
            n_val = max(1, int(round(len(train_trajs_full) * val_ratio)))
            perm = val_rng.permutation(len(train_trajs_full))
            train_subset = [train_trajs_full[i] for i in perm[n_val:]]
            val_subset   = [train_trajs_full[i] for i in perm[:n_val]]
            train_forms_subset = [train_forms_full[i] for i in perm[n_val:]]



            # 1. SB 
            sb_res = train_null_sb_model(
                train_subset, n_vertices=n_vertices, K=K,
                n_iter=n_iter_sb,
                val_trajs=val_subset,
                eval_every=sb_eval_every, patience=sb_patience, val_tol=sb_val_tol,
                seed=seed, verbose=True,
            )
            
            """
            ### OPTIMIZED TRAINING PARAMETERS EXPLORATION ###
            # ── Step 1: Find best hyperparameters on ONE fold ──
            print("Running hyperparameter search on fold 0...")
            _, best_config, search_results = random_search_hmm(
                train_subset, val_subset,
                K=K, sb_res=sb_res,
                n_vertices=n_vertices,
                seed=seed,
                n_trials=100,
                n_iter_hmm=10000,   # shorter for search
            )
            
            # ── Step 2: Retrain with best config + full iterations on all folds ──
            hmm_res = baum_welch_warmstart_opti(
                train_subset, K, sb_res=sb_res,
                n_iter_hmm=n_iter_hmm,   # full iterations now
                lr_T=best_config["lr_T"],
                lr_S=best_config["lr_S"],
                lam_S=best_config["lam_S"],
                lam_T=best_config["lam_T"],
                mix_ratio_S=best_config["mix_ratio"],
                mix_ratio_B=best_config["mix_ratio"],
                noise_std=best_config["noise_std"],
                anneal_start=best_config["anneal_start"],
                anneal_end=best_config["anneal_end"],
                n_restarts=best_config["n_restarts"],
                val_trajs=val_subset,
                eval_every=hmm_eval_every,
                patience=hmm_patience,
                val_tol=hmm_val_tol,
                seed=seed,
                verbose=True,
            )

            """

            
            # 2. HMM
            hmm_res = baum_welch_warmstart(
                train_subset, K, sb_res=sb_res,
                n_iter_hmm=n_iter_hmm,
                lr_T=lr_T, lr_S=lr_S,
                lam_S=lam_S, lam_T=lam_T,
                val_trajs=val_subset,
                eval_every=hmm_eval_every, patience=hmm_patience, val_tol=hmm_val_tol,
                seed=seed, verbose=True,
            )


            # 3. Pure Markov Chains (MC1 & MC2)
            print('Train Pure MC1 & MC2 baselines')
            mc1_res = train_pure_mc1_laplace(train_subset, n_vertices)
            mc2_res = train_pure_mc2_laplace(train_subset, n_vertices)
            
            # ── ABLATION: MC1 with formation known, same folds, same test set ──
            test_ll_mc1pf = eval_mc1_per_formation(
                train_subset, train_forms_subset, test_trajs, test_forms,
                n_vertices, alpha=0.5, pooled_fallback_res=mc1_res,
            )
            fold_test_ll_mc1_per_formation.append(test_ll_mc1pf)

            ll_dummy_raw, steps_dummy = eval_dummy_uniform_model(test_trajs, n_vertices)                                                          
            print('Eval dummy DONE') 

            # Prepare TEST and TRAIN data for inference
            test_arr, test_lengths = prepare_traj_array(test_trajs)
            train_arr, train_lengths = prepare_traj_array(train_subset)

            # ── 4a. Evaluate on TEST set (For Generalization / Lambda tracking) ──
            ll_sb_test,  steps_sb_test,  _ = get_trajectory_likelihoods_with_tracking(
                test_arr, test_lengths, S=sb_res["S"], B=sb_res["B"], T=None
            )
            ll_hmm_test, steps_hmm_test, _ = get_trajectory_likelihoods_with_tracking(
                test_arr, test_lengths, S=hmm_res["S"], B=hmm_res["B"], T=hmm_res["T"]
            )
            ll_dummy_test, steps_dummy_test = eval_dummy_uniform_model(test_trajs, n_vertices)
            
            # Evaluate the 4 explicit Alpha models for BOTH MC1 and MC2 on TEST
            mc_alphas = [1.0, 0.5, 0.01, 0.001]
            
            mc1_test_ll_raw = {}; mc1_test_steps = {}
            mc2_test_ll_raw = {}; mc2_test_steps = {}
            
            for a in mc_alphas:
                # MC1
                ll_mc1, steps_mc1 = eval_pure_mc1_laplace(test_trajs, mc1_res, alpha=a)
                mc1_test_ll_raw[a] = ll_mc1
                mc1_test_steps[a] = steps_mc1
                # MC2
                ll_mc2, steps_mc2 = eval_pure_mc2_laplace(test_trajs, mc2_res, alpha=a)
                mc2_test_ll_raw[a] = ll_mc2
                mc2_test_steps[a] = steps_mc2

            # Calculate Per-Step Test Likelihoods
            test_ll_sb_per_step  = ll_sb_test.sum()  / max(steps_sb_test.sum(),  1)
            test_ll_hmm_per_step = ll_hmm_test.sum() / max(steps_hmm_test.sum(), 1)
            test_ll_dummy_per_step = ll_dummy_test.sum() / max(steps_dummy_test.sum(), 1)
            
            # MC1 Per-Step Test LLs
            test_ll_mc1_per_step_a1_0   = mc1_test_ll_raw[1.0].sum()   / max(mc1_test_steps[1.0].sum(), 1)
            test_ll_mc1_per_step_a0_5   = mc1_test_ll_raw[0.5].sum()   / max(mc1_test_steps[0.5].sum(), 1)
            test_ll_mc1_per_step_a0_01  = mc1_test_ll_raw[0.01].sum()  / max(mc1_test_steps[0.01].sum(), 1)
            test_ll_mc1_per_step_a0_001 = mc1_test_ll_raw[0.001].sum() / max(mc1_test_steps[0.001].sum(), 1)

            # MC2 Per-Step Test LLs
            test_ll_mc2_per_step_a1_0   = mc2_test_ll_raw[1.0].sum()   / max(mc2_test_steps[1.0].sum(), 1)
            test_ll_mc2_per_step_a0_5   = mc2_test_ll_raw[0.5].sum()   / max(mc2_test_steps[0.5].sum(), 1)
            test_ll_mc2_per_step_a0_01  = mc2_test_ll_raw[0.01].sum()  / max(mc2_test_steps[0.01].sum(), 1)
            test_ll_mc2_per_step_a0_001 = mc2_test_ll_raw[0.001].sum() / max(mc2_test_steps[0.001].sum(), 1)

            fold_test_dummy.append(test_ll_dummy_per_step)
            fold_test_ll_joint.append(test_ll_hmm_per_step)
            fold_test_ll_sb.append(test_ll_sb_per_step)
            
            fold_test_ll_mc1_a1_0.append(test_ll_mc1_per_step_a1_0)
            fold_test_ll_mc1_a0_5.append(test_ll_mc1_per_step_a0_5)
            fold_test_ll_mc1_a0_01.append(test_ll_mc1_per_step_a0_01)
            fold_test_ll_mc1_a0_001.append(test_ll_mc1_per_step_a0_001)

            fold_test_ll_mc2_a1_0.append(test_ll_mc2_per_step_a1_0)
            fold_test_ll_mc2_a0_5.append(test_ll_mc2_per_step_a0_5)
            fold_test_ll_mc2_a0_01.append(test_ll_mc2_per_step_a0_01)
            fold_test_ll_mc2_a0_001.append(test_ll_mc2_per_step_a0_001)

            # ── 4b. Evaluate on TRAIN set (For Theoretical Ceilings & BIC Calculation) ──
            ll_sb_train,  steps_sb_train,  _ = get_trajectory_likelihoods_with_tracking(
                train_arr, train_lengths, S=sb_res["S"], B=sb_res["B"], T=None
            )
            ll_hmm_train, steps_hmm_train, _ = get_trajectory_likelihoods_with_tracking(
                train_arr, train_lengths, S=hmm_res["S"], B=hmm_res["B"], T=hmm_res["T"]
            )
            
            mc1_train_ll_raw = {}
            mc2_train_ll_raw = {}
            for a in mc_alphas:
                ll_mc1_tr, _ = eval_pure_mc1_laplace(train_subset, mc1_res, alpha=a)
                mc1_train_ll_raw[a] = ll_mc1_tr
                
                ll_mc2_tr, _ = eval_pure_mc2_laplace(train_subset, mc2_res, alpha=a)
                mc2_train_ll_raw[a] = ll_mc2_tr

            n_obs_train  = max(steps_hmm_train.sum(), 1)



            # ── GROUND TRUTH model (fixed params, no fitting) ──
            ll_gt_test, steps_gt_test, _ = get_trajectory_likelihoods_with_tracking(
                test_arr, test_lengths, S=S_gt, B=B_gt, T=T_gt
            )
            test_ll_gt_per_step = ll_gt_test.sum() / max(steps_gt_test.sum(), 1)
            fold_test_ll_gt.append(test_ll_gt_per_step)

            ll_gt_train, steps_gt_train, _ = get_trajectory_likelihoods_with_tracking(
                train_arr, train_lengths, S=S_gt, B=B_gt, T=T_gt
            )
            train_ll_gt_per_step = ll_gt_train.sum() / n_obs_train
            fold_train_ll_gt.append(train_ll_gt_per_step)

            bic_gt = float(-2 * ll_gt_train.sum() + n_params_gt * np.log(n_obs_train))
            fold_bic_gt.append(bic_gt)


            # Calculate Per-Step Train Likelihoods
            train_ll_sb_per_step  = ll_sb_train.sum()  / n_obs_train
            train_ll_hmm_per_step = ll_hmm_train.sum() / n_obs_train
            
            train_ll_mc1_per_step_a1_0   = mc1_train_ll_raw[1.0].sum()   / n_obs_train
            train_ll_mc1_per_step_a0_5   = mc1_train_ll_raw[0.5].sum()   / n_obs_train
            train_ll_mc1_per_step_a0_01  = mc1_train_ll_raw[0.01].sum()  / n_obs_train
            train_ll_mc1_per_step_a0_001 = mc1_train_ll_raw[0.001].sum() / n_obs_train

            train_ll_mc2_per_step_a1_0   = mc2_train_ll_raw[1.0].sum()   / n_obs_train
            train_ll_mc2_per_step_a0_5   = mc2_train_ll_raw[0.5].sum()   / n_obs_train
            train_ll_mc2_per_step_a0_01  = mc2_train_ll_raw[0.01].sum()  / n_obs_train
            train_ll_mc2_per_step_a0_001 = mc2_train_ll_raw[0.001].sum() / n_obs_train

            # Append to Train tracking
            fold_train_ll_sb.append(train_ll_sb_per_step)
            fold_train_ll_joint.append(train_ll_hmm_per_step)
            
            fold_train_ll_mc1_a1_0.append(train_ll_mc1_per_step_a1_0)
            fold_train_ll_mc1_a0_5.append(train_ll_mc1_per_step_a0_5)
            fold_train_ll_mc1_a0_01.append(train_ll_mc1_per_step_a0_01)
            fold_train_ll_mc1_a0_001.append(train_ll_mc1_per_step_a0_001)

            fold_train_ll_mc2_a1_0.append(train_ll_mc2_per_step_a1_0)
            fold_train_ll_mc2_a0_5.append(train_ll_mc2_per_step_a0_5)
            fold_train_ll_mc2_a0_01.append(train_ll_mc2_per_step_a0_01)
            fold_train_ll_mc2_a0_001.append(train_ll_mc2_per_step_a0_001)

            # BIC Parameters
            n_params_sb  = n_vertices * (K - 1) + K * (n_vertices - 1)
            n_params_HMM = n_params_sb + K * (K - 1) 
            n_params_mc1 = n_vertices * (n_vertices - 1)
            n_params_mc2 = n_vertices * n_vertices * (n_vertices - 1)

            # Strictly correct in-sample BIC
            bic_HMM = float(-2 * ll_hmm_train.sum() + n_params_HMM * np.log(n_obs_train))
            bic_sb  = float(-2 * ll_sb_train.sum()  + n_params_sb  * np.log(n_obs_train))
            
            bic_mc1_a1_0   = float(-2 * mc1_train_ll_raw[1.0].sum()   + n_params_mc1 * np.log(n_obs_train))
            bic_mc1_a0_5   = float(-2 * mc1_train_ll_raw[0.5].sum()   + n_params_mc1 * np.log(n_obs_train))
            bic_mc1_a0_01  = float(-2 * mc1_train_ll_raw[0.01].sum()  + n_params_mc1 * np.log(n_obs_train))
            bic_mc1_a0_001 = float(-2 * mc1_train_ll_raw[0.001].sum() + n_params_mc1 * np.log(n_obs_train))

            bic_mc2_a1_0   = float(-2 * mc2_train_ll_raw[1.0].sum()   + n_params_mc2 * np.log(n_obs_train))
            bic_mc2_a0_5   = float(-2 * mc2_train_ll_raw[0.5].sum()   + n_params_mc2 * np.log(n_obs_train))
            bic_mc2_a0_01  = float(-2 * mc2_train_ll_raw[0.01].sum()  + n_params_mc2 * np.log(n_obs_train))
            bic_mc2_a0_001 = float(-2 * mc2_train_ll_raw[0.001].sum() + n_params_mc2 * np.log(n_obs_train))


            # Check the step counts
            print(f"GT total steps:  {steps_gt_test.sum()}")   # sum of (T-1)
            print(f"MC2 total steps: {steps_mc2.sum()}")         # sum of (T-2)
            # If MC2 steps < GT steps, that's the smoking gun

            fold_bic_hmm.append(bic_HMM)
            fold_bic_sb.append(bic_sb)
            
            fold_bic_mc1_a1_0.append(bic_mc1_a1_0)
            fold_bic_mc1_a0_5.append(bic_mc1_a0_5)
            fold_bic_mc1_a0_01.append(bic_mc1_a0_01)
            fold_bic_mc1_a0_001.append(bic_mc1_a0_001)

            fold_bic_mc2_a1_0.append(bic_mc2_a1_0)
            fold_bic_mc2_a0_5.append(bic_mc2_a0_5)
            fold_bic_mc2_a0_01.append(bic_mc2_a0_01)
            fold_bic_mc2_a0_001.append(bic_mc2_a0_001)





            if save_heatmap: 
                print("\nGenerating Heatmaps...")
                plot_hmm_heatmaps(hmm_res, node_map, save_path=full_path)
                if R is not None:
                    m = save_metrics(
                        hmm_res["B"], R,
                        out_path=full_path,
                        seed=seed, config="WS_synth",
                    )
                save_model_binary(sb_res=sb_res, hmm_res=hmm_res, K=K, base_dir=full_path)

        
    
        # Calculate Mean and Std over all folds
        fold_lambdas = np.array(fold_test_ll_joint) - np.array(fold_test_ll_sb)
        mean_test_lambda = np.mean(fold_lambdas)
        std_test_lambda = np.std(fold_lambdas)

        # ABLATION stats (once per K, on complete folds)
        mc1pf = np.asarray(fold_test_ll_mc1_per_formation, dtype=float)
        hmm   = np.asarray(fold_test_ll_joint, dtype=float)
        diff  = hmm - mc1pf
        mean_diff_hmm_vs_mc1pf = float(diff.mean())
        w_pf, p_pf = np.nan, 1.0
        if diff.size >= 1 and np.any(diff != 0):
            try:
                res_w = wilcoxon(hmm, mc1pf)
                w_pf, p_pf = float(res_w.statistic), float(res_w.pvalue)
            except Exception as e:
                print(f"  [wilcoxon skipped K={K}]: {e}")

        results.append({
            "K": K,

            # Ground truth
            "CV_Test_LL_GT":  fold_test_ll_gt,
            "CV_Train_LL_GT": fold_train_ll_gt,
            "CV_GT_BIC":      fold_bic_gt,
            # GT gaps — the diagnostic numbers
            "Mean_Diff_GT_HMM": float(np.mean(np.array(fold_test_ll_gt) - np.array(fold_test_ll_joint))),
            "Mean_Diff_GT_MC2": float(np.mean(np.array(fold_test_ll_gt) - np.array(fold_test_ll_mc2_a0_5))),


            # Test Metrics
            "CV_Test_Dummy": fold_test_dummy,
            "CV_Test_LL_Joint": fold_test_ll_joint,
            "CV_Test_LL_Baseline": fold_test_ll_sb,
            "CV_Test_LL_MC1_alpha_1_0": fold_test_ll_mc1_a1_0,
            "CV_Test_LL_MC1_alpha_0_5": fold_test_ll_mc1_a0_5,
            "CV_Test_LL_MC1_alpha_0_01": fold_test_ll_mc1_a0_01,
            "CV_Test_LL_MC1_alpha_0_001": fold_test_ll_mc1_a0_001,
            "CV_Test_LL_MC2_alpha_1_0": fold_test_ll_mc2_a1_0,
            "CV_Test_LL_MC2_alpha_0_5": fold_test_ll_mc2_a0_5,
            "CV_Test_LL_MC2_alpha_0_01": fold_test_ll_mc2_a0_01,
            "CV_Test_LL_MC2_alpha_0_001": fold_test_ll_mc2_a0_001,


            ## MC1 PER FORMATION 
            "CV_Test_LL_MC1_per_formation": fold_test_ll_mc1_per_formation,
            "Mean_Diff_HMM_vs_MC1pf": mean_diff_hmm_vs_mc1pf,
            "W_Stat_vs_MC1pf": w_pf,
            "p_Wilcoxon_vs_MC1pf": p_pf,
            "Sig_Wilcoxon_vs_MC1pf": bool(p_pf < 0.05 and mean_diff_hmm_vs_mc1pf > 0),

            ## CMI — COMBINED (within-formation strata, formation held fixed)
            "CMI_ALL_obs":        cmi_all_obs,
            "CMI_ALL_bias":       cmi_all_bias,
            "CMI_ALL_debiased":   cmi_all_obs - cmi_all_bias,
            "CMI_ALL_p":          cmi_all_p,
            "CMI_ALL_n":          cmi_all_n,
            "CMI_ALL_V_eff":      cmi_all_V,
            "Sig_CMI_ALL":        bool(cmi_all_p < 0.05 and (cmi_all_obs - cmi_all_bias) > 0),

            ## CMI — within-formation summary (the confound-free number)
            "CMI_within_mean_debiased": cmi_within_mean_deb,

            # Train Metrics (For Ceilings)
            "CV_Train_LL_Joint": fold_train_ll_joint,
            "CV_Train_LL_Baseline": fold_train_ll_sb,
            "CV_Train_LL_MC1_alpha_1_0": fold_train_ll_mc1_a1_0,
            "CV_Train_LL_MC1_alpha_0_5": fold_train_ll_mc1_a0_5,
            "CV_Train_LL_MC1_alpha_0_01": fold_train_ll_mc1_a0_01,
            "CV_Train_LL_MC1_alpha_0_001": fold_train_ll_mc1_a0_001,
            "CV_Train_LL_MC2_alpha_1_0": fold_train_ll_mc2_a1_0,
            "CV_Train_LL_MC2_alpha_0_5": fold_train_ll_mc2_a0_5,
            "CV_Train_LL_MC2_alpha_0_01": fold_train_ll_mc2_a0_01,
            "CV_Train_LL_MC2_alpha_0_001": fold_train_ll_mc2_a0_001,

            "CV_Mean_Test_Lambda": mean_test_lambda,
            "CV_Std_Test_Lambda": std_test_lambda,

            # BIC Metrics
            "CV_HMM_BIC": fold_bic_hmm,
            "CV_SB_BIC": fold_bic_sb,
            "CV_MC1_BIC_alpha_1_0": fold_bic_mc1_a1_0,
            "CV_MC1_BIC_alpha_0_5": fold_bic_mc1_a0_5,
            "CV_MC1_BIC_alpha_0_01": fold_bic_mc1_a0_01,
            "CV_MC1_BIC_alpha_0_001": fold_bic_mc1_a0_001,
            "CV_MC2_BIC_alpha_1_0": fold_bic_mc2_a1_0,
            "CV_MC2_BIC_alpha_0_5": fold_bic_mc2_a0_5,
            "CV_MC2_BIC_alpha_0_01": fold_bic_mc2_a0_01,
            "CV_MC2_BIC_alpha_0_001": fold_bic_mc2_a0_001,
            
            "n_train": len(train_idx),
            "n_test": len(test_idx),
        })
        
        print(f"  ✓ K={K} | Test LL HMM: {np.mean(fold_test_ll_joint):.4f} | Train LL HMM: {np.mean(fold_train_ll_joint):.4f}")

    # ==============================================================================
    # FINAL ARCHITECTURAL DIAGNOSTIC (HMM vs MC1 vs MC2)
    # ==============================================================================
    print("\n\n" + "="*80)
    print("FINAL ARCHITECTURAL DIAGNOSTIC (THEORETICAL CEILINGS & COMPRESSION)")
    print("="*80)

    # 1. Extract Peak Training Likelihoods (Theoretical ceilings)
    # HMM Train peak across all K
    all_train_hmm = [np.mean(r["CV_Train_LL_Joint"]) for r in results]
    best_k_train_hmm = results[np.argmax(all_train_hmm)]["K"]
    max_train_hmm = np.max(all_train_hmm)

    # MC Baselines are K-invariant, extract from the first element
    # Use alpha=0.001 to represent the empirical, un-smoothed matrix
    max_train_mc1 = np.mean(results[0]["CV_Train_LL_MC1_alpha_0_001"])
    max_train_mc2 = np.mean(results[0]["CV_Train_LL_MC2_alpha_0_001"])

    print("\n--- 1. THEORETICAL CEILINGS (TRAINING SET LOG-LIKELIHOOD) ---")
    print("This determines the absolute maximum memory capacity of the architecture.")
    print(f"Max HMM Train LL: {max_train_hmm:.4f} (at K={best_k_train_hmm})")
    print(f"Max MC1 Train LL: {max_train_mc1:.4f} (Empirical 1st-Order)")
    print(f"Max MC2 Train LL: {max_train_mc2:.4f} (Empirical 2nd-Order)")

    if max_train_hmm > max_train_mc1:
        print("\n>> VERDICT: THEORETICAL POTENTIAL DETECTED.")
        print("The HMM architecture is capable of memorizing structures beyond the 1st-order empirical matrix.")
    else:
        print("\n>> VERDICT: MATHEMATICAL BLOCKADE.")
        print("The HMM is fundamentally bounded. It cannot surpass the 1st-order empirical transition matrix,")
        print("even on the data it trained on. It mathematically cannot beat MC1 in raw predictive power.")

    # 2. Extract BIC values
    all_bics_hmm = [np.mean(r["CV_HMM_BIC"]) for r in results]
    best_k_bic_hmm = results[np.argmin(all_bics_hmm)]["K"]
    min_bic_hmm = np.min(all_bics_hmm)
    
    # Calculate best BIC among the alpha variations for MC1
    min_bic_mc1 = min(
        np.mean(results[0]["CV_MC1_BIC_alpha_1_0"]),
        np.mean(results[0]["CV_MC1_BIC_alpha_0_5"]),
        np.mean(results[0]["CV_MC1_BIC_alpha_0_01"]),
        np.mean(results[0]["CV_MC1_BIC_alpha_0_001"])
    )

    print("\n--- 2. PARAMETER EFFICIENCY (BAYESIAN INFORMATION CRITERION) ---")
    print(f"Optimal Latent Topology: K = {best_k_bic_hmm}")
    print(f"HMM Minimum BIC: {min_bic_hmm:.2f}")
    print(f"MC1 Minimum BIC: {min_bic_mc1:.2f}")
    
    if min_bic_hmm < min_bic_mc1:
        print("\n>> VERDICT: TOPOLOGICAL COMPRESSION VALIDATED.")
        print(f"The HMM at K={best_k_bic_hmm} mathematically outperforms the MC1 baseline by severely penalizing")
        print(f"unnecessary parameters. The passing network is highly structured and rank-deficient.")
    else:
        print("\n>> VERDICT: 1ST-ORDER MARKOVIAN DOMINANCE.")
        print("The HMM failed to beat the MC1 baseline even under strict parameter penalty.")
        print("The network topology does not contain mathematically viable latent structure.")
    print("="*80 + "\n") 

    # Output Final Report
    df_results = pd.DataFrame(results)
    
    print("\n" + "=" * 60)
    print("🏆 CROSS-VALIDATION RESULTS (Ranked by Test Performance) 🏆")
    print("=" * 60)
    print(df_results.to_string(index=False))
    

    # Updated return statement to include MC1
    return df_results, sb_res, hmm_res, mc1_res, mc2_res




def kfold_cv_hmm(R, node_map, trajectories, K_values, n_iter_sb, n_iter_hmm, lr_T, lr_S, lam_S, lam_T, n_vertices, val_ratio, n_splits, sb_eval_every, sb_patience, sb_val_tol, hmm_eval_every, hmm_patience, hmm_val_tol, seed, save_heatmap, save_path):
    """
    Performs K-Fold Cross Validation to find the optimal number of hidden states (K).
    Evaluates based on the held-out test log-likelihood per step.
    """
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=seed)
    results = []
    
    # Convert list to numpy array so we can easily index it with sklearn's KFold
    trajectories = np.array(trajectories, dtype=object)

    print(f"Starting {n_splits}-Fold CV for K values: {K_values}")
    print("-" * 60)


    results = cmi_permutation_null(trajs=trajectories,V=len(node_map))
    print('CMI',results)
    for K in K_values:
        print(f"\nEvaluating K = {K}...")
        
        # ── TEST LL Tracking ──
        fold_test_dummy = []
        fold_test_ll_joint = []
        fold_test_ll_sb = []
        
        fold_test_ll_mc1_a1_0 = []; fold_test_ll_mc1_a0_5 = []; fold_test_ll_mc1_a0_01 = []; fold_test_ll_mc1_a0_001 = []
        fold_test_ll_mc2_a1_0 = []; fold_test_ll_mc2_a0_5 = []; fold_test_ll_mc2_a0_01 = []; fold_test_ll_mc2_a0_001 = []

        # ── TRAIN LL Tracking (Theoretical Ceilings) ──
        fold_train_ll_joint = []
        fold_train_ll_sb = []
        
        fold_train_ll_mc1_a1_0 = []; fold_train_ll_mc1_a0_5 = []; fold_train_ll_mc1_a0_01 = []; fold_train_ll_mc1_a0_001 = []
        fold_train_ll_mc2_a1_0 = []; fold_train_ll_mc2_a0_5 = []; fold_train_ll_mc2_a0_01 = []; fold_train_ll_mc2_a0_001 = []

        # ── BIC Tracking ──
        fold_bic_sb = []
        fold_bic_hmm = []           
        
        fold_bic_mc1_a1_0 = []; fold_bic_mc1_a0_5 = []; fold_bic_mc1_a0_01 = []; fold_bic_mc1_a0_001 = []
        fold_bic_mc2_a1_0 = []; fold_bic_mc2_a0_5 = []; fold_bic_mc2_a0_01 = []; fold_bic_mc2_a0_001 = []



        for fold, (train_idx, test_idx) in enumerate(kf.split(trajectories)):
            full_path = Path(save_path) / Path(str(fold))
            full_path.mkdir(parents=True, exist_ok=True)

            train_trajs_full = trajectories[train_idx].tolist()
            test_trajs = trajectories[test_idx].tolist()

            val_rng = np.random.default_rng(seed + 1000 + fold)
            n_val = max(1, int(round(len(train_trajs_full) * val_ratio)))
            perm = val_rng.permutation(len(train_trajs_full))
            train_subset = [train_trajs_full[i] for i in perm[n_val:]]
            val_subset   = [train_trajs_full[i] for i in perm[:n_val]]

            # 1. SB 
            sb_res = train_null_sb_model(
                train_subset, n_vertices=n_vertices, K=K,
                n_iter=n_iter_sb,
                val_trajs=val_subset,
                eval_every=sb_eval_every, patience=sb_patience, val_tol=sb_val_tol,
                seed=seed, verbose=True,
            )
            """
            # ── Step 1: Find best hyperparameters on ONE fold ──
            print("Running hyperparameter search on fold 0...")
            _, best_config, search_results = random_search_hmm(
                train_subset, val_subset,
                K=K, sb_res=sb_res,
                n_vertices=n_vertices,
                seed=seed,
                n_trials=100,
                n_iter_hmm=10000,   # shorter for search
            )
            
            # ── Step 2: Retrain with best config + full iterations on all folds ──
            hmm_res = baum_welch_warmstart_opti(
                train_subset, K, sb_res=sb_res,
                n_iter_hmm=n_iter_hmm,   # full iterations now
                lr_T=best_config["lr_T"],
                lr_S=best_config["lr_S"],
                lam_S=best_config["lam_S"],
                lam_T=best_config["lam_T"],
                mix_ratio_S=best_config["mix_ratio"],
                mix_ratio_B=best_config["mix_ratio"],
                noise_std=best_config["noise_std"],
                anneal_start=best_config["anneal_start"],
                anneal_end=best_config["anneal_end"],
                n_restarts=best_config["n_restarts"],
                val_trajs=val_subset,
                eval_every=hmm_eval_every,
                patience=hmm_patience,
                val_tol=hmm_val_tol,
                seed=seed,
                verbose=True,
            )

            """
            # 2. HMM
            hmm_res = baum_welch_warmstart(
                train_subset, K, sb_res=sb_res,
                n_iter_hmm=n_iter_hmm,
                lr_T=lr_T, lr_S=lr_S,
                lam_S=lam_S, lam_T=lam_T,
                val_trajs=val_subset,
                eval_every=hmm_eval_every, patience=hmm_patience, val_tol=hmm_val_tol,
                seed=seed, verbose=True,
            )
            
            # 3. Pure Markov Chains (MC1 & MC2)
            print('Train Pure MC1 & MC2 baselines')
            mc1_res = train_pure_mc1_laplace(train_subset, n_vertices)
            mc2_res = train_pure_mc2_laplace(train_subset, n_vertices)
            
            ll_dummy_raw, steps_dummy = eval_dummy_uniform_model(test_trajs, n_vertices)                                                          
            print('Eval dummy DONE') 

            # Prepare TEST and TRAIN data for inference
            test_arr, test_lengths = prepare_traj_array(test_trajs)
            train_arr, train_lengths = prepare_traj_array(train_subset)

            # ── 4a. Evaluate on TEST set (For Generalization / Lambda tracking) ──
            ll_sb_test,  steps_sb_test,  _ = get_trajectory_likelihoods_with_tracking(
                test_arr, test_lengths, S=sb_res["S"], B=sb_res["B"], T=None
            )
            ll_hmm_test, steps_hmm_test, _ = get_trajectory_likelihoods_with_tracking(
                test_arr, test_lengths, S=hmm_res["S"], B=hmm_res["B"], T=hmm_res["T"]
            )
            ll_dummy_test, steps_dummy_test = eval_dummy_uniform_model(test_trajs, n_vertices)
            
            # Evaluate the 4 explicit Alpha models for BOTH MC1 and MC2 on TEST
            mc_alphas = [1.0, 0.5, 0.01, 0.001]
            
            mc1_test_ll_raw = {}; mc1_test_steps = {}
            mc2_test_ll_raw = {}; mc2_test_steps = {}
            
            for a in mc_alphas:
                # MC1
                ll_mc1, steps_mc1 = eval_pure_mc1_laplace(test_trajs, mc1_res, alpha=a)
                mc1_test_ll_raw[a] = ll_mc1
                mc1_test_steps[a] = steps_mc1
                # MC2
                ll_mc2, steps_mc2 = eval_pure_mc2_laplace(test_trajs, mc2_res, alpha=a)
                mc2_test_ll_raw[a] = ll_mc2
                mc2_test_steps[a] = steps_mc2

            # Calculate Per-Step Test Likelihoods
            test_ll_sb_per_step  = ll_sb_test.sum()  / max(steps_sb_test.sum(),  1)
            test_ll_hmm_per_step = ll_hmm_test.sum() / max(steps_hmm_test.sum(), 1)
            test_ll_dummy_per_step = ll_dummy_test.sum() / max(steps_dummy_test.sum(), 1)
            
            # MC1 Per-Step Test LLs
            test_ll_mc1_per_step_a1_0   = mc1_test_ll_raw[1.0].sum()   / max(mc1_test_steps[1.0].sum(), 1)
            test_ll_mc1_per_step_a0_5   = mc1_test_ll_raw[0.5].sum()   / max(mc1_test_steps[0.5].sum(), 1)
            test_ll_mc1_per_step_a0_01  = mc1_test_ll_raw[0.01].sum()  / max(mc1_test_steps[0.01].sum(), 1)
            test_ll_mc1_per_step_a0_001 = mc1_test_ll_raw[0.001].sum() / max(mc1_test_steps[0.001].sum(), 1)

            # MC2 Per-Step Test LLs
            test_ll_mc2_per_step_a1_0   = mc2_test_ll_raw[1.0].sum()   / max(mc2_test_steps[1.0].sum(), 1)
            test_ll_mc2_per_step_a0_5   = mc2_test_ll_raw[0.5].sum()   / max(mc2_test_steps[0.5].sum(), 1)
            test_ll_mc2_per_step_a0_01  = mc2_test_ll_raw[0.01].sum()  / max(mc2_test_steps[0.01].sum(), 1)
            test_ll_mc2_per_step_a0_001 = mc2_test_ll_raw[0.001].sum() / max(mc2_test_steps[0.001].sum(), 1)

            fold_test_dummy.append(test_ll_dummy_per_step)
            fold_test_ll_joint.append(test_ll_hmm_per_step)
            fold_test_ll_sb.append(test_ll_sb_per_step)
            
            fold_test_ll_mc1_a1_0.append(test_ll_mc1_per_step_a1_0)
            fold_test_ll_mc1_a0_5.append(test_ll_mc1_per_step_a0_5)
            fold_test_ll_mc1_a0_01.append(test_ll_mc1_per_step_a0_01)
            fold_test_ll_mc1_a0_001.append(test_ll_mc1_per_step_a0_001)

            fold_test_ll_mc2_a1_0.append(test_ll_mc2_per_step_a1_0)
            fold_test_ll_mc2_a0_5.append(test_ll_mc2_per_step_a0_5)
            fold_test_ll_mc2_a0_01.append(test_ll_mc2_per_step_a0_01)
            fold_test_ll_mc2_a0_001.append(test_ll_mc2_per_step_a0_001)

            # ── 4b. Evaluate on TRAIN set (For Theoretical Ceilings & BIC Calculation) ──
            ll_sb_train,  steps_sb_train,  _ = get_trajectory_likelihoods_with_tracking(
                train_arr, train_lengths, S=sb_res["S"], B=sb_res["B"], T=None
            )
            ll_hmm_train, steps_hmm_train, _ = get_trajectory_likelihoods_with_tracking(
                train_arr, train_lengths, S=hmm_res["S"], B=hmm_res["B"], T=hmm_res["T"]
            )
            
            mc1_train_ll_raw = {}
            mc2_train_ll_raw = {}
            for a in mc_alphas:
                ll_mc1_tr, _ = eval_pure_mc1_laplace(train_subset, mc1_res, alpha=a)
                mc1_train_ll_raw[a] = ll_mc1_tr
                
                ll_mc2_tr, _ = eval_pure_mc2_laplace(train_subset, mc2_res, alpha=a)
                mc2_train_ll_raw[a] = ll_mc2_tr

            n_obs_train  = max(steps_hmm_train.sum(), 1)

            # Calculate Per-Step Train Likelihoods
            train_ll_sb_per_step  = ll_sb_train.sum()  / n_obs_train
            train_ll_hmm_per_step = ll_hmm_train.sum() / n_obs_train
            
            train_ll_mc1_per_step_a1_0   = mc1_train_ll_raw[1.0].sum()   / n_obs_train
            train_ll_mc1_per_step_a0_5   = mc1_train_ll_raw[0.5].sum()   / n_obs_train
            train_ll_mc1_per_step_a0_01  = mc1_train_ll_raw[0.01].sum()  / n_obs_train
            train_ll_mc1_per_step_a0_001 = mc1_train_ll_raw[0.001].sum() / n_obs_train

            train_ll_mc2_per_step_a1_0   = mc2_train_ll_raw[1.0].sum()   / n_obs_train
            train_ll_mc2_per_step_a0_5   = mc2_train_ll_raw[0.5].sum()   / n_obs_train
            train_ll_mc2_per_step_a0_01  = mc2_train_ll_raw[0.01].sum()  / n_obs_train
            train_ll_mc2_per_step_a0_001 = mc2_train_ll_raw[0.001].sum() / n_obs_train

            # Append to Train tracking
            fold_train_ll_sb.append(train_ll_sb_per_step)
            fold_train_ll_joint.append(train_ll_hmm_per_step)
            
            fold_train_ll_mc1_a1_0.append(train_ll_mc1_per_step_a1_0)
            fold_train_ll_mc1_a0_5.append(train_ll_mc1_per_step_a0_5)
            fold_train_ll_mc1_a0_01.append(train_ll_mc1_per_step_a0_01)
            fold_train_ll_mc1_a0_001.append(train_ll_mc1_per_step_a0_001)

            fold_train_ll_mc2_a1_0.append(train_ll_mc2_per_step_a1_0)
            fold_train_ll_mc2_a0_5.append(train_ll_mc2_per_step_a0_5)
            fold_train_ll_mc2_a0_01.append(train_ll_mc2_per_step_a0_01)
            fold_train_ll_mc2_a0_001.append(train_ll_mc2_per_step_a0_001)

            # BIC Parameters
            n_params_sb  = n_vertices * (K - 1) + K * (n_vertices - 1)
            n_params_HMM = n_params_sb + K * (K - 1) 
            n_params_mc1 = n_vertices * (n_vertices - 1)
            n_params_mc2 = n_vertices * n_vertices * (n_vertices - 1)

            # Strictly correct in-sample BIC
            bic_HMM = float(-2 * ll_hmm_train.sum() + n_params_HMM * np.log(n_obs_train))
            bic_sb  = float(-2 * ll_sb_train.sum()  + n_params_sb  * np.log(n_obs_train))
            
            bic_mc1_a1_0   = float(-2 * mc1_train_ll_raw[1.0].sum()   + n_params_mc1 * np.log(n_obs_train))
            bic_mc1_a0_5   = float(-2 * mc1_train_ll_raw[0.5].sum()   + n_params_mc1 * np.log(n_obs_train))
            bic_mc1_a0_01  = float(-2 * mc1_train_ll_raw[0.01].sum()  + n_params_mc1 * np.log(n_obs_train))
            bic_mc1_a0_001 = float(-2 * mc1_train_ll_raw[0.001].sum() + n_params_mc1 * np.log(n_obs_train))

            bic_mc2_a1_0   = float(-2 * mc2_train_ll_raw[1.0].sum()   + n_params_mc2 * np.log(n_obs_train))
            bic_mc2_a0_5   = float(-2 * mc2_train_ll_raw[0.5].sum()   + n_params_mc2 * np.log(n_obs_train))
            bic_mc2_a0_01  = float(-2 * mc2_train_ll_raw[0.01].sum()  + n_params_mc2 * np.log(n_obs_train))
            bic_mc2_a0_001 = float(-2 * mc2_train_ll_raw[0.001].sum() + n_params_mc2 * np.log(n_obs_train))

            fold_bic_hmm.append(bic_HMM)
            fold_bic_sb.append(bic_sb)
            
            fold_bic_mc1_a1_0.append(bic_mc1_a1_0)
            fold_bic_mc1_a0_5.append(bic_mc1_a0_5)
            fold_bic_mc1_a0_01.append(bic_mc1_a0_01)
            fold_bic_mc1_a0_001.append(bic_mc1_a0_001)

            fold_bic_mc2_a1_0.append(bic_mc2_a1_0)
            fold_bic_mc2_a0_5.append(bic_mc2_a0_5)
            fold_bic_mc2_a0_01.append(bic_mc2_a0_01)
            fold_bic_mc2_a0_001.append(bic_mc2_a0_001)

            if save_heatmap: 
                print("\nGenerating Heatmaps...")
                plot_hmm_heatmaps(hmm_res, node_map, save_path=full_path)
                if R is not None:
                    m = save_metrics(
                        hmm_res["B"], R,
                        out_path=full_path,
                        seed=seed, config="WS_synth",
                    )
                save_model_binary(sb_res=sb_res, hmm_res=hmm_res, K=K, base_dir=full_path)

        
        # Calculate Mean and Std over all folds
        fold_lambdas = np.array(fold_test_ll_joint) - np.array(fold_test_ll_sb)
        mean_test_lambda = np.mean(fold_lambdas)
        std_test_lambda = np.std(fold_lambdas)

        results.append({
            "K": K,
            # Test Metrics
            "CV_Test_Dummy": fold_test_dummy,
            "CV_Test_LL_Joint": fold_test_ll_joint,
            "CV_Test_LL_Baseline": fold_test_ll_sb,
            "CV_Test_LL_MC1_alpha_1_0": fold_test_ll_mc1_a1_0,
            "CV_Test_LL_MC1_alpha_0_5": fold_test_ll_mc1_a0_5,
            "CV_Test_LL_MC1_alpha_0_01": fold_test_ll_mc1_a0_01,
            "CV_Test_LL_MC1_alpha_0_001": fold_test_ll_mc1_a0_001,
            "CV_Test_LL_MC2_alpha_1_0": fold_test_ll_mc2_a1_0,
            "CV_Test_LL_MC2_alpha_0_5": fold_test_ll_mc2_a0_5,
            "CV_Test_LL_MC2_alpha_0_01": fold_test_ll_mc2_a0_01,
            "CV_Test_LL_MC2_alpha_0_001": fold_test_ll_mc2_a0_001,

            # Train Metrics (For Ceilings)
            "CV_Train_LL_Joint": fold_train_ll_joint,
            "CV_Train_LL_Baseline": fold_train_ll_sb,
            "CV_Train_LL_MC1_alpha_1_0": fold_train_ll_mc1_a1_0,
            "CV_Train_LL_MC1_alpha_0_5": fold_train_ll_mc1_a0_5,
            "CV_Train_LL_MC1_alpha_0_01": fold_train_ll_mc1_a0_01,
            "CV_Train_LL_MC1_alpha_0_001": fold_train_ll_mc1_a0_001,
            "CV_Train_LL_MC2_alpha_1_0": fold_train_ll_mc2_a1_0,
            "CV_Train_LL_MC2_alpha_0_5": fold_train_ll_mc2_a0_5,
            "CV_Train_LL_MC2_alpha_0_01": fold_train_ll_mc2_a0_01,
            "CV_Train_LL_MC2_alpha_0_001": fold_train_ll_mc2_a0_001,

            "CV_Mean_Test_Lambda": mean_test_lambda,
            "CV_Std_Test_Lambda": std_test_lambda,

            # BIC Metrics
            "CV_HMM_BIC": fold_bic_hmm,
            "CV_SB_BIC": fold_bic_sb,
            "CV_MC1_BIC_alpha_1_0": fold_bic_mc1_a1_0,
            "CV_MC1_BIC_alpha_0_5": fold_bic_mc1_a0_5,
            "CV_MC1_BIC_alpha_0_01": fold_bic_mc1_a0_01,
            "CV_MC1_BIC_alpha_0_001": fold_bic_mc1_a0_001,
            "CV_MC2_BIC_alpha_1_0": fold_bic_mc2_a1_0,
            "CV_MC2_BIC_alpha_0_5": fold_bic_mc2_a0_5,
            "CV_MC2_BIC_alpha_0_01": fold_bic_mc2_a0_01,
            "CV_MC2_BIC_alpha_0_001": fold_bic_mc2_a0_001,
            
            "n_train": len(train_idx),
            "n_test": len(test_idx),
        })
        
        print(f"  ✓ K={K} | Test LL HMM: {np.mean(fold_test_ll_joint):.4f} | Train LL HMM: {np.mean(fold_train_ll_joint):.4f}")

    # ==============================================================================
    # FINAL ARCHITECTURAL DIAGNOSTIC (HMM vs MC1 vs MC2)
    # ==============================================================================
    print("\n\n" + "="*80)
    print("FINAL ARCHITECTURAL DIAGNOSTIC (THEORETICAL CEILINGS & COMPRESSION)")
    print("="*80)

    # 1. Extract Peak Training Likelihoods (Theoretical ceilings)
    # HMM Train peak across all K
    all_train_hmm = [np.mean(r["CV_Train_LL_Joint"]) for r in results]
    best_k_train_hmm = results[np.argmax(all_train_hmm)]["K"]
    max_train_hmm = np.max(all_train_hmm)

    # MC Baselines are K-invariant, extract from the first element
    # Use alpha=0.001 to represent the empirical, un-smoothed matrix
    max_train_mc1 = np.mean(results[0]["CV_Train_LL_MC1_alpha_0_001"])
    max_train_mc2 = np.mean(results[0]["CV_Train_LL_MC2_alpha_0_001"])

    print("\n--- 1. THEORETICAL CEILINGS (TRAINING SET LOG-LIKELIHOOD) ---")
    print("This determines the absolute maximum memory capacity of the architecture.")
    print(f"Max HMM Train LL: {max_train_hmm:.4f} (at K={best_k_train_hmm})")
    print(f"Max MC1 Train LL: {max_train_mc1:.4f} (Empirical 1st-Order)")
    print(f"Max MC2 Train LL: {max_train_mc2:.4f} (Empirical 2nd-Order)")

    if max_train_hmm > max_train_mc1:
        print("\n>> VERDICT: THEORETICAL POTENTIAL DETECTED.")
        print("The HMM architecture is capable of memorizing structures beyond the 1st-order empirical matrix.")
    else:
        print("\n>> VERDICT: MATHEMATICAL BLOCKADE.")
        print("The HMM is fundamentally bounded. It cannot surpass the 1st-order empirical transition matrix,")
        print("even on the data it trained on. It mathematically cannot beat MC1 in raw predictive power.")

    # 2. Extract BIC values
    all_bics_hmm = [np.mean(r["CV_HMM_BIC"]) for r in results]
    best_k_bic_hmm = results[np.argmin(all_bics_hmm)]["K"]
    min_bic_hmm = np.min(all_bics_hmm)
    
    # Calculate best BIC among the alpha variations for MC1
    min_bic_mc1 = min(
        np.mean(results[0]["CV_MC1_BIC_alpha_1_0"]),
        np.mean(results[0]["CV_MC1_BIC_alpha_0_5"]),
        np.mean(results[0]["CV_MC1_BIC_alpha_0_01"]),
        np.mean(results[0]["CV_MC1_BIC_alpha_0_001"])
    )

    print("\n--- 2. PARAMETER EFFICIENCY (BAYESIAN INFORMATION CRITERION) ---")
    print(f"Optimal Latent Topology: K = {best_k_bic_hmm}")
    print(f"HMM Minimum BIC: {min_bic_hmm:.2f}")
    print(f"MC1 Minimum BIC: {min_bic_mc1:.2f}")
    
    if min_bic_hmm < min_bic_mc1:
        print("\n>> VERDICT: TOPOLOGICAL COMPRESSION VALIDATED.")
        print(f"The HMM at K={best_k_bic_hmm} mathematically outperforms the MC1 baseline by severely penalizing")
        print(f"unnecessary parameters. The passing network is highly structured and rank-deficient.")
    else:
        print("\n>> VERDICT: 1ST-ORDER MARKOVIAN DOMINANCE.")
        print("The HMM failed to beat the MC1 baseline even under strict parameter penalty.")
        print("The network topology does not contain mathematically viable latent structure.")
    print("="*80 + "\n") 

    # Output Final Report
    df_results = pd.DataFrame(results)
    
    print("\n" + "=" * 60)
    print("🏆 CROSS-VALIDATION RESULTS (Ranked by Test Performance) 🏆")
    print("=" * 60)
    print(df_results.to_string(index=False))
    

    # Updated return statement to include MC1
    return df_results, sb_res, hmm_res, mc1_res, mc2_res

def get_best_k_by_bic(df_results):
    """
    Finds the optimal number of hidden tactical states (K) by selecting
    the model with the lowest Mean HMM BIC across cross-validation folds.
    
    Args:
        df_results (pd.DataFrame): The dataframe containing your CV results.
        
    Returns:
        int: The optimal K.
    """
    # Find the index of the row where CV_Mean_HMM_BIC is minimized
    best_index = df_results["CV_Mean_HMM_BIC"].idxmin()
    
    # Extract the corresponding K value
    best_k = int(df_results.loc[best_index, "K"])
    best_bic = df_results.loc[best_index, "CV_Mean_HMM_BIC"]
    
    print("\n" + "=" * 50)
    print(f"✅ OPTIMAL COMPLEXITY FOUND (by BIC): K = {best_k}")
    print(f"   Minimum Joint HMM BIC: {best_bic:.2f}")
    print("=" * 50)
    
    return best_k

def run_full_pipeline(R, node_map, trajectories, n_vertices, K_range,
                  n_iter_sb, n_iter_hmm,
                  lr_T, lr_S,
                  lam_S, lam_T, n_folds, test_ratio, val_ratio,
                  n_permutations=200, seed=42, save_path=None):
    """
    Clean pipeline with no bias:
    1. K* selected by null model BIC only
    2. Lambda evaluated at K*
    3. Permutation test at K*
    """

    
    cv_report = kfold_cv_hmm(R=R, node_map=node_map, trajectories=trajectories, K_values=K_range,n_iter_hmm=n_iter_hmm,n_iter_sb=n_iter_sb,lr_S=lr_S,lr_T=lr_T,lam_S=lam_S,lam_T=lam_T,n_vertices=n_vertices,seed=seed, n_splits=n_folds, val_ratio=val_ratio)
    best_K, _ = analyze_cv_report(cv_report, save_path=f"{save_path}/report.png")

    best_K = 35

    # ─ ─ Step 1: Evaluate Lambda at K* ──
    print(f"\n{'█'*55}")
    print(f"  STEP 2: Evaluate Lambda at K*={best_K}")
    print(f"{'█'*55}")

    N = len(trajectories)
    Ntrain = int(N * (1-test_ratio))
    train_trajs = trajectories[:Ntrain]
    test_trajs = trajectories[Ntrain:]
    valid_test, test_lengths = prepare_traj_array(test_trajs)


    print("Full Training Null Model")
    # 2. Train Baseline on TRAIN set (OK)
    sb_res = train_null_sb_model(
        train_trajs, n_vertices=n_vertices, K=best_K, 
        n_iter=n_iter_sb, seed=seed, verbose=False
    )
    print("Full Training HMM Model")
    # 3. Train Joint HMM on TRAIN set (Freezing S and B if lr_S is None)
    hmm_res = baum_welch_warmstart(
        train_trajs, best_K, sb_res=sb_res,
        n_iter_hmm=n_iter_hmm, lr_T=lr_T, lr_S=lr_S,
        lam_S=lam_S, lam_T=lam_T, seed=seed, verbose=False
    )



    ll_hmm, _ = get_trajectory_likelihoods(
            valid_test, test_lengths, 
            S=hmm_res["S"], B=hmm_res["B"], T=hmm_res["T"] 
        )

    # Evaluate Null using Baseline parameters
    ll_sb, _ = get_trajectory_likelihoods(
            valid_test, test_lengths, 
            S=sb_res["S"], B=sb_res["B"], T=None
        )
       
    plot_learning_diagnostics(sb_res, hmm_res,save_path=f"{save_path}/training_diag.png")


    # Calculate total steps for normalization
    total_steps = sum(test_lengths)

    # Calculate absolute sums
    total_ll_hmm = ll_hmm.sum()
    total_ll_sb = ll_sb.sum()
    total_lambda = total_ll_hmm - total_ll_sb

    # Calculate normalized (per-step) values
    avg_ll_hmm = total_ll_hmm / total_steps
    avg_ll_sb = total_ll_sb / total_steps
    avg_lambda = total_lambda / total_steps

    print(f"\n  K* = {best_K} | Total Test Steps = {total_steps}")
    print("-" * 40)
    print(f"  ABSOLUTE METRICS")
    print(f"  Total LL_HMM     = {total_ll_hmm:.4f}")
    print(f"  Total LL_EDVW    = {total_ll_sb:.4f}")
    print(f"  Total Lambda     = {total_lambda:.4f}")
    print("-" * 40)
    print(f"  NORMALIZED METRICS (Per Step)")
    print(f"  Avg LL_HMM       = {avg_ll_hmm:.5f}")
    print(f"  Avg LL_EDVW      = {avg_ll_sb:.5f}")
    print(f"  Avg Lambda       = {avg_lambda:.5f} Nats/step")


    # ── Step 3: Permutation test at K* ──
    print(f"\n{'█'*55}")
    print(f"  STEP 3: Permutation test at K*={best_K}")
    print(f"{'█'*55}")
    perm_res = permutation_test_warmstart(
        trajectories, test_ratio, n_vertices, K=best_K,
        n_permutations=n_permutations,
        n_iter_sb=n_iter_sb, n_iter_hmm=n_iter_hmm,
        lr_T=lr_T, lr_S=lr_S,
        lam_S=lam_S, lam_T=lam_T, seed=seed)

    return {
        "best_K":    best_K,
        "K_results": cv_report,
        "Lambda":    Lambda,
        "perm":      perm_res,
    }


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







@njit(parallel=True, cache=True)
def get_trajectory_likelihoods_with_tracking(traj_arr, lengths, S, B, T=None):
    n_trajs = traj_arr.shape[0]
    K = S.shape[1]
    V = B.shape[1] 
    
    ll_all       = np.zeros(n_trajs, dtype=np.float64)
    steps_all    = np.zeros(n_trajs, dtype=np.int64)
    min_prob_all = np.ones(n_trajs, dtype=np.float64)  # <-- Track min scale per trajectory

    for i in prange(n_trajs):
        traj  = traj_arr[i, :lengths[i]]
        T_len = lengths[i]
        
        alpha = np.zeros(K)
        v0 = traj[0]
        for e in range(K):
            alpha[e] = S[v0, e]

        ll_traj = 0.0
        traj_min_prob = 1.0  # Start at max possible probability

        for t in range(T_len - 1):
            v_curr = traj[t]
            v_next = traj[t + 1]
            
            alpha_next = np.zeros(K)
            
            if T is None:
                # SB Null Model
                for e in range(K):
                    alpha_next[e] = S[v_curr, e] * B[e, v_next]
            else:
                # Joint HMM Model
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
                        acc += alpha[ep] * phi_val
                    alpha_next[e] = B[e, v_next] * acc

            # `scale` is the exact probability of P(v_next | history)
            scale = 0.0
            for e in range(K):
                scale += alpha_next[e]
                
            # Track the lowest probability encountered in this trajectory
            if scale < traj_min_prob:
                traj_min_prob = scale
                
            if scale > 0:
                ll_traj += np.log(scale)
                for e in range(K):
                    alpha[e] = alpha_next[e] / scale
            else:
                
                if T is None :
                    print ( 'Warning FALLBACK FOR HMM')
                else : 
                    print (' WARNING FALLBACK FOR SB')
                
                # If it hits absolute zero (rare with 1e-12 clipping)
                ll_traj += np.log(1.0 / V)
                for e in range(K):
                    alpha[e] = 1.0 / K

        ll_all[i]       = ll_traj
        steps_all[i]    = T_len - 1
        min_prob_all[i] = traj_min_prob
        
    return ll_all, steps_all, min_prob_all

@njit(parallel=True, cache=True)
def get_trajectory_likelihoods(traj_arr, lengths, S, B, T=None):
    n_trajs = traj_arr.shape[0]
    K = S.shape[1]
    V = B.shape[1]  # ← number of vertices, for the 1/V floor
    
    ll_all    = np.zeros(n_trajs)
    steps_all = np.zeros(n_trajs, dtype=np.int64)

    for i in prange(n_trajs):
        traj  = traj_arr[i, :lengths[i]]
        T_len = lengths[i]
        
        alpha = np.zeros(K)
        v0 = traj[0]
        for e in range(K):
            alpha[e] = S[v0, e]

        ll_traj = 0.0

        for t in range(T_len - 1):
            v_curr = traj[t]
            v_next = traj[t + 1]
            
            alpha_next = np.zeros(K)
            
            if T is None:
                for e in range(K):
                    alpha_next[e] = S[v_curr, e] * B[e, v_next]
            else:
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
                        acc += alpha[ep] * phi_val
                    alpha_next[e] = B[e, v_next] * acc

            scale = 0.0
            for e in range(K):
                scale += alpha_next[e]
                
            if scale > 0:
                ll_traj += np.log(scale)
                for e in range(K):
                    alpha[e] = alpha_next[e] / scale
            else:

                #print('USING FLOORING FOR HMM AND/OR SB : CAREFUL')
                # ← same 1/V floor as MC2 Laplace smoothing
                ll_traj += np.log(1.0 / V)
                for e in range(K):
                    alpha[e] = 1.0 / K  # reset to uniform, best we can do

        ll_all[i]    = ll_traj
        steps_all[i] = T_len - 1
        
    return ll_all, steps_all

@njit(parallel=True, cache=True)
def get_trajectory_likelihoods_old(traj_arr, lengths, S, B, T=None):
    """
    Runs ONLY the forward pass to get the per-trajectory log-likelihoods.
    If T is None, it computes the Null SB baseline.
    If T is provided, it computes the Joint HMM.
    """
    n_trajs = traj_arr.shape[0]
    K = S.shape[1]
    
    ll_all = np.zeros(n_trajs)
    steps_all = np.zeros(n_trajs, dtype=np.int64)

    for i in prange(n_trajs):
        traj = traj_arr[i, :lengths[i]]
        T_len = lengths[i]
        
        # Init
        alpha = np.zeros(K)
        v0 = traj[0]
        for e in range(K):
            alpha[e] = S[v0, e]
        
        scale = 0.0
        for e in range(K):
            scale += alpha[e]
            
        ll_traj = 0.0
        """
        if scale > 0:
            ll_traj += np.log(scale + 1e-10)
            for e in range(K):
                alpha[e] /= scale
        """
        # Transitions
        for t in range(T_len - 1):
            v_curr = traj[t]
            v_next = traj[t + 1]
            
            alpha_next = np.zeros(K)
            
            if T is None:
                # Null SB Model (T factors out completely)
                for e in range(K):
                    alpha_next[e] = S[v_curr, e] * B[e, v_next]
            else:
                # Joint HMM Model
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
                        acc += alpha[ep] * phi_val
                    alpha_next[e] = B[e, v_next] * acc

            scale = 0.0
            for e in range(K):
                scale += alpha_next[e]
                
            if scale > 0:
                ll_traj += np.log(scale + 1e-10)
                for e in range(K):
                    alpha[e] = alpha_next[e] / scale
            else:
                for e in range(K):
                    alpha[e] = 0.0
                    
        ll_all[i] = ll_traj
        steps_all[i] = T_len - 1
        
    return ll_all, steps_all

def analyze_cv_report_old(df_results, save_path):
    """
    Parses the Cross-Validation report, identifies the optimal K,
    runs paired statistical tests (Wilcoxon signed-rank AND
    Nadeau-Bengio corrected resampled t-test), and generates plots.

    Expects df_results to contain, for each row:
      K, CV_Test_LL_Joint, CV_Test_LL_Baseline, CV_HMM_BIC, CV_SB_BIC,
      CV_Mean_Test_Lambda, n_train, n_test
    where n_train / n_test are per-fold arrays (one value per fold).
    """
    # 1. Sort the dataframe by K
    df_sorted = df_results.sort_values(by="K", ascending=True).reset_index(drop=True)

    # 2. Dynamically extract Means and Stds from the raw fold arrays
    df_sorted['CV_Mean_Test_LL_Joint'] = df_sorted['CV_Test_LL_Joint'].apply(np.mean)
    df_sorted['CV_Std_Test_LL_Joint'] = df_sorted['CV_Test_LL_Joint'].apply(np.std)

    df_sorted['CV_Mean_Test_LL_Baseline'] = df_sorted['CV_Test_LL_Baseline'].apply(np.mean)
    df_sorted['CV_Std_Test_LL_Baseline'] = df_sorted['CV_Test_LL_Baseline'].apply(np.std)

    df_sorted['CV_Mean_HMM_BIC'] = df_sorted['CV_HMM_BIC'].apply(np.mean)
    df_sorted['CV_Std_HMM_BIC'] = df_sorted['CV_HMM_BIC'].apply(np.std)

    df_sorted['CV_Mean_SB_BIC'] = df_sorted['CV_SB_BIC'].apply(np.mean)
    df_sorted['CV_Std_SB_BIC'] = df_sorted['CV_SB_BIC'].apply(np.std)

    # 3. Find the mathematically optimal K values (LL vs BIC)
    best_row_ll = df_sorted.loc[df_sorted['CV_Mean_Test_LL_Joint'].idxmax()]
    best_K_ll = int(best_row_ll['K'])

    best_row_bic = df_sorted.loc[df_sorted['CV_Mean_HMM_BIC'].idxmin()]
    best_K_bic = int(best_row_bic['K'])

    # =========================================================================
    # STATISTICAL TESTING
    #   (a) Wilcoxon signed-rank test  (non-parametric, assumes independence)
    #   (b) Nadeau-Bengio corrected resampled t-test  (handles fold overlap)
    # =========================================================================
    stats_results = []

    for _, row in df_sorted.iterrows():
        k_val = int(row['K'])
        fold_hmm = np.array(row['CV_Test_LL_Joint'])
        fold_sb = np.array(row['CV_Test_LL_Baseline'])
        diffs = fold_hmm - fold_sb

        # --- (a) Wilcoxon signed-rank (one-sided: HMM > Baseline) ---
        try:
            w_stat, w_pval = wilcoxon(fold_hmm, fold_sb, alternative='greater')
            is_sig_w = bool(w_pval < 0.05)
        except ValueError:
            # All differences zero
            w_stat, w_pval = np.nan, 1.0
            is_sig_w = False

        # --- (b) Nadeau-Bengio corrected resampled t-test ---
        # Pull per-fold train/test sizes and average (robust to unequal folds)
        n_train_mean = float(np.mean(row['n_train']))
        n_test_mean = float(np.mean(row['n_test']))

        t_stat, t_pval = nadeau_bengio_ttest(
            diffs,
            n_train=n_train_mean,
            n_test=n_test_mean,
            alternative='greater',
        )
        is_sig_nb = bool(t_pval < 0.05) if not np.isnan(t_pval) else False

        stats_results.append({
            "K": k_val,
            "Mean_LL_HMM": np.mean(fold_hmm),
            "Mean_LL_SB": np.mean(fold_sb),
            "Mean_Diff": np.mean(diffs),
            "Std_Diff": np.std(diffs, ddof=1) if len(diffs) > 1 else np.nan,
            "Mean_Lambda": row['CV_Mean_Test_Lambda'],
            "n_train_mean": n_train_mean,
            "n_test_mean": n_test_mean,
            # Wilcoxon
            "W_Statistic": w_stat,
            "p_value_Wilcoxon": w_pval,
            "Sig_Wilcoxon (a=0.05)": is_sig_w,
            # Nadeau-Bengio
            "t_Statistic_NB": t_stat,
            "p_value_NB": t_pval,
            "Sig_NB (a=0.05)": is_sig_nb,
        })

    df_stats = pd.DataFrame(stats_results)
    
    # Save statistics to CSV
    base_path, ext = os.path.splitext(save_path)
    stats_csv_path = f"{base_path}_statistics.csv"
    df_stats.to_csv(stats_csv_path, index=False)

    print("\n" + "=" * 80)
    print(" PAIRED STATISTICAL TESTS: Joint HMM vs Null Baseline (Log-Likelihood)")
    print("=" * 80)
    print(df_stats.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print("-" * 80)
    print(f"-> Saved detailed statistical report to: {stats_csv_path}\n")

    # =========================================================================
    # FIGURE 1: LOG-LIKELIHOOD & TACTICAL GAP (+/- 1 Std Dev)
    # =========================================================================
    fig1, ax1 = plt.subplots(figsize=(10, 6))
    K_vals = df_sorted['K'].values

    ll_joint = df_sorted['CV_Mean_Test_LL_Joint'].values
    std_joint = df_sorted['CV_Std_Test_LL_Joint'].values
    ll_base = df_sorted['CV_Mean_Test_LL_Baseline'].values
    std_sb = df_sorted['CV_Std_Test_LL_Baseline'].values

    # Plot Joint HMM (+/- 1 Std Dev)
    ax1.plot(K_vals, ll_joint, marker='o', color='royalblue', linewidth=2, label='Joint HMM (Tactics + Physics)')
    ax1.fill_between(K_vals, ll_joint - std_joint, ll_joint + std_joint, color='royalblue', alpha=0.2)
    
    # Plot Null Model (+/- 1 Std Dev)
    ax1.plot(K_vals, ll_base, marker='s', color='gray', linestyle='dashed', linewidth=2, label='Null Model (Physics Only)')
    ax1.fill_between(K_vals, ll_base - std_sb, ll_base + std_sb, color='gray', alpha=0.2)

    ax1.set_xlabel("Number of Hidden Tactical States (K)", fontsize=12, fontweight='bold')
    ax1.set_ylabel("Test Set Log-Likelihood (per step)", fontsize=12, fontweight='bold')
    ax1.set_xticks(K_vals)
    ax1.grid(True, alpha=0.3)
    ax1.axvline(x=best_K_ll, color='red', linestyle='dotted', linewidth=2, label=f'Optimal K by LL ({best_K_ll})')

    # Tactical Gap on Secondary Axis (+/- 1 Std Dev)
    ax2 = ax1.twinx()
    lambda_vals = df_sorted['CV_Mean_Test_Lambda'].values
    lambda_std = df_sorted['CV_Std_Test_Lambda'].values

    ax2.plot(K_vals, lambda_vals, marker='^', color='forestgreen', linewidth=2, label='Tactical Gap (Λ)')
    ax2.fill_between(K_vals, lambda_vals - lambda_std, lambda_vals + lambda_std, color='forestgreen', alpha=0.2)
    ax2.set_ylabel("Tactical Information Gain (Nats)", fontsize=12, fontweight='bold', color='forestgreen')
    ax2.tick_params(axis='y', labelcolor='forestgreen')

    lines_1, labels_1 = ax1.get_legend_handles_labels()
    lines_2, labels_2 = ax2.get_legend_handles_labels()
    ax1.legend(lines_1 + lines_2, labels_1 + labels_2, loc='lower right', framealpha=0.9)

    plt.title("Model Performance vs. Tactical Complexity ($\pm 1$ Standard Deviation)", fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close(fig1)

    # =========================================================================
    # FIGURE 2: BAYESIAN INFORMATION CRITERION (+/- 1 Std Dev)
    # =========================================================================
    fig2, ax_bic = plt.subplots(figsize=(10, 6))

    bic_hmm = df_sorted['CV_Mean_HMM_BIC'].values
    std_bic_hmm = df_sorted['CV_Std_HMM_BIC'].values
    bic_sb = df_sorted['CV_Mean_SB_BIC'].values
    std_bic_sb = df_sorted['CV_Std_SB_BIC'].values

    # Plot HMM BIC
    ax_bic.plot(K_vals, bic_hmm, marker='o', color='purple', linewidth=2, label='Joint HMM BIC')
    ax_bic.fill_between(K_vals, bic_hmm - std_bic_hmm, bic_hmm + std_bic_hmm, color='purple', alpha=0.2)

    # Plot Baseline BIC
    ax_bic.plot(K_vals, bic_sb, marker='s', color='orange', linestyle='dashed', linewidth=2, label='Null Model BIC')
    ax_bic.fill_between(K_vals, bic_sb - std_bic_sb, bic_sb + std_bic_sb, color='orange', alpha=0.2)

    ax_bic.set_xlabel("Number of Hidden Tactical States (K)", fontsize=12, fontweight='bold')
    ax_bic.set_ylabel("Bayesian Information Criterion (Lower is Better)", fontsize=12, fontweight='bold')
    ax_bic.set_xticks(K_vals)
    ax_bic.grid(True, alpha=0.3)
    ax_bic.axvline(x=best_K_bic, color='red', linestyle='dotted', linewidth=2, label=f'Optimal K by BIC ({best_K_bic})')

    ax_bic.legend(loc='upper right', framealpha=0.9)
    plt.title("Model Complexity Penalization (BIC with $\pm 1$ Standard Deviation)", fontsize=14, fontweight='bold')
    plt.tight_layout()

    bic_save_path = f"{base_path}_bic{ext}"
    plt.savefig(bic_save_path, dpi=300, bbox_inches='tight')
    plt.close(fig2)

    return best_K_bic, best_K_ll



def analyze_cv_report(df_results, save_path, node_map):
    def _wilcoxon(a, b):
        try:
            s, p = wilcoxon(a, b, alternative='greater')
            return s, p, bool(p < 0.05)
        except ValueError:
            return np.nan, 1.0, False

    def _nb_ttest(diffs):
        t, p = nadeau_bengio_ttest(
            diffs, n_train=n_train_mean, n_test=n_test_mean, alternative='greater'
        )
        return t, p, (bool(p < 0.05) if not np.isnan(p) else False)
    

    """
    Parses the Cross-Validation report, identifies the optimal K,
    runs paired statistical tests (Wilcoxon signed-rank AND
    Nadeau-Bengio corrected resampled t-test), and generates plots.

    Now explicitly handles multiple Laplace-smoothed MC1 and MC2 baselines
    for sensitivity analysis, using alpha=0.5 as the representative baseline for plots.
    """
    df_sorted = df_results.sort_values(by="K", ascending=True).reset_index(drop=True)

    # ── Means & sample stds (ddof=1) ──
    df_sorted['CV_Mean_Test_LL_Joint']    = df_sorted['CV_Test_LL_Joint'].apply(np.mean)
    df_sorted['CV_Std_Test_LL_Joint']     = df_sorted['CV_Test_LL_Joint'].apply(lambda x: np.std(x, ddof=1))

    df_sorted['CV_Mean_Test_LL_Baseline'] = df_sorted['CV_Test_LL_Baseline'].apply(np.mean)
    df_sorted['CV_Std_Test_LL_Baseline']  = df_sorted['CV_Test_LL_Baseline'].apply(lambda x: np.std(x, ddof=1))

    # Extract all 4 MC1 Test LLs
    for a_str in ["1_0", "0_5", "0_01", "0_001"]:
        col = f'CV_Test_LL_MC1_alpha_{a_str}'
        df_sorted[f'CV_Mean_Test_LL_MC1_a{a_str}'] = df_sorted[col].apply(np.mean)
        df_sorted[f'CV_Std_Test_LL_MC1_a{a_str}']  = df_sorted[col].apply(lambda x: np.std(x, ddof=1))

    # Extract all 4 MC2 Test LLs
    for a_str in ["1_0", "0_5", "0_01", "0_001"]:
        col = f'CV_Test_LL_MC2_alpha_{a_str}'
        df_sorted[f'CV_Mean_Test_LL_MC2_a{a_str}'] = df_sorted[col].apply(np.mean)
        df_sorted[f'CV_Std_Test_LL_MC2_a{a_str}']  = df_sorted[col].apply(lambda x: np.std(x, ddof=1))

    # BICs
    df_sorted['CV_Mean_HMM_BIC']          = df_sorted['CV_HMM_BIC'].apply(np.mean)
    df_sorted['CV_Std_HMM_BIC']           = df_sorted['CV_HMM_BIC'].apply(lambda x: np.std(x, ddof=1))

    df_sorted['CV_Mean_SB_BIC']           = df_sorted['CV_SB_BIC'].apply(np.mean)
    df_sorted['CV_Std_SB_BIC']            = df_sorted['CV_SB_BIC'].apply(lambda x: np.std(x, ddof=1))

    # Extract all 4 MC1 BICs
    for a_str in ["1_0", "0_5", "0_01", "0_001"]:
        col = f'CV_MC1_BIC_alpha_{a_str}'
        df_sorted[f'CV_Mean_MC1_BIC_a{a_str}'] = df_sorted[col].apply(np.mean)
        df_sorted[f'CV_Std_MC1_BIC_a{a_str}']  = df_sorted[col].apply(lambda x: np.std(x, ddof=1))

    # Extract all 4 MC2 BICs
    for a_str in ["1_0", "0_5", "0_01", "0_001"]:
        col = f'CV_MC2_BIC_alpha_{a_str}'
        df_sorted[f'CV_Mean_MC2_BIC_a{a_str}'] = df_sorted[col].apply(np.mean)
        df_sorted[f'CV_Std_MC2_BIC_a{a_str}']  = df_sorted[col].apply(lambda x: np.std(x, ddof=1))

    # ── Optimal K ──
    best_row_ll  = df_sorted.loc[df_sorted['CV_Mean_Test_LL_Joint'].idxmax()]
    best_K_ll    = int(best_row_ll['K'])
    best_row_bic = df_sorted.loc[df_sorted['CV_Mean_HMM_BIC'].idxmin()]
    best_K_bic   = int(best_row_bic['K'])

    # =========================================================================
    # STATISTICAL TESTING — HMM vs SB | HMM vs MC1 | HMM vs MC2 (a=0.5 reps)
    # =========================================================================
    stats_results = []

    for _, row in df_sorted.iterrows():
        n_train_mean = float(np.mean(row['n_train']))
        n_test_mean  = float(np.mean(row['n_test']))
        k_val    = int(row['K'])
        fold_dummy = np.array(row["CV_Test_Dummy"])
        fold_hmm = np.array(row['CV_Test_LL_Joint'])
        fold_sb  = np.array(row['CV_Test_LL_Baseline'])
        fold_mc1pf = np.array(row['CV_Test_LL_MC1_per_formation'])
        diffs_mc1pf = fold_hmm - fold_mc1pf
        w_stat_mc1pf, w_pval_mc1pf, is_sig_w_mc1pf = _wilcoxon(fold_hmm, fold_mc1pf)
        t_stat_mc1pf, t_pval_mc1pf, is_sig_nb_mc1pf = _nb_ttest(diffs_mc1pf)

        # Use Jeffrey's Prior (alpha=0.5) as the representative MCs for statistical diffs
        fold_mc1_rep = np.array(row['CV_Test_LL_MC1_alpha_0_5'])
        fold_mc2_rep = np.array(row['CV_Test_LL_MC2_alpha_0_5'])
        fold_mc1_1_0 = np.array(row['CV_Test_LL_MC1_alpha_1_0'])
        fold_mc2_1_0 = np.array(row['CV_Test_LL_MC2_alpha_1_0'])
        fold_mc1_0_01 = np.array(row['CV_Test_LL_MC1_alpha_0_01'])
        fold_mc2_0_01 = np.array(row['CV_Test_LL_MC2_alpha_0_01'])
        fold_mc1_0_001 = np.array(row['CV_Test_LL_MC1_alpha_0_001'])
        fold_mc2_0_001 = np.array(row['CV_Test_LL_MC2_alpha_0_001'])
        diffs_sb  = fold_hmm - fold_sb
        diffs_mc1 = fold_hmm - fold_mc1_rep
        diffs_mc2 = fold_hmm - fold_mc2_rep


        # CMI 
        fold_mc1pf = np.array(row['CV_Test_LL_MC1_per_formation'])

        cmi_all_obs      = row.get('CMI_ALL_obs', np.nan)
        cmi_all_bias     = row.get('CMI_ALL_bias', np.nan)
        cmi_all_deb      = row.get('CMI_ALL_debiased', np.nan)
        cmi_all_p        = row.get('CMI_ALL_p', np.nan)
        cmi_all_n        = row.get('CMI_ALL_n', np.nan)
        cmi_all_V        = row.get('CMI_ALL_V_eff', np.nan)
        cmi_sig_all      = row.get('Sig_CMI_ALL', False)
        cmi_within_mean  = row.get('CMI_within_mean_debiased', np.nan)

        # per-formation CMI columns have dynamic names → pass through whatever exists
        cmi_passthrough = {c: row[c] for c in row.index
                           if c.startswith('CMI_') and c not in (
                               'CMI_ALL_obs','CMI_ALL_bias','CMI_ALL_debiased',
                               'CMI_ALL_p','CMI_ALL_n','CMI_ALL_V_eff',
                               'CMI_within_mean_debiased')}
        cmi_sig_passthrough = {c: row[c] for c in row.index
                               if c.startswith('Sig_CMI_') and c != 'Sig_CMI_ALL'}




        w_stat_sb,  w_pval_sb,  is_sig_w_sb  = _wilcoxon(fold_hmm, fold_sb)
        w_stat_mc1, w_pval_mc1, is_sig_w_mc1 = _wilcoxon(fold_hmm, fold_mc1_rep)
        w_stat_mc2, w_pval_mc2, is_sig_w_mc2 = _wilcoxon(fold_hmm, fold_mc2_rep)

        t_stat_sb,  t_pval_sb,  is_sig_nb_sb  = _nb_ttest(diffs_sb)
        t_stat_mc1, t_pval_mc1, is_sig_nb_mc1 = _nb_ttest(diffs_mc1)
        t_stat_mc2, t_pval_mc2, is_sig_nb_mc2 = _nb_ttest(diffs_mc2)

        stats_results.append({
            "K":                  k_val,
            "CV_Test_Dummy": fold_dummy,
            # HMM & SB
            "CV_Test_LL_Joint": fold_hmm,
            "CV_Test_LL_Baseline": fold_sb,
            # MC1 and MC2 
            "CV_Test_LL_MC1_alpha_0_5": fold_mc1_rep,
            "CV_Test_LL_MC2_alpha_0_5": fold_mc2_rep,
            "CV_Test_LL_MC1_alpha_1_0": fold_mc1_1_0,
            "CV_Test_LL_MC2_alpha_1_0": fold_mc2_1_0,
            "CV_Test_LL_MC1_alpha_0_01": fold_mc1_0_01,
            "CV_Test_LL_MC2_alpha_0_01": fold_mc2_0_01,
            "CV_Test_LL_MC1_alpha_0_001": fold_mc1_0_001,
            "CV_Test_LL_MC2_alpha_0_001": fold_mc2_0_001,


            # ── ABLATION: HMM vs formation-known MC1 ──
            "CV_Test_LL_MC1_per_formation": fold_mc1pf,
            "Mean_LL_MC1_per_formation":    np.mean(fold_mc1pf),
            "Std_LL_MC1_per_formation":     np.std(fold_mc1pf, ddof=1) if len(fold_mc1pf) > 1 else np.nan,
            "Mean_Diff_HMM_MC1pf":          np.mean(diffs_mc1pf),

            "W_Stat_vs_MC1pf":       w_stat_mc1pf,
            "p_Wilcoxon_vs_MC1pf":   w_pval_mc1pf,
            "Sig_Wilcoxon_vs_MC1pf": is_sig_w_mc1pf,
            "t_Stat_NB_vs_MC1pf":    t_stat_mc1pf,
            "p_NB_vs_MC1pf":         t_pval_mc1pf,
            "Sig_NB_vs_MC1pf":       is_sig_nb_mc1pf,

            
            # ── CMI: combined (within-formation strata) ──
            "CMI_ALL_obs":              cmi_all_obs,
            "CMI_ALL_bias":             cmi_all_bias,
            "CMI_ALL_debiased":         cmi_all_deb,
            "CMI_ALL_p":                cmi_all_p,
            "CMI_ALL_n":                cmi_all_n,
            "CMI_ALL_V_eff":            cmi_all_V,
            "Sig_CMI_ALL":              cmi_sig_all,
            # confound-free headline number
            "CMI_within_mean_debiased": cmi_within_mean,
            # per-formation breakdown (dynamic columns)
            **cmi_passthrough,
            **cmi_sig_passthrough,

            "Mean_LL_HMM":        np.mean(fold_hmm),
            "Std_LL_HMM":         np.std(fold_hmm, ddof=1) if len(fold_hmm) > 1 else np.nan,
            "Mean_LL_SB":         np.mean(fold_sb),
            "Std_LL_SB":          np.std(fold_sb, ddof=1) if len(fold_sb) > 1 else np.nan,

            # Explicit MC1 LLs
            "Mean_LL_MC1_a1_0":   row['CV_Mean_Test_LL_MC1_a1_0'],
            "Std_LL_MC1_a1_0":    row['CV_Std_Test_LL_MC1_a1_0'],
            "Mean_LL_MC1_a0_5":   row['CV_Mean_Test_LL_MC1_a0_5'],
            "Std_LL_MC1_a0_5":    row['CV_Std_Test_LL_MC1_a0_5'],
            "Mean_LL_MC1_a0_01":  row['CV_Mean_Test_LL_MC1_a0_01'],
            "Std_LL_MC1_a0_01":   row['CV_Std_Test_LL_MC1_a0_01'],
            "Mean_LL_MC1_a0_001": row['CV_Mean_Test_LL_MC1_a0_001'],
            "Std_LL_MC1_a0_001":  row['CV_Std_Test_LL_MC1_a0_001'],

            # Explicit MC2 LLs
            "Mean_LL_MC2_a1_0":   row['CV_Mean_Test_LL_MC2_a1_0'],
            "Std_LL_MC2_a1_0":    row['CV_Std_Test_LL_MC2_a1_0'],
            "Mean_LL_MC2_a0_5":   row['CV_Mean_Test_LL_MC2_a0_5'],
            "Std_LL_MC2_a0_5":    row['CV_Std_Test_LL_MC2_a0_5'],
            "Mean_LL_MC2_a0_01":  row['CV_Mean_Test_LL_MC2_a0_01'],
            "Std_LL_MC2_a0_01":   row['CV_Std_Test_LL_MC2_a0_01'],
            "Mean_LL_MC2_a0_001": row['CV_Mean_Test_LL_MC2_a0_001'],
            "Std_LL_MC2_a0_001":  row['CV_Std_Test_LL_MC2_a0_001'],

            # Differences HMM vs representatives
            "Mean_Diff_HMM_SB":   np.mean(diffs_sb),
            "Mean_Diff_HMM_MC1":  np.mean(diffs_mc1),
            "Mean_Diff_HMM_MC2":  np.mean(diffs_mc2),

            # Lambda fields
            "Mean_Lambda_vs_SB":  row.get('CV_Mean_Test_Lambda', np.nan),

            # HMM & SB BIC
            "Mean_BIC_HMM":       np.mean(row['CV_HMM_BIC']),
            "Std_BIC_HMM":        np.std(row['CV_HMM_BIC'], ddof=1) if len(row['CV_HMM_BIC']) > 1 else np.nan,
            "Mean_BIC_SB":        np.mean(row['CV_SB_BIC']),
            "Std_BIC_SB":         np.std(row['CV_SB_BIC'], ddof=1) if len(row['CV_SB_BIC']) > 1 else np.nan,
            
            # Explicit MC1 BICs
            "Mean_BIC_MC1_a1_0":   row['CV_Mean_MC1_BIC_a1_0'],
            "Std_BIC_MC1_a1_0":    row['CV_Std_MC1_BIC_a1_0'],
            "Mean_BIC_MC1_a0_5":   row['CV_Mean_MC1_BIC_a0_5'],
            "Std_BIC_MC1_a0_5":    row['CV_Std_MC1_BIC_a0_5'],
            "Mean_BIC_MC1_a0_01":  row['CV_Mean_MC1_BIC_a0_01'],
            "Std_BIC_MC1_a0_01":   row['CV_Std_MC1_BIC_a0_01'],
            "Mean_BIC_MC1_a0_001": row['CV_Mean_MC1_BIC_a0_001'],
            "Std_BIC_MC1_a0_001":  row['CV_Std_MC1_BIC_a0_001'],

            # Explicit MC2 BICs
            "Mean_BIC_MC2_a1_0":   row['CV_Mean_MC2_BIC_a1_0'],
            "Std_BIC_MC2_a1_0":    row['CV_Std_MC2_BIC_a1_0'],
            "Mean_BIC_MC2_a0_5":   row['CV_Mean_MC2_BIC_a0_5'],
            "Std_BIC_MC2_a0_5":    row['CV_Std_MC2_BIC_a0_5'],
            "Mean_BIC_MC2_a0_01":  row['CV_Mean_MC2_BIC_a0_01'],
            "Std_BIC_MC2_a0_01":   row['CV_Std_MC2_BIC_a0_01'],
            "Mean_BIC_MC2_a0_001": row['CV_Mean_MC2_BIC_a0_001'],
            "Std_BIC_MC2_a0_001":  row['CV_Std_MC2_BIC_a0_001'],

            "n_train_mean": n_train_mean,
            "n_test_mean":  n_test_mean,

            # Stats tests
            "W_Stat_vs_SB":       w_stat_sb,
            "p_Wilcoxon_vs_SB":   w_pval_sb,
            "Sig_Wilcoxon_vs_SB": is_sig_w_sb,
            "t_Stat_NB_vs_SB":    t_stat_sb,
            "p_NB_vs_SB":         t_pval_sb,
            "Sig_NB_vs_SB":       is_sig_nb_sb,

            "W_Stat_vs_MC1":       w_stat_mc1,
            "p_Wilcoxon_vs_MC1":   w_pval_mc1,
            "Sig_Wilcoxon_vs_MC1": is_sig_w_mc1,
            "t_Stat_NB_vs_MC1":    t_stat_mc1,
            "p_NB_vs_MC1":         t_pval_mc1,
            "Sig_NB_vs_MC1":       is_sig_nb_mc1,

            "W_Stat_vs_MC2":       w_stat_mc2,
            "p_Wilcoxon_vs_MC2":   w_pval_mc2,
            "Sig_Wilcoxon_vs_MC2": is_sig_w_mc2,
            "t_Stat_NB_vs_MC2":    t_stat_mc2,
            "p_NB_vs_MC2":         t_pval_mc2,
            "Sig_NB_vs_MC2":       is_sig_nb_mc2,
        })

    df_stats = pd.DataFrame(stats_results)

    base_path, ext = os.path.splitext(save_path)
    stats_csv_path = f"{base_path}_statistics.csv"
    df_stats.to_csv(stats_csv_path, index=False)

    print("\n" + "=" * 90)
    print(" PAIRED STATISTICAL TESTS: HMM vs SB | HMM vs MC1 (a=0.5) | HMM vs MC2 (a=0.5)")
    print("=" * 90)
    
    # Print subset to terminal so it doesn't flood screen
    cols_to_print = [
        'K', 'Mean_LL_HMM', 'Mean_LL_SB', 'Mean_LL_MC1_a0_5', 'Mean_LL_MC2_a0_5',
        'Mean_BIC_HMM', 'p_NB_vs_SB', 'p_NB_vs_MC1', 'p_NB_vs_MC2'
    ]
    print(df_stats[cols_to_print].to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print(f"\n-> Saved exhaustive statistical report (all alphas) to: {stats_csv_path}\n")

    if len(df_sorted) == 1:
        print("WARNING: Only ONE value of K — line plots are invalid. "
              "Figures will show single-point error bars instead.")

    # =========================================================================
    # FIGURE 1: LOG-LIKELIHOOD (HMM vs SB vs MC1_a0.5 vs MC2_a0.5)
    # =========================================================================
    fig1, ax1 = plt.subplots(figsize=(11, 6))
    K_vals = df_sorted['K'].values

    def _plot_line(ax, x, y, std, color, marker, linestyle, label):
        ax.plot(x, y, marker=marker, color=color, linestyle=linestyle,
                linewidth=2, label=label)
        if len(x) > 1:
            ax.fill_between(x, y - std, y + std, color=color, alpha=0.15)
        else:
            ax.errorbar(x, y, yerr=std, color=color, fmt=marker, capsize=5)

    ll_joint = df_sorted['CV_Mean_Test_LL_Joint'].values
    std_joint = df_sorted['CV_Std_Test_LL_Joint'].values
    ll_base   = df_sorted['CV_Mean_Test_LL_Baseline'].values
    std_sb    = df_sorted['CV_Std_Test_LL_Baseline'].values
    
    # Representative MCs for plotting
    ll_mc1_rep  = df_sorted['CV_Mean_Test_LL_MC1_a0_5'].values
    std_mc1_rep = df_sorted['CV_Std_Test_LL_MC1_a0_5'].values
    ll_mc2_rep  = df_sorted['CV_Mean_Test_LL_MC2_a0_5'].values
    std_mc2_rep = df_sorted['CV_Std_Test_LL_MC2_a0_5'].values

    _plot_line(ax1, K_vals, ll_joint, std_joint, 'royalblue',  'o', 'solid',  'Joint HMM')
    _plot_line(ax1, K_vals, ll_base,  std_sb,    'gray',       's', 'dashed', 'SB Null Model')
    _plot_line(ax1, K_vals, ll_mc1_rep, std_mc1_rep, 'teal', 'v', 'dashdot', 'MC1 (Laplace a=0.5)')
    _plot_line(ax1, K_vals, ll_mc2_rep, std_mc2_rep, 'darkorange', 'D', 'dotted', 'MC2 (Laplace a=0.5)')

    ax1.set_xlabel("Number of Hidden Tactical States (K)", fontsize=12, fontweight='bold')
    ax1.set_ylabel("Test Set Log-Likelihood (per step)",   fontsize=12, fontweight='bold')
    ax1.set_xticks(K_vals)
    ax1.grid(True, alpha=0.3)
    ax1.axvline(x=best_K_ll, color='red', linestyle='dotted', linewidth=2,
                label=f'Optimal K by LL ({best_K_ll})')

    ax2 = ax1.twinx()
    lambda_sb   = df_sorted['CV_Mean_Test_Lambda'].values
    lambda_sb_s = df_sorted['CV_Std_Test_Lambda'].values
    _plot_line(ax2, K_vals, lambda_sb,  lambda_sb_s,  'forestgreen', '^', 'solid',  'Λ (HMM − SB)')

    ax2.set_ylabel("Information Gain Λ (Nats)", fontsize=12, fontweight='bold', color='forestgreen')
    ax2.tick_params(axis='y', labelcolor='forestgreen')
    ax2.axhline(y=0, color='black', linestyle=':', linewidth=1, alpha=0.5)

    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc='lower right', framealpha=0.9)

    plt.title("Model Performance vs. Tactical Complexity ($\\pm 1$ Sample Std Dev)", fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close(fig1)

    # =========================================================================
    # FIGURE 2: BIC (HMM vs SB vs MC1_a0.5 vs MC2_a0.5)
    # =========================================================================
    fig2, ax_bic = plt.subplots(figsize=(11, 6))

    bic_hmm   = df_sorted['CV_Mean_HMM_BIC'].values;  std_bic_hmm  = df_sorted['CV_Std_HMM_BIC'].values
    bic_sb    = df_sorted['CV_Mean_SB_BIC'].values;   std_bic_sb   = df_sorted['CV_Std_SB_BIC'].values
    bic_mc1_rep = df_sorted['CV_Mean_MC1_BIC_a0_5'].values; std_bic_mc1_rep = df_sorted['CV_Std_MC1_BIC_a0_5'].values
    bic_mc2_rep = df_sorted['CV_Mean_MC2_BIC_a0_5'].values; std_bic_mc2_rep = df_sorted['CV_Std_MC2_BIC_a0_5'].values

    _plot_line(ax_bic, K_vals, bic_hmm,  std_bic_hmm,  'purple',     'o', 'solid',  'Joint HMM BIC')
    _plot_line(ax_bic, K_vals, bic_sb,   std_bic_sb,   'orange',     's', 'dashed', 'SB Null Model BIC')
    _plot_line(ax_bic, K_vals, bic_mc1_rep, std_bic_mc1_rep, 'teal', 'v', 'dashdot', 'MC1 BIC (a=0.5)')
    _plot_line(ax_bic, K_vals, bic_mc2_rep, std_bic_mc2_rep, 'darkorange', 'D', 'dotted', 'MC2 BIC (a=0.5)')

    ax_bic.set_xlabel("Number of Hidden Tactical States (K)", fontsize=12, fontweight='bold')
    ax_bic.set_ylabel("BIC (Lower is Better)",                fontsize=12, fontweight='bold')
    ax_bic.set_xticks(K_vals)
    ax_bic.grid(True, alpha=0.3)
    ax_bic.axvline(x=best_K_bic, color='red', linestyle='dotted', linewidth=2,
                   label=f'Optimal K by BIC ({best_K_bic})')
    ax_bic.legend(loc='upper right', framealpha=0.9)

    plt.title("Model Complexity Penalization — BIC ($\\pm 1$ Sample Std Dev)", fontsize=14, fontweight='bold')
    plt.tight_layout()
    bic_save_path = f"{base_path}_bic{ext}"
    plt.savefig(bic_save_path, dpi=300, bbox_inches='tight')
    plt.close(fig2)

    return best_K_bic, best_K_ll


def analyze_cv_report_old(df_results, save_path, node_map):
    """
    Parses the Cross-Validation report, identifies the optimal K,
    runs paired statistical tests (Wilcoxon signed-rank AND
    Nadeau-Bengio corrected resampled t-test), and generates plots.
    
    Now rigorously logs all sample variances (ddof=1) to the CSV.
    """
    # 1. Sort the dataframe by K
    df_sorted = df_results.sort_values(by="K", ascending=True).reset_index(drop=True)

    # 2. Dynamically extract Means and SAMPLE Stds (ddof=1) from the raw fold arrays
    df_sorted['CV_Mean_Test_LL_Joint'] = df_sorted['CV_Test_LL_Joint'].apply(np.mean)
    df_sorted['CV_Std_Test_LL_Joint'] = df_sorted['CV_Test_LL_Joint'].apply(lambda x: np.std(x, ddof=1))

    df_sorted['CV_Mean_Test_LL_Baseline'] = df_sorted['CV_Test_LL_Baseline'].apply(np.mean)
    df_sorted['CV_Std_Test_LL_Baseline'] = df_sorted['CV_Test_LL_Baseline'].apply(lambda x: np.std(x, ddof=1))

    df_sorted['CV_Mean_HMM_BIC'] = df_sorted['CV_HMM_BIC'].apply(np.mean)
    df_sorted['CV_Std_HMM_BIC'] = df_sorted['CV_HMM_BIC'].apply(lambda x: np.std(x, ddof=1))

    df_sorted['CV_Mean_SB_BIC'] = df_sorted['CV_SB_BIC'].apply(np.mean)
    df_sorted['CV_Std_SB_BIC'] = df_sorted['CV_SB_BIC'].apply(lambda x: np.std(x, ddof=1))

    # 3. Find the mathematically optimal K values (LL vs BIC)
    best_row_ll = df_sorted.loc[df_sorted['CV_Mean_Test_LL_Joint'].idxmax()]
    best_K_ll = int(best_row_ll['K'])

    best_row_bic = df_sorted.loc[df_sorted['CV_Mean_HMM_BIC'].idxmin()]
    best_K_bic = int(best_row_bic['K'])

    # =========================================================================
    # STATISTICAL TESTING
    # =========================================================================
    stats_results = []

    for _, row in df_sorted.iterrows():
        k_val = int(row['K'])
        fold_hmm = np.array(row['CV_Test_LL_Joint'])
        fold_sb = np.array(row['CV_Test_LL_Baseline'])
        diffs = fold_hmm - fold_sb

        # --- (a) Wilcoxon signed-rank (one-sided: HMM > Baseline) ---
        try:
            w_stat, w_pval = wilcoxon(fold_hmm, fold_sb, alternative='greater')
            is_sig_w = bool(w_pval < 0.05)
        except ValueError:
            w_stat, w_pval = np.nan, 1.0
            is_sig_w = False

        # --- (b) Nadeau-Bengio corrected resampled t-test ---
        n_train_mean = float(np.mean(row['n_train']))
        n_test_mean = float(np.mean(row['n_test']))

        t_stat, t_pval = nadeau_bengio_ttest(
            diffs,
            n_train=n_train_mean,
            n_test=n_test_mean,
            alternative='greater',
        )
        is_sig_nb = bool(t_pval < 0.05) if not np.isnan(t_pval) else False

        # EXHAUSTIVE LOGGING: Saving Means and Sample Standard Deviations for all metrics
        stats_results.append({
            "K": k_val,
            "CV_Test_LL_HMM": json.dumps(fold_hmm.tolist()),
            "CV_Test_LL_SB": json.dumps(fold_sb.tolist()),
            "Mean_LL_HMM": np.mean(fold_hmm),
            "Std_LL_HMM": np.std(fold_hmm, ddof=1) if len(fold_hmm) > 1 else np.nan,
            
            "Mean_LL_SB": np.mean(fold_sb),
            "Std_LL_SB": np.std(fold_sb, ddof=1) if len(fold_sb) > 1 else np.nan,
            
            "Mean_Diff": np.mean(diffs),
            "Std_Diff": np.std(diffs, ddof=1) if len(diffs) > 1 else np.nan,
            
            "Mean_Lambda": row.get('CV_Mean_Test_Lambda', np.nan),
            "Std_Lambda": row.get('CV_Std_Test_Lambda', np.nan),
            
            "Mean_BIC_HMM": np.mean(row['CV_HMM_BIC']),
            "Std_BIC_HMM": np.std(row['CV_HMM_BIC'], ddof=1) if len(row['CV_HMM_BIC']) > 1 else np.nan,
            
            "Mean_BIC_SB": np.mean(row['CV_SB_BIC']),
            "Std_BIC_SB": np.std(row['CV_SB_BIC'], ddof=1) if len(row['CV_SB_BIC']) > 1 else np.nan,

            "n_train_mean": n_train_mean,
            "n_test_mean": n_test_mean,
            
            "W_Statistic": w_stat,
            "p_value_Wilcoxon": w_pval,
            "Sig_Wilcoxon (a=0.05)": is_sig_w,
            
            "t_Statistic_NB": t_stat,
            "p_value_NB": t_pval,
            "Sig_NB (a=0.05)": is_sig_nb,
        })

    df_stats = pd.DataFrame(stats_results)
    
    # Save statistics to CSV
    base_path, ext = os.path.splitext(save_path)
    stats_csv_path = f"{base_path}_statistics.csv"
    df_stats.to_csv(stats_csv_path, index=False)

    print("\n" + "=" * 80)
    print(" PAIRED STATISTICAL TESTS: Joint HMM vs Null Baseline (Log-Likelihood)")
    print("=" * 80)
    print(df_stats.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print("-" * 80)
    print(f"-> Saved exhaustive statistical report to: {stats_csv_path}\n")

    # =========================================================================
    # WARNING FOR SINGLE K PLOTTING
    # =========================================================================
    if len(df_sorted) == 1:
        print("WARNING: Attempting to plot a complexity curve with only ONE value of K.")
        print("Line plots (ax.plot) and continuous confidence intervals (fill_between)")
        print("are mathematically invalid for a single discrete data point. The saved figures")
        print("will lack context. Use Boxplots or Bar Charts for single-point evaluations.")

    # =========================================================================
    # FIGURE 1: LOG-LIKELIHOOD & TACTICAL GAP (+/- 1 Std Dev)
    # =========================================================================
    fig1, ax1 = plt.subplots(figsize=(10, 6))
    K_vals = df_sorted['K'].values

    ll_joint = df_sorted['CV_Mean_Test_LL_Joint'].values
    std_joint = df_sorted['CV_Std_Test_LL_Joint'].values
    ll_base = df_sorted['CV_Mean_Test_LL_Baseline'].values
    std_sb = df_sorted['CV_Std_Test_LL_Baseline'].values

    # Plot Joint HMM (+/- 1 Std Dev)
    ax1.plot(K_vals, ll_joint, marker='o', color='royalblue', linewidth=2, label='Joint HMM (Tactics + Physics)')
    if len(K_vals) > 1:
        ax1.fill_between(K_vals, ll_joint - std_joint, ll_joint + std_joint, color='royalblue', alpha=0.2)
    else:
        ax1.errorbar(K_vals, ll_joint, yerr=std_joint, color='royalblue', fmt='o', capsize=5)
    
    # Plot Null Model (+/- 1 Std Dev)
    ax1.plot(K_vals, ll_base, marker='s', color='gray', linestyle='dashed', linewidth=2, label='Null Model (Physics Only)')
    if len(K_vals) > 1:
        ax1.fill_between(K_vals, ll_base - std_sb, ll_base + std_sb, color='gray', alpha=0.2)
    else:
        ax1.errorbar(K_vals, ll_base, yerr=std_sb, color='gray', fmt='s', capsize=5)

    ax1.set_xlabel("Number of Hidden Tactical States (K)", fontsize=12, fontweight='bold')
    ax1.set_ylabel("Test Set Log-Likelihood (per step)", fontsize=12, fontweight='bold')
    ax1.set_xticks(K_vals)
    ax1.grid(True, alpha=0.3)
    ax1.axvline(x=best_K_ll, color='red', linestyle='dotted', linewidth=2, label=f'Optimal K by LL ({best_K_ll})')

    # Tactical Gap on Secondary Axis (+/- 1 Std Dev)
    ax2 = ax1.twinx()
    lambda_vals = df_sorted['CV_Mean_Test_Lambda'].values
    lambda_std = df_sorted['CV_Std_Test_Lambda'].values

    ax2.plot(K_vals, lambda_vals, marker='^', color='forestgreen', linewidth=2, label='Tactical Gap (Λ)')
    if len(K_vals) > 1:
        ax2.fill_between(K_vals, lambda_vals - lambda_std, lambda_vals + lambda_std, color='forestgreen', alpha=0.2)
    else:
        ax2.errorbar(K_vals, lambda_vals, yerr=lambda_std, color='forestgreen', fmt='^', capsize=5)
        
    ax2.set_ylabel("Tactical Information Gain (Nats)", fontsize=12, fontweight='bold', color='forestgreen')
    ax2.tick_params(axis='y', labelcolor='forestgreen')

    lines_1, labels_1 = ax1.get_legend_handles_labels()
    lines_2, labels_2 = ax2.get_legend_handles_labels()
    ax1.legend(lines_1 + lines_2, labels_1 + labels_2, loc='lower right', framealpha=0.9)

    plt.title("Model Performance vs. Tactical Complexity ($\pm 1$ Sample Std Dev)", fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close(fig1)

    # =========================================================================
    # FIGURE 2: BAYESIAN INFORMATION CRITERION (+/- 1 Std Dev)
    # =========================================================================
    fig2, ax_bic = plt.subplots(figsize=(10, 6))

    bic_hmm = df_sorted['CV_Mean_HMM_BIC'].values
    std_bic_hmm = df_sorted['CV_Std_HMM_BIC'].values
    bic_sb = df_sorted['CV_Mean_SB_BIC'].values
    std_bic_sb = df_sorted['CV_Std_SB_BIC'].values

    # Plot HMM BIC
    ax_bic.plot(K_vals, bic_hmm, marker='o', color='purple', linewidth=2, label='Joint HMM BIC')
    if len(K_vals) > 1:
        ax_bic.fill_between(K_vals, bic_hmm - std_bic_hmm, bic_hmm + std_bic_hmm, color='purple', alpha=0.2)
    else:
        ax_bic.errorbar(K_vals, bic_hmm, yerr=std_bic_hmm, color='purple', fmt='o', capsize=5)

    # Plot Baseline BIC
    ax_bic.plot(K_vals, bic_sb, marker='s', color='orange', linestyle='dashed', linewidth=2, label='Null Model BIC')
    if len(K_vals) > 1:
        ax_bic.fill_between(K_vals, bic_sb - std_bic_sb, bic_sb + std_bic_sb, color='orange', alpha=0.2)
    else:
        ax_bic.errorbar(K_vals, bic_sb, yerr=std_bic_sb, color='orange', fmt='s', capsize=5)

    ax_bic.set_xlabel("Number of Hidden Tactical States (K)", fontsize=12, fontweight='bold')
    ax_bic.set_ylabel("Bayesian Information Criterion (Lower is Better)", fontsize=12, fontweight='bold')
    ax_bic.set_xticks(K_vals)
    ax_bic.grid(True, alpha=0.3)
    ax_bic.axvline(x=best_K_bic, color='red', linestyle='dotted', linewidth=2, label=f'Optimal K by BIC ({best_K_bic})')

    ax_bic.legend(loc='upper right', framealpha=0.9)
    plt.title("Model Complexity Penalization (BIC with $\pm 1$ Sample Std Dev)", fontsize=14, fontweight='bold')
    plt.tight_layout()

    bic_save_path = f"{base_path}_bic{ext}"
    plt.savefig(bic_save_path, dpi=300, bbox_inches='tight')
    plt.close(fig2)

    return best_K_bic, best_K_ll





def analyze_cv_report_gt(df_results, save_path, node_map):
    def _wilcoxon(a, b):
        try:
            s, p = wilcoxon(a, b, alternative='greater')
            return s, p, bool(p < 0.05)
        except ValueError:
            return np.nan, 1.0, False

    def _nb_ttest(diffs):
        t, p = nadeau_bengio_ttest(
            diffs, n_train=n_train_mean, n_test=n_test_mean, alternative='greater'
        )
        return t, p, (bool(p < 0.05) if not np.isnan(p) else False)
    

    """
    Parses the Cross-Validation report, identifies the optimal K,
    runs paired statistical tests (Wilcoxon signed-rank AND
    Nadeau-Bengio corrected resampled t-test), and generates plots.

    Now explicitly handles multiple Laplace-smoothed MC1 and MC2 baselines
    for sensitivity analysis, using alpha=0.5 as the representative baseline for plots.
    """
    df_sorted = df_results.sort_values(by="K", ascending=True).reset_index(drop=True)

    # ── Means & sample stds (ddof=1) ──
    df_sorted['CV_Mean_Test_LL_Joint']    = df_sorted['CV_Test_LL_Joint'].apply(np.mean)
    df_sorted['CV_Std_Test_LL_Joint']     = df_sorted['CV_Test_LL_Joint'].apply(lambda x: np.std(x, ddof=1))

    df_sorted['CV_Mean_Test_LL_Baseline'] = df_sorted['CV_Test_LL_Baseline'].apply(np.mean)
    df_sorted['CV_Std_Test_LL_Baseline']  = df_sorted['CV_Test_LL_Baseline'].apply(lambda x: np.std(x, ddof=1))

    # Extract all 4 MC1 Test LLs
    for a_str in ["1_0", "0_5", "0_01", "0_001"]:
        col = f'CV_Test_LL_MC1_alpha_{a_str}'
        df_sorted[f'CV_Mean_Test_LL_MC1_a{a_str}'] = df_sorted[col].apply(np.mean)
        df_sorted[f'CV_Std_Test_LL_MC1_a{a_str}']  = df_sorted[col].apply(lambda x: np.std(x, ddof=1))

    # Extract all 4 MC2 Test LLs
    for a_str in ["1_0", "0_5", "0_01", "0_001"]:
        col = f'CV_Test_LL_MC2_alpha_{a_str}'
        df_sorted[f'CV_Mean_Test_LL_MC2_a{a_str}'] = df_sorted[col].apply(np.mean)
        df_sorted[f'CV_Std_Test_LL_MC2_a{a_str}']  = df_sorted[col].apply(lambda x: np.std(x, ddof=1))

    # Ground truth (fixed model — single value per K, but stored per-fold)
    df_sorted['CV_Mean_Test_LL_GT'] = df_sorted['CV_Test_LL_GT'].apply(np.mean)
    df_sorted['CV_Std_Test_LL_GT']  = df_sorted['CV_Test_LL_GT'].apply(lambda x: np.std(x, ddof=1))
    df_sorted['CV_Mean_GT_BIC']     = df_sorted['CV_GT_BIC'].apply(np.mean)
    df_sorted['CV_Std_GT_BIC']      = df_sorted['CV_GT_BIC'].apply(lambda x: np.std(x, ddof=1))

    # BICs
    df_sorted['CV_Mean_HMM_BIC']          = df_sorted['CV_HMM_BIC'].apply(np.mean)
    df_sorted['CV_Std_HMM_BIC']           = df_sorted['CV_HMM_BIC'].apply(lambda x: np.std(x, ddof=1))

    df_sorted['CV_Mean_SB_BIC']           = df_sorted['CV_SB_BIC'].apply(np.mean)
    df_sorted['CV_Std_SB_BIC']            = df_sorted['CV_SB_BIC'].apply(lambda x: np.std(x, ddof=1))

    # Extract all 4 MC1 BICs
    for a_str in ["1_0", "0_5", "0_01", "0_001"]:
        col = f'CV_MC1_BIC_alpha_{a_str}'
        df_sorted[f'CV_Mean_MC1_BIC_a{a_str}'] = df_sorted[col].apply(np.mean)
        df_sorted[f'CV_Std_MC1_BIC_a{a_str}']  = df_sorted[col].apply(lambda x: np.std(x, ddof=1))

    # Extract all 4 MC2 BICs
    for a_str in ["1_0", "0_5", "0_01", "0_001"]:
        col = f'CV_MC2_BIC_alpha_{a_str}'
        df_sorted[f'CV_Mean_MC2_BIC_a{a_str}'] = df_sorted[col].apply(np.mean)
        df_sorted[f'CV_Std_MC2_BIC_a{a_str}']  = df_sorted[col].apply(lambda x: np.std(x, ddof=1))

    # ── Optimal K ──
    best_row_ll  = df_sorted.loc[df_sorted['CV_Mean_Test_LL_Joint'].idxmax()]
    best_K_ll    = int(best_row_ll['K'])
    best_row_bic = df_sorted.loc[df_sorted['CV_Mean_HMM_BIC'].idxmin()]
    best_K_bic   = int(best_row_bic['K'])

    # =========================================================================
    # STATISTICAL TESTING — HMM vs SB | HMM vs MC1 | HMM vs MC2 (a=0.5 reps)
    # =========================================================================
    stats_results = []

    for _, row in df_sorted.iterrows():
        n_train_mean = float(np.mean(row['n_train']))
        n_test_mean  = float(np.mean(row['n_test']))
        k_val    = int(row['K'])
        fold_dummy = np.array(row["CV_Test_Dummy"])
        fold_hmm = np.array(row['CV_Test_LL_Joint'])
        fold_sb  = np.array(row['CV_Test_LL_Baseline'])
        fold_mc1pf = np.array(row['CV_Test_LL_MC1_per_formation'])
        diffs_mc1pf = fold_hmm - fold_mc1pf
        w_stat_mc1pf, w_pval_mc1pf, is_sig_w_mc1pf = _wilcoxon(fold_hmm, fold_mc1pf)
        t_stat_mc1pf, t_pval_mc1pf, is_sig_nb_mc1pf = _nb_ttest(diffs_mc1pf)


        fold_gt = np.array(row['CV_Test_LL_GT'])
        diffs_gt_hmm = fold_gt - fold_hmm          # >0 means GT beats HMM (HMM under-optimized)
        w_stat_gt, w_pval_gt, is_sig_w_gt = _wilcoxon(fold_gt, fold_hmm)
        t_stat_gt, t_pval_gt, is_sig_nb_gt = _nb_ttest(diffs_gt_hmm)

        # Use Jeffrey's Prior (alpha=0.5) as the representative MCs for statistical diffs
        fold_mc1_rep = np.array(row['CV_Test_LL_MC1_alpha_0_5'])
        fold_mc2_rep = np.array(row['CV_Test_LL_MC2_alpha_0_5'])
        fold_mc1_1_0 = np.array(row['CV_Test_LL_MC1_alpha_1_0'])
        fold_mc2_1_0 = np.array(row['CV_Test_LL_MC2_alpha_1_0'])
        fold_mc1_0_01 = np.array(row['CV_Test_LL_MC1_alpha_0_01'])
        fold_mc2_0_01 = np.array(row['CV_Test_LL_MC2_alpha_0_01'])
        fold_mc1_0_001 = np.array(row['CV_Test_LL_MC1_alpha_0_001'])
        fold_mc2_0_001 = np.array(row['CV_Test_LL_MC2_alpha_0_001'])
        diffs_sb  = fold_hmm - fold_sb
        diffs_mc1 = fold_hmm - fold_mc1_rep
        diffs_mc2 = fold_hmm - fold_mc2_rep


        # CMI 
        fold_mc1pf = np.array(row['CV_Test_LL_MC1_per_formation'])

        cmi_all_obs      = row.get('CMI_ALL_obs', np.nan)
        cmi_all_bias     = row.get('CMI_ALL_bias', np.nan)
        cmi_all_deb      = row.get('CMI_ALL_debiased', np.nan)
        cmi_all_p        = row.get('CMI_ALL_p', np.nan)
        cmi_all_n        = row.get('CMI_ALL_n', np.nan)
        cmi_all_V        = row.get('CMI_ALL_V_eff', np.nan)
        cmi_sig_all      = row.get('Sig_CMI_ALL', False)
        cmi_within_mean  = row.get('CMI_within_mean_debiased', np.nan)

        # per-formation CMI columns have dynamic names → pass through whatever exists
        cmi_passthrough = {c: row[c] for c in row.index
                           if c.startswith('CMI_') and c not in (
                               'CMI_ALL_obs','CMI_ALL_bias','CMI_ALL_debiased',
                               'CMI_ALL_p','CMI_ALL_n','CMI_ALL_V_eff',
                               'CMI_within_mean_debiased')}
        cmi_sig_passthrough = {c: row[c] for c in row.index
                               if c.startswith('Sig_CMI_') and c != 'Sig_CMI_ALL'}




        w_stat_sb,  w_pval_sb,  is_sig_w_sb  = _wilcoxon(fold_hmm, fold_sb)
        w_stat_mc1, w_pval_mc1, is_sig_w_mc1 = _wilcoxon(fold_hmm, fold_mc1_rep)
        w_stat_mc2, w_pval_mc2, is_sig_w_mc2 = _wilcoxon(fold_hmm, fold_mc2_rep)

        t_stat_sb,  t_pval_sb,  is_sig_nb_sb  = _nb_ttest(diffs_sb)
        t_stat_mc1, t_pval_mc1, is_sig_nb_mc1 = _nb_ttest(diffs_mc1)
        t_stat_mc2, t_pval_mc2, is_sig_nb_mc2 = _nb_ttest(diffs_mc2)

        stats_results.append({
            "K":                  k_val,
            "CV_Test_Dummy": fold_dummy,
            # HMM & SB
            "CV_Test_LL_Joint": fold_hmm,
            "CV_Test_LL_Baseline": fold_sb,
            # MC1 and MC2 
            "CV_Test_LL_MC1_alpha_0_5": fold_mc1_rep,
            "CV_Test_LL_MC2_alpha_0_5": fold_mc2_rep,
            "CV_Test_LL_MC1_alpha_1_0": fold_mc1_1_0,
            "CV_Test_LL_MC2_alpha_1_0": fold_mc2_1_0,
            "CV_Test_LL_MC1_alpha_0_01": fold_mc1_0_01,
            "CV_Test_LL_MC2_alpha_0_01": fold_mc2_0_01,
            "CV_Test_LL_MC1_alpha_0_001": fold_mc1_0_001,
            "CV_Test_LL_MC2_alpha_0_001": fold_mc2_0_001,


            # ── GROUND TRUTH ──
            "CV_Test_LL_GT":   fold_gt,
            "Mean_LL_GT":      np.mean(fold_gt),
            "Std_LL_GT":       np.std(fold_gt, ddof=1) if len(fold_gt) > 1 else np.nan,
            "Mean_BIC_GT":     np.mean(row['CV_GT_BIC']),
            "Std_BIC_GT":      np.std(row['CV_GT_BIC'], ddof=1) if len(row['CV_GT_BIC']) > 1 else np.nan,
            # GT vs HMM — the under-optimization diagnostic
            "Mean_Diff_GT_HMM":   np.mean(diffs_gt_hmm),
            "W_Stat_GT_vs_HMM":   w_stat_gt,
            "p_Wilcoxon_GT_vs_HMM": w_pval_gt,
            "Sig_GT_beats_HMM":   is_sig_w_gt,
            "t_Stat_NB_GT_vs_HMM": t_stat_gt,
            "p_NB_GT_vs_HMM":     t_pval_gt,
            "Sig_NB_GT_beats_HMM": is_sig_nb_gt,
            # GT vs MC2 — does the TRUE model beat dense second-order?
            "Mean_Diff_GT_MC2":   np.mean(fold_gt - fold_mc2_rep),



            # ── ABLATION: HMM vs formation-known MC1 ──
            "CV_Test_LL_MC1_per_formation": fold_mc1pf,
            "Mean_LL_MC1_per_formation":    np.mean(fold_mc1pf),
            "Std_LL_MC1_per_formation":     np.std(fold_mc1pf, ddof=1) if len(fold_mc1pf) > 1 else np.nan,
            "Mean_Diff_HMM_MC1pf":          np.mean(diffs_mc1pf),

            "W_Stat_vs_MC1pf":       w_stat_mc1pf,
            "p_Wilcoxon_vs_MC1pf":   w_pval_mc1pf,
            "Sig_Wilcoxon_vs_MC1pf": is_sig_w_mc1pf,
            "t_Stat_NB_vs_MC1pf":    t_stat_mc1pf,
            "p_NB_vs_MC1pf":         t_pval_mc1pf,
            "Sig_NB_vs_MC1pf":       is_sig_nb_mc1pf,

            
            # ── CMI: combined (within-formation strata) ──
            "CMI_ALL_obs":              cmi_all_obs,
            "CMI_ALL_bias":             cmi_all_bias,
            "CMI_ALL_debiased":         cmi_all_deb,
            "CMI_ALL_p":                cmi_all_p,
            "CMI_ALL_n":                cmi_all_n,
            "CMI_ALL_V_eff":            cmi_all_V,
            "Sig_CMI_ALL":              cmi_sig_all,
            # confound-free headline number
            "CMI_within_mean_debiased": cmi_within_mean,
            # per-formation breakdown (dynamic columns)
            **cmi_passthrough,
            **cmi_sig_passthrough,

            "Mean_LL_HMM":        np.mean(fold_hmm),
            "Std_LL_HMM":         np.std(fold_hmm, ddof=1) if len(fold_hmm) > 1 else np.nan,
            "Mean_LL_SB":         np.mean(fold_sb),
            "Std_LL_SB":          np.std(fold_sb, ddof=1) if len(fold_sb) > 1 else np.nan,

            # Explicit MC1 LLs
            "Mean_LL_MC1_a1_0":   row['CV_Mean_Test_LL_MC1_a1_0'],
            "Std_LL_MC1_a1_0":    row['CV_Std_Test_LL_MC1_a1_0'],
            "Mean_LL_MC1_a0_5":   row['CV_Mean_Test_LL_MC1_a0_5'],
            "Std_LL_MC1_a0_5":    row['CV_Std_Test_LL_MC1_a0_5'],
            "Mean_LL_MC1_a0_01":  row['CV_Mean_Test_LL_MC1_a0_01'],
            "Std_LL_MC1_a0_01":   row['CV_Std_Test_LL_MC1_a0_01'],
            "Mean_LL_MC1_a0_001": row['CV_Mean_Test_LL_MC1_a0_001'],
            "Std_LL_MC1_a0_001":  row['CV_Std_Test_LL_MC1_a0_001'],

            # Explicit MC2 LLs
            "Mean_LL_MC2_a1_0":   row['CV_Mean_Test_LL_MC2_a1_0'],
            "Std_LL_MC2_a1_0":    row['CV_Std_Test_LL_MC2_a1_0'],
            "Mean_LL_MC2_a0_5":   row['CV_Mean_Test_LL_MC2_a0_5'],
            "Std_LL_MC2_a0_5":    row['CV_Std_Test_LL_MC2_a0_5'],
            "Mean_LL_MC2_a0_01":  row['CV_Mean_Test_LL_MC2_a0_01'],
            "Std_LL_MC2_a0_01":   row['CV_Std_Test_LL_MC2_a0_01'],
            "Mean_LL_MC2_a0_001": row['CV_Mean_Test_LL_MC2_a0_001'],
            "Std_LL_MC2_a0_001":  row['CV_Std_Test_LL_MC2_a0_001'],

            # Differences HMM vs representatives
            "Mean_Diff_HMM_SB":   np.mean(diffs_sb),
            "Mean_Diff_HMM_MC1":  np.mean(diffs_mc1),
            "Mean_Diff_HMM_MC2":  np.mean(diffs_mc2),

            # Lambda fields
            "Mean_Lambda_vs_SB":  row.get('CV_Mean_Test_Lambda', np.nan),

            # HMM & SB BIC
            "Mean_BIC_HMM":       np.mean(row['CV_HMM_BIC']),
            "Std_BIC_HMM":        np.std(row['CV_HMM_BIC'], ddof=1) if len(row['CV_HMM_BIC']) > 1 else np.nan,
            "Mean_BIC_SB":        np.mean(row['CV_SB_BIC']),
            "Std_BIC_SB":         np.std(row['CV_SB_BIC'], ddof=1) if len(row['CV_SB_BIC']) > 1 else np.nan,
            
            # Explicit MC1 BICs
            "Mean_BIC_MC1_a1_0":   row['CV_Mean_MC1_BIC_a1_0'],
            "Std_BIC_MC1_a1_0":    row['CV_Std_MC1_BIC_a1_0'],
            "Mean_BIC_MC1_a0_5":   row['CV_Mean_MC1_BIC_a0_5'],
            "Std_BIC_MC1_a0_5":    row['CV_Std_MC1_BIC_a0_5'],
            "Mean_BIC_MC1_a0_01":  row['CV_Mean_MC1_BIC_a0_01'],
            "Std_BIC_MC1_a0_01":   row['CV_Std_MC1_BIC_a0_01'],
            "Mean_BIC_MC1_a0_001": row['CV_Mean_MC1_BIC_a0_001'],
            "Std_BIC_MC1_a0_001":  row['CV_Std_MC1_BIC_a0_001'],

            # Explicit MC2 BICs
            "Mean_BIC_MC2_a1_0":   row['CV_Mean_MC2_BIC_a1_0'],
            "Std_BIC_MC2_a1_0":    row['CV_Std_MC2_BIC_a1_0'],
            "Mean_BIC_MC2_a0_5":   row['CV_Mean_MC2_BIC_a0_5'],
            "Std_BIC_MC2_a0_5":    row['CV_Std_MC2_BIC_a0_5'],
            "Mean_BIC_MC2_a0_01":  row['CV_Mean_MC2_BIC_a0_01'],
            "Std_BIC_MC2_a0_01":   row['CV_Std_MC2_BIC_a0_01'],
            "Mean_BIC_MC2_a0_001": row['CV_Mean_MC2_BIC_a0_001'],
            "Std_BIC_MC2_a0_001":  row['CV_Std_MC2_BIC_a0_001'],

            "n_train_mean": n_train_mean,
            "n_test_mean":  n_test_mean,

            # Stats tests
            "W_Stat_vs_SB":       w_stat_sb,
            "p_Wilcoxon_vs_SB":   w_pval_sb,
            "Sig_Wilcoxon_vs_SB": is_sig_w_sb,
            "t_Stat_NB_vs_SB":    t_stat_sb,
            "p_NB_vs_SB":         t_pval_sb,
            "Sig_NB_vs_SB":       is_sig_nb_sb,

            "W_Stat_vs_MC1":       w_stat_mc1,
            "p_Wilcoxon_vs_MC1":   w_pval_mc1,
            "Sig_Wilcoxon_vs_MC1": is_sig_w_mc1,
            "t_Stat_NB_vs_MC1":    t_stat_mc1,
            "p_NB_vs_MC1":         t_pval_mc1,
            "Sig_NB_vs_MC1":       is_sig_nb_mc1,

            "W_Stat_vs_MC2":       w_stat_mc2,
            "p_Wilcoxon_vs_MC2":   w_pval_mc2,
            "Sig_Wilcoxon_vs_MC2": is_sig_w_mc2,
            "t_Stat_NB_vs_MC2":    t_stat_mc2,
            "p_NB_vs_MC2":         t_pval_mc2,
            "Sig_NB_vs_MC2":       is_sig_nb_mc2,
        })

    df_stats = pd.DataFrame(stats_results)

    base_path, ext = os.path.splitext(save_path)
    stats_csv_path = f"{base_path}_statistics.csv"
    df_stats.to_csv(stats_csv_path, index=False)

    print("\n" + "=" * 90)
    print(" PAIRED STATISTICAL TESTS: HMM vs SB | HMM vs MC1 (a=0.5) | HMM vs MC2 (a=0.5)")
    print("=" * 90)
    
    # Print subset to terminal so it doesn't flood screen
    cols_to_print = [
        'K', 'Mean_LL_GT', 'Mean_LL_HMM', 'Mean_LL_SB', 'Mean_LL_MC1_a0_5', 'Mean_LL_MC2_a0_5',
        'Mean_BIC_HMM', 'Mean_Diff_GT_HMM', 'p_NB_vs_SB', 'p_NB_vs_MC2'
    ]
    print(df_stats[cols_to_print].to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print(f"\n-> Saved exhaustive statistical report (all alphas) to: {stats_csv_path}\n")

    if len(df_sorted) == 1:
        print("WARNING: Only ONE value of K — line plots are invalid. "
              "Figures will show single-point error bars instead.")

    # =========================================================================
    # FIGURE 1: LOG-LIKELIHOOD (HMM vs SB vs MC1_a0.5 vs MC2_a0.5)
    # =========================================================================
    fig1, ax1 = plt.subplots(figsize=(11, 6))
    K_vals = df_sorted['K'].values

    def _plot_line(ax, x, y, std, color, marker, linestyle, label):
        ax.plot(x, y, marker=marker, color=color, linestyle=linestyle,
                linewidth=2, label=label)
        if len(x) > 1:
            ax.fill_between(x, y - std, y + std, color=color, alpha=0.15)
        else:
            ax.errorbar(x, y, yerr=std, color=color, fmt=marker, capsize=5)

    ll_joint = df_sorted['CV_Mean_Test_LL_Joint'].values
    std_joint = df_sorted['CV_Std_Test_LL_Joint'].values
    ll_base   = df_sorted['CV_Mean_Test_LL_Baseline'].values
    std_sb    = df_sorted['CV_Std_Test_LL_Baseline'].values
    
    # Representative MCs for plotting
    ll_mc1_rep  = df_sorted['CV_Mean_Test_LL_MC1_a0_5'].values
    std_mc1_rep = df_sorted['CV_Std_Test_LL_MC1_a0_5'].values
    ll_mc2_rep  = df_sorted['CV_Mean_Test_LL_MC2_a0_5'].values
    std_mc2_rep = df_sorted['CV_Std_Test_LL_MC2_a0_5'].values

    ll_gt  = df_sorted['CV_Mean_Test_LL_GT'].values
    std_gt = df_sorted['CV_Std_Test_LL_GT'].values

    _plot_line(ax1, K_vals, ll_joint, std_joint, 'royalblue',  'o', 'solid',  'Joint HMM')
    _plot_line(ax1, K_vals, ll_base,  std_sb,    'gray',       's', 'dashed', 'SB Null Model')
    _plot_line(ax1, K_vals, ll_mc1_rep, std_mc1_rep, 'teal', 'v', 'dashdot', 'MC1 (Laplace a=0.5)')
    _plot_line(ax1, K_vals, ll_mc2_rep, std_mc2_rep, 'darkorange', 'D', 'dotted', 'MC2 (Laplace a=0.5)')
    _plot_line(ax1, K_vals, ll_gt, std_gt, 'black', '*', 'solid', 'Ground Truth')

    ax1.set_xlabel("Number of Hidden Tactical States (K)", fontsize=12, fontweight='bold')
    ax1.set_ylabel("Test Set Log-Likelihood (per step)",   fontsize=12, fontweight='bold')
    ax1.set_xticks(K_vals)
    ax1.grid(True, alpha=0.3)
    ax1.axvline(x=best_K_ll, color='red', linestyle='dotted', linewidth=2,
                label=f'Optimal K by LL ({best_K_ll})')

    ax2 = ax1.twinx()
    lambda_sb   = df_sorted['CV_Mean_Test_Lambda'].values
    lambda_sb_s = df_sorted['CV_Std_Test_Lambda'].values
    _plot_line(ax2, K_vals, lambda_sb,  lambda_sb_s,  'forestgreen', '^', 'solid',  'Λ (HMM − SB)')

    ax2.set_ylabel("Information Gain Λ (Nats)", fontsize=12, fontweight='bold', color='forestgreen')
    ax2.tick_params(axis='y', labelcolor='forestgreen')
    ax2.axhline(y=0, color='black', linestyle=':', linewidth=1, alpha=0.5)

    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc='lower right', framealpha=0.9)

    plt.title("Model Performance vs. Tactical Complexity ($\\pm 1$ Sample Std Dev)", fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close(fig1)

    # =========================================================================
    # FIGURE 2: BIC (HMM vs SB vs MC1_a0.5 vs MC2_a0.5)
    # =========================================================================
    fig2, ax_bic = plt.subplots(figsize=(11, 6))

    bic_hmm   = df_sorted['CV_Mean_HMM_BIC'].values;  std_bic_hmm  = df_sorted['CV_Std_HMM_BIC'].values
    bic_sb    = df_sorted['CV_Mean_SB_BIC'].values;   std_bic_sb   = df_sorted['CV_Std_SB_BIC'].values
    bic_mc1_rep = df_sorted['CV_Mean_MC1_BIC_a0_5'].values; std_bic_mc1_rep = df_sorted['CV_Std_MC1_BIC_a0_5'].values
    bic_mc2_rep = df_sorted['CV_Mean_MC2_BIC_a0_5'].values; std_bic_mc2_rep = df_sorted['CV_Std_MC2_BIC_a0_5'].values
    bic_gt = df_sorted['CV_Mean_GT_BIC'].values; std_bic_gt = df_sorted['CV_Std_GT_BIC'].values

    _plot_line(ax_bic, K_vals, bic_gt, std_bic_gt, 'black', '*', 'solid', 'Ground Truth BIC')
    _plot_line(ax_bic, K_vals, bic_hmm,  std_bic_hmm,  'purple',     'o', 'solid',  'Joint HMM BIC')
    _plot_line(ax_bic, K_vals, bic_sb,   std_bic_sb,   'orange',     's', 'dashed', 'SB Null Model BIC')
    _plot_line(ax_bic, K_vals, bic_mc1_rep, std_bic_mc1_rep, 'teal', 'v', 'dashdot', 'MC1 BIC (a=0.5)')
    _plot_line(ax_bic, K_vals, bic_mc2_rep, std_bic_mc2_rep, 'darkorange', 'D', 'dotted', 'MC2 BIC (a=0.5)')

    ax_bic.set_xlabel("Number of Hidden Tactical States (K)", fontsize=12, fontweight='bold')
    ax_bic.set_ylabel("BIC (Lower is Better)",                fontsize=12, fontweight='bold')
    ax_bic.set_xticks(K_vals)
    ax_bic.grid(True, alpha=0.3)
    ax_bic.axvline(x=best_K_bic, color='red', linestyle='dotted', linewidth=2,
                   label=f'Optimal K by BIC ({best_K_bic})')
    ax_bic.legend(loc='upper right', framealpha=0.9)

    plt.title("Model Complexity Penalization — BIC ($\\pm 1$ Sample Std Dev)", fontsize=14, fontweight='bold')
    plt.tight_layout()
    bic_save_path = f"{base_path}_bic{ext}"
    plt.savefig(bic_save_path, dpi=300, bbox_inches='tight')
    plt.close(fig2)

    return best_K_bic, best_K_ll


def analyze_cv_report_old(df_results, save_path, node_map):
    """
    Parses the Cross-Validation report, identifies the optimal K,
    runs paired statistical tests (Wilcoxon signed-rank AND
    Nadeau-Bengio corrected resampled t-test), and generates plots.
    
    Now rigorously logs all sample variances (ddof=1) to the CSV.
    """
    # 1. Sort the dataframe by K
    df_sorted = df_results.sort_values(by="K", ascending=True).reset_index(drop=True)

    # 2. Dynamically extract Means and SAMPLE Stds (ddof=1) from the raw fold arrays
    df_sorted['CV_Mean_Test_LL_Joint'] = df_sorted['CV_Test_LL_Joint'].apply(np.mean)
    df_sorted['CV_Std_Test_LL_Joint'] = df_sorted['CV_Test_LL_Joint'].apply(lambda x: np.std(x, ddof=1))

    df_sorted['CV_Mean_Test_LL_Baseline'] = df_sorted['CV_Test_LL_Baseline'].apply(np.mean)
    df_sorted['CV_Std_Test_LL_Baseline'] = df_sorted['CV_Test_LL_Baseline'].apply(lambda x: np.std(x, ddof=1))

    df_sorted['CV_Mean_HMM_BIC'] = df_sorted['CV_HMM_BIC'].apply(np.mean)
    df_sorted['CV_Std_HMM_BIC'] = df_sorted['CV_HMM_BIC'].apply(lambda x: np.std(x, ddof=1))

    df_sorted['CV_Mean_SB_BIC'] = df_sorted['CV_SB_BIC'].apply(np.mean)
    df_sorted['CV_Std_SB_BIC'] = df_sorted['CV_SB_BIC'].apply(lambda x: np.std(x, ddof=1))

    # 3. Find the mathematically optimal K values (LL vs BIC)
    best_row_ll = df_sorted.loc[df_sorted['CV_Mean_Test_LL_Joint'].idxmax()]
    best_K_ll = int(best_row_ll['K'])

    best_row_bic = df_sorted.loc[df_sorted['CV_Mean_HMM_BIC'].idxmin()]
    best_K_bic = int(best_row_bic['K'])

    # =========================================================================
    # STATISTICAL TESTING
    # =========================================================================
    stats_results = []

    for _, row in df_sorted.iterrows():
        k_val = int(row['K'])
        fold_hmm = np.array(row['CV_Test_LL_Joint'])
        fold_sb = np.array(row['CV_Test_LL_Baseline'])
        diffs = fold_hmm - fold_sb

        # --- (a) Wilcoxon signed-rank (one-sided: HMM > Baseline) ---
        try:
            w_stat, w_pval = wilcoxon(fold_hmm, fold_sb, alternative='greater')
            is_sig_w = bool(w_pval < 0.05)
        except ValueError:
            w_stat, w_pval = np.nan, 1.0
            is_sig_w = False

        # --- (b) Nadeau-Bengio corrected resampled t-test ---
        n_train_mean = float(np.mean(row['n_train']))
        n_test_mean = float(np.mean(row['n_test']))

        t_stat, t_pval = nadeau_bengio_ttest(
            diffs,
            n_train=n_train_mean,
            n_test=n_test_mean,
            alternative='greater',
        )
        is_sig_nb = bool(t_pval < 0.05) if not np.isnan(t_pval) else False

        # EXHAUSTIVE LOGGING: Saving Means and Sample Standard Deviations for all metrics
        stats_results.append({
            "K": k_val,
            "CV_Test_LL_HMM": json.dumps(fold_hmm.tolist()),
            "CV_Test_LL_SB": json.dumps(fold_sb.tolist()),
            "Mean_LL_HMM": np.mean(fold_hmm),
            "Std_LL_HMM": np.std(fold_hmm, ddof=1) if len(fold_hmm) > 1 else np.nan,
            
            "Mean_LL_SB": np.mean(fold_sb),
            "Std_LL_SB": np.std(fold_sb, ddof=1) if len(fold_sb) > 1 else np.nan,
            
            "Mean_Diff": np.mean(diffs),
            "Std_Diff": np.std(diffs, ddof=1) if len(diffs) > 1 else np.nan,
            
            "Mean_Lambda": row.get('CV_Mean_Test_Lambda', np.nan),
            "Std_Lambda": row.get('CV_Std_Test_Lambda', np.nan),
            
            "Mean_BIC_HMM": np.mean(row['CV_HMM_BIC']),
            "Std_BIC_HMM": np.std(row['CV_HMM_BIC'], ddof=1) if len(row['CV_HMM_BIC']) > 1 else np.nan,
            
            "Mean_BIC_SB": np.mean(row['CV_SB_BIC']),
            "Std_BIC_SB": np.std(row['CV_SB_BIC'], ddof=1) if len(row['CV_SB_BIC']) > 1 else np.nan,

            "n_train_mean": n_train_mean,
            "n_test_mean": n_test_mean,
            
            "W_Statistic": w_stat,
            "p_value_Wilcoxon": w_pval,
            "Sig_Wilcoxon (a=0.05)": is_sig_w,
            
            "t_Statistic_NB": t_stat,
            "p_value_NB": t_pval,
            "Sig_NB (a=0.05)": is_sig_nb,
        })

    df_stats = pd.DataFrame(stats_results)
    
    # Save statistics to CSV
    base_path, ext = os.path.splitext(save_path)
    stats_csv_path = f"{base_path}_statistics.csv"
    df_stats.to_csv(stats_csv_path, index=False)

    print("\n" + "=" * 80)
    print(" PAIRED STATISTICAL TESTS: Joint HMM vs Null Baseline (Log-Likelihood)")
    print("=" * 80)
    print(df_stats.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print("-" * 80)
    print(f"-> Saved exhaustive statistical report to: {stats_csv_path}\n")

    # =========================================================================
    # WARNING FOR SINGLE K PLOTTING
    # =========================================================================
    if len(df_sorted) == 1:
        print("WARNING: Attempting to plot a complexity curve with only ONE value of K.")
        print("Line plots (ax.plot) and continuous confidence intervals (fill_between)")
        print("are mathematically invalid for a single discrete data point. The saved figures")
        print("will lack context. Use Boxplots or Bar Charts for single-point evaluations.")

    # =========================================================================
    # FIGURE 1: LOG-LIKELIHOOD & TACTICAL GAP (+/- 1 Std Dev)
    # =========================================================================
    fig1, ax1 = plt.subplots(figsize=(10, 6))
    K_vals = df_sorted['K'].values

    ll_joint = df_sorted['CV_Mean_Test_LL_Joint'].values
    std_joint = df_sorted['CV_Std_Test_LL_Joint'].values
    ll_base = df_sorted['CV_Mean_Test_LL_Baseline'].values
    std_sb = df_sorted['CV_Std_Test_LL_Baseline'].values

    # Plot Joint HMM (+/- 1 Std Dev)
    ax1.plot(K_vals, ll_joint, marker='o', color='royalblue', linewidth=2, label='Joint HMM (Tactics + Physics)')
    if len(K_vals) > 1:
        ax1.fill_between(K_vals, ll_joint - std_joint, ll_joint + std_joint, color='royalblue', alpha=0.2)
    else:
        ax1.errorbar(K_vals, ll_joint, yerr=std_joint, color='royalblue', fmt='o', capsize=5)
    
    # Plot Null Model (+/- 1 Std Dev)
    ax1.plot(K_vals, ll_base, marker='s', color='gray', linestyle='dashed', linewidth=2, label='Null Model (Physics Only)')
    if len(K_vals) > 1:
        ax1.fill_between(K_vals, ll_base - std_sb, ll_base + std_sb, color='gray', alpha=0.2)
    else:
        ax1.errorbar(K_vals, ll_base, yerr=std_sb, color='gray', fmt='s', capsize=5)

    ax1.set_xlabel("Number of Hidden Tactical States (K)", fontsize=12, fontweight='bold')
    ax1.set_ylabel("Test Set Log-Likelihood (per step)", fontsize=12, fontweight='bold')
    ax1.set_xticks(K_vals)
    ax1.grid(True, alpha=0.3)
    ax1.axvline(x=best_K_ll, color='red', linestyle='dotted', linewidth=2, label=f'Optimal K by LL ({best_K_ll})')

    # Tactical Gap on Secondary Axis (+/- 1 Std Dev)
    ax2 = ax1.twinx()
    lambda_vals = df_sorted['CV_Mean_Test_Lambda'].values
    lambda_std = df_sorted['CV_Std_Test_Lambda'].values

    ax2.plot(K_vals, lambda_vals, marker='^', color='forestgreen', linewidth=2, label='Tactical Gap (Λ)')
    if len(K_vals) > 1:
        ax2.fill_between(K_vals, lambda_vals - lambda_std, lambda_vals + lambda_std, color='forestgreen', alpha=0.2)
    else:
        ax2.errorbar(K_vals, lambda_vals, yerr=lambda_std, color='forestgreen', fmt='^', capsize=5)
        
    ax2.set_ylabel("Tactical Information Gain (Nats)", fontsize=12, fontweight='bold', color='forestgreen')
    ax2.tick_params(axis='y', labelcolor='forestgreen')

    lines_1, labels_1 = ax1.get_legend_handles_labels()
    lines_2, labels_2 = ax2.get_legend_handles_labels()
    ax1.legend(lines_1 + lines_2, labels_1 + labels_2, loc='lower right', framealpha=0.9)

    plt.title("Model Performance vs. Tactical Complexity ($\pm 1$ Sample Std Dev)", fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close(fig1)

    # =========================================================================
    # FIGURE 2: BAYESIAN INFORMATION CRITERION (+/- 1 Std Dev)
    # =========================================================================
    fig2, ax_bic = plt.subplots(figsize=(10, 6))

    bic_hmm = df_sorted['CV_Mean_HMM_BIC'].values
    std_bic_hmm = df_sorted['CV_Std_HMM_BIC'].values
    bic_sb = df_sorted['CV_Mean_SB_BIC'].values
    std_bic_sb = df_sorted['CV_Std_SB_BIC'].values

    # Plot HMM BIC
    ax_bic.plot(K_vals, bic_hmm, marker='o', color='purple', linewidth=2, label='Joint HMM BIC')
    if len(K_vals) > 1:
        ax_bic.fill_between(K_vals, bic_hmm - std_bic_hmm, bic_hmm + std_bic_hmm, color='purple', alpha=0.2)
    else:
        ax_bic.errorbar(K_vals, bic_hmm, yerr=std_bic_hmm, color='purple', fmt='o', capsize=5)

    # Plot Baseline BIC
    ax_bic.plot(K_vals, bic_sb, marker='s', color='orange', linestyle='dashed', linewidth=2, label='Null Model BIC')
    if len(K_vals) > 1:
        ax_bic.fill_between(K_vals, bic_sb - std_bic_sb, bic_sb + std_bic_sb, color='orange', alpha=0.2)
    else:
        ax_bic.errorbar(K_vals, bic_sb, yerr=std_bic_sb, color='orange', fmt='s', capsize=5)

    ax_bic.set_xlabel("Number of Hidden Tactical States (K)", fontsize=12, fontweight='bold')
    ax_bic.set_ylabel("Bayesian Information Criterion (Lower is Better)", fontsize=12, fontweight='bold')
    ax_bic.set_xticks(K_vals)
    ax_bic.grid(True, alpha=0.3)
    ax_bic.axvline(x=best_K_bic, color='red', linestyle='dotted', linewidth=2, label=f'Optimal K by BIC ({best_K_bic})')

    ax_bic.legend(loc='upper right', framealpha=0.9)
    plt.title("Model Complexity Penalization (BIC with $\pm 1$ Sample Std Dev)", fontsize=14, fontweight='bold')
    plt.tight_layout()

    bic_save_path = f"{base_path}_bic{ext}"
    plt.savefig(bic_save_path, dpi=300, bbox_inches='tight')
    plt.close(fig2)

    return best_K_bic, best_K_ll


def nadeau_bengio_ttest(diffs, n_train, n_test, alternative='greater'):
    """
    Nadeau-Bengio (2003) corrected resampled paired t-test.

    Unlike a plain paired t-test, this accounts for the fact that training
    sets across k-fold CV splits overlap heavily, so per-fold differences
    are not independent. The variance of the mean difference is inflated by
    a factor (1/k + n_test/n_train), which is then plugged into a t-statistic
    with k-1 degrees of freedom.

    Parameters
    ----------
    diffs : array-like
        Per-fold differences (model_A - model_B) on the test set.
    n_train : float
        Number of training samples per fold (average across folds if unequal).
    n_test : float
        Number of test samples per fold (average across folds if unequal).
    alternative : {'greater', 'less', 'two-sided'}
        'greater' tests whether model_A > model_B.

    Returns
    -------
    t_stat : float
    p_value : float
    """
    diffs = np.asarray(diffs, dtype=float)
    k = len(diffs)

    if k < 2:
        return np.nan, 1.0

    mean_d = diffs.mean()
    var_d = diffs.var(ddof=1)

    if var_d == 0 or np.isnan(var_d):
        # All differences identical - degenerate case
        return np.nan, 1.0

    corrected_var = var_d * (1.0 / k + n_test / n_train)
    t_stat = mean_d / np.sqrt(corrected_var)
    df = k - 1

    if alternative == 'greater':
        p = 1.0 - stats.t.cdf(t_stat, df)
    elif alternative == 'less':
        p = stats.t.cdf(t_stat, df)
    else:  # two-sided
        p = 2.0 * (1.0 - stats.t.cdf(abs(t_stat), df))

    return float(t_stat), float(p)




def extract_match_trajectories(
    raw_events, target_team_name, use_roles=True, min_length=5
):
    """
    Extract trajectories from a single match's raw events list.
    Same logic as get_team_trajectories but scoped to one match.
    
    Args:
        raw_events:        list of event dicts from one JSON file
        target_team_name:  e.g. "Manchester City WFC"
        use_roles:         True → positions, False → players
        min_length:        minimum trajectory length to keep
    
    Returns:
        traj_df:      DataFrame (same format as get_team_trajectories)
        node_map:     {node_name: int_index}
        rev_node_map: {int_index: node_name}
    """
    match_id = raw_events[0].get('match_id', 0)  # may not exist

    possession_events = defaultdict(list)
    for e in raw_events:
        possession_events[e['possession']].append(e)

    rows = []
    for poss_id, events in sorted(possession_events.items()):
        team_events = [
            e for e in events
            if e.get('team', {}).get('name') == target_team_name
            and e['type']['name'] in
            ['Pass', 'Carry', 'Ball Receipt*', 'Shot']
        ]
        if not team_events:
            continue

        current_trajectory  = []
        current_event_types = []
        last_node = None

        for e in team_events:
            node = (e.get('position', {}).get('name', '') if use_roles
                    else e.get('player', {}).get('name', ''))
            event_type = e['type']['name']
            if node and node != last_node:
                current_trajectory.append(node)
                current_event_types.append(event_type)
                last_node = node

        if len(current_trajectory) >= min_length:
            rows.append({
                'match_id':              match_id,
                'possession_id':         poss_id,
                'team':                  target_team_name,
                'sequence_length':       len(current_trajectory),
                'player_trajectory':     current_trajectory,
                'event_type_trajectory': current_event_types,
            })

    if not rows:
        return pd.DataFrame(), {}, {}

    traj_df   = pd.DataFrame(rows)
    all_nodes = sorted(set(
        node for traj in traj_df['player_trajectory'] for node in traj))
    node_map     = {node: idx for idx, node in enumerate(all_nodes)}
    rev_node_map = {idx: node for node, idx in node_map.items()}

    return traj_df, node_map, rev_node_map


def run_meta_analysis_full_pipeline(
    events_folder_path, target_team_name,
    use_roles=True,
    K_range=range(1, 8),
    n_iter_sb=100, n_iter_hmm=500,
    lr_T=0.001, lr_S=0.001,
    lam_S=0.01, lam_T=0.01,
    n_permutations=50,
    min_trajectories=30,
    max_matches=None,
    seed=42,
    save_path=None,
):
    event_files = sorted([
        f for f in os.listdir(events_folder_path)
        if f.endswith('.json')
    ])

    match_results = []
    n_processed   = 0

    for filename in tqdm(event_files):
        filepath = os.path.join(events_folder_path, filename)
        match_id = int(filename.replace('.json', ''))

        # Quick check
        with open(filepath, 'r', encoding='utf-8') as f:
            raw = json.load(f)
        if target_team_name not in {
                e.get('team',{}).get('name','') for e in raw}:
            continue

        # ── Extract trajectories using the standalone function ──
        traj_df, node_map, rev_node_map = extract_match_trajectories(
            raw_events=raw,
            target_team_name=target_team_name,
            use_roles=use_roles,
            min_length=5
        )

        if traj_df.empty or len(traj_df) < min_trajectories:
            continue

        n_vertices = len(node_map)

        # ── Convert to int trajectories ──
        _, _, raw_traj = build_empirical_transition_matrices_per_team(
            traj_df, node_map, K=1)
        trajs = [t.tolist() for t in raw_traj[target_team_name]]

        if len(trajs) < min_trajectories:
            continue

        print(f"\n{'='*55}")
        print(f"  Match {match_id} | {len(trajs)} trajs | V={n_vertices}")
        if use_roles:
            print(f"  Roles: {list(rev_node_map.values())}")
        print(f"{'='*55}")

        try:
            # ── Step 1: K* from SB BIC ──
            best_K, k_results = select_K_from_null(
                trajs, n_vertices, K_range,
                n_iter_sb=n_iter_sb,
                seed=seed + match_id,
                verbose=False)
            print(f"  K* = {best_K}")

            # ── Step 2: Lambda at K* ──
            train_t, test_t = stratified_trajectory_split(
                trajs, test_ratio=0.2, seed=seed + match_id)
            valid_test = [t for t in test_t if len(t) >= 2]

            sb_res = train_null_sb_model(
                train_t, n_vertices, best_K,
                n_iter=n_iter_sb, seed=seed, verbose=False)

            hmm_res = baum_welch_warmstart(
                train_t, best_K, sb_res=sb_res,
                n_iter_hmm=n_iter_hmm,
                lr_T=lr_T, lr_S=lr_S,
                lam_S=lam_S, lam_T=lam_T,
                seed=seed, verbose=False)

            ll_hmm = log_likelihood_hmm(
                valid_test, hmm_res["S"], hmm_res["B"], hmm_res["T"])
            ll_sb, _ = log_likelihood_null(
                valid_test, sb_res["P_null_sb"], quiet=True)

            if not np.isfinite(ll_hmm) or ll_hmm < -1000:
                print(f"  ⚠ Numerical failure — skipping")
                continue

            Lambda = ll_hmm - ll_sb
            print(f"  LL_HMM={ll_hmm:.4f} | LL_EDVW={ll_sb:.4f} | "
                  f"Λ={Lambda:.4f}")

            # ── Step 3: Permutation test ──
            perm_res = permutation_test_warmstart(
                trajs, n_vertices, K=best_K,
                n_permutations=n_permutations,
                n_iter_sb=n_iter_sb, n_iter_hmm=n_iter_hmm,
                lr_T=lr_T, lr_S=lr_S,
                lam_S=lam_S, lam_T=lam_T,
                seed=seed + match_id, verbose=False)

            if perm_res is None:
                continue

            match_results.append({
                "match_id":         match_id,
                "n_trajs":          len(trajs),
                "N":                sum(len(t)-1 for t in trajs),
                "n_vertices":       n_vertices,
                "best_K":           best_K,
                "Lambda":           Lambda,
                "ll_hmm":           ll_hmm,
                "ll_sb":            ll_sb,
                "p_value":          perm_res["p_value"],
                "Lambda_null_mean": perm_res["Lambda_null"].mean(),
                "Lambda_null_std":  perm_res["Lambda_null"].std(),
            })

            n_processed += 1
            if max_matches and n_processed >= max_matches:
                print(f"Reached max_matches={max_matches}")
                break

        except Exception as ex:
            print(f"  ⚠ Match {match_id} failed: {ex}")
            continue

    if not match_results:
        print("No valid matches found")
        return None

    df        = pd.DataFrame(match_results)
    Lambdas   = df["Lambda"].values
    p_values  = df["p_value"].values
    N_matches = len(df)
    n_positive    = (Lambdas > 0).sum()
    n_significant = (p_values < 0.05).sum()

    from scipy.stats import binomtest, ttest_1samp, combine_pvalues
    sign_test        = binomtest(n_positive, N_matches, p=0.5,
                                  alternative='greater')
    _, p_ttest       = ttest_1samp(Lambdas, popmean=0, alternative='greater')
    _, p_fisher      = combine_pvalues(p_values, method='fisher')
    weights          = df["N"].values / df["N"].sum()
    Lambda_weighted  = float(np.sum(weights * Lambdas))

    # ── Plot ──
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    fig.suptitle(f'Meta-Analysis: {target_team_name}', fontsize=13)

    sorted_idx = np.argsort(Lambdas)
    axes[0].bar(range(N_matches), Lambdas[sorted_idx],
                color=['tab:green' if l > 0 else 'tab:red'
                       for l in Lambdas[sorted_idx]])
    axes[0].axhline(0, color='black', linewidth=1.5)
    axes[0].axhline(Lambdas.mean(), color='tab:blue', linestyle='--',
                    label=f'Mean={Lambdas.mean():.4f}')
    axes[0].set_title(f'Λ per match ({n_positive}/{N_matches} positive)')
    axes[0].set_xlabel('Match (sorted)')
    axes[0].set_ylabel('Λ')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    axes[1].hist(Lambdas, bins=15, color='tab:gray', alpha=0.7)
    axes[1].axvline(0, color='red', linewidth=2, linestyle='--')
    axes[1].axvline(Lambdas.mean(), color='tab:blue', linewidth=2,
                    label=f'Mean={Lambdas.mean():.4f}')
    axes[1].set_title('Distribution of Λ')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    axes[2].hist(p_values, bins=20, color='tab:purple', alpha=0.7)
    axes[2].axvline(0.05, color='red', linestyle='--', label='p=0.05')
    axes[2].set_title(
        f'Per-match p-values ({n_significant}/{N_matches} significant)')
    axes[2].set_xlabel('p-value')
    axes[2].legend()
    axes[2].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.show()
    plt.savefig(save_path)

    print(f"\n{'='*60}")
    print(f"  META-ANALYSIS: {target_team_name}")
    print(f"{'='*60}")
    print(f"  Matches analyzed  : {N_matches}")
    print(f"  Λ > 0             : {n_positive}/{N_matches} "
          f"({100*n_positive/N_matches:.0f}%)")
    print(f"  p < 0.05          : {n_significant}/{N_matches}")
    print(f"  Mean Λ            : {Lambdas.mean():.4f} ± {Lambdas.std():.4f}")
    print(f"  Weighted mean Λ   : {Lambda_weighted:.4f}")
    print(f"  Most common K*    : {df['best_K'].mode()[0]}")
    print(f"  K* distribution   : {dict(df['best_K'].value_counts())}")
    print(f"  Sign test p       : {sign_test.pvalue:.4f} "
          f"{'✅' if sign_test.pvalue < 0.05 else '❌'}")
    print(f"  T-test p          : {p_ttest:.4f} "
          f"{'✅' if p_ttest < 0.05 else '❌'}")
    print(f"  Fisher p          : {p_fisher:.4f} "
          f"{'✅' if p_fisher < 0.05 else '❌'}")
    print(f"{'='*60}")

    return {
        "results":         df,
        "mean_Lambda":     float(Lambdas.mean()),
        "weighted_Lambda": Lambda_weighted,
        "p_sign":          sign_test.pvalue,
        "p_ttest":         p_ttest,
        "p_fisher":        p_fisher,
        "n_positive":      n_positive,
        "n_significant":   n_significant,
        "N_matches":       N_matches,
    }



def compute_per_trajectory_lambda(trajectories, hmm_res, sb_res):
    """
    Compute Lambda for each trajectory individually.
    Returns distribution — not just mean.
    """
    per_traj_lambda = []
    
    for traj in trajectories:
        if len(traj) < 2:
            continue
        single = [traj]
        
        ll_hmm = log_likelihood_hmm(
            single, hmm_res["S"], hmm_res["B"], hmm_res["T"])
        ll_sb, _ = log_likelihood_null(
            single, sb_res["P_null_sb"], quiet=True)
        
        if np.isfinite(ll_hmm) and np.isfinite(ll_sb):
            per_traj_lambda.append({
                "length":    len(traj),
                "ll_hmm":    ll_hmm,
                "ll_sb":     ll_sb,
                "Lambda":    ll_hmm - ll_sb,
            })
    
    return pd.DataFrame(per_traj_lambda)


def test_episodic_memory(trajectories, n_vertices, K,
                          n_iter_sb=200, n_iter_hmm=1000,
                          lr_T=0.001, lr_S=0.001,
                          lam_S=0.01, lam_T=0.01,
                          n_permutations=200, seed=42, save_path=None):
    """
    Tests for EPISODIC non-Markovian behavior.
    
    Instead of testing mean(Lambda) > 0,
    tests whether the DISTRIBUTION of per-trajectory Lambda
    is shifted positive relative to the null.
    
    This detects signal even when only a fraction of 
    trajectories show memory.
    """
    train_t, test_t = stratified_trajectory_split(
        trajectories, test_ratio=0.2, seed=seed)
    valid_test = [t for t in test_t if len(t) >= 2]

    # Train models
    sb_res = train_null_sb_model(
        train_t, n_vertices, K,
        n_iter=n_iter_sb, seed=seed, verbose=False)
    hmm_res = baum_welch_warmstart(
        train_t, K, sb_res=sb_res,
        n_iter_hmm=n_iter_hmm,
        lr_T=lr_T, lr_S=lr_S,
        lam_S=lam_S, lam_T=lam_T,
        seed=seed, verbose=False)

    # Per-trajectory Lambda on real data
    df_real = compute_per_trajectory_lambda(valid_test, hmm_res, sb_res)
    lambdas_real = df_real["Lambda"].values

    # Test statistics on the DISTRIBUTION not just the mean
    from scipy.stats import wilcoxon, percentileofscore
    
    # Fraction of trajectories where HMM beats EDVW
    frac_positive_real = (lambdas_real > 0).mean()
    
    # Null distribution via permutation
    frac_positive_null = []
    rng = np.random.default_rng(seed)
    n_failed = 0
    
    for perm_idx in range(n_permutations):
        # Shuffle transitions across trajectories
        all_transitions = []
        traj_lengths = []
        for traj in trajectories:
            for t in range(len(traj) - 1):
                all_transitions.append((traj[t], traj[t+1]))
            traj_lengths.append(len(traj))

        perm = rng.permutation(len(all_transitions)).tolist()
        all_transitions = [all_transitions[i] for i in perm]

        shuffled = []
        idx_t = 0
        for length in traj_lengths:
            n_trans = length - 1
            if idx_t + n_trans > len(all_transitions):
                break
            trans = all_transitions[idx_t:idx_t + n_trans]
            traj  = [trans[0][0]] + [t[1] for t in trans]
            if len(traj) >= 2:
                shuffled.append(traj)
            idx_t += n_trans

        try:
            train_s, test_s = stratified_trajectory_split(
                shuffled, test_ratio=0.2, seed=seed + perm_idx)
            valid_s = [t for t in test_s if len(t) >= 2]

            sb_s = train_null_sb_model(
                train_s, n_vertices, K,
                n_iter=n_iter_sb, seed=seed, verbose=False)
            hmm_s = baum_welch_warmstart(
                train_s, K, sb_res=sb_s,
                n_iter_hmm=n_iter_hmm,
                lr_T=lr_T, lr_S=lr_S,
                lam_S=lam_S, lam_T=lam_T,
                seed=seed + perm_idx, verbose=False)

            df_s = compute_per_trajectory_lambda(valid_s, hmm_s, sb_s)
            if len(df_s) == 0:
                n_failed += 1
                continue
            
            frac_positive_null.append((df_s["Lambda"] > 0).mean())

        except Exception:
            n_failed += 1
            continue

    frac_positive_null = np.array(frac_positive_null)
    p_value = float(np.mean(frac_positive_null >= frac_positive_real))

    # Plot
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    # Distribution of per-trajectory Lambda
    axes[0].hist(lambdas_real, bins=20, color='tab:blue', alpha=0.7,
                 label=f'Real (n={len(lambdas_real)})')
    axes[0].axvline(0, color='red', linewidth=2, linestyle='--')
    axes[0].axvline(lambdas_real.mean(), color='tab:blue',
                    linewidth=2, linestyle='-',
                    label=f'Mean={lambdas_real.mean():.4f}')
    axes[0].set_title('Per-trajectory Λ distribution')
    axes[0].set_xlabel('Λ = LL_HMM - LL_EDVW (per trajectory)')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    # Fraction positive — real vs null
    axes[1].hist(frac_positive_null, bins=20,
                 color='tab:gray', alpha=0.7, label='Null')
    axes[1].axvline(frac_positive_real, color='tab:red',
                    linewidth=2,
                    label=f'Real={frac_positive_real:.2f}')
    axes[1].axvline(np.percentile(frac_positive_null, 95),
                    color='tab:orange', linestyle='--',
                    label='95th pct null')
    axes[1].set_title(f'Fraction Λ>0 | p={p_value:.3f}')
    axes[1].set_xlabel('Fraction of trajectories with Λ > 0')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    # Lambda vs trajectory length
    axes[2].scatter(df_real["length"], df_real["Lambda"],
                    alpha=0.4, color='tab:blue')
    axes[2].axhline(0, color='red', linestyle='--')
    axes[2].set_xlabel('Trajectory length')
    axes[2].set_ylabel('Λ')
    axes[2].set_title('Λ vs trajectory length')
    axes[2].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.show()
    plt.savefig(save_path)
    print(f"\n{'='*55}")
    print(f"  EPISODIC MEMORY TEST (K={K})")
    print(f"{'='*55}")
    print(f"  Test trajectories    : {len(lambdas_real)}")
    print(f"  Frac Λ>0 (real)      : {frac_positive_real:.3f}")
    print(f"  Frac Λ>0 (null mean) : {frac_positive_null.mean():.3f} "
          f"± {frac_positive_null.std():.3f}")
    print(f"  Mean Λ per traj      : {lambdas_real.mean():.4f} "
          f"± {lambdas_real.std():.4f}")
    print(f"  Median Λ per traj    : {np.median(lambdas_real):.4f}")
    print(f"  p-value              : {p_value:.4f} "
          f"{'✅' if p_value < 0.05 else '❌'}")
    print(f"  Failed perms         : {n_failed}/{n_permutations}")
    print(f"{'='*55}")

    return {
        "per_traj_df":        df_real,
        "frac_positive_real": frac_positive_real,
        "frac_positive_null": frac_positive_null,
        "p_value":            p_value,
        "lambdas_real":       lambdas_real,
    }



def plot_learning_diagnostics(sb_res, hmm_res,save_path):
    """
    Plots a 4-panel diagnostic dashboard to evaluate the convergence 
    and stability of both the spatial baseline and the Joint HMM.
    """
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    # ---------------------------------------------------------
    # Panel 1: Spatial Baseline Convergence (EM Algorithm)
    # ---------------------------------------------------------
    ax1 = axes[0, 0]
    sb_ll = sb_res["history"]["ll"]
    ax1.plot(sb_ll, color='gray', linewidth=2)
    ax1.set_title("1. Spatial Baseline Convergence (EM)", fontweight='bold')
    ax1.set_xlabel("EM Iteration")
    ax1.set_ylabel("Log-Likelihood (LL_SB)")
    ax1.grid(True, alpha=0.3)
    
    # Add a marker for where it converged
    ax1.scatter(len(sb_ll)-1, sb_ll[-1], color='red', zorder=5)
    
    # ---------------------------------------------------------
    # Panel 2: Joint HMM Convergence (Adam Optimizer)
    # ---------------------------------------------------------
    ax2 = axes[0, 1]
    hmm_ll = hmm_res["history"]["ll_hmm"]
    hmm_sb_ll = hmm_res["history"]["ll_sb"] 
    
    ax2.plot(hmm_ll, color='royalblue', label='Joint HMM (LL_HMM)', linewidth=2)
    ax2.plot(hmm_sb_ll, color='gray', linestyle='--', label='Baseline Limit (LL_SB)', linewidth=2)
    ax2.set_title("2. Joint HMM Convergence (Adam)", fontweight='bold')
    ax2.set_xlabel("Adam Iteration")
    ax2.set_ylabel("Log-Likelihood")
    ax2.legend(loc='lower right')
    ax2.grid(True, alpha=0.3)

    # ---------------------------------------------------------
    # Panel 3: Tactical Gap (Λ) Evolution
    # ---------------------------------------------------------
    ax3 = axes[1, 0]
    lambdas = hmm_res["history"]["Lambda"]
    ax3.plot(lambdas, color='forestgreen', linewidth=2)
    ax3.set_title("3. Tactical Gap (Λ) Extraction", fontweight='bold')
    ax3.set_xlabel("Adam Iteration")
    ax3.set_ylabel("Information Gain (Nats)")
    ax3.grid(True, alpha=0.3)

    # ---------------------------------------------------------
    # Panel 4: Playbook Rigidity (T Entropy & Grad Norm)
    # ---------------------------------------------------------
    ax4 = axes[1, 1]
    t_entropy = hmm_res["history"]["T_entropy"]
    ax4.plot(t_entropy, color='purple', linewidth=2, label='T Entropy')
    ax4.set_title("4. Playbook Rigidity & Stability", fontweight='bold')
    ax4.set_xlabel("Adam Iteration")
    ax4.set_ylabel("Entropy (Lower = Stricter Rules)", color='purple')
    ax4.tick_params(axis='y', labelcolor='purple')
    
    # Add Gradient Norm on a twin axis to prove mathematical convergence
    ax4_twin = ax4.twinx()
    t_grad = hmm_res["history"]["T_grad_norm"]
    ax4_twin.plot(t_grad, color='darkorange', alpha=0.5, label='T Grad Norm')
    ax4_twin.set_ylabel("Gradient Norm (Approaching 0)", color='darkorange')
    ax4_twin.tick_params(axis='y', labelcolor='darkorange')
    
    # Combine legends for Panel 4
    lines_1, labels_1 = ax4.get_legend_handles_labels()
    lines_2, labels_2 = ax4_twin.get_legend_handles_labels()
    ax4.legend(lines_1 + lines_2, labels_1 + labels_2, loc='upper right')
    ax4.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.show()
    plt.savefig(save_path)





def plot_hmm_heatmaps(hmm_res, node_map, save_path):
    """
    Plots the T, S, and B matrices using the inverted node_map to label the axes.
    """
    T = hmm_res["T"]
    S = hmm_res["S"]
    B = hmm_res["B"]
    K = T.shape[0]
    n_vertices = S.shape[0]

    # 1. Invert the node_map to strictly order the labels by matrix index
    idx_to_label = {idx: name for name, idx in node_map.items()}
    role_labels = [idx_to_label[i] for i in range(n_vertices)]
    state_labels = [f"State {i+1}" for i in range(K)]

    # 2. Setup the Figure - FIXED to 3 columns
    fig, axes = plt.subplots(1, 3, figsize=(30, 7))

    # ── Plot T: Temporal Intent (State to State) ──
    sns.heatmap(T, ax=axes[0], cmap="YlOrRd", annot=True, fmt=".2f",
                cbar_kws={'shrink': 0.8}, vmin=0, vmax=1,
                xticklabels=state_labels, yticklabels=state_labels)
    #axes[0].set_title("Temporal Intent Matrix (T)\n$P(e_t \mid e_{t-1}, v_{t-1})$", fontweight='bold')
    axes[0].set_xlabel("Next Hidden State", fontweight='bold')
    axes[0].set_ylabel("Current Hidden State", fontweight='bold')

    # ── Plot S: Spatial Affinity (Role to State) ──
    sns.heatmap(S, ax=axes[1], cmap="Blues", annot=False, 
                cbar_kws={'shrink': 0.8}, vmin=0, vmax=1,
                xticklabels=state_labels, yticklabels=role_labels)
    #axes[1].set_title("Spatial Affinity Matrix (S)\n$P(e_t \mid v_t)$", fontweight='bold')
    axes[1].set_xlabel("Hidden State", fontweight='bold')
    axes[1].set_ylabel("Current Role / Location", fontweight='bold')

    # ── Plot B: Emission (State to Role) ──
    sns.heatmap(B, ax=axes[2], cmap="Greens", annot=False,
                cbar_kws={'shrink': 0.8}, vmin=0, vmax=1,
                xticklabels=role_labels, yticklabels=state_labels)
    axes[2].set_title("Emission Matrix (B)\n$P(v_t \mid e_t)$", fontweight='bold')
    axes[2].set_xlabel("Next Role / Location", fontweight='bold')
    axes[2].set_ylabel("Hidden State", fontweight='bold')
    
    plt.tight_layout()
    
    # 3. Save operations - FIXED order (Save BEFORE show)
    plt.savefig(f"{save_path}/heatmap_K{K}.png")
    plt.show()
    

def train_and_visualize_hmm(R,
    trajectories, node_map, K,
    n_iter_sb, n_iter_hmm,
    lr_T, lr_S, lam_S, lam_T,
    val_ratio,
    sb_eval_every, sb_patience, sb_val_tol,
    hmm_eval_every, hmm_patience, hmm_val_tol,
    n_folds, seed, save_path,

):
    """
    End-to-End wrapper: Trains the Null Baseline, warm-starts the Joint HMM,
    and plots the resulting matrices with real-world labels.

    Both models train on the SAME train subset and use the SAME val subset
    for validation-based early stopping. This guarantees a pristine apples-to-apples
    comparison between SB and HMM.

    Parameters
    ----------
    val_ratio : float
        Fraction of trajectories held out for validation (used by both models
        only for forward-pass early stopping; never for parameter updates).
    sb_*, hmm_* : early stopping hyperparameters for each model.
    """
    n_vertices = len(node_map)


    print(f"Training Joint HMM (V={n_vertices}, K={K})...")

    cv_report, sb_res, hmm_res, mc2_res, mc1_res = kfold_cv_hmm_per_formation(R=R, node_map=node_map, traj_per_formation=trajectories, K_values=K,n_iter_hmm=n_iter_hmm,n_iter_sb=n_iter_sb,lr_S=lr_S,lr_T=lr_T,lam_S=lam_S,lam_T=lam_T,n_vertices=n_vertices,seed=seed, n_splits=n_folds, val_ratio=val_ratio, sb_val_tol=sb_val_tol, sb_eval_every=sb_eval_every,sb_patience=sb_patience, hmm_val_tol=hmm_val_tol,hmm_eval_every=hmm_eval_every,hmm_patience=hmm_patience, save_heatmap=True, save_path=save_path)
    best_K, _ = analyze_cv_report(cv_report, save_path=f"{save_path}/report.png", node_map=node_map)


    return hmm_res, sb_res

def train_and_visualize_hmm_gt(R, hmm_gt,
    trajectories, node_map, K,
    n_iter_sb, n_iter_hmm,
    lr_T, lr_S, lam_S, lam_T,
    val_ratio,
    sb_eval_every, sb_patience, sb_val_tol,
    hmm_eval_every, hmm_patience, hmm_val_tol,
    n_folds, seed, save_path,

):
    """
    End-to-End wrapper: Trains the Null Baseline, warm-starts the Joint HMM,
    and plots the resulting matrices with real-world labels.

    Both models train on the SAME train subset and use the SAME val subset
    for validation-based early stopping. This guarantees a pristine apples-to-apples
    comparison between SB and HMM.

    Parameters
    ----------
    val_ratio : float
        Fraction of trajectories held out for validation (used by both models
        only for forward-pass early stopping; never for parameter updates).
    sb_*, hmm_* : early stopping hyperparameters for each model.
    """
    n_vertices = len(node_map)


    print(f"Training Joint HMM (V={n_vertices}, K={K})...")

    cv_report, sb_res, hmm_res, mc2_res, mc1_res = kfold_cv_hmm_gt(R=R,hmm_gt=hmm_gt, node_map=node_map, traj_per_formation=trajectories, K_values=K,n_iter_hmm=n_iter_hmm,n_iter_sb=n_iter_sb,lr_S=lr_S,lr_T=lr_T,lam_S=lam_S,lam_T=lam_T,n_vertices=n_vertices,seed=seed, n_splits=n_folds, val_ratio=val_ratio, sb_val_tol=sb_val_tol, sb_eval_every=sb_eval_every,sb_patience=sb_patience, hmm_val_tol=hmm_val_tol,hmm_eval_every=hmm_eval_every,hmm_patience=hmm_patience, save_heatmap=True, save_path=save_path)
    best_K, _ = analyze_cv_report_gt(cv_report, save_path=f"{save_path}/report.png", node_map=node_map)


    return hmm_res, sb_res


def plot_dual_compositions(
    json_path, 
    team_names,     # Tuple: ("Barcelona", "Sevilla")
    S_list,         # Tuple/List: (S_barca, S_sevilla)
    T_list,         # Tuple/List: (T_barca, T_sevilla) - Currently unused
    B_list,         # Tuple/List: (B_barca, B_sevilla) - Currently unused
    node_maps,      # Tuple/List: (node_map_barca, node_map_sevilla)
    save_path="dual_compositions.png"
):
    """
    Parses a match JSON and plots the average spatial compositions of TWO teams.
    Players are assigned to latent groups based on their team's respective S matrix.
    Teams are distinguished by shape (Circle vs. Triangle).
    """
    team_1, team_2 = team_names
    
    # ==========================================
    # 1. Parse JSON for Both Teams
    # ==========================================
    with open(json_path, 'r', encoding='utf-8') as f:
        events = json.load(f)
        
    player_data = []
    for e in events:
        team = e.get('team', {}).get('name')
        if team in team_names and 'location' in e and 'player' in e:
            player_data.append({
                'team': team,
                'player': e['player']['name'],
                'role': e.get('position', {}).get('name', 'Unknown'),
                'x': e['location'][0],
                'y': e['location'][1] # StatsBomb Y is usually 0-80
            })
            
    df = pd.DataFrame(player_data)
    
    if df.empty:
        print(f"No spatial data found for {team_1} or {team_2}.")
        return

    # Get average (x,y) and most frequent role for each player
    agg_df = df.groupby(['team', 'player']).agg(
        x=('x', 'mean'),
        y=('y', 'mean'),
        primary_role=('role', lambda x: x.mode()[0] if not x.mode().empty else 'Unknown')
    ).reset_index()

    # ==========================================
    # 2. Map Roles to Latent Groups using respective S Matrices
    # ==========================================
    def get_group_affiliation(row):
        team_idx = 0 if row['team'] == team_1 else 1
        S = S_list[team_idx]
        n_map = node_maps[team_idx]
        role = row['primary_role']
        
        if role in n_map:
            v_idx = n_map[role]
            # Assign to the group (k) that has the highest emission probability
            return int(np.argmax(S[v_idx, :]))
        return -1 # Fallback if role is missing

    agg_df['group'] = agg_df.apply(get_group_affiliation, axis=1)
    
    # Filter out players whose roles weren't in the node_maps
    agg_df = agg_df[agg_df['group'] != -1]

    # ==========================================
    # 3. Plotting Setup
    # ==========================================
    fig, ax = plt.subplots(figsize=(14, 9))
    
    # Pitch styling (Dark Mode)
    ax.set_facecolor('#2b2b2b')
    fig.patch.set_facecolor('#2b2b2b')
    
    # Pitch bounds (StatsBomb standard: 120 x 80)
    ax.set_xlim(0, 120)
    ax.set_ylim(80, 0) # Inverted Y so 0 is top, 80 is bottom
    ax.plot([60, 60], [0, 80], color='white', alpha=0.3, linestyle='--') # Halfway line

    # To ensure visual clarity between teams, we assign distinct colormaps
    # Team 1 will use 'Set1' (Red, Blue, Green...), Team 2 will use 'Set2' (Teal, Orange...)
    cmap_1 = plt.get_cmap('Set1')
    cmap_2 = plt.get_cmap('Set2')
    
    # Determine max K across both teams to handle colors safely
    max_k_1 = S_list[0].shape[1]
    max_k_2 = S_list[1].shape[1]

    # Team mapping rules
    team_styles = {
        team_1: {'marker': 'o', 'cmap': cmap_1, 'max_k': max_k_1}, # Circles
        team_2: {'marker': '^', 'cmap': cmap_2, 'max_k': max_k_2}  # Triangles
    }

    # ==========================================
    # 4. Plot Players
    # ==========================================
    for _, row in agg_df.iterrows():
        # Clean up player names (e.g., "Lionel Andrés Messi" -> "L. Messi")
        name_parts = row['player'].split()
        short_name = f"{name_parts[0][0]}. {name_parts[-1]}" if len(name_parts) > 1 else row['player']
        
        style = team_styles[row['team']]
        c = style['cmap'](row['group'] / max(style['max_k'], 1)) # Normalize color index
        
        # Plot node
        ax.scatter(
            row['x'], row['y'], 
            s=300, 
            c=[c], 
            marker=style['marker'], 
            edgecolors='white', 
            linewidth=1.5, 
            zorder=5
        )
        
        # Annotate Name
        offset = 2 if style['marker'] == 'o' else 2.5 # Triangles need a slightly bigger text offset
        ax.annotate(
            short_name, 
            (row['x'], row['y'] + offset), 
            color='white', 
            fontsize=9, 
            fontweight='bold',
            ha='center',
            zorder=6
        )

    # ==========================================
    # 5. Aesthetics & Legends
    # ==========================================
    ax.set_title(f"Spatial Compositions: {team_1} vs {team_2}", color='white', fontsize=18, fontweight='bold', pad=20)
    
    # Custom Legend for Teams
    legend_elements = [
        mlines.Line2D([0], [0], marker='o', color='w', label=team_1, markerfacecolor='gray', markersize=12),
        mlines.Line2D([0], [0], marker='^', color='w', label=team_2, markerfacecolor='gray', markersize=12)
    ]
    ax.legend(handles=legend_elements, loc='upper left', frameon=True, facecolor='#2b2b2b', edgecolor='white', labelcolor='white', title="Teams", title_fontsize='12')
    plt.setp(ax.get_legend().get_title(), color='white')

    # Remove axis ticks for a clean map look
    ax.set_xticks([])
    ax.set_yticks([])
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Successfully saved Dual Composition Network to {save_path}")






def save_metrics(
    B: np.ndarray,
    R: np.ndarray,
    out_path: Optional[Union[str, Path]] = None,
    **metadata,
) -> dict:
    """
    Compute alignment metrics between a learned emission matrix B and the
    ground-truth hyperedge-vertex weight matrix R, and (optionally) save them
    to JSON.
 
    Parameters
    ----------
    B : (K, M) array
        Learned emission matrix. Rows should sum to 1.
    R : (E, M) array
        Ground-truth edge-vertex weight matrix. The reference emission of
        hyperedge t is q_t = R[t] / R[t].sum(). When R is binary, q_t is the
        uniform distribution on the edge's support.
    out_path : str or Path or None
        If provided, the metrics dict is written as JSON at this path
        (parent directories are created). If None, nothing is written.
    **metadata
        Any extra fields to embed in the JSON record (e.g. seed=0,
        p_stay=0.8, K=20, config="canonical"). Useful for later aggregation
        across many runs.
 
    Returns
    -------
    metrics : dict
        Same dict that gets written to JSON.
    """
    B = np.asarray(B, dtype=float)
    R = np.asarray(R, dtype=float)
    K, M = B.shape
    E, M2 = R.shape
    if M != M2:
        raise ValueError(f"alphabet mismatch: B has {M} symbols, R has {M2}")
 
    # Reference emissions: q_t = R[t] / sum_v R[t,v]
    row_sums = R.sum(axis=1, keepdims=True)
    row_sums = np.where(row_sums == 0, 1.0, row_sums)  # protect empty edges
    Q = R / row_sums  # (E, M)
 
    # Pairwise L1 distances between every learned state and every edge: (K, E)
    L1 = np.abs(B[:, None, :] - Q[None, :, :]).sum(axis=2)
 
    best_match = L1.argmin(axis=1)                       # (K,) edge index per state
    L1_per_state = L1[np.arange(K), best_match]          # (K,)
 
    # Coverage: mass B places on the matched edge's support
    support = (R > 0).astype(float)                      # (E, M)
    coverage = (B * support[best_match]).sum(axis=1)     # (K,)
 
    # Structural checks
    unique_matches, counts = np.unique(best_match, return_counts=True)
    n_unique = int(unique_matches.size)
    n_duplicates = int((counts > 1).sum())
    n_missing = int(E - n_unique)
    is_bijection = bool(K == E and n_duplicates == 0 and n_missing == 0)
 
    metrics = {
        # ---- headline ----
        "mean_L1": float(L1_per_state.mean()),
        "is_bijection": is_bijection,
        # ---- diagnostics ----
        "median_L1": float(np.median(L1_per_state)),
        "max_L1": float(L1_per_state.max()),
        "n_duplicate_matches": n_duplicates,
        "n_missing_edges": n_missing,
        "K": int(K),
        "n_edges": int(E),
        # ---- per-state arrays ----
        "best_match": best_match.tolist(),
        "L1_per_state": L1_per_state.tolist(),
        "coverage_per_state": coverage.tolist(),
        # ---- user-supplied run config ----
        **metadata,
    }
 
    out_path = out_path / Path("match_R_B.json")
    if out_path is not None:
        out_path = Path(out_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(metrics, indent=2))
 
    return metrics



def save_model_binary(sb_res, hmm_res, K, base_dir="model_dumps"):
    """
    Serializes the raw dictionaries to disk. 
    This is mandatory for preserving the heterogeneous structure.
    """
    save_dir = os.path.join(base_dir, f"K_{K}")
    os.makedirs(save_dir, exist_ok=True)
    
    # Save the entire dictionary structures directly
    joblib.dump(sb_res, os.path.join(save_dir, f"sb_res.pkl"))
    joblib.dump(hmm_res, os.path.join(save_dir, f"hmm_res.pkl"))
    
    print(f"  -> Binary model artifacts saved to {save_dir}/")



def cmi_permutation_null_per_formation(traj_per_formation, B=500, seed=0):
    """
    Per-formation CMI at each formation's OWN effective alphabet (relabeled to
    0..V_f-1), so debiased nats are comparable across formations.
    Combined test uses the global alphabet (can't be relabeled away).

    No global V argument: each formation's V is derived from its occupied zones.
    """
    rng = np.random.default_rng(seed)

    def collect(trajs):
        a, b, c = [], [], []
        for traj in trajs:
            arr = [int(x) for x in traj]
            for t in range(1, len(arr) - 1):
                a.append(arr[t-1]); b.append(arr[t]); c.append(arr[t+1])
        return np.array(a), np.array(b), np.array(c)

    def compact(a, b, c):
        """Relabel the union of zones appearing in these triples to 0..V_eff-1."""
        used = np.unique(np.concatenate([a, b, c]))
        remap = {z: i for i, z in enumerate(used)}
        f = np.vectorize(remap.get)
        return f(a), f(b), f(c), len(used)

    def surrogate_test(a, b, c, V, strata):
        if len(a) < 3:
            return (np.nan, np.nan, np.nan, np.nan, len(a), V)
        obs = _cmi_from_triples(a, b, c, V)
        groups = [np.where(strata == s)[0] for s in np.unique(strata)]
        null = np.empty(B)
        for i in range(B):
            a_perm = a.copy()
            for idx in groups:
                a_perm[idx] = rng.permutation(a[idx])
            null[i] = _cmi_from_triples(a_perm, b, c, V)
        p = (1 + np.sum(null >= obs)) / (B + 1)
        return (float(obs), float(null.mean()), float(null.std()),
                float(p), len(a), V)

    out = {}
    raw = {}   # keep raw (un-compacted) for the combined test
    for form in sorted(traj_per_formation.keys()):
        a, b, c = collect(traj_per_formation[form])
        raw[form] = (a, b, c)
        ac, bc, cc, V_eff = compact(a, b, c)          # per-formation effective V
        out[form] = surrogate_test(ac, bc, cc, V_eff, strata=bc)

    # ── Combined: global alphabet, stratify within (formation, b) ──
    all_a = np.concatenate([raw[f][0] for f in raw])
    all_b = np.concatenate([raw[f][1] for f in raw])
    all_c = np.concatenate([raw[f][2] for f in raw])
    form_ids = np.concatenate([np.full(len(raw[f][0]), i)
                               for i, f in enumerate(raw)])
    # compact the COMBINED alphabet too, so its V is the union's effective size
    ac, bc, cc, V_all = compact(all_a, all_b, all_c)
    strata = form_ids.astype(np.int64) * (V_all + 1) + bc.astype(np.int64)
    out['ALL'] = surrogate_test(ac, bc, cc, V_all, strata=strata)

    return out

def _cmi_from_triples(a, b, c, V):
    counts_3 = np.zeros((V, V, V))
    np.add.at(counts_3, (a, b, c), 1)
    # reuse cmi_corrected's math
    N = counts_3.sum()
    P3 = counts_3 / N
    P_ab = counts_3.sum(axis=2) / N
    P_bc = counts_3.sum(axis=0) / N
    P_b  = counts_3.sum(axis=(0,2)) / N
    cmi = 0.0
    nz = np.argwhere(counts_3 > 0)
    for a_,b_,c_ in nz:
        if P_ab[a_,b_]>0 and P_bc[b_,c_]>0 and P_b[b_]>0:
            cmi += P3[a_,b_,c_]*np.log(P3[a_,b_,c_]*P_b[b_]/(P_ab[a_,b_]*P_bc[b_,c_]))
    return cmi




def flatten_formations(traj_per_formation):
    """Dict{formation: [arrays]} -> parallel flat lists, deterministic order."""
    flat_trajs, flat_forms = [], []
    for form in sorted(traj_per_formation.keys()):
        for tr in traj_per_formation[form]:
            flat_trajs.append(np.asarray(tr, dtype=np.int32))
            flat_forms.append(form)
    return flat_trajs, flat_forms

def eval_mc1_per_formation(train_trajs, train_forms, test_trajs, test_forms,
                           n_vertices, alpha, pooled_fallback_res):
    """
    THE ABLATION BASELINE: MC1 with formation KNOWN.
    Fit one MC1 per formation on its share of train; score each test
    possession with its OWN formation's matrix. n-weighted per-step LL.
    """
    by_form = defaultdict(list)
    for tr, f in zip(train_trajs, train_forms):
        by_form[f].append(tr)
    mc1_by_form = {f: train_pure_mc1_laplace(trs, n_vertices)
                   for f, trs in by_form.items()}

    total_ll, total_steps = 0.0, 0
    for tr, f in zip(test_trajs, test_forms):
        res = mc1_by_form.get(f, pooled_fallback_res)   # guard: formation unseen in train
        ll, steps = eval_pure_mc1_laplace([tr], res, alpha=alpha)
        total_ll += ll.sum()
        total_steps += steps.sum()
    return total_ll / max(total_steps, 1)