"""
The goal of this script is to compare the 

"""
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import wilcoxon
from collections import defaultdict
import scipy.sparse as sp
from tqdm import tqdm
from src.utils.socio_patterns.sp_utils import load_contacts_window
import bisect

def precompute_hmm_matrices(R, W):
    E, V = R.shape
    delta_e = R.sum(axis=1)                 
    d_v     = W.sum(axis=1)                 
    size_e  = np.maximum((R > 0).sum(axis=1), 1)  
    
    B = np.zeros_like(R, dtype=float)
    np.divide(R, delta_e[:, None], out=B, where=delta_e[:, None] > 0)
    
    S = np.zeros_like(W, dtype=float)
    np.divide(W, d_v[:, None], out=S, where=d_v[:, None] > 0)
    
    stay_prob   = np.maximum(0.0, (size_e - 2.0) / size_e)
    switch_prob = np.minimum(1.0, 2.0 / size_e)
    
    P_clique = S@B
    return B, S, stay_prob, switch_prob, P_clique

def plot_mle_evolution(step_gaps_hmm, step_gaps_hyper=None, save_path=None):
    """
    Generates a plot showing the evolution of the MLE gaps. 
    Dynamically adapts if P_hyper data is omitted.
    """
    max_t = max(step_gaps_hmm.keys())
    t_values = np.arange(1, max_t + 1)
    
    mean_gaps_hmm = []
    sample_sizes = []
    
    for t in t_values:
        gaps_hmm_at_t = np.array(step_gaps_hmm[t])
        mean_gaps_hmm.append(np.mean(gaps_hmm_at_t))
        sample_sizes.append(len(gaps_hmm_at_t))
        
    mean_gaps_hmm = np.array(mean_gaps_hmm)
    cumulative_hmm = np.cumsum(mean_gaps_hmm)
    
    fig, ax1 = plt.subplots(figsize=(10, 6))

    # Plot 1: Instantaneous Per-Step Gaps (HMM)
    ax1.plot(t_values, mean_gaps_hmm, color='blue', marker='o', markersize=4, label='Inst. Gap (HMM vs Clique)')
    
    # Optional: Instantaneous Gaps (Hyper)
    if step_gaps_hyper:
        mean_gaps_hyper = [np.mean(step_gaps_hyper[t]) for t in t_values]
        ax1.plot(t_values, mean_gaps_hyper, color='green', marker='s', markersize=4, linestyle='--', label='Inst. Gap (Hyper vs Clique)')
    
    ax1.set_xlabel('Transition Index ($t$)')
    ax1.set_ylabel('Mean Log-Likelihood Gap', color='black')
    ax1.axhline(0, color='black', linestyle=':', linewidth=1.5)
    
    # Plot 2: Cumulative Gaps over time (HMM)
    ax2 = ax1.twinx()
    ax2.plot(t_values, cumulative_hmm, color='red', linestyle='-', linewidth=2, label='Cumul. Gap (HMM)')
    
    # Optional: Cumulative Gaps (Hyper)
    if step_gaps_hyper:
        cumulative_hyper = np.cumsum(mean_gaps_hyper)
        ax2.plot(t_values, cumulative_hyper, color='orange', linestyle='-', linewidth=2, label='Cumul. Gap (Hyper)')
        
    ax2.set_ylabel('Cumulative Log-Likelihood Gap', color='black')
    
    # Add sample size distribution at the bottom
    ax3 = ax1.twinx()
    ax3.spines['right'].set_position(('outward', 60))
    ax3.bar(t_values, sample_sizes, alpha=0.1, color='gray', label='Sample Size')
    ax3.set_ylabel('Number of Active Trajectories', color='gray')
    ax3.set_ylim(0, max(sample_sizes) * 3) 
    
    plt.title('Evolution of Predictive Advantage over Trajectory Length')
    ax1.grid(True, linestyle=':', alpha=0.6)
    
    lines_1, labels_1 = ax1.get_legend_handles_labels()
    lines_2, labels_2 = ax2.get_legend_handles_labels()
    ax1.legend(lines_1 + lines_2, labels_1 + labels_2, loc='upper left')

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"\n[INFO] Temporal evolution plot saved successfully to: {save_path}")
    plt.close()

def evaluate_trajectories_old(trajectories, R, W, P_clique, P_hyper, save_path=None):
    """
    Evaluates the theoretical MLE of trajectories under HMM, Clique, and an empirical Hyper model.
    P_hyper: Tensor of shape (K, N, N) where K is the max transition index.
    """
    E, V = R.shape
    B, S, stay_prob, switch_prob, P_clique = precompute_hmm_matrices(R, W)    

    total_hmm_ll  = 0.0
    total_clique_ll = 0.0
    total_hyper_ll = 0.0
    total_transitions = 0
    
    traj_clique_mles = []
    traj_hmm_mles = []
    traj_hyper_mles = []
    
    step_gaps_hmm = defaultdict(list)
    step_gaps_hyper = defaultdict(list)
    
    mapped_trajectories = []
    for traj in trajectories:
        mapped_traj = [int(node) for node in traj] 
        if len(mapped_traj) >= 2:
            mapped_trajectories.append(mapped_traj)
            
    print(f"Evaluating {len(mapped_trajectories)} strictly aligned synthetic trajectories...")
            
    for traj in mapped_trajectories:
        L = len(traj)
        v_current = traj[0]
        alpha = S[v_current, :].copy()
        
        traj_hmm_ll = 0.0
        traj_clique_ll = 0.0
        traj_hyper_ll = 0.0
        
        temp_step_gaps_hmm = []
        temp_step_gaps_hyper = []
        
        for t in range(1, L):
            v_prev = traj[t-1]
            v_curr = traj[t]
            
            prob_clique = P_clique[v_prev, v_curr]
            prob_hyper = P_hyper[t-1, v_prev, v_curr] # t-1 maps step 1 to index 0
            
            total_switch_mass = np.sum(alpha * switch_prob)
            state_prior = (alpha * stay_prob) + (total_switch_mass * S[v_prev, :])
            alpha_unnormalized = state_prior * B[:, v_curr]
            prob_hmm = alpha_unnormalized.sum()
            
            # STRICT SAFETY CHECKS
            if prob_hmm == 0.0 or prob_clique == 0.0 or prob_hyper == 0.0:
                print(f"\n{'='*50}")
                print(f" FATAL ERROR: IMPOSSIBLE TRANSITION DETECTED")
                print(f"{'='*50}")
                print(f" Trajectory Index : {mapped_trajectories.index(traj)}")
                print(f" Time Step (t)    : {t}")
                print(f" Transition       : Node {v_prev} -> Node {v_curr}")
                print(f"{'-'*50}")
                print(f" prob_hmm         : {prob_hmm}")
                print(f" prob_clique      : {prob_clique}")
                print(f" prob_hyper       : {prob_hyper}")
                print(f"{'-'*50}")
                
                # Check HMM state mechanics if HMM failed
                if prob_hmm == 0.0:
                    active_edges = np.where(alpha > 0)[0]
                    print(f" [HMM DIAGNOSTICS]")
                    print(f" Active edges in alpha before step: {active_edges}")
                    print(f" Total switch mass available      : {total_switch_mass}")
                    
                    # Check if v_curr actually exists in the incidence matrices
                    edges_containing_vcurr = np.where(B[:, v_curr] > 0)[0]
                    print(f" Edges capable of emitting Node {v_curr} : {edges_containing_vcurr}")
                    
                    if len(edges_containing_vcurr) == 0:
                        print(f" -> CRITICAL FAULT: Node {v_curr} has no incident edges in matrix B.")
                
                print(f"{'='*50}\n")
                
                raise ValueError("Script halted due to impossible transition. Review the printout above.")
                
            step_clique_ll = np.log(prob_clique)
            traj_clique_ll += step_clique_ll
            
            step_hmm_ll = np.log(prob_hmm)
            traj_hmm_ll += step_hmm_ll
            
            step_hyper_ll = np.log(prob_hyper)
            traj_hyper_ll += step_hyper_ll
            
            temp_step_gaps_hmm.append(step_hmm_ll - step_clique_ll)
            temp_step_gaps_hyper.append(step_hyper_ll - step_clique_ll)
            
            alpha = alpha_unnormalized / prob_hmm

        else:
            # Executes only if the loop did NOT break (i.e., trajectory is valid)
            per_step_hmm = traj_hmm_ll / (L - 1)
            per_step_clique = traj_clique_ll / (L - 1)
            per_step_hyper = traj_hyper_ll / (L - 1)
            
            traj_hmm_mles.append(per_step_hmm)
            traj_clique_mles.append(per_step_clique)  
            traj_hyper_mles.append(per_step_hyper)
            
            total_hmm_ll += traj_hmm_ll
            total_clique_ll += traj_clique_ll
            total_hyper_ll += traj_hyper_ll
            total_transitions += (L - 1)
            
            for t_idx, gap in enumerate(temp_step_gaps_hmm):
                step_gaps_hmm[t_idx + 1].append(gap)
                
            for t_idx, gap in enumerate(temp_step_gaps_hyper):
                step_gaps_hyper[t_idx + 1].append(gap)

    avg_hmm_mle = total_hmm_ll / total_transitions
    avg_clique_mle = total_clique_ll / total_transitions
    avg_hyper_mle = total_hyper_ll / total_transitions
    
    delta_hmm = avg_hmm_mle - avg_clique_mle
    delta_hyper = avg_hyper_mle - avg_clique_mle
    
    print(f"\n--- MLE COMPARISON RESULTS ---")
    print(f"Total Transitions Evaluated : {total_transitions}")
    print(f"Clique Baseline (per step)  : {avg_clique_mle:.6f}")
    print(f"EDVW HMM (per step)         : {avg_hmm_mle:.6f}")
    print(f"Hyper Empirical (per step)  : {avg_hyper_mle:.6f}")
    print(f"Delta (HMM - Clique)        : {delta_hmm:+.6f}")
    print(f"Delta (Hyper - Clique)      : {delta_hyper:+.6f}")
    
    run_statistical_validation(traj_hmm_mles, traj_clique_mles)
    
    if save_path and step_gaps_hmm:
        plot_mle_evolution(step_gaps_hmm, step_gaps_hyper, save_path)
        
    return avg_hmm_mle, avg_clique_mle, avg_hyper_mle


def evaluate_trajectories(trajectories, R, W, P_clique, P_hyper=None, save_path=None):
    """
    Evaluates the theoretical MLE of trajectories.
    P_hyper is optional. If None, only HMM and Clique are evaluated.
    """
    E, V = R.shape
    B, S, stay_prob, switch_prob, P_clique = precompute_hmm_matrices(R, W)    

    total_hmm_ll  = 0.0
    total_clique_ll = 0.0
    total_hyper_ll = 0.0
    total_transitions = 0
    
    traj_clique_mles = []
    traj_hmm_mles = []
    traj_hyper_mles = []
    
    step_gaps_hmm = defaultdict(list)
    step_gaps_hyper = defaultdict(list)
    
    has_hyper = P_hyper is not None
    
    mapped_trajectories = []
    for traj in trajectories:
        mapped_traj = [int(node) for node in traj] 
        if len(mapped_traj) >= 2:
            mapped_trajectories.append(mapped_traj)
            
    print(f"Evaluating {len(mapped_trajectories)} strictly aligned trajectories...")
            
    for traj in mapped_trajectories:
        L = len(traj)
        v_current = traj[0]
        
        traj_hmm_ll = 0.0
        traj_clique_ll = 0.0
        traj_hyper_ll = 0.0
        
        temp_step_gaps_hmm = []
        temp_step_gaps_hyper = []
        
        # ==========================================
        # STEP 1: The Initial Markovian Step
        # ==========================================
        # The simulator forces a fresh edge draw from v_0 to v_1.
        # There is no 'stay_prob' because there is no prior edge.
        v_1 = traj[1]
        
        prob_clique = P_clique[v_current, v_1]
        
        # Pure initial draw: S * B
        state_prior = S[v_current, :].copy() 
        alpha_unnormalized = state_prior * B[:, v_1]
        prob_hmm = alpha_unnormalized.sum()
        
        if prob_hmm == 0.0 or prob_clique == 0.0:
             raise ValueError(f"\n[FATAL ERROR] Impossible initial transition at t=1 (Node {v_current} -> Node {v_1})")
             
        step_clique_ll = np.log(prob_clique)
        traj_clique_ll += step_clique_ll
        
        step_hmm_ll = np.log(prob_hmm)
        traj_hmm_ll += step_hmm_ll
        
        # Note: At t=1, prob_hmm and prob_clique should be mathematically identical!
        # The gap here should be exactly 0.0.
        temp_step_gaps_hmm.append(step_hmm_ll - step_clique_ll)
        
        if has_hyper:
             prob_hyper = P_hyper[0, v_current, v_1]
             if prob_hyper == 0.0:
                 raise ValueError(f"\n[FATAL ERROR] Empirical tensor zero detected at t=1")
             step_hyper_ll = np.log(prob_hyper)
             traj_hyper_ll += step_hyper_ll
             temp_step_gaps_hyper.append(step_hyper_ll - step_clique_ll)
             
        # Normalize to create the first true conditional belief state for t=2
        alpha = alpha_unnormalized / prob_hmm

        # ==========================================
        # STEP 2 to L: The Non-Markovian HMM Loop
        # ==========================================
        for t in range(2, L):
            v_prev = traj[t-1]
            v_curr = traj[t]
            
            prob_clique = P_clique[v_prev, v_curr]
            
            # Now the walker is in a hyperedge, so stay/switch inertia applies
            total_switch_mass = np.sum(alpha * switch_prob)
            state_prior = (alpha * stay_prob) + (total_switch_mass * S[v_prev, :])
            alpha_unnormalized = state_prior * B[:, v_curr]
            prob_hmm = alpha_unnormalized.sum()
            
            if prob_hmm == 0.0 or prob_clique == 0.0:
                raise ValueError(f"\n[FATAL ERROR] Impossible structural transition at t={t}")
                
            step_clique_ll = np.log(prob_clique)
            traj_clique_ll += step_clique_ll
            
            step_hmm_ll = np.log(prob_hmm)
            traj_hmm_ll += step_hmm_ll
            temp_step_gaps_hmm.append(step_hmm_ll - step_clique_ll)
            
            if has_hyper:
                prob_hyper = P_hyper[t-1, v_prev, v_curr]
                if prob_hyper == 0.0:
                     raise ValueError(f"\n[FATAL ERROR] Empirical tensor zero detected at t={t}")
                step_hyper_ll = np.log(prob_hyper)
                traj_hyper_ll += step_hyper_ll
                temp_step_gaps_hyper.append(step_hyper_ll - step_clique_ll)
            
            # Update Belief State
            alpha = alpha_unnormalized / prob_hmm

        # Execute if sequence is fully valid
        per_step_hmm = traj_hmm_ll / (L - 1)
        per_step_clique = traj_clique_ll / (L - 1)
        traj_hmm_mles.append(per_step_hmm)
        traj_clique_mles.append(per_step_clique)  
        
        total_hmm_ll += traj_hmm_ll
        total_clique_ll += traj_clique_ll
        total_transitions += (L - 1)
        
        for t_idx, gap in enumerate(temp_step_gaps_hmm):
            step_gaps_hmm[t_idx + 1].append(gap)
            
        if has_hyper:
            per_step_hyper = traj_hyper_ll / (L - 1)
            traj_hyper_mles.append(per_step_hyper)
            total_hyper_ll += traj_hyper_ll
            for t_idx, gap in enumerate(temp_step_gaps_hyper):
                step_gaps_hyper[t_idx + 1].append(gap)

    avg_hmm_mle = total_hmm_ll / total_transitions
    avg_clique_mle = total_clique_ll / total_transitions
    delta_hmm = avg_hmm_mle - avg_clique_mle
    
    print(f"\n--- MLE COMPARISON RESULTS ---")
    print(f"Total Transitions Evaluated : {total_transitions}")
    print(f"Clique Baseline (per step)  : {avg_clique_mle:.6f}")
    print(f"EDVW HMM (per step)         : {avg_hmm_mle:.6f}")
    print(f"Delta (HMM - Clique)        : {delta_hmm:+.6f}")
    
    if has_hyper:
        avg_hyper_mle = total_hyper_ll / total_transitions
        delta_hyper = avg_hyper_mle - avg_clique_mle
        print(f"Hyper Empirical (per step)  : {avg_hyper_mle:.6f}")
        print(f"Delta (Hyper - Clique)      : {delta_hyper:+.6f}")
    else:
        avg_hyper_mle = None
    
    run_statistical_validation(traj_hmm_mles, traj_clique_mles)
    
    if save_path:
        plot_mle_evolution(step_gaps_hmm, step_gaps_hyper if has_hyper else None, save_path)
        
    return avg_hmm_mle, avg_clique_mle, avg_hyper_mle


def run_statistical_validation(traj_hmm_mles, traj_clique_mles):
    """
    Executes a Wilcoxon signed-rank test on the paired array of trajectory MLEs.
    """
    hmm_scores = np.array(traj_hmm_mles)
    clique_scores = np.array(traj_clique_mles)
    
    differences = hmm_scores - clique_scores
    
    mean_delta = np.mean(differences)
    std_delta = np.std(differences, ddof=1)
    positive_ratio = np.sum(differences > 0) / len(differences)
    
    stat, p_value = wilcoxon(hmm_scores, clique_scores, alternative='greater')
    
    print(f"{'='*50}")
    print(f"  STATISTICAL VALIDATION (Wilcoxon Signed-Rank)")
    print(f"{'='*50}")
    print(f"  Sample Size (Trajectories) : {len(differences)}")
    print(f"  Mean Delta                 : {mean_delta:+.6f}")
    print(f"  Standard Deviation         : {std_delta:.6f}")
    print(f"  HMM Win Rate               : {positive_ratio * 100:.2f}%")
    print(f"  Test Statistic (W)         : {stat}")
    print(f"  p-value                    : {p_value:.3e}")
    print(f"{'='*50}")
    
    alpha = 0.05
    if p_value < alpha:
        print("\n  CONCLUSION: SIGNIFICANT")
        print("  The null hypothesis is rejected.")
        print("  The EDVW model provides a statistically significant predictive")
        print("  advantage over the memoryless clique projection.")
    else:
        print("\n  CONCLUSION: NOT SIGNIFICANT")
        print("  The null hypothesis cannot be rejected.")
        print("  The predictive advantage of the EDVW model is indistinguishable")
        print("  from random noise across this sample.")

    return p_value, positive_ratio






def precompute_temporal_hmm_matrices(R, W, T):
    delta_e = np.array(R.sum(axis=1)).flatten()
    d_v     = np.array(W.sum(axis=1)).flatten()
    size_e  = R.getnnz(axis=1)

    inv_delta_e = np.zeros_like(delta_e, dtype=float)
    inv_d_v     = np.zeros_like(d_v,     dtype=float)
    inv_delta_e[delta_e > 0] = 1.0 / delta_e[delta_e > 0]
    inv_d_v[d_v > 0]         = 1.0 / d_v[d_v > 0]

    B = sp.diags(inv_delta_e) @ R
    S = sp.diags(inv_d_v)     @ W

    k_max          = T.shape[0] - 1
    size_e_clipped = np.clip(size_e, 0, k_max)

    # ── FIX: T is now 3D. The diagonal requires all 3 indices (k=size, l=size, c=size)
    if T.ndim == 3:
        stay_prob = T[size_e_clipped, size_e_clipped, size_e_clipped]
    else:
        stay_prob = T[size_e_clipped, size_e_clipped]

    switch_prob = 1.0 - stay_prob
    P_clique = S @ B

    return B, S, stay_prob, switch_prob, P_clique



def precompute_temporal_hmm_matrices_predefined(R, W, T):
    """
    Computes emission (B) and switch (S) matrices strictly in sparse space.
    Prevents dense array RAM explosions via diagonal matrix multiplication.
    """
    # 1. Extract row sums as flat 1D NumPy arrays
    # .sum(axis=1) on a sparse matrix returns a 2D matrix, so we must flatten it
    delta_e = np.array(R.sum(axis=1)).flatten()
    d_v = np.array(W.sum(axis=1)).flatten()
    
    # 2. Extract hyperedge sizes instantly using the sparse structural property
    # getnnz(axis=1) counts the non-zero elements per row without boolean evaluation
    size_e = R.getnnz(axis=1)
    
    # 3. Construct sparse Emission matrix B
    inv_delta_e = np.zeros_like(delta_e, dtype=float)
    mask_e = delta_e > 0
    inv_delta_e[mask_e] = 1.0 / delta_e[mask_e]
    
    # B = D^{-1} * R
    # Pre-multiplying by a diagonal matrix scales the rows.
    B = sp.diags(inv_delta_e) @ R
    
    # 4. Construct sparse Switch matrix S
    inv_d_v = np.zeros_like(d_v, dtype=float)
    mask_v = d_v > 0
    inv_d_v[mask_v] = 1.0 / d_v[mask_v]
    
    # S = D^{-1} * W
    S = sp.diags(inv_d_v) @ W
    # 5. Extract probabilities from T
    stay_prob = T[size_e, size_e]
    switch_prob = 1.0 - stay_prob
    
    # 6. Compute sparse clique projection
    P_clique = S @ B
    
    return B, S, stay_prob, switch_prob, P_clique


def evaluate_temporal_emp_trajectories(trajectories, temporal_data, Te, node_map,  save_path=None):
    """
    Evaluates the empirical MLE of trajectories extracted from the temporal interactions, either from interactions datasets or messaging datasets.
    P_hyper is optional. If None, only HMM and Clique are evaluated.
    """


       

    total_hmm_ll  = 0.0
    total_clique_ll = 0.0
    total_transitions = 0
    
    traj_clique_mles = []
    traj_hmm_mles = []
    
    step_gaps_hmm = defaultdict(list)


            
# Iterate through every starting node
    for start_node, path_list in trajectories.items():
        for path_data in path_list:
            times = path_data['timestamp']
            traj = path_data['traj']
            L = len(traj)
            
            traj_hmm_ll = 0.0
            traj_clique_ll = 0.0
            temp_step_gaps_hmm = []
            
# ==========================================
            # STEP 1: The Initial Markovian Draw
            # ==========================================
            v_0 = traj[0]
            v_1 = traj[1]
            t_1 = times[1]
            
            R1 = temporal_data[t_1]['R_t']
            W1 = temporal_data[t_1]['W_t']
            edge_map_1 = temporal_data[t_1]['edge_map']

            B1, S1, stay_1, switch_1, P_clique1 = precompute_temporal_hmm_matrices(R1, W1, Te)
            
            v_0_idx = node_map[v_0]
            v_1_idx = node_map[v_1]
            prob_clique = P_clique1[v_0_idx, v_1_idx]
            
            # Extract slices as dense 1D arrays for safety and speed
            state_prior_1 = S1[v_0_idx, :].toarray().flatten() if sp.issparse(S1) else S1[v_0_idx, :]
            B1_col = B1[:, v_1_idx].toarray().flatten() if sp.issparse(B1) else B1[:, v_1_idx]
            
            alpha_unnormalized = state_prior_1 * B1_col
            prob_hmm = alpha_unnormalized.sum()
            
            if prob_hmm == 0.0 or prob_clique == 0.0:
                raise ValueError(f"[FATAL ERROR] Impossible initial transition at t={t_1} ({v_0} -> {v_1})")
                
            step_clique_ll = np.log(prob_clique)
            traj_clique_ll += step_clique_ll
            
            step_hmm_ll = np.log(prob_hmm)
            traj_hmm_ll += step_hmm_ll
            temp_step_gaps_hmm.append(step_hmm_ll - step_clique_ll)
                
            # Normalize to create the belief state (alpha) for the PAST topology
            alpha_prev = alpha_unnormalized / prob_hmm
            
            # Lock in the past variables
            stay_prev = stay_1
            switch_prev = switch_1
            idx_to_edge_prev = {idx: e for e, idx in edge_map_1.items()} # Invert map

            # ==========================================
            # STEP 2 to L: The Non-Markovian OD-HMM Loop
            # ==========================================
            for step in range(2, L):
                v_prev = traj[step - 1]  
                v_curr = traj[step]      
                t_curr = times[step]     
                
                R_curr = temporal_data[t_curr]['R_t']
                W_curr = temporal_data[t_curr]['W_t']
                edge_map_curr = temporal_data[t_curr]['edge_map']
                E_curr = R_curr.shape[0] # The size of the NEW state space
                
                B_curr, S_curr, stay_curr, switch_curr, P_clique_curr = precompute_temporal_hmm_matrices(R_curr, W_curr, Te)
                v_prev_idx = node_map[v_prev]
                v_curr_idx = node_map[v_curr]
                
                
                # -----------------------------------------------------------
                # THE TEMPORAL PROJECTION (Strictly Conserved)
                # -----------------------------------------------------------
                stay_mass_prev = alpha_prev * stay_prev
                switch_mass_prev = alpha_prev * switch_prev
                total_switch_mass = switch_mass_prev.sum()

                mapped_stay_mass = np.zeros(E_curr)
                lost_stay_mass = 0.0

                for idx_prev, mass in enumerate(stay_mass_prev):
                    if mass > 0:
                        edge_tuple = idx_to_edge_prev[idx_prev]
                        # The walker can ONLY stay if the exact clique physically survived
                        if edge_tuple in edge_map_curr:
                            idx_curr = edge_map_curr[edge_tuple]
                            mapped_stay_mass[idx_curr] = mass
                        else:
                            # The edge dissolved. The mass cannot stay, it MUST switch.
                            lost_stay_mass += mass
                            
                # Re-route the broken inertia back into the switch pool
                total_switch_mass += lost_stay_mass
                            
                # -----------------------------------------------------------
                # EVALUATE THE PRESENT TRANSITION
                # -----------------------------------------------------------
                S_curr_row = S_curr[v_prev_idx, :].toarray().flatten() if sp.issparse(S_curr) else S_curr[v_prev_idx, :]
                
                # Both arrays are now strictly size E_curr. The math works perfectly.
                #state_prior = mapped_stay_mass + (total_switch_mass * S_curr_row)
                
                # CURRENT (collapses to null when p_stay=0)
                state_prior = mapped_stay_mass + (total_switch_mass * S_curr_row) 

                B_curr_col = B_curr[:, v_curr_idx].toarray().flatten() if sp.issparse(B_curr) else B_curr[:, v_curr_idx]
                alpha_unnormalized = state_prior * B_curr_col
                
                prob_hmm = alpha_unnormalized.sum()
                prob_clique = P_clique_curr[v_prev_idx, v_curr_idx]
                
                if prob_hmm == 0.0 or prob_clique == 0.0:
                    # The trajectory hit a dead end, likely due to a severed hyperedge
                    # Break out or handle the zero-probability event appropriately
                    break
                    
                step_clique_ll = np.log(prob_clique)
                traj_clique_ll += step_clique_ll
                
                step_hmm_ll = np.log(prob_hmm)
                traj_hmm_ll += step_hmm_ll
                temp_step_gaps_hmm.append(step_hmm_ll - step_clique_ll)
                
                # Lock in the current state as the "past" for the next loop iteration
                alpha_prev = alpha_unnormalized / prob_hmm
                stay_prev = stay_curr
                switch_prev = switch_curr
                idx_to_edge_prev = {idx: e for e, idx in edge_map_curr.items()}
        
                
                # Update Belief State
                alpha = alpha_unnormalized / prob_hmm

            # Execute if sequence is fully valid
            per_step_hmm = traj_hmm_ll / (L - 1)
            per_step_clique = traj_clique_ll / (L - 1)
            traj_hmm_mles.append(per_step_hmm)
            traj_clique_mles.append(per_step_clique)  
            
            total_hmm_ll += traj_hmm_ll
            total_clique_ll += traj_clique_ll
            total_transitions += (L - 1)
            
            for t_idx, gap in enumerate(temp_step_gaps_hmm):
                step_gaps_hmm[t_idx + 1].append(gap)
                

    avg_hmm_mle = total_hmm_ll / total_transitions
    avg_clique_mle = total_clique_ll / total_transitions
    delta_hmm = avg_hmm_mle - avg_clique_mle
    
    print(f"\n--- MLE COMPARISON RESULTS ---")
    print(f"Total Transitions Evaluated : {total_transitions}")
    print(f"Clique Baseline (per step)  : {avg_clique_mle:.6f}")
    print(f"EDVW HMM (per step)         : {avg_hmm_mle:.6f}")
    print(f"Delta (HMM - Clique)        : {delta_hmm:+.6f}")

    
    run_statistical_validation(traj_hmm_mles, traj_clique_mles)
    
    if save_path:
        plot_mle_evolution(step_gaps_hmm, save_path)
        
    return avg_hmm_mle, avg_clique_mle



def _get_row(M, idx):
    row = M[idx, :]
    return row.toarray().flatten() if sp.issparse(row) else np.asarray(row).flatten()

def _get_col(M, idx):
    col = M[:, idx]
    return col.toarray().flatten() if sp.issparse(col) else np.asarray(col).flatten()

def _get_edge_list(edge_map):
    """Returns edges ordered by their index."""
    return [edge for edge, _ in sorted(edge_map.items(), key=lambda x: x[1])]

def evaluate_sociopatterns_trajectories(
    trajectories_list,
    temporal_data,
    T_learned,
    node_map,
    k_max = 20,
    eps   = 1e-300,
):
    """
    Forward algorithm using T[k,l,c] for overlap-weighted routing.

    At each step, both models predict P(v_curr | context):

      NULL: P(v_curr | v_prev) 
            = sum_e  S[v_prev, e] * B[e, v_curr]
            = clique projection — ignores previous group

      HMM:  P(v_curr | e_prev, v_prev)
            = sum_e  w(e) * B[e, v_curr]
            where w(e) = [sum_{e'} alpha[e'] * T[|e'|,|e|,|e'∩e|]] * S[v_prev,e]
            — weights edges by T-overlap with previous belief state
            — NOT normalized before emission (critical fix)

    Delta > 0 means T[k,l,c] shifts probability mass toward
    the correct next node beyond what uniform routing gives.
    """
    total_hmm_ll      = 0.0
    total_null_ll     = 0.0
    total_transitions = 0

    traj_hmm_mles  = []
    traj_null_mles = []

    # ── Diagnostics ───────────────────────────────────────────
    n_single_edge   = 0   # steps where v_prev has only 1 edge → no T signal
    n_multi_edge    = 0   # steps where v_prev has >1 edges → T can help
    n_skipped       = 0

    for traj_data in tqdm(trajectories_list, desc="Evaluating"):
        traj   = traj_data['traj']
        times  = traj_data['times']
        L      = len(traj)
        if L < 3:
            continue

        traj_hmm_ll  = 0.0
        traj_null_ll = 0.0
        valid        = True

        # ── Step 0→1: identical for both models ───────────────
        v_0     = traj[0];  v_1     = traj[1]
        v_0_idx = node_map.get(v_0, -1)
        v_1_idx = node_map.get(v_1, -1)
        t_1     = times[1]

        td_1 = temporal_data.get(t_1)
        if td_1 is None or v_0_idx < 0 or v_1_idx < 0:
            n_skipped += 1
            continue

        B1, S1, _, _, _ = precompute_temporal_hmm_matrices(
            td_1['R_t'], td_1['W_t'],
            np.zeros((k_max+1, k_max+1))
        )
        S1_row = _get_row(S1, v_0_idx)
        B1_col = _get_col(B1, v_1_idx)

        alpha      = S1_row * B1_col
        prob_step1 = alpha.sum()
        if prob_step1 < eps:
            n_skipped += 1
            continue

        traj_hmm_ll  += np.log(prob_step1)
        traj_null_ll += np.log(prob_step1)
        alpha        /= prob_step1

        edges_prev = _get_edge_list(td_1['edge_map'])

        # ── Steps 2…L ─────────────────────────────────────────
        for step in range(2, L):
            v_prev     = traj[step-1];  v_curr     = traj[step]
            v_prev_idx = node_map.get(v_prev, -1)
            v_curr_idx = node_map.get(v_curr, -1)
            t_curr     = times[step]

            td_curr = temporal_data.get(t_curr)
            if td_curr is None or v_prev_idx < 0 or v_curr_idx < 0:
                valid = False; break

            B_curr, S_curr, _, _, _ = precompute_temporal_hmm_matrices(
                td_curr['R_t'], td_curr['W_t'],
                np.zeros((k_max+1, k_max+1))
            )
            S_curr_row = _get_row(S_curr, v_prev_idx)
            B_curr_col = _get_col(B_curr, v_curr_idx)
            edges_curr = _get_edge_list(td_curr['edge_map'])
            E_curr     = len(edges_curr)


            # Diagnostic: how many edges does v_prev have access to?
            n_incident = np.count_nonzero(S_curr_row)
            if n_incident <= 1:
                n_single_edge += 1
            else:
                n_multi_edge += 1

            # ── NULL ──────────────────────────────────────────
            # w_null[e] = S[v_prev, e]  (uniform over incident edges)
            # P_null(v_curr) = sum_e w_null[e] * B[e, v_curr]
            prob_null = float(S_curr_row @ B_curr_col)
            if prob_null < eps:
                valid = False; break

            # ── HMM ───────────────────────────────────────────
            # w_hmm[e] = [sum_{e'} alpha[e'] * T[k,l,c]] * S[v_prev, e]
            # This is the T-weighted edge prior — NOT normalized before emission
            # P_hmm(v_curr) = sum_e w_hmm[e] * B[e, v_curr]
            #
            # Key: normalization happens implicitly via the belief state update.
            # We do NOT normalize w_hmm to 1 before multiplying by B.
            # This preserves the relative preference T assigns to each edge.
            w_hmm = np.zeros(E_curr, dtype=np.float64)

            for j, e_curr in enumerate(edges_curr):
                if S_curr_row[j] < eps:
                    continue
                l      = min(len(e_curr), k_max)
                set_ec = set(e_curr)

                # T-weighted sum over previous belief state
                t_weight = 0.0
                for i, e_prev in enumerate(edges_prev):
                    if alpha[i] < eps:
                        continue
                    k_size = min(len(e_prev), k_max)
                    c      = min(len(set(e_prev) & set_ec), k_max)
                    t_weight += alpha[i] * T_learned[k_size, l, c]

                # Combine T-weight with structural S weight
                # Do NOT normalize here — preserve relative T preferences
                w_hmm[j] = t_weight * S_curr_row[j]

            w_sum = w_hmm.sum()
            if w_sum < eps:
                # T gives zero signal → fall back to null for this step
                prob_hmm  = prob_null
                alpha_new = S_curr_row * B_curr_col
            else:

                # Normalize w_hmm so it is a proper distribution over edges
                # AFTER computing the weighted sum — not before
                w_hmm_norm = w_hmm / w_sum
                alpha_new  = w_hmm_norm * B_curr_col
                prob_hmm   = alpha_new.sum()

            if prob_hmm < eps:
                valid = False; break

            traj_hmm_ll  += np.log(prob_hmm)
            traj_null_ll += np.log(prob_null)

            # Update belief state for next step
            alpha      = alpha_new / max(prob_hmm, eps)
            edges_prev = edges_curr




        if not valid:
            continue

        n_steps = L - 1
        traj_hmm_mles.append(traj_hmm_ll  / n_steps)
        traj_null_mles.append(traj_null_ll / n_steps)
        total_hmm_ll      += traj_hmm_ll
        total_null_ll     += traj_null_ll
        total_transitions += n_steps

    # ── Summary ───────────────────────────────────────────────
    avg_hmm  = total_hmm_ll  / max(total_transitions, 1)
    avg_null = total_null_ll / max(total_transitions, 1)
    delta    = avg_hmm - avg_null

    traj_hmm_mles  = np.array(traj_hmm_mles)
    traj_null_mles = np.array(traj_null_mles)
    traj_deltas    = traj_hmm_mles - traj_null_mles

    print(f"\n{'='*55}")
    print(f"  MLE COMPARISON RESULTS")
    print(f"{'='*55}")
    print(f"  Total Transitions        : {total_transitions}")
    print(f"  Skipped trajectories     : {n_skipped}")
    print(f"  Steps w/ 1  edge (no T) : {n_single_edge} "
          f"({100*n_single_edge/max(n_single_edge+n_multi_edge,1):.1f}%)")
    print(f"  Steps w/ >1 edge (T ok) : {n_multi_edge} "
          f"({100*n_multi_edge/max(n_single_edge+n_multi_edge,1):.1f}%)")
    print(f"  Null  (per step)         : {avg_null:.6f}")
    print(f"  HMM   (per step)         : {avg_hmm:.6f}")
    print(f"  Delta (HMM - Null)       : {delta:+.6f}")
    print(f"  Positive Delta           : "
          f"{(traj_deltas>0).sum()}/{len(traj_deltas)} "
          f"({100*(traj_deltas>0).mean():.1f}%)")

    if len(traj_deltas) >= 10:
        from scipy.stats import wilcoxon
        stat, p = wilcoxon(traj_deltas)
        print(f"  Wilcoxon p-value         : {p:.4e}")
        if p < 0.05 and traj_deltas.mean() > 0:
            print("\n  CONCLUSION: T[k,l,c] generalizes to held-out trajectories.")
            print("  Group transition law is empirically beneficial.")
        else:
            print("\n  CONCLUSION: No significant group transition advantage.")

    run_statistical_validation(
        list(traj_hmm_mles), list(traj_null_mles)
    )

    return avg_hmm, avg_null




def evaluate_co_authorship_trajectories(
    trajectories_list,
    temporal_data,
    T_learned,
    node_map,
    k_max = 20,
    eps   = 1e-300,
):
    total_hmm_ll      = 0.0
    total_null_ll     = 0.0
    total_transitions = 0
    traj_hmm_mles     = []
    traj_null_mles    = []
    n_single_edge     = 0
    n_multi_edge      = 0
    n_skipped         = 0

    # ── CRITICAL OPTIMIZATION: precompute once for static hypergraph ──
    # In DBLP / coauthorship, temporal_data always has key 0
    # B, S, edges are IDENTICAL at every step → compute once
    td_static  = temporal_data.get(0)
    is_static  = (len(temporal_data) == 1 and td_static is not None)

    if is_static:
        B_static, S_static, _, _, _ = precompute_temporal_hmm_matrices(
            td_static['R_t'], td_static['W_t'],
            np.zeros((k_max+1, k_max+1))
        )
        all_edges   = _get_edge_list(td_static['edge_map'])
        E_total     = len(all_edges)
        edge_sets   = [set(e) for e in all_edges]
        edge_sizes  = np.array([len(e) for e in all_edges], dtype=np.int32)

        # Per-node: indices of incident edges and their S weights
        # (S[v, e] > 0 iff v ∈ e, so incident_idx = papers containing v)
        node_to_incident = defaultdict(list)
        for e_idx, e in enumerate(all_edges):
            for node in e:
                node_idx = node_map.get(node, -1)
                if node_idx >= 0:
                    node_to_incident[node_idx].append(e_idx)

        # Precompute edge_sizes clipped to k_max
        edge_sizes_clipped = np.clip(edge_sizes, 0, k_max)

        print(f"Static hypergraph precomputed: "
              f"{E_total} edges, {len(node_to_incident)} nodes")

    for traj_data in tqdm(trajectories_list, desc="Evaluating"):
        traj   = traj_data['traj']
        times  = traj_data['times']
        L      = len(traj)
        if L < 3:
            continue

        traj_hmm_ll  = 0.0
        traj_null_ll = 0.0
        valid        = True

        # ── Step 0→1 ──────────────────────────────────────────
        v_0_idx = node_map.get(traj[0], -1)
        v_1_idx = node_map.get(traj[1], -1)

        if is_static:
            td_1  = td_static
            B1    = B_static
            S1    = S_static
        else:
            t_1   = times[1]
            td_1  = temporal_data.get(t_1)

        if td_1 is None or v_0_idx < 0 or v_1_idx < 0:
            n_skipped += 1
            continue

        if not is_static:
            B1, S1, _, _, _ = precompute_temporal_hmm_matrices(
                td_1['R_t'], td_1['W_t'],
                np.zeros((k_max+1, k_max+1))
            )

        S1_row = _get_row(S1, v_0_idx)
        B1_col = _get_col(B1, v_1_idx)

        alpha      = S1_row * B1_col
        prob_step1 = alpha.sum()
        if prob_step1 < eps:
            n_skipped += 1
            continue

        traj_hmm_ll  += np.log(prob_step1)
        traj_null_ll += np.log(prob_step1)
        alpha        /= prob_step1

        if is_static:
            edges_prev = all_edges
        else:
            edges_prev = _get_edge_list(td_1['edge_map'])

        # ── Steps 2…L ─────────────────────────────────────────
        for step in range(2, L):
            v_prev     = traj[step-1]
            v_curr     = traj[step]
            v_prev_idx = node_map.get(v_prev, -1)
            v_curr_idx = node_map.get(v_curr, -1)

            if v_prev_idx < 0 or v_curr_idx < 0:
                valid = False; break

            if is_static:
                # ── FAST PATH: reuse precomputed B, S, edges ──
                # Only look at incident edges of v_prev
                # (S[v_prev, e] == 0 for all other edges)
                incident_curr = node_to_incident.get(v_prev_idx, [])
                n_incident    = len(incident_curr)

                if n_incident == 0:
                    valid = False; break

                if n_incident <= 1:
                    n_single_edge += 1
                else:
                    n_multi_edge  += 1

                # S weights for incident edges only
                S_row_inc = _get_row(S_static, v_prev_idx)
                B_col_inc = _get_col(B_static, v_curr_idx)

                # ── NULL (fast) ────────────────────────────────
                prob_null = float(S_row_inc @ B_col_inc)
                if prob_null < eps:
                    valid = False; break

                # ── HMM (fast) ─────────────────────────────────
                # Key optimization:
                # alpha is sparse — only incident edges of v_prev (prev step)
                # have non-zero alpha entries.
                # incident_curr (current) is also small (~5 edges).
                # Double loop is now tiny: ~5 × ~5 instead of E × E

                incident_prev = node_to_incident.get(v_prev_idx, [])
                # Note: alpha is defined over all_edges but nonzero only
                # on edges that were incident to v_prev at previous step.
                # We track this explicitly:

                w_hmm_inc = np.zeros(n_incident, dtype=np.float64)

                for jj, j in enumerate(incident_curr):
                    s_weight = S_row_inc[j]
                    if s_weight < eps:
                        continue
                    l_j   = edge_sizes_clipped[j]
                    set_j = edge_sets[j]

                    t_weight = 0.0
                    # Only iterate over edges with non-zero alpha
                    for i in range(E_total):
                        if alpha[i] < eps:
                            continue
                        k_i = edge_sizes_clipped[i]
                        c   = min(len(edge_sets[i] & set_j), k_max)
                        t_weight += alpha[i] * T_learned[k_i, l_j, c]

                    w_hmm_inc[jj] = t_weight * s_weight

                w_sum = w_hmm_inc.sum()

                if w_sum < eps:
                    prob_hmm  = prob_null
                    alpha_new = S_row_inc * B_col_inc
                else:
                    w_norm    = np.zeros(E_total, dtype=np.float64)
                    for jj, j in enumerate(incident_curr):
                        w_norm[j] = w_hmm_inc[jj] / w_sum
                    alpha_new = w_norm * B_col_inc
                    prob_hmm  = alpha_new.sum()

            else:
                # ── SLOW PATH: temporal hypergraph ────────────
                t_curr  = times[step]
                td_curr = temporal_data.get(t_curr)
                if td_curr is None:
                    valid = False; break

                B_curr, S_curr, _, _, _ = precompute_temporal_hmm_matrices(
                    td_curr['R_t'], td_curr['W_t'],
                    np.zeros((k_max+1, k_max+1))
                )
                S_curr_row = _get_row(S_curr, v_prev_idx)
                B_curr_col = _get_col(B_curr, v_curr_idx)
                edges_curr = _get_edge_list(td_curr['edge_map'])
                E_curr     = len(edges_curr)

                n_incident = np.count_nonzero(S_curr_row)
                if n_incident <= 1:
                    n_single_edge += 1
                else:
                    n_multi_edge  += 1

                prob_null = float(S_curr_row @ B_curr_col)
                if prob_null < eps:
                    valid = False; break

                w_hmm = np.zeros(E_curr, dtype=np.float64)
                for j, e_curr in enumerate(edges_curr):
                    if S_curr_row[j] < eps:
                        continue
                    l      = min(len(e_curr), k_max)
                    set_ec = set(e_curr)
                    t_weight = 0.0
                    for i, e_prev in enumerate(edges_prev):
                        if alpha[i] < eps:
                            continue
                        k_size = min(len(e_prev), k_max)
                        c      = min(len(set(e_prev) & set_ec), k_max)
                        t_weight += alpha[i] * T_learned[k_size, l, c]
                    w_hmm[j] = t_weight * S_curr_row[j]

                w_sum = w_hmm.sum()
                if w_sum < eps:
                    prob_hmm  = prob_null
                    alpha_new = S_curr_row * B_curr_col
                else:
                    w_hmm_norm = w_hmm / w_sum
                    alpha_new  = w_hmm_norm * B_curr_col
                    prob_hmm   = alpha_new.sum()

                edges_prev = edges_curr

            if prob_hmm < eps:
                valid = False; break

            traj_hmm_ll  += np.log(prob_hmm)
            traj_null_ll += np.log(prob_null)

            alpha = alpha_new / max(prob_hmm, eps)

        if not valid:
            continue

        n_steps = L - 1
        traj_hmm_mles.append(traj_hmm_ll  / n_steps)
        traj_null_mles.append(traj_null_ll / n_steps)
        total_hmm_ll      += traj_hmm_ll
        total_null_ll     += traj_null_ll
        total_transitions += n_steps

    # ── Summary ───────────────────────────────────────────────
    avg_hmm  = total_hmm_ll  / max(total_transitions, 1)
    avg_null = total_null_ll / max(total_transitions, 1)
    delta    = avg_hmm - avg_null

    traj_hmm_mles = np.array(traj_hmm_mles)
    traj_null_mles = np.array(traj_null_mles)
    traj_deltas   = traj_hmm_mles - traj_null_mles

    print(f"\n{'='*55}")
    print(f"  MLE COMPARISON RESULTS")
    print(f"{'='*55}")
    print(f"  Total Transitions        : {total_transitions}")
    print(f"  Skipped trajectories     : {n_skipped}")
    print(f"  Steps w/ 1  edge (no T) : {n_single_edge} "
          f"({100*n_single_edge/max(n_single_edge+n_multi_edge,1):.1f}%)")
    print(f"  Steps w/ >1 edge (T ok) : {n_multi_edge} "
          f"({100*n_multi_edge/max(n_single_edge+n_multi_edge,1):.1f}%)")
    print(f"  Null  (per step)         : {avg_null:.6f}")
    print(f"  HMM   (per step)         : {avg_hmm:.6f}")
    print(f"  Delta (HMM - Null)       : {delta:+.6f}")
    print(f"  Positive Delta           : "
          f"{(traj_deltas>0).sum()}/{len(traj_deltas)} "
          f"({100*(traj_deltas>0).mean():.1f}%)")

    if len(traj_deltas) >= 10:
        from scipy.stats import wilcoxon
        stat, p = wilcoxon(traj_deltas)
        print(f"  Wilcoxon p-value         : {p:.4e}")
        if p < 0.05 and traj_deltas.mean() > 0:
            print("\n  CONCLUSION: T[k,l,c] generalizes.")
        else:
            print("\n  CONCLUSION: No significant group advantage.")

    run_statistical_validation(list(traj_hmm_mles), list(traj_null_mles))

    return avg_hmm, avg_null












##### CO AUTHORSHIP ###### 

def run_coauthorship_hmm_test_causal(
    path_nverts, path_simplices, path_times,
    min_size    = 2,
    min_papers  = 5,
    n_walkers   = 500,
    max_steps   = 50,
    train_ratio = 0.7,
    k_max       = 20,
    seed        = 42,
):
    rng = np.random.default_rng(seed)

    # ── 1. Load ────────────────────────────────────────────────
    print("Loading data...")
    nverts    = np.loadtxt(path_nverts,    dtype=int)
    simplices = np.loadtxt(path_simplices, dtype=int)
    times_raw = np.loadtxt(path_times,     dtype=int)

    posts, pointer = [], 0
    for i in range(len(nverts)):
        size    = nverts[i]
        t       = int(times_raw[i])
        authors = frozenset(int(x) for x in simplices[pointer:pointer+size])
        pointer += size
        if len(authors) >= min_size:
            posts.append((t, authors))
    posts.sort(key=lambda x: x[0])
    print(f"Valid papers : {len(posts)}")

    # ── 2. Build by_author ONCE ────────────────────────────────
    # by_author[v] = sorted list of (year, post_index)
    # covering ALL papers of v across the full dataset.
    # Causal filtering (t_pub <= t_step) is done at query time.
    by_author = defaultdict(list)
    for idx, (t, authors) in enumerate(posts):
        for author in authors:
            by_author[author].append((t, idx))
    for author in by_author:
        by_author[author].sort(key=lambda x: x[0])

    print(f"Unique authors: {len(by_author)}")

    # ── 3. Extract trajectories ────────────────────────────────
    all_trajs = extract_coauthorship_trajectories_causal(
        posts      = posts,
        by_author  = by_author,
        min_papers = min_papers,
        n_walkers  = n_walkers,
        max_steps  = max_steps,
        seed       = seed,
    )
    if not all_trajs:
        print("No trajectories extracted.")
        return None

    # ── 4. Train / test split ──────────────────────────────────
    idx_perm    = rng.permutation(len(all_trajs))
    split       = int(train_ratio * len(all_trajs))
    train_trajs = [all_trajs[i] for i in idx_perm[:split]]
    test_trajs  = [all_trajs[i] for i in idx_perm[split:]]
    print(f"Train: {len(train_trajs)}  Test: {len(test_trajs)}")

    # ── 5. Learn T[k,l,c] ─────────────────────────────────────
    T_learned, counts = learn_T_from_trajectories(train_trajs, k_max=k_max)

    # ── 6. Evaluate ────────────────────────────────────────────
    avg_hmm, avg_null = evaluate_coauthorship_causal_fast(
        test_trajectories  = test_trajs,
        train_trajectories = train_trajs,
        posts              = posts,
        by_author          = by_author,
        T_learned          = T_learned,
        k_max              = k_max,
    )

    delta = avg_hmm - avg_null
    print(f"\n{'='*50}")
    print(f"  FINAL RESULT")
    print(f"{'='*50}")
    print(f"  Null  : {avg_null:.6f}")
    print(f"  HMM   : {avg_hmm:.6f}")
    print(f"  Delta : {delta:+.6f}")
    print(f"  HG justified? : {'YES ✓' if delta > 0 else 'NO ✗'}")

    return {
        'avg_hmm'  : avg_hmm,
        'avg_null' : avg_null,
        'delta'    : delta,
        'T_learned': T_learned,
        'counts'   : counts,
    }


# ─────────────────────────────────────────────────────────────────────────────

def extract_coauthorship_trajectories_causal(
    posts,
    by_author,
    min_papers = 5,
    n_walkers  = 500,
    max_steps  = 50,
    seed       = 42,
):
    """
    Chronological random walk. Uses by_author built from full posts.
    Each hop follows the walker's NEXT paper strictly after current time.
    Times stored are real publication years → used for causal filtering.
    """
    rng = np.random.default_rng(seed)

    active_authors = [a for a, papers in by_author.items()
                      if len(papers) >= min_papers]
    print(f"Active authors (>={min_papers} papers): {len(active_authors)}")

    trajectories = []

    for _ in range(n_walkers):
        start_author = int(rng.choice(active_authors))
        events       = by_author[start_author]  # sorted by year

        # Pick a random starting event (not the last one)
        if len(events) < 2:
            continue
        start_evt       = int(rng.integers(len(events) - 1))
        t_start, p_idx  = events[start_evt]
        _, paper_authors = posts[p_idx]

        coauthors = list(paper_authors - {start_author})
        if not coauthors:
            continue

        current_node = int(rng.choice(coauthors))
        current_time = t_start

        traj   = [start_author, current_node]
        groups = [paper_authors]   # group that produced hop 0→1
        times  = [t_start, t_start]  # real years

        for _ in range(max_steps - 2):
            node_events = by_author.get(current_node, [])

            # Binary search: first event STRICTLY after current_time
            lo, hi = 0, len(node_events)
            while lo < hi:
                mid = (lo + hi) // 2
                if node_events[mid][0] <= current_time:
                    lo = mid + 1
                else:
                    hi = mid

            if lo >= len(node_events):
                break   # no future papers

            t_next, next_p_idx    = node_events[lo]
            _, next_paper_authors = posts[next_p_idx]
            coauthors             = list(next_paper_authors - {current_node})
            if not coauthors:
                break

            next_node = int(rng.choice(coauthors))
            traj.append(next_node)
            groups.append(next_paper_authors)
            times.append(t_next)    # real publication year

            current_node = next_node
            current_time = t_next

        if len(traj) >= 5:
            trajectories.append({
                'traj'  : traj,
                'groups': groups,
                'times' : times,
            })

    print(f"Trajectories: {len(trajectories)}")
    if trajectories:
        lengths = [len(t['traj']) for t in trajectories]
        print(f"Mean length : {np.mean(lengths):.1f}")

        # Overlap diagnostic
        c_dist = defaultdict(int)
        for td in trajectories[:200]:
            for s in range(len(td['groups']) - 1):
                c = len(td['groups'][s] & td['groups'][s+1])
                c_dist[c] += 1
        total = sum(c_dist.values())
        print("Overlap distribution c (consecutive groups):")
        for c in sorted(c_dist):
            label = 'trivial' if c == 1 else 'SIGNAL' if c > 1 else 'impossible'
            print(f"  c={c}: {c_dist[c]/total:.3f}  [{label}]")

    return trajectories


# ─────────────────────────────────────────────────────────────────────────────
def evaluate_coauthorship_causal_fast(
    test_trajectories,
    train_trajectories,
    posts,
    by_author,
    T_learned,
    k_max = 20,
    eps   = 1e-300,
):
    # ── Build null from training ───────────────────────────────
    print("Building causal null from training trajectories...")
    coauth_counts = defaultdict(lambda: defaultdict(float))
    for traj_data in train_trajectories:
        traj  = traj_data['traj']
        times = traj_data['times']
        for step in range(len(traj) - 1):
            v      = traj[step]
            t_step = times[step]
            for t_pub, post_idx in by_author.get(v, []):
                if t_pub > t_step:
                    break
                _, paper_authors = posts[post_idx]
                for w in paper_authors:
                    if w != v:
                        coauth_counts[v][w] += 1.0

    P_null = {}
    for v, counts in coauth_counts.items():
        total = sum(counts.values())
        if total > 0:
            P_null[v] = {w: c/total for w, c in counts.items()}

    # ── Evaluate ───────────────────────────────────────────────
    traj_hmm_lls  = []
    traj_null_lls = []
    n_skipped = 0
    n_single  = 0
    n_multi   = 0

    for traj_data in tqdm(test_trajectories, desc="Evaluating"):
        traj   = traj_data['traj']
        times  = traj_data['times']
        L      = len(traj)
        if L < 3:
            continue

        traj_hmm_ll  = 0.0
        traj_null_ll = 0.0
        valid        = True

        # ── Step 0→1 ──────────────────────────────────────────
        v_0, v_1, t_1 = traj[0], traj[1], times[1]

        papers_v0 = [(t, i) for t, i in by_author.get(v_0, [])
                     if t <= t_1]
        if not papers_v0:
            n_skipped += 1; continue

        s_w       = 1.0 / len(papers_v0)
        prob_init = 0.0
        alpha_sparse = {}

        for t_pub, post_idx in papers_v0:
            _, paper = posts[post_idx]
            if v_1 in paper:
                w = s_w / len(paper)
                prob_init += w
                if w > eps:
                    alpha_sparse[post_idx] = w

        if prob_init < eps:
            n_skipped += 1; continue

        traj_hmm_ll  += np.log(prob_init)
        traj_null_ll += np.log(prob_init)
        alpha_sparse  = {k: v/prob_init for k, v in alpha_sparse.items()}

        # ── Steps 2…L ─────────────────────────────────────────
        for step in range(2, L):
            v_prev = traj[step-1]
            v_curr = traj[step]
            t_curr = times[step]

            papers_vprev = [(t, i) for t, i in by_author.get(v_prev, [])
                            if t <= t_curr]
            if not papers_vprev:
                valid = False; break

            n_inc = len(papers_vprev)
            if n_inc <= 1: n_single += 1
            else:          n_multi  += 1

            s_w = 1.0 / n_inc

            # ── SINGLE PASS over ALL papers of v_prev ─────────
            # Accumulate:
            #   prob_null = Σ_{e ∋ v_curr} S × B
            #   numerator = Σ_{e ∋ v_curr} T_weight_e × B   (for prob_hmm)
            #   Z_full    = Σ_{e: ALL} T_weight_e           (normalization)
            #
            # prob_hmm = numerator / Z_full   ← CORRECT normalization
            # prob_null = Σ S × B             ← always proper (sums to 1)

            prob_null = 0.0
            numerator = 0.0   # HMM numerator: only papers with v_curr
            Z_full    = 0.0   # HMM denominator: ALL papers of v_prev
            w_hmm_for_alpha = {}   # {post_idx: unnorm weight} for alpha update

            for t_pub, post_idx_curr in papers_vprev:
                _, paper_curr = posts[post_idx_curr]
                l_curr   = min(len(paper_curr), k_max)
                set_curr = set(paper_curr)

                # T weight for this paper (needed for ALL papers for Z_full)
                t_weight = 0.0
                for post_idx_prev, a_prev in alpha_sparse.items():
                    _, paper_prev = posts[post_idx_prev]
                    k_prev = min(len(paper_prev), k_max)
                    c      = min(len(set(paper_prev) & set_curr), k_max)
                    t_weight += a_prev * T_learned[k_prev, l_curr, c]

                # Accumulate Z_full over ALL papers
                Z_full += t_weight

                # Only papers containing v_curr contribute to null and numerator
                if v_curr in paper_curr:
                    b_curr     = 1.0 / len(paper_curr)
                    prob_null += s_w * b_curr
                    numerator += t_weight * b_curr
                    if t_weight * b_curr > eps:
                        w_hmm_for_alpha[post_idx_curr] = t_weight * b_curr

            # Null fallback
            if prob_null < eps:
                prob_null = P_null.get(v_prev, {}).get(v_curr, eps)
            if prob_null < eps:
                valid = False; break

            # HMM probability — properly normalized
            if Z_full < eps:
                # T gives no signal → fall back to null
                prob_hmm = prob_null
                alpha_sparse = {}
                for t_pub, post_idx_curr in papers_vprev:
                    _, paper_curr = posts[post_idx_curr]
                    if v_curr in paper_curr:
                        w = s_w / len(paper_curr)
                        if w > eps:
                            alpha_sparse[post_idx_curr] = w
                norm = sum(alpha_sparse.values())
                if norm > eps:
                    alpha_sparse = {k: v/norm for k, v in alpha_sparse.items()}
            else:
                # prob_hmm = Σ_{e ∋ v_curr} [T_e / Z_full] × B_e
                prob_hmm = numerator / Z_full

                if prob_hmm < eps:
                    valid = False; break

                # Alpha update: weight ∝ T_weight × B, normalized
                alpha_sparse = {k: v/numerator
                                for k, v in w_hmm_for_alpha.items()
                                if numerator > eps}

            traj_hmm_ll  += np.log(max(prob_hmm,  eps))
            traj_null_ll += np.log(max(prob_null, eps))

        if not valid:
            continue

        n_steps = L - 1
        traj_hmm_lls.append(traj_hmm_ll  / n_steps)
        traj_null_lls.append(traj_null_ll / n_steps)

    # ── Summary ───────────────────────────────────────────────
    traj_hmm_lls  = np.array(traj_hmm_lls)
    traj_null_lls = np.array(traj_null_lls)
    traj_deltas   = traj_hmm_lls - traj_null_lls

    avg_hmm  = traj_hmm_lls.mean()  if len(traj_hmm_lls)  else 0.0
    avg_null = traj_null_lls.mean() if len(traj_null_lls) else 0.0
    delta    = avg_hmm - avg_null

    print(f"\n{'='*55}")
    print(f"  MLE COMPARISON RESULTS (CAUSAL)")
    print(f"{'='*55}")
    print(f"  Valid trajectories       : {len(traj_hmm_lls)}")
    print(f"  Skipped                  : {n_skipped}")
    print(f"  Steps w/ 1  paper        : {n_single} "
          f"({100*n_single/max(n_single+n_multi,1):.1f}%)")
    print(f"  Steps w/ >1 paper        : {n_multi} "
          f"({100*n_multi/max(n_single+n_multi,1):.1f}%)")
    print(f"  Null  (per step)         : {avg_null:.6f}")
    print(f"  HMM   (per step)         : {avg_hmm:.6f}")
    print(f"  Delta (HMM - Null)       : {delta:+.6f}")
    print(f"  Positive Delta           : "
          f"{(traj_deltas>0).sum()}/{len(traj_deltas)} "
          f"({100*(traj_deltas>0).mean():.1f}%)")

    if len(traj_deltas) >= 10:
        from scipy.stats import wilcoxon
        stat, p = wilcoxon(traj_deltas)
        print(f"  Wilcoxon p-value         : {p:.4e}")
        if p < 0.05 and delta > 0:
            print("\n  CONCLUSION: HMM wins. Hypergraph justified.")
        else:
            print("\n  CONCLUSION: No significant advantage.")

    run_statistical_validation(list(traj_hmm_lls), list(traj_null_lls))
    return avg_hmm, avg_null














##### FINAL EASIEST SOCIOPATTERNS HMM #####



# ═══════════════════════════════════════════════════════════════
# STEP 1 — EXTRACT TRAJECTORIES
# ═══════════════════════════════════════════════════════════════

import pandas as pd
import numpy as np

def extract_trajectories_sp_annotated(contact_data, temporal_data, n_walkers=500, max_steps=50, seed=42):
    """
    Extracts strictly empirical time-respecting paths.
    PASSIVELY annotates the path with the ground-truth hyperedge by looking 
    up the maximal clique in `temporal_data` that hosted the interaction.
    """
    print("Extracting true empirical time-respecting paths with passive group annotation...")
    rng = np.random.default_rng(seed)
    
    # 1. Timeline built from RAW pairwise contacts
    df = contact_data.sort_values('t').reset_index(drop=True)
    all_nodes = list(set(df['i']).union(set(df['j'])))
    
    contact_timeline = defaultdict(list)
    for row in df.itertuples(index=False):
        t, i, j = row.t, row.i, row.j
        contact_timeline[i].append((t, j))
        contact_timeline[j].append((t, i))
        
    for node in contact_timeline:
        contact_timeline[node].sort(key=lambda x: x[0])
        
    trajectories = []
    
    for _ in range(n_walkers):
        start_node = rng.choice(all_nodes)
        
        if not contact_timeline[start_node]:
            continue
            
        curr_node = start_node
        curr_time = contact_timeline[curr_node][0][0] - 1 
        
        traj = [curr_node]
        times = [curr_time]
        groups = [None] # Will backfill after the first real interaction
        
        for _ in range(max_steps - 1):
            events = contact_timeline[curr_node]
            event_times = [e[0] for e in events]
            
            idx = bisect.bisect_right(event_times, curr_time)
            if idx >= len(events):
                break 
                
            next_time, next_node = events[idx]
            
            # ── 2. PASSIVE STRUCTURAL ANNOTATION ──
            # Look inside the temporal hypergraph we already built to see
            # which group facilitated this exact pairwise interaction.
            active_group = None
            
            if next_time in temporal_data:
                # edge_map keys are the canonical cliques (tuples of nodes)
                edge_map = temporal_data[next_time]['edge_map']
                hosting_cliques = []
                
                for c_tuple in edge_map.keys():
                    if curr_node in c_tuple and next_node in c_tuple:
                        hosting_cliques.append(c_tuple)
                
                if hosting_cliques:
                    # If multiple cliques host this pair, assume the largest context
                    hosting_cliques.sort(key=len, reverse=True)
                    active_group = frozenset(hosting_cliques[0])
            
            # Fallback: if the hypergraph builder filtered this clique out 
            # (e.g. it was size 2 and you required size > 2), we record the raw edge.
            if active_group is None:
                active_group = frozenset({curr_node, next_node})

            # Append the empirical step
            traj.append(next_node)
            times.append(next_time)
            groups.append(active_group)
            
            curr_node = next_node
            curr_time = next_time
            
        if len(traj) >= 5: 
            # Backfill the starting state with the first valid group
            if groups[0] is None and len(groups) > 1:
                groups[0] = groups[1]
                
            trajectories.append({
                'traj': traj,
                'times': times,
                'groups': groups
            })
            
    print(f"Extracted {len(trajectories)} annotated empirical trajectories.")
    return trajectories



def reformat_trajectories_for_eval(trajectories_list):
    """
    Converts list of {'traj', 'groups', 'times'} dicts
    into the {start_node: [path_data]} format expected
    by evaluate_temporal_emp_trajectories.
    """
    out = defaultdict(list)
    for traj_data in trajectories_list:
        start_node = traj_data['traj'][0]
        out[start_node].append({
            'traj'     : traj_data['traj'],
            'timestamp': traj_data['times'],
        })
    return dict(out)


# ═══════════════════════════════════════════════════════════════
# STEP 2 — BUILD TEMPORAL HYPERGRAPH
# ═══════════════════════════════════════════════════════════════

def build_temporal_hypergraph_sp(contact_data):
    """
    Builds temporal hypergraph from contact_data.
    Identical structure to build_temporal_hypergraph_instantaneous
    but takes already-loaded contact_data directly (no reload).

    Returns temporal_data, node_to_idx
    """
    import networkx as nx

    unique_nodes = sorted(set(contact_data['i']) | set(contact_data['j']))
    node_to_idx  = {n: i for i, n in enumerate(unique_nodes)}
    num_nodes    = len(unique_nodes)

    by_time = defaultdict(list)
    for t, i, j in zip(contact_data['t'], contact_data['i'], contact_data['j']):
        by_time[int(t)].append((int(i), int(j)))

    temporal_data = {}
    print(f"Building hypergraph for {len(by_time)} timestamps...")

    for t, edges in tqdm(sorted(by_time.items())):
        G = nx.Graph()
        G.add_edges_from(edges)
        raw_hyperedges = [c for c in nx.find_cliques(G) if len(c) >= 2]
        if not raw_hyperedges:
            continue

        canonical = [tuple(sorted(c)) for c in raw_hyperedges]
        E_t       = len(canonical)
        edge_map  = {e: i for i, e in enumerate(canonical)}

        row_R, col_R, data_R = [], [], []
        row_W, col_W, data_W = [], [], []

        for e_idx, e_nodes in enumerate(canonical):
            e_size = len(e_nodes)
            for v in e_nodes:
                v_idx = node_to_idx[v]
                row_R.append(e_idx); col_R.append(v_idx); data_R.append(1.0)
                row_W.append(v_idx); col_W.append(e_idx); data_W.append(float(e_size))

        temporal_data[t] = {
            'R_t'     : sp.csr_matrix((data_R, (row_R, col_R)),
                                       shape=(E_t, num_nodes)),
            'W_t'     : sp.csc_matrix((data_W, (row_W, col_W)),
                                       shape=(num_nodes, E_t)),
            'edge_map': edge_map,
        }

    print(f"Timestamps with hyperedges: {len(temporal_data)}")
    return temporal_data, node_to_idx


# ═══════════════════════════════════════════════════════════════
# STEP 3 — LEARN T[k, l]: SIZE-ONLY TRANSITION MATRIX
# ═══════════════════════════════════════════════════════════════
import numpy as np

def learn_T_klc_from_trajectories(train_trajectories, k_max=20):
    """
    Learns the 3D transition kernel T[k, l, c] directly from the 
    sequence of groups traversed by the walkers in the training set.
    
    k = size of the group at step t
    l = size of the group at step t+1
    c = overlap (number of shared nodes) between the two groups
    """
    print(f"Learning T[k,l,c] strictly from {len(train_trajectories)} training trajectories...")
    
    # Initialize the 3D Count Tensor
    counts = np.zeros((k_max + 1, k_max + 1, k_max + 1), dtype=np.float64)
    
    for traj_data in train_trajectories:
        groups = traj_data['groups']
        
        # Iterate through every step in the walker's path
        for t in range(len(groups) - 1):
            g_curr = groups[t]
            g_next = groups[t+1]
            
            # Skip if the walker wasn't in a group
            if g_curr is None or g_next is None:
                raise ValueError("No current group")
                
            # Extract dimensions directly from the sets/frozensets
            k = min(len(g_curr), k_max)
            l = min(len(g_next), k_max)
            
            # The critical overlap calculation!
            c = min(len(set(g_curr).intersection(set(g_next))), k_max)
            
            # Log the empirical transition of this specific walker
            counts[k, l, c] += 1.0

    # Row-Normalize: The probability mass exiting a group of size k must sum to 1
    T_learned = np.zeros_like(counts)
    for k in range(2, k_max + 1): # Valid groups start at size 2
        total_exits = counts[k, :, :].sum()
        if total_exits > 0:
            T_learned[k, :, :] = counts[k, :, :] / total_exits

    # ── Diagnostics: Show the Empirical Inertia of the Training Walkers ──
    print("\n--- Learned T[k,k,k] — Training Set Hyperedge Inertia ---")
    print(f"{'Group Size (k)':>15} | {'Prob of Staying (c=k)':>21} | {'Obs (Total Exits)'}")
    print("-" * 65)
    for k in range(2, min(k_max + 1, 10)):
        obs = counts[k, :, :].sum()
        if obs > 0:
            # The probability that the walker stayed in the exact same group
            p_stay = T_learned[k, k, k]
            print(f"{k:>15} | {p_stay:>21.4f} | {int(obs):>15}")

    return T_learned, counts

def evaluate_temporal_emp_trajectories_generalized(trajectories, temporal_data, Te, node_map, save_path=None):
    """
    Forward algorithm with general T[k,l,c] transition kernel.
    Optimized with Global Caching: Matrix inversions and inverted indexes 
    are precomputed ONCE per timestamp, eliminating redundant calculations.
    """
    total_hmm_ll      = 0.0
    total_clique_ll   = 0.0
    total_transitions = 0

    traj_clique_mles  = []
    traj_hmm_mles     = []
    step_gaps_hmm     = defaultdict(list)

    k_max = Te.shape[0] - 1

    # ════════════════════════════════════════════════════════════════
    # THE MASSIVE SPEEDUP: Precompute everything ONCE before walkers run
    # ════════════════════════════════════════════════════════════════
    print("Precomputing hypergraph matrices and indexes for all timestamps...")
    cache = {}
    for t, td in temporal_data.items():
        B, S, _, _, P_clique = precompute_temporal_hmm_matrices(td['R_t'], td['W_t'], Te)
        
        # Pre-sort edges
        edges = [e for e, _ in sorted(td['edge_map'].items(), key=lambda x: x[1])]
        sizes = np.array([min(len(e), k_max) for e in edges], dtype=np.int32)
        
        # Pre-build inverted index
        node_to_edge_idx = defaultdict(list)
        for i, e_tuple in enumerate(edges):
            for node in e_tuple:
                node_to_edge_idx[node].append(i)
                
        cache[t] = {
            'B': B,
            'S': S,
            'P_clique': P_clique,
            'edges': edges,
            'sizes': sizes,
            'node_to_edge_idx': node_to_edge_idx,
            'edge_map': td['edge_map']
        }

    print("Evaluating trajectories...")
    # ════════════════════════════════════════════════════════════════

    for start_node, path_list in trajectories.items():
        for path_data in path_list:
            times = path_data['timestamp']
            traj  = path_data['traj']
            L     = len(traj)

            traj_hmm_ll    = 0.0
            traj_clique_ll = 0.0
            temp_step_gaps = []

            # ── STEP 1: Initial draw ──
            v_0, v_1 = traj[0], traj[1]
            t_1      = times[1]

            c_1 = cache.get(t_1)
            if c_1 is None:
                continue

            v_0_idx = node_map[v_0]
            v_1_idx = node_map[v_1]

            prob_clique = c_1['P_clique'][v_0_idx, v_1_idx]
            S1_row      = c_1['S'][v_0_idx, :].toarray().flatten() if sp.issparse(c_1['S']) else c_1['S'][v_0_idx, :]
            B1_col      = c_1['B'][:, v_1_idx].toarray().flatten() if sp.issparse(c_1['B']) else c_1['B'][:, v_1_idx]

            alpha_unnorm = S1_row * B1_col
            prob_hmm     = alpha_unnorm.sum()

            if prob_hmm == 0.0 or prob_clique == 0.0:
                continue

            traj_clique_ll += np.log(prob_clique)
            traj_hmm_ll    += np.log(prob_hmm)
            temp_step_gaps.append(np.log(prob_hmm) - np.log(prob_clique))

            alpha_prev = alpha_unnorm / prob_hmm

            # Set up state for loop
            edges_prev       = c_1['edges']
            sizes_prev       = c_1['sizes']
            edge_map_prev    = c_1['edge_map']
            prev_node_to_idx = c_1['node_to_edge_idx']

            # ── STEP 2 to L: Fast T[k,l,c] loop ──
            for step in range(2, L):
                v_prev = traj[step-1]
                v_curr = traj[step]
                t_curr = times[step]

                c_curr = cache.get(t_curr)
                if c_curr is None:
                    break

                v_prev_idx = node_map[v_prev]
                v_curr_idx = node_map[v_curr]

                edges_curr = c_curr['edges']
                sizes_curr = c_curr['sizes']
                E_curr     = len(edges_curr)

                S_curr_row = c_curr['S'][v_prev_idx, :].toarray().flatten() if sp.issparse(c_curr['S']) else c_curr['S'][v_prev_idx, :]
                B_curr_col = c_curr['B'][:, v_curr_idx].toarray().flatten() if sp.issparse(c_curr['B']) else c_curr['B'][:, v_curr_idx]

                prob_clique = c_curr['P_clique'][v_prev_idx, v_curr_idx]

                state_prior = np.zeros(E_curr, dtype=np.float64)

                # Vectorize the baseline "Zero-Overlap" probability
                zero_overlap_sums = np.array([
                    np.dot(alpha_prev, Te[sizes_prev, l, 0])
                    for l in range(k_max + 1)
                ], dtype=np.float64)

                for j, e_curr_tuple in enumerate(edges_curr):
                    l_j = sizes_curr[j]
                    s_j = S_curr_row[j]
                    
                    # Term 1: Stay term
                    prev_idx = edge_map_prev.get(e_curr_tuple, None)
                    if prev_idx is not None and prev_idx < len(alpha_prev):
                        term1 = alpha_prev[prev_idx] * Te[l_j, l_j, l_j] * (1.0 - s_j)
                    else:
                        term1 = 0.0

                    # Skip heavy math if walker isn't connected
                    if s_j == 0.0:
                        state_prior[j] = term1
                        continue

                    # Find ONLY overlapping previous edges using the FAST cached index
                    overlap_counts = defaultdict(int)
                    for node in e_curr_tuple:
                        if node in prev_node_to_idx:
                            for i in prev_node_to_idx[node]:
                                overlap_counts[i] += 1

                    switch_sum = zero_overlap_sums[l_j]
                    for i, c_ij in overlap_counts.items():
                        k_i = sizes_prev[i]
                        c_clipped = min(c_ij, k_max)
                        switch_sum += alpha_prev[i] * (Te[k_i, l_j, c_clipped] - Te[k_i, l_j, 0])

                    term2 = s_j * switch_sum
                    state_prior[j] = term1 + term2

                alpha_unnorm = state_prior * B_curr_col
                prob_hmm     = alpha_unnorm.sum()

                if prob_hmm == 0.0 or prob_clique == 0.0:
                    break

                traj_clique_ll += np.log(prob_clique)
                traj_hmm_ll    += np.log(prob_hmm)
                temp_step_gaps.append(np.log(prob_hmm) - np.log(prob_clique))

                # Update belief state
                alpha_prev       = alpha_unnorm / prob_hmm
                edge_map_prev    = c_curr['edge_map']
                edges_prev       = edges_curr
                sizes_prev       = sizes_curr
                prev_node_to_idx = c_curr['node_to_edge_idx']

            # ── Record results ──
            if L > 1:
                per_step_hmm    = traj_hmm_ll    / (L-1)
                per_step_clique = traj_clique_ll / (L-1)
                traj_hmm_mles.append(per_step_hmm)
                traj_clique_mles.append(per_step_clique)
                total_hmm_ll      += traj_hmm_ll
                total_clique_ll   += traj_clique_ll
                total_transitions += (L-1)
                for t_idx, gap in enumerate(temp_step_gaps):
                    step_gaps_hmm[t_idx+1].append(gap)

    # ── Summary ──
    if total_transitions == 0:
        print("No transitions evaluated.")
        return 0.0, 0.0

    avg_hmm_mle    = total_hmm_ll    / total_transitions
    avg_clique_mle = total_clique_ll / total_transitions
    delta_hmm      = avg_hmm_mle - avg_clique_mle

    print(f"\n--- MLE COMPARISON RESULTS ---")
    print(f"Total Transitions Evaluated : {total_transitions}")
    print(f"Clique Baseline (per step)  : {avg_clique_mle:.6f}")
    print(f"T[k,l,c] HMM    (per step)  : {avg_hmm_mle:.6f}")
    print(f"Delta (HMM - Clique)        : {delta_hmm:+.6f}")

    if 'run_statistical_validation' in globals():
        run_statistical_validation(traj_hmm_mles, traj_clique_mles)

    if save_path and 'plot_mle_evolution' in globals():
        plot_mle_evolution(step_gaps_hmm, None, save_path)

    return avg_hmm_mle, avg_clique_mle


# ═══════════════════════════════════════════════════════════════
# STEP 4 — FULL PIPELINE
# ═══════════════════════════════════════════════════════════════

def run_hmm_pipeline(
    path_folder,
    dataset_name,
    delta_t     = None,
    n_walkers   = 10000,
    max_steps   = 100,
    train_ratio = 0.7,
    k_max       = 20,
    seed        = 42,
):
    """
    Full pipeline:
      1. Load contact data (with optional temporal aggregation)
      2. Extract trajectories
      3. Build temporal hypergraph
      4. Learn T[k,l] on training trajectories
      5. Evaluate with forward algorithm on test trajectories

    T[k,l] is the simplest possible kernel — only hyperedge SIZE.
    If this beats null: size-based memory exists.
    If not: the signal requires richer kernels or does not exist.
    """
    rng = np.random.default_rng(seed)

    # ── 1. Load ────────────────────────────────────────────────
    print(f"Loading data (delta_t={delta_t})...")
    contact_data = load_contacts_window(path_folder, dataset_name, delta_t)

    # ── 2. Build temporal hypergraph FIRST ─────────────────────
    print("\n=== STEP 1: Build Temporal Hypergraph ===")
    temporal_data, node_map = build_temporal_hypergraph_sp(contact_data)

    # ── 3. Extract trajectories (Passing temporal_data) ────────
    print("\n=== STEP 2: Extract Trajectories ===")
    all_trajs = extract_trajectories_sp_annotated(
        contact_data  = contact_data,
        temporal_data = temporal_data,  # <-- Passed in here!
        n_walkers     = n_walkers,
        max_steps     = max_steps,
        seed          = seed,
    )


    # ── 4. Train / test split ──────────────────────────────────
    idx         = rng.permutation(len(all_trajs))
    split       = int(train_ratio * len(all_trajs))
    train_trajs = [all_trajs[i] for i in idx[:split]]
    test_trajs  = [all_trajs[i] for i in idx[split:]]
    print(f"\nTrain: {len(train_trajs)}  Test: {len(test_trajs)}")

    # ── 5. Learn T[k,l,c] ────────────────────────────────────────
    print("\n=== STEP 3: Learn T[k,l,c] ===")
    T_learned, counts = learn_T_klc_from_trajectories(train_trajs, k_max=k_max)

    # ── 6. Evaluate ────────────────────────────────────────────
    print("\n=== STEP 4: Evaluate ===")
    test_formatted = reformat_trajectories_for_eval(train_trajs)

    avg_hmm, avg_clique = evaluate_temporal_emp_trajectories_generalized(
        trajectories  = test_formatted,
        temporal_data = temporal_data,
        Te            = T_learned,
        node_map      = node_map,
    )

    delta = avg_hmm - avg_clique
    print(f"\n{'='*50}")
    print(f"  Delta (HMM - Null) : {delta:+.6f}")
    print(f"  HG justified?      : {'YES ✓' if delta > 0 else 'NO ✗'}")

    return {
        'avg_hmm'      : avg_hmm,
        'avg_clique'   : avg_clique,
        'delta'        : delta,
        'Te'           : Te,
        'counts'       : counts,
        'temporal_data': temporal_data,
        'node_map'     : node_map,
        'train_trajs'  : train_trajs,
        'test_trajs'   : test_trajs,
    }



