import xgi
import numpy as np
import pandas as pd

def find_jaccard_ranges(n_list, d_ratios, p_range):
    results = []
    
    for n in n_list:
        # We use a ratio because Jaccard is determined by d/n
        for ratio in d_ratios:
            # FIX: Ensure d is an integer for the combinations function
            d = int(round(n * ratio))
            if d < 1: d = 1
            if d >= n: d = n - 1
            
            for p in p_range:
                try:
                    # order=d means edges of size d+1
                    H = xgi.fast_random_hypergraph(n=int(n), ps=[p], order=[int(d)])
                    print(f"Generated hypergraph with n={n}, d={d}, p={p}, num_edges={H.num_edges}")
                    if H.num_edges < 2:
                        continue
                        
                    I = xgi.incidence_matrix(H)
                    A = (I @ I.T).toarray()
                    degrees = A.diagonal()
                    
                    union = degrees[:, None] + degrees[None, :] - A
                    
                    with np.errstate(divide='ignore', invalid='ignore'):
                        j_matrix = np.divide(A, union)
                        j_matrix[union == 0] = 0
                    
                    mask = ~np.eye(int(n), dtype=bool)
                    avg_j = np.mean(j_matrix[mask])
                    std_j = np.std(j_matrix[mask])
                    results.append({
                        'n': n, 
                        'order_d': d, 
                        'ratio_dn': ratio,
                        'p': p, 
                        'jaccard': avg_j,
                        'jaccard_std': std_j,
                        'num_edges': H.num_edges
                    })
                except Exception as e:
                    print(f"Skipping n={n}, d={d}, p={p} due to error: {e}")
                    continue
            
    return pd.DataFrame(results)

# --- Updated Execution ---
n_vals = [50]
p_vals = np.logspace(-4, -1, 5) 
# Ratios that target Jaccard from 0 to 0.5
# J approx d / (2n - d) -> Ratio (d/n) approx 2J / (1 + J)
d_ratios = [0.05] 

df = find_jaccard_ranges(n_vals, d_ratios, p_vals)
print(df.head())