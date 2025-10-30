import numpy as np

# Load the array
arr = np.load("/Users/arthurrondeau/Documents/Academic/Workspace/PhD Research/Hyper-Dynamics/experiments/Transition_Matrix_Generation/hypergraph/email-eu/trial_000/matrix.npy")

print(arr.shape)  # should be (K+1, V, V)
print(arr.dtype)  # data type