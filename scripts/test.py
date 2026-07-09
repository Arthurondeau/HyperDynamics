import joblib

# Load the model or arrays
data = joblib.load('/home/rondeaua/PhD_AR/STAGE_1/HyperDynamics/experiments/HMM/Emp/Barcelona/44/1/K_3/hmm_res.pkl')

# If 'data' is the HMM model object itself, extract the transition matrix:

# If 'data' is a dictionary containing the arrays:
print(data['T'])