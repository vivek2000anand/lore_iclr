# %%
import sys
from pathlib import Path
# Get the parent directory of the current file
parent_dir = Path(__file__).resolve().parent.parent
# Add the parent directory to sys.path
sys.path.insert(0, str(parent_dir))
from cblearn.datasets import LinearSubspace
import numpy as np
from cblearn.datasets import make_random_triplet_indices, noisy_triplet_response
from cblearn.datasets import triplet_response
from cblearn.metrics import query_accuracy
from cblearn.embedding import SOE, FORTE, CKL, TSTE
from lore.triplet_algorithm import train_lore
from lore.f import LogisticTripletLoss
from lore.g import SchattenPUnnormed
from utils.test_set import sample_test_set
from utils.psnr import compute_psnr, normalized_procrustes_distance
import torch
import pandas as pd
import math
import time
import sklearn
import os
from pqdm.processes import pqdm
from scipy.spatial.distance import pdist, squareform
from pathlib import Path
from tqdm import tqdm

# %%
NUM_PERCEPTS = [100, 50, 25]
# NUM_PERCEPTS = [50]
NUM_TRIPLETS = [5000, 2500, 1000, 500, 250]
TEST_SET_SIZE = 1000
EMBEDDING_DIMS = [15]
# EMBEDDING_DIMS = [10]
INTRINSIC_RANKS = [1, 2, 3, 4, 5, 7, 10]
NOISE = 0.1

# --- MODIFIED: p and lamb are now lists for the parameter grid ---
P_VALUES = [0.5, 1.0] 
LAMBDA_VALUES = [0, 0.001, 0.01, 0.1, 0.5, 1.0]

MAX_ITERATIONS = 1000
NUM_RUNS = 30
NUM_WORKERS = 5

# %%
def get_true_points(N, INTRINSIC_RANK, seed):
    manifold = LinearSubspace(subspace_dimension=INTRINSIC_RANK, space_dimension=15, random_state=seed)
    true_points, _ = manifold.sample_points(N, random_state=seed*69)
    # Normalize points by frobenius norm
    true_points = true_points / np.linalg.norm(true_points, 'fro')
    # Get new true distances
    true_distances = squareform(pdist(true_points, metric='euclidean'))
    return true_points, true_distances

# %%
def get_train_triplets(N, true_distances, NUM_TRAIN_TRIPLETS, seed):
    train_triplets = make_random_triplet_indices(n_objects=N, size=NUM_TRAIN_TRIPLETS, repeat=True, random_state=seed)
    if NOISE <=0:
        noisy_train_response = triplet_response(train_triplets, true_distances, distance='precomputed')
    else:
        noisy_train_response = noisy_triplet_response(train_triplets, true_distances, distance='precomputed', noise='normal', noise_options={'scale': NOISE}, random_state=seed)
    return train_triplets, noisy_train_response

# %%
def get_true_test_response(N, train_triplets, true_distances, seed):
    test_set = sample_test_set(train_triplets, N, TEST_SET_SIZE, seed=seed)
    true_test_response = triplet_response(test_set, true_distances, distance='precomputed')
    return test_set, true_test_response

# %%
def get_metrics(embedding, true_points, test_set, true_test_response):
    rank = np.linalg.matrix_rank(embedding)
    predicted_test_response = triplet_response(test_set, embedding)
    # Query accuracy
    test_accuracy = query_accuracy(true_test_response, predicted_test_response)
    # Procrustes Distance
    procrustes_distance = normalized_procrustes_distance(true_points, embedding)
    # PSNR
    psnr= compute_psnr(true_points, embedding)
    metrics = {
        'rank': rank,
        'test_accuracy': test_accuracy,
        'procrustes_distance': procrustes_distance,
        'psnr': psnr
    }
    return metrics

# %%
def train_forte(N, embedding_dim, noisy_train_response, seed):
    forte_embedder = FORTE(n_components=embedding_dim,random_state=seed)
    forte_embedding = forte_embedder.fit_transform(noisy_train_response, n_objects=N)
    return forte_embedding

def train_tste(N, embedding_dim, noisy_train_response, seed):
    tste_embedder = TSTE(n_components=embedding_dim,backend='torch',random_state=seed)
    tste_embedding = tste_embedder.fit_transform(noisy_train_response, n_objects=N)
    return tste_embedding

def train_ckl(N, embedding_dim, noisy_train_response, seed):
    ckl_embedder = CKL(n_components=embedding_dim, mu=1,backend='torch', random_state=seed)
    ckl_embedding = ckl_embedder.fit_transform(noisy_train_response, n_objects=N)
    return ckl_embedding

def train_soe(N, embedding_dim, noisy_train_response, seed):
    device = torch.device("cuda")
    embedder = SOE(n_components=embedding_dim, backend='torch', n_init=1, restart_optim=1,  random_state=seed)
    embedding = embedder.fit_transform(noisy_train_response, n_objects=N)
    return embedding

# --- MODIFIED: Added p as an argument ---
def train_lore_algorithm(N, embedding_dim, noisy_train_response, lamb, p, seed):
    device = torch.device("cuda")
    torch.manual_seed(1)
    X = torch.randn(N, embedding_dim, device=device, requires_grad=True)
    # Initialize loss functions
    f = LogisticTripletLoss(triplets=torch.from_numpy(noisy_train_response).long().to(device), margin=1)
    # --- MODIFIED: Use the passed p parameter ---
    g = SchattenPUnnormed(p)
    # Run PIRNN algorithm
    results=train_lore(X, lamb, f, g, mu=0.1, max_iterations=MAX_ITERATIONS, tol=1e-6, seed=seed, zero=1e-15, verbose=False)

    return results["X"], results["objectives"]

# %%
# --- MODIFIED: Added lamb and p to arguments ---
def train_one_combination(N, NUM_TRAIN_TRIPLETS, EMBEDDING_DIM, INTRINSIC_RANK, lamb, p, seed):
    all_metrics = []
    # Get true points and distances
    true_points, true_distances = get_true_points(N, INTRINSIC_RANK, seed)
    # Get training triplets and responses
    train_triplets, noisy_train_response = get_train_triplets(N, true_distances, NUM_TRAIN_TRIPLETS, seed)
    # Get test set and true test response
    test_set, true_test_response = get_true_test_response(N, train_triplets, true_distances, seed=seed)
    X = np.random.randn(N, EMBEDDING_DIM)
    
    # Train LORE
    start_time = time.time()
    # --- MODIFIED: Passing lamb and p to the training function ---
    lore_embedding, lore_objectives = train_lore_algorithm(N, EMBEDDING_DIM, noisy_train_response.copy(), lamb, p, seed*30)
    lore_time = time.time() - start_time
    
    # print singular values
    lore_metrics = get_metrics(lore_embedding, true_points, test_set, true_test_response)
    lore_metrics['embedding_dim'] = EMBEDDING_DIM
    lore_metrics['intrinsic_rank'] = INTRINSIC_RANK
    lore_metrics['lambda'] = lamb
    # --- MODIFIED: Logging the p value ---
    lore_metrics['p'] = p
    lore_metrics['method'] = 'LORE'
    lore_metrics['seed'] = seed
    lore_metrics["num_train_triplets"]= NUM_TRAIN_TRIPLETS
    lore_metrics['num_percepts'] = N
    lore_metrics['time'] = lore_time
    lore_metrics["objectives"] = lore_objectives
    all_metrics.append(lore_metrics)
    return all_metrics

# %%
run_ids = list(range(1, NUM_RUNS + 1))
# --- MODIFIED: Added lamb and p to the param_grid ---
param_grid = {
    'N': NUM_PERCEPTS, 
    'NUM_TRAIN_TRIPLETS': NUM_TRIPLETS, 
    'EMBEDDING_DIM': EMBEDDING_DIMS, 
    "INTRINSIC_RANK": INTRINSIC_RANKS, 
    'lamb': LAMBDA_VALUES,
    'p': P_VALUES,
    'seed': run_ids
}
param_combinations = list(sklearn.model_selection.ParameterGrid(param_grid))
print(f"Total combinations: {len(param_combinations)}")
print(param_combinations[0]) # Print sample to verify

# %%
# for param_combination in param_combinations:
#     N = param_combination['N']
#     NUM_TRAIN_TRIPLETS = param_combination['NUM_TRAIN_TRIPLETS']
#     EMBEDDING_DIM = param_combination['EMBEDDING_DIM']
#     seed = param_combination['seed']
#     lamb = param_combination['lamb']
#     p = param_combination['p']
    
#     print(f"Running for N={N}, NUM_TRAIN_TRIPLETS={NUM_TRAIN_TRIPLETS}, EMBEDDING_DIM={EMBEDDING_DIM}, seed={seed}, p={p}, lamb={lamb}")
    
#     all_results = train_one_combination(N=N, NUM_TRAIN_TRIPLETS=NUM_TRAIN_TRIPLETS, EMBEDDING_DIM=EMBEDDING_DIM, INTRINSIC_RANK=3, lamb=lamb, p=p, seed=seed)
    
#     break

# %%
print(f"Save file path: {parent_dir}/results/different_p/different_p.pkl")
all_results = pqdm(param_combinations, train_one_combination, n_jobs=NUM_WORKERS, desc="Param Combos", unit='combo', argument_type='kwargs')

# %%
def log_results(all_metrics, output_dir):
    # Create a DataFrame from the metrics
    df = pd.DataFrame(all_metrics)
    
    # Define base filename
    base_path = Path(parent_dir) / "results" / "different_p"
    os.makedirs(base_path, exist_ok=True)
    
    # Split into two parts to stay under 100MB GitHub limit
    midpoint = len(df) // 2
    
    df.iloc[:midpoint].to_pickle(base_path / "different_p_part1.pkl")
    df.iloc[midpoint:].to_pickle(base_path / "different_p_part2.pkl")
    print(f"Saved results to {base_path} (split into two files)")

# %%
all_results

# %%
print(f"All results: {all_results}")
# Filter out any failed runs (None) if necessary
all_results = [item for sublist in all_results if sublist is not None for item in sublist]
log_results(all_results, "")

