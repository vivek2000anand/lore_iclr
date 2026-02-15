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
# --- MODIFIED: Replaced fixed NUM_TRIPLETS with Fractions ---
# Example fractions. Adjust these values as needed (e.g. 0.05 is 5% of all possible triplets)
NUM_TRAIN_FRACTIONS = [0.01, 0.05, 0.1, 0.2] 

TEST_SET_SIZE = 1000
EMBEDDING_DIMS = [15]
INTRINSIC_RANKS = [1, 2, 3, 4, 5, 7, 10]
NOISE = 0.1

P_VALUES = [0.1, 0.5, 1.0] 
LAMBDA_VALUES = [0.001, 0.003, 0.005, 0.007, 0.009, 0.01, 0.02, 0.03, 0.05, 0.1]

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

def train_lore_algorithm(N, embedding_dim, noisy_train_response, lamb, p, seed):
    device = torch.device("cuda")
    torch.manual_seed(1)
    X = torch.randn(N, embedding_dim, device=device, requires_grad=True)
    # Initialize loss functions
    f = LogisticTripletLoss(triplets=torch.from_numpy(noisy_train_response).long().to(device), margin=1)
    g = SchattenPUnnormed(p)
    # Run PIRNN algorithm
    results=train_lore(X, lamb, f, g, mu=0.1, max_iterations=MAX_ITERATIONS, tol=1e-6, seed=seed, zero=1e-15, verbose=False)

    return results["X"], results["objectives"]

# %%
# --- MODIFIED: Accepts 'fraction' instead of 'NUM_TRAIN_TRIPLETS' ---
def train_one_combination(N, fraction, EMBEDDING_DIM, INTRINSIC_RANK, lamb, p, seed):
    all_metrics = []
    
    # --- MODIFIED: Calculate absolute number of triplets based on fraction ---
    # Formula: Total Triplets = (N choose 3) * 3
    total_possible_triplets = math.comb(N, 3) * 3
    # Ensure at least 1 triplet if fraction is very small
    NUM_TRAIN_TRIPLETS = max(1, int(total_possible_triplets * fraction))

    # Get true points and distances
    true_points, true_distances = get_true_points(N, INTRINSIC_RANK, seed)
    
    # Get training triplets and responses using the calculated integer count
    train_triplets, noisy_train_response = get_train_triplets(N, true_distances, NUM_TRAIN_TRIPLETS, seed)
    
    # Get test set and true test response
    test_set, true_test_response = get_true_test_response(N, train_triplets, true_distances, seed=seed)
    X = np.random.randn(N, EMBEDDING_DIM)
    
    # Train LORE
    start_time = time.time()
    lore_embedding, lore_objectives = train_lore_algorithm(N, EMBEDDING_DIM, noisy_train_response.copy(), lamb, p, seed*30)
    lore_time = time.time() - start_time
    
    # print singular values
    lore_metrics = get_metrics(lore_embedding, true_points, test_set, true_test_response)
    lore_metrics['embedding_dim'] = EMBEDDING_DIM
    lore_metrics['intrinsic_rank'] = INTRINSIC_RANK
    lore_metrics['lambda'] = lamb
    lore_metrics['p'] = p
    lore_metrics['method'] = 'LORE'
    lore_metrics['seed'] = seed
    
    # --- MODIFIED: Log both fraction and calculated count ---
    lore_metrics["fraction"] = fraction
    lore_metrics["num_train_triplets"] = NUM_TRAIN_TRIPLETS
    
    lore_metrics['num_percepts'] = N
    lore_metrics['time'] = lore_time
    lore_metrics["objectives"] = lore_objectives
    all_metrics.append(lore_metrics)
    return all_metrics

# %%
run_ids = list(range(1, NUM_RUNS + 1))
# --- MODIFIED: Using 'fraction' in grid ---
param_grid = {
    'N': NUM_PERCEPTS, 
    'fraction': NUM_TRAIN_FRACTIONS, 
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
print(f"Save file path: {parent_dir}/results/different_p/different_p_bigger.pkl")
# Note: 'train_one_combination' will receive 'fraction' from kwargs automatically due to the grid change
all_results = pqdm(param_combinations, train_one_combination, n_jobs=NUM_WORKERS, desc="Param Combos", unit='combo', argument_type='kwargs')

# %%
# %%
def log_results(all_metrics, output_dir):
    # Create a DataFrame from the metrics
    df = pd.DataFrame(all_metrics)
    
    # Define base filename
    base_path = Path(parent_dir) / "results" / "different_p"
    os.makedirs(base_path, exist_ok=True)

    # Calculate memory usage to determine splits
    # deep=True ensures we count memory of object dtypes (like lists/strings)
    total_mem_bytes = df.memory_usage(deep=True).sum()
    
    # Target size: 90MB in bytes
    # We use a slight safety buffer (target 85MB calculation) to ensure the 
    # final pickle overhead doesn't push it over 90MB.
    max_bytes = 85 * 1024 * 1024 
    
    if total_mem_bytes > 0:
        num_splits = math.ceil(total_mem_bytes / max_bytes)
    else:
        num_splits = 1

    print(f"Total DataFrame memory: {total_mem_bytes / (1024*1024):.2f} MB")
    print(f"Splitting into {num_splits} files...")

    # Split the DataFrame
    chunks = np.array_split(df, num_splits)

    for i, chunk in enumerate(chunks):
        save_path = base_path / f"different_p_bigger_part{i+1}.pkl"
        chunk.to_pickle(save_path)
        
        # Verify file size
        file_size_mb = os.path.getsize(save_path) / (1024 * 1024)
        print(f"Saved part {i+1}/{num_splits} to {save_path} (Rows: {len(chunk)}, Size: {file_size_mb:.2f} MB)")

# %%
# Filter out any failed runs (None) if necessary
if all_results:
    print(f"Processing {len(all_results)} results...")
    # Flatten if it's a list of lists
    flat_results = [item for sublist in all_results if sublist is not None for item in sublist]
    log_results(flat_results, "")
else:
    print("No results to save.")

