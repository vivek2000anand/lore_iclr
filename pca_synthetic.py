# %%
# Imports
# import all necessary packages
from cblearn.datasets import LinearSubspace
import numpy as np
from cblearn.datasets import make_random_triplet_indices, noisy_triplet_response
from cblearn.datasets import triplet_response
from cblearn.metrics import query_accuracy
from cblearn.embedding import SOE, FORTE, CKL, TSTE
from lore.triplet_algorithm import train_lore
from lore.f import LogisticTripletLoss, VarianceRegularizedLogisticTripletLoss
from lore.g import SchattenPUnnormed
from utils.test_set import sample_test_set
from utils.psnr import compute_psnr, normalized_procrustes_distance
import torch
from time import time
import pandas as pd
import math
import sklearn
import os
import pickle
from pqdm.processes import pqdm
from scipy.spatial.distance import pdist, squareform
import argparse
import pickle

# %%
# NUM_PERCEPTS = [1000, 500, 100, 50]
# # NUM_PERCEPTS = [50]
# NUM_TRIPLETS = [50000, 10000, 5000, 1000, 500, 100]
# # NUM_TRIPLETS = [5000]
# TEST_SET_SIZE = 1000
# EMBEDDING_DIMS = [50, 20, 10, 5]
# # EMBEDDING_DIMS = [10]
# INTRINSIC_RANKS = [20, 10, 5, 2]
# # INTRINSIC_RANKS = [5]
# NOISE = 0.1
# p=0.5
# lamb=0.01
# MAX_ITERATIONS = 1000
# NUM_RUNS = 30
# NUM_WORKERS = 10


parser = argparse.ArgumentParser(description='Parameters to run the PCA on all Ordinal Embeddings')
parser.add_argument('--NUM_PERCEPTS', type=int, nargs="+", default=25,
                    help='Number of percepts')
parser.add_argument('--NUM_TRIPLETS', type=int, nargs="+", default=50000, help="Number of Train Triplets")
parser.add_argument('--EMBEDDING_DIMS', type=int, nargs="+", default=15, help="Embedding dimensions")
parser.add_argument("--INTRINSIC_RANKS", type=int, nargs="+", default=5, help="Intrinsic ranks")
parser.add_argument("--TEST_SET_SIZE", type=int, default=1000, help="Test set size")
parser.add_argument("--NOISE", type=float, default=0.1, help="Noise level")
parser.add_argument("--MAX_ITERATIONS", type=int, default=1000, help="Number of Total Iterations for Training LORE")
parser.add_argument("--NUM_WORKERS", type=int, default=5, help="Number of Workers for parallelizing")
parser.add_argument("--GAMMA", type=float, default=0.1, help="Gamma for Variance Regularizer threshold")
parser.add_argument("--ETA", type=float, default=0.1, help="Eta for Variance Regularizer weight")
parser.add_argument("--LAMBDA", type=float, default=0.01, help="Lambda for LORE")
parser.add_argument("--P", type=float, default=0.5, help="p for LORE")
parser.add_argument('--SAVE_FOLDER', type=str,
                    help='Save folder')
parser.add_argument('--NUM_RUNS', type=int, default=30, help='Number of runs for each param combination')
parser.add_argument('--JOBID', type=int, default=0,
                    help='Job ID')
parser.add_argument('--NUM_JOBS', type=int, default=1,
                    help='Number of jobs sbatch is splitting it into')
parser.add_argument('--FILE_NAME', type=str,
                    help='File name')
parser.add_argument('--CHECKPOINT_SIZE', type=int, default=100,
                    help='Checkpoint size')
args = parser.parse_args()

NUM_PERCEPTS = args.NUM_PERCEPTS
NUM_TRIPLETS = args.NUM_TRIPLETS
EMBEDDING_DIMS = args.EMBEDDING_DIMS
INTRINSIC_RANKS = args.INTRINSIC_RANKS
TEST_SET_SIZE = args.TEST_SET_SIZE
NOISE = args.NOISE
MAX_ITERATIONS = args.MAX_ITERATIONS
NUM_WORKERS = args.NUM_WORKERS
lamb = args.LAMBDA
p = args.P
SAVE_FOLDER = args.SAVE_FOLDER
NUM_RUNS = args.NUM_RUNS
JOBID = args.JOBID
NUM_JOBS = args.NUM_JOBS
FILE_NAME = args.FILE_NAME
CHECKPOINT_SIZE = args.CHECKPOINT_SIZE
GAMMA = args.GAMMA
ETA = args.ETA

# %%
def get_true_points(INTRINSIC_RANK, N, seed):
    manifold = LinearSubspace(subspace_dimension=INTRINSIC_RANK, space_dimension=max(20, INTRINSIC_RANK+1), random_state=seed)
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
        'psnr': psnr,
        'embedding': pickle.dumps(embedding.tolist())
    }
    return metrics

# %%
def get_metrics_all_ranks(embedding, true_points, test_set, true_test_response):
    # same thing as get_metrics but keep performing PCA with lower and lower dimensions
    embedding_size = embedding.shape[1]
    all_metrics = {}
    for rank in range(embedding_size, 0, -1):
        U, S, VT = np.linalg.svd(embedding, full_matrices=False)
        reduced_embedding = np.dot(U[:, :rank], np.diag(S[:rank]))
        all_metrics[rank] = get_metrics(reduced_embedding, true_points, test_set, true_test_response)
    # make metrics such that each field is a list
    metrics = {key: [] for key in all_metrics[1].keys()}
    for rank, rank_metrics in all_metrics.items():
        for key, value in rank_metrics.items():
            metrics[key].append(value)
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

def train_lore_algorithm(N, embedding_dim, noisy_train_response, lamb, seed):
    device = torch.device("cuda")
    torch.manual_seed(1)
    X = torch.randn(N, embedding_dim, device=device, requires_grad=True)
    # Initialize loss functions
    # f = VarianceRegularizedLogisticTripletLoss(triplets=torch.from_numpy(noisy_train_response).long().to(device), margin=1, gamma=GAMMA, eta=ETA)
    f = LogisticTripletLoss(triplets=torch.from_numpy(noisy_train_response).long().to(device), margin=1)
    g = SchattenPUnnormed(p)
    # Run PIRNN algorithm
    results=train_lore(X, lamb, f, g, mu="default", max_iterations=MAX_ITERATIONS, tol=1e-6, seed=seed, zero=1e-15, verbose=True)

    return results["X"]

# %%
def train_one_combination(INTRINSIC_RANK, EMBEDDING_DIM, N, NUM_TRAIN_TRIPLETS, seed):
    all_metrics = []
    # Get true points and distances
    true_points, true_distances = get_true_points(INTRINSIC_RANK, N, seed)
    # Get training triplets and responses
    train_triplets, noisy_train_response = get_train_triplets(N, true_distances, NUM_TRAIN_TRIPLETS, seed)
    # Get test set and true test response
    test_set, true_test_response = get_true_test_response(N, train_triplets, true_distances, seed=seed)
    X = np.random.randn(N, EMBEDDING_DIM)

    # Train SOE
    start_time = time()
    soe_embedding = train_soe(N, EMBEDDING_DIM, noisy_train_response.copy(), seed*20)
    soe_time = time() - start_time
    soe_metrics = get_metrics_all_ranks(soe_embedding, true_points, test_set, true_test_response)
    soe_metrics["time"] = soe_time
    soe_metrics['embedding_dim'] = EMBEDDING_DIM
    soe_metrics['method'] = 'SOE'
    soe_metrics['seed'] = seed
    soe_metrics["num_train_triplets"]= NUM_TRAIN_TRIPLETS
    soe_metrics['num_percepts'] = N
    soe_metrics['lambda'] = 0
    soe_metrics["intrinsic_rank"] = INTRINSIC_RANK
    soe_metrics["true_embedding"] = pickle.dumps(true_points.tolist())
    all_metrics.append(soe_metrics)

    # Train FORTE
    start_time = time()
    forte_embedding = train_forte(N, EMBEDDING_DIM, noisy_train_response.copy(), seed*20)
    forte_time = time() - start_time
    forte_metrics = get_metrics_all_ranks(forte_embedding, true_points, test_set, true_test_response)
    forte_metrics["time"] = forte_time
    forte_metrics['embedding_dim'] = EMBEDDING_DIM
    forte_metrics['method'] = 'FORTE'
    forte_metrics['seed'] = seed
    forte_metrics["num_train_triplets"]= NUM_TRAIN_TRIPLETS
    forte_metrics['num_percepts'] = N
    forte_metrics['lambda'] = 0
    forte_metrics["intrinsic_rank"] = INTRINSIC_RANK
    forte_metrics["true_embedding"] = pickle.dumps(true_points.tolist())
    all_metrics.append(forte_metrics)

    # Train TSTE
    start_time = time()
    tste_embedding = train_tste(N, EMBEDDING_DIM, noisy_train_response.copy(), seed*20)
    tste_time = time() - start_time
    tste_metrics = get_metrics_all_ranks(tste_embedding, true_points, test_set, true_test_response)
    tste_metrics["time"] = tste_time
    tste_metrics['embedding_dim'] = EMBEDDING_DIM
    tste_metrics['method'] = 'TSTE'
    tste_metrics['seed'] = seed
    tste_metrics["num_train_triplets"]= NUM_TRAIN_TRIPLETS
    tste_metrics['num_percepts'] = N
    tste_metrics['lambda'] = 0
    tste_metrics["intrinsic_rank"] = INTRINSIC_RANK
    tste_metrics["true_embedding"] = pickle.dumps(true_points.tolist())
    all_metrics.append(tste_metrics)

    # Train CKL
    start_time = time()
    ckl_embedding = train_ckl(N, EMBEDDING_DIM, noisy_train_response.copy(), seed*20)
    ckl_time = time() - start_time
    ckl_metrics = get_metrics_all_ranks(ckl_embedding, true_points, test_set, true_test_response)
    ckl_metrics["time"] = ckl_time
    ckl_metrics['embedding_dim'] = EMBEDDING_DIM
    ckl_metrics['method'] = 'CKL'
    ckl_metrics['seed'] = seed
    ckl_metrics["num_train_triplets"]= NUM_TRAIN_TRIPLETS
    ckl_metrics['num_percepts'] = N
    ckl_metrics['lambda'] = 0
    ckl_metrics["intrinsic_rank"] = INTRINSIC_RANK
    ckl_metrics["true_embedding"] = pickle.dumps(true_points.tolist())
    all_metrics.append(ckl_metrics)
        
    # Train LORE
    start_time = time()
    lore_embedding = train_lore_algorithm(N, EMBEDDING_DIM, noisy_train_response.copy(), lamb, seed*30)
    lore_time = time() - start_time
    lore_metrics = get_metrics_all_ranks(lore_embedding, true_points, test_set, true_test_response)
    lore_metrics["time"] = lore_time
    lore_metrics['embedding_dim'] = EMBEDDING_DIM
    lore_metrics['lambda'] = lamb
    lore_metrics['method'] = 'LORE'
    lore_metrics['seed'] = seed
    lore_metrics["num_train_triplets"]= NUM_TRAIN_TRIPLETS
    lore_metrics['num_percepts'] = N
    lore_metrics["intrinsic_rank"] = INTRINSIC_RANK
    lore_metrics["true_embedding"] = pickle.dumps(true_points.tolist())
    all_metrics.append(lore_metrics)
    return all_metrics

# %%
run_ids = list(range(1, NUM_RUNS + 1))
param_grid = {'N': NUM_PERCEPTS, 'NUM_TRAIN_TRIPLETS': NUM_TRIPLETS, 'EMBEDDING_DIM': EMBEDDING_DIMS, "INTRINSIC_RANK": INTRINSIC_RANKS, 'seed': run_ids}
def ensure_lists(param_grid):
    return {k: v if isinstance(v, (list, tuple, set)) else [v] for k, v in param_grid.items()}
param_grid = ensure_lists(param_grid)
# print(f"Param grid: {param_grid}")
param_combinations = list(sklearn.model_selection.ParameterGrid(param_grid))

param_combinations = param_combinations[JOBID::NUM_JOBS]
# print(param_combinations)
SAVE_FILE = f"{SAVE_FOLDER}/{FILE_NAME}-{JOBID}|{NUM_JOBS-1}.pkl"
EXPERIMENT_NAME = f"{FILE_NAME}-{JOBID}|{NUM_JOBS-1}"
# %%
# all_results = pqdm(param_combinations, train_one_combination, n_jobs=NUM_WORKERS, desc="Param Combos", unit='combo', argument_type='kwargs')

def log_results(all_metrics, save_name):
    # Create a DataFrame from the metrics
    df = pd.DataFrame(all_metrics)
    # Save the DataFrame to a CSV file
    # df.to_csv(save_name, index=False)
    df.to_pickle(save_name)

all_results = []

for batch_start in range(0, len(param_combinations), CHECKPOINT_SIZE):
    batch = param_combinations[batch_start:batch_start + CHECKPOINT_SIZE]
    batch_results = pqdm(batch, train_one_combination, n_jobs=NUM_WORKERS, desc="Param Combos", unit='combo', argument_type='kwargs', disable=True)
    all_results.extend(batch_results)
    log_results(all_results, SAVE_FILE)  # Save progress every checkpoint
    print(f"Batch {batch_start // CHECKPOINT_SIZE + 1}/{len(param_combinations) // CHECKPOINT_SIZE + 1} results saved")

# Rest of your code (function definitions, etc.) stays unchanged
# %%
# all_results

# %%
# print(f"All results: {all_results}")
all_results = [item for sublist in all_results for item in sublist]
log_results(all_results, SAVE_FILE)