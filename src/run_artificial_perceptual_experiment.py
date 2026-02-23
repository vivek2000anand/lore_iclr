# %%
"""Execution script for run_artificial_perceptual_experiment.py.

This script runs the modeling and saves the resulting metrics to CSV or PKL.
"""

import sys
from pathlib import Path
# Get the parent directory of the current file
parent_dir = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(parent_dir))
import numpy as np
from cblearn.datasets import make_random_triplet_indices, noisy_triplet_response
from cblearn.datasets import triplet_response
from cblearn.metrics import query_accuracy
from cblearn.embedding import SOE
from cblearn.embedding import FORTE
from cblearn.embedding import CKL
from lore.triplet_algorithm import train_lore
from lore.f import LogisticTripletLoss
from pqdm.processes import pqdm
from lore.g import SchattenPUnnormed
# Make the test set
from utils.test_set import sample_test_set
from utils.psnr import compute_psnr, normalized_procrustes_distance
import torch
import pandas as pd
from scipy.spatial.distance import pdist, squareform
from joblib import Parallel, delayed
import math
import glob
import pickle
import time
from utils.sentence_utils import encode_sentences, reduce_dimensionality
from cblearn.embedding import estimate_dimensionality_cv

import os
os.environ["TOKENIZERS_PARALLELISM"] = "false"

# %%
NUM_PERCEPTS = 50
lamb = 0.01
MAX_ITERATIONS = 1000
p = 0.5
NUM_TEST_SET = 3000
MAX_EMBEDDING_DIM = 15

# %%
# load the food data
import pickle
food_100_data = pickle.load(open(f"{parent_dir}/real_data/food_100_complete.pkl", "rb"))


# %%
# Write the names to a csv file
food_100_names = food_100_data["names"]
food_100_tastes = food_100_data["tastes"]
# Make df with both
food_100_df = pd.DataFrame({"name": food_100_names, "taste": food_100_tastes})
# Shuffle the rows
food_100_df = food_100_df.sample(frac=0.5).reset_index(drop=True)
# shuffle and save only the first 50 names
food_100_df.to_csv(f"{parent_dir}/real_data/food_100_sampled_50.csv", index=False, header=False)

# %%
# Get sentence embeddings
filename = glob.glob(f"{parent_dir}/real_data/food_100_sampled_50.csv")
embeddings, sentences = encode_sentences(filename[0])

# %%
# Main Experiment Hyperparameters
INTRINSIC_RANKS = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
NUM_RUNS = 30
NUM_PERCEPTS=50
NOISE=0.1
NUM_QUERIES = math.comb(len(sentences), 3)*3
NUM_TRAIN_FRACTION = 0.1
NUM_TRAIN_QUERIES = math.floor(NUM_QUERIES * NUM_TRAIN_FRACTION)
from tqdm import tqdm
# %%
def each_run(true_dimension):
    human_embeddings = reduce_dimensionality(embeddings, true_dimension)
    true_distances = squareform(pdist(human_embeddings))

    logging = {"FORTE": {"embedding":[], "test_accuracy":[], "psnr":[], "procrustes":[], "rank":[], "time":[]}, "SOE": {"embedding":[], "test_accuracy":[], "psnr":[], "procrustes":[], "rank":[], "time":[]}, "LORE": {"embedding":[], "test_accuracy":[], "psnr":[], "procrustes":[], "rank":[], "time":[]}, "Kunstle": {"embedding":[], "test_accuracy":[], "psnr":[], "procrustes":[], "rank":[], "time":[]}, "CKL": {"embedding":[], "test_accuracy":[], "psnr":[], "procrustes":[], "rank":[], "time":[]}}
    for i in tqdm(range(NUM_RUNS)):
        train_triplets = make_random_triplet_indices(n_objects=NUM_PERCEPTS, size=NUM_TRAIN_QUERIES, repeat=True, random_state=i)
        if NOISE <=0:
            noisy_train_response = triplet_response(train_triplets, true_distances, distance='precomputed')
        else:
            noisy_train_response = noisy_triplet_response(train_triplets, true_distances, distance='precomputed', noise='normal', noise_options={'scale': NOISE}, random_state=i)
        # Get test set
        test_set = sample_test_set(train_triplets, NUM_PERCEPTS, NUM_TEST_SET, seed=i)
        true_test_response = triplet_response(test_set, true_distances, distance='precomputed')
        
        # Low Rank OE
        device = torch.device("cuda")
        torch.manual_seed(1)
        X = np.random.randn(NUM_PERCEPTS, MAX_EMBEDDING_DIM)
        soe_X = X.copy()
        lore_X = X.copy()
        # Send lore_X to torch and GPU
        device = torch.device('cuda:1')
        lore_X = torch.tensor(lore_X, device=device, dtype=torch.float32)
        FORTE_X = X.copy()
        CKL_X = X.copy()
        kunstle_X = X.copy()
        # Initialize loss functions
        f = LogisticTripletLoss(triplets=torch.from_numpy(noisy_train_response).long().to(device), margin=1)
        g = SchattenPUnnormed(p)
        # Run PIRNN algorithm
        start_time = time.time()
        results=train_lore(lore_X, lamb, f, g, mu=0.1, max_iterations=MAX_ITERATIONS, tol=1e-6, seed=i, zero=1e-15, verbose=False)
        lore_time = time.time() - start_time

        # SOE
        start_time = time.time()
        soe_embedder = SOE(n_components=15, random_state=i)
        soe_embedder.embedding_ = soe_X
        soe_embedding = soe_embedder.fit_transform(noisy_train_response, n_objects=NUM_PERCEPTS)
        soe_time = time.time() - start_time

        #FORTE
        start_time = time.time()
        forte_embedder = FORTE(n_components=MAX_EMBEDDING_DIM, random_state=i)
        forte_embedder.embedding_ = FORTE_X
        forte_embedding = forte_embedder.fit_transform(noisy_train_response, n_objects=NUM_PERCEPTS)
        forte_time = time.time() - start_time

        # CKL
        start_time = time.time()
        ckl_embedder = CKL(n_components=MAX_EMBEDDING_DIM, random_state=i)
        ckl_embedder.embedding_ = CKL_X
        ckl_embedding = ckl_embedder.fit_transform(noisy_train_response, n_objects=NUM_PERCEPTS)
        ckl_time = time.time() - start_time
        
        # KUNSTLE METHOD
        kunstle_soe_estimator = SOE(n_components=1, random_state=i)
        kunstle_soe_estimator.embedding_ = kunstle_X
        start_time = time.time()
        dim_result = estimate_dimensionality_cv(kunstle_soe_estimator, noisy_train_response, test_dimensions=INTRINSIC_RANKS, n_splits=5, refit=True, n_repeats=1, n_jobs=1)
        kunstle_time = time.time() - start_time
        kunstle_rank = dim_result.estimated_dimension
        kunstle_embedding = kunstle_soe_estimator.embedding_
        # low rank test set
        low_rank_test_response = triplet_response(test_set, results["X"])
        low_rank_test_accuracy = query_accuracy(true_test_response, low_rank_test_response)
        # Get aligned embeddings and psnr
        low_rank_psnr = compute_psnr(human_embeddings, results["X"])
        low_rank_rank = np.linalg.matrix_rank(results["X"])
        low_rank_procrustes = normalized_procrustes_distance(human_embeddings, results["X"])

        # SOE test set
        soe_test_response = triplet_response(test_set, soe_embedding)
        soe_test_accuracy = query_accuracy(true_test_response, soe_test_response)
        # Get aligned embeddings and psnr
        soe_psnr = compute_psnr(human_embeddings, soe_embedding)
        soe_rank = np.linalg.matrix_rank(soe_embedding)
        soe_procrustes = normalized_procrustes_distance(human_embeddings, soe_embedding)

        # Forte Test set
        forte_test_response = triplet_response(test_set, forte_embedding)
        forte_test_accuracy = query_accuracy(true_test_response, forte_test_response)
        # Get aligned embeddings and psnr
        forte_psnr = compute_psnr(human_embeddings, forte_embedding)
        forte_rank = np.linalg.matrix_rank(forte_embedding)
        forte_procrustes = normalized_procrustes_distance(human_embeddings, forte_embedding)

        # CKL Test set
        ckl_test_response = triplet_response(test_set, ckl_embedding)
        ckl_test_accuracy = query_accuracy(true_test_response, ckl_test_response)
        # Get aligned embeddings and psnr
        ckl_psnr = compute_psnr(human_embeddings, ckl_embedding)
        ckl_rank = np.linalg.matrix_rank(ckl_embedding)
        ckl_procrustes = normalized_procrustes_distance(human_embeddings, ckl_embedding)
        
        # Kunstle Test set
        kunstle_test_response = triplet_response(test_set, kunstle_embedding)
        kunstle_test_accuracy = query_accuracy(true_test_response, kunstle_test_response)
        # Get aligned embeddings and psnr
        kunstle_psnr = compute_psnr(human_embeddings, kunstle_embedding)
        # kunstle_rank is already computed
        kunstle_procrustes = normalized_procrustes_distance(human_embeddings, kunstle_embedding)
        

        # Logging
        logging["FORTE"]["embedding"].append(forte_embedding)
        logging["FORTE"]["test_accuracy"].append(forte_test_accuracy)
        logging["FORTE"]["psnr"].append(forte_psnr)
        logging["FORTE"]["rank"].append(forte_rank)
        logging["FORTE"]["procrustes"].append(forte_procrustes)
        logging["SOE"]["time"].append(soe_time)
        logging["FORTE"]["time"].append(forte_time)
        logging["CKL"]["time"].append(ckl_time)
        logging["LORE"]["time"].append(lore_time)
        logging["SOE"]["embedding"].append(soe_embedding)
        logging["SOE"]["test_accuracy"].append(soe_test_accuracy)
        logging["SOE"]["psnr"].append(soe_psnr)
        logging["SOE"]["rank"].append(soe_rank)
        logging["SOE"]["procrustes"].append(soe_procrustes)
        logging["CKL"]["embedding"].append(ckl_embedding)
        logging["CKL"]["test_accuracy"].append(ckl_test_accuracy)
        logging["CKL"]["psnr"].append(ckl_psnr)
        logging["CKL"]["rank"].append(ckl_rank)
        logging["CKL"]["procrustes"].append(ckl_procrustes)
        logging["LORE"]["embedding"].append(results["X"])
        logging["LORE"]["test_accuracy"].append(low_rank_test_accuracy)
        logging["LORE"]["psnr"].append(low_rank_psnr)
        logging["LORE"]["rank"].append(low_rank_rank)
        logging["LORE"]["procrustes"].append(low_rank_procrustes)
        logging["Kunstle"]["rank"].append(kunstle_rank)
        logging["Kunstle"]["time"].append(kunstle_time)
        logging["Kunstle"]["embedding"].append(kunstle_embedding)
        logging["Kunstle"]["test_accuracy"].append(kunstle_test_accuracy)
        logging["Kunstle"]["psnr"].append(kunstle_psnr)
        logging["Kunstle"]["procrustes"].append(kunstle_procrustes)
    output_dir = f"{parent_dir}/results/artificial_perceptual_experiment"
    os.makedirs(output_dir, exist_ok=True)
    with open(f"{output_dir}/big_artificial_perceptual_experiment_intrinsic_rank{true_dimension}.pkl", "wb") as f:
        pickle.dump(logging, f)
    print(f"About to return from intrinsic rank {true_dimension}")
    return 1



# %%
# Run in parallel instead
NUM_WORKERS = 6
print("About to start Running")
from tqdm import tqdm
# for i in tqdm(INTRINSIC_RANKS):
#     each_run(i)
# print(f"Parent dir is {parent_dir}")
# print(f"Finally trying to run in parallel with {NUM_WORKERS} workers")
# all_results = pqdm(INTRINSIC_RANKS, each_run, n_jobs=NUM_WORKERS, desc="Run number", unit='run')
Parallel(n_jobs=6)(delayed(each_run)(true_dimension) for true_dimension in INTRINSIC_RANKS)


