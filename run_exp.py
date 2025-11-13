import numpy as np
import argparse
import json

from dataloader import simulate_sde_paths, load_tensor
from NNestimator import *
from BsplineEstimator import *
import numpy as np
from time import time
import pandas as pd
import random
import torch
from scipy.stats import norm
from tqdm import tqdm


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def run_experiment(estimator, N_train, d, s_max_per, layer_sizes, K_N):

    def b_func(x):
        alpha = 1.0
        theta = 0.2
        s = x.sum(axis=-1, keepdims=True) / theta
        phi_val = 2 * s * np.exp(-s ** 2) - 8 * s * np.exp(-2 * s ** 2)
        return -alpha * x + phi_val

    sigma_func = lambda x: 1
            
    s_max = int(sum((layer_sizes[i] + 1) * layer_sizes[i + 1] for i in range(len(layer_sizes) - 1)) * s_max_per) # 500
    batch_size = 256
    k = 3

    results = []

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    for seed in range(50):
        train_seed = seed + 10033
        valid_seed = seed + 13300
        test_seed = seed + 13330
        set_seed(seed + 13333)

        # valid set
        X0_valid = np.random.randn(1000,d)
        X_valid,_ = simulate_sde_paths(b_func=b_func, sigma_func=sigma_func,d=d, X0=X0_valid, T=1, n=100, N=1000,
                                                  seed=valid_seed)
        Y_valid = b_func(X_valid)[:, 0]

        # test set
        X0_test = np.random.randn(1000,d)
        X_test, _ = simulate_sde_paths(b_func=b_func, sigma_func=sigma_func, d=d, X0=X0_test, T=1, n=100, N=1000,
                                        seed=test_seed)
        Y_test = b_func(X_test)[:, 0]
    
        # train set
        X0_train = np.random.randn(N_train, d)
        X_train, Y_train = simulate_sde_paths(b_func=b_func, sigma_func=sigma_func, d=d, N=N_train, n=100, T=1,
                                              X0=X0_train, seed=train_seed)

        if estimator == 'NN':
            loader = load_tensor(batch_size=batch_size, X_data=X_train, Y_data=Y_train)
            X_valid_tensor = torch.tensor(X_valid, dtype=torch.float32).to(device)
            Y_valid_tensor = torch.tensor(Y_valid, dtype=torch.float32).to(device).reshape(-1,1)

            begin_time = time()
            model_init = Net(layer_sizes).to(device)

            model, valid_error, best_epoch = train_model_with_early_stop(loader=loader, model=model_init,
                                                                         num_epochs=200, early_stop=20, s_max=s_max,X_valid=X_valid_tensor,
                                                                         Y_valid=Y_valid_tensor, device=device)
            end_time = time()
            diff_time = end_time - begin_time
            model.eval()
            X_test_tensor = torch.tensor(X_test, dtype=torch.float32).to(device)
            with torch.no_grad():
                predictions = model(X_test_tensor).cpu().numpy().reshape(-1)
            test_error = np.mean((predictions - Y_test) ** 2)

            results.append({"seed": seed, "dimension": d, "N_train": N_train, "valid_error": valid_error,
                             "test_error": test_error, "best_epoch": best_epoch, "time": diff_time})
            df = pd.DataFrame(results)
            hyper = str(s_max_per) + "_" + str(len(layer_sizes))
            df.to_csv("./nn_results/Ntrain_{}_dim_{}_hyper_{}_results.csv".format(N_train, d, hyper), index=False)

        elif estimator == 'Bspline':
    
            begin_time = time()
            best_train_b = bspline_estimator(X_data=X_train, Y_data=Y_train, N_train=N_train, K_N=K_N, k=k, constraints=1)
            end_time = time()

            X_valid = np.clip(X_valid, X_train.min(axis=0), X_train.max(axis=0))
            valid_prediction = best_train_b(X_valid).reshape(-1)
            valid_error = np.mean((valid_prediction - Y_valid) ** 2)

            X_test = np.clip(X_test, X_train.min(axis=0), X_train.max(axis=0))
            test_prediction = best_train_b(X_test).reshape(-1)
            test_error = np.mean((test_prediction - Y_test) ** 2)

            results.append({"seed": seed, "dimension": d, "N_train": N_train, "K_N": K_N, "valid_error": valid_error,
                            "test_error": test_error, "time": end_time - begin_time})
            df = pd.DataFrame(results)
            df.to_csv("./bspline_results/Ntrain_{}_dim_{}_hyper_{}_results.csv".format(N_train, d, K_N), index=False)

    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--N", type=int, required=True)
    parser.add_argument("--d", type=int, required=True)
    parser.add_argument("--estimator", type=str, required=True, choices=["NN", "Bspline"])
    parser.add_argument("--s_max_per", type=float, required=False, default=0)
    parser.add_argument("--layer_sizes", type=str, required=False, default="[1,16,32,16,1]")
    parser.add_argument("--K_N", type=int, required=False, default=0)


    args = parser.parse_args()

    layer_sizes = json.loads(args.layer_sizes)

    results = run_experiment(
        estimator=args.estimator,
        N_train=args.N,
        d=args.d,
        s_max_per=args.s_max_per,
        layer_sizes=layer_sizes,
        K_N=args.K_N
    )




