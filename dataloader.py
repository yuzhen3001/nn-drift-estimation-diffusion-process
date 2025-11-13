import numpy as np
import torch

def simulate_sde_paths(b_func, sigma_func, d, X0, T, n, N, seed=None):
    """
    Simulate sample paths of a stochastic differential equation (SDE) using the Euler–Maruyama scheme.

    The SDE is assumed to follow the form:
        dX_t = b(X_t) dt + σ(X_t) dB_t

    Args:
        b_func (callable): Drift function b(x), mapping R^d → R^d.
        sigma_func (callable): Diffusion function σ(x), mapping R^d → R^d.
        d (int): Dimensionality of the SDE.
        X0 (np.ndarray): Initial state.
        T (float): Terminal time horizon.
        n (int): Number of time steps.
        N (int): Number of simulated sample paths.
        seed (int): Random seed for reproducibility.

    Returns:
        X_data (np.ndarray): Flattened state data, shape (N * n, d).
        Y_data (np.ndarray): Approximated b(X)^1, shape (N * n, 1).
    """
    if seed is not None:
        np.random.seed(seed)

    dt = T / n
    X_paths = np.zeros((N, n + 1, d))
    X_paths[:, 0] = X0

    # Iterate over time steps using Euler–Maruyama discretization
    for k in range(n):
        x_current = X_paths[:, k]  # shape: (N, d)
        drift = b_func(x_current)
        diffusion = sigma_func(x_current)
        X_paths[:, k + 1] = x_current + drift * dt + np.sqrt(dt) * diffusion * np.random.randn(N, d)

    # Prepare training data:
    # X_data: state at time t
    # Y_data: derivative approximation for the first coordinate
    X_data = X_paths[:, :-1, :].reshape(-1, d)  # shape: (N*n, d)
    Y_data = (X_paths[:, 1:, 0] - X_paths[:, :-1, 0]) / dt
    Y_data = Y_data.reshape(-1, 1)

    return X_data, Y_data


class MyDataLoader:
    """
    Custom data loader for mini-batch sampling.
    """
    def __init__(self, X_tensor, Y_tensor, batch_size=256, shuffle=True):
        self.X_tensor = X_tensor
        self.Y_tensor = Y_tensor
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.num_samples = len(X_tensor)
        self.dataset = self.X_tensor

    # Create shuffled indices
    def __iter__(self):
        self.indices = np.arange(self.num_samples)
        if self.shuffle:
            np.random.shuffle(self.indices)
        self.current = 0
        return self

    # Stop iteration when all data have been consumed
    def __next__(self):
        if self.current >= self.num_samples:
            raise StopIteration
        batch_indices = self.indices[self.current:self.current + self.batch_size]
        batch_x = self.X_tensor[batch_indices]
        batch_y = self.Y_tensor[batch_indices]
        self.current += self.batch_size
        return batch_x, batch_y

    # Compute total number of mini-batches
    def __len__(self):
        return (self.num_samples + self.batch_size - 1) // self.batch_size

def load_tensor(batch_size, X_data, Y_data):
    """
    Convert NumPy arrays into torch.Tensor and wrap them into a customized DataLoader.
    """
    X_tensor = torch.tensor(X_data, dtype=torch.float32)
    Y_tensor = torch.tensor(Y_data, dtype=torch.float32)
    loader = MyDataLoader(X_tensor, Y_tensor, batch_size=batch_size, shuffle=True)
    return loader
