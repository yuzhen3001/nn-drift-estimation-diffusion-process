import numpy as np
from scipy.interpolate import BSpline
from scipy.optimize import fsolve
from scipy.optimize import brentq
import math


def generate_bspline_basis(k, K_N, domain):
    """
    Generate a set of univariate B-spline basis functions over a given domain.
    """
    x_min, x_max = domain
    knots_main = np.linspace(x_min, x_max, K_N + 1)
    t = np.concatenate(([x_min] * k, knots_main, [x_max] * k))
    n_bases = len(t) - (k + 1)
    basis_funcs = []
    for i in range(n_bases):
        c = np.zeros(n_bases)
        c[i] = 1.0
        basis_funcs.append(BSpline(t, c, k))
    return basis_funcs

def generate_multi_bspline_basis(X_data, d, K_N, k):
    """
    Generate a set of multivariate B-spline basis functions over a given domain.
    """
    multivar_basis_func = []
    for j in range(d):
        x_j = X_data[:, j]
        B_funcs_j = generate_bspline_basis(k=k, K_N=K_N, domain=(x_j.min(), x_j.max()))
        multivar_basis_func.append(B_funcs_j)
    return multivar_basis_func

def generate_B_matrix(X_data,multivar_basis_func,d):
    """
    Construct the multivariate B-spline matrix.
    """
    dim_func = len(multivar_basis_func[0])
    p = dim_func ** d
    grid = np.indices((dim_func,) * d).reshape(d, -1).T  # shape: (p, d)

    B_vals = []
    for j in range(d):
        B_vals_j = np.vstack([bf(X_data[:, j]) for bf in multivar_basis_func[j]]).T  # shape: (N, dim_func)
        B_vals.append(B_vals_j)

    B_mat = np.ones((X_data.shape[0], p))  # shape: (N*M, p)
    for j in range(d):
        B_mat *= B_vals[j][:, grid[:, j]]
    return B_mat

def constrained_least_squared(B_mat, Y, radius):
    """
    Solve a constrained least squares problem.
    """
    a_LS, _, rank, _ = np.linalg.lstsq(B_mat, Y, rcond=None)
    if B_mat.shape[1] == rank and np.linalg.norm(a_LS, 2) <= radius:
        print("invertible and without constraint")
        return a_LS

    def equation(lam):
        a_lamba = np.linalg.solve(B_mat.T @ B_mat + lam * np.eye(B_mat.shape[1]), B_mat.T @ Y)
        return np.linalg.norm(a_lamba,2) ** 2 - radius ** 2

    lam_low = 1e-10
    while equation(lam_low) < 0:
        lam_low /= 2
    lam_high = 1
    while equation(lam_high) > 0:
        lam_high *= 2
    lam_star = brentq(equation, lam_low, lam_high)
    a_final = np.linalg.solve(B_mat.T @ B_mat + lam_star * np.eye(B_mat.shape[1]), B_mat.T @ Y)
    return a_final


def build_estimator(multivar_basis_func, a_hat):
    """
    Construct the estimated regression function.
    """
    d = len(multivar_basis_func)
    dim_func = len(multivar_basis_func[0])
    p = dim_func ** d
    grid = np.indices((dim_func,) * d).reshape(d, -1).T  # shape: (p, d), permutation of dim_func ** d

    def b_func(x):
        N = x.shape[0]  # x: shape (N, d)
        B_final = np.ones((N, p))
        for j in range(d):
            B_vals = np.vstack([bf(x[:, j]) for bf in multivar_basis_func[j]]).T
            B_final *= B_vals[:, grid[:, j]]
        return B_final @ a_hat

    return b_func


def bspline_estimator(X_data, Y_data, N_train, K_N, k, constraints):
    """
    Construction of bspline estimator.

    Args:
        X_data (np.ndarray): Input features, shape (N*M, d).
        Y_data (np.ndarray): Target values, shape (N*M,).
        N_train (int): Number of training samples.
        K_N (int): Number of B-spline subintervals per dimension.
        k (int): Degree of B-spline basis.
        constraints (bool): Whether to enforce an L2 constraint on coefficients.

    Returns:
        Estimated regression function b_est(x).
    """
    N, d = X_data.shape
    if constraints:
        LN = np.log(N_train)
        radius = np.sqrt((K_N + k) * LN) * 3
    else:
        radius = math.inf

    # Construct multivariate B-spline basis
    multivar_basis_func = generate_multi_bspline_basis(X_data=X_data, d=d, K_N=K_N, k=k)
    # Build matrix B_mat
    B_mat = generate_B_matrix(X_data=X_data, multivar_basis_func=multivar_basis_func, d=d)
    # Solve constrained least squares for coefficient estimation
    a_hat = constrained_least_squared(B_mat=B_mat, Y=Y_data, radius=radius)
    b_est = build_estimator(multivar_basis_func=multivar_basis_func, a_hat=a_hat)
    return b_est