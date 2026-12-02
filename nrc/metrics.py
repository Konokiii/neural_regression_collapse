"""Intrinsic dimension estimators (2-NN, MLE, PHD) and neural regression collapse metrics (NRC1-3).

The estimators work on pairwise Euclidean distances, computed as
||a - b||^2 = ||a||^2 + ||b||^2 - 2 a.b. This is fast but loses precision when neighbours are
much closer to each other than to the origin, as they are for collapsed features, so all
estimators cast their input to float64 by default.
"""
import numpy as np
import torch


def _distances(X: torch.Tensor, sq_norm: torch.Tensor, start: int, stop: int) -> torch.Tensor:
    """Distances from points X[start:stop] to every point of X."""
    return torch.clamp(sq_norm[start:stop] + sq_norm.t() - 2.0 * X[start:stop] @ X.t(), min=0.0).sqrt()


def _nearest_distances(X: torch.Tensor, k: int, batch_size: int) -> torch.Tensor:
    """(N, k) distances from every point to its k nearest neighbours, in increasing order."""
    sq_norm = (X ** 2).sum(dim=1).view(-1, 1)
    out = []
    for i in range(0, X.shape[0], batch_size):
        dist = _distances(X, sq_norm, i, i + batch_size)
        out.append(torch.topk(dist, k=k + 1, dim=1, largest=False)[0][:, 1:])  # drop the point itself
    return torch.cat(out)


def twonn_id(X: torch.Tensor, discard_fraction: float = 0.2, eps: float = 1e-8,
             batch_size: int = 2000, dtype: torch.dtype = torch.float64) -> float:
    """2-NN intrinsic dimension estimator (Facco et al., 2017).

    For each point, mu = r2 / r1 is the ratio of the distances to its second and first nearest
    neighbours. Under locally uniform density, -log(1 - F(mu)) = d * log(mu), so d is the slope
    of a line through the origin fitted to the empirical CDF of mu. The largest
    `discard_fraction` of the ratios is left out of the fit, as recommended by Facco et al.

    Points with duplicates are handled as follows:
      r1 = r2 = 0  (at least two exact duplicates)   -> dropped
      r1 = 0 < r2  (one exact duplicate)             -> mu = (r2 + eps) / (r1 + eps)
      r1 = r2 > 0  (two equidistant neighbours)      -> mu = 1
    If no point has 0 < r1 < r2 the cloud is degenerate and the function returns 0.

    Args:
        X: (N, D) points.
        dtype: precision of the distance computation. float64 by default; nearest-neighbour
            distances of strongly collapsed features need to be resolved in float64.
    """
    X = X.to(dtype)
    nearest = _nearest_distances(X, 2, batch_size)
    r1, r2 = nearest[:, 0], nearest[:, 1]

    r1_zero, equal = r1 == 0, r1 == r2
    regular, equidistant, one_duplicate = ~r1_zero & ~equal, ~r1_zero & equal, r1_zero & ~equal
    if not regular.any():
        return 0.0
    mu = torch.cat([
        r2[regular] / r1[regular],
        torch.ones(int(equidistant.sum()), dtype=X.dtype, device=X.device),
        (r2[one_duplicate] + eps) / (r1[one_duplicate] + eps),
    ])
    n_valid = mu.shape[0]

    mu = torch.sort(mu)[0]
    cdf = torch.arange(1, n_valid, dtype=X.dtype, device=X.device) / n_valid
    n_keep = int((n_valid - 1) * (1 - discard_fraction))
    x = torch.log(mu[:n_keep])
    y = -torch.log(1 - cdf[:n_keep])
    return float((x * y).sum() / (x * x).sum())


def mle_id(X: torch.Tensor, k_min: int = 10, k_max: int = 20, batch_size: int = 1000,
           dtype: torch.dtype = torch.float64) -> float:
    """Maximum-likelihood intrinsic dimension estimator (Levina & Bickel, 2004).

    For a point with sorted neighbour distances T_1 <= ... <= T_k the local estimate is
    m_k = [1/(k-1) * sum_{j<k} log(T_k / T_j)]^-1. Estimates are averaged over points and then
    over k = k_min..k_max (eq. 9 of the paper, which uses k = 10..20). Points with an exact
    duplicate among their k_max neighbours are left out.
    """
    X = X.to(dtype)
    if k_max >= X.shape[0]:
        raise ValueError(f"need k_max < number of points, got {k_max} and {X.shape[0]}")
    T = _nearest_distances(X, k_max, batch_size)
    log_T = torch.log(T[(T != 0).all(dim=1)])
    if log_T.shape[0] == 0:
        return 0.0
    ks = torch.arange(k_min, k_max + 1, device=X.device)
    mean_log_below_k = torch.cumsum(log_T, dim=1)[:, ks - 2] / (ks - 1).to(X.dtype)
    denom = log_T[:, ks - 1] - mean_log_below_k
    # Equal neighbour distances carry no information about the dimension; ignore them.
    local = torch.where(denom > 0, 1.0 / denom, torch.full_like(denom, float("nan")))
    return float(torch.nanmean(torch.nanmean(local, dim=0)))


def _mst_length(D: torch.Tensor) -> float:
    """Total edge length of the minimum spanning tree of a dense distance matrix (Prim)."""
    n = D.shape[0]
    inf = torch.tensor(float("inf"), device=D.device, dtype=D.dtype)
    in_tree = torch.zeros(n, dtype=torch.bool, device=D.device)
    in_tree[0] = True
    best = D[0].clone()
    best[0] = inf
    total = torch.zeros((), device=D.device, dtype=D.dtype)
    for _ in range(n - 1):
        j = torch.argmin(best)
        total = total + best[j]
        in_tree[j] = True
        best = torch.where(in_tree, inf, torch.minimum(best, D[j]))
    return total.item()


def phd_id(X: torch.Tensor, min_points: int = None, max_points: int = None, point_jump: int = None,
           seed: int = 0, dtype: torch.dtype = torch.float64) -> float:
    """Persistent-homology dimension (Birdal et al., 2021), for 0-dimensional homology.

    The total lifetime E(n) of the 0-dimensional persistence diagram of n sampled points, which
    equals the length of their minimum spanning tree, grows as n^((d-1)/d) on a d-dimensional
    set. E(n) is computed for n = min_points, min_points + point_jump, ... < max_points and d is
    read off the slope m of log E(n) against log n as d = 1 / (1 - m).

    By default the sample sizes sweep 20% to 100% of the cloud in steps of 5%, the proportions
    used by Birdal et al.; pass the whole point cloud rather than a small subsample.
    """
    n_total = X.shape[0]
    min_points = min_points or int(0.2 * n_total)
    max_points = min(max_points or n_total, n_total)
    point_jump = point_jump or max(1, int(0.05 * n_total))
    sizes = list(range(min_points, max_points, point_jump))
    if len(sizes) < 2:
        raise ValueError(f"need at least two sample sizes, got {sizes} for {n_total} points")

    X = X.to(dtype)
    sq_norm = (X ** 2).sum(dim=1).view(-1, 1)
    # Distances are computed in `dtype` and kept in float32 to fit an (N, N) matrix in memory.
    D = torch.cat([_distances(X, sq_norm, i, i + 1000).float() for i in range(0, n_total, 1000)])
    del X

    rng = np.random.RandomState(seed)
    lengths = []
    for n in sizes:
        idx = torch.as_tensor(rng.choice(n_total, size=n, replace=False), device=D.device)
        lengths.append(_mst_length(D[idx][:, idx]))

    x, y = np.log(np.asarray(sizes)), np.log(np.asarray(lengths))
    slope = ((x - x.mean()) * (y - y.mean())).sum() / ((x - x.mean()) ** 2).sum()
    return float(1.0 / (1.0 - slope))


def nrc1(H: torch.Tensor, n_components: int) -> float:
    """NRC1: how far the features are from an n-dimensional subspace.

    Mean squared norm of the part of each centred, unit-normalised feature vector that lies
    outside the span of the top `n_components` principal components of H.

    The principal components are the leading eigenvectors of the feature covariance, obtained
    in float64 on the CPU: GPU SVD routines of older PyTorch versions can fail to converge, or
    silently return wrong factors, on collapsed features.
    """
    centred = H - H.mean(dim=0, keepdim=True)
    c64 = centred.double()
    eigenvectors = torch.linalg.eigh((c64.t() @ c64).cpu())[1]  # eigenvalues in ascending order
    components = eigenvectors[:, -n_components:].t().to(centred)
    unit = centred / (centred.norm(dim=1, keepdim=True) + 1e-8)
    residual = unit - unit @ components.t() @ components
    return float(residual.norm() ** 2 / H.shape[0])


def nrc2(H: torch.Tensor, W: torch.Tensor) -> float:
    """NRC2 (Andriopoulos et al., 2024): how far the features are from the row space of W.

    Mean squared norm of the part of each centred, unit-normalised feature vector that lies
    outside the span of the rows of the last-layer weight matrix W (n, d).
    """
    basis = torch.linalg.qr(W.t().double().cpu())[0].to(H)  # (d, n), orthonormal columns
    centred = H - H.mean(dim=0, keepdim=True)
    unit = centred / (centred.norm(dim=1, keepdim=True) + 1e-8)
    residual = unit - unit @ basis @ basis.t()
    return float(residual.norm() ** 2 / H.shape[0])


def nrc3(W: torch.Tensor, Y: torch.Tensor, n_gamma: int = 1000):
    """NRC3 (Andriopoulos et al., 2024): how far WW^T is from Sigma^(1/2) - gamma^(1/2) I.

    Squared Frobenius distance between the two matrices, each scaled to unit norm, minimised
    over `n_gamma` values of gamma in [0, lambda_min]. Sigma is the covariance of the targets
    Y (M, n) and lambda_min its smallest eigenvalue. Returns (NRC3, gamma).
    """
    W, Y = W.double().cpu(), Y.double().cpu()
    centred = Y - Y.mean(dim=0, keepdim=True)
    eigenvalues, eigenvectors = torch.linalg.eigh(centred.t() @ centred / Y.shape[0])
    sigma_sqrt = eigenvectors @ torch.diag(eigenvalues.sqrt()) @ eigenvectors.t()
    wwt = W @ W.t()
    wwt = wwt / wwt.norm()

    gammas = torch.linspace(0, float(eigenvalues[0]), n_gamma, dtype=torch.float64)
    targets = sigma_sqrt - gammas.sqrt().view(-1, 1, 1) * torch.eye(len(eigenvalues), dtype=torch.float64)
    targets = targets / targets.flatten(1).norm(dim=1).view(-1, 1, 1)
    distances = ((wwt - targets) ** 2).sum(dim=(1, 2))
    best = int(distances.argmin())
    return float(distances[best]), float(gammas[best])
