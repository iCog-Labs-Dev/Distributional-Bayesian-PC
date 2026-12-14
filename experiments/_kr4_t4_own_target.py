"""Compute closed-form own-approximation targets for each KR4 T4 method.

Targets use the data/protocol only: 1 / (1/tau^2 + G_jj/divisor_m[i]).
D_i = h1 + h2*sum(W3[i,:]^2) + b varies by row for DBPCN; ELBO uses h1 or mean(D_i).
"""
from __future__ import annotations

from dataclasses import replace

import numpy as np

import experiments.diagnostic_kr4_t4_depth as t4depth


def _own_target_mean(G_jj: np.ndarray, divisor) -> float:
    """mean over (i,j) of 1/(1/tau^2 + G_jj/divisor_i); divisor is either a (d,) vector or scalar."""
    divisor = np.atleast_1d(divisor)
    tau2 = _TAU2
    grid = 1.0 / (1.0 / tau2 + G_jj[None, :] / divisor[:, None])  # (len(divisor), d) broadcast over i,j
    return float(grid.mean())


def analyze_seed(seed: int):
    protocol = replace(t4depth.DepthProtocol(), data_seed=seed, network_seed=1000 + seed, training_seed=2000 + seed)
    data = t4depth.make_dataset(protocol)
    global _TAU2
    _TAU2 = protocol.prior_std ** 2

    W2, W3 = data.W2, data.W3
    h1, h2, b = protocol.h1, protocol.h2, protocol.b
    A = W3 @ W2
    d = W2.shape[0]
    sigma_noise = h1 * (A @ A.T) + h2 * (W3 @ W3.T) + b * np.eye(d)
    sigma_inv = np.linalg.inv(sigma_noise)
    C = A.T @ sigma_inv @ A
    diagC = np.diag(C)
    G_jj = np.diag(data.train_inputs.T @ data.train_inputs)

    D_i = h1 + h2 * np.sum(W3 ** 2, axis=1) + b  # DBPCN's own per-row divisor
    h1_divisor_uncorrected = h1
    h1_divisor_corrected = float(np.mean(D_i))

    own_target_dbpcn = _own_target_mean(G_jj, D_i)
    own_target_elbo_uncorrected = _own_target_mean(G_jj, h1_divisor_uncorrected)
    own_target_elbo_corrected = _own_target_mean(G_jj, h1_divisor_corrected)

    return {
        "seed": seed,
        "mean_diagC": float(diagC.mean()), "std_diagC": float(diagC.std()),
        "mean_inv_Di": float(np.mean(1.0 / D_i)), "std_inv_Di": float(np.std(1.0 / D_i)),
        "inv_h1_uncorrected": float(1.0 / h1_divisor_uncorrected),
        "inv_h1_corrected": float(1.0 / h1_divisor_corrected),
        "own_target_dbpcn": own_target_dbpcn,
        "own_target_elbo_uncorrected": own_target_elbo_uncorrected,
        "own_target_elbo_corrected": own_target_elbo_corrected,
        "mean_diagC_times_Di": float(np.mean(diagC * D_i)),
        "mean_diagC_times_h1_corrected": float(diagC.mean() * h1_divisor_corrected),
    }


def main():
    for seed in (0, 1, 2):
        r = analyze_seed(seed)
        print(f"seed={seed} mean_diagC={r['mean_diagC']:.6g} (std={r['std_diagC']:.4g}) | "
              f"DBPCN: mean(1/D_i)={r['mean_inv_Di']:.6g} (std={r['std_inv_Di']:.4g}) own_target={r['own_target_dbpcn']:.6g} "
              f"mean(diagC*D_i)={r['mean_diagC_times_Di']:.4g} | "
              f"ELBO uncorr: 1/h1={r['inv_h1_uncorrected']:.6g} (std=0) own_target={r['own_target_elbo_uncorrected']:.6g} | "
              f"ELBO corr: 1/mean(D_i)={r['inv_h1_corrected']:.6g} (std=0) own_target={r['own_target_elbo_corrected']:.6g} "
              f"mean_diagC*mean(D_i)={r['mean_diagC_times_h1_corrected']:.4g}")


if __name__ == "__main__":
    main()
