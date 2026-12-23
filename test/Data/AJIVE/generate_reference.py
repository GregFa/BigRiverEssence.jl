"""Regenerate the small mvlearn fixture using the environment in validation/ajive_mvlearn.py."""
from pathlib import Path

import mvlearn
import numpy as np
from mvlearn.decomposition import AJIVE


def generate(directory):
    if mvlearn.__version__ != "0.5.0":
        raise RuntimeError("This fixture targets mvlearn 0.5.0")
    rng = np.random.RandomState(140)
    n = 24
    initial = [2, 3, 4]
    # Centered orthogonal scores with one common direction and six private ones.
    scores = np.linalg.qr(np.column_stack((np.ones(n), rng.randn(n, 7))))[0][:, 1:]
    xs = []
    start = 1
    for p, rank in zip((6, 8, 10), initial):
        basis = np.column_stack((scores[:, 0], scores[:, start:start + rank - 1]))
        start += rank - 1
        loadings = np.linalg.qr(rng.randn(p, rank))[0]
        signal = (basis * np.linspace(2.0, 1.0, rank)) @ loadings.T
        xs.append(signal + 0.01 * rng.randn(n, p) + rng.randn(p))

    np.random.seed(77)
    model = AJIVE(init_signal_ranks=initial, random_state=77, n_jobs=1,
                  n_randdir_samples=1000, n_wedin_samples=1000).fit(xs)
    if [model.joint_rank_, *model.individual_ranks_] != [1, 1, 2, 3]:
        raise AssertionError("Unexpected reference ranks")
    js = model.transform(xs)
    individual = model.individual_mats_
    residual = [x - mu - j - i for x, mu, j, i in zip(xs, model.means_, js, individual)]
    for name, blocks in (("X", xs), ("J", js), ("I", individual), ("E", residual)):
        np.savetxt(directory / f"{name}.csv", np.hstack(blocks), delimiter=",")
    np.savetxt(directory / "scores.csv", model.joint_scores_, delimiter=",")
    np.savetxt(directory / "thresholds.csv", model.sv_thresholds_, delimiter=",")


if __name__ == "__main__":
    generate(Path(__file__).resolve().parent)
