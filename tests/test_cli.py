import numpy as np

from ica_lab import METHODS, separate
from ica_lab.__main__ import main
from ica_lab.signals import make_sources, random_mixing


def test_demo_runs(capsys):
    main(["demo", "--samples", "2000", "--sources", "square,laplace,chirp"])
    out = capsys.readouterr().out
    for m in METHODS:
        assert m in out


def test_bench_runs(capsys):
    main(["bench", "--trials", "1", "--samples", "1500"])
    out = capsys.readouterr().out
    assert "nongaussian" in out and "gaussian_ar" in out


def test_separate_csv_round_trip(tmp_path):
    S = make_sources(("square", "laplace"), n_samples=3000, seed=0)
    A = random_mixing(2, seed=1)
    src = tmp_path / "mix.csv"
    np.savetxt(src, (A @ S).T, delimiter=",")
    out, mix = tmp_path / "src.csv", tmp_path / "A.csv"
    main(["separate", str(src), str(out), "--method", "jade", "--mixing", str(mix)])
    est = np.loadtxt(out, delimiter=",").T
    assert est.shape == (2, 3000)
    assert np.loadtxt(mix, delimiter=",").shape == (2, 2)


def test_separate_dispatch_rejects_unknown():
    import pytest
    with pytest.raises(ValueError):
        separate(np.random.default_rng(0).standard_normal((2, 100)), "pca")
