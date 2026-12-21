"""Command line interface: ``python -m ica_lab <command>``."""
from __future__ import annotations

import argparse
import sys
import time

import numpy as np

from . import METHODS, amari_index, separate, sir_db
from .metrics import excess_kurtosis
from .signals import KINDS, ar_gaussian_sources, make_sources, random_mixing

SEEDED = ("fastica", "infomax")


def _run(X, method, seed):
    kw = {"seed": seed} if method.startswith(SEEDED) else {}
    t0 = time.perf_counter()
    res = separate(X, method, **kw)
    return res, time.perf_counter() - t0


def _scenario(name, n_samples, seed):
    if name == "nongaussian":
        return make_sources(n_samples=n_samples, seed=seed)
    if name == "gaussian_ar":
        return ar_gaussian_sources(n_samples=n_samples, seed=seed)
    raise ValueError(name)


def cmd_demo(args):
    kinds = args.sources.split(",")
    S = make_sources(kinds, n_samples=args.samples, seed=args.seed)
    A = random_mixing(len(kinds), cond_max=args.cond, seed=args.seed + 1)
    X = A @ S
    print(f"sources: {', '.join(kinds)}")
    print("excess kurtosis: " + ", ".join(f"{k:+.2f}" for k in excess_kurtosis(S)))
    print(f"mixing condition number: {np.linalg.cond(A):.1f}\n")
    methods = list(METHODS) if args.method == "all" else [args.method]
    print(f"{'method':<20}{'amari':>8}{'SIR dB':>9}{'iters':>7}{'ms':>9}")
    for m in methods:
        res, dt = _run(X, m, args.seed)
        sir = sir_db(S, res.sources)
        print(f"{m:<20}{amari_index(res.unmixing, A):>8.4f}{sir.mean():>9.1f}{res.n_iter:>7}{dt * 1e3:>9.1f}")


def cmd_bench(args):
    for scen in ("nongaussian", "gaussian_ar"):
        rows = {m: [] for m in METHODS}
        for trial in range(args.trials):
            S = _scenario(scen, args.samples, args.seed + trial)
            A = random_mixing(S.shape[0], seed=1000 + args.seed + trial)
            X = A @ S
            for m in METHODS:
                res, dt = _run(X, m, trial)
                rows[m].append((amari_index(res.unmixing, A), sir_db(S, res.sources).mean(), dt))
        print(f"\nscenario: {scen}  ({args.trials} trials, {args.samples} samples)")
        print(f"{'method':<20}{'amari med':>11}{'SIR dB med':>12}{'ms med':>9}")
        for m, r in rows.items():
            r = np.array(r)
            print(f"{m:<20}{np.median(r[:, 0]):>11.4f}{np.median(r[:, 1]):>12.1f}{np.median(r[:, 2]) * 1e3:>9.1f}")


def cmd_separate(args):
    X = np.loadtxt(args.input, delimiter=",", ndmin=2).T   # columns are channels
    kw = {"n_components": args.components} if args.components else {}
    if args.method.startswith(SEEDED):
        kw["seed"] = args.seed
    res = separate(X, args.method, **kw)
    np.savetxt(args.output, res.sources.T, delimiter=",", fmt="%.10g")
    print(f"{args.method}: {res.sources.shape[0]} sources, {res.n_iter} iterations, "
          f"converged={res.converged}; written to {args.output}")
    if args.mixing:
        np.savetxt(args.mixing, res.mixing, delimiter=",", fmt="%.10g")


def main(argv=None):
    p = argparse.ArgumentParser(prog="python -m ica_lab", description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)

    d = sub.add_parser("demo", help="mix synthetic sources and unmix them")
    d.add_argument("--method", default="all", choices=["all", *METHODS])
    d.add_argument("--sources", default="sine,square,sawtooth,laplace,uniform",
                   help=f"comma separated, from {', '.join(KINDS)}")
    d.add_argument("--samples", type=int, default=5000)
    d.add_argument("--cond", type=float, default=20.0)
    d.add_argument("--seed", type=int, default=0)
    d.set_defaults(fn=cmd_demo)

    b = sub.add_parser("bench", help="compare every method on two scenarios")
    b.add_argument("--trials", type=int, default=10)
    b.add_argument("--samples", type=int, default=5000)
    b.add_argument("--seed", type=int, default=0)
    b.set_defaults(fn=cmd_bench)

    s = sub.add_parser("separate", help="unmix a CSV file whose columns are channels")
    s.add_argument("input"); s.add_argument("output")
    s.add_argument("--method", default="fastica", choices=list(METHODS))
    s.add_argument("--components", type=int)
    s.add_argument("--mixing", help="also write the estimated mixing matrix here")
    s.add_argument("--seed", type=int, default=0)
    s.set_defaults(fn=cmd_separate)

    args = p.parse_args(argv)
    args.fn(args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
