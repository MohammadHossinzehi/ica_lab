# ica_lab

Independent component analysis and blind source separation built from first principles in NumPy. Five algorithms from three different families (FastICA, extended Infomax, JADE, AMUSE and SOBI), a closed form Jacobi joint diagonaliser that two of them share, whitening with rank checks, and evaluation tools that handle the permutation and sign ambiguity properly. scikit learn is used only as an optional test oracle; the package itself needs nothing but NumPy.

## The problem

You have `n` microphones in a room where `n` people are talking, or `n` EEG electrodes picking up eye blinks, muscle noise and brain rhythms all at once. Each sensor records a different linear blend of the same underlying signals:

```
X = A S        X: (sensors, samples)   A: unknown mixing   S: unknown sources
```

Blind source separation recovers `S` without knowing `A`. That sounds impossible, and with only second order statistics it is: any rotation of whitened data is still white. Something extra has to break the rotational symmetry, and the three families in this repo each use a different "something":

| family | assumption that breaks the symmetry | algorithms here |
|---|---|---|
| non Gaussianity | at most one source is Gaussian | FastICA (symmetric and deflation), extended Infomax |
| fourth order cumulants | sources have nonzero kurtosis | JADE |
| temporal structure | sources have different autocorrelation functions | AMUSE, SOBI |

The interesting part, and the reason this project exists, is seeing exactly where each assumption holds and where it breaks. The benchmark below makes that concrete.

## What is inside

* `whitening.py`: centring, PCA and ZCA whitening, subspace reduction for overdetermined mixtures, a numerical rank check that refuses to divide by near zero eigenvalues, and the symmetric decorrelation `(W W^T)^{-1/2} W`.
* `fastica.py`: the Hyvarinen fixed point iteration with logcosh, exp and cube contrasts (or your own), in both the symmetric (all rows in parallel, projected onto the orthogonal group) and deflation (one row at a time with Gram Schmidt) flavours.
* `infomax.py`: natural gradient Infomax with the Lee, Girolami and Sejnowski switching rule so a single network separates sub and super Gaussian sources together. Includes step annealing on direction changes and automatic recovery from divergence.
* `jointdiag.py`: Cardoso and Souloumiac's approximate joint diagonalisation by Jacobi plane rotations with the closed form optimal angle. Used by both JADE and SOBI.
* `jade.py`: fourth order cumulant matrices on a basis of symmetric matrices, jointly diagonalised. Deterministic, no step size, no initialisation.
* `sobi.py`: AMUSE (single lag eigendecomposition) and SOBI (many lags, jointly diagonalised).
* `metrics.py`: the Amari performance index, an O(n^3) Hungarian assignment (checked against brute force) for aligning estimates to ground truth, SIR in dB, excess kurtosis, and a negentropy approximation whose Gaussian reference value is computed by Gauss Hermite quadrature.
* `signals.py`: synthetic sources (sine, square, sawtooth, chirp, Laplace, uniform, Student t, sparse spikes), Gaussian AR sources, and mixing matrices with a controlled condition number.

## Running it

Only NumPy is required. Python 3.9 or newer.

```bash
pip install -e ".[test]"        # or just: pip install numpy pytest
python -m pytest                # 65 tests, about two seconds

python -m ica_lab demo                                   # all methods on five mixed sources
python -m ica_lab demo --method jade --sources square,laplace,chirp
python -m ica_lab bench --trials 10                      # the table below
python -m ica_lab separate mixed.csv sources.csv --method sobi --mixing A.csv
```

`separate` reads a CSV whose columns are channels and writes one column per recovered source, so you can point it at real recordings.

As a library:

```python
import ica_lab as il
from ica_lab.signals import make_sources, random_mixing

S = make_sources(("sine", "square", "laplace"), n_samples=5000, seed=0)
A = random_mixing(3, cond_max=20, seed=1)
X = A @ S

res = il.fastica(X, fun="logcosh", seed=0)      # or il.jade(X), il.sobi(X), il.infomax(X)
print(il.amari_index(res.unmixing, A))           # 0 is perfect
print(il.sir_db(S, res.sources))                 # per source SIR after alignment

S_new = res.transform(X_new)                     # apply to new data
X_back = res.inverse_transform(res.sources)      # reconstruct
```

Every method returns the same `ICAResult` with `unmixing`, `mixing`, `mean`, `sources`, `n_iter`, `converged` and a per iteration `history`.

## Results

`python -m ica_lab bench --trials 10` (5000 samples, mixing condition number 20, medians over 10 random draws):

**Scenario 1: five non Gaussian sources (sine, square, sawtooth, Laplace, uniform), white or periodic in time**

| method | Amari index | SIR dB | ms |
|---|---|---|---|
| FastICA symmetric | 0.0098 | 33.2 | 1.3 |
| FastICA deflation | 0.0147 | 30.4 | 1.0 |
| extended Infomax | 0.0127 | 32.0 | 89 |
| JADE | 0.0148 | 29.0 | 3.0 |
| AMUSE | 0.0636 | 19.6 | 0.4 |
| SOBI | 0.0813 | 22.8 | 4.9 |

**Scenario 2: four Gaussian AR(1) sources with coefficients 0.95, 0.6, 0.5 (negative) and 0.2**

| method | Amari index | SIR dB | ms |
|---|---|---|---|
| FastICA symmetric | 0.3046 | 6.3 | 41 |
| FastICA deflation | 0.3209 | 6.0 | 2.7 |
| extended Infomax | 0.3678 | 5.8 | 75 |
| JADE | 0.2818 | 7.0 | 2.0 |
| AMUSE | 0.0112 | 34.2 | 0.3 |
| SOBI | 0.0144 | 33.1 | 2.9 |

The two tables are mirror images. Higher order methods are excellent when sources are non Gaussian and useless when they are Gaussian, because a rotated Gaussian is still Gaussian. Second order methods do not care about the marginal distribution at all, only about the spectrum, so they win the second scenario outright and are merely decent in the first (where the Laplace and uniform sources are white and carry no temporal information). Picking an algorithm is really picking an assumption about your data.

## Design decisions

**Whiten once, then search over rotations.** Every algorithm calls the same `whiten` and then only looks for an orthogonal matrix. This removes half the parameters, makes FastICA's convergence test a simple inner product, and lets JADE and SOBI reuse one joint diagonaliser. The final `unmixing` returned to the user is the rotation composed with the whitening matrix, so it applies directly to raw centred data.

**Closed form rotations instead of gradient steps.** The joint diagonaliser computes the exact optimal Givens angle for each pair from a 2x2 Gram matrix rather than taking gradient steps, so its off diagonal criterion is monotonically non increasing (there is a test for that) and it terminates in a handful of sweeps with no tuning.

**Refuse bad input loudly.** Rank deficient data raises with the numerical rank in the message instead of silently producing garbage from `1 / sqrt(1e-17)`. Data laid out as (samples, channels) by mistake is caught. Infomax detects divergence, rolls back the epoch and halves the step.

**Deterministic where possible.** JADE, AMUSE and SOBI have no random initialisation. FastICA and Infomax take a `seed`.

**A real assignment solver for evaluation.** Aligning estimates to true sources greedily can misreport quality when two estimates correlate with the same source. `match_sources` uses the Hungarian algorithm, which is tested against exhaustive search for n up to 7.

## Testing

The suite (65 tests) is organised around properties rather than snapshots:

* Whitening: identity covariance to ten decimal places, exact round trip, ZCA symmetry, the polar factor identity `sym_decorrelation(W) = U V^T` from the SVD.
* FastICA: every contrast in both modes separates the benchmark mixture; the converged matrix is a genuine fixed point of one more update; a custom contrast reproduces the built in one exactly; agreement with scikit learn's FastICA, measured by the Amari index between our unmixing and their mixing.
* Infomax: the switching rule classifies Laplace, Student t, uniform and binary densities correctly; plain Infomax is shown to fail on sub Gaussian sources while the extended version succeeds; recovery from a deliberately huge learning rate.
* Joint diagonalisation: exact recovery of a planted orthogonal basis for several sizes, monotone criterion, single matrix case equals `eigvalsh`, warm start converges in one sweep.
* JADE: cumulant matrices of Gaussian data vanish; for independent sources `Q(e_i e_i^T)` equals the source kurtosis on the diagonal; determinism; agreement with FastICA.
* SOBI and AMUSE: separation of Gaussian AR sources that defeat every higher order method; AMUSE eigenvalues equal the lag one autocorrelations; a constructed pair of AR(2) processes with *identical* lag one autocorrelation that breaks AMUSE but not SOBI.
* Metrics: Amari index is zero exactly on scaled permutations and bounded by one; Hungarian versus brute force; permutation and sign recovery; SIR of a 1 percent crosstalk is 40 dB.

## References

* A. Hyvarinen and E. Oja, "A fast fixed point algorithm for independent component analysis", Neural Computation, 1997.
* A. Hyvarinen, "Fast and robust fixed point algorithms for independent component analysis", IEEE Trans. Neural Networks, 1999.
* A. J. Bell and T. J. Sejnowski, "An information maximization approach to blind separation and blind deconvolution", Neural Computation, 1995.
* T. W. Lee, M. Girolami and T. J. Sejnowski, "Independent component analysis using an extended infomax algorithm for mixed sub Gaussian and super Gaussian sources", Neural Computation, 1999.
* J. F. Cardoso and A. Souloumiac, "Blind beamforming for non Gaussian signals", IEE Proceedings F, 1993, and "Jacobi angles for simultaneous diagonalization", SIAM J. Matrix Anal. Appl., 1996.
* L. Tong, R. W. Liu, V. C. Soon and Y. F. Huang, "Indeterminacy and identifiability of blind identification", IEEE Trans. Circuits and Systems, 1991.
* A. Belouchrani, K. Abed Meraim, J. F. Cardoso and E. Moulines, "A blind source separation technique using second order statistics", IEEE Trans. Signal Processing, 1997.

## License

MIT
