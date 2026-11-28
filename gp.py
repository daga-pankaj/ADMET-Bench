"""Gaussian process models with a Tanimoto kernel on fingerprints, with a scikit-learn style interface.

The kernel is MinMax similarity, sum(min(a, b)) / sum(max(a, b)), which equals Tanimoto for bit
vectors and generalises it to counts. Predictions are similarity-weighted, and the predictive
variance grows as a compound moves away from the training set.

* Regression: exact GP with a constant mean. The noise ratio is fitted by marginal likelihood
  (one eigendecomposition, then a 1-D search); the signal variance has a closed form.
* Classification: Laplace approximation with a logistic likelihood (Rasmussen & Williams, Alg. 3.1/3.2).
  The signal variance is picked by approximate marginal likelihood on a subsample; probabilities
  average over the latent variance (probit approximation).

No random state: the GP is deterministic, so every seed gives the same final model and seeds
only change the CV folds.
"""
import numpy as np
from scipy import sparse
from scipy.linalg import cho_factor, cho_solve, cholesky, solve_triangular
from scipy.optimize import minimize_scalar

# Exact GPs need an n x n kernel matrix (float64); beyond this size memory and time explode
MAX_TRAIN = 10_000

_CHUNK = 2048
_SIGNAL_GRID = (1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 64.0, 128.0)
_SUBSAMPLE = 1500


def minmax_kernel(A, B):
    """MinMax (count Tanimoto) similarity between rows of two non-negative integer count matrices.

    sum(min(a, b)) is accumulated as sum over k >= 1 of [a >= k] . [b >= k], one matrix product
    per count level; only columns where both sides reach level k take part, so higher levels are cheap.
    """
    A, B = np.asarray(A, dtype=np.float32), np.asarray(B, dtype=np.float32)
    inter = np.zeros((len(A), len(B)), dtype=np.float32)
    level = 1
    while True:
        cols = (A.max(axis=0, initial=0) >= level) & (B.max(axis=0, initial=0) >= level)
        if not cols.any():
            break
        inter += (A[:, cols] >= level).astype(np.float32) @ (B[:, cols] >= level).astype(np.float32).T
        level += 1
    union = A.sum(axis=1)[:, None] + B.sum(axis=1)[None, :] - inter
    return np.divide(inter, union, out=np.zeros_like(inter), where=union > 0).astype(np.float64)


def _sigmoid(f):
    return 1 / (1 + np.exp(-f))


def _laplace_mode(K, y, max_iter=50, tol=1e-6):
    """Newton iterations for the posterior mode. Returns (f, sqrt(W), L, approximate log marginal likelihood)"""
    f = np.zeros(len(y))
    for _ in range(max_iter):
        pi = _sigmoid(f)
        sw = np.sqrt(pi * (1 - pi))
        L = cholesky(np.eye(len(y)) + sw[:, None] * K * sw[None, :], lower=True)
        b = pi * (1 - pi) * f + (y - pi)
        a = b - sw * cho_solve((L, True), sw * (K @ b))
        f_new = K @ a
        done = np.max(np.abs(f_new - f)) < tol
        f = f_new
        if done:
            break
    pi = _sigmoid(f)
    sw = np.sqrt(pi * (1 - pi))
    L = cholesky(np.eye(len(y)) + sw[:, None] * K * sw[None, :], lower=True)
    a = y - pi
    log_lik = np.sum(np.where(y == 1, np.log(np.maximum(pi, 1e-12)), np.log(np.maximum(1 - pi, 1e-12))))
    return f, sw, L, -0.5 * a @ f + log_lik - np.log(np.diag(L)).sum()


class TanimotoGP:
    """GP regressor (task="regression") or Laplace GP classifier on fingerprint count/bit matrices"""

    def __init__(self, task="regression", seed=42):
        self.task = task
        self.seed = seed
        self._chol = None

    @property
    def classifier(self):
        return self.task == "classification"

    def get_params(self):
        return {"task": self.task, "seed": self.seed}

    # The Cholesky factor is n x n; rebuild it from the stored training fingerprints when needed
    def __getstate__(self):
        state = self.__dict__.copy()
        state["_chol"] = None
        return state

    def _train_dense(self):
        return self.X_train.toarray()

    def _kernel(self, X):
        """Similarity of query rows to the training set, in chunks to bound memory"""
        train = self._train_dense()
        return np.vstack([minmax_kernel(X[i:i + _CHUNK], train) for i in range(0, len(X), _CHUNK)]) \
            if len(X) else np.zeros((0, train.shape[0]))

    @property
    def chol(self):
        if self._chol is None:
            T = minmax_kernel(self._train_dense(), self._train_dense())
            if self.classifier:
                B = np.eye(len(T)) + self.sw[:, None] * (self.signal * T) * self.sw[None, :]
                self._chol = cholesky(B, lower=True)
            else:
                self._chol = cho_factor(T + self.noise * np.eye(len(T)), lower=True)[0]
        return self._chol

    def fit(self, X, y):
        X = np.asarray(X, dtype=np.float32)
        if len(X) > MAX_TRAIN:
            raise ValueError(f"Gaussian Process is limited to {MAX_TRAIN:,} training compounds (got {len(X):,})")
        y = np.asarray(y, dtype=float)
        self.X_train = sparse.csr_matrix(X)
        T = minmax_kernel(X, X)
        if self.classifier:
            self._fit_laplace(T, y)
        else:
            self._fit_regression(T, y)
        return self

    def _fit_regression(self, T, y):
        n = len(y)
        self.y_mean = float(y.mean())
        evals, evecs = np.linalg.eigh(T)
        evals = np.maximum(evals, 0)
        z = evecs.T @ (y - self.y_mean)

        def nlml(log_noise):
            d = evals + np.exp(log_noise)
            return 0.5 * n * np.log((z ** 2 / d).sum() / n) + 0.5 * np.log(d).sum()

        self.noise = float(np.exp(minimize_scalar(nlml, bounds=(np.log(1e-4), np.log(10.0)), method="bounded").x))
        d = evals + self.noise
        self.signal = float((z ** 2 / d).sum() / n)
        self.alpha = evecs @ (z / d)
        self._chol = cho_factor(T + self.noise * np.eye(n), lower=True)[0]

    def _fit_laplace(self, T, y):
        # Pick the signal variance on a subsample (each Laplace fit costs several n^3 factorisations)
        rng = np.random.default_rng(self.seed)
        sub = rng.choice(len(y), min(len(y), _SUBSAMPLE), replace=False)
        evidence = [_laplace_mode(s * T[np.ix_(sub, sub)], y[sub])[3] for s in _SIGNAL_GRID]
        self.signal = float(_SIGNAL_GRID[int(np.argmax(evidence))])
        f, self.sw, self._chol, _ = _laplace_mode(self.signal * T, y)
        self.grad = y - _sigmoid(f)

    def _latent(self, X):
        """Latent mean and variance (regression: of the noise-free function, in units of signal)"""
        X = np.asarray(X, dtype=np.float32)
        Ks = self._kernel(X)
        if self.classifier:
            mean = self.signal * Ks @ self.grad
            v = solve_triangular(self.chol, (self.sw[:, None] * (self.signal * Ks).T), lower=True)
            var = self.signal - (v ** 2).sum(axis=0)
        else:
            mean = self.y_mean + Ks @ self.alpha
            v = solve_triangular(self.chol, Ks.T, lower=True)
            var = 1.0 - (v ** 2).sum(axis=0)
        return mean, np.maximum(var, 0)

    def predict(self, X):
        if self.classifier:
            return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)
        X = np.asarray(X, dtype=np.float32)
        return self.y_mean + self._kernel(X) @ self.alpha

    def predict_std(self, X):
        """Predictive std of a new observation (regression, model space)"""
        _, var = self._latent(X)
        return np.sqrt(self.signal * (var + self.noise))

    def predict_proba(self, X):
        mean, var = self._latent(X)
        p = _sigmoid(mean / np.sqrt(1 + np.pi * var / 8))
        return np.column_stack([1 - p, p])
