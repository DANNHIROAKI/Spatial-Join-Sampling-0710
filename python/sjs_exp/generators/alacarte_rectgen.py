"""Alacarte synthetic half-open box generator.

This implementation keeps the semantics used by the experiment documents
explicit: analytic reports cover the ideal real-coordinate model, represented
reports simulate the final dtype-projected coordinates, and realized validation
is a separate optional filter on a generated instance.  For positive internal
(non-endpoint) targets, the public entry point returns a dataset only when the
formal semantic certificate accepts it.  Smoke/debug runs may explicitly request
unresolved diagnostic output; those outputs are marked as non-certified.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import math
from typing import Any, Dict, Iterable, List, Literal, Optional, Tuple

import numpy as np
from scipy.stats import beta as beta_dist

VolumeDist = Literal["fixed", "exponential", "normal", "lognormal"]
Estimator = Literal["analytic", "represented"]
ReportSemantics = Literal["auto", "real_expected", "represented_expected"]
ConfidenceMethod = Literal["auto", "hoeffding", "empirical_bernstein", "binomial"]
RealizedValidation = Literal["none", "sample", "exact"]
EndpointMode = Literal["auto", "zero", "full", "internal", "none"]


@dataclass(frozen=True)
class BoxSet:
    lower: np.ndarray
    upper: np.ndarray
    universe: np.ndarray

    @property
    def n(self) -> int:
        return int(self.lower.shape[0])

    @property
    def d(self) -> int:
        return int(self.lower.shape[1])

    def as_array(self) -> np.ndarray:
        return np.hstack([self.lower, self.upper])


def _dtype(dtype: np.dtype | type | str) -> np.dtype:
    return np.dtype(dtype)


def _is_float_dtype(dtype: np.dtype | type | str) -> bool:
    return np.issubdtype(_dtype(dtype), np.floating)


def _derive_seed(master: int, *tokens: Any) -> int:
    h = hashlib.blake2b(digest_size=8)
    h.update(str(int(master)).encode())
    for t in tokens:
        h.update(b"\0")
        h.update(str(t).encode())
    return int.from_bytes(h.digest(), "little", signed=False)


def ensure_universe(universe: Optional[np.ndarray], d: int) -> np.ndarray:
    if universe is None:
        U = np.array([[0.0, 1.0]] * int(d), dtype=np.float64)
    else:
        U = np.asarray(universe, dtype=np.float64)
    if U.shape != (int(d), 2):
        raise ValueError(f"universe must have shape ({d},2), got {U.shape}")
    if not np.all(np.isfinite(U)) or np.any(U[:, 1] <= U[:, 0]):
        raise ValueError("universe endpoints must be finite and strictly increasing")
    return U


def _ceil_to_dtype_scalar(x: float, dtype: np.dtype, lo: float | None = None, hi: float | None = None) -> float:
    y = np.array(x, dtype=dtype).item()
    yf = float(y)
    if yf < x:
        y = np.nextafter(np.array(y, dtype=dtype), np.array(np.inf, dtype=dtype), dtype=dtype).item()
        yf = float(y)
    if lo is not None:
        yf = max(yf, float(lo))
    if hi is not None:
        yf = min(yf, float(hi))
    return yf


def _floor_to_dtype_scalar(x: float, dtype: np.dtype, lo: float | None = None, hi: float | None = None) -> float:
    y = np.array(x, dtype=dtype).item()
    yf = float(y)
    if yf > x:
        y = np.nextafter(np.array(y, dtype=dtype), np.array(-np.inf, dtype=dtype), dtype=dtype).item()
        yf = float(y)
    if lo is not None:
        yf = max(yf, float(lo))
    if hi is not None:
        yf = min(yf, float(hi))
    return yf


def prepare_working_universe(universe: Optional[np.ndarray], d: int, dtype: np.dtype | type | str) -> tuple[np.ndarray, dict[str, Any]]:
    U = ensure_universe(universe, d)
    dt = _dtype(dtype)
    if not _is_float_dtype(dt):
        raise TypeError("Alacarte currently requires a floating output dtype")
    work = np.empty_like(U, dtype=np.float64)
    for k in range(int(d)):
        L = _ceil_to_dtype_scalar(float(U[k, 0]), dt)
        H = _floor_to_dtype_scalar(float(U[k, 1]), dt)
        if not (L < H):
            raise ValueError("finite dtype working universe is degenerate")
        work[k] = [L, H]
    return work, {"original_universe": U.tolist(), "working_universe": work.tolist(), "dtype": str(dt)}


def outward_project_to_dtype(lower: np.ndarray, upper: np.ndarray, universe: np.ndarray, dtype: np.dtype | type | str) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Directed outward projection.  Collapse is treated as a numerical error."""
    dt = _dtype(dtype)
    lo64 = np.asarray(lower, dtype=np.float64)
    hi64 = np.asarray(upper, dtype=np.float64)
    U = np.asarray(universe, dtype=np.float64)
    if lo64.shape != hi64.shape or lo64.shape[-1] != U.shape[0]:
        raise ValueError("lower/upper shape is inconsistent with universe")
    if not np.all(np.isfinite(lo64)) or not np.all(np.isfinite(hi64)):
        raise FloatingPointError("non-finite coordinates before dtype projection")
    if not np.all(lo64 < hi64):
        raise FloatingPointError("non-positive real interval before dtype projection")

    lo = lo64.astype(dt).astype(np.float64)
    hi = hi64.astype(dt).astype(np.float64)
    lo_down = lo > lo64
    hi_up = hi < hi64
    if np.any(lo_down):
        lo[lo_down] = np.nextafter(lo[lo_down].astype(dt), np.array(-np.inf, dtype=dt), dtype=dt).astype(np.float64)
    if np.any(hi_up):
        hi[hi_up] = np.nextafter(hi[hi_up].astype(dt), np.array(np.inf, dtype=dt), dtype=dt).astype(np.float64)
    lo = np.maximum(lo, U[:, 0])
    hi = np.minimum(hi, U[:, 1])
    if not np.all(lo < hi):
        raise FloatingPointError("outward dtype projection collapsed at least one interval")
    proj_lo = lo.astype(dt)
    proj_hi = hi.astype(dt)
    span = np.maximum(hi64 - lo64, np.finfo(np.float64).tiny)
    expansion = np.maximum(0.0, (hi - lo) - (hi64 - lo64)) / span
    stats = {
        "lower_adjusted": int(np.count_nonzero(lo_down)),
        "upper_adjusted": int(np.count_nonzero(hi_up)),
        "max_relative_length_expansion": float(np.max(expansion)) if expansion.size else 0.0,
        "mean_relative_length_expansion": float(np.mean(expansion)) if expansion.size else 0.0,
        "projection_failures": 0,
    }
    return proj_lo, proj_hi, stats


def _numeric_guards(dtype: np.dtype | type | str = np.float64, epsilon_v: float | None = None, epsilon_lambda: float | None = None) -> tuple[float, float, dict[str, Any]]:
    finfo = np.finfo(_dtype(dtype))
    requested_epsilon_v = epsilon_v
    requested_epsilon_lambda = epsilon_lambda
    eps_v = float(epsilon_v) if epsilon_v is not None else max(1e-12, 16.0 * float(finfo.tiny))
    eps_l = float(epsilon_lambda) if epsilon_lambda is not None else max(1e-12, 16.0 * float(finfo.eps) / 2.0)
    if not (eps_v > 0.0 and math.isfinite(math.log(eps_v))):
        raise ValueError("epsilon_v must be positive and finite")
    if not (0.0 < eps_l < 0.5):
        raise ValueError("epsilon_lambda must be in (0, 1/2)")
    one_minus = float(np.array(1.0 - eps_l, dtype=_dtype(dtype)).item())
    if not (one_minus < 1.0 and 1.0 - one_minus > 0.0):
        raise ValueError("epsilon_lambda is too small for the requested internal dtype")
    if not (1.0 - one_minus > 0.0):
        raise ValueError("epsilon_lambda does not leave positive headroom below one")
    return eps_v, eps_l, {
        "epsilon_v": eps_v,
        "epsilon_lambda": eps_l,
        "internal_float": str(_dtype(dtype)),
        "unit_roundoff": float(finfo.eps) / 2.0,
        "tiny": float(finfo.tiny),
        "requested_epsilon_v": None if requested_epsilon_v is None else float(requested_epsilon_v),
        "requested_epsilon_lambda": None if requested_epsilon_lambda is None else float(requested_epsilon_lambda),
        "epsilon_v_defaulted": requested_epsilon_v is None,
        "epsilon_lambda_defaulted": requested_epsilon_lambda is None,
        "one_minus_epsilon_lambda_internal": one_minus,
        "numeric_guard_version": "2026-07-08",
    }


def _phi(t: float) -> float:
    return math.exp(-0.5 * t * t) / math.sqrt(2.0 * math.pi)


def _Phi(t: float) -> float:
    return 0.5 * (1.0 + math.erf(t / math.sqrt(2.0)))


def sample_log_volume_multipliers(n: int, dist: VolumeDist, rng: np.random.Generator, cv: float = 0.25, epsilon_v: float = 1e-12) -> np.ndarray:
    if dist == "fixed":
        return np.zeros(int(n), dtype=np.float64)
    if dist == "exponential":
        # Generator.random returns values in [0,1); move off both endpoints.
        U = np.clip(rng.random(int(n), dtype=np.float64), np.nextafter(0.0, 1.0), np.nextafter(1.0, 0.0))
        return np.log(-np.log1p(-U))
    if dist == "lognormal":
        if cv <= 0:
            return np.zeros(int(n), dtype=np.float64)
        sigma2 = math.log1p(float(cv) * float(cv))
        return -0.5 * sigma2 + math.sqrt(sigma2) * rng.standard_normal(int(n))
    if dist == "normal":
        if cv <= 0:
            return np.zeros(int(n), dtype=np.float64)
        Y = 1.0 + float(cv) * rng.standard_normal(int(n))
        Yt = np.maximum(Y, float(epsilon_v))
        t = (float(epsilon_v) - 1.0) / float(cv)
        kappa = (1.0 - _Phi(t)) + float(cv) * _phi(t) + float(epsilon_v) * _Phi(t)
        if not (kappa > 0.0 and math.isfinite(math.log(kappa))):
            raise FloatingPointError("normal clipped mean normalization failed")
        return np.log(Yt) - math.log(kappa)
    raise ValueError(f"unknown volume_dist {dist}")


def sample_volumes(n: int, mean_vol: float, dist: VolumeDist, rng: np.random.Generator, cv: float = 0.25) -> np.ndarray:
    logZ = sample_log_volume_multipliers(n, dist, rng, cv=cv)
    return float(mean_vol) * np.exp(logZ)


def sample_shape_log_factors(n: int, d: int, shape_sigma: float, rng: np.random.Generator) -> np.ndarray:
    if shape_sigma <= 0:
        return np.zeros((int(n), int(d)), dtype=np.float64)
    z = float(shape_sigma) * rng.standard_normal((int(n), int(d)))
    return z - z.mean(axis=1, keepdims=True)


def sample_shape_factors(n: int, d: int, shape_sigma: float, rng: np.random.Generator) -> np.ndarray:
    return np.exp(sample_shape_log_factors(n, d, shape_sigma, rng))


def sample_length_ratios(
    n: int,
    d: int,
    coverage: float,
    cardinality: int,
    volume_dist: VolumeDist,
    volume_cv: float,
    shape_sigma: float,
    rng: np.random.Generator,
    *,
    epsilon_v: float = 1e-12,
    epsilon_lambda: float = 1e-12,
) -> tuple[np.ndarray, dict[str, Any]]:
    if int(n) <= 0 or int(d) <= 0 or int(cardinality) <= 0:
        raise ValueError("n, d, and cardinality must be positive")
    if not (coverage > 0.0 and math.isfinite(float(coverage))):
        raise FloatingPointError("positive finite coverage is required")
    logZ = sample_log_volume_multipliers(int(n), volume_dist, rng, cv=volume_cv, epsilon_v=epsilon_v)
    h = sample_shape_log_factors(int(n), int(d), shape_sigma, rng)
    log_mean_a = math.log(float(coverage)) - math.log(float(cardinality))
    log_rho0 = ((log_mean_a + logZ) / float(d))[:, None] + h
    if not np.all(np.isfinite(log_rho0)):
        raise FloatingPointError("non-finite log length ratio")
    log_cap = math.log1p(-float(epsilon_lambda))
    min_log = math.log(np.finfo(np.float64).tiny)
    if np.any(log_rho0 < min_log):
        raise FloatingPointError("coverage too small to generate positive float64 lengths")
    clipped = log_rho0 >= log_cap
    rho = np.where(clipped, 1.0 - float(epsilon_lambda), np.exp(log_rho0))
    if not np.all((rho > 0.0) & (rho <= 1.0 - float(epsilon_lambda) + 1e-15)):
        raise FloatingPointError("invalid length ratios")
    return rho, {"length_clip_fraction": float(np.mean(clipped)) if clipped.size else 0.0}


def sample_lengths_from_mean(mean_vol: float, d: int, shape_sigma: float, rng: np.random.Generator) -> np.ndarray:
    n = 1 if np.isscalar(mean_vol) else len(mean_vol)  # legacy helper
    rho, _ = sample_length_ratios(n, d, float(mean_vol) * n, n, "fixed", 0.0, shape_sigma, rng)
    return rho


def interval_overlap_prob(a: np.ndarray | float, b: np.ndarray | float, W: float) -> np.ndarray:
    if not (W > 0 and math.isfinite(float(W))):
        raise ValueError("W must be positive and finite")
    aa = np.asarray(a, dtype=np.float64)
    bb = np.asarray(b, dtype=np.float64)
    aa, bb = np.broadcast_arrays(np.clip(aa, 0.0, float(W)), np.clip(bb, 0.0, float(W)))
    p = np.zeros_like(aa, dtype=np.float64)
    pos = (aa > 0.0) & (bb > 0.0)
    full = pos & ((aa >= W) | (bb >= W) | (aa + bb >= W))
    p[full] = 1.0
    core = pos & ~full
    if np.any(core):
        num = (float(W) - aa[core] - bb[core]) ** 2
        den = (float(W) - aa[core]) * (float(W) - bb[core])
        p[core] = 1.0 - num / den
    return np.clip(p, 0.0, 1.0)


def _build_intervals_from_rho(rho: np.ndarray, xi: np.ndarray, universe: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    U = np.asarray(universe, dtype=np.float64)
    spans = U[:, 1] - U[:, 0]
    lower = U[:, 0] + xi * (1.0 - rho) * spans
    upper = lower + rho * spans
    return lower, upper


def _estimate_pair_samples(
    nR: int,
    nS: int,
    d: int,
    universe: np.ndarray,
    coverage: float,
    volume_dist: VolumeDist,
    volume_cv: float,
    shape_sigma: float,
    M: int,
    seed: int,
    estimator: Estimator,
    dtype: np.dtype | type | str,
) -> tuple[np.ndarray, str, dict[str, Any]]:
    if M < 1:
        raise ValueError("M must be positive")
    dt = _dtype(dtype)
    eps_v, eps_l, guard_meta = _numeric_guards(np.float64)
    rngR = np.random.default_rng(_derive_seed(seed, estimator, "lengths_R"))
    rngS = np.random.default_rng(_derive_seed(seed, estimator, "lengths_S"))
    rhoR, metaR = sample_length_ratios(M, d, coverage, nR, volume_dist, volume_cv, shape_sigma, rngR, epsilon_v=eps_v, epsilon_lambda=eps_l)
    rhoS, metaS = sample_length_ratios(M, d, coverage, nS, volume_dist, volume_cv, shape_sigma, rngS, epsilon_v=eps_v, epsilon_lambda=eps_l)
    U = np.asarray(universe, dtype=np.float64)
    spans = U[:, 1] - U[:, 0]
    if estimator == "analytic":
        q = np.ones(int(M), dtype=np.float64)
        for k in range(int(d)):
            q *= interval_overlap_prob(spans[k] * rhoR[:, k], spans[k] * rhoS[:, k], float(spans[k]))
        return np.clip(q, 0.0, 1.0), "bounded", {"length_clip_fraction": float((metaR["length_clip_fraction"] + metaS["length_clip_fraction"]) / 2.0), "projection_expansion_stats": None, "dtype_projection_failures": 0, "numeric_guards": guard_meta, "random_streams": {"lengths_R": f"{estimator}:lengths_R", "lengths_S": f"{estimator}:lengths_S"}}
    if estimator == "represented":
        rng_pos_R = np.random.default_rng(_derive_seed(seed, estimator, "position_R"))
        rng_pos_S = np.random.default_rng(_derive_seed(seed, estimator, "position_S"))
        loR64, hiR64 = _build_intervals_from_rho(rhoR, rng_pos_R.random((int(M), int(d))), U)
        loS64, hiS64 = _build_intervals_from_rho(rhoS, rng_pos_S.random((int(M), int(d))), U)
        loR, hiR, metaPR = outward_project_to_dtype(loR64, hiR64, U, dt)
        loS, hiS, metaPS = outward_project_to_dtype(loS64, hiS64, U, dt)
        hit = np.all((loR.astype(np.float64) < hiS.astype(np.float64)) & (loS.astype(np.float64) < hiR.astype(np.float64)), axis=1)
        proj_stats = {
            "R": metaPR,
            "S": metaPS,
            "max_relative_length_expansion": float(max(metaPR.get("max_relative_length_expansion", 0.0), metaPS.get("max_relative_length_expansion", 0.0))),
            "mean_relative_length_expansion": float((metaPR.get("mean_relative_length_expansion", 0.0) + metaPS.get("mean_relative_length_expansion", 0.0)) / 2.0),
        }
        return hit.astype(np.float64), "bernoulli", {"length_clip_fraction": float((metaR["length_clip_fraction"] + metaS["length_clip_fraction"]) / 2.0), "projection_expansion_stats": proj_stats, "dtype_projection_failures": 0, "numeric_guards": guard_meta, "random_streams": {"lengths_R": f"{estimator}:lengths_R", "lengths_S": f"{estimator}:lengths_S", "position_R": f"{estimator}:position_R", "position_S": f"{estimator}:position_S"}}
    raise ValueError("estimator must be analytic or represented")


def estimate_alpha_expected(
    nR: int,
    nS: int,
    alpha_target: float,
    d: int,
    universe: np.ndarray,
    coverage: float,
    volume_dist: VolumeDist,
    volume_cv: float,
    shape_sigma: float,
    num_samples: int,
    seed: int,
) -> tuple[float, float]:
    del alpha_target
    q, _, _ = _estimate_pair_samples(nR, nS, d, universe, coverage, volume_dist, volume_cv, shape_sigma, num_samples, seed, "analytic", np.float64)
    p = float(np.mean(q))
    return float(nR * nS) / float(nR + nS) * p, p


def _clopper_pearson(x: int, n: int, eta: float) -> tuple[float, float, str]:
    if n <= 0:
        raise ValueError("n must be positive")
    alpha = float(eta)
    lo = 0.0 if x <= 0 else float(beta_dist.ppf(alpha / 2.0, x, n - x + 1))
    hi = 1.0 if x >= n else float(beta_dist.ppf(1.0 - alpha / 2.0, x + 1, n - x))
    return max(0.0, lo), min(1.0, hi), "binomial"


def certify_alpha_samples(q: np.ndarray, nR: int, nS: int, eta: float, confidence_method: ConfidenceMethod, sample_family: str) -> dict[str, Any]:
    x = np.asarray(q, dtype=np.float64)
    if x.ndim != 1 or x.size < 1 or not np.all(np.isfinite(x)):
        raise ValueError("certificate samples must be a finite one-dimensional array")
    if not (0.0 < float(eta) < 1.0):
        raise ValueError("eta must be in (0,1)")
    clipped = int(np.count_nonzero((x < 0.0) | (x > 1.0)))
    x = np.clip(x, 0.0, 1.0)
    m = int(x.size)
    p_hat = float(np.mean(x))
    se_p = float(np.std(x, ddof=1) / math.sqrt(m)) if m >= 2 else 0.0
    requested_method: str = str(confidence_method)
    method: str = requested_method
    method_fallback_reason: str | None = None
    if method == "auto":
        method = "binomial" if sample_family == "bernoulli" else "empirical_bernstein"
    if method == "binomial" and sample_family != "bernoulli":
        method_fallback_reason = "requested_binomial_requires_bernoulli_samples; used empirical_bernstein bounded-family certificate"
        method = "empirical_bernstein"
    if method not in {"binomial", "empirical_bernstein", "hoeffding"}:
        raise ValueError(f"unknown confidence_method {confidence_method!r}")
    if method == "binomial":
        successes = int(round(float(np.sum(x))))
        p_lo, p_hi, method = _clopper_pearson(successes, m, eta)
    elif method == "empirical_bernstein":
        if m < 2:
            method_fallback_reason = method_fallback_reason or "empirical_bernstein_requires_at_least_two_samples; used hoeffding"
            method = "hoeffding"
        else:
            s2 = float(np.var(x, ddof=1))
            rad = math.sqrt(2.0 * s2 * math.log(4.0 / eta) / m) + 7.0 * math.log(4.0 / eta) / (3.0 * (m - 1))
            p_lo, p_hi = max(0.0, p_hat - rad), min(1.0, p_hat + rad)
    if method == "hoeffding":
        rad = math.sqrt(math.log(2.0 / eta) / (2.0 * m))
        p_lo, p_hi = max(0.0, p_hat - rad), min(1.0, p_hat + rad)
    scale = float(nR * nS) / float(nR + nS)
    return {
        "p_est": p_hat,
        "p_se": se_p,
        "alpha_est": scale * p_hat,
        "alpha_se": scale * se_p,
        "p_interval": [float(p_lo), float(p_hi)],
        "alpha_interval": [float(scale * p_lo), float(scale * p_hi)],
        "method": method,
        "requested_method": requested_method,
        "actual_method": method,
        "method_changed": bool(requested_method != "auto" and method != requested_method),
        "method_change_reason": method_fallback_reason,
        "method_fallback_reason": method_fallback_reason,
        "sample_count": m,
        "sample_family": sample_family,
        "eta": float(eta),
        "clipped_samples": clipped,
    }


def _classify_interval(interval: list[float], target_interval: list[float]) -> str:
    L, U = float(interval[0]), float(interval[1])
    T0, T1 = float(target_interval[0]), float(target_interval[1])
    if T0 <= L and U <= T1:
        return "accepted"
    if U < T0:
        return "certified_low"
    if L > T1:
        return "certified_high"
    return "unresolved"


class ConfidenceLedger:
    def __init__(self, delta: float, report_semantics: str, realized_validation: str = "none", realized_trials: int = 1):
        if not (0.0 < float(delta) < 1.0):
            raise ValueError("delta must be in (0,1)")
        self.delta = float(delta)
        self.floor_pool = 0.1 * self.delta if report_semantics == "represented_expected" else 0.0
        self.realized_pool = 0.2 * self.delta if realized_validation == "sample" else 0.0
        self.expected_pool = self.delta - self.floor_pool - self.realized_pool
        self.expected_index = 0
        self.realized_index = 0
        self.realized_trials = max(1, int(realized_trials))
        self.entries: list[dict[str, Any]] = []

    def next_expected_eta(self) -> float:
        i = self.expected_index
        self.expected_index += 1
        return self.expected_pool / float((i + 1) * (i + 2))

    def floor_eta(self) -> float:
        return self.floor_pool if self.floor_pool > 0.0 else self.next_expected_eta()

    def realized_eta(self) -> float:
        if self.realized_pool <= 0.0:
            return self.next_expected_eta()
        # Realized validation may be adaptive: a trial can consume several CP
        # looks if the pair-sampling budget is doubled.  Spend the realized pool
        # through a summable anytime schedule instead of pre-allocating exactly
        # one eta per nominal trial.
        i = self.realized_index
        self.realized_index += 1
        return self.realized_pool / float((i + 1) * (i + 2))

    def commit(self, entry: dict[str, Any]) -> None:
        self.entries.append(dict(entry, spent=True))
        spent = sum(float(e.get("eta", 0.0)) for e in self.entries if e.get("spent", True))
        if spent > self.delta * (1.0 + 1e-12):
            raise RuntimeError("confidence ledger overspent delta")

    def as_list(self) -> list[dict[str, Any]]:
        return list(self.entries)


def expected_report(
    coverage: float,
    *,
    nR: int,
    nS: int,
    d: int,
    universe: np.ndarray,
    volume_dist: VolumeDist,
    volume_cv: float,
    shape_sigma: float,
    samples: int,
    seed: int,
    report_semantics: str,
    dtype: np.dtype | type | str,
    confidence_method: ConfidenceMethod,
    eta: float,
    target_interval: Optional[list[float]] = None,
) -> dict[str, Any]:
    estimator: Estimator = "represented" if report_semantics == "represented_expected" else "analytic"
    q, family, meta = _estimate_pair_samples(nR, nS, d, universe, coverage, volume_dist, volume_cv, shape_sigma, samples, seed, estimator, dtype)
    cert = certify_alpha_samples(q, nR, nS, eta, confidence_method, family)
    decision = _classify_interval(cert["alpha_interval"], target_interval) if target_interval is not None else "reported"
    return {
        "coverage": float(coverage),
        "report_semantics": report_semantics,
        "estimator": estimator,
        "sample_family": family,
        "decision": decision,
        "target_interval": target_interval,
        **cert,
        **meta,
    }


def _ledger_entry_from_report(name: str, report: dict[str, Any]) -> dict[str, Any]:
    return {
        "name": name,
        "semantics": report.get("report_semantics"),
        "sample_family": report.get("sample_family"),
        "eta": float(report.get("eta", 0.0)),
        "sample_count": int(report.get("sample_count", 0)),
        "method": report.get("method"),
        "requested_method": report.get("requested_method"),
        "method_changed": report.get("method_changed"),
        "method_change_reason": report.get("method_change_reason"),
        "interval": report.get("alpha_interval"),
        "decision": report.get("decision"),
    }


def _next_sample_count(m: int, m_max: int) -> int:
    if m >= m_max:
        return m_max + 1
    return min(m_max, max(m + 1, int(math.ceil(m * 2.0))))


def adaptive_expected_report(
    coverage: float,
    *,
    target_interval: list[float],
    nR: int,
    nS: int,
    d: int,
    universe: np.ndarray,
    volume_dist: VolumeDist,
    volume_cv: float,
    shape_sigma: float,
    report_semantics: str,
    dtype: np.dtype | type | str,
    M_initial: int,
    M_max: int,
    confidence_method: ConfidenceMethod,
    ledger: ConfidenceLedger,
    seed: int,
    name: str,
    floor: bool = False,
) -> dict[str, Any]:
    if M_initial < 2 or M_max < M_initial:
        raise ValueError("invalid adaptive report sample bounds")
    m = int(M_initial)
    step = 0
    last: dict[str, Any] | None = None
    while m <= M_max:
        eta = ledger.floor_eta() if floor and step == 0 else ledger.next_expected_eta()
        rep = expected_report(
            coverage,
            nR=nR,
            nS=nS,
            d=d,
            universe=universe,
            volume_dist=volume_dist,
            volume_cv=volume_cv,
            shape_sigma=shape_sigma,
            samples=m,
            seed=_derive_seed(seed, name, step, m),
            report_semantics=report_semantics,
            dtype=dtype,
            confidence_method=confidence_method,
            eta=eta,
            target_interval=target_interval,
        )
        rep["report_name"] = name
        rep["adaptive_step"] = step
        rep["adaptive_sampling_mode"] = "fresh_independent_batches"
        ledger.commit(_ledger_entry_from_report(f"{name}[{step}]", rep))
        last = rep
        if rep["decision"] in {"accepted", "certified_low", "certified_high"}:
            return rep
        nxt = _next_sample_count(m, M_max)
        if nxt > M_max:
            return rep
        m = nxt
        step += 1
    assert last is not None
    return last


def _initial_coverage_guess(nR: int, nS: int, alpha_target: float, d: int, C_min: float) -> float:
    scale = float(nR * nS) / float(nR + nS)
    kappa = scale * (float(nR) ** (-1.0 / d) + float(nS) ** (-1.0 / d)) ** d
    if not (kappa > 0.0 and math.isfinite(kappa)):
        return float(C_min)
    return max(float(C_min), float(alpha_target) / kappa)


def _tune_eval(
    C: float,
    *,
    nR: int,
    nS: int,
    d: int,
    universe: np.ndarray,
    volume_dist: VolumeDist,
    volume_cv: float,
    shape_sigma: float,
    samples: int,
    seed: int,
    estimator: Estimator,
    dtype: np.dtype | type | str,
) -> dict[str, Any]:
    q, fam, _ = _estimate_pair_samples(nR, nS, d, universe, C, volume_dist, volume_cv, shape_sigma, samples, seed, estimator, dtype)
    p = float(np.mean(q))
    se = float(np.std(q, ddof=1) / math.sqrt(len(q))) if len(q) >= 2 else 0.0
    scale = float(nR * nS) / float(nR + nS)
    return {"coverage": float(C), "alpha_est": scale * p, "p_est": p, "alpha_se": scale * se, "search_estimator": estimator, "sample_family": fam}


def solve_coverage_for_alpha_semantic(
    *,
    nR: int,
    nS: int,
    alpha_target: float,
    d: int,
    universe: np.ndarray,
    volume_dist: VolumeDist,
    volume_cv: float,
    shape_sigma: float,
    tune_samples: int,
    report_samples: int,
    report_samples_max: int,
    seed: int,
    tau: float,
    max_iter: int,
    C_min: float,
    delta: float,
    search_estimator: Estimator,
    report_semantics: str,
    dtype: np.dtype | type | str = np.float32,
    confidence_method: ConfidenceMethod = "auto",
    bracket_max_expand: int | None = None,
    bracket_max_expansions: int | None = None,
    realized_validation: str = "none",
    realized_trials: int = 1,
    confidence_ledger: ConfidenceLedger | None = None,
    **_: Any,
) -> dict[str, Any]:
    """Certified monotone coverage search with feasible-domain clipping.

    Search decisions use the requested target interval intersected with
    [0, alpha_max].  Near zero and near alpha_max the missing bracket side is a
    virtual feasible-domain boundary, so the solver no longer fails merely
    because certified_low/certified_high cannot exist there.
    """
    if nR <= 0 or nS <= 0 or d <= 0:
        raise ValueError("nR, nS, and d must be positive")
    alpha_max = float(nR * nS) / float(nR + nS)
    if not (0.0 <= float(alpha_target) <= alpha_max):
        raise ValueError("alpha_target outside feasible range")
    B_max = int(bracket_max_expand if bracket_max_expand is not None else (bracket_max_expansions if bracket_max_expansions is not None else 80))
    raw_target_interval = [float((1.0 - tau) * alpha_target), float((1.0 + tau) * alpha_target)]
    target_interval = [max(0.0, raw_target_interval[0]), min(alpha_max, raw_target_interval[1])]
    clipped = target_interval != raw_target_interval
    need_low = target_interval[0] > 0.0
    need_high = target_interval[1] < alpha_max
    ledger = confidence_ledger if confidence_ledger is not None else ConfidenceLedger(delta, report_semantics, realized_validation=realized_validation, realized_trials=realized_trials)
    tune_history: list[dict[str, Any]] = []
    reports: list[dict[str, Any]] = []
    best_tune: dict[str, Any] | None = None
    floor_report: dict[str, Any] | None = None
    lo: float | None = None
    hi: float | None = None
    lo_report: dict[str, Any] | None = None
    hi_report: dict[str, Any] | None = None

    def bracket_mode() -> str:
        if not need_low and need_high:
            return "one_sided_lower_feasible_boundary"
        if need_low and not need_high:
            return "one_sided_upper_feasible_boundary"
        if not need_low and not need_high:
            return "both_feasible_boundaries"
        return "two_sided_certified_bracket"

    def pack(status: str, *, coverage: float | None, candidate_coverage: float | None, final_report: Any, certified_bracket: Any, error: str | None = None) -> dict[str, Any]:
        out = {
            "status": status,
            "coverage": coverage,
            "candidate_coverage": candidate_coverage,
            "final_report": final_report,
            "tune_history": tune_history,
            "report_decisions": reports,
            "represented_floor_report": floor_report,
            "confidence_ledger": ledger.as_list(),
            "target_interval": target_interval,
            "raw_target_interval": raw_target_interval,
            "requested_target_interval": raw_target_interval,
            "effective_target_interval": target_interval,
            "target_interval_clipped_to_feasible_domain": clipped,
            "target_interval_clipped_to_feasible_density": clipped,
            "feasible_density_interval": [0.0, alpha_max],
            "alpha_max": alpha_max,
            "one_sided_search": {"low_side_virtual": not need_low, "high_side_virtual": not need_high},
            "bracket_mode": bracket_mode(),
            "certified_bracket": certified_bracket,
        }
        if error is not None:
            out["error"] = error
        return out

    if target_interval[0] > target_interval[1]:
        return pack("infeasible_target_interval", coverage=None, candidate_coverage=None, final_report=None, certified_bracket=None, error="target interval is disjoint from [0, alpha_max]")

    def record_tune(C: float, phase: str) -> None:
        nonlocal best_tune
        try:
            rec = _tune_eval(C, nR=nR, nS=nS, d=d, universe=universe, volume_dist=volume_dist, volume_cv=volume_cv, shape_sigma=shape_sigma, samples=tune_samples, seed=_derive_seed(seed, "tune", phase), estimator=search_estimator, dtype=dtype)
            rec["phase"] = phase
            tune_history.append(rec)
            if best_tune is None or abs(rec["alpha_est"] - alpha_target) < abs(best_tune["alpha_est"] - alpha_target):
                best_tune = rec
        except Exception as exc:
            tune_history.append({"coverage": float(C), "phase": phase, "search_estimator": search_estimator, "error": str(exc)})

    def report_decision(C: float, name: str, floor: bool = False) -> dict[str, Any]:
        rep = adaptive_expected_report(C, target_interval=target_interval, nR=nR, nS=nS, d=d, universe=universe, volume_dist=volume_dist, volume_cv=volume_cv, shape_sigma=shape_sigma, report_semantics=report_semantics, dtype=dtype, M_initial=report_samples, M_max=report_samples_max, confidence_method=confidence_method, ledger=ledger, seed=_derive_seed(seed, "report", name, len(reports)), name=name, floor=floor)
        rep["requested_target_interval"] = raw_target_interval
        rep["target_interval_clipped_to_feasible_density"] = clipped
        reports.append(rep)
        return rep

    try:
        if report_semantics == "represented_expected":
            record_tune(C_min, "represented_floor")
            floor_report = report_decision(C_min, "represented_floor_report", floor=True)
            if floor_report["decision"] == "accepted":
                return pack("ok", coverage=float(C_min), candidate_coverage=float(C_min), final_report=floor_report, certified_bracket=None)
            if floor_report["decision"] == "certified_high":
                return pack("infeasible_represented_floor", coverage=None, candidate_coverage=float(C_min), final_report=floor_report, certified_bracket={"lo": None, "hi": float(C_min)})
            if floor_report["decision"] == "unresolved" and need_low:
                return pack("sample_budget_insufficient", coverage=None, candidate_coverage=float(C_min), final_report=floor_report, certified_bracket=None)
            lo = float(C_min if need_low else 0.0)
            lo_report = floor_report
        else:
            if need_low:
                lo = float(C_min)
                for shrink in range(B_max + 1):
                    phase = "real_left" if shrink == 0 else f"real_left_shrink_{shrink}"
                    record_tune(lo, phase)
                    lo_report = report_decision(lo, phase)
                    if lo_report["decision"] == "accepted":
                        return pack("ok", coverage=lo, candidate_coverage=lo, final_report=lo_report, certified_bracket=None)
                    if lo_report["decision"] == "certified_low":
                        break
                    if lo_report["decision"] == "unresolved":
                        return pack("sample_budget_insufficient", coverage=None, candidate_coverage=lo, final_report=lo_report, certified_bracket=None)
                    nxt = lo / 2.0
                    if not (nxt > 0.0 and math.isfinite(nxt)) or nxt == lo:
                        return pack("numerical_range_error", coverage=None, candidate_coverage=lo, final_report=lo_report, certified_bracket=None, error="could not shrink real_expected numerical left endpoint")
                    lo = nxt
                else:
                    return pack("bracket_failed", coverage=None, candidate_coverage=lo, final_report=lo_report, certified_bracket=None, error="could not obtain a certified low real_expected left endpoint")
            else:
                lo = 0.0
                record_tune(C_min, "real_virtual_floor")
                lo_report = report_decision(C_min, "real_virtual_floor")
                if lo_report["decision"] == "accepted":
                    return pack("ok", coverage=float(C_min), candidate_coverage=float(C_min), final_report=lo_report, certified_bracket=None)
                if lo_report["decision"] == "certified_high":
                    hi = float(C_min)
                    hi_report = lo_report

        if hi is None:
            C = max(_initial_coverage_guess(nR, nS, alpha_target, d, C_min), (lo * 2.0 if lo and lo > 0 else C_min))
            for b in range(B_max):
                record_tune(C, f"bracket_expand_{b}")
                rep = report_decision(C, "bracket_high")
                if rep["decision"] == "accepted":
                    return pack("ok", coverage=float(C), candidate_coverage=float(C), final_report=rep, certified_bracket={"lo": lo, "hi": hi})
                if rep["decision"] == "certified_high":
                    if not need_high:
                        return pack("numerical_range_error", coverage=None, candidate_coverage=float(C), final_report=rep, certified_bracket={"lo": lo, "hi": float(C)}, error="certified high above feasible upper target")
                    hi = float(C); hi_report = rep; break
                if rep["decision"] == "certified_low":
                    lo = float(C); lo_report = rep; C *= 2.0
                    if not math.isfinite(C):
                        return pack("numerical_range_error", coverage=None, candidate_coverage=lo, final_report=rep, certified_bracket={"lo": lo, "hi": None}, error="coverage overflow while expanding bracket")
                    continue
                if not need_high:
                    C *= 2.0
                    if not math.isfinite(C):
                        return pack("numerical_range_error", coverage=None, candidate_coverage=None, final_report=rep, certified_bracket={"lo": lo, "hi": hi}, error="coverage overflow during one-sided search")
                    continue
                return pack("sample_budget_insufficient", coverage=None, candidate_coverage=float(C), final_report=rep, certified_bracket={"lo": lo, "hi": hi})
            else:
                cand = float(best_tune["coverage"]) if best_tune else float(C)
                return pack("coverage_resolution_insufficient" if not need_high else "bracket_failed", coverage=None, candidate_coverage=cand, final_report=lo_report, certified_bracket={"lo": lo, "hi": None})

        if not need_high:
            return pack("numerical_range_error", coverage=None, candidate_coverage=hi, final_report=hi_report, certified_bracket={"lo": lo, "hi": hi}, error="unexpected high bracket at alpha_max boundary")
        for it in range(int(max_iter)):
            mid = math.exp(0.5 * (math.log(lo) + math.log(hi))) if lo is not None and lo > 0.0 else hi / 2.0
            record_tune(mid, f"semantic_bisection_{it}")
            rep = report_decision(mid, "semantic_bisection")
            if rep["decision"] == "accepted":
                return pack("ok", coverage=float(mid), candidate_coverage=float(mid), final_report=rep, certified_bracket={"lo": lo, "hi": hi})
            if rep["decision"] == "certified_low":
                lo = float(mid); lo_report = rep; continue
            if rep["decision"] == "certified_high":
                hi = float(mid); hi_report = rep; continue
            return pack("sample_budget_insufficient", coverage=None, candidate_coverage=float(mid), final_report=rep, certified_bracket={"lo": lo, "hi": hi})
        cand = float(best_tune["coverage"]) if best_tune else (math.exp(0.5 * (math.log(lo) + math.log(hi))) if lo and lo > 0.0 else hi / 2.0)
        return pack("coverage_resolution_insufficient", coverage=None, candidate_coverage=cand, final_report={"lo_report": lo_report, "hi_report": hi_report}, certified_bracket={"lo": lo, "hi": hi})
    except FloatingPointError as exc:
        return pack("numerical_range_error", coverage=None, candidate_coverage=None, final_report=None, certified_bracket={"lo": lo, "hi": hi}, error=str(exc))


def solve_coverage_for_alpha(
    nR: int,
    nS: int,
    alpha_target: float,
    *,
    d: int = 2,
    universe: Optional[np.ndarray] = None,
    volume_dist: VolumeDist = "fixed",
    volume_cv: float = 0.25,
    shape_sigma: float = 0.0,
    num_samples: int = 200_000,
    seed: int = 0,
    tol_rel: float = 0.02,
    max_iter: int = 30,
    C_min: float = 1e-12,
) -> Tuple[float, List[Dict[str, float]]]:
    if nR <= 0 or nS <= 0 or d < 1:
        raise ValueError("nR, nS and d must be positive")
    alpha_max = float(nR * nS) / float(nR + nS)
    if alpha_target < 0 or alpha_target > alpha_max:
        raise ValueError("alpha_target outside feasible range")
    if alpha_target == 0:
        return 0.0, [{"coverage": 0.0, "alpha_est": 0.0, "p_est": 0.0}]
    U = ensure_universe(universe, d)
    def eval_alpha(C: float) -> tuple[float, float]:
        return estimate_alpha_expected(nR, nS, alpha_target, d, U, C, volume_dist, volume_cv, shape_sigma, num_samples, seed)
    C = _initial_coverage_guess(nR, nS, alpha_target, d, C_min)
    a, p = eval_alpha(C)
    hist: list[dict[str, float]] = [{"coverage": float(C), "alpha_est": float(a), "p_est": float(p)}]
    lo, hi = C_min, C
    if a < alpha_target:
        lo = C
        for _ in range(80):
            hi *= 2.0
            a, p = eval_alpha(hi)
            hist.append({"coverage": float(hi), "alpha_est": float(a), "p_est": float(p)})
            if a >= alpha_target:
                break
            lo = hi
    for _ in range(max_iter):
        mid = math.exp(0.5 * (math.log(max(lo, C_min)) + math.log(hi)))
        a, p = eval_alpha(mid)
        hist.append({"coverage": float(mid), "alpha_est": float(a), "p_est": float(p)})
        if abs(a - alpha_target) <= tol_rel * alpha_target:
            return mid, hist
        if a < alpha_target:
            lo = mid
        else:
            hi = mid
    best = min(hist, key=lambda h: abs(h["alpha_est"] - alpha_target))
    return float(best["coverage"]), hist


def generate_boxset(n: int, *, d: int = 2, universe: Optional[np.ndarray] = None, coverage: float = 1.0, volume_dist: VolumeDist = "fixed", volume_cv: float = 0.25, shape_sigma: float = 0.0, seed: int = 0, dtype: np.dtype = np.float32) -> BoxSet:
    U, _ = prepare_working_universe(universe, d, dtype)
    eps_v, eps_l, _ = _numeric_guards(np.float64)
    rng_len = np.random.default_rng(_derive_seed(seed, "generate_boxset", "lengths"))
    rng_pos = np.random.default_rng(_derive_seed(seed, "generate_boxset", "position"))
    rho, _ = sample_length_ratios(int(n), int(d), float(coverage), int(n), volume_dist, volume_cv, shape_sigma, rng_len, epsilon_v=eps_v, epsilon_lambda=eps_l)
    lo64, hi64 = _build_intervals_from_rho(rho, rng_pos.random((int(n), int(d))), U)
    lo, hi, _ = outward_project_to_dtype(lo64, hi64, U, dtype)
    return BoxSet(lo, hi, U.astype(_dtype(dtype)))


def generate_disjoint_empty_join_boxsets(nR: int, nS: int, *, d: int = 2, universe: Optional[np.ndarray] = None, seed: int = 0, dtype: np.dtype = np.float32) -> Tuple[BoxSet, BoxSet]:
    del seed
    U, _ = prepare_working_universe(universe, d, dtype)
    dt = _dtype(dtype)
    split_dim = None
    split = None
    for k in range(int(d)):
        L = np.array(U[k, 0], dtype=dt)
        H = np.array(U[k, 1], dtype=dt)
        cand = np.array(0.5 * (float(L) + float(H)), dtype=dt)
        if not (float(L) < float(cand) < float(H)):
            cand = np.nextafter(L, H, dtype=dt)
        if float(L) < float(cand) < float(H):
            split_dim, split = k, cand
            break
    if split_dim is None or split is None:
        raise ValueError("could not find an interior dtype split point for alpha=0")
    rlo = np.broadcast_to(U[:, 0].astype(dt), (int(nR), int(d))).copy()
    rhi = np.broadcast_to(U[:, 1].astype(dt), (int(nR), int(d))).copy()
    slo = np.broadcast_to(U[:, 0].astype(dt), (int(nS), int(d))).copy()
    shi = np.broadcast_to(U[:, 1].astype(dt), (int(nS), int(d))).copy()
    rhi[:, split_dim] = split
    slo[:, split_dim] = split
    if not (np.all(rlo < rhi) and np.all(slo < shi)):
        raise FloatingPointError("endpoint zero construction produced degenerate boxes")
    return BoxSet(rlo, rhi, U.astype(dt)), BoxSet(slo, shi, U.astype(dt))


def generate_full_join_boxsets(nR: int, nS: int, *, d: int = 2, universe: Optional[np.ndarray] = None, dtype: np.dtype = np.float32) -> tuple[BoxSet, BoxSet]:
    U, _ = prepare_working_universe(universe, d, dtype)
    dt = _dtype(dtype)
    def full(n: int) -> BoxSet:
        lo = np.broadcast_to(U[:, 0].astype(dt), (int(n), int(d))).copy()
        hi = np.broadcast_to(U[:, 1].astype(dt), (int(n), int(d))).copy()
        return BoxSet(lo, hi, U.astype(dt))
    return full(nR), full(nS)


def _resolve_report_semantics(report_semantics: ReportSemantics, dtype: np.dtype | type | str) -> str:
    if report_semantics == "auto":
        return "represented_expected" if _is_float_dtype(dtype) else "real_expected"
    if report_semantics not in {"real_expected", "represented_expected"}:
        raise ValueError("report_semantics must be auto, real_expected, or represented_expected")
    return str(report_semantics)


def _estimator_for_semantics(semantics: str) -> Estimator:
    return "represented" if semantics == "represented_expected" else "analytic"


def _extract_report_summaries(rep: Any) -> dict[str, Any]:
    if isinstance(rep, dict) and "alpha_interval" in rep:
        return {
            "alpha_expected_est": rep.get("alpha_est"),
            "alpha_expected_se": rep.get("alpha_se"),
            "alpha_cert_interval": rep.get("alpha_interval"),
            "pair_intersection_prob_est": rep.get("p_est"),
            "confidence_method": rep.get("method"),
            "requested_confidence_method": rep.get("requested_method"),
            "actual_confidence_method": rep.get("actual_method", rep.get("method")),
            "confidence_method_fallback_reason": rep.get("method_fallback_reason"),
            "length_clip_fraction": float(rep.get("length_clip_fraction", 0.0) or 0.0),
            "projection_expansion_stats": rep.get("projection_expansion_stats"),
            "dtype_projection_failures": int(rep.get("dtype_projection_failures", 0) or 0),
            "numeric_guards": rep.get("numeric_guards"),
            "random_streams": rep.get("random_streams"),
        }
    return {"alpha_expected_est": None, "alpha_expected_se": None, "alpha_cert_interval": None, "pair_intersection_prob_est": None, "confidence_method": None, "requested_confidence_method": None, "actual_confidence_method": None, "confidence_method_fallback_reason": None, "length_clip_fraction": 0.0, "projection_expansion_stats": None, "dtype_projection_failures": 0, "numeric_guards": None, "random_streams": None}


def _failure_info(
    *,
    status: str,
    params: dict[str, Any],
    universe_meta: dict[str, Any],
    resolved_sem: str,
    search_estimator: str,
    report_estimator: str,
    alpha_out: float,
    target_interval: list[float],
    solver: dict[str, Any],
    reason: str | None = None,
) -> dict[str, Any]:
    final_report = solver.get("final_report")
    info = {
        "status": status,
        "coverage": solver.get("coverage"),
        "candidate_coverage": solver.get("candidate_coverage"),
        "alpha_target": float(alpha_out),
        "target_interval": target_interval,
        "requested_target_interval": solver.get("requested_target_interval", target_interval),
        "effective_target_interval": solver.get("target_interval", target_interval),
        "feasible_density_interval": solver.get("feasible_density_interval"),
        "target_interval_clipped_to_feasible_density": solver.get("target_interval_clipped_to_feasible_density", False),
        "bracket_mode": solver.get("bracket_mode"),
        "guarantee_level": "none_failure_state",
        "formal_density_certificate": False,
        "certificate_status": "failed_or_unresolved",
        "report_semantics": resolved_sem,
        "search_estimator": search_estimator,
        "report_estimator": report_estimator,
        **_extract_report_summaries(final_report),
        "dtype": params.get("dtype"),
        "working_universe": universe_meta["working_universe"],
        "original_universe": universe_meta["original_universe"],
        "tune_history": solver.get("tune_history", []),
        "report_decisions": solver.get("report_decisions", []),
        "report_info": final_report,
        "represented_floor_report": solver.get("represented_floor_report"),
        "confidence_ledger": solver.get("confidence_ledger", []),
        "certified_bracket": solver.get("certified_bracket"),
        "realized_validation": params.get("realized_validation", "none"),
        "realized_info": {"status": "not_run"},
        "params": params,
    }
    if reason:
        info["reason"] = reason
    if solver.get("error"):
        info["error"] = solver.get("error")
    return info


def _pair_sampling_details(R: BoxSet, S: BoxSet, *, num_pairs: int, seed: int) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    idxR = rng.integers(0, R.n, size=int(num_pairs), endpoint=False)
    idxS = rng.integers(0, S.n, size=int(num_pairs), endpoint=False)
    hit = np.all((R.lower[idxR].astype(np.float64) < S.upper[idxS].astype(np.float64)) & (S.lower[idxS].astype(np.float64) < R.upper[idxR].astype(np.float64)), axis=1)
    x = int(np.count_nonzero(hit))
    p = float(x) / float(num_pairs)
    scale = float(R.n * S.n) / float(R.n + S.n)
    return {"alpha_hat": scale * p, "p_hat": p, "se_hat": scale * math.sqrt(max(0.0, p * (1.0 - p)) / float(num_pairs)), "hit_count": x, "sample_count": int(num_pairs)}


def exact_join_count(R: BoxSet, S: BoxSet, block: int = 2048) -> int:
    total = 0
    for i in range(0, R.n, int(block)):
        loR = R.lower[i:i + int(block)].astype(np.float64)
        hiR = R.upper[i:i + int(block)].astype(np.float64)
        for j in range(0, S.n, int(block)):
            loS = S.lower[j:j + int(block)].astype(np.float64)
            hiS = S.upper[j:j + int(block)].astype(np.float64)
            total += int(np.count_nonzero(np.all(np.maximum(loR[:, None, :], loS[None, :, :]) < np.minimum(hiR[:, None, :], hiS[None, :, :]), axis=2)))
    return total


def validate_realized_alpha(R: BoxSet, S: BoxSet, *, alpha_target: float, tau: float, mode: RealizedValidation, P_initial: int, P_max: Optional[int], seed: int, ledger: ConfidenceLedger | None = None) -> dict[str, Any]:
    target_interval = [float((1.0 - tau) * alpha_target), float((1.0 + tau) * alpha_target)]
    scale = float(R.n * S.n) / float(R.n + S.n)
    if mode == "none":
        return {"status": "not_requested", "method": "none"}
    if mode == "exact":
        W = exact_join_count(R, S)
        alpha = float(W) / float(R.n + S.n)
        return {"status": "ok" if target_interval[0] <= alpha <= target_interval[1] else "failed", "method": "exact", "W": int(W), "alpha_inst": alpha, "target_interval": target_interval}
    if mode != "sample":
        raise ValueError("realized validation mode must be none, sample, or exact")
    Pm = int(P_max if P_max is not None else P_initial)
    P = int(P_initial)
    step = 0
    while P <= Pm:
        eta = ledger.realized_eta() if ledger is not None else 1e-6
        details = _pair_sampling_details(R, S, num_pairs=P, seed=_derive_seed(seed, "realized", step))
        p_lo, p_hi, method = _clopper_pearson(int(details["hit_count"]), P, eta)
        interval = [scale * p_lo, scale * p_hi]
        decision = _classify_interval(interval, target_interval)
        if ledger is not None:
            ledger.commit({"name": f"realized_sample_validation[{step}]", "semantics": "realized_instance", "sample_family": "bernoulli", "eta": eta, "sample_count": P, "method": method, "interval": interval, "decision": decision})
        status = "ok" if decision == "accepted" else ("failed" if decision in {"certified_low", "certified_high"} else "sample_budget_insufficient")
        out = {"status": status, "decision": decision, "method": "sample", "alpha_cert_interval": interval, "target_interval": target_interval, "eta": eta, **details}
        if status != "sample_budget_insufficient":
            return out
        nxt = _next_sample_count(P, Pm)
        if nxt > Pm:
            return out
        P = nxt
        step += 1
    raise AssertionError("unreachable realized validation loop")


def make_rectangles_R_S(
    nR: int,
    nS: int,
    alpha_out: float,
    *,
    d: int = 2,
    universe: Optional[np.ndarray] = None,
    volume_dist: VolumeDist = "fixed",
    volume_cv: float = 0.25,
    shape_sigma: float = 0.0,
    tune_samples: int = 200_000,
    tune_tol_rel: float = 0.02,
    tune_max_iter: int = 30,
    bracket_max_expand: int = 80,
    C_min: float = 1e-12,
    seed: int = 0,
    dtype: np.dtype = np.float32,
    report_semantics: ReportSemantics = "auto",
    search_estimator: Estimator = "analytic",
    confidence_method: ConfidenceMethod = "auto",
    delta: float = 1e-6,
    report_samples: Optional[int] = None,
    report_samples_max: Optional[int] = None,
    realized_validation: RealizedValidation = "none",
    realized_samples: int = 100_000,
    realized_samples_max: Optional[int] = None,
    realized_trials: int = 1,
    endpoint_mode: EndpointMode = "auto",
    endpoint_abs_tol: float = 0.0,
    debug_allow_unresolved: bool = False,
    allow_unresolved_output: Optional[bool] = None,
    # Backward-compatible aliases used by earlier scripts.
    bracket_max_expansions: Optional[int] = None,
    realized_pairs: Optional[int] = None,
    realized_pairs_max: Optional[int] = None,
    G_max: Optional[int] = None,
) -> Tuple[Optional[BoxSet], Optional[BoxSet], Dict[str, Any]]:
    if allow_unresolved_output is not None:
        debug_allow_unresolved = bool(allow_unresolved_output)
    if bracket_max_expansions is not None:
        bracket_max_expand = int(bracket_max_expansions)
    if realized_pairs is not None:
        realized_samples = int(realized_pairs)
    if realized_pairs_max is not None:
        realized_samples_max = int(realized_pairs_max)
    if G_max is not None:
        realized_trials = int(G_max)
    if nR <= 0 or nS <= 0 or d < 1:
        raise ValueError("nR, nS and d must be positive")
    if tune_samples < 2:
        raise ValueError("tune_samples must be at least 2")
    if not (0.0 < tune_tol_rel):
        raise ValueError("tune_tol_rel must be positive")
    if search_estimator not in {"analytic", "represented"}:
        raise ValueError("search_estimator must be analytic or represented")
    if realized_validation not in {"none", "sample", "exact"}:
        raise ValueError("realized_validation must be none, sample, or exact")
    endpoint_abs_tol = float(endpoint_abs_tol)
    if not (endpoint_abs_tol >= 0.0 and math.isfinite(endpoint_abs_tol)):
        raise ValueError("endpoint_abs_tol must be finite and non-negative")
    if endpoint_mode == "none":
        endpoint_mode = "internal"
    if endpoint_mode not in {"auto", "zero", "full", "internal"}:
        raise ValueError("endpoint_mode must be auto, zero, full, internal, or none")
    alpha_out_requested = float(alpha_out)
    if not math.isfinite(alpha_out_requested) or alpha_out_requested < -endpoint_abs_tol:
        raise ValueError("alpha_out must be finite and non-negative")
    alpha_max = float(nR * nS) / float(nR + nS)
    if alpha_out_requested > alpha_max + endpoint_abs_tol:
        raise ValueError(f"alpha_out={alpha_out} exceeds alpha_max={alpha_max}")
    if alpha_out_requested > alpha_max:
        alpha_out = alpha_max
    if alpha_out_requested < 0.0:
        alpha_out = 0.0
    U_work, universe_meta = prepare_working_universe(universe, d, dtype)
    dt = _dtype(dtype)
    resolved_sem = _resolve_report_semantics(report_semantics, dt)
    report_estimator = _estimator_for_semantics(resolved_sem)
    target_interval = [float((1.0 - tune_tol_rel) * alpha_out), float((1.0 + tune_tol_rel) * alpha_out)]
    M_report = int(report_samples or tune_samples)
    M_report_max = int(report_samples_max if report_samples_max is not None else M_report)
    if M_report < 2 or M_report_max < M_report:
        raise ValueError("report_samples must be >=2 and report_samples_max >= report_samples")
    params = {
        "nR": int(nR), "nS": int(nS), "d": int(d), "alpha_target": float(alpha_out), "volume_dist": volume_dist, "volume_cv": float(volume_cv), "shape_sigma": float(shape_sigma), "seed": int(seed), "dtype": str(dt), "search_estimator": search_estimator, "report_semantics": resolved_sem, "confidence_method": confidence_method, "tune_samples": int(tune_samples), "tune_tol_rel": float(tune_tol_rel), "tune_max_iter": int(tune_max_iter), "bracket_max_expand": int(bracket_max_expand), "C_min": float(C_min), "delta": float(delta), "report_samples": M_report, "report_samples_max": M_report_max, "realized_validation": realized_validation, "realized_samples": int(realized_samples), "realized_samples_max": None if realized_samples_max is None else int(realized_samples_max), "realized_trials": int(realized_trials), "endpoint_mode": endpoint_mode, "endpoint_abs_tol": endpoint_abs_tol, "debug_allow_unresolved": bool(debug_allow_unresolved), "numeric_guards": _numeric_guards(np.float64)[2],
    }

    use_zero_endpoint = endpoint_mode == "zero" or (endpoint_mode == "auto" and math.isclose(float(alpha_out), 0.0, rel_tol=0.0, abs_tol=float(endpoint_abs_tol)))
    use_full_endpoint = endpoint_mode == "full" or (endpoint_mode == "auto" and math.isclose(float(alpha_out), float(alpha_max), rel_tol=0.0, abs_tol=float(endpoint_abs_tol)))
    if endpoint_mode == "zero" and not math.isclose(float(alpha_out), 0.0, rel_tol=0.0, abs_tol=float(endpoint_abs_tol)):
        raise ValueError("endpoint_mode='zero' requires alpha_out within endpoint_abs_tol of 0")
    if endpoint_mode == "full" and not math.isclose(float(alpha_out), float(alpha_max), rel_tol=0.0, abs_tol=float(endpoint_abs_tol)):
        raise ValueError("endpoint_mode='full' requires alpha_out within endpoint_abs_tol of alpha_max")
    if use_zero_endpoint and use_full_endpoint:
        raise ValueError("endpoint tolerance matches both zero and full endpoints; reduce endpoint_abs_tol")
    if use_zero_endpoint:
        R, S = generate_disjoint_empty_join_boxsets(nR, nS, d=d, universe=U_work, seed=seed, dtype=dt)
        return R, S, {"status": "endpoint_zero", "coverage": 0.0, "alpha_target": 0.0, "requested_alpha_target": alpha_out_requested, "target_interval": [0.0, 0.0], "guarantee_level": "realized_instance_exact_endpoint", "formal_density_certificate": True, "certificate_status": "accepted", "report_semantics": resolved_sem, "search_estimator": search_estimator, "report_estimator": report_estimator, "alpha_expected_est": 0.0, "alpha_expected_se": 0.0, "pair_intersection_prob_est": 0.0, "alpha_cert_interval": [0.0, 0.0], "guaranteed_empty_join": True, "endpoint_selection": {"mode": endpoint_mode, "abs_tol": float(endpoint_abs_tol), "matched": "zero"}, "tune_history": [{"coverage": 0.0, "alpha_est": 0.0}], "report_decisions": [], "confidence_ledger": [], "working_universe": universe_meta["working_universe"], "original_universe": universe_meta["original_universe"], "realized_validation": realized_validation, "realized_info": {"status": "endpoint_exact_empty_join", "alpha_inst": 0.0, "W": 0}, "length_clip_fraction": 0.0, "projection_expansion_stats": None, "dtype_projection_failures": 0, "params": params}
    if use_full_endpoint:
        R, S = generate_full_join_boxsets(nR, nS, d=d, universe=U_work, dtype=dt)
        return R, S, {"status": "endpoint_full", "coverage": math.inf, "alpha_target": float(alpha_max), "requested_alpha_target": alpha_out_requested, "target_interval": [float(alpha_max), float(alpha_max)], "guarantee_level": "realized_instance_exact_endpoint", "formal_density_certificate": True, "certificate_status": "accepted", "report_semantics": resolved_sem, "search_estimator": search_estimator, "report_estimator": report_estimator, "alpha_expected_est": float(alpha_max), "alpha_expected_se": 0.0, "pair_intersection_prob_est": 1.0, "alpha_cert_interval": [float(alpha_max), float(alpha_max)], "endpoint_selection": {"mode": endpoint_mode, "abs_tol": float(endpoint_abs_tol), "matched": "full"}, "tune_history": [{"coverage": math.inf, "alpha_est": float(alpha_max)}], "report_decisions": [], "confidence_ledger": [], "working_universe": universe_meta["working_universe"], "original_universe": universe_meta["original_universe"], "realized_validation": realized_validation, "realized_info": {"status": "endpoint_exact_full_join", "alpha_inst": float(alpha_max), "W": int(nR * nS)}, "length_clip_fraction": 0.0, "projection_expansion_stats": None, "dtype_projection_failures": 0, "params": params}

    max_trials = 1 if realized_validation == "none" else max(1, int(realized_trials))
    shared_ledger = ConfidenceLedger(delta, resolved_sem, realized_validation=realized_validation, realized_trials=max_trials)
    solver = solve_coverage_for_alpha_semantic(nR=nR, nS=nS, alpha_target=float(alpha_out), d=int(d), universe=U_work, volume_dist=volume_dist, volume_cv=float(volume_cv), shape_sigma=float(shape_sigma), tune_samples=int(tune_samples), report_samples=M_report, report_samples_max=M_report_max, seed=int(seed), tau=float(tune_tol_rel), max_iter=int(tune_max_iter), bracket_max_expand=int(bracket_max_expand), C_min=float(C_min), delta=float(delta), search_estimator=search_estimator, report_semantics=resolved_sem, dtype=dt, confidence_method=confidence_method, realized_validation=realized_validation, realized_trials=max_trials, confidence_ledger=shared_ledger)
    status = str(solver.get("status"))
    if status != "ok" and not debug_allow_unresolved:
        return None, None, _failure_info(status=status, params=params, universe_meta=universe_meta, resolved_sem=resolved_sem, search_estimator=search_estimator, report_estimator=report_estimator, alpha_out=float(alpha_out), target_interval=target_interval, solver=solver)

    coverage = solver.get("coverage") if status == "ok" else solver.get("candidate_coverage", solver.get("coverage"))
    # Debug/smoke output is explicitly uncertified.  When the formal solver
    # stops at an unresolved represented floor report, use the analytic solver
    # only to pick a useful diagnostic coverage instead of emitting an empty
    # C_min dataset.  This fallback never changes status=ok or any certificate.
    if status != "ok" and debug_allow_unresolved and (coverage is None or float(coverage) <= float(C_min) * 1.0001):
        try:
            fallback_C, fallback_hist = solve_coverage_for_alpha(
                nR, nS, float(alpha_out), d=d, universe=U_work, volume_dist=volume_dist,
                volume_cv=volume_cv, shape_sigma=shape_sigma, num_samples=int(tune_samples),
                seed=int(seed), tol_rel=float(tune_tol_rel), max_iter=int(tune_max_iter),
                C_min=float(C_min),
            )
            coverage = float(fallback_C)
            solver["debug_fallback_coverage"] = float(fallback_C)
            solver["debug_fallback_tune_history"] = fallback_hist
        except Exception as exc:
            solver["debug_fallback_error"] = str(exc)
    if coverage is None or not math.isfinite(float(coverage)) or float(coverage) <= 0.0:
        return None, None, _failure_info(status="numerical_range_error" if status == "ok" else status, params=params, universe_meta=universe_meta, resolved_sem=resolved_sem, search_estimator=search_estimator, report_estimator=report_estimator, alpha_out=float(alpha_out), target_interval=target_interval, solver=solver, reason="missing positive finite coverage for generation")

    C = float(coverage)
    best_R: BoxSet | None = None
    best_S: BoxSet | None = None
    best_realized: dict[str, Any] | None = None
    for g in range(max_trials):
        R = generate_boxset(nR, d=d, universe=U_work, coverage=C, volume_dist=volume_dist, volume_cv=volume_cv, shape_sigma=shape_sigma, seed=_derive_seed(seed, "generate_R", g), dtype=dt)
        S = generate_boxset(nS, d=d, universe=U_work, coverage=C, volume_dist=volume_dist, volume_cv=volume_cv, shape_sigma=shape_sigma, seed=_derive_seed(seed, "generate_S", g), dtype=dt)
        realized = validate_realized_alpha(R, S, alpha_target=float(alpha_out), tau=float(tune_tol_rel), mode=realized_validation, P_initial=int(realized_samples), P_max=realized_samples_max, seed=_derive_seed(seed, "realized", g), ledger=shared_ledger)
        best_R, best_S, best_realized = R, S, realized
        if realized_validation == "none" or realized.get("status") == "ok":
            final_report = solver.get("final_report")
            formal = status == "ok"
            info = {"status": "ok" if formal else f"debug_generated_{status}", "solver_status": status, "coverage": C, "alpha_target": float(alpha_out), "target_interval": target_interval, "requested_target_interval": solver.get("requested_target_interval", target_interval), "effective_target_interval": solver.get("target_interval", target_interval), "feasible_density_interval": solver.get("feasible_density_interval"), "target_interval_clipped_to_feasible_density": solver.get("target_interval_clipped_to_feasible_density", False), "bracket_mode": solver.get("bracket_mode"), "guarantee_level": resolved_sem if formal else "debug_only_no_formal_density_certificate", "alacarte_output_mode": "strict_certified" if formal else "diagnostic_allow_unresolved", "formal_density_certificate": bool(formal), "certificate_status": "accepted" if formal else "not_accepted_debug_output", "report_semantics": resolved_sem, "search_estimator": search_estimator, "report_estimator": report_estimator, **_extract_report_summaries(final_report), "dtype": str(dt), "working_universe": universe_meta["working_universe"], "original_universe": universe_meta["original_universe"], "tune_history": solver.get("tune_history", []), "report_decisions": solver.get("report_decisions", []), "report_info": final_report, "represented_floor_report": solver.get("represented_floor_report"), "realized_validation": realized_validation, "realized_info": realized, "confidence_ledger": shared_ledger.as_list(), "confidence_ledger_policy": "single_global_delta_shared_by_expected_and_realized", "certified_bracket": solver.get("certified_bracket"), "params": params}
            return R, S, info
    info = _failure_info(status="realized_validation_failed", params=params, universe_meta=universe_meta, resolved_sem=resolved_sem, search_estimator=search_estimator, report_estimator=report_estimator, alpha_out=float(alpha_out), target_interval=target_interval, solver=solver)
    info["realized_info"] = {"status": "failed", "best_trial": best_realized}
    info["confidence_ledger"] = shared_ledger.as_list()
    info["confidence_ledger_policy"] = "single_global_delta_shared_by_expected_and_realized"
    if debug_allow_unresolved and best_R is not None and best_S is not None:
        info["status"] = "debug_generated_realized_validation_failed"
        info["formal_density_certificate"] = False
        return best_R, best_S, info
    return None, None, info


def estimate_alpha_by_pair_sampling(R: BoxSet, S: BoxSet, *, num_pairs: int = 1_000_000, seed: int = 0) -> Tuple[float, float]:
    details = _pair_sampling_details(R, S, num_pairs=int(num_pairs), seed=seed)
    return float(details["alpha_hat"]), float(details["p_hat"])


if __name__ == "__main__":
    R, S, info = make_rectangles_R_S(512, 512, 2.0, d=2, seed=0, tune_samples=10_000, report_samples=10_000, debug_allow_unresolved=True)
    print("status", info["status"], "coverage", info.get("coverage"), "CI", info.get("alpha_cert_interval"))
