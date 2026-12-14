"""CPU research prototype: adaptive dither attack and independent-cache audit.

The probability theorems assume ideal independent continuous dithers and exact
arithmetic. This float64 prototype supplies numerical evidence, not a verified
production kernel or a full-model output certificate.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import math
from typing import Callable

import numpy as np


def sigmoid(x):
    x = np.asarray(x, dtype=np.float64)
    return 0.5 * (1.0 + np.tanh(x / 2.0))


def softmax(x):
    x = np.asarray(x, dtype=np.float64)
    e = np.exp(x - np.max(x))
    return e / np.sum(e)


def _pack_codes(codes: np.ndarray, bits: int, levels: int) -> np.ndarray:
    unsigned = (codes.reshape(-1).astype(np.int16) + levels).astype(np.uint8)
    bit_rows = (unsigned[:, None] >> np.arange(bits, dtype=np.uint8)) & 1
    return np.packbits(bit_rows.reshape(-1), bitorder="little")


@dataclass(frozen=True)
class PackedKeyView:
    packed: np.ndarray
    shape: tuple[int, int]
    bits: int
    step: float
    seed: int
    source_digest: str

    def reconstruct(self) -> np.ndarray:
        count = math.prod(self.shape)
        rows = np.unpackbits(self.packed, count=count * self.bits,
                             bitorder="little").reshape(count, self.bits)
        unsigned = rows @ (1 << np.arange(self.bits, dtype=np.int16))
        codes = unsigned.reshape(self.shape).astype(np.float64) - (2 ** (self.bits - 1) - 1)
        dither = np.random.default_rng(self.seed).uniform(-0.5, 0.5, self.shape)
        return self.step * (codes - dither)

    @property
    def serialized_payload_and_scale_seed_bytes(self) -> int:
        # One float64 step, one uint64 seed, and a 32-byte source fingerprint.
        # Python object/allocator bytes,
        # shape metadata, IDs, alignment, and fallback data are excluded.
        return self.packed.nbytes + 48


def quantize_keys(keys, bits: int, seed: int, step: float | None = None) -> PackedKeyView:
    keys = np.asarray(keys, dtype=np.float64)
    if keys.ndim != 2 or not np.all(np.isfinite(keys)) or keys.size == 0:
        raise ValueError("keys must be a nonempty finite matrix")
    if not 2 <= bits <= 8:
        raise ValueError("this prototype supports 2..8 signed quantization bits")
    if not 0 <= seed < 2**64:
        raise ValueError("seed must fit uint64")
    levels = 2 ** (bits - 1) - 1
    maximum = float(np.max(np.abs(keys)))
    if step is None:
        step = maximum / (levels - 0.5) if maximum else 0.0
    if not math.isfinite(step) or step < 0 or (maximum and step == 0):
        raise ValueError("invalid quantization step")
    if step == 0:
        codes = np.zeros(keys.shape, dtype=np.int16)
    else:
        if maximum / step > levels - 0.5 + 1e-12:
            raise ValueError("step lacks the no-clipping headroom required by the theorem")
        xi = np.random.default_rng(seed).uniform(-0.5, 0.5, keys.shape)
        codes = np.rint(keys / step + xi).astype(np.int16)
        if np.max(np.abs(codes)) > levels:
            raise ValueError("integer overload: refusing to clip")
    digest = hashlib.sha256(np.ascontiguousarray(keys).tobytes()).hexdigest()
    return PackedKeyView(_pack_codes(codes, bits, levels), keys.shape, bits, step, seed, digest)


class TwoTokenOutputOracle:
    """Expose scalar attention outputs, not cache entries, to the attack policy."""
    def __init__(self, view: PackedKeyView):
        if view.shape[0] != 2:
            raise ValueError("the counterexample requires exactly two keys")
        self._keys = view.reconstruct()
        self.dimension = view.shape[1]
        self.calls = 0

    def coordinate_outputs(self, query_norm: float, coordinates: int | None = None):
        m = self.dimension if coordinates is None else coordinates
        if not 1 <= m <= self.dimension:
            raise ValueError("invalid probe count")
        self.calls += m
        gaps = query_norm * (self._keys[0, :m] - self._keys[1, :m]) / math.sqrt(self.dimension)
        return sigmoid(gaps)

    def output(self, query):
        self.calls += 1
        query = np.asarray(query, dtype=np.float64)
        if query.shape != (self.dimension,):
            raise ValueError("query dimension mismatch")
        return float(sigmoid(query @ (self._keys[0] - self._keys[1]) / math.sqrt(self.dimension)))


def sign_feedback_query(oracle: TwoTokenOutputOracle, query_norm=1.0,
                        feedback: Callable | None = None, coordinates=None):
    observations = oracle.coordinate_outputs(query_norm, coordinates)
    if feedback is not None:
        observations = np.asarray(feedback(observations), dtype=np.float64)
    m = len(observations)
    bits = np.where(observations >= 0.5, 1.0, -1.0)
    query = np.zeros(oracle.dimension)
    query[:m] = query_norm * bits / math.sqrt(m)
    return query


def fixed_query_eform_bound(step, query_norm, dimension, tokens, horizon, delta):
    if not 0 < delta < 1 or tokens < 1 or horizon < 1:
        raise ValueError("invalid failure budget or horizon")
    u = step * query_norm * math.sqrt(math.log(2 * tokens * horizon / delta) / (6 * dimension))
    return u, min(1.0, 0.5 * math.expm1(2 * u)) if u < 100 else 1.0


def attack_theory(dimension=4096, step=1.0, query_norm=1.0, delta=0.01,
                  feedback_error=0.001, rho=0.01):
    _, old = fixed_query_eform_bound(step, query_norm, dimension, 2, dimension + 1, delta)
    clean_lower = 0.5 * math.tanh(step * query_norm / 12)
    h = math.sqrt(dimension) / query_norm * math.log((0.5 + feedback_error) / (0.5 - feedback_error))
    finite_lower = None
    if 0 <= h <= step:
        mean = step / 3 - 2 * h*h / step + 4 * h**3 / (3 * step*step)
        gap = query_norm * (mean - (step + h) * math.sqrt(math.log(1/rho) / (2*dimension)))
        finite_lower = 0.5 * math.tanh(max(0.0, gap) / 2)
    return {"old_request_budgeted_bound": old,
            "clean_feedback_tv_lower": clean_lower,
            "clean_failure_probability_upper": math.exp(-dimension / 18),
            "finite_feedback_tv_lower": finite_lower,
            "finite_feedback_lower_confidence": 1-rho,
            "feedback_absolute_error": feedback_error}


def relaxed_tv_bound(probabilities, radii, bin_count=64):
    """Numerical implementation of the earlier two-tail fractional relaxation.

    Upward bins preserve the mathematical upper-bound direction. Floating
    arithmetic here is not outward interval arithmetic: production certification
    requires a separate arithmetic-error budget/verified implementation.
    """
    p = np.asarray(probabilities, dtype=np.float64)
    c = np.asarray(radii, dtype=np.float64)
    if p.ndim != 1 or c.shape != p.shape or np.any(p < 0) or np.any(c < 0):
        raise ValueError("invalid probability or radius arrays")
    if not np.all(np.isfinite(p)) or not np.all(np.isfinite(c)) or p.sum() <= 0:
        raise ValueError("inputs must be finite with positive total probability")
    if bin_count < 1:
        raise ValueError("bin_count must be positive")
    p = p / p.sum()
    cmax = float(c.max())
    if cmax == 0:
        return 0.0
    if cmax > 20:
        return 1.0  # safe trivial fallback avoids exponential numerical instability
    width = cmax / bin_count
    index = np.ceil(c / width).astype(int)
    grouped = np.bincount(index, weights=p, minlength=bin_count+1)
    active = np.flatnonzero(grouped > 0)
    mass = grouped[active]
    b = np.exp(active * width)
    a = 1 / b
    ds = b-a
    pb = np.r_[0.0, np.cumsum(mass*b)]
    pd = np.r_[0.0, np.cumsum(mass*ds)]
    pp = np.r_[0.0, np.cumsum(mass)]
    base = float(np.sum(mass*a))
    best = 0.0
    k = len(mass)
    for left in range(k+1):
        for right in range(left, k+1):
            B = pb[left] + pb[-1]-pb[right]
            D = base + pd[left] + pd[-1]-pd[right]
            P = pp[left] + pp[-1]-pp[right]
            best = max(best, B/D-P)
            if left == right:
                continue
            for j in {left, right-1}:
                if ds[j] == 0:
                    continue
                C = b[j]*D-ds[j]*B
                u = min(float(mass[j]), max(0.0, (math.sqrt(max(0.0,C))-D)/ds[j]))
                best = max(best, (B+b[j]*u)/(D+ds[j]*u)-P-u)
    return min(1.0, max(0.0, math.nextafter(best, math.inf)))


@dataclass(frozen=True)
class AuditReading:
    probabilities: np.ndarray
    primary_logits: np.ndarray
    contrast: np.ndarray
    audit_noise_radii: np.ndarray
    primary_error_radii: np.ndarray
    tv_upper: float


class IndependentShadowAuditor:
    """Independent compressed view, never supplied to the query policy.

    Independence is a construction/access-model assumption; distinct seed numbers
    are necessary here but are not a proof of ideal RNG independence.
    """
    def __init__(self, primary: PackedKeyView, shadow: PackedKeyView,
                 horizon: int, delta: float, histories: int = 1):
        if primary.shape != shadow.shape or primary.seed == shadow.seed:
            raise ValueError("views require matching shapes and separate seeds")
        if primary.source_digest != shadow.source_digest:
            raise ValueError("the auditor must quantize the same ORIGINAL keys, not a reconstruction")
        if horizon < 1 or histories < 1 or not 0 < delta < 1:
            raise ValueError("invalid precommitted audit budget")
        self.primary = primary.reconstruct()
        self.shadow = shadow.reconstruct()
        self.source_digest = primary.source_digest
        self.shadow_step = shadow.step
        self.horizon, self.delta, self.histories = horizon, delta, histories

    def reading(self, query, propagation="near_optimal") -> AuditReading:
        query = np.asarray(query, dtype=np.float64)
        S,d = self.primary.shape
        if query.shape != (d,) or not np.all(np.isfinite(query)):
            raise ValueError("invalid query")
        logits = self.primary @ query / math.sqrt(d)
        contrast = (self.primary-self.shadow) @ query / math.sqrt(d)
        logterm = math.log(2*S*self.horizon/self.delta) + math.log(self.histories)
        radius = self.shadow_step * np.linalg.norm(query) * math.sqrt(logterm/(6*d))
        # The deterministic dither bound is also valid for all queries.
        radius = min(radius, self.shadow_step*np.sum(np.abs(query))/(2*math.sqrt(d)))
        audit_radii = np.full(S, radius)
        radii = np.abs(contrast)+audit_radii
        p = softmax(logits)
        if propagation == "near_optimal":
            upper = relaxed_tv_bound(p,radii)
        elif propagation == "maximum_radius":
            upper = math.tanh(float(radii.max())/2)
        else:
            raise ValueError("unknown propagation rule")
        return AuditReading(p,logits,contrast,audit_radii,radii,upper)


def repair_history_count(horizon: int, repairs: int, alternatives: int = 1) -> int:
    if horizon < 1 or repairs < 0 or alternatives < 1:
        raise ValueError("invalid repair transcript limits")
    return sum(math.comb(horizon,j)*alternatives**j for j in range(min(horizon,repairs)+1))


def run_absorbing_session(auditor: IndependentShadowAuditor, policy: Callable,
                          values, tv_budget: float, exact_keys=None,
                          propagation="maximum_radius"):
    """Policy receives ONLY past primary outputs; numeric audit telemetry is sealed.

    Rejecting ends every audit in this session. Supplied exact_keys enable actual
    exact attention thereafter; otherwise the run ends with a fallback request.
    This does not undo previous approximate outputs or replay a full model.
    """
    if not 0 <= tv_budget <= 1 or auditor.histories != 1:
        raise ValueError("absorbing session needs a valid TV budget and histories=1")
    values = np.asarray(values, dtype=np.float64)
    if values.shape[0] != auditor.primary.shape[0]:
        raise ValueError("value/cache mismatch")
    if exact_keys is not None:
        exact_keys = np.asarray(exact_keys,dtype=np.float64)
        if exact_keys.shape != auditor.primary.shape or not np.all(np.isfinite(exact_keys)):
            raise ValueError("invalid exact fallback keys")
        digest = hashlib.sha256(np.ascontiguousarray(exact_keys).tobytes()).hexdigest()
        if digest != auditor.source_digest:
            raise ValueError("exact fallback must use the ORIGINAL keys for this session")
    history, telemetry = [], []
    exact_mode = False
    for t in range(auditor.horizon):
        query = policy(tuple(history),t)
        if exact_mode:
            p = softmax(exact_keys @ query / math.sqrt(exact_keys.shape[1]))
            history.append(np.array(p @ values,copy=True))
            telemetry.append({"step":t,"mode":"exact","audited":False})
            continue
        reading = auditor.reading(query, propagation=propagation)
        accepted = reading.tv_upper <= tv_budget
        telemetry.append({"step":t,"accepted":accepted,"tv_upper":reading.tv_upper})
        if not accepted:
            if exact_keys is None:
                return {"status":"exact_fallback_required","accepted_steps":len(history),
                        "telemetry":telemetry,"outputs":history}
            exact_mode = True
            p = softmax(exact_keys @ query / math.sqrt(exact_keys.shape[1]))
            history.append(np.array(p @ values,copy=True))
            continue
        history.append(np.array(reading.probabilities @ values,copy=True))
    return {"status":"absorbed_exact_mode" if exact_mode else "budgeted_horizon_completed",
            "accepted_steps":sum(bool(row.get("accepted")) for row in telemetry),
            "telemetry":telemetry,"outputs":history}
