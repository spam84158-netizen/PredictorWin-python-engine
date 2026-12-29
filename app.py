"""
PredictorWin Python Engine (FastAPI)
Serveur d'analyse statistique, de backtest hors échantillon et de vérification cryptographique.
Optionnel : l'application TanStack Start fonctionne sans ce serveur grâce au moteur TypeScript intégré.
"""
from __future__ import annotations

import hashlib
import hmac
import math
import os
import time
from typing import Literal

from fastapi import Depends, FastAPI, Header, HTTPException
from pydantic import BaseModel, Field

app = FastAPI(title="PredictorWin Python Engine", version="1.0.0")


def verify_token(authorization: str | None = Header(default=None)) -> None:
    expected = os.getenv("PYTHON_ENGINE_TOKEN", "").strip()
    if not expected:
        return
    if authorization != f"Bearer {expected}":
        raise HTTPException(status_code=401, detail="Invalid bearer token")


class RoundIn(BaseModel):
    value: float = Field(ge=1.0, le=1_000_000.0)
    at: int | None = None


class CrashRequest(BaseModel):
    game: str = "lucky-jet"
    rtp: float = Field(default=0.97, ge=0.5, le=0.999)
    target: float = Field(default=3.0, ge=1.01, le=1000.0)
    safety: float = Field(default=1.8, ge=1.01, le=1000.0)
    roundSeconds: float = Field(default=22.0, ge=1.0, le=600.0)
    rounds: list[RoundIn] = Field(default_factory=list, max_length=5000)


class MinesRequest(BaseModel):
    mineCount: int = Field(ge=1, le=24)
    pickCount: int = Field(ge=0, le=25)


class VerifyRequest(BaseModel):
    scheme: Literal["spribe-aviator", "aviator-studio", "hmac-sha256-crash"]
    serverSeed: str
    clientSeeds: list[str] = Field(default_factory=list)
    nonce: int = 0
    houseEdge: float = Field(default=0.03, ge=0.0, le=0.2)
    expectedMultiplier: float | None = None


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float, float]:
    if n <= 0:
        return (0.0, 0.0, 1.0)
    p = k / n
    z2 = z * z
    denom = 1.0 + z2 / n
    center = (p + z2 / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p)) / n + z2 / (4.0 * n * n))) / denom
    return (p, max(0.0, center - half), min(1.0, center + half))


def log_loss(p: float, y: int) -> float:
    c = min(1.0 - 1e-6, max(1e-6, p))
    return -(y * math.log(c) + (1 - y) * math.log(1.0 - c))


def ks_pareto_pvalue(values: list[float], rtp: float) -> dict[str, float | bool]:
    n = len(values)
    if n < 20:
        return {"usable": False, "d": 0.0, "critical": 0.0, "compatible": True}
    s = sorted(values)
    d = 0.0
    for i, x in enumerate(s):
        f = 0.0 if x < 1.0 else 1.0 - min(1.0, rtp / x)
        d = max(d, abs((i + 1) / n - f), abs(i / n - f))
    critical = 1.36 / math.sqrt(n)
    return {"usable": True, "d": round(d, 5), "critical": round(critical, 5), "compatible": d <= critical}


def walk_forward_backtest(values: list[float], target: float, rtp: float, prior: int = 40, start: int = 30) -> dict:
    theo = 1.0 if target <= 1.0 else min(1.0, rtp / target)
    if len(values) < start + 30:
        return {"usable": False, "evaluated": 0, "reason": f"Minimum {start + 30} rounds required"}
    hits = sum(1 for v in values[:start] if v >= target)
    sm = sb = llm = llb = sum_pred = sum_obs = 0.0
    count = 0
    for i in range(start, len(values)):
        y = 1 if values[i] >= target else 0
        pred = (hits + prior * theo) / (i + prior)
        sm += (pred - y) ** 2
        sb += (theo - y) ** 2
        llm += log_loss(pred, y)
        llb += log_loss(theo, y)
        sum_pred += pred
        sum_obs += y
        count += 1
        hits += y
    brier_m = sm / count
    brier_b = sb / count
    skill = 1.0 - (brier_m / brier_b) if brier_b > 0 else 0.0
    return {
        "usable": True,
        "evaluated": count,
        "brierModel": round(brier_m, 6),
        "brierBaseline": round(brier_b, 6),
        "skill": round(skill, 6),
        "logLossModel": round(llm / count, 6),
        "logLossBaseline": round(llb / count, 6),
        "hitRatePredicted": round(sum_pred / count, 5),
        "hitRateObserved": round(sum_obs / count, 5),
        "calibrationError": round(abs(sum_pred / count - sum_obs / count), 5),
    }


def chi_squared_deciles(values: list[float], rtp: float) -> dict:
    """Audit d'uniformité sur 10 classes équiprobables selon U = 1 - rtp/X."""
    n = len(values)
    if n < 50:
        return {"usable": False, "chi2": 0.0, "df": 9, "note": "Minimum 50 rounds required"}
    bins = [0] * 10
    for v in values:
        u = 1.0 - min(1.0, rtp / max(1.0, v))
        idx = min(9, max(0, int(u * 10)))
        bins[idx] += 1
    expected = n / 10.0
    chi2 = sum((b - expected) ** 2 / expected for b in bins)
    # Valeur critique à 5 % pour df = 9 : 16.919
    return {
        "usable": True,
        "bins": bins,
        "expected": round(expected, 2),
        "chi2": round(chi2, 4),
        "df": 9,
        "critical95": 16.919,
        "uniform": chi2 <= 16.919,
    }


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok", "service": "predictorwin-python-engine"}


@app.post("/api/v1/analyze/crash", dependencies=[Depends(verify_token)])
def analyze_crash(req: CrashRequest) -> dict:
    t0 = time.perf_counter()
    values = [r.value for r in req.rounds]
    n = len(values)
    theo_target = 1.0 if req.target <= 1.0 else min(1.0, req.rtp / req.target)
    hits = sum(1 for v in values if v >= req.target)
    p_obs, p_low, p_high = wilson(hits, n)
    p_est = (hits + 40 * theo_target) / (n + 40)

    gaps = []
    for i in range(1, len(req.rounds)):
        a, b = req.rounds[i - 1].at, req.rounds[i].at
        if a is not None and b is not None and 0 < (b - a) < 600_000:
            gaps.append((b - a) / 1000.0)
    cadence_measured = len(gaps) >= 5
    cadence_s = sorted(gaps)[len(gaps) // 2] if cadence_measured else req.roundSeconds

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return {
        "game": req.game,
        "n": n,
        "target": {
            "x": req.target,
            "count": hits,
            "theoretical": round(theo_target, 6),
            "estimate": round(p_est, 6),
            "observed": {"p": round(p_obs, 6), "low": round(p_low, 6), "high": round(p_high, 6)},
        },
        "cadence": {"seconds": round(cadence_s, 3), "measured": cadence_measured, "intervals": len(gaps)},
        "ks": ks_pareto_pvalue(values, req.rtp),
        "chiSquaredUniformity": chi_squared_deciles(values, req.rtp),
        "backtest": walk_forward_backtest(values, req.target, req.rtp),
        "processingMs": round(elapsed_ms, 3),
    }


@app.post("/api/v1/analyze/mines", dependencies=[Depends(verify_token)])
def analyze_mines(req: MinesRequest) -> dict:
    t0 = time.perf_counter()
    if req.mineCount not in {1, 3, 5, 7}:
        raise HTTPException(status_code=422, detail="Mines Classic supports 1, 3, 5 or 7 mines")
    safe_cells = 25 - req.mineCount
    if req.pickCount > safe_cells:
        raise HTTPException(status_code=422, detail="pickCount exceeds the number of cells without mines")
    probability = math.comb(safe_cells, req.pickCount) / math.comb(25, req.pickCount)
    return {
        "boardSize": 25,
        "mineCount": req.mineCount,
        "pickCount": req.pickCount,
        "safeProbability": probability,
        "probabilityPercent": probability * 100.0,
        "model": "uniform_without_replacement",
        "predictsCells": False,
        "processingMs": (time.perf_counter() - t0) * 1000.0,
    }


@app.post("/api/v1/verify/round", dependencies=[Depends(verify_token)])
def verify_round(req: VerifyRequest) -> dict:
    server_seed = req.serverSeed.strip()
    clients = [c.strip() for c in req.clientSeeds if c.strip()]
    if not server_seed:
        raise HTTPException(status_code=400, detail="serverSeed required")
    two_52 = 2**52
    if req.scheme == "spribe-aviator":
        combined = server_seed + "".join(clients[:3])
        h_hex = hashlib.sha512(combined.encode("utf-8")).hexdigest()
        raw = int(h_hex[:13], 16)
        mult = max(1.0, math.floor((97 * two_52) / (two_52 - raw)) / 100.0)
    elif req.scheme == "aviator-studio":
        combined = "".join(clients[:3]) + server_seed
        h_hex = hashlib.sha512(combined.encode("utf-8")).hexdigest()
        raw = int(h_hex[:13], 16)
        mult = max(1.0, math.floor((96 * two_52) / (two_52 - raw)) / 100.0)
    else:
        c0 = clients[0] if clients else ""
        msg = f"{c0}:{req.nonce}".encode("utf-8")
        h_hex = hmac.new(server_seed.encode("utf-8"), msg, hashlib.sha256).hexdigest()
        raw = int(h_hex[:13], 16)
        u = raw / two_52
        mult = max(1.0, math.floor(((1.0 - req.houseEdge) / max(1e-12, 1.0 - u)) * 100.0) / 100.0)
    matches = None if req.expectedMultiplier is None else abs(mult - req.expectedMultiplier) < 0.009
    return {
        "scheme": req.scheme,
        "hashHex": h_hex,
        "hexSlice": h_hex[:13],
        "multiplier": mult,
        "expectedMultiplier": req.expectedMultiplier,
        "matches": matches,
    }


# ---------------------------------------------------------------------------
# Moteur avancé : Ljung-Box, RTP bootstrap, Monte Carlo de bankroll, chaîne de hash
# ---------------------------------------------------------------------------
import random  # noqa: E402


class StrategyIn(BaseModel):
    kind: Literal["fixed", "split", "martingale"] = "fixed"
    bankroll: float = Field(default=100.0, gt=0)
    stake: float = Field(default=1.0, gt=0)
    target: float = Field(default=2.0, ge=1.01, le=1000.0)
    safety: float = Field(default=1.5, ge=1.01, le=1000.0)
    split: float = Field(default=0.5, ge=0.0, le=1.0)
    factor: float = Field(default=2.0, ge=1.0, le=10.0)
    maxSteps: int = Field(default=6, ge=0, le=30)


class AdvancedRequest(BaseModel):
    rtp: float = Field(default=0.97, ge=0.5, le=0.999)
    values: list[float] = Field(default_factory=list, max_length=100_000)
    strategy: StrategyIn = Field(default_factory=StrategyIn)
    mcRounds: int = Field(default=200, ge=10, le=10_000)
    mcSims: int = Field(default=5000, ge=100, le=100_000)
    seed: int = 1234


class HashChainRequest(BaseModel):
    hashesNewestFirst: list[str] = Field(min_length=2, max_length=100_000)


def ljung_box(values: list[float], lags: int = 10) -> dict:
    from scipy.stats import chi2

    xs = [math.log(v) for v in values if v > 0]
    n = len(xs)
    h = max(1, min(lags, n // 4))
    if n < 12:
        return {"usable": False, "lags": h, "q": 0.0, "pValue": 1.0, "dependent": False}
    m = sum(xs) / n
    den = sum((x - m) ** 2 for x in xs) or 1.0
    q = 0.0
    for k in range(1, h + 1):
        r = sum((xs[i] - m) * (xs[i - k] - m) for i in range(k, n)) / den
        q += r * r / (n - k)
    q *= n * (n + 2)
    p = float(chi2.sf(q, h))
    return {"usable": True, "lags": h, "q": q, "pValue": p, "dependent": p < 0.01}


def _rtp_point(values: list[float]) -> float:
    n = len(values)
    num = den = 0.0
    for x in (1.5, 2.0, 3.0, 5.0):
        s = sum(1 for v in values if v >= x) / n
        var = x * x * max(s * (1 - s), 1 / n) / n
        num += x * s / var
        den += 1 / var
    return num / den if den else 0.0


def estimate_rtp(values: list[float], announced: float, boot: int = 1000, seed: int = 7) -> dict:
    n = len(values)
    if n < 20:
        return {"usable": False}
    rnd = random.Random(seed)
    reps = sorted(_rtp_point([values[rnd.randrange(n)] for _ in range(n)]) for _ in range(boot))
    low, high = reps[int(0.025 * boot)], reps[int(0.975 * boot) - 1]
    est = _rtp_point(values)
    return {"usable": True, "estimate": est, "low": low, "high": high, "inconsistent": not (low <= announced <= high)}


def run_strategy(s: StrategyIn, outcomes: list[float]) -> dict:
    bank, peak, max_dd, stake, step, wins, played = s.bankroll, s.bankroll, 0.0, s.stake, 0, 0, 0
    for x in outcomes:
        st = min(stake, bank)
        if st <= 0:
            break
        if s.kind == "split":
            a = st * s.split
            pnl = (a * s.safety if x >= s.safety else 0) + ((st - a) * s.target if x >= s.target else 0) - st
        else:
            pnl = st * (s.target - 1) if x >= s.target else -st
        bank += pnl
        played += 1
        wins += pnl > 0
        if s.kind == "martingale":
            if pnl > 0 or step >= s.maxSteps:
                stake, step = s.stake, 0
            else:
                stake, step = stake * s.factor, step + 1
        peak = max(peak, bank)
        max_dd = max(max_dd, peak - bank)
    return {"final": bank, "ruined": bank < s.stake, "rounds": played, "wins": wins, "maxDrawdown": max_dd}


def monte_carlo(req: AdvancedRequest) -> dict:
    rnd = random.Random(req.seed)
    hist = req.values if len(req.values) >= 50 else None

    def draw() -> float:
        if hist:
            return hist[rnd.randrange(len(hist))]
        return max(1.0, math.floor(req.rtp / max(rnd.random(), 1e-12) * 100) / 100)

    finals, ruined = [], 0
    for _ in range(req.mcSims):
        r = run_strategy(req.strategy, [draw() for _ in range(req.mcRounds)])
        finals.append(r["final"])
        ruined += r["ruined"]
    finals.sort()
    q = lambda p: finals[min(len(finals) - 1, int(p * len(finals)))]  # noqa: E731
    return {
        "source": "bootstrap" if hist else "model",
        "ruinProbability": ruined / req.mcSims,
        "profitProbability": sum(1 for f in finals if f > req.strategy.bankroll) / req.mcSims,
        "meanFinal": sum(finals) / len(finals),
        "percentiles": {"p5": q(0.05), "p50": q(0.5), "p95": q(0.95)},
    }


@app.post("/api/v1/analyze/advanced", dependencies=[Depends(verify_token)])
def analyze_advanced(req: AdvancedRequest) -> dict:
    t0 = time.perf_counter()
    vals = [v for v in req.values if math.isfinite(v) and v >= 1]
    edges = []
    for t in (1.2, 1.5, 2, 3, 5, 10):
        p_obs = (sum(1 for v in vals if v >= t) + 40 * min(1, req.rtp / t)) / (len(vals) + 40)
        edges.append({"target": t, "evObserved": p_obs * t - 1, "kelly": max(0.0, (p_obs * (t - 1) - (1 - p_obs)) / (t - 1))})
    return {
        "n": len(vals),
        "ljungBox": ljung_box(vals),
        "rtp": estimate_rtp(vals, req.rtp),
        "edges": edges,
        "backtest": run_strategy(req.strategy, vals) if vals else None,
        "monteCarlo": monte_carlo(req.model_copy(update={"values": vals})),
        "processingMs": (time.perf_counter() - t0) * 1000,
    }


@app.post("/api/v1/verify/hash-chain", dependencies=[Depends(verify_token)])
def verify_hash_chain(req: HashChainRequest) -> dict:
    hs = [h.strip().lower() for h in req.hashesNewestFirst if h.strip()]
    for i in range(len(hs) - 1):
        if hashlib.sha256(hs[i].encode("utf-8")).hexdigest() != hs[i + 1]:
            return {"valid": False, "checked": i + 1, "brokenAt": i + 1}
    return {"valid": len(hs) > 1, "checked": len(hs) - 1, "brokenAt": None}
