"""Versioned, cross-section independent scoring of previously measured inputs."""
from dataclasses import dataclass
from dataclasses import asdict
import hashlib
import json
from math import fsum, isclose
import logging

import numpy as np
import pandas as pd

from data.measurements import number


V1 = {"Holdings Quality": .32, "Return Trend": .18, "Insider Flow": .14,
      "ETF Activity": .15, "Expense Ratio": .13, "Risk-Adj. Return": .08}
V2 = {**V1, "ETF Activity": 0., "Net Flows": .10, "Liquidity": .05}
V3 = {name: value for name, value in V2.items() if value}
STOCK_FLOW = "v3.2.1"
DEFAULT_SCORE_VERSION = STOCK_FLOW  # production dashboard, legacy library callers retain v1
ACTIVITY_VERSIONS = ("v3.2", STOCK_FLOW)
EVIDENCE_VERSIONS = ("v3.1", *ACTIVITY_VERSIONS)
FIXED_V3 = ("v3", *EVIDENCE_VERSIONS)
FORMULAS = {"original_v1": "original-v1", "v1": "measured-v1", "v2": "experimental-v2",
            "v3": "experimental-v3.0", "v3.1": "experimental-v3.1", "v3.2": "experimental-v3.2",
            STOCK_FLOW: "stock-insider-flow-v3.2.1"}
# A fallback is a v1 model assumption. It is never an observed measurement.
V1_FALLBACK = {"ETF Activity": 4.5, "Expense Ratio": 5., "Risk-Adj. Return": 5., "Return Trend": 5.}


@dataclass(frozen=True)
class ScoreConfig:
    version: str = "v1"
    review_threshold: float = .8
    exchange: str = "XNYS"
    observations_per_year: int = 252
    risk_free_annual: float = 0.
    flow_scales: tuple = (2., 4., 2.)
    flow_weights: tuple = (.4, .35, .25)
    flow_variant: str = "score"
    max_flow_lag: int = 3
    min_reference: int = 5
    factor_multiplier: float = 5.
    insider_recent_weight: float = .7
    insider_scale: float = 2.
    include_planned: bool = False  # legacy P/S filter only, never a stock flow switch
    sharpe_weight: float = .6
    spread_weight: float = .6
    max_rate_age_days: int = 7
    spread_days: int = 30
    volume_sessions: int = 20
    legacy_activity: bool = False  # Replay the original December 20 v3.2.1 audit.
    legacy_growth: bool = False  # Replay annual growth with the updated ETFdb activity rules.

    @property
    def etfdb_activity(self):
        return self.version == STOCK_FLOW and not self.legacy_activity

    @property
    def quarterly_growth(self):
        return self.etfdb_activity and not self.legacy_growth

    def __post_init__(self):
        if type(self.legacy_growth) is not bool:
            raise ValueError("invalid_growth_policy")
        if type(self.legacy_activity) is not bool:
            raise ValueError("invalid_activity_policy")
        if self.version not in FORMULAS:
            raise ValueError("unknown_version")
        if self.version in ACTIVITY_VERSIONS and (
                (self.version == "v3.2" and self.include_planned) or self.review_threshold != .80 or self.exchange != "XNYS"
                or self.insider_recent_weight != .70 or self.insider_scale != 2.
                or self.volume_sessions != 20 or self.max_flow_lag != 3):
            raise ValueError("invalid_v32_policy")
        if (any(number(x) is None or x <= 0 for x in (self.factor_multiplier, self.insider_scale))
                or any(number(x) is None or not 0 <= x <= 1 for x in
                       (self.insider_recent_weight, self.sharpe_weight, self.spread_weight))
                or any(type(x) is not int or x <= 0 for x in
                       (self.spread_days, self.volume_sessions, self.max_rate_age_days))
                or not isinstance(self.include_planned, bool)):
            raise ValueError("invalid_candidate_config")
        if self.flow_variant not in ("score", "levels_score", "disjoint_score", "nested_score"):
            raise ValueError("unknown_flow_variant")
        if (not 0 <= self.review_threshold <= 1 or self.observations_per_year <= 0
                or self.max_flow_lag < 0 or self.min_reference < 2
                or number(self.risk_free_annual) is None or self.risk_free_annual <= -1):
            raise ValueError("invalid_scoring_config")
        if (len(self.flow_scales) != 3 or any(number(x) is None or x <= 0 for x in self.flow_scales)
                or len(self.flow_weights) != 3 or any(number(x) is None or x < 0 for x in self.flow_weights)
                or not isclose(fsum(self.flow_weights), 1.) or self.flow_weights[2] >= 1):
            raise ValueError("invalid_flow_config")


def configuration_hash(config):
    settings = asdict(config)
    settings.pop("legacy_activity")
    settings.pop("legacy_growth")
    payload = dict(formula=FORMULAS[config.version], settings=settings,
                   coefficients=V3 if config.version in FIXED_V3 else V2 if config.version=="v2" else V1)
    if config.version in ACTIVITY_VERSIONS:
        from data import activity_liquidity as liq
        from data.insiders32 import POLICY, SHARE_MAX_AGE, WINDOW
        payload.update(insider_policy=POLICY, window_days=WINDOW, recent_days=WINDOW//2,
                       max_share_age=SHARE_MAX_AGE, holdings="yahoo_top10", liquidity_policy=liq.POLICY,
                       weights=[liq.W_VOLUME, liq.W_TURNOVER], scales=[liq.DOLLAR_MID, liq.TURNOVER_MID],
                       sessions=[liq.VOLUME_SESSIONS, liq.TURNOVER_SESSIONS], lag=liq.MAX_LAG,
                       residual_usd=liq.CENT, timezone="America/New_York")
        if config.version == STOCK_FLOW:
            from data.insiders321 import policy
            payload.update(insider_policy=policy())
            if config.quarterly_growth:
                payload["growth_policy"] = "yahoo_latest_quarter_yoy_1"
            if config.etfdb_activity:
                payload.update(flow_policy="etfdb_published_1", liquidity_policy=liq.DIRECT_POLICY,
                               share_confirmation="sec_144_latest_day_1")
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",",":")).encode()).hexdigest()


def composite(observed, reliability=None, *, config=ScoreConfig(), notes=None):
    """Inputs are unshrunk observations. Contribution is a deviation from five."""
    fixed = config.version == "v2" or config.version in FIXED_V3
    weights = V3 if config.version in FIXED_V3 else V2 if fixed else V1
    reliability, notes = reliability or {}, notes or {}
    rows = []
    for name, weight in weights.items():
        raw = number(observed.get(name))
        rel = number(reliability.get(name, 1.))
        if raw is None or not 0 <= raw <= 10 or rel is None or not 0 <= rel <= 1:
            if observed.get(name) is not None:
                logging.getLogger(__name__).warning("invalid_component %s", name)
            raw, rel = None, 0.
        note = notes.get(name, "")
        used = None
        if raw is not None and rel > 0:
            used = 5 + rel * (raw - 5)
        elif not fixed and name in V1_FALLBACK:
            used = V1_FALLBACK[name]
            if config.version == "original_v1" and name == "Return Trend":
                used -= .75
            note = f"{note} Model fallback {used:g}.".strip()
        elif weight:
            note = f"{note} Unavailable.".strip()
        rows.append({"Component": name, "Weight": f"{weight:.0%}" if used is not None or fixed else "Excluded",
                     "Score": used, "Observed score": raw, "Coefficient": weight, "Reliability": rel,
                     "Notes": note})
    coverage = min(1., fsum(row["Coefficient"] * row["Reliability"] for row in rows))
    applicable = fsum(row["Coefficient"] for row in rows if row["Score"] is not None)
    for row in rows:
        if fixed:
            allocation = row["Coefficient"] * row["Reliability"]
            contribution = allocation * (row["Observed score"] - 5) if allocation else 0.
        else:
            allocation = row["Coefficient"] / applicable if row["Score"] is not None else 0.
            contribution = allocation * (row["Score"] - 5) if allocation else 0.
        row.update({"Effective allocation": allocation, "Contribution": contribution})
    deviation = fsum(row["Contribution"] for row in rows)
    score = 5 + deviation if coverage or not fixed else None
    if score is not None:
        score = max(0., min(10., score))
    frame = pd.DataFrame(rows).astype(object)
    observed_score = (min(10., fsum(r["Coefficient"] * r["Reliability"] * r["Observed score"]
                           for r in rows if r["Reliability"]) / coverage) if coverage else None)
    return {"composite": score, "observed_composite": observed_score, "formula": FORMULAS[config.version],
            "config_hash": configuration_hash(config),
            "effective_coverage": coverage, "review": coverage < config.review_threshold,
            "components": frame.where(frame.notna(), None)}


def classification(score):
    if score is None:
        return "Unavailable"
    return ("Constructive" if score >= 7.5 else "Mixed / Positive" if score >= 6
            else "Neutral / Watch" if score >= 4.5 else "Caution")


def activity_inputs(activity, as_of, *, original=False):
    """Only complete adjacent quarters may contribute volume comparisons."""
    if activity is None or activity.empty:
        return None, "No activity history"
    frame = activity.copy()
    frame.index = pd.PeriodIndex(frame["Quarter"], freq="Q")
    if frame.index.has_duplicates:
        raise ValueError("duplicate_quarter")
    frame = frame.sort_index()
    frame = frame[frame.index.end_time.normalize() <= as_of]
    if frame.empty:
        return None, "No completed quarter"
    latest = frame.iloc[-1]
    if not original and (not latest.get("Complete", True) or frame.index[-1] < as_of.to_period("Q") - 1):
        return None, f"{latest['Quarter']} incomplete or stale. {latest.get('Flags', '')}"
    qoq = number(latest.get("QoQ Volume Change %"))
    ret = number(latest.get("Quarter Return %"))
    if original:
        if "Original Volume Change" in latest:
            value = number(latest["Original Volume Change"])
            qoq = value * 100 if value is not None else None
        if "Original Return" in latest:
            value = number(latest["Original Return"])
            ret = value * 100 if value is not None else None
    turnover = number(latest.get("Avg Daily Turnover % of AUM"))
    if ret is None:
        return None, "Missing quarter return"
    score = 5 + np.clip(ret / 8, -1.5, 1.5)
    if qoq is not None:
        score += np.clip(qoq / 25, -1.5, 1.5)
    if turnover is not None:
        score += np.clip(turnover, 0, 1)
    volume = f"{qoq:+.2f}%" if qoq is not None else "unavailable"
    measure = "total volume" if original else "average daily volume"
    note = f"{latest['Quarter']} return {ret:+.2f}%, QoQ {measure} {volume}."
    if turnover is None:
        note += " Daily AUM turnover unavailable."
    return float(score), note


def original_history(returns):
    """Reproduce the original trend penalty and drawdown with no initial wealth."""
    clean = returns.replace([np.inf, -np.inf], np.nan).dropna()
    if clean.empty:
        return None, None
    total = float((1 + clean).prod() - 1)
    trend = max(0., float(np.clip(5 + total * 100 / 8, 0, 10)) - (.75 if len(clean) < 60 else 0))
    vol = number(clean.std())
    if not vol:
        return trend, None
    wealth = (1 + clean).cumprod()
    dd = (wealth / wealth.cummax() - 1).min()
    sharpe = clean.mean() * np.sqrt(252) / vol
    risk = .6 * np.clip(5 + sharpe * 1.8, 0, 10) + .4 * np.clip(10 + dd * 100 / 4, 0, 10)
    return trend, float(risk)
