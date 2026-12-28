"""Read-only selection of the measurements behind a dashboard score."""
from dataclasses import dataclass
from types import MappingProxyType
from typing import Mapping

from data.scoring import EVIDENCE_VERSIONS, FIXED_V3
from data.etf_flows import from_flow_columns


@dataclass(frozen=True)
class ScoreView:
    result: Mapping
    model: Mapping
    detail: Mapping
    flow: Mapping
    flows: Mapping

    @property
    def version(self):
        return self.result["version"]

    @property
    def quality(self):
        if self.version in FIXED_V3:
            return self.detail["quality"]
        return self.result["coverage"]["holdings_quality"]

    @property
    def completeness(self):
        weight = self.quality.get("constituent_weight")
        joint = self.quality.get("metric_weighted_coverage")
        return joint / weight if weight and weight > 0 and joint is not None else None


def _flow_summary(flow):
    """Adapt verified v3.1 windows without exposing rejected amounts as observations."""
    source = flow["evidence"]
    windows = {}
    for months in (1, 3):
        raw = source["windows"].get(months, {})
        pct = flow.get(f"r{months}_pct")
        verified = bool(raw.get("verified") and pct is not None)
        reason = raw.get("reason") or ("" if verified else "missing_daily_evidence")
        if verified:
            status = raw.get("flow_source", "Verified")
        elif reason.startswith("missing_") or reason == "incomplete_accounting":
            status = "Missing"
        else:
            status = "Quarantined"
        windows[months] = {
            **raw, "verified": verified, "status": status, "reason": reason,
            "flow": raw.get("flow") if verified else None,
            "aum": raw.get("aum") if verified else None,
            "rate": pct / 100 if verified else None,
        }
    # Prior months are diagnostics for the verified three-month calculation.
    prior = [w if w["verified"] and windows[3]["verified"] else {**w, "flow": None, "aum": None}
             for w in source.get("prior_months", [])]
    return {**source, "windows": windows, "prior_months": prior, "partial": {}}


def selected_score(result, flows=None):
    """Share one projection across the panel, clipboard and workbook. Never rescore."""
    if isinstance(result, ScoreView):
        return result
    version = result["version"]
    model = result["versions"][version]
    detail = result[version] if version in FIXED_V3 else result
    if version in EVIDENCE_VERSIONS:
        measured = detail["flow"]
        flows = _flow_summary(measured)
    else:
        measured = result["flow"]
        if flows is not None and "windows" not in flows:
            flows = from_flow_columns(flows)

    flow = {key: value for key, value in measured.items() if key != "evidence"}
    if version in ("v2", *FIXED_V3):
        # The configured variant can differ from the engine's default 'score'.
        parts = model["components"]
        net = parts.loc[parts["Component"] == "Net Flows"]
        part = net.iloc[0] if not net.empty else {}
        flow.update(score=part.get("Score"), reliability=part.get("Reliability", 0.),
                    contribution=part.get("Contribution", 0.))
    return ScoreView(MappingProxyType(result), MappingProxyType(model), MappingProxyType(detail),
                     MappingProxyType(flow), MappingProxyType(flows or {}))
