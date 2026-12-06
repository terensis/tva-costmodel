"""Pure cost-model evaluation: no database, no network. Prices come from an injected ``PriceBook``.

For each component the cost of a period is the share-weighted price over its coverage ladder::

    cost = sum_k share_k * price(ref_k, when_k)        (tranches, then the rest on the period's open day)

``old`` is the base period (opens on ``model.base_date``), ``new`` the new period (opens on ``as_of``). The component
change is ``new / old - 1`` and the model's justified change is ``sum_i share_i * change_i``. A component whose price
cannot be found is a gap (``unavailable``), never an estimate: the result is then ``partial`` and names what is missing.
A component with no benchmark takes a manual ``fixed_change`` and is flagged ``manual``.
"""

from __future__ import annotations

from bisect import bisect_right
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from datetime import date
from typing import Any

from .schema import (
    Component,
    CostModel,
    Coverage,
    Scenario,
    check_shares,
)

_EPS = 1e-9
# The longest silence between two quotes of a series that is still carried forward (holidays, thin markets).
MAX_QUOTE_GAP_DAYS = 45


class ModelError(ValueError):
    """The model or scenario cannot be evaluated at all (a client error), as opposed to a gap in one component."""


class PriceUnavailable(Exception):
    """A series cannot be resolved or has no data; ``code`` is a ledger code (``no_series``, ``unit_unresolved``,
    ``fx_missing``)."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(code, message)  # all args: pickle/copy-safe
        self.code = code

    def __str__(self) -> str:
        return str(self.args[1])


@dataclass(frozen=True)
class PricePath:
    ref: str
    points: tuple[tuple[date, float], ...]  # ascending by date, already in ``currency`` when one was asked for
    unit: str
    source: str
    currency: str | None = None


# (series reference, currency to convert to or None) -> the price path; raises PriceUnavailable
PriceBook = Callable[[str, str | None], PricePath]


@dataclass(frozen=True)
class UsedPrice:
    period: str  # "base" | "new"
    when: date
    price_date: date | None  # the observation used (None for a stated price)
    price: float
    weight: float
    ref: str | None
    stated: bool


@dataclass
class ComponentResult:
    id: str
    label: str
    kind: str
    share: float
    status: str  # "ok" | "unavailable"
    basis: str  # "series" | "manual" | "none"
    change: float | None = None
    contribution: float | None = None
    old_cost: float | None = None
    new_cost: float | None = None
    assumed: bool = False
    used: list[UsedPrice] = field(default_factory=list)
    gaps: list[dict[str, str]] = field(default_factory=list)


@dataclass
class ScenarioResult:
    id: str
    name: str
    status: str  # "ok" | "partial" | "unavailable"
    justified: float | None  # fraction; over the components with status ok when partial
    covered_share: float
    ask: float | None
    unexplained: float | None  # ask - justified; only when status is ok
    components: list[ComponentResult]
    ledger: list[dict[str, str]]


class _Gap(Exception):
    def __init__(self, code: str, message: str) -> None:
        super().__init__(code, message)
        self.code = code

    def __str__(self) -> str:
        return str(self.args[1])


class _Lookup:
    """Price on or before a day, within the component's tolerance; remembers each path it was given."""

    def __init__(self, book: PriceBook) -> None:
        self._book = book
        self._paths: dict[tuple[str, str | None], tuple[PricePath, list[date]]] = {}

    def path(self, ref: str, currency: str | None) -> PricePath:
        return self._get(ref, currency)[0]

    def _get(self, ref: str, currency: str | None) -> tuple[PricePath, list[date]]:
        key = (ref, currency)
        if key not in self._paths:
            try:
                path = self._book(ref, currency)
            except PriceUnavailable as exc:
                raise _Gap(exc.code, str(exc)) from exc
            self._paths[key] = (path, [d for d, _v in path.points])
        return self._paths[key]

    def at(self, ref: str, currency: str | None, day: date, tolerance: int) -> tuple[date, float]:
        path, dates = self._get(ref, currency)
        i = bisect_right(dates, day) - 1
        if i < 0:
            first = dates[0].isoformat() if dates else "none"
            raise _Gap("no_price", f"{ref} has no price on or before {day} (first observation {first})")
        # A price that is older than the tolerance is stale only when the series has nothing newer to say. A day inside
        # a gap the series later closes (a holiday, an illiquid spell) is priced at the last quote in force.
        later = dates[i + 1] if i + 1 < len(dates) else None
        carried = later is not None and (later - dates[i]).days <= MAX_QUOTE_GAP_DAYS
        if (day - dates[i]).days > tolerance and not carried:
            raise _Gap(
                "stale",
                f"{ref}: the latest price on or before {day} is {dates[i]}, more than {tolerance} days earlier",
            )
        return path.points[i]

    def paths(self) -> list[PricePath]:
        return [p for p, _d in self._paths.values()]


def _ladder_cost(
    comp: Component,
    cov: Coverage,
    period: str,
    open_day: date,
    lookup: _Lookup,
    used: list[UsedPrice],
) -> float:
    items: list[tuple[date, float, str | None, float | None]] = [
        (t.when, t.share, t.ref, t.price) for t in cov.tranches
    ]
    rest = 1.0 - sum(t.share for t in cov.tranches)
    if rest > _EPS:
        items.append((cov.rest.when or open_day, rest, cov.rest.ref, cov.rest.price))
    cost = 0.0
    for when, weight, ref, price in items:
        if price is not None:
            used.append(UsedPrice(period, when, None, price, weight, ref or comp.benchmark, True))
            cost += weight * price
            continue
        series = ref or comp.benchmark
        if series is None:
            raise _Gap("no_benchmark", f"'{comp.id}' has no benchmark series and no stated price")
        price_date, value = lookup.at(series, comp.currency, when, comp.tolerance_days)
        used.append(UsedPrice(period, when, price_date, value, weight, series, False))
        cost += weight * value
    return cost


def _component(
    comp: Component,
    share: float,
    fixed: float | None,
    base: Coverage,
    new: Coverage,
    base_open: date,
    new_open: date,
    lookup: _Lookup,
) -> ComponentResult:
    result = ComponentResult(comp.id, comp.label, comp.kind, share, "ok", "series", assumed=comp.assumed)
    try:
        if fixed is not None or comp.benchmark is None:
            manual = fixed if fixed is not None else comp.fixed_change
            if manual is None:
                raise _Gap(
                    "no_benchmark",
                    f"'{comp.id}' has neither a benchmark series nor a manual change",
                )
            result.basis, result.change, result.assumed = "manual", manual, True
        else:
            old_cost = _ladder_cost(comp, base, "base", base_open, lookup, result.used)
            new_cost = _ladder_cost(comp, new, "new", new_open, lookup, result.used)
            if old_cost <= 0:
                raise _Gap(
                    "bad_base",
                    f"'{comp.id}' has a base cost of {old_cost}; a change cannot be formed",
                )
            result.old_cost, result.new_cost = old_cost, new_cost
            result.change = new_cost / old_cost - 1.0
        result.contribution = share * result.change
    except _Gap as gap:
        result.status, result.basis, result.change, result.contribution = (
            "unavailable",
            "none",
            None,
            None,
        )
        result.gaps.append({"code": gap.code, "component": comp.id, "message": str(gap)})
    return result


def evaluate_scenario(
    model: CostModel,
    scenario: Scenario,
    book_or_lookup: PriceBook | _Lookup,
    as_of: date,
    ask: float | None,
) -> ScenarioResult:
    if model.base_date is None:
        raise ModelError("the model has no base_date (when the current price was agreed)")
    if model.base_date > as_of:
        raise ModelError(f"base_date {model.base_date} is after the evaluation date {as_of}")
    ids = {c.id for c in model.components}
    overrides: list[tuple[str, Mapping[str, Any]]] = [
        ("new", scenario.new),
        ("base", scenario.base),
        ("shares", scenario.shares),
        ("fixed_change", scenario.fixed_change),
    ]
    for label, keys in overrides:
        unknown = sorted(set(keys) - ids)
        if unknown:
            raise ModelError(f"scenario '{scenario.id}' {label} names unknown components: {', '.join(unknown)}")
    shares = {c.id: scenario.shares.get(c.id, c.share) for c in model.components}
    try:
        check_shares(shares)
    except ValueError as exc:
        raise ModelError(f"scenario '{scenario.id}': {exc}") from exc
    lookup = book_or_lookup if isinstance(book_or_lookup, _Lookup) else _Lookup(book_or_lookup)
    components = [
        _component(
            c,
            shares[c.id],
            scenario.fixed_change.get(c.id),
            scenario.base.get(c.id, c.base),
            scenario.new.get(c.id, c.new),
            model.base_date,
            as_of,
            lookup,
        )
        for c in model.components
    ]
    ok = [c for c in components if c.status == "ok"]
    covered = sum(c.share for c in ok)
    status = "ok" if len(ok) == len(components) else ("partial" if ok else "unavailable")
    justified = sum(c.contribution or 0.0 for c in ok) if ok else None
    unexplained = ask - justified if status == "ok" and ask is not None and justified is not None else None
    ledger = [g for c in components for g in c.gaps]
    return ScenarioResult(
        scenario.id,
        scenario.name or scenario.id,
        status,
        justified,
        covered,
        ask,
        unexplained,
        components,
        ledger,
    )


@dataclass
class Evaluation:
    as_of: date
    base_date: date
    scenarios: list[ScenarioResult]
    paths: list[PricePath]


def evaluate(
    model: CostModel,
    scenarios: list[Scenario],
    book: PriceBook,
    as_of: date,
    ask: float | None = None,
) -> Evaluation:
    """The model as entered (scenario id ``model``) followed by each scenario. ``ask`` is a fraction (0.15 = +15%)."""
    ids = [s.id for s in scenarios]
    if len(set(ids)) != len(ids) or "model" in ids:
        raise ModelError("scenario ids must be unique and not 'model'")
    lookup = _Lookup(book)
    runs = [Scenario(id="model", name="Model as entered")] + list(scenarios)
    results = [evaluate_scenario(model, s, lookup, as_of, ask) for s in runs]
    assert model.base_date is not None  # evaluate_scenario refuses a model without one
    return Evaluation(as_of, model.base_date, results, lookup.paths())


def _pct(x: float | None) -> float | None:
    return None if x is None else round(x * 100.0, 2)


def view(ev: Evaluation, since: date | None = None) -> dict[str, Any]:
    """JSON-ready form: percentages (not fractions), the prices used, the ledger and the series history."""

    def component(c: ComponentResult) -> dict[str, Any]:
        return {
            "id": c.id,
            "label": c.label,
            "kind": c.kind,
            "share_pct": _pct(c.share),
            "status": c.status,
            "basis": c.basis,
            "assumed": c.assumed,
            "change_pct": _pct(c.change),
            "contribution_pct": _pct(c.contribution),
            "old_cost": None if c.old_cost is None else round(c.old_cost, 4),
            "new_cost": None if c.new_cost is None else round(c.new_cost, 4),
            "used": [
                {
                    "period": u.period,
                    "when": u.when.isoformat(),
                    "price_date": u.price_date.isoformat() if u.price_date else None,
                    "price": round(u.price, 4),
                    "weight_pct": _pct(u.weight),
                    "ref": u.ref,
                    "stated": u.stated,
                }
                for u in c.used
            ],
            "gaps": c.gaps,
        }

    return {
        "as_of": ev.as_of.isoformat(),
        "base_date": ev.base_date.isoformat(),
        "scenarios": [
            {
                "id": s.id,
                "name": s.name,
                "status": s.status,
                "justified_pct": _pct(s.justified),
                "covered_share_pct": _pct(s.covered_share),
                "ask_pct": _pct(s.ask),
                "unexplained_pct": _pct(s.unexplained),
                "components": [component(c) for c in s.components],
                "ledger": s.ledger,
            }
            for s in ev.scenarios
        ],
        "series": [
            {
                "ref": p.ref,
                "currency": p.currency,
                "unit": p.unit,
                "source": p.source,
                "points": [[d.isoformat(), round(v, 4)] for d, v in p.points if since is None or d >= since],
            }
            for p in ev.paths
        ],
    }
