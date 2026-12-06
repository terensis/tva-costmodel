"""Cost-model engine: the Vesper wheat arithmetic as golden vectors, coverage ladders, gaps. No database."""

from __future__ import annotations

from datetime import date, timedelta

import pytest
from pydantic import ValidationError

from tva_costmodel.engine import (
    ModelError,
    PricePath,
    PriceUnavailable,
    evaluate,
    view,
)
from tva_costmodel.schema import Component, CostModel, Coverage, Scenario, Tranche


def _path(ref: str, points: dict[str, float]) -> PricePath:
    return PricePath(ref, tuple(sorted((date.fromisoformat(d), v) for d, v in points.items())), "EUR/t", "test")


SERIES = {
    "futures:milling_wheat": _path(
        "futures:milling_wheat", {"2026-05-04": 213.50, "2026-08-03": 250.0, "2026-11-02": 228.25}
    ),
    "macro:GAS": _path("macro:GAS", {"2026-05-04": 100.0, "2026-11-02": 108.4}),
    "macro:POWER": _path("macro:POWER", {"2026-05-04": 100.0, "2026-11-02": 148.5}),
}


def _book(ref: str, currency: str | None) -> PricePath:
    if ref not in SERIES:
        raise PriceUnavailable("no_series", f"{ref} unknown")
    return SERIES[ref]


def _vesper(energy: str = "macro:GAS") -> CostModel:
    return CostModel(
        base_date=date(2026, 5, 4),
        components=[
            Component(
                id="grain",
                label="Grain",
                kind="raw_material",
                share=0.7,
                benchmark="futures:milling_wheat",
            ),
            Component(id="energy", label="Energy", kind="energy", share=0.1, benchmark=energy),
            Component(
                id="other",
                label="Labour, packaging, margin",
                share=0.2,
                fixed_change=0.0,
                assumed=True,
            ),
        ],
    )


AS_OF = date(2026, 11, 2)


def test_vesper_gas_case_is_about_5_7_percent():
    s = evaluate(_vesper(), [], _book, AS_OF, ask=0.10).scenarios[0]
    assert s.status == "ok"
    assert s.justified == pytest.approx(0.7 * (228.25 / 213.50 - 1) + 0.1 * 0.084, abs=1e-9)
    assert round(s.justified * 100, 1) == 5.7
    assert round(s.unexplained * 100, 1) == 4.3  # the request is 10%: about 4.3 points are not explained


def test_vesper_power_case_is_about_9_7_percent():
    s = evaluate(_vesper("macro:POWER"), [], _book, AS_OF).scenarios[0]
    assert round(s.justified * 100, 1) == 9.7


def test_ladder_all_at_peak_against_ratable():
    peak = Coverage(tranches=[Tranche(when=date(2026, 8, 3), share=1.0)])
    ratable = Coverage(
        tranches=[
            Tranche(when=date(2026, 5, 4), share=0.5),
            Tranche(when=date(2026, 11, 2), share=0.5),
        ]
    )
    ev = evaluate(
        _vesper(),
        [Scenario(id="peak", new={"grain": peak}), Scenario(id="ratable", new={"grain": ratable})],
        _book,
        AS_OF,
    )
    by = {s.id: s for s in ev.scenarios}
    assert by["peak"].components[0].change == pytest.approx(250.0 / 213.50 - 1)
    assert by["ratable"].components[0].change == pytest.approx((0.5 * 213.50 + 0.5 * 228.25) / 213.50 - 1)
    assert by["peak"].justified > by["model"].justified > by["ratable"].justified


def test_rest_share_is_bought_on_the_open_day_and_a_stated_price_wins():
    cov = Coverage(tranches=[Tranche(when=date(2026, 8, 3), share=0.4, price=240.0)])
    comp = _vesper().components[0].model_copy(update={"new": cov})
    model = CostModel(base_date=date(2026, 5, 4), components=[comp.model_copy(update={"share": 1.0})])
    c = evaluate(model, [], _book, AS_OF).scenarios[0].components[0]
    assert c.new_cost == pytest.approx(0.4 * 240.0 + 0.6 * 228.25)
    assert [u.stated for u in c.used if u.period == "new"] == [True, False]


def test_a_missing_series_is_a_gap_not_an_estimate():
    model = _vesper("macro:UNKNOWN")
    s = evaluate(model, [], _book, AS_OF, ask=0.10).scenarios[0]
    assert s.status == "partial"
    assert s.covered_share == pytest.approx(0.9)
    assert s.unexplained is None
    assert s.ledger[0]["code"] == "no_series" and s.ledger[0]["component"] == "energy"


def test_stale_price_is_a_gap():
    series = dict(SERIES, **{"macro:GAS": _path("macro:GAS", {"2026-05-04": 100.0, "2026-09-01": 105.0})})
    s = evaluate(_vesper(), [], lambda r, c: series[r], AS_OF).scenarios[0]
    assert s.ledger[0]["code"] == "stale"


def test_a_holiday_gap_that_the_series_closes_is_carried_forward_not_a_gap():
    gap = _path("macro:GAS", {"2025-12-15": 100.0, "2026-01-05": 101.0, "2026-11-02": 108.4})
    model = _vesper()
    model.base_date = date(2026, 1, 1)
    s = evaluate(model, [], lambda r, c: gap if r == "macro:GAS" else SERIES[r], AS_OF).scenarios[0]
    energy = next(c for c in s.components if c.id == "energy")
    assert not [g for g in s.ledger if g["component"] == "energy"]
    assert energy.status == "ok" and energy.used[0].price_date == date(2025, 12, 15)


def test_a_silence_longer_than_the_cap_is_still_a_gap():
    gap = _path("macro:GAS", {"2025-10-01": 100.0, "2026-03-01": 101.0, "2026-11-02": 108.4})
    model = _vesper()
    model.base_date = date(2026, 1, 1)
    s = evaluate(model, [], lambda r, c: gap if r == "macro:GAS" else SERIES[r], AS_OF).scenarios[0]
    assert [g["code"] for g in s.ledger if g["component"] == "energy"] == ["stale"]


def test_scenario_what_ifs_on_shares_and_manual_changes():
    s = Scenario(id="w", shares={"grain": 0.6, "energy": 0.2}, fixed_change={"energy": 0.5})
    r = {x.id: x for x in evaluate(_vesper(), [s], _book, AS_OF).scenarios}["w"]
    assert r.justified == pytest.approx(0.6 * (228.25 / 213.50 - 1) + 0.2 * 0.5)
    assert r.components[1].basis == "manual"


def test_model_errors():
    with pytest.raises(ValueError):
        CostModel(components=[Component(id="a", label="a", share=0.5, fixed_change=0)])  # shares do not add up
    with pytest.raises(ValueError):
        Coverage(tranches=[Tranche(when=AS_OF, share=0.7), Tranche(when=AS_OF, share=0.7)])
    no_base = CostModel(components=[Component(id="a", label="a", share=1.0, fixed_change=0.0)])
    with pytest.raises(ModelError):
        evaluate(no_base, [], _book, AS_OF)
    with pytest.raises(ModelError):
        evaluate(_vesper(), [Scenario(id="x", shares={"nope": 1.0})], _book, AS_OF)
    with pytest.raises(ModelError):
        evaluate(_vesper(), [Scenario(id="model")], _book, AS_OF)


def test_view_reports_percentages_and_series_since():
    out = view(evaluate(_vesper(), [], _book, AS_OF, ask=0.10), since=AS_OF - timedelta(days=30))
    s = out["scenarios"][0]
    assert s["justified_pct"] == 5.68 and s["ask_pct"] == 10.0 and s["unexplained_pct"] == 4.32
    wheat = next(x for x in out["series"] if x["ref"] == "futures:milling_wheat")
    assert wheat["points"] == [["2026-11-02", 228.25]]


def test_tolerance_fits_slow_series_but_catches_typos():
    assert Component(id="lci", label="Labour", share=1.0, benchmark="macro:X", tolerance_days=180).tolerance_days == 180
    with pytest.raises(ValidationError):
        Component(id="lci", label="Labour", share=1.0, benchmark="macro:X", tolerance_days=1800)
