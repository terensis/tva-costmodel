"""The cost-model definition: components, coverage ladders and scenarios (what a tenant stores and sends)."""

from __future__ import annotations

import re
from datetime import date
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

SHARE_SUM_TOLERANCE = 0.005  # component shares must add up to 1 within half a percentage point
_ID = re.compile(r"^[a-z][a-z0-9_]{0,39}$")
_REF = re.compile(r"^(futures|macro|cash):[A-Za-z0-9_.\-]+(@(front|\d{4}-\d{2}))?$")

ComponentKind = Literal["raw_material", "energy", "freight", "chemicals", "packaging", "labour", "margin", "other"]


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


def _check_ref(value: str | None) -> str | None:
    if value is not None and not _REF.match(value):
        raise ValueError(
            f"'{value}' is not a series reference (futures:<key>[@front|@YYYY-MM], cash:<slug>, macro:<ID>)"
        )
    return value


class Tranche(_Strict):
    """A part of the annual need bought on one day: at the benchmark's price on ``when``, from ``ref`` instead of the
    component's benchmark (e.g. a dated futures contract), or at a fixed ``price`` the supplier states."""

    when: date
    share: float = Field(gt=0, le=1, description="Share of the annual need, 0-1")
    ref: str | None = None
    price: float | None = Field(None, gt=0, description="A stated purchase price, in the benchmark's currency")

    _ref = field_validator("ref")(_check_ref)


class Rest(_Strict):
    """What is not covered by tranches: bought (or still to be bought) on ``when``, default the period's open day
    (the base date for the base period, the as-of date for the new period)."""

    when: date | None = None
    ref: str | None = None
    price: float | None = Field(None, gt=0)

    _ref = field_validator("ref")(_check_ref)


class Coverage(_Strict):
    tranches: list[Tranche] = Field(default_factory=list)
    rest: Rest = Field(default_factory=lambda: Rest(when=None, ref=None, price=None))

    @model_validator(mode="after")
    def _within_one(self) -> Coverage:
        if sum(t.share for t in self.tranches) > 1 + 1e-9:
            raise ValueError("the tranche shares add up to more than 1")
        return self


class Component(_Strict):
    id: str
    label: str
    kind: ComponentKind = "other"
    share: float = Field(ge=0, le=1, description="Share of the OLD price, 0-1")
    benchmark: str | None = Field(None, description="Series reference; None = a manual change (fixed_change)")
    currency: str | None = Field(
        None,
        min_length=3,
        max_length=3,
        description="Convert the benchmark to this currency at each price date first",
    )
    fixed_change: float | None = Field(None, description="Manual relative change of the component cost, 0.03 = +3%")
    tolerance_days: int = Field(
        10,
        ge=0,
        le=1100,
        description="How stale a price may be on the day it is looked up. Set it from how late the series is "
        "published: a quarterly index public 80 days after its quarter can be about 171 days old before the next "
        "value appears; an annual one about three years. The cap only catches typos.",
    )
    assumed: bool = Field(
        False,
        description="The share or the change is an assumption, not a stated or measured figure",
    )
    note: str = ""
    base: Coverage = Field(default_factory=Coverage)
    new: Coverage = Field(default_factory=Coverage)

    _benchmark = field_validator("benchmark")(_check_ref)

    @field_validator("id")
    @classmethod
    def _lower_snake(cls, v: str) -> str:
        if not _ID.match(v):
            raise ValueError(f"id '{v}' must be lower_snake")
        return v

    @field_validator("currency")
    @classmethod
    def _upper(cls, v: str | None) -> str | None:
        return v.upper() if v else v


class CostModel(_Strict):
    name: str = ""
    product: str = ""
    currency: str = "EUR"
    base_date: date | None = Field(None, description="When the current price was agreed; the base period opens here")
    components: list[Component] = Field(min_length=1)

    @model_validator(mode="after")
    def _shares(self) -> CostModel:
        ids = [c.id for c in self.components]
        if len(set(ids)) != len(ids):
            raise ValueError("component ids must be unique")
        check_shares({c.id: c.share for c in self.components})
        return self


class Scenario(_Strict):
    """A what-if on top of the model: other coverage, other shares, other manual changes, per component id."""

    id: str
    name: str = ""
    new: dict[str, Coverage] = Field(default_factory=dict)
    base: dict[str, Coverage] = Field(default_factory=dict)
    shares: dict[str, float] = Field(default_factory=dict)
    fixed_change: dict[str, float] = Field(default_factory=dict)


def check_shares(shares: dict[str, float]) -> None:
    total = sum(shares.values())
    if abs(total - 1.0) > SHARE_SUM_TOLERANCE:
        raise ValueError(f"the component shares add up to {total:.3f}, not 1")
