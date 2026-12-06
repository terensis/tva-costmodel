"""Supplier / product cost models: what price change do a supplier's input-cost moves justify?

A model splits a price into cost components (raw material, energy, freight, ...), each with a share of the OLD price
and a benchmark price series. Each component also says WHEN it was bought (a coverage ladder: tranches with a date
and a share, the rest bought on an open date), once for the base period (what the old price already embeds) and once
for the new period. The justified change is the sum over components of ``share x (new cost / old cost - 1)``.

* ``schema``  the model, coverage ladders and scenarios (pydantic): the one definition of a cost model, used by the
  Terensis backend for its templates and by a customer's instance for the customer's own models
* ``engine``  pure evaluation over an injected ``PriceBook`` (no database, no network)

The package holds no data and makes no call: whoever runs it supplies the prices.
"""

__version__ = "0.1.0"
