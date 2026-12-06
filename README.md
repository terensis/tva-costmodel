# tva-costmodel

The Terensis cost-model schema and evaluation engine, in one place. Used by:

- **Weather-Backend-Database:** validates the shipped cost-model templates and serves them; it no longer evaluates.
- **tva-mcp-server:** evaluates cost models, the customer's own included, inside the customer's instance. It fetches
  only the price paths of the series a model names, from the backend's `POST /cost-models/prices`.

Pure: no database, no network, no data. The caller supplies a `PriceBook` (`(ref, currency) -> PricePath`).

```bash
pip install -e ".[dev]"
pytest -q
```

Release: bump `version` in `pyproject.toml` and `__version__`, merge, tag `vX.Y.Z`. Dependents pin the tag.
