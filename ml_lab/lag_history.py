"""Let a single prediction look up earlier periods in all the data, not only in the rows used to fit the model."""
import copy

from ml_lab.feature_steps import eligible_rows, lag_requests


def with_known_history(model, meta, data):
    """Return a copy of the model that knows the earlier inputs of every row. Nothing is fitted again.

    Only inputs of earlier periods are used, as in the final test, never outcomes.
    """
    cfg = meta["config"]
    requests = lag_requests(cfg.get("feature_rules", {}))
    if not requests or not set(meta["features"]) <= set(data):
        return model
    first = next(iter(requests.values()))
    columns = [first["time"], *first.get("match", []), *requests]
    rows = data[meta["features"]]
    features = copy.copy(model.named_steps["features"])
    base = features._base(rows.iloc[eligible_rows(rows, cfg)])
    features.fitted_ = {**features.fitted_, "lag_history": {c: base[c].tolist() for c in columns}}
    result = copy.copy(model)
    result.steps = [(name, features if name == "features" else step) for name, step in model.steps]
    return result
