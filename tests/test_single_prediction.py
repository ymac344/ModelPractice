import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from ml_lab import repository
from ml_lab.engine import default_config, final_fit, split_study
from ml_lab.prediction_ui import comparison_chart, learned_rows
from ml_lab.search import train_search

APP = Path(__file__).resolve().parents[1] / "app.py"


def frozen_example(task):
    n = 90
    frame = pd.DataFrame(
        {
            "price": np.arange(n, dtype=float),
            "sku": ["A", "B", "C"] * 30,
            "sale": ["yes", "no"] * 45,
            "day": pd.date_range("2025-01-01", periods=n).astype(str),
        }
    )
    frame["target"] = frame.price * 3 if task == "Regression" else np.where(frame.price % 3 == 0, "A", "B")
    study = split_study(frame, "target", task)
    cfg = default_config(study)
    cfg.update(
        graph=None,
        feature_rules={
            "price": dict(missing="Exclude row", steps=["Standard"]),
            "sale": dict(kind="Binary", levels=["no", "yes"], missing="Zero", steps=[]),
            "day": dict(date_parts={"Month": "Numerical"}, missing="Most frequent", steps=[]),
            "sku": dict(missing="Most frequent", steps=["One-hot"]),
        },
        formulas=[],
    )
    run = train_search(study, cfg, "Linear / logistic", {})
    run.update(id="R01", label="Test", note="")
    final = final_fit(study, run)
    final["reasoning"] = ""
    return dict(
        study=study,
        config=cfg,
        source_data=frame,
        selected_data=frame,
        runs=[run],
        final=final,
        completed_steps=["project", "dataset", "split", "explore", "pipeline", "train", "final"],
    )


def click(at, label):
    next(b for b in at.button if b.label == label).click().run()
    assert not at.exception
    assert not at.error, [e.value for e in at.error]


@pytest.mark.parametrize("task", ["Regression", "Classification"])
def test_single_prediction_and_row_loading(task):
    state = frozen_example(task)
    project = repository.create_project("Single")
    repository.save_snapshot(project["id"], state, "Frozen")
    at = AppTest.from_file(str(APP), default_timeout=60).run()
    click(at, "Open selected project")
    assert at.sidebar.radio[0].value == "8 · Predict"
    assert [t.label for t in at.tabs] == ["Single observation", "Batch prediction"]
    assert not at.get("plotly_chart")
    assert not any(b.label == "Predict observation" for b in at.button)
    at.number_input(key="pred_one_row").set_value(7)
    click(at, "Load observation")
    assert at.number_input(key="pred_one_field_0").value == 6.0
    assert at.selectbox(key="pred_one_field_1").value == "A"
    assert at.selectbox(key="pred_one_field_2").value == "yes"
    assert at.text_input(key="pred_one_field_3").value == "2025-01-07"
    assert not at.get("plotly_chart")
    click(at, "Predict observation")
    assert len(at.get("plotly_chart")) == 5
    single = at.session_state["single_result"]
    assert "target" not in single["inputs"]
    plots = at.session_state["report_plots"]
    target = json.loads(next(v for k, v in plots.items() if "Target distribution" in k))
    marker = target["layout"]["shapes"][0]
    assert marker["line"]["dash"] == "dash"
    if task == "Regression":
        assert marker["x0"] == pytest.approx(single["prediction"])
    else:
        assert target["layout"]["xaxis"]["ticktext"][marker["x0"]] == single["prediction"]
    averages = at.session_state["pred_learned_averages"][2]
    assert list(averages.index) == list(state["final"]["reference"].index)
    assert not set(averages.index) & set(state["study"]["test"])
    raw = state["source_data"].iloc[[6]]
    model = state["final"]["pipeline"]
    assert single["prediction"] == model.predict(raw)[0]
    if task == "Classification":
        np.testing.assert_allclose(list(single["probabilities"].values()), model.predict_proba(raw)[0])
    assert "predict" in at.session_state["completed_steps"]
    assert len(at.sidebar.radio[0].options) == 8
    assert [m.label for m in at.metric] == ["Predicted target", "Actual target"]
    assert at.metric[1].value == str(raw["target"].iloc[0]).removesuffix(".0")
    assert not any("original row" in c.value for c in at.caption)
    at.number_input(key="pred_one_field_0").set_value(128.0).run()
    assert not at.metric
    assert not at.get("plotly_chart")
    assert any("values changed" in i.value for i in at.info)
    click(at, "Predict observation")
    assert at.session_state["single_result"]["inputs"]["price"] == 128.0
    assert any("Outside the range that the model learned from (" in c.value for c in at.caption)
    assert any("original row 7. You changed price," in c.value for c in at.caption)
    click(at, "Load observation")
    assert not at.get("plotly_chart") and at.number_input(key="pred_one_field_0").value == 6.0
    click(at, "Clear inputs")
    assert not at.metric
    assert at.number_input(key="pred_one_field_0").value is None
    next(b for b in at.button if b.label == "Predict observation").click().run()
    assert any("excludes this row" in e.value for e in at.error)


def test_no_actual_value_without_an_outcome():
    from ml_lab.single_prediction_ui import actual_outcome

    source = pd.DataFrame({"x": [1, 2], "y": [3.5, np.nan]})
    assert actual_outcome(source, "y", 1) == "3.5"
    assert actual_outcome(source, "y", 2) is None
    assert actual_outcome(source, "y", 0) is None
    assert actual_outcome(source[["x"]], "y", 1) is None


def test_dashed_line_has_hover_text_in_every_panel():
    outcomes = pd.DataFrame({"Observed": [1.0, 2.0, 3.0], "Predicted": [1.5, 2.0, 2.5]})
    for values, value, kind in ((pd.Series([1.0, 2.0, 3.0]), 9.0, "Numeric"), (pd.Series(["2025-01-01", "2025-01-08", "2025-01-15"]), "2026-01-01", "Date"), (pd.Series(["a", "b", "b"]), "a", "Categorical")):
        fig, _ = comparison_chart(values, value, kind, outcomes, line_text=f"f = {value}")
        traces = [t for t in fig.data if t.hovertemplate and t.hovertemplate.startswith(f"f = {value}")]
        assert [t.yaxis for t in traces] == ["y", "y2"]
        assert all(t.x[0] == fig.layout.shapes[0].x0 for t in traces)


def test_app_loads_updated_modules():
    import sys

    kept = {k: v for k, v in sys.modules.items() if k.split(".")[0] == "ml_lab"}
    package = kept["ml_lab"]
    versions = package.LOADED
    try:
        package.LOADED = {}
        assert not AppTest.from_file(str(APP), default_timeout=60).run().exception
        assert sys.modules["ml_lab"] is not package
        assert sys.modules["ml_lab.search"] is not kept["ml_lab.search"]
    finally:
        package.LOADED = versions
        for name in [m for m in sys.modules if m.split(".")[0] == "ml_lab"]:
            del sys.modules[name]
        sys.modules.update(kept)


def test_histograms_and_rare_category():
    numeric, summary = comparison_chart(pd.Series([0, 1, 2, 3, np.nan]), 1, "Numeric")
    assert sum(numeric.data[0].y) == 4
    assert numeric.layout.shapes[0].x0 == 1
    assert "50.000%" in summary
    category, summary = comparison_chart(pd.Series(list("abcdefghijk")), "k", "Categorical")
    assert "k" in category.layout.xaxis.ticktext
    assert sum(category.data[0].y) == 11
    assert "9.091%" in summary
    _, summary = comparison_chart(pd.Series(["a", "b"]), "unseen", "Categorical")
    assert "does not appear" in summary


def test_training_averages_follow_histogram_bins_and_ignore_missing_values():
    x = pd.Series([10.0, 20.0, 10.0, 20.0, np.nan], index=[9, 5, 2, 1, 7])
    outcomes = pd.DataFrame(
        {"Observed": [2.0, 4.0, 6.0, 8.0, 90.0], "Predicted": [1.0, 3.0, 5.0, 7.0, 99.0]}, index=x.index
    )
    chart, _ = comparison_chart(x, 13.0, "Numeric", outcomes)
    assert list(chart.data[0].y) == [2, 2]
    assert list(chart.data[1].y) == [4.0, 6.0]
    assert list(chart.data[2].y) == [3.0, 5.0]
    assert chart.layout.shapes[0].x0 == 13.0
    labels = pd.Series(["A", "B", "A", "B", None], index=x.index)
    chart, _ = comparison_chart(labels, "C", "Categorical", outcomes)
    assert list(chart.data[0].y) == [2, 2, 0]
    np.testing.assert_allclose(chart.data[-1].y, [3.0, 5.0, np.nan])


def test_class_averages_without_probabilities():
    from sklearn.svm import SVC

    from ml_lab.prediction_ui import learned_outcomes

    train = pd.DataFrame({"x": [1, 2, 3, 4], "class": ["a", "a", "b", "b"]})
    model = SVC().fit(train[["x"]], train["class"])
    rates = learned_outcomes(model, train, "class", "a")
    assert list(rates["Observed share"]) == [1, 1, 0, 0]
    assert list(rates["Predicted share"]) == list(model.predict(train[["x"]]) == "a")


def test_editors_return_the_original_types():
    from ml_lab.single_prediction_ui import field_value, raw_values

    source = pd.DataFrame({"promo": [True, False], "sku": [30, 31], "count": [2, 3], "price": [1.5, np.nan], "color": ["a", None]})
    fields = [("promo", "Numeric", ""), ("sku", "Categorical", ""), ("count", "Numeric", ""), ("price", "Numeric", ""), ("color", "Categorical", "")]
    for i in range(2):
        entries = {n: field_value(source[n].iloc[i], k, source[n].dtype == bool) for n, k, _ in fields}
        restored = pd.DataFrame([raw_values(fields, entries, source)])
        for name in source:
            pd.testing.assert_series_equal(restored[name], source[name].iloc[[i]].reset_index(drop=True), check_dtype=name != "color")


@pytest.mark.parametrize("missing", ["Exclude row", "Keep missing"])
def test_single_prediction_matches_final_test_with_lags(missing):
    from ml_lab.artifacts import predict_batch
    from ml_lab.lag_history import with_known_history

    rng = np.random.default_rng(1)
    frame = pd.DataFrame({"week": np.repeat(np.arange(40), 3), "sku": np.tile(["A", "B", "C"], 40), "price": rng.uniform(1, 9, 120)})
    frame["sales"] = frame.groupby("sku").price.shift(1).fillna(5) * 10 + frame.price
    study = split_study(frame, "sales", "Regression", split_strategy="Sequential", sort_order=[{"column": "week", "ascending": True}])
    cfg = default_config(study)
    lag = dict(time="week", match=["sku"], name="price_lag_2", kind="Numeric", periods=2, cumulative=True, steps=[], missing=missing)
    cfg.update(graph=None, formulas=[], numeric=["week", "price"], categorical=["sku"], feature_rules={
        "week": dict(missing="Keep missing", steps=[]), "sku": dict(missing="Missing label", steps=["One-hot"]),
        "price": dict(missing="Keep missing", steps=[], lag=lag)})
    final = final_fit(study, {**train_search(study, cfg, "Decision tree", {}), "id": "R01"})
    meta = {"config": cfg, "features": ["week", "price", "sku"]}
    np.testing.assert_array_equal(learned_rows(study, cfg).index, final["reference"].index)
    before = {k: list(v) for k, v in final["pipeline"].named_steps["features"].fitted_["lag_history"].items()}
    model = with_known_history(final["pipeline"], meta, study["data"])
    singles = [predict_batch(model, meta, study["data"].loc[[i], meta["features"]])["prediction"].iloc[0] for i in final["test_ids"]]
    np.testing.assert_allclose(singles, final["predictions"])
    assert final["pipeline"].named_steps["features"].fitted_["lag_history"] == before
