"""Load one observation into an editable table and score it with the frozen model."""

from html import escape

import numpy as np
import pandas as pd
import streamlit as st

from ml_lab.artifacts import predict_batch
from ml_lab.display import dataframe, display_value, plot
from ml_lab.feature_steps import binary_labels, lag_requests, parse_dates, prepare_rows
from ml_lab.lag_history import with_known_history
from ml_lab.missing import replace_markers
from ml_lab.prediction_ui import comparison_chart, filtered_rows, input_kind, learned_outcomes, learned_rows, plain_text, show_target
from ml_lab.progress import complete
from ml_lab.row_labels import label as plain_label

# The raw row in the table: 0 after clearing it, absent before the first load.
LOADED = "pred_one_loaded"
SHOWN = "pred_one_shown"
WIDTHS = [2, 2, 3]


def field_value(value, kind, boolean=False):
    if boolean:
        return bool(value) if pd.notna(value) else False
    if pd.isna(value):
        return "" if kind == "Date" else None
    if kind == "Numeric":
        numeric = pd.to_numeric(value, errors="coerce")
        return float(numeric) if np.isfinite(numeric) else None
    if kind == "Binary":
        return str(binary_labels(pd.Series([value])).iloc[0])
    return str(value)


def input_field(name, kind, source, key):
    """An editor that fits the type: checkbox, number, date or menu."""
    hidden = {"label_visibility": "collapsed", "key": key}
    if pd.api.types.is_bool_dtype(source):
        return st.checkbox(name, help="Checked means True.", **hidden)
    if kind == "Numeric":
        return st.number_input(name, value=None, format="%.3f", placeholder="Missing", help="Enter the raw measurement in its original units. Leave blank for missing.", **hidden)
    if kind == "Date":
        return st.text_input(name, placeholder="YYYY-MM-DD", help="Enter the original date or timestamp. Leave blank for missing.", **hidden)
    labels = binary_labels(source) if kind == "Binary" else source.astype("string")
    return st.selectbox(
        name,
        labels.dropna().unique().tolist(),
        index=None,
        accept_new_options=kind != "Binary",
        placeholder="Missing",
        help="Choose a raw category. Clear the selection to use a missing value.",
        **hidden,
    )


def observation_table(fields, source, loaded):
    """One row per input: its name, the value in the data, and the value to use."""
    entries = {}
    with st.container(border=True, height=620 if len(fields) > 10 else "content"):
        head = st.columns(WIDTHS)
        head[0].markdown("**Feature**")
        head[1].markdown("**Value in the data**")
        head[2].markdown("**Value to use**", help="Change any value before predicting. Leave it blank for a missing value.")
        for name, kind, key in fields:
            row = st.columns(WIDTHS, vertical_alignment="center")
            row[0].markdown(plain_text(name))
            row[1].markdown(plain_text(plain_label(source[name].iloc[loaded - 1])) if loaded else "—")
            with row[2]:
                entries[name] = input_field(name, kind, source[name], key)
    return entries


def raw_values(fields, entries, source):
    """Return the entries with the types of the original data."""
    values = {}
    for name, kind, _ in fields:
        value = entries[name]
        if value is None or value == "":
            value = np.nan
        elif isinstance(value, bool):
            pass
        elif kind == "Date" and pd.isna(parse_dates(pd.Series([value])).iloc[0]):
            raise ValueError(f"{name}: enter a valid date or leave it blank.")
        elif kind == "Numeric" and pd.api.types.is_integer_dtype(source[name]) and float(value).is_integer():
            value = int(value)
        elif kind == "Categorical" and pd.api.types.is_numeric_dtype(source[name]):
            value = pd.to_numeric(value)
        values[name] = value
    return values


def earlier_values(model, meta, values):
    """The lagged inputs that the model finds for this observation, in original units."""
    raw = pd.DataFrame([values])[meta["features"]]
    rows, _ = prepare_rows(raw, meta["config"], model.named_steps["features"].fitted_, batch=True)
    return ", ".join(f"{plain_text(name)} = {plain_text(display_value(value))}" for name, value in rows.iloc[0, raw.shape[1]:].items())


def actual_outcome(source, target, loaded):
    """The recorded outcome of the loaded row, if the data has one."""
    if not loaded or target not in source:
        return None
    value = source[target].iloc[loaded - 1]
    return None if pd.isna(value) else plain_label(value)


def changed_features(fields, entries, source, loaded):
    return [
        name
        for name, kind, _ in fields
        if entries[name] != field_value(source[name].iloc[loaded - 1], kind, pd.api.types.is_bool_dtype(source[name]))
    ]


def feature_charts(study, model, cfg, known, fields, entries):
    classification = study["task"] == "Classification"
    st.markdown(
        "**Feature distributions and averages**",
        help="Each group includes the rows with the same category or values in the same interval. Differences can reflect other features that vary across groups.",
    )
    st.caption(
        "The plots show the data that the final model learned from: the training and validation rows, never the test rows. Bars count rows. The lower chart compares their observed and predicted averages. The gold dashed line marks your input, clipped at the nearest edge for outliers. Use Filter to limit a plot to some rows, such as one product."
    )
    label = None
    if classification:
        classes = list(model.classes_)
        label = st.selectbox(
            "Class for feature charts",
            classes,
            index=len(classes) - 1,
            key="pred_one_class",
            help="Compare the share of actual outcomes in this class with the model’s average probability or predicted share. This choice does not change the prediction.",
        )
    cached = st.session_state.get("pred_learned_averages")
    if cached is None or cached[0] is not model or cached[1] != label:
        cached = (model, label, learned_outcomes(model, known, study["target"], label))
        st.session_state["pred_learned_averages"] = cached
    cols = st.columns(min(2, len(fields)))
    for i, (name, kind, _) in enumerate(fields):
        current = entries[name]
        if current == "" or current is None:
            current = np.nan
        elif isinstance(current, bool) and kind == "Numeric":
            current = float(current)
        current = replace_markers(pd.DataFrame({name: [current]}), cfg.get("missing_rules"))[name].iloc[0]
        with cols[i % len(cols)].container(border=True):
            st.markdown("**" + plain_text(name) + "**")
            rows, conditions = filtered_rows(known, name, kind, f"pred_one_filter_{i}")
            if rows.empty:
                continue
            fig, summary = comparison_chart(rows[name], current, kind, cached[2].loc[rows.index], rates=classification,
                                            filtered=bool(conditions),
                                            line_text=f"{escape(str(name))} = {escape(plain_label(entries[name]))}")
            st.caption(summary)
            if fig is not None:
                plot(
                    fig,
                    key=f"pred_chart_{i}",
                    width="stretch",
                    config={"displayModeBar": False},
                    report_title=f"Observation · {name}" + (f" · class {label}" if classification else "") + (" · filtered" if conditions else ""),
                    alt=f"Distribution of {name} with observed and predicted group averages. {summary}",
                    record=pd.notna(current),
                )


def single_prediction(study, model, meta, save):
    state = st.session_state
    cfg = meta["config"]
    source = state.get("source_data")
    if source is None:
        source = study["data"]
    names = meta["features"]
    fields = [(name, input_kind(name, cfg), f"pred_one_field_{i}") for i, name in enumerate(names)]
    st.caption("Load a row of the data, change any of its values, and predict. The model calculates transformed features automatically.")
    with st.expander("Browse raw observations"):
        st.caption(
            "Use the row number on the left to load the original inputs. Sorting this table does not change row numbers."
        )
        preview = source[names].copy()
        preview.index = pd.RangeIndex(1, len(preview) + 1, name="Row")
        dataframe(preview, width="stretch", height=250)
    a, b, c = st.columns([3, 1.4, 1], vertical_alignment="bottom")
    row = a.number_input(
        "Raw data row",
        1,
        len(source),
        1,
        key="pred_one_row",
        help="Rows follow the original upload order, starting at 1 after the header, before splitting.",
    )
    load = b.button(
        "Load observation",
        help="Show the input values of this row, without the target, in a table that you can edit.",
        width="stretch",
    )
    clear = c.button("Clear inputs", help="Clear every value to enter a new observation.", width="stretch")
    draft = state.draft_controls.setdefault("predict", {})
    if load or clear:
        for name, kind, key in fields:
            boolean = pd.api.types.is_bool_dtype(source[name])
            state[key] = draft[key] = field_value(source[name].iloc[row - 1] if load else None, kind, boolean)
        state[LOADED] = draft[LOADED] = int(row) if load else 0
        state[SHOWN] = draft[SHOWN] = False
        state["_resave_needed"] = state["_draft_dirty"] = True
    if LOADED not in state:
        st.info("Choose a row and click **Load observation** to see its values.")
        return

    loaded = min(state[LOADED], len(source))
    st.subheader(f"Observation from row {loaded}" if loaded else "New observation")
    entries = observation_table(fields, source, loaded)
    lags = lag_requests(cfg.get("feature_rules", {}))
    if lags:
        keys = dict.fromkeys(k for lag in lags.values() for k in (*lag.get("match", []), lag["time"]))
        st.caption(
            f"Earlier values of {', '.join(map(plain_text, lags))} are not in the table. The app looks them up in the dataset, by {' and '.join(map(plain_text, keys))}."
        )
    submit = st.button(
        "Predict observation",
        type="primary",
        help="Apply the frozen pipeline to the values in the table.",
    )
    if submit:
        try:
            scored = predict_batch(with_known_history(model, meta, study["data"]), meta, pd.DataFrame([raw_values(fields, entries, source)]))
            if scored.empty:
                raise ValueError("The pipeline excludes this row. Fill the required missing values.")
            state.single_result = {
                "inputs": entries,
                "prediction": scored["prediction"].iloc[0],
                "probabilities": {
                    str(label): float(scored["probability__" + str(label)].iloc[0])
                    for label in model.classes_
                }
                if hasattr(model, "predict_proba")
                else {},
            }
            state[SHOWN] = draft[SHOWN] = True
            complete(state, "predict")
            save("Single observation predicted")
        except (ValueError, TypeError, OverflowError) as error:
            state[SHOWN] = draft[SHOWN] = False
            st.error(f"Could not predict this observation. {error}")
            return
    last = state.get("single_result")
    if not last or not state.get(SHOWN):
        return
    if last["inputs"] != entries:
        st.info("The values changed after the last prediction. Click **Predict observation** to update the results.")
        return

    known = learned_rows(study, cfg)
    result, distribution = st.columns([1, 2])
    with result:
        st.metric("Predicted " + meta["target"], display_value(last["prediction"]))
        actual = actual_outcome(source, meta["target"], loaded)
        if actual is not None:
            st.metric("Actual " + meta["target"], actual, help=f"The value recorded in row {loaded} of the data.")
            changed = changed_features(fields, entries, source, loaded)
            if changed:
                st.caption(f"The actual value belongs to the original row {loaded}. You changed {', '.join(map(plain_text, changed))}, so it is not the outcome of this scenario.")
        if last["probabilities"]:
            dataframe(
                pd.DataFrame(last["probabilities"].items(), columns=["Class", "Probability"]),
                hide_index=True,
                width="stretch",
            )
    with distribution:
        show_target(known, meta["target"], last["prediction"], study["task"] == "Classification")
    if lags:
        st.caption("Earlier values used in this prediction: " + earlier_values(with_known_history(model, meta, study["data"]), meta, raw_values(fields, entries, source)))
    feature_charts(study, model, cfg, known, fields, entries)
