"""Charts that compare one observation with the rows that the final model learned from."""

from html import escape

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from ml_lab.chart_filter import chart_filter, filter_note
from ml_lab.display import display_value, plot
from ml_lab.feature_steps import binary_labels, filtered_study, parse_dates
from ml_lab.visuals import BLUE, GOLD, NAVY, SKY


def plain_text(text):
    """Column names and values can contain Markdown characters such as underscores."""
    return "".join("\\" + c if c in "\\`*_{}[]<>()#+-.!|~$:^" else c for c in str(text))


def input_kind(name, cfg):
    rule = cfg.get("feature_rules", {}).get(name, {})
    if "date_parts" in rule or rule.get("kind") == "Date":
        return "Date"
    if rule.get("kind") == "Binary":
        return "Binary"
    return "Numeric" if name in cfg["numeric"] else "Categorical"


def comparison_chart(series, value, kind, outcomes=None, *, rates=False, line_text=None, filtered=False):
    """Aggregate the distribution without sending individual rows to the chart.

    The series holds the rows that the model learned from, or the filtered part of them.
    """
    rows_text = "the filtered rows" if filtered else "the rows that the model learned from"
    values_text = "the filtered values" if filtered else "the values that the model learned from"
    fig = go.Figure()
    marker = None
    if kind in ("Categorical", "Binary"):
        labels = binary_labels(series) if kind == "Binary" else series.astype("string").str.strip()
        current = binary_labels(pd.Series([value])).iloc[0] if kind == "Binary" else value
        current = None if pd.isna(current) else str(current).strip()
        counts = labels.value_counts()
        shown = counts.head(7).to_dict()
        if current is not None:
            shown[current] = int(counts.get(current, 0))
        names = list(shown)
        heights = list(shown.values())
        colors = ["#fff3b1" if k == current else BLUE for k in names]
        groups = labels.map({name: i for i, name in enumerate(names)})
        if counts.sum() > sum(heights):
            groups = groups.mask(labels.notna() & groups.isna(), len(names))
            names.append("Other categories")
            heights.append(int(counts.sum() - sum(heights)))
            colors.append(SKY)
        if current is not None:
            share = 100 * shown[current] / len(series)
            summary = (
                f"{share:.3f}% of {rows_text} have this value."
                if shown[current]
                else f"This value does not appear in {rows_text}."
            )
        else:
            summary = f"Missing in {labels.isna().mean():.3%} of {rows_text}."
        fig.add_bar(
            x=list(range(len(names))),
            y=heights,
            marker_color=colors,
            customdata=names,
            hovertemplate="%{customdata} · %{y} rows<extra></extra>",
        )
        fig.update_xaxes(tickmode="array", tickvals=list(range(len(names))), ticktext=names)
        if current is not None:
            marker = names.index(current)
            fig.add_scatter(
                x=[names.index(current)],
                y=[shown[current]],
                mode="markers",
                marker=dict(color=GOLD, size=10, symbol="diamond"),
                hoverinfo="skip",
            )
    else:
        dates = kind == "Date"

        def convert(values):
            if dates:
                return parse_dates(values)
            return pd.to_numeric(values, errors="coerce").replace([np.inf, -np.inf], np.nan)

        parsed = convert(series)
        valid = parsed.dropna()
        point = convert(pd.Series([value])).iloc[0]
        if valid.empty:
            return None, f"No valid values to compare in {rows_text}."
        numbers = valid.map(lambda x: x.timestamp()).to_numpy() if dates else valid.to_numpy(dtype=float)
        counts, edges = np.histogram(numbers, bins=min(18, valid.nunique()))
        groups = pd.Series(np.searchsorted(edges[1:-1], numbers, side="right"), index=valid.index)
        centers = (edges[:-1] + edges[1:]) / 2
        x = pd.to_datetime(centers, unit="s", utc=True) if dates else centers
        fig.add_bar(
            x=x,
            y=counts,
            width=np.diff(edges) * (1000 if dates else 1) * 0.95,
            marker_color=BLUE,
            hovertemplate="%{y} rows<extra></extra>",
        )
        if pd.isna(point):
            summary = f"Missing or invalid in {parsed.isna().mean():.3%} of {rows_text}."
        else:
            range_text = "the filtered range" if filtered else "the range that the model learned from"
            fraction = (valid <= point).mean()
            summary = f"{fraction:.3%} of {values_text} are at or below this value."
            if point < valid.min() or point > valid.max():
                low, high = (f"{x:%Y-%m-%d}" if dates else display_value(x) for x in (valid.min(), valid.max()))
                summary += f" Outside {range_text} ({low} to {high})."
                line_text = line_text and line_text + "<br>(beyond the edge of the plot)"
            position = point.timestamp() if dates else float(point)
            # Keep the distribution readable even for far-outside observations.
            marker = float(np.clip(position, edges[0], edges[-1]))
            if dates:
                marker = pd.to_datetime(marker, unit="s", utc=True).isoformat()
        if dates:
            fig.update_xaxes(type="date")
    fig.update_layout(
        height=182,
        margin=dict(l=10, r=10, t=10, b=10),
        showlegend=False,
        yaxis=dict(title="Rows", rangemode="tozero"),
        xaxis=dict(automargin=True),
        dragmode=False,
    )
    if outcomes is not None:
        add_averages(fig, groups, outcomes, rates)
    if marker is not None:
        fig.add_shape(
            type="line",
            xref="x",
            x0=marker,
            x1=marker,
            yref="paper",
            y0=0,
            y1=1,
            line=dict(color=GOLD, width=3, dash="dash"),
        )
        if line_text:
            add_line_hover(fig, marker, line_text)
    return fig, summary


def add_line_hover(fig, x, text):
    """Shapes have no hover text, so put invisible points along the dashed line in each panel."""
    panels = {"y": max(fig.data[0].y, default=1)}
    lower = [v for trace in fig.data if trace.yaxis == "y2" for v in trace.y if pd.notna(v)]
    if lower:
        panels["y2"] = (min(lower), max(lower))
    for axis, span in panels.items():
        low, high = span if isinstance(span, tuple) else (0, span)
        fig.add_scatter(
            x=[x] * 25,
            y=np.linspace(low, high, 25),
            yaxis=axis,
            mode="markers",
            marker=dict(color=GOLD, size=14, opacity=0),
            showlegend=False,
            name="",
            hovertemplate=text.replace("%{", "% {") + "<extra></extra>",
        )


def add_averages(fig, groups, outcomes, rates):
    """Both panels share a single x axis and exactly the same bin assignments."""
    bars = fig.data[0]
    for trace in fig.data:
        trace.showlegend = False
    averages = outcomes.groupby(groups).mean().reindex(range(len(bars.x)))
    categorical = bars.customdata is not None
    for i, (name, values) in enumerate(averages.items()):
        # Points alone avoid implying an order between categories.
        fig.add_scatter(
            x=bars.x,
            y=values,
            yaxis="y2",
            name=name,
            showlegend=True,
            mode="markers" if categorical else "lines+markers",
            line=dict(color=[NAVY, BLUE][i], width=2, dash=["solid", "dot"][i]),
            marker=dict(symbol=["circle-open", "diamond"][i], size=[10, 6][i], line_width=2),
            customdata=bars.customdata,
            hovertemplate=("%{customdata} · " if categorical else "") + name + " %{y:.3f}<extra></extra>",
        )
    fig.update_layout(
        height=335,
        showlegend=True,
        hovermode="x unified",
        legend=dict(orientation="h", y=1.01, yanchor="bottom", x=0, font_size=11),
        yaxis=dict(domain=[0.61, 1]),
        yaxis2=dict(
            domain=[0, 0.52],
            title="Share" if rates else "Mean",
            range=[-0.04, 1.04] if rates else None,
            automargin=True,
        ),
        xaxis=dict(anchor="y2"),
    )


def learned_rows(study, cfg):
    """The training and validation rows that the final fit used. Test rows never appear in the plots."""
    parts = filtered_study(study, cfg, ("train", "val"))
    return study["data"].iloc[np.concatenate([parts["train"], parts["val"]]).astype(int)]


def learned_outcomes(model, known, target, label=None):
    """Use a frozen model's in-sample outputs on the rows that it learned from."""
    inputs = known.drop(columns=target)
    if label is None:
        return pd.DataFrame(
            {
                "Observed": known[target].astype(float),
                "Predicted": model.predict(inputs),
            },
            index=known.index,
        )
    actual = known[target].eq(label).astype(float)
    if hasattr(model, "predict_proba"):
        predictions = model.predict_proba(inputs)[:, list(model.classes_).index(label)]
        return pd.DataFrame(
            {"Observed share": actual, "Mean probability": predictions},
            index=known.index,
        )
    return pd.DataFrame(
        {
            "Observed share": actual,
            "Predicted share": (model.predict(inputs) == label).astype(float),
        },
        index=known.index,
    )


def filtered_rows(known, name, kind, key):
    """Show the chart's filter and what it keeps."""
    rows, conditions = chart_filter(known, key)
    if rows.empty:
        st.info("No rows match this filter. Change or remove a condition to see the plot.")
    elif conditions:
        st.caption(plain_text(filter_note(conditions, len(rows), len(known), rows[name], kind)))
    return rows, conditions


def show_target(known, target, current, classification):
    st.markdown(
        "**Target distribution**",
        help="Compare the prediction with the outcomes that the model learned from. The dashed line marks the prediction, clipped to the nearest edge if outside the range.",
    )
    kind = "Categorical" if classification else "Numeric"
    rows, conditions = filtered_rows(known, target, kind, "pred_one_filter_target")
    if rows.empty:
        return
    fig, summary = comparison_chart(
        rows[target],
        current,
        kind,
        line_text=f"Predicted {escape(str(target))} = {escape(display_value(current))}" if current is not None else None,
        filtered=bool(conditions),
    )
    if fig is None:
        st.caption(summary)
        return
    if current is not None:
        st.caption(summary)
    else:
        st.caption("Predict the observation to mark its result here.")
    fig.update_layout(height=208)
    plot(
        fig,
        key="pred_target_chart",
        width="stretch",
        config={"displayModeBar": False},
        report_title=f"Target distribution · {target}" + (" · filtered" if conditions else ""),
        record=current is not None,
        alt=f"Distribution of {target} in the rows that the model learned from. "
        + (
            f"Prediction {display_value(current)}. {summary}" if current is not None else "No prediction yet."
        ),
    )
