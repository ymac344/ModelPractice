"""Plot two training columns according to their types."""
import numpy as np
import pandas as pd
import plotly.express as px

from ml_lab.eda import pair_scatter

MAX_CATEGORIES = 100


def is_categorical(study, column):
    """Text, dates, true/false and 0/1 columns, and the classes of a classification target."""
    values = study['data'][column]
    if study['task'] == 'Classification' and column == study['target']:
        return True
    if pd.api.types.is_bool_dtype(values) or not pd.api.types.is_numeric_dtype(values):
        return True
    return bool(values.dropna().isin([0, 1]).all())


def can_group(study, column):
    """Whole numbers with few distinct values may be codes, such as a product or vendor ID."""
    if is_categorical(study, column):
        return False
    values = study['data'][column].replace([np.inf, -np.inf], np.nan).dropna()
    return values.nunique() <= MAX_CATEGORIES and bool((values % 1 == 0).all())


def category_labels(values):
    """Text labels for a grouping column, with missing values as their own category."""
    if pd.api.types.is_float_dtype(values):
        values = values.map(lambda v: int(v) if pd.notna(v) and np.isfinite(v) and v == int(v) else v).astype(object)
    return values.astype(object).where(values.notna(), '(missing)').astype(str)


def natural_order(labels):
    """Sorted numbers, dates or true/false labels; None when the categories have no order."""
    known = [x for x in labels if x != '(missing)']
    keys = None
    if set(known) <= {'False', 'True'}:
        keys = pd.Series(known, dtype=object)
    else:
        text = pd.Series(known, dtype=object)
        for parsed in (pd.to_numeric(text, errors='coerce'),
                       pd.to_datetime(text, format='mixed', errors='coerce', utc=True)):
            if parsed.notna().all():
                keys = parsed
                break
    if keys is None:
        return None
    ordered = [label for _, label in sorted(zip(keys, known), key=lambda pair: pair[0])]
    return ordered+[x for x in labels if x == '(missing)']


def pair_plot(study, x, y, x_categorical=False, y_categorical=False):
    """Plot two training columns by type: scatter, average per category, or shares."""
    x_categorical = x_categorical or is_categorical(study, x)
    y_categorical = y_categorical or is_categorical(study, y)
    train = study['data'].iloc[study['train']]
    if not x_categorical and not y_categorical:
        if study['target'] not in (x, y):
            figure, dropped = pair_scatter(study, x, y)
            note = f"Each dot is one training row. Color shows {study['target']}."
        else:
            clean = train[[x, y]].replace([np.inf, -np.inf], np.nan).dropna()
            dropped = len(train)-len(clean)
            figure = px.scatter(clean, x=x, y=y, opacity=.6, title=f'{x} vs {y}',
                                color_discrete_sequence=['#003EFF'])
            figure.update_layout(height=460)
            note = 'Each dot is one training row.'
        return figure, note+(f' {dropped} rows omitted because a value is missing or nonfinite.' if dropped else '')

    def keep_frequent(labels):
        frequent = labels.value_counts().index[:MAX_CATEGORIES]
        return list(frequent), labels.nunique() > MAX_CATEGORIES

    if x_categorical and y_categorical:
        frame = pd.DataFrame({'x': category_labels(train[x]), 'y': category_labels(train[y])})
        columns, x_cut = keep_frequent(frame.x)
        rows, y_cut = keep_frequent(frame.y)
        shares = 100*pd.crosstab(frame.y, frame.x, normalize='columns')
        shares = shares.loc[natural_order(rows) or rows, natural_order(columns) or columns]
        small = shares.shape[0] <= 15 and shares.shape[1] <= 15
        figure = px.imshow(shares, aspect='auto', color_continuous_scale='Blues', zmin=0,
                           text_auto='.0f' if small else False, title=f'{y} within each {x}')
        figure.update_traces(hovertemplate=f'{x}: %{{x}}<br>{y}: %{{y}}<br>Share: %{{z:.1f}}%<extra></extra>')
        figure.update_layout(height=max(460, min(900, 24*len(rows)+140)), coloraxis_colorbar_title_text='% of rows')
        figure.update_xaxes(type='category', title=x)
        figure.update_yaxes(type='category', title=y)
        note = f'Training rows only. Each cell is the percentage of the rows of that {x} that have that {y}; every column adds up to 100%.'
        cut = x_cut or y_cut
    else:
        category, number = (x, y) if x_categorical else (y, x)
        frame = pd.DataFrame({'category': category_labels(train[category]),
                              'value': train[number].replace([np.inf, -np.inf], np.nan)}).dropna(subset=['value'])
        dropped = len(train)-len(frame)
        names, cut = keep_frequent(frame.category)
        table = frame.groupby('category').value.agg(['mean', 'count']).loc[names]
        order = natural_order(names)
        table = table.loc[order] if order else table.sort_values('mean', ascending=False)
        average = f'Average {number}'
        table = table.rename_axis(category).reset_index()
        bars = dict(x=table[category], y=table['mean']) if x_categorical else dict(x=table['mean'], y=table[category])
        figure = px.bar(**bars, orientation='v' if x_categorical else 'h', title=f'{average} by {category}',
                        color_discrete_sequence=['#003EFF'])
        label, value = ('x', 'y') if x_categorical else ('y', 'x')
        figure.update_traces(customdata=table[['count']].to_numpy(), hovertemplate=(
            f'{category}: %{{{label}}}<br>{average}: %{{{value}:,.1f}}<br>Rows: %{{customdata[0]:,}}<extra></extra>'))
        figure.update_layout(height=460 if x_categorical else max(460, min(1600, 22*len(table)+140)))
        axis, other = ((figure.update_xaxes, figure.update_yaxes) if x_categorical
                       else (figure.update_yaxes, figure.update_xaxes))
        axis(type='category', title=category)
        other(title=average)
        if not x_categorical:
            figure.update_yaxes(autorange='reversed')
        note = f'Training rows only. Each bar is the average {number} of the rows in that category. Point at a bar to see its value and number of rows.'
        if dropped:
            note += f' {dropped} rows omitted because {number} is missing or nonfinite.'
    if cut:
        note += f' Only the {MAX_CATEGORIES} most frequent categories are shown.'
    return figure, note
