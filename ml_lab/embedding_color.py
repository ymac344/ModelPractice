"""Color an embedding by any training column; the positions never change."""
import numpy as np
import pandas as pd
import plotly.express as px

from ml_lab.eda import embedding_scatter
from ml_lab.pair_plot import can_group, category_labels, is_categorical, natural_order

MAX_COLORS = 12
COLORS = ['#003EFF', '#E69F00', '#009E73', '#D62728', '#9467BD', '#222A2A',
          '#56B4E9', '#8C564B', '#E377C2', '#7F9A00', '#17BECF', '#B68100']
SYMBOLS = ['circle', 'diamond', 'square', 'triangle-up']
OTHER = 'Other categories'


def distinct_values(study, column):
    return study['data'][column].iloc[study['train']].nunique()


def can_color_groups(study, column):
    """Number codes get one color per value only when the colors can be told apart."""
    return can_group(study, column) and distinct_values(study, column) <= MAX_COLORS


def embedding_plot(study, method, result, column, categorical=False):
    """Return the scatter plot colored by a column, and a note on how to read it."""
    if column == study['target'] and not categorical:
        return embedding_scatter(study, method, result), ''
    points = result['points']
    values = study['data'][column].iloc[points['Row ID'].to_numpy()].reset_index(drop=True)
    points = points.reset_index(drop=True)
    notes = []
    if categorical or is_categorical(study, column):
        labels = category_labels(values)
        names = list(labels.value_counts().index)
        order = natural_order(names)
        dates = None
        if len(names) > MAX_COLORS and order:
            # Many dates: earlier to later on a continuous scale.
            dates = pd.to_datetime(labels, format='mixed', errors='coerce', utc=True)
        if dates is not None and dates.notna().any():
            points['Target'] = (dates-dates.min())/pd.Timedelta(days=1)
            keep = dates.notna()
            figure = embedding_scatter({'target': column, 'task': 'Regression'}, method, {**result, 'points': points[keep]})
            ticks = np.linspace(0, points['Target'].max(), 5)
            text = [(dates.min()+pd.Timedelta(days=float(t))).strftime('%Y-%m-%d') for t in ticks]
            figure.update_layout(coloraxis_colorbar=dict(tickvals=ticks, ticktext=text))
            figure.update_traces(customdata=np.column_stack([points['Row ID'][keep], labels[keep]]),
                                 hovertemplate=f'{column}: %{{customdata[1]}}<br>Row ID: %{{customdata[0]}}<extra></extra>')
            notes.append(f'{column} has {len(names)} dates, so the color runs from the earliest to the latest.')
            omitted = int((~keep).sum())
        else:
            order = order or sorted(names, key=lambda name: (name == '(missing)', name))
            if len(names) > MAX_COLORS:
                kept = set(names[:MAX_COLORS-1])
                order = [name for name in order if name in kept]+[OTHER]
                labels = labels.where(labels.isin(kept), OTHER)
                notes.append(f'{column} has {len(names)} categories: the {MAX_COLORS-1} most frequent have their own color, and the others are gray.')
            points['Target'] = labels
            colors = {name: '#B8BEC9' if name == OTHER else COLORS[i] for i, name in enumerate(order)}
            symbols = {name: SYMBOLS[i % len(SYMBOLS)] if len(order) > 4 else 'circle' for i, name in enumerate(order)}
            axes = {}
            for index, variance in enumerate(result['explained_variance'] or [], 1):
                axes[f'Embedding {index}'] = f'PC {index} ({variance:.3%} variance)'
            figure = px.scatter(points, x='Embedding 1', y='Embedding 2', color='Target', symbol='Target',
                                color_discrete_map=colors, symbol_map=symbols, category_orders={'Target': order},
                                hover_data=['Row ID'], labels={**axes, 'Target': column},
                                title=f'{method} · training sample', opacity=.75)
            figure.update_layout(height=550)
            omitted = 0
    else:
        points['Target'] = values.replace([np.inf, -np.inf], np.nan).astype(float)
        omitted = int(points['Target'].isna().sum())
        figure = embedding_scatter({'target': column, 'task': 'Regression'}, method,
                                   {**result, 'points': points.dropna(subset=['Target'])})
        if can_group(study, column) and not can_color_groups(study, column):
            notes.append(f'{column} has {distinct_values(study, column)} distinct values, too many for separate colors, so the color follows its number.')
    if omitted:
        notes.append(f'{omitted} points without a value of {column} are not shown.')
    if column in result['features']:
        notes.append(f'{column} is also one of the embedding predictors, so it affects the positions of the points.')
    return figure, ' '.join(notes)
