"""Let students limit one chart to the training rows that they choose, such as one product."""
import pandas as pd
import streamlit as st

from ml_lab.feature_steps import parse_dates
from ml_lab.pair_plot import natural_order
from ml_lab.row_labels import label as plain_label

MENU_LIMIT = 60
DATE = r'\s*\d{1,4}[-/.]\d{1,2}[-/.]\d{1,4}\b.*'


def filter_kind(values):
    """Dates and numbers with many values use a range; everything else uses a menu."""
    if pd.api.types.is_datetime64_any_dtype(values):
        return 'Date'
    if pd.api.types.is_bool_dtype(values):
        return 'Menu'
    known = values.dropna()
    if pd.api.types.is_numeric_dtype(values):
        return 'Menu' if known.nunique() <= MENU_LIMIT else 'Range'
    text = known.astype('string')
    if len(text) and text.str.fullmatch(DATE).all() and parse_dates(known).notna().all():
        return 'Date'
    return 'Menu'


def menu_labels(values):
    return pd.Series(['(missing)' if pd.isna(v) else plain_label(v) for v in values], index=values.index, dtype=object)


def number_text(value):
    return plain_label(round(float(value), 3))


def menu_options(values):
    labels = menu_labels(values).unique().tolist()
    return natural_order(labels) or sorted(labels, key=str.casefold)


def within(values, low, high):
    """Rows between two limits, both included; None means no limit. Missing values never match a limit."""
    keep = pd.Series(True, index=values.index)
    if low is not None:
        keep &= values >= low
    if high is not None:
        keep &= values <= high
    return keep


def limits_text(name, low, high):
    if low is not None and high is not None:
        return f'{name} from {low} to {high}'
    return f'{name} at least {low}' if low is not None else f'{name} at most {high}'


def menu_condition(name, values, key):
    options = menu_options(values)
    if key in st.session_state:
        st.session_state[key] = [v for v in st.session_state[key] if v in options]
    chosen = st.multiselect(f'Values of {name}', options, key=key, placeholder='All values',
                            help='Show the rows with any of these values. Leave it empty to show all values.')
    if not chosen:
        return None
    shown = ', '.join(chosen[:3]) + (f' and {len(chosen) - 3} more' if len(chosen) > 3 else '')
    return menu_labels(values).isin(chosen), f'{name} = {shown}'


def range_condition(name, values, key):
    a, b = st.columns(2)
    text = 'Leave it blank for no limit. The limit itself is included.'
    low = a.number_input(f'{name} from', value=None, format='%.3f', key=key + '_low', placeholder=number_text(values.min()), help=text)
    high = b.number_input(f'{name} to', value=None, format='%.3f', key=key + '_high', placeholder=number_text(values.max()), help=text)
    if low is None and high is None:
        return None
    shown = [None if v is None else number_text(v) for v in (low, high)]
    return within(values, low, high), limits_text(name, *shown)


def date_condition(name, values, key):
    dates = parse_dates(values).dt.normalize()
    a, b = st.columns(2)
    limits = []
    for box, word, edge in ((a, 'from', dates.min()), (b, 'to', dates.max())):
        entry = box.text_input(f'{name} {word}', key=f'{key}_{word}', placeholder=f'{edge:%Y-%m-%d}',
                               help='Enter a date as YYYY-MM-DD, or leave it blank for no limit. The date itself is included.')
        limit = parse_dates(pd.Series([entry or None])).iloc[0]
        if entry and pd.isna(limit):
            st.warning(f'{entry} is not a valid date, so it is ignored.')
        limits.append(None if pd.isna(limit) else limit.normalize())
    if limits == [None, None]:
        return None
    shown = [None if v is None else f'{v:%Y-%m-%d}' for v in limits]
    return within(dates, *limits), limits_text(name, *shown)


def chart_filter(rows, key):
    """Show the filter of one chart. Return the rows to plot and the active conditions as text."""
    names = {str(c): i for i, c in enumerate(rows.columns)}
    columns_key = key + '_columns'
    if columns_key in st.session_state:
        st.session_state[columns_key] = [c for c in st.session_state[columns_key] if c in names]
    keep = pd.Series(True, index=rows.index)
    texts = []
    with st.popover('Filter', icon=':material/filter_alt:', key=key + '_box',
                    help='Choose which training rows this plot shows. The prediction does not change.'):
        chosen = st.multiselect('Columns to filter by', list(names), key=columns_key, placeholder='Choose columns',
                                help='Choose one or more columns, then the values to show. A row must meet every condition.')
        for name in chosen:
            values = rows.iloc[:, names[name]]
            condition = {'Menu': menu_condition, 'Range': range_condition, 'Date': date_condition}[filter_kind(values)]
            result = condition(name, values, f'{key}_{names[name]}')
            if result is not None:
                keep &= result[0].fillna(False).astype(bool)
                texts.append(result[1])
    return rows[keep], ' and '.join(texts)


def filter_note(text, shown, total, values, kind):
    """What the filter keeps, with the lowest and highest value of a numeric or date column."""
    note = f'Filter: {text} · {shown:,} of {total:,} training rows'
    if kind not in ('Numeric', 'Date') or pd.api.types.is_bool_dtype(values):
        return note
    known = (parse_dates(values) if kind == 'Date' else pd.to_numeric(values, errors='coerce')).dropna()
    if known.empty:
        return note
    low, high = (f'{v:%Y-%m-%d}' if kind == 'Date' else number_text(v) for v in (known.min(), known.max()))
    return note + f' · lowest value {low}, highest value {high}'
