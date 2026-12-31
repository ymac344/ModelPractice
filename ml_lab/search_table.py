"""Hyperparameter combinations in parameter order, with the selected one highlighted."""
import json

import pandas as pd

from ml_lab.display import display_value

# Both colors are set, so that the row stays readable in light and dark mode.
HIGHLIGHT = 'background-color: #ffd82b; color: #001e5f; font-weight: 700'


def parameter_order(value):
    """Order numbers by size, then text, then lists; null (often "no limit") comes last."""
    if value is None:
        return (3,)
    if isinstance(value, (bool, int, float)):
        return (0, value)
    if isinstance(value, list):
        return (2, [parameter_order(item) for item in value])
    return (1, str(value))


def sorted_results(records):
    """Return the table in parameter order and the position of the selected combination."""
    # The search keeps the first combination that was tried among ties for the best score.
    best = next((i for i, row in enumerate(records) if row['Rank'] == 1), None)
    order = sorted(range(len(records)), key=lambda i: [parameter_order(v) for v in json.loads(records[i]['Parameters']).values()])
    return pd.DataFrame([records[i] for i in order]), order.index(best) if best is not None else None


def highlighted(table, selected):
    return table.style.apply(lambda row: [HIGHLIGHT if row.name == selected else ''] * len(row), axis=1).format(
        display_value, subset=list(table.select_dtypes(include='floating').columns), na_rep='—')
