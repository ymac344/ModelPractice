"""Original columns that tell which row a chart point is, such as the product and the week."""
import re

import numpy as np
import pandas as pd

ENTITY = {'id', 'sku', 'product', 'item', 'name', 'code', 'customer', 'supplier', 'vendor', 'store'}
TIME = {'date', 'datetime', 'timestamp', 'week', 'month', 'quarter', 'year', 'period'}
STRONG = {'id', 'sku'}


def last_word(column):
    """'supplier_id', 'Supplier ID' and 'supplierId' all end in 'id'."""
    words = re.findall(r'[A-Z]+(?![a-z])|[A-Z]?[a-z]+|\d+', str(column))
    return words[-1].lower() if words else ''


def identifier_columns(frame, target):
    """Columns whose name ends in an identifier or a time word. IDs win over descriptive words such as vendor."""
    names = [c for c in frame.columns if c != target]
    ids = [c for c in names if last_word(c) in STRONG] or [c for c in names if last_word(c) in ENTITY]
    return ids[:3] + [c for c in names if last_word(c) in TIME][:2]


def label(value):
    if pd.isna(value):
        return '—'
    if isinstance(value, (float, np.floating)) and float(value).is_integer():
        return str(int(value))
    return str(value).removesuffix(' 00:00:00')


def row_labels(frame, target):
    """Text for the hover box, in the order of the rows; the row ID when no column identifies a row."""
    columns = identifier_columns(frame, target)
    if not columns:
        return {'Row ID': [str(i) for i in frame.index]}
    return {str(c): [label(v) for v in frame[c]] for c in columns}
