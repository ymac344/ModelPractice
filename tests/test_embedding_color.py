"""Any column can color an embedding without moving its points."""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from ml_lab.eda import compute_embedding
from ml_lab.embedding_color import OTHER, can_color_groups, embedding_plot
from ml_lab.engine import split_study


@pytest.fixture(scope='module')
def embedded():
    data = pd.read_csv(Path(__file__).parents[1]/'data'/'eretailer_sales.csv')
    study = split_study(data, 'weekly_sales', 'Regression')
    settings = {'seed': 42, 'standardize': True, 'max_rows': 1000, 'parameters': {'svd_solver': 'full', 'whiten': False}}
    return study, compute_embedding(study, ['sku', 'price', 'vendor', 'weekly_revenue'], 'PCA', settings)


def test_every_column_can_color_the_points(embedded):
    study, result = embedded
    before = result['points'].copy()
    for column in study['data']:
        figure, _ = embedding_plot(study, 'PCA', result, column)
        assert sum(len(trace.x) for trace in figure.data) == 1000
    pd.testing.assert_frame_equal(result['points'], before)


def test_colors_follow_the_row_and_the_type(embedded):
    study, result = embedded
    ids = result['points']['Row ID'].to_numpy()
    figure, note = embedding_plot(study, 'PCA', result, 'price')
    np.testing.assert_array_equal(figure.data[0].marker.color, study['data'].price.iloc[ids])
    assert 'embedding predictors' in note
    figure, _ = embedding_plot(study, 'PCA', result, 'functionality')
    names = [trace.name for trace in figure.data]
    assert names == sorted(study['data'].functionality.unique())
    assert len({trace.marker.color for trace in figure.data}) == 12
    for trace in figure.data:
        assert set(study['data'].functionality.iloc[trace.customdata[:, 0].astype(int)]) == {trace.name}
    assert can_color_groups(study, 'vendor') and not can_color_groups(study, 'sku')
    assert len(embedding_plot(study, 'PCA', result, 'vendor', True)[0].data) == study['data'].vendor.iloc[ids].nunique()
    assert '44 distinct values' in embedding_plot(study, 'PCA', result, 'sku')[1]
    figure, note = embedding_plot(study, 'PCA', result, 'week')
    assert len(figure.data) == 1 and 'earliest' in note


def test_many_categories_and_missing_numbers(embedded):
    study, result = embedded
    data = study['data'].copy()
    data['name'] = 'product '+data.sku.astype(str)
    data.loc[result['points']['Row ID'].iloc[:3], 'price'] = np.nan
    study = {**study, 'data': data}
    figure, note = embedding_plot(study, 'PCA', result, 'name')
    assert len(figure.data) == 12 and figure.data[-1].name == OTHER and '44 categories' in note
    figure, note = embedding_plot(study, 'PCA', result, 'price')
    assert len(figure.data[0].x) == 997 and note.startswith('3 points')
