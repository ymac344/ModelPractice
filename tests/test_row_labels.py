import json

import numpy as np
import pandas as pd

from ml_lab.row_labels import identifier_columns, row_labels


def test_identifier_columns_by_name():
    sales = pd.read_csv('data/eretailer_sales.csv')
    assert identifier_columns(sales, 'weekly_sales') == ['sku', 'week']
    assert identifier_columns(pd.read_csv('data/regression_shipments.csv'), 'shipping_cost') == ['shipment_id', 'supplier_id']
    assert identifier_columns(pd.DataFrame(columns=['Order Date', 'ProductID', 'item_count', 'SKU']), 'SKU') == ['ProductID', 'Order Date']
    assert identifier_columns(pd.DataFrame(columns=['Vendor', 'price', 'sales_yearly']), 'price') == ['Vendor']


def test_labels_keep_original_values_and_fall_back_to_row_id():
    frame = pd.DataFrame({'sku': [30., np.nan], 'week': pd.to_datetime(['2018-05-07', '2018-05-14']), 'y': [1, 2]}, index=[8, 3])
    assert row_labels(frame, 'y') == {'sku': ['30', '—'], 'week': ['2018-05-07', '2018-05-14']}
    assert row_labels(frame[['y']], 'y') == {'Row ID': ['8', '3']}


def test_inspection_charts_show_product_and_week():
    from tests.test_app import click, select_models, stage, uploaded_app
    sales = pd.read_csv('data/eretailer_sales.csv').iloc[::20].drop(columns='weekly_revenue')
    sales = sales[[c for c in sales if c != 'weekly_sales'] + ['weekly_sales']]
    at = uploaded_app(sales)
    click(at, 'Create study'); click(at, 'Continue to preprocessing'); click(at, 'Apply pipeline')
    stage(at, 3); select_models(at, ['Decision tree']); click(at, 'Train selected models'); stage(at, 4)
    study = at.session_state['study']
    charts = [json.loads(spec) for name, spec in at.session_state['report_plots'].items() if name.startswith('6') and 'scatter' in name and ' vs ' in name]
    assert len(charts) == 3
    rows = study['data'].iloc[study['val']]
    for chart in charts:
        trace = chart['data'][0]
        assert 'sku=%{customdata[0]}' in trace['hovertemplate'] and 'week=%{customdata[1]}' in trace['hovertemplate']
        assert trace['customdata'] == [[str(s), w] for s, w in zip(rows.sku, rows.week)]
