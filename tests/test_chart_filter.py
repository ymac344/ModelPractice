import numpy as np
import pandas as pd

from ml_lab import repository
from ml_lab.chart_filter import filter_kind, filter_note, menu_options, within
from streamlit.testing.v1 import AppTest
from test_single_prediction import APP, click, frozen_example


def test_kinds_follow_the_values():
    days = pd.Series(pd.date_range('2025-01-01', periods=5))
    assert filter_kind(days) == filter_kind(days.astype(str)) == 'Date'
    assert filter_kind(pd.Series(np.arange(100) / 7)) == 'Range'
    for values in ([1, 2, 30], [True, False], ['06.Phones', '2.Cables'], ['a', None]):
        assert filter_kind(pd.Series(values)) == 'Menu'
    assert menu_options(pd.Series([30, 4, 4.0, np.nan])) == ['4', '30', '(missing)']


def test_limits_are_included_and_missing_values_do_not_match():
    values = pd.Series([1.0, 2.0, 3.0, np.nan])
    assert within(values, 2, None).tolist() == [False, True, True, False]
    assert within(values, None, 2).tolist() == [True, True, False, False]
    note = filter_note('sku = 30', 4, 9, values, 'Numeric')
    assert note == 'Filter: sku = 30 · 4 of 9 training rows · lowest value 1, highest value 3'


def test_filters_change_only_their_own_plot():
    state = frozen_example('Regression')
    project = repository.create_project('Filter')
    repository.save_snapshot(project['id'], state, 'Frozen')
    at = AppTest.from_file(str(APP), default_timeout=60).run()
    click(at, 'Open selected project')
    at.number_input(key='pred_one_row').set_value(7)
    click(at, 'Load observation')
    click(at, 'Predict observation')
    prediction = at.session_state['single_result']['prediction']
    before = [c.value for c in at.caption]
    sku = list(state['study']['data'].columns).index('sku')
    at.multiselect(key='pred_one_filter_0_columns').set_value(['sku']).run()
    assert [c.value for c in at.caption] == before
    at.multiselect(key=f'pred_one_filter_0_{sku}').set_value(['B']).run()
    assert not at.exception and at.session_state['single_result']['prediction'] == prediction
    train = state['study']['data'].iloc[state['study']['train']]
    kept = train[train.sku == 'B'].price
    notes = [c.value for c in at.caption if c.value.startswith('Filter')]
    assert len(notes) == 1 and f'{len(kept)} of {len(train)} training rows' in notes[0]
    assert f'lowest value {kept.min():.0f}' in notes[0].replace('\\', '')
    assert f'highest value {kept.max():.0f}' in notes[0].replace('\\', '')
    assert any('of valid filtered training values' in c.value for c in at.caption)
    assert len(at.get('plotly_chart')) == 5

    # The filter survives a new prediction.
    at.number_input(key='pred_one_field_0').set_value(8.0).run()
    assert not at.get('plotly_chart')
    click(at, 'Predict observation')
    assert at.multiselect(key=f'pred_one_filter_0_{sku}').value == ['B']
    assert sum(c.value.startswith('Filter') for c in at.caption) == 1

    # No rows left in one plot leaves the others.
    at.multiselect(key='pred_one_filter_0_columns').set_value(['sku', 'day']).run()
    at.multiselect(key='pred_one_filter_target_columns').set_value(['day']).run()
    day = list(state['study']['data'].columns).index('day')
    at.text_input(key=f'pred_one_filter_target_{day}_from').set_value('2030-01-01').run()
    assert not at.exception and at.metric
    assert any('No training rows match' in i.value for i in at.info)
    assert len(at.get('plotly_chart')) == 4
