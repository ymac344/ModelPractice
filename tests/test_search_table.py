import json

from ml_lab.search_table import HIGHLIGHT, highlighted, sorted_results


def records(*items):
    return [{'Parameters': json.dumps(p), 'Selection score': s, 'Score SD': 0., 'Rank': r} for p, s, r in items]


def test_numeric_order_null_last_and_selected_row():
    table, selected = sorted_results(records(({'max_depth': 10}, 3., 1), ({'max_depth': None}, None, 4),
                                             ({'max_depth': 2}, 5., 3), ({'max_depth': 4}, 3., 1)))
    assert [json.loads(p)['max_depth'] for p in table.Parameters] == [2, 4, 10, None]
    assert selected == 2  # Tied with 4, but tried first, as in the search.
    html = highlighted(table, selected).to_html()
    assert html.count(HIGHLIGHT.split(';')[0]) == 1
    assert '3.000' in html and '—' in html


def test_several_parameters_and_mixed_types():
    table, _ = sorted_results(records(*[({'a': a, 'b': b}, 1., 1) for a in ('sqrt', None, .5) for b in ([100, 50], [50])]))
    assert [tuple(json.loads(p).values()) for p in table.Parameters] == [
        (.5, [50]), (.5, [100, 50]), ('sqrt', [50]), ('sqrt', [100, 50]), (None, [50]), (None, [100, 50])]
    assert sorted_results(records(({}, 1., 1)))[1] == 0
