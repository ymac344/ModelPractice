import json
from io import BytesIO

import numpy as np
import pandas as pd
import pytest
from openpyxl import load_workbook

from ml_lab.comparison import comparison_table, candidate_rows, include_experiment, name_problem
from ml_lab.engine import default_config, split_study
from ml_lab.report import report
from ml_lab.search import train_search


def study_runs(evaluation='Validation set', task='Regression'):
    rng = np.random.default_rng(4)
    x = rng.normal(size=120)
    target = 3 * x + rng.normal(size=120)
    data = pd.DataFrame({'x': x, 'z': rng.normal(size=120), 'target': target if task == 'Regression' else np.where(target > 0, 'a', 'b')})
    study = split_study(data, 'target', task, evaluation=evaluation, folds=3)
    runs = []
    for label, models in (('B', ('Decision tree', 'Baseline')), ('A', ('Decision tree',))):
        for name in models:
            grid = {'max_depth': [1, 2, 4], 'min_samples_leaf': [1, 5]} if name == 'Decision tree' else {}
            run = train_search(study, default_config(study), name, grid)
            runs.append({**run, 'id': f'R{len(runs) + 1:02d}', 'label': label, 'note': ''})
    return runs


def test_names_must_be_new_and_nonempty():
    runs = [{'label': 'Model A'}]
    assert name_problem('Model B', runs) is None
    assert 'already used' in name_problem(' model  a ', runs)
    assert 'Enter' in name_problem('  ', runs)
    state = {}
    include_experiment(state, 'A')
    assert state == {}
    state = {'compare_experiments': ['A']}
    include_experiment(state, 'B')
    assert state['compare_experiments'] == ['A', 'B']


@pytest.mark.parametrize('evaluation,part', [('Validation set', 'Validation'), ('Cross-validation', 'CV mean')])
def test_table_matches_runs(evaluation, part):
    runs = study_runs(evaluation)
    for measure in ('MAE', 'RMSE', 'R²'):
        table = comparison_table(runs, ['A', 'B'], measure)
        assert list(table.index) == ['Baseline', 'Decision tree']
        assert list(table.columns) == [(e, f'{p} {measure}') for e in 'BA' for p in ('Train', part)]
        assert np.isnan(table.loc['Baseline', ('A', 'Train ' + measure)])
        assert table.loc['Decision tree', ('B', 'Train ' + measure)] == runs[0]['train_metrics'][measure]
        assert table.notna().sum().sum() == 6
    assert comparison_table(runs, ['A', 'B'], 'MAE').loc['Decision tree', ('B', part + ' MAE')] == pytest.approx(np.mean(runs[0]['cv_scores']))
    assert list(comparison_table(runs, ['A'], 'MAE').index) == ['Decision tree']


@pytest.mark.parametrize('task', ['Regression', 'Classification'])
@pytest.mark.parametrize('evaluation', ['Validation set', 'Cross-validation'])
def test_every_combination_is_exported_with_scores(task, evaluation):
    runs = study_runs(evaluation, task)
    book = load_workbook(BytesIO(report({'name': 'p'}, {'runs': runs}, None, None, None, [], [])))
    header, *rows = list(book['Candidates'].iter_rows(min_row=3, values_only=True))
    table = pd.DataFrame(rows, columns=header)
    assert table.groupby('Run').size().to_dict() == {'R01': 6, 'R02': 1, 'R03': 6}
    first = table[table.Run == 'R01']
    assert {(p['max_depth'], p['min_samples_leaf']) for p in map(json.loads, first.Parameters)} == {(d, l) for d in (1, 2, 4) for l in (1, 5)}
    assert set(first.Experiment) == {'B'}
    chosen = first[first.Selected == 'Yes']
    assert len(chosen) == 1 and json.loads(chosen.iloc[0].Parameters) == runs[0]['params']
    metric = runs[0]['cv_metric']
    held_out = ('Validation ' if evaluation == 'Validation set' else 'CV mean ') + metric
    assert first[held_out].notna().all()
    np.testing.assert_allclose(first[held_out], first['Selection score'])
    if evaluation == 'Validation set':
        for part, scores in (('Train ', runs[0]['train_metrics']), ('Validation ', runs[0]['val_metrics'])):
            for key, value in scores.items():
                assert chosen.iloc[0][part + key] == pytest.approx(value)
    assert 'Parameters' not in {c.value for c in book['Evaluation'][3]}


def test_page_rejects_used_name_and_compares_experiments():
    from ml_lab.sample import sample_data
    from tests.test_app import click, select_models, stage, uploaded_app

    def widget(items, label):
        return next(w for w in items if w.label == label)

    def experiment(name):
        widget(at.text_input, 'Experiment label').set_value(name)
        click(at, 'Train selected models')

    at = uploaded_app(sample_data(80))
    click(at, 'Create study'); click(at, 'Continue to preprocessing'); click(at, 'Apply pipeline')
    stage(at, 3); select_models(at, ['Baseline', 'Linear / logistic'])
    experiment('A')
    assert len(at.session_state['runs']) == 2
    widget(at.text_input, 'Experiment label').set_value(' a')
    widget(at.button, 'Train selected models').click().run(timeout=120)
    assert len(at.session_state['runs']) == 2
    assert any('already used' in e.value for e in at.error)
    experiment('B')
    assert len(at.session_state['runs']) == 4 and not at.error
    assert widget(at.multiselect, 'Experiments to compare').value == ['A', 'B']
    assert widget(at.selectbox, 'Performance measure').value == 'MAE'
    widget(at.multiselect, 'Experiments to compare').set_value(['B']).run()
    widget(at.selectbox, 'Performance measure').set_value('RMSE').run()
    assert [c[1] for c in at.dataframe[-1].value.columns] == ['Train RMSE', 'Validation RMSE']
    experiment('C')
    assert widget(at.multiselect, 'Experiments to compare').value == ['B', 'C']
