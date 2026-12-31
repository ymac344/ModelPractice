"""Models-by-experiments comparison below the leaderboard, and unique experiment names."""
import json
import numpy as np
import pandas as pd
import streamlit as st
from ml_lab.engine import MODEL_NAMES

LOWER_IS_BETTER = {'MAE', 'RMSE', 'Log loss'}
SELECTION_KEY = 'compare_experiments'


def experiment_names(runs):
    return list(dict.fromkeys(run['label'] for run in runs))


def name_problem(label, runs):
    """Explain why a label can't name a new experiment, or return None. Case and spacing don't count."""
    def plain(text):
        return ' '.join(text.split()).casefold()
    if not plain(label):
        return 'Enter an experiment label before training.'
    for used in experiment_names(runs):
        if plain(used) == plain(label):
            return f'The experiment label “{used}” is already used. Enter a different label, then train again.'
    return None


def include_experiment(state, label):
    """Show a newly trained experiment even if the user already changed the selection."""
    if SELECTION_KEY in state and label not in state[SELECTION_KEY]:
        state[SELECTION_KEY] = [*state[SELECTION_KEY], label]


def held_out_scores(run):
    """Validation scores or, for cross-validation, means over the held-out folds."""
    return run['val_metrics'] or run.get('cv_metrics') or {run['cv_metric']: float(np.mean(run['cv_scores']))}


def held_out_label(run):
    return 'Validation' if run['val_metrics'] else 'CV mean'


def comparison_table(runs, experiments, measure):
    """One row per model; training and held-out columns for each experiment."""
    rows = []
    for run in runs:
        if run['label'] in experiments:
            for part, scores in (('Train', run['train_metrics']), (held_out_label(run), held_out_scores(run))):
                rows.append((run['name'], run['label'], f'{part} {measure}', scores.get(measure, np.nan)))
    long = pd.DataFrame(rows, columns=['Model', 'Experiment', 'Score', 'Value'])
    table = long.pivot_table(index='Model', columns=['Experiment', 'Score'], values='Value', dropna=False, sort=False)
    parts = list(dict.fromkeys(long['Score']))
    table = table.reindex(index=[name for name in MODEL_NAMES if name in set(long['Model'])],
                          columns=pd.MultiIndex.from_product([[e for e in experiment_names(runs) if e in experiments], parts]))
    return table.rename_axis(index='Model')


def candidate_rows(runs):
    """Every hyperparameter combination that was tried, with its scores, for the Excel export."""
    rows = []
    for run in runs:
        chosen = False
        scores = run.get('candidate_scores') or [{}] * len(run.get('search_results', []))
        for result, extra in zip(run.get('search_results', []), scores):
            best = not chosen and result['Rank'] == 1
            chosen = chosen or best
            parameters = {**(run.get('fixed_parameters') or {}), **json.loads(result['Parameters'])}
            result = {**result, 'Parameters': json.dumps(parameters) if parameters else 'Default settings'}
            rows.append({'Run': run['id'], 'Model': run['name'], 'Experiment': run.get('label'), 'Selected': 'Yes' if best else 'No',
                         **result, **extra})
    return rows


def comparison_panel(runs):
    st.subheader('Compare experiments')
    names = experiment_names(runs)
    if SELECTION_KEY in st.session_state:
        st.session_state[SELECTION_KEY] = [name for name in st.session_state[SELECTION_KEY] if name in names]
    else:
        st.session_state[SELECTION_KEY] = names
    measures = list(dict.fromkeys(key for run in runs for key in run['train_metrics']))
    left, right = st.columns([2, 1])
    selected = left.multiselect('Experiments to compare', names, key=SELECTION_KEY, help='Each selected experiment gets its own columns.')
    measure = right.selectbox('Performance measure', measures, index=measures.index(runs[0]['cv_metric']), key='compare_measure',
                              help='The score shown for every model and experiment.')
    if not selected:
        st.info('Select at least one experiment.')
        return
    st.caption(f"{measure}: {'lower' if measure in LOWER_IS_BETTER else 'higher'} is better. A dash means that the model has no score in that experiment.")
    st.dataframe(comparison_table(runs, selected, measure).style.format('{:.3f}', na_rep='—'), width='stretch')
