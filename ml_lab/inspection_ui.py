"""Step 6: settings, scores and diagnostics of one fitted model."""
import json
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from ml_lab.display import dataframe, plot
from ml_lab.engine import cv_splits
from ml_lab.feature_steps import filtered_study
from ml_lab.progress import complete
from ml_lab.search_table import highlighted, sorted_results
from ml_lab.training_ui import BENCHMARKS, action_with_help, comparison_scores
from ml_lab.visuals import BLUE


def inspection_page(study,go_stage,plot_diagnostics):
    from ml_lab.inspection import explain_model
    S=st.session_state
    st.header('6 · Model inspection')
    if not S.runs:
        st.info('Train at least one model first.')
        return
    mode=study.get('evaluation','Validation set')
    lookup={run['id']:run for run in S.runs}
    initial=next((i for i,run in enumerate(S.runs) if run['name']!='Baseline'),0)
    choice=st.selectbox('Inspect experiment',list(lookup),index=initial,format_func=lambda key:key+' · '+lookup[key]['name']+' · '+lookup[key]['label'],key='compare_run',help='Choose a fitted candidate to review its settings, scores and diagnostics.')
    run=lookup[choice]
    S['_plot_run']=choice
    dataframe(comparison_scores([run]),hide_index=True,width='stretch')
    with st.expander('Selected parameters, pipeline and fit warnings'):
        st.write(run['note'] or 'No hypothesis recorded.')
        st.json({'selected_parameters':run['params'],'pipeline':run['config']})
        for warning in run['warnings']:st.warning(warning)
    if run.get('search_results'):
        results,selected=sorted_results(run['search_results'])
        if run['name']=='Baseline':
            st.subheader('Benchmark scores',help='Rank 1 is the best selection score. Ties share a rank.')
            def benchmark_label(params):
                strategy=json.loads(params).get('strategy',run['model_parameters']['strategy'])
                return BENCHMARKS.get(strategy,(strategy,))[0]
            results['Parameters']=results['Parameters'].map(benchmark_label)
            results=results.rename(columns={'Parameters':'Benchmark','Selection score':run['cv_metric']})
        else:
            st.subheader('Hyperparameter search results')
        st.dataframe(highlighted(results,selected),hide_index=True,width='stretch')
        st.caption(f"The highlighted row has the best score and is the one used. {run['search_method']} · {run['search_candidates']} candidate(s) · {run['evaluation']}")
    original_rows = len(study['train']) + len(study['val'])
    study = filtered_study(study, run['config'])
    if len(study['train']) + len(study['val']) != original_rows:
        st.caption(f"After exclusions · {len(study['train'])} training rows · {len(study['val'])} validation rows. Compare scores on equivalent samples.")
    if run.get('evaluation',mode)=='Cross-validation' or len(run['cv_scores'])>1:
        st.markdown('**Cross-validation '+run['cv_metric']+'**',help='Each bar shows one held-out fold. Large differences suggest performance depends on which rows were held out.')
        plot(px.bar(pd.DataFrame({'Fold':np.arange(1,len(run['cv_scores'])+1),'Score':run['cv_scores']}),x='Fold',y='Score',color_discrete_sequence=[BLUE]),width='stretch')
        sizes=run.get('fold_sizes')
        if not sizes and study.get('split_strategy')=='Sequential':
            st.caption('This saved run used earlier time-ordered folds. Its scores are preserved. New runs use shuffled folds.')
        else:
            if not sizes:
                sizes=[(len(a),len(b)) for a,b in cv_splits(study,run['folds'],run['repeats'])]
            dataframe(pd.DataFrame([{'Fold':i+1,'Fitting rows':a,'Scoring rows':b} for i,(a,b) in enumerate(sizes)]),hide_index=True,width='stretch')
    validation=bool(len(study['val']))
    diagnostic=study['data'].iloc[study['val'] if validation else study['train']]
    st.subheader('Validation diagnostics' if validation else 'Training diagnostics (in-sample)')
    if not validation:st.caption('Use the cross-validation scores above for model comparison. These plots describe the final candidate fitted on all development rows, not held-out predictions.')
    plot_diagnostics(run['pipeline'],diagnostic,study['target'],study['task'],extended=True)
    explain_model(run,study,diagnostic)
    if 'inspect' not in S.completed_steps:
        complete(S,'inspect')
        S['_draft_dirty']=True
        S['_resave_needed']=True
    if action_with_help('Continue to final test','Open model selection. Test scores stay hidden until you confirm and lock a model.',type='primary',disabled='train' not in S.completed_steps):go_stage(5)
