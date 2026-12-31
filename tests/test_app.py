from pathlib import Path
from streamlit.testing.v1 import AppTest
APP=Path(__file__).resolve().parents[1]/'app.py'

def click(at,label):
    if label=='Create study' and not any(b.label==label for b in at.button):
        click(at,'Use dataset & configure evaluation')
    next(b for b in at.button if b.label==label).click().run(timeout=120)
    healthy(at)
    return at

def healthy(at):
    assert not at.exception, [e.message for e in at.exception]
    assert not at.error, [e.value for e in at.error]

def stage(at,index):
    from ml_lab.progress import STAGES
    at.sidebar.radio[0].set_value(STAGES[0 if index==0 else index+1]).run(timeout=120)
    healthy(at)

def test_full_regression_workflow_and_lock():
    from ml_lab.sample import sample_data
    at=uploaded_app(sample_data());healthy(at)
    about = next(e for e in at.sidebar.expander if e.label == "About the app")
    details = " ".join(m.value for m in about.markdown)
    assert all(s in details for s in ("OMG411", "Supply Chain Analytics", "University of Rochester",
                                       "Simon Business School", "Yaron Shaposhnik", "Licensing"))
    for name, url in [("University of Rochester", "https://www.rochester.edu/"),
                      ("Simon Business School", "https://simon.rochester.edu/"),
                      ("Yaron Shaposhnik", "https://yaronshap.github.io/")]:
        assert f"[{name}]({url})" in details
    assert any("MIT License" in c.value for c in about.caption)
    click(at,'Create study')
    assert [m.value for m in at.metric]==['540','180','180']
    downloads={d.label for d in at.download_button}
    assert not any('ZIP' in d for d in downloads)
    assert downloads.isdisjoint({'Download training data','Download split membership'})
    click(at,'Continue to preprocessing');click(at,'Apply pipeline')
    click(at,'Continue to model training')
    select_models(at,['Baseline','Linear / logistic'])
    click(at,'Train selected models')
    assert len(at.session_state['runs'])==2
    assert at.session_state['final'] is None
    assert len(at.sidebar.radio[0].options)==6
    stage(at,2)
    at.number_input(key='cfg_formula_count').set_value(1).run()
    at.text_input(key='cfg_formula_0_name').set_value('product')
    at.text_input(key='cfg_formula_0_text').set_value('[feature_1]*[feature_2]')
    click(at,'Apply pipeline');click(at,'Continue to model training')
    select_models(at,['Linear / logistic'])
    at.text_input(key='run_label').set_value('Experiment 2');click(at,'Train selected models')
    assert at.session_state['runs'][0]['config']['formulas']==[]
    assert len(at.session_state['runs'])==3
    assert not any(s.label=='Inspect experiment' for s in at.selectbox)
    click(at,'Continue to model inspection')
    at.selectbox(key='compare_run').set_value('R03').run()
    click(at,'Continue to final test')
    at.selectbox[0].set_value('R03').run()
    at.text_area[0].set_value('Lower validation MAE with a justified interaction.').run()
    at.checkbox[0].check().run()
    stage(at,3)
    stage(at,5)
    assert not at.checkbox(key='test_confirm').value
    assert at.selectbox(key='test_choice').value=='R03'
    assert '_inspection_final_shap' not in at.session_state
    at.checkbox(key='test_confirm').check().run()
    click(at,'Lock model & evaluate final test')
    assert at.session_state['final'] is not None
    assert len(at.sidebar.radio[0].options)==8
    final_model=at.session_state['final']['pipeline']
    assert at.session_state['_inspection_final_shap'][0] is final_model
    assert at.session_state['_inspection_final_curve'][0] is final_model
    assert any('Mean absolute SHAP' in d.value for d in at.dataframe)
    for title in ('SHAP importance', 'Partial dependence'):
        assert any(k.startswith('7 · Final test') and title in k for k in at.session_state['report_plots'])
    feature=at.selectbox(key='test_feature_R03')
    feature.set_value(feature.options[1]).run(timeout=120)
    healthy(at)
    assert at.session_state['_inspection_final_curve'][2]==feature.options[1]
    assert at.session_state['final']['pipeline'] is final_model
    comparison=at.dataframe[0].value.set_index('Metric')
    run=at.session_state['runs'][2]
    assert comparison.loc['MAE','Training']==run['train_metrics']['MAE']
    assert comparison.loc['MAE','Validation']==run['val_metrics']['MAE']
    assert comparison.loc['MAE','Final test']==at.session_state['final']['metrics']['MAE']
    assert comparison.loc['MAE','Baseline test']==at.session_state['final']['baseline_metrics']['MAE']
    stage(at,3)
    assert next(b for b in at.button if b.label=='Train selected models').disabled
    stage(at,2)
    assert next(b for b in at.button if b.label=='Apply pipeline').disabled
    stage(at,6)
    click(at,'Run batch prediction')
    assert len(at.session_state['batch_result']['predictions'])==900
    assert 'drift' not in at.session_state['batch_result']
    assert not any('monitor' in d.label.lower() for d in at.download_button)
    assert not any('Export' in label for label in at.sidebar.radio[0].options)
    assert at.sidebar.radio[0].value=='8 · Predict'
    assert not any(d.label=='Download activity log' for d in at.download_button)

def test_classification_smoke():
    from ml_lab.sample import sample_data
    at=uploaded_app(sample_data(task='Classification'))
    next(s for s in at.selectbox if s.label=='Prediction task').set_value('Classification')
    click(at,'Create study');click(at,'Continue to preprocessing');click(at,'Apply pipeline');stage(at,3)
    select_models(at,['Linear / logistic'])
    click(at,'Train selected models')
    scores=at.session_state['runs'][0]['val_metrics']
    assert {'Accuracy','Balanced accuracy','Macro F1','ROC AUC','Log loss'}==set(scores)
    assert at.session_state['runs'][0]['cv_metric']=='Balanced accuracy'
    click(at,'Continue to model inspection')
    assert at.sidebar.radio[0].value=='6 · Model inspection'
    assert at.selectbox(key='compare_class_R01').value==1
    assert at.session_state['_inspection_shap'][1]==1
    assert any('Mean absolute SHAP' in d.value for d in at.dataframe)
    assert any('Partial dependence' in k for k in at.session_state['report_plots'])
    assert any('SHAP importance' in k for k in at.session_state['report_plots'])
    at.selectbox(key='compare_class_R01').set_value(0).run()
    healthy(at)
    assert any('Mean absolute SHAP' in d.value for d in at.dataframe)
    cached=at.session_state['_inspection_shap']
    assert cached[1]==0
    stage(at,3)
    assert at.checkbox(key='run_include_Linear / logistic').value
    assert not at.checkbox(key='run_include_Random forest').value
    stage(at,4)
    assert at.session_state['_inspection_shap'][2] is cached[2]
    click(at,'Continue to final test')
    at.checkbox(key='test_confirm').check().run()
    click(at,'Lock model & evaluate final test')
    final=at.session_state['final']
    assert at.session_state['_inspection_final_shap'][0] is final['pipeline']
    assert at.session_state['_inspection_final_shap'][1]==1
    at.selectbox(key='test_class_R01').set_value(0).run(timeout=120)
    healthy(at)
    assert at.session_state['_inspection_final_shap'][1]==0
    assert at.session_state['_inspection_final_curve'][1]==0
    assert at.session_state['final'] is final


def uploaded_app(frame, filename='uploaded.csv'):
    # AppTest has no uploader setter: supply bytes at the UI upload boundary.
    script = f"""
import io
import runpy
from unittest.mock import patch
import streamlit as st
upload=io.BytesIO(st.session_state['_test_upload_bytes']);upload.name={filename!r}
def uploader(label, **kwargs):
    return upload if label in ['Dataset file','Prediction file'] else None
with patch.object(st, 'file_uploader', side_effect=uploader):
    runpy.run_path({str(APP)!r}, run_name='__main__')
"""
    at=AppTest.from_string(script,default_timeout=120)
    at.session_state['_test_upload_bytes']=frame.to_csv(index=False).encode()
    at.run()
    assert at.sidebar.radio[0].options==['1 · Dataset selection']
    assert not at.session_state['project']
    click(at,'Use dataset & configure evaluation')
    return at


def test_upload_drives_schema_and_new_study_resets_state():
    from ml_lab.sample import sample_data
    frame=sample_data(150).rename(columns={'feature_1':'observed_temperature','feature_2':'sensor_id','category':'material','target':'strength'})
    at=uploaded_app(frame);healthy(at)
    assert next(r for r in at.radio if r.label=='Evaluation approach').value=='Validation set'
    assert next(s for s in at.selectbox if s.label=='Target column').value=='strength'
    click(at,'Create study')
    assert set(at.session_state['config']['numeric'])=={'observed_temperature','sensor_id'}
    click(at,'Continue to preprocessing');click(at,'Apply pipeline');stage(at,3)
    select_models(at,['Linear / logistic'])
    click(at,'Train selected models')
    assert len(at.session_state['runs'])==1
    stage(at,0)
    other=sample_data(150,task='Classification').rename(columns={'target':'quality','feature_1':'length','feature_2':'width'})
    at.session_state['_test_upload_bytes']=other.to_csv(index=False).encode()
    at.run();healthy(at)
    next(r for r in at.radio if r.label=='Data source').set_value('Upload CSV or Excel').run()
    click(at,'Use dataset & configure evaluation')
    next(s for s in at.selectbox if s.label=='Prediction task').set_value('Classification')
    click(at,'Create study')
    assert at.session_state['study']['target']=='quality'
    assert at.session_state['runs']==[]
    click(at,'Continue to preprocessing');click(at,'Apply pipeline');stage(at,3)
    select_models(at,['Linear / logistic'])
    click(at,'Train selected models')
    assert 'Balanced accuracy' in at.session_state['runs'][0]['val_metrics']


def test_builtin_lecture_dataset():
    from ml_lab.sample import sample_data
    name='E-retailer sales (Lecture 3)'
    at=uploaded_app(sample_data(80))
    # uploaded_app stops at the split screen with an upload; go back and switch to the built-in dataset.
    stage(at,0)
    source=next(r for r in at.radio if r.label=='Data source')
    assert source.options==[name,'Upload CSV or Excel','Current dataset']
    assert source.value=='Current dataset'
    source.set_value(name).run();healthy(at)
    about=' '.join(m.value for m in at.markdown)
    assert 'https://demandprediction.github.io/dataset.html' in about and 'Cohen' in about
    assert [m.value for m in at.metric]==['4,400','9','10']
    click(at,'Use dataset & configure evaluation')
    data=at.session_state['selected_data']
    assert at.session_state['selected_source']==name
    assert list(data.columns)==['week','sku','weekly_sales','feat_main_page','color','price','vendor','functionality','weekly_revenue']
    assert (data.weekly_revenue-data.weekly_sales*data.price).abs().max()<.01
    next(r for r in at.radio if r.label=='Row split strategy').set_value('Sequential').run()
    at.multiselect(key='split_sort_columns').set_value(['week']).run()
    at.selectbox(key='split_target').set_value('weekly_sales').run()
    click(at,'Create study')
    study=at.session_state['study']
    weeks=[study['data'].iloc[study[part]].week for part in ('train','val','test')]
    assert [len(w) for w in weeks]==[2640,880,880]
    assert weeks[0].max()<weeks[1].min() and weeks[1].max()<weeks[2].min()


def test_eda_pair_controls_follow_variable_types():
    import json
    from pathlib import Path
    import pandas as pd
    at=uploaded_app(pd.read_csv(Path(__file__).parents[1]/'data'/'eretailer_sales.csv'))
    at.selectbox(key='split_target').set_value('weekly_sales').run()
    click(at,'Create study')
    def kind():return json.loads(next(p for p in at.get('plotly_chart') if 'eda_pair_manual' in p.proto.id).proto.spec)['data'][0]['type']
    assert (at.selectbox(key='eda_pair_x').value,at.selectbox(key='eda_pair_y').value)==('week','weekly_sales')
    for x,expected in (('functionality','bar'),('feat_main_page','bar'),('price','scatter'),('sku','scatter')):
        at.selectbox(key='eda_pair_x').set_value(x).run();healthy(at)
        assert at.selectbox(key='eda_pair_y').value=='weekly_sales' and kind().startswith(expected)
    at.checkbox(key='eda_pair_x_group_sku').check().run();healthy(at)
    assert kind()=='bar'
    at.selectbox(key='eda_pair_x').set_value('weekly_sales').run();healthy(at)
    assert at.selectbox(key='eda_pair_y').value!='weekly_sales'
    assert not any(s.label=='Compare target by category' for s in at.selectbox)


def test_eda_colored_pairs_and_suggestions():
    from sklearn.datasets import load_iris
    at=uploaded_app(load_iris(as_frame=True).frame)
    next(s for s in at.selectbox if s.label=='Prediction task').set_value('Classification')
    click(at,'Create study')
    study=at.session_state['study']
    expected=study['data'].iloc[study['train']].groupby('target',observed=True).mean().T
    expected.index.name='Feature'
    table=next(d.value for d in at.dataframe if d.value.index.name=='Feature')
    import pandas as pd
    pd.testing.assert_frame_equal(table,expected)
    x=next(s for s in at.selectbox if s.label=='X variable')
    y=next(s for s in at.selectbox if s.label=='Y variable')
    assert y.value=='target'
    assert x.value not in y.options
    click(at,'Suggest feature pairs')
    assert len(at.session_state['eda_pair_ranking'])==6
    suggested=next(s for s in at.selectbox if s.label=='Suggested pair')
    assert len(suggested.options)==5
    suggested.select_index(1).run();healthy(at)
    next(s for s in at.selectbox if s.label=='X variable').select_index(2).run();healthy(at)
    stage(at,0)
    click(at,'Create study')
    assert 'eda_pair_ranking' not in at.session_state


def test_eda_embedding_controls_and_results():
    from sklearn.datasets import load_iris
    at=uploaded_app(load_iris(as_frame=True).frame)
    next(s for s in at.selectbox if s.label=='Prediction task').set_value('Classification')
    click(at,'Create study')
    for method in ['PCA','t-SNE','UMAP']:
        next(s for s in at.selectbox if s.label=='Embedding method').set_value(method).run()
        healthy(at)
        click(at,'Compute embedding')
        result=at.session_state['eda_embeddings'][method]['result']
        assert len(result['points'])==len(at.session_state['study']['train'])
    next(s for s in at.selectbox if s.label=='Embedding method').set_value('PCA').run()
    assert len(at.session_state['eda_embeddings'])==3
    next(s for s in at.checkbox if s.label=='Whiten components').check()
    click(at,'Compute embedding')
    assert at.session_state['eda_embeddings']['PCA']['signature']['settings']['parameters']['whiten']
    color=at.selectbox(key='eda_embedding_color')
    assert color.label=='Color by' and color.value=='target'
    saved=at.session_state['eda_embeddings']['PCA']['result']
    color.set_value(color.options[0]).run();healthy(at)
    assert at.session_state['eda_embeddings']['PCA']['result'] is saved
    assert not any('Compute the embedding again' in i.value for i in at.info)
    stage(at,0)
    click(at,'Create study')
    assert 'eda_embeddings' not in at.session_state


def test_custom_missing_markers_apply_clear_runs_and_remove_rules():
    from ml_lab.sample import sample_data
    frame=sample_data(150)
    frame.loc[:20,'feature_1']=-999
    frame.loc[:20,'category']='unknown'
    at=uploaded_app(frame)
    click(at,'Create study');click(at,'Continue to preprocessing');click(at,'Apply pipeline');stage(at,3)
    select_models(at,['Baseline'])
    click(at,'Train selected models')
    assert at.session_state['runs']
    stage(at,1)
    next(s for s in at.selectbox if s.label=='Apply markers to').set_value('feature_1').run()
    next(t for t in at.text_area if t.label.startswith('Missing-value markers')).set_value('-999')
    click(at,'Apply missing-value markers')
    assert at.session_state['study']['data'].feature_1.isna().sum()==21
    assert not at.session_state['runs']
    next(s for s in at.selectbox if s.label=='Apply markers to').set_value(None).run()
    next(t for t in at.text_area if t.label.startswith('Missing-value markers')).set_value('unknown')
    click(at,'Apply missing-value markers')
    assert at.session_state['study']['data'].category.isna().sum()==21
    assert at.session_state['study']['data'].feature_1.isna().sum()==21
    next(s for s in at.selectbox if s.label=='Apply markers to').set_value('feature_1').run()
    next(t for t in at.text_area if t.label.startswith('Missing-value markers')).set_value('')
    click(at,'Apply missing-value markers')
    assert at.session_state['study']['data'].feature_1.isna().sum()==0
    assert at.session_state['study']['data'].category.isna().sum()==21


def select_models(at,names):
    from ml_lab.engine import MODEL_NAMES
    for name in MODEL_NAMES:
        toggle=at.checkbox(key='run_include_'+name)
        assert toggle.label==f'**{name}**'
        toggle.set_value(name in names).run()
    healthy(at)


def enable_legacy_graph_for_test(monkeypatch):
    # Exercise the retained graph editor without exposing it to users.
    from ml_lab.graph_ui import graph_builder
    from ml_lab.engine import validate_config
    def render(study, save_project, go_stage):
        graph_builder(study, save_project, validate_config)
    monkeypatch.setattr('ml_lab.feature_ui.feature_editor', render)


def test_graph_authoring_generate_and_repository_resume(monkeypatch):
    from ml_lab.feature_ui import feature_editor
    enable_legacy_graph_for_test(monkeypatch)
    from sklearn.datasets import load_iris
    from ml_lab.repository import list_projects,list_snapshots
    frame=load_iris(as_frame=True).frame
    at=uploaded_app(frame)
    next(s for s in at.selectbox if s.label=='Prediction task').set_value('Classification')
    click(at,'Create study');click(at,'Continue to preprocessing')
    click(at,'Generate scikit-learn pipeline')
    assert at.session_state['graph_preview']['columns']==4
    next(s for s in at.selectbox if s.label=='Select a node').set_value('input').run()
    next(s for s in at.selectbox if s.label=='Node action').set_value('Filter columns').run()
    next(s for s in at.multiselect if s.label=='Columns to keep').set_value(list(frame.columns[:2]))
    click(at,'Add filtered node')
    first=at.session_state['graph_draft']['nodes'][0]['id']
    next(s for s in at.selectbox if s.label=='Select a node').set_value(first).run()
    next(s for s in at.selectbox if s.label=='Node action').set_value('Transform').run()
    next(s for s in at.selectbox if s.label=='Transformation').set_value('Polynomial features').run()
    click(at,'Add transformation')
    final=at.session_state['graph_draft']['nodes'][-1]['id']
    next(s for s in at.selectbox if s.label=='Select a node').set_value(final).run()
    next(s for s in at.selectbox if s.label=='Node action').set_value('Select as final node').run()
    click(at,'Use as final node');click(at,'Generate scikit-learn pipeline')
    assert at.session_state['graph_preview']['columns']==5
    project=at.session_state['project']['id']
    assert len(list_snapshots(project))>=4
    # Reopen the legacy graph with the live feature editor.
    monkeypatch.setattr('ml_lab.feature_ui.feature_editor', feature_editor)
    resumed=AppTest.from_file(str(APP),default_timeout=120).run();healthy(resumed)
    assert resumed.sidebar.radio[0].value=='1 · Dataset selection'
    click(resumed,'Open selected project')
    assert resumed.session_state['project']['id']==project
    assert resumed.session_state['generated_pipeline'] is not None
    assert resumed.session_state['graph_preview']['columns']==5
    stage(resumed,2)
    assert not any(r.label=='Pipeline builder' for r in resumed.radio)
    assert resumed.selectbox(key='cfg_feature_0_type').value=='Numeric'
    click(resumed,'Continue to model training')
    assert resumed.session_state['config']['graph']['nodes']
    stage(resumed,0)
    click(resumed,'Delete selected project')
    assert not list_projects()
    from ml_lab.repository import repository_root
    assert not (repository_root()/project).exists()


def test_training_cards_random_search_and_sequential_cv():
    from ml_lab.sample import sample_data
    frame=sample_data(120).drop(columns='category')
    at=uploaded_app(frame)
    labels=[r.label for r in at.radio]
    assert labels.index('Row split strategy') < labels.index('Evaluation approach')
    assert not any('Group identifier' in s.label for s in at.selectbox)
    next(r for r in at.radio if r.label=='Evaluation approach').set_value('Cross-validation').run()
    next(r for r in at.radio if r.label=='Row split strategy').set_value('Sequential').run()
    assert not at.selectbox(key='split_repeats').disabled
    at.selectbox(key='split_repeats').set_value(2)
    next(s for s in at.selectbox if s.label=='Cross-validation folds').set_value(3)
    click(at,'Create study')
    assert not len(at.session_state['study']['val'])
    click(at,'Continue to preprocessing');click(at,'Apply pipeline');stage(at,3);select_models(at,['Linear / logistic'])
    fields=[t for t in at.text_input if t.label.startswith('Candidate values for ') and t.label.endswith(' · Linear / logistic')]
    assert len(fields)==4
    assert next(t for t in fields if t.label.startswith('Candidate values for alpha')).value=='[1.0]'
    next(m for m in at.multiselect if m.label=='Hyperparameters to tune · Linear / logistic').set_value(['alpha']).run()
    next(t for t in at.text_input if t.label=='Candidate values for alpha · Linear / logistic').set_value('[0.1, 1.0, 10.0]')
    next(s for s in at.selectbox if s.label=='Search method · Linear / logistic').set_value('Randomized search').run()
    assert next(t for t in at.text_input if t.label=='Candidate values for alpha · Linear / logistic').value=='[0.0001, 100.0]'
    assert next(s for s in at.selectbox if s.label=='Sampling for alpha · Linear / logistic').value=='Log-uniform range'
    next(n for n in at.number_input if n.label=='Random search candidates · Linear / logistic').set_value(2)
    click(at,'Train selected models')
    run=at.session_state['runs'][0]
    assert run['evaluation']=='Cross-validation' and run['search_candidates']==2
    assert len(run['cv_scores'])==6 and not run['val_metrics']
    assert run['fold_sizes']==[(64,32)]*6
    stage(at,4)
    assert any('Training diagnostics' in h.value for h in at.subheader)
    assert not any("permutation importance" in b.label for b in at.button)
    stage(at,5)
    assert 'Final test' not in at.dataframe[0].value.columns
    assert not at.text_area(key='test_reason').value
    lock_label='Lock model & evaluate final test'
    assert next(b for b in at.button if b.label==lock_label).disabled
    at.checkbox(key='test_confirm').check().run()
    assert not next(b for b in at.button if b.label==lock_label).disabled
    click(at,lock_label)
    assert at.session_state['final']['reasoning']==''
    comparison=at.dataframe[0].value.set_index('Metric')
    from math import isclose
    assert isclose(comparison.loc['MAE','Cross-validation mean'],sum(run['cv_scores'])/6)
    assert comparison['Cross-validation mean'].count()==1
    assert comparison.loc['MAE','Final test']==at.session_state['final']['metrics']['MAE']


def test_progress_checks_and_changed_dataset_reset():
    from ml_lab.sample import sample_data
    from ml_lab.progress import STAGES
    frame=sample_data(120).drop(columns='category')
    at=uploaded_app(frame)
    assert at.session_state['completed_steps']==['dataset']
    assert '1 · Dataset selection ✓' in at.sidebar.radio[0].options
    click(at,'Create study')
    click(at,'Continue to preprocessing')
    assert not any(r.label=='Pipeline builder' for r in at.radio)
    assert not any(b.label=='Generate scikit-learn pipeline' for b in at.button)
    assert not any(m.label=='Numeric predictors' for m in at.multiselect)
    click(at,'Apply pipeline')
    assert '4 · Preprocessing ✓' in at.sidebar.radio[0].options
    stage(at,3);select_models(at,['Linear / logistic']);click(at,'Train selected models')
    assert '5 · Train & compare ✓' in at.sidebar.radio[0].options
    stage(at,0)
    assert not any('Sample' in option for option in next(r for r in at.radio if r.label=='Data source').options)
    changed=frame.copy();changed.iloc[0,0]+=50
    at.session_state['_test_upload_bytes']=changed.to_csv(index=False).encode()
    next(r for r in at.radio if r.label=='Data source').set_value('Upload CSV or Excel').run()
    click(at,'Use dataset & configure evaluation')
    assert at.session_state['study'] is None
    assert at.session_state['runs']==[] and at.session_state['config'] is None
    assert at.session_state['completed_steps']==['dataset']
    assert len(at.sidebar.radio[0].options)==2


def test_graph_duplicate_rename_and_cascade_delete(monkeypatch):
    enable_legacy_graph_for_test(monkeypatch)
    from ml_lab.sample import sample_data
    at=uploaded_app(sample_data(120).drop(columns='category'))
    click(at,'Create study');click(at,'Continue to preprocessing')
    def action(node,name):
        next(s for s in at.selectbox if s.label=='Select a node').set_value(node).run()
        next(s for s in at.selectbox if s.label=='Node action').set_value(name).run()
    action('input','Duplicate');click(at,'Create copies')
    nodes=at.session_state['graph_draft']['nodes']
    assert len(nodes)==2
    assert [n['label'] for n in nodes]==['Original features copy 1','Original features copy 2']
    first,second=[n['id'] for n in nodes]
    action(first,'Rename')
    next(t for t in at.text_input if t.label=='Node name').set_value('My branch')
    click(at,'Rename node')
    assert at.session_state['graph_draft']['nodes'][0]['label']=='My branch'
    action(first,'Merge branches')
    next(m for m in at.multiselect if m.label=='Other nodes to join').set_value([second]).run()
    click(at,'Merge selected branches')
    merged=at.session_state['graph_draft']['nodes'][-1]['id']
    action(merged,'Select as final node');click(at,'Use as final node')
    action(first,'Delete');click(at,'Delete node and downstream nodes')
    graph=at.session_state['graph_draft']
    assert [n['id'] for n in graph['nodes']]==[second]
    assert graph['output']=='input'
    healthy(at)


def test_app_opens_at_dataset_selection_and_names_project_after_dataset():
    from ml_lab.sample import sample_data
    at=AppTest.from_file(str(APP),default_timeout=120).run();healthy(at)
    assert at.sidebar.radio[0].options==['1 · Dataset selection']
    assert not at.text_input and not at.sidebar.button
    at=uploaded_app(sample_data(80),'weekly demand.v2.CSV')
    assert at.session_state['project']['name']=='weekly demand.v2'
    project=at.session_state['project']['id']
    stage(at,0)
    at.radio(key='data_source').set_value('E-retailer sales (Lecture 3)').run()
    click(at,'Use dataset & configure evaluation')
    assert at.session_state['project']['name']=='E-retailer sales (Lecture 3)'
    assert at.session_state['project']['id']==project


def test_project_with_its_own_name_keeps_it_when_the_dataset_changes():
    from ml_lab.repository import create_project,save_snapshot
    from ml_lab.sample import sample_data
    project=create_project('My study','Weekly sales')
    save_snapshot(project['id'],dict(selected_data=sample_data(80),selected_source='old.csv',completed_steps=['project','dataset']))
    at=AppTest.from_file(str(APP),default_timeout=120).run()
    click(at,'Open selected project')
    assert at.sidebar.radio[0].value=='2 · Split & evaluation'
    assert at.session_state['completed_steps']==['dataset']
    stage(at,0)
    at.radio(key='data_source').set_value('E-retailer sales (Lecture 3)').run()
    click(at,'Use dataset & configure evaluation')
    assert at.session_state['project']['name']=='My study'
    assert at.session_state['project']['description']=='Weekly sales'


def test_fully_connected_network_controls_reach_training():
    from ml_lab.sample import sample_data
    at=uploaded_app(sample_data(90).drop(columns='category'))
    click(at,'Create study');click(at,'Continue to preprocessing');click(at,'Apply pipeline');stage(at,3)
    select_models(at,['Neural network (MLP)'])
    next(n for n in at.number_input if n.label=='Number of hidden layers').set_value(2).run()
    next(n for n in at.number_input if n.label=='Units in hidden layer 1').set_value(8)
    next(n for n in at.number_input if n.label=='Units in hidden layer 2').set_value(4)
    next(s for s in at.selectbox if s.label=='Hidden-layer activation').set_value('tanh')
    next(n for n in at.number_input if n.label=='Initial learning rate').set_value(.005)
    next(t for t in at.text_input if t.label=='Candidate values for max_iter · Neural network (MLP)').set_value('[10]')
    click(at,'Train selected models')
    run=at.session_state['runs'][0]
    model=run['pipeline'].named_steps['model']
    assert model.hidden_layer_sizes==(8,4)
    assert model.activation=='tanh' and model.learning_rate_init==.005
    assert [weights.shape[1] for weights in model.coefs_[:-1]]==[8,4]
    stage(at,1);stage(at,3)
    assert next(n for n in at.number_input if n.label=='Number of hidden layers').value==2
    assert next(n for n in at.number_input if n.label=='Units in hidden layer 2').value==4
    healthy(at)


def test_feature_editor_training_and_restore():
    from ml_lab.sample import sample_data
    at=uploaded_app(sample_data())
    click(at,'Create study')
    click(at,'Continue to preprocessing')
    at.number_input(key='cfg_formula_count').set_value(1).run()
    at.text_input(key='cfg_formula_0_name').set_value('extra')
    at.text_input(key='cfg_formula_0_text').set_value(r'\sqrt{[feature_1]^2}')
    at.multiselect(key='cfg_feature_0Numeric_steps').set_value(['Signed log','Standard'])
    at.selectbox(key='cfg_feature_0Numeric_fill').set_value('Median')
    click(at,'Apply pipeline')
    assert 'extra' in at.session_state['cfg_feature_preview']
    click(at,'Continue to model training')
    select_models(at,['Baseline'])
    click(at,'Train selected models')
    stage(at,2)
    assert at.text_input(key='cfg_formula_0_name').value=='extra'
    assert at.multiselect(key='cfg_feature_0Numeric_steps').value==['Signed log','Standard']
    resumed=AppTest.from_file(str(APP),default_timeout=120).run()
    click(resumed,'Open selected project')
    stage(resumed,2)
    assert resumed.text_input(key='cfg_formula_0_text').value==r'\sqrt{[feature_1]^2}'
    model=resumed.session_state['runs'][0]['pipeline']
    assert 'extra' in model.named_steps['features'].transform(sample_data().head())
    resumed.text_input(key='cfg_formula_0_text').set_value('[target] + 1')
    next(b for b in resumed.button if b.label=='Apply pipeline').click().run()
    assert any('Unknown input' in e.value for e in resumed.error)
    assert resumed.session_state['config']['formulas'][0]['formula']==r'\sqrt{[feature_1]^2}'


def test_date_and_exclusion_editor():
    import pandas as pd
    from ml_lab.artifacts import manifest
    from ml_lab.engine import final_fit
    from ml_lab.search import train_search
    data = pd.DataFrame({"when": pd.date_range("2024-01-01", periods=100).astype(str),
                         "skip": range(100), "omit": range(100), "target": range(100)})
    data.loc[::10, "when"] = "bad date"
    at = uploaded_app(data)
    click(at, "Create study")
    click(at, "Continue to preprocessing")
    assert all(at.checkbox(key=f"cfg_feature_{i}_include").value for i in range(4))
    assert at.checkbox(key="cfg_feature_3_include").disabled
    at.checkbox(key="cfg_feature_1_include").uncheck()
    at.selectbox(key="cfg_feature_2Numeric_fill").set_value("Exclude column")
    at.selectbox(key="cfg_feature_0_type").set_value("Date").run()
    healthy(at)
    for i in range(4):
        assert at.selectbox(key=f"cfg_feature_0Date{i}").value == "Ignored"
    at.selectbox(key="cfg_feature_0Date1").set_value("Binary")
    at.selectbox(key="cfg_feature_0Date2").set_value("Numerical")
    at.selectbox(key="cfg_feature_0Date_fill").set_value("Exclude row")
    click(at, "Apply pipeline")
    assert sum(at.session_state["cfg_dropped"]) == 10
    assert len(at.session_state["cfg_feature_preview"].columns) == 5
    resumed=AppTest.from_file(str(APP),default_timeout=120).run()
    click(resumed,"Open selected project")
    stage(resumed,2)
    assert not resumed.checkbox(key="cfg_feature_1_include").value
    assert resumed.selectbox(key="cfg_feature_2Numeric_fill").value == "Exclude column"
    assert resumed.selectbox(key="cfg_feature_0Date1").value == "Binary"
    study=resumed.session_state["study"]
    run=train_search(study,resumed.session_state["config"],"Baseline",{})
    assert manifest(study,final_fit(study,run))["features"] == ["when"]


def test_binary_editor_remembers_positive_value():
    import pandas as pd
    from ml_lab.artifacts import export_bundle, load_bundle, manifest
    from ml_lab.engine import final_fit
    from ml_lab.search import train_search
    frame = pd.DataFrame({"flag": ["Yes", "No"] * 50, "target": range(100)})
    at = uploaded_app(frame)
    click(at, "Create study")
    click(at, "Continue to preprocessing")
    at.selectbox(key="cfg_feature_0_type").set_value("Binary").run()
    healthy(at)
    assert at.selectbox(key="cfg_feature_0Binary_one").value == "Yes"
    at.selectbox(key="cfg_feature_0Binary_one").set_value("No")
    click(at, "Apply pipeline")
    resumed = AppTest.from_file(str(APP), default_timeout=120).run()
    click(resumed, "Open selected project")
    stage(resumed, 2)
    assert resumed.selectbox(key="cfg_feature_0_type").value == "Binary"
    assert resumed.selectbox(key="cfg_feature_0Binary_one").value == "No"
    study = resumed.session_state["study"]
    run = train_search(study, resumed.session_state["config"], "Linear / logistic", {})
    final = final_fit(study, run)
    loaded, _ = load_bundle(export_bundle(final["pipeline"], manifest(study, final)))
    assert loaded.named_steps["features"].transform(frame.head(2)).flag.tolist() == [0, 1]


def test_lag_only_model_and_sidebar_log():
    import numpy as np
    import pandas as pd
    from ml_lab.artifacts import manifest, load_bundle, export_bundle
    from ml_lab.engine import final_fit
    from ml_lab.search import train_search
    raw = pd.DataFrame({"period": range(100), "price": np.arange(100) * 2, "sales": range(100)})
    at = uploaded_app(raw)
    assert not at.sidebar.download_button
    at.radio(key="split_strategy").set_value("Sequential").run()
    click(at, "Create study")
    click(at, "Continue to preprocessing")
    at.checkbox(key="cfg_feature_0_include").uncheck()
    at.checkbox(key="cfg_feature_1_include").uncheck()
    at.selectbox(key="cfg_lag_time").set_value("period").run()
    healthy(at)
    at.checkbox(key="cfg_lag_1_use").check().run()
    assert at.selectbox(key="cfg_lag_1_fill").value == "Exclude row"
    at.number_input(key="cfg_lag_1_periods").set_value(2)
    at.selectbox(key="cfg_lag_1_fill").set_value("Zero")
    click(at, "Apply pipeline")
    preview = at.session_state["cfg_feature_preview"]
    assert list(preview) == ["price_lag_1", "price_lag_2"]
    history = at.session_state["cfg_lag_preview"]
    assert history.period.is_monotonic_increasing
    assert history.price_lag_1.equals(history.price.shift(1))
    assert history.price_lag_2.equals(history.price.shift(2))
    study = at.session_state["study"]
    training = study["data"].iloc[study["train"]]
    expected = training.sort_values("period").price.shift(2).fillna(0)
    np.testing.assert_array_equal(preview.price_lag_2, expected.loc[preview.index])
    reopened = AppTest.from_file(str(APP), default_timeout=120).run()
    click(reopened, "Open selected project")
    stage(reopened, 2)
    assert reopened.selectbox(key="cfg_lag_time").value == "period"
    assert reopened.number_input(key="cfg_lag_1_periods").value == 2
    click(reopened, "Continue to model training")
    select_models(reopened, ["Linear / logistic"])
    click(reopened, "Train selected models")
    click(reopened, "Continue to model inspection")
    assert not any("permutation importance" in b.label for b in reopened.button)
    assert any("price_lag_2" in table.value["Feature"].tolist() for table in reopened.dataframe if "Feature" in table.value)
    stage(reopened, 2)
    assert not reopened.checkbox(key="cfg_feature_1_include").value
    run = train_search(study, reopened.session_state["config"], "Linear / logistic", {})
    final = final_fit(study, run)
    loaded, meta = load_bundle(export_bundle(final["pipeline"], manifest(study, final)))
    assert set(meta["features"]) == {"price", "period"}
    future = pd.DataFrame({"period": [102, 100, 101], "price": [204, 200, 202]})
    out = loaded.named_steps["features"].transform(future)
    assert out.price_lag_2.iloc[0] == 200


def test_lag_matching_editor_checks_sku_and_store():
    import pandas as pd
    frame = pd.DataFrame([(week,sku,store,week*5+store,week+1) for week in range(20)
                          for sku in ("X","Y") for store in (1,2)],
                         columns=["week","sku","store","price","sales"])
    at = uploaded_app(frame)
    at.radio(key="split_strategy").set_value("Sequential").run()
    click(at,"Create study")
    click(at,"Continue to preprocessing")
    at.selectbox(key="cfg_lag_time").set_value("week").run()
    match = at.multiselect(key="cfg_lag_match_1")
    assert set(match.options)=={"sku","store","price"}
    match.set_value(["sku"]).run()
    at.checkbox(key="cfg_lag_3_use").check()
    stage(at,1)
    stage(at,2)
    assert at.checkbox(key="cfg_lag_3_use").value
    assert at.multiselect(key="cfg_lag_match_1").value==["sku"]
    next(b for b in at.button if b.label=="Apply pipeline").click().run()
    assert any("duplicate combinations" in e.value for e in at.error)
    at.multiselect(key="cfg_lag_match_1").set_value(["sku","store"]).run()
    click(at,"Apply pipeline")
    assert at.session_state["cfg_lag_counts"]["price_lag_1"] > 0
    resumed = AppTest.from_file(str(APP),default_timeout=120).run()
    click(resumed,"Open selected project")
    stage(resumed,2)
    assert resumed.multiselect(key="cfg_lag_match_1").value == ["sku","store"]


def test_sidebar_saves_pipeline_draft_and_tracks_review_until_retrained():
    from ml_lab.sample import sample_data
    from ml_lab.repository import load_snapshot
    at=uploaded_app(sample_data(120).drop(columns='category'))
    click(at,'Create study')
    click(at,'Continue to preprocessing')
    click(at,'Apply pipeline')
    stage(at,3)
    select_models(at,['Baseline'])
    click(at,'Train selected models')
    stage(at,2)
    assert '5 · Train & compare ✓' in at.sidebar.radio[0].options
    key='cfg_feature_0_include'
    at.checkbox(key=key).uncheck().run()
    assert '5 · Train & compare ↻' in at.sidebar.radio[0].options
    stage(at,1)
    _,snapshot=load_snapshot(at.session_state['project']['id'])
    assert snapshot['draft_controls']['pipeline'][key] is False
    assert snapshot['config']==snapshot['runs'][0]['config']
    stage(at,2)
    assert not at.checkbox(key=key).value
    at.checkbox(key=key).check().run()
    assert '5 · Train & compare ✓' in at.sidebar.radio[0].options
    at.checkbox(key=key).uncheck().run()
    click(at,'Apply pipeline')
    assert '4 · Preprocessing ✓' in at.sidebar.radio[0].options
    assert '5 · Train & compare ↻' in at.sidebar.radio[0].options
    assert len(at.sidebar.radio[0].options)==5
    stage(at,3)
    assert next(b for b in at.button if b.label=='Continue to model inspection').disabled
    at.text_input(key='run_label').set_value('Experiment 2');click(at,'Train selected models')
    assert '5 · Train & compare ✓' in at.sidebar.radio[0].options


def test_sidebar_preserves_split_and_feature_choices_across_reopen():
    from ml_lab.sample import sample_data
    from ml_lab.progress import STAGES
    at=uploaded_app(sample_data(120))
    at.slider(key='split_test').set_value(25).run()
    stage(at,0)
    at.sidebar.radio[0].set_value(STAGES[1]).run()
    assert at.slider(key='split_test').value == 25
    click(at,'Create study')
    click(at,'Continue to preprocessing')
    at.multiselect(key='cfg_feature_0Numeric_steps').set_value(['Standard']).run()
    stage(at,1)
    resumed=AppTest.from_file(str(APP),default_timeout=120).run()
    click(resumed,'Open selected project')
    stage(resumed,2)
    assert resumed.multiselect(key='cfg_feature_0Numeric_steps').value==['Standard']
    resumed.sidebar.radio[0].set_value(STAGES[1]).run()
    click(resumed,'Create study')
    click(resumed,'Continue to preprocessing')
    assert resumed.multiselect(key='cfg_feature_0Numeric_steps').value==[]


def test_baseline_checklist_and_saved_selection():
    from ml_lab.sample import sample_data
    for task, options in [('Regression',['mean','median']),
                          ('Classification',['prior','most_frequent','stratified'])]:
        at=uploaded_app(sample_data(120, task=task).drop(columns='category'))
        at.selectbox(key='split_task').set_value(task)
        click(at,'Create study')
        click(at,'Continue to preprocessing')
        click(at,'Apply pipeline')
        stage(at,3)
        from ml_lab.engine import MODEL_NAMES
        docs=[m.value for m in at.caption if 'https://scikit-learn.org/' in m.value]
        assert len(docs)==len(MODEL_NAMES)
        assert 'sklearn.linear_model.'+('Ridge' if task=='Regression' else 'LogisticRegression')+'.html' in docs[1]
        assert 'sklearn.neural_network.MLP'+('Regressor' if task=='Regression' else 'Classifier')+'.html' in docs[-1]
        assert all(at.checkbox(key='run_benchmark_'+option).value for option in options)
        assert not any(s.label.endswith(' · Baseline') for s in at.selectbox)
        select_models(at,['Baseline'])
        if task=='Regression':
            at.checkbox(key='run_benchmark_mean').uncheck().run()
            stage(at,2)
            stage(at,3)
            assert not at.checkbox(key='run_benchmark_mean').value
            options=options[1:]
        click(at,'Train selected models')
        assert at.session_state['runs'][0]['tuning_grid']=={'strategy':options}
        click(at,'Continue to model inspection')
        assert any('Benchmark' in table.value.columns and len(table.value)==len(options)
                   for table in at.dataframe)


def test_saved_project_resumes_at_first_incomplete_screen():
    from ml_lab.progress import STAGES
    from ml_lab.sample import sample_data
    at=uploaded_app(sample_data(80))
    assert len(at.sidebar.radio[0].options)==2
    at.session_state['_next_stage']=STAGES[5]
    at.run()
    assert at.sidebar.radio[0].value==STAGES[1]
    resumed=AppTest.from_file(str(APP),default_timeout=120).run()
    click(resumed,'Open selected project')
    assert resumed.sidebar.radio[0].value==STAGES[1]
    assert resumed.sidebar.radio[0].options==at.sidebar.radio[0].options
    click(resumed,'Create study')
    assert len(resumed.sidebar.radio[0].options)==3
    click(resumed,'Continue to preprocessing')
    assert len(resumed.sidebar.radio[0].options)==4
    assert next(b for b in resumed.button if b.label=='Continue to model training').disabled
    click(resumed,'Apply pipeline')
    assert len(resumed.sidebar.radio[0].options)==5


def test_web_version_has_no_saving_loading_or_export(monkeypatch):
    from ml_lab.sample import sample_data
    monkeypatch.delenv('ML_LAB_PROJECTS_DIR')
    at=uploaded_app(sample_data(80))
    assert any('Refreshing or closing this page clears your work' in c.value for c in at.caption)
    click(at,'Create study');click(at,'Continue to preprocessing');click(at,'Apply pipeline')
    stage(at,3);select_models(at,['Baseline']);click(at,'Train selected models')
    for index in (0,1,2,3):
        stage(at,index)
        assert not at.sidebar.button
        assert [d.label for d in at.sidebar.download_button]==['Export results']
        assert not any('Saved local projects' in e.label for e in at.expander)
        labels=[w.label for w in [*at.button,*at.download_button]]
        assert not any(word in label.lower() for label in labels for word in ('zip','project','save'))


def test_export_results_identifies_the_session():
    import io
    import re
    from unittest.mock import patch
    import openpyxl
    from ml_lab.export_ui import results_workbook
    from ml_lab.portable import STATE_KEYS
    from ml_lab.repository import activity_entries
    from ml_lab.sample import sample_data
    at=uploaded_app(sample_data(80),'demand.csv')
    session=at.session_state['session_id'];started=at.session_state['session_started']
    assert re.fullmatch(r'ML(-[2-9A-HJKMNP-Z]{4}){2}',session)
    click(at,'Create study');click(at,'Continue to preprocessing');click(at,'Apply pipeline')
    stage(at,3)
    assert not at.sidebar.download_button
    select_models(at,['Baseline','Linear / logistic']);click(at,'Train selected models')
    assert [d.label for d in at.sidebar.download_button]==['Export results']
    assert (at.session_state['session_id'],at.session_state['session_started'])==(session,started)
    work={k:at.session_state[k] for k in STATE_KEYS if k in at.session_state}
    project=at.session_state['project']
    with patch('ml_lab.archive.render_plots',return_value=[]):
        data=results_workbook(work,session,started,project,activity_entries(project['id']),{})
    book=openpyxl.load_workbook(io.BytesIO(data))
    assert book.sheetnames[:2]==['Session','Overview'] and 'Evaluation' in book.sheetnames
    fields=dict(book['Session'].iter_rows(values_only=True))
    assert list(fields)==['Field','App','Session ID','Session started','Exported at','Dataset']
    assert (fields['App'],fields['Session ID'],fields['Dataset'])==('MLPractice',session,'demand.csv')
    assert re.search(r'US Eastern Time \(E[SD]T\)$',fields['Session started'])
    other=AppTest.from_file(str(APP),default_timeout=120).run()
    assert other.session_state['session_id']!=session
    click(other,'Open selected project')
    assert other.session_state['session_id']!=session


def test_random_split_hides_lag_controls_and_custom_features_remain():
    from ml_lab.sample import sample_data
    at=uploaded_app(sample_data(100))
    click(at,'Create study')
    click(at,'Continue to preprocessing')
    assert not any(h.value=='Lagged features' for h in at.subheader)
    assert not any(s.label=='Temporal feature' for s in at.selectbox)
    assert any(h.value=='Custom features' for h in at.subheader)
    click(at,'Apply pipeline')
    assert all('lag' not in rule for rule in at.session_state['config']['feature_rules'].values())


def test_older_random_split_with_lags_keeps_applied_pipeline_until_confirmed():
    import pandas as pd
    from ml_lab.engine import default_config,split_study
    from ml_lab.repository import create_project,save_snapshot
    frame=pd.DataFrame({'period':range(100),'price':range(100),'sales':range(100)})
    study=split_study(frame,'sales','Regression')
    cfg=default_config(study)
    rules={key:dict(missing='Keep missing',steps=[]) for key in ('period','price')}
    rules['price']['lag']=dict(name='price_lag_1',time='period',match=[],periods=1,
                               kind='Numeric',steps=[],missing='Zero')
    cfg.update(graph=None,feature_rules=rules,formulas=[])
    project=create_project('Earlier project')
    save_snapshot(project['id'],dict(study=study,config=cfg,selected_data=frame,
                  completed_steps=['project','dataset','split','explore','pipeline']))
    at=AppTest.from_file(str(APP),default_timeout=120).run()
    click(at,'Open selected project')
    stage(at,2)
    assert not any(h.value=='Lagged features' for h in at.subheader)
    assert any('will remove the lags' in w.value for w in at.warning)
    assert at.session_state['config']==cfg
    assert not any('Recent activity' in m.value for m in at.sidebar.markdown)
    assert not any(c.value=='Latest 15 actions' for c in at.sidebar.caption)
    click(at,'Apply pipeline')
    assert 'lag' not in at.session_state['config']['feature_rules']['price']


def test_manual_save_indicator_changes_only_after_edits():
    from ml_lab.sample import sample_data
    from ml_lab.progress import STAGES
    from ml_lab.project_ui import sidebar_time
    assert sidebar_time('2026-07-01T02:03:04+00:00')=='2026-06-30 21:03:04 EST'
    at=uploaded_app(sample_data(80))
    def status():
        return next(m.value for m in at.sidebar.markdown if 'role="img"' in m.value)
    click(at,'Save workflow now')
    assert '✓' in status()
    assert not at.sidebar.success
    assert not any('Your data · Your prediction problem' in c.value for c in at.sidebar.caption)
    stamp=next(c.value for c in at.sidebar.caption if c.value.startswith('Last saved'))
    assert stamp.endswith(' EST') and 'T' not in stamp[:-3]
    at.sidebar.radio[0].set_value(STAGES[0]).run()
    assert '✓' in status()
    at.sidebar.radio[0].set_value(STAGES[1]).run()
    assert '✓' in status()
    at.slider(key='split_test').set_value(25).run()
    assert '↻' in status()
    stage(at,0)
    assert '↻' in status()
    click(at,'Save workflow now')
    assert '✓' in status()
    at.sidebar.radio[0].set_value(STAGES[1]).run()
    click(at,'Create study')
    assert '↻' in status()
    click(at,'Save workflow now')
    assert '✓' in status()


def test_sequential_order_controls_persist_and_apply():
    import numpy as np
    import pandas as pd
    from ml_lab.progress import STAGES
    frame = pd.DataFrame({'sku':np.arange(80)%5, 'period':np.arange(80)%8, 'y':np.arange(80)})
    at = uploaded_app(frame)
    assert not any(w.label=='Sort columns' for w in at.multiselect)
    at.radio(key='split_strategy').set_value('Sequential').run()
    controls=[w.key for w in at.main if w.type in ('radio','multiselect')]
    assert controls.index('split_strategy') < controls.index('split_sort_columns') < controls.index('split_evaluation')
    assert 'y' not in at.multiselect(key='split_sort_columns').options
    at.multiselect(key='split_sort_columns').set_value(['sku','period']).run()
    healthy(at)
    assert at.radio(key='split_direction_1').value == 'Increasing'
    at.radio(key='split_direction_0').set_value('Decreasing').run()
    at.button(key='priority_up_1').click().run()
    healthy(at)
    assert at.multiselect(key='split_sort_columns').value == ['period','sku']
    assert at.radio(key='split_direction_0').value == 'Decreasing'
    click(at,'Create study')
    study=at.session_state['study']
    expected=frame.sort_values(['period','sku'],ascending=[True,False]).index
    np.testing.assert_array_equal(np.concatenate([study[k] for k in ('train','val','test')]),expected)
    resumed=AppTest.from_file(str(APP),default_timeout=120).run()
    click(resumed,'Open selected project')
    resumed.sidebar.radio[0].set_value(STAGES[1]).run()
    assert resumed.multiselect(key='split_sort_columns').value == ['period','sku']
    assert resumed.radio(key='split_direction_0').value == 'Decreasing'
    resumed.selectbox(key='split_target').set_value('sku').run()
    healthy(resumed)
    assert resumed.multiselect(key='split_sort_columns').value == ['period']


def test_split_keeps_duplicate_rows():
    import pandas as pd
    from ml_lab.sample import sample_data
    frame = sample_data(80)
    at = uploaded_app(pd.concat([frame, frame.iloc[[0]]], ignore_index=True))
    assert not any('duplicate' in c.label.lower() for c in at.checkbox)
    click(at, 'Create study')
    study = at.session_state['study']
    assert len(study['data']) == 81
    assert study['data'].duplicated().sum() == 1
    assert study['duplicates_removed'] == 0
