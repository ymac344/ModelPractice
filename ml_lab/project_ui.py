"""MLPractice project storage and the browser for projects saved on this computer."""
from datetime import datetime, timedelta, timezone
import re
from ml_lab.portable import STATE_KEYS
import streamlit as st
from ml_lab import repository as repo
from ml_lab.session import KEYS
from ml_lab.progress import available_stages, restore_progress



EST = timezone(timedelta(hours=-5), 'EST')


def sidebar_time(timestamp):
    instant = datetime.fromisoformat(timestamp)
    if instant.tzinfo is None:
        instant = instant.replace(tzinfo=timezone.utc)
    return instant.astimezone(EST).strftime('%Y-%m-%d %H:%M:%S %Z')


def save_indicator(state):
    if state.get('_resave_needed') or state.get('project_save_error'):
        label, symbol, color = 'Save again to include changes', '↻', '#FFD82B'
    elif state.get('project_last_save'):
        label, symbol, color = 'Workflow saved', '✓', '#FFFFFF'
    else:
        return
    st.markdown(
        f'<span role="img" aria-label="{label}" title="{label}" '
        f'style="color:{color};font-size:1.5rem;font-weight:700;cursor:help">{symbol}</span>',
        unsafe_allow_html=True,
    )


def save_project(reason='Saved manually'):
    S=st.session_state
    if not S.get('project'):return False
    try:
        state={key:S[key] for key in STATE_KEYS if key in S}
        snapshot=repo.save_snapshot(S.project['id'],state,reason)
        S.pop('_draft_dirty',None)
        if reason in ('Manual workflow snapshot','Saved manually'):
            S['_resave_needed']=False
        elif not reason.startswith('Moved to '):
            S['_resave_needed']=True
        S.project={**S.project,'latest_snapshot':snapshot['id'],'updated_utc':snapshot['created_utc']}
        S.project_last_save=snapshot['created_utc'];S.project_save_error=None
        return True
    except Exception as error:
        S.project_save_error=str(error)
        st.error('Project could not be saved to disk: '+str(error))
        return False


def activate_project(meta,state=None):
    repo.write_activity_log(meta['id'])
    S=st.session_state
    for key in list(S):
        if key not in (repo.SESSION_DIRECTORY,*KEYS) and not key.startswith('_test_'):del S[key]
    S.project=meta
    if meta.get("latest_snapshot"):S.project_last_save=meta["updated_utc"]
    for key,value in (state or {}).items():S[key]=value
    S.get('draft_controls',{}).pop('project',None)
    restore_progress(S)
    S['_next_stage']=available_stages(S)[-1]
    st.rerun()


def project_name(source):
    """Name a project after its dataset."""
    return re.sub(r'\.(csv|xlsx)$','',source.strip(),flags=re.IGNORECASE)[:120].strip() or 'Project'


def ensure_project(source):
    """Create the project with its first dataset. Rename it with the next one unless it has its own name."""
    S=st.session_state
    name=project_name(source)
    if not S.get('project'):
        S.project=repo.create_project(name)
    elif S.project['name']!=name and S.project['name']==project_name(S.get('selected_source') or ''):
        S.project=repo.update_details(S.project['id'],name,S.project['description'])


def saved_projects():
    if repo.list_projects():
        with st.expander('Saved local projects'):
            existing_project_panel()


def existing_project_panel():
    S=st.session_state
    projects=repo.list_projects()
    st.subheader('Choose a saved project')
    if not projects:st.info('No saved MLPractice projects yet.')
    else:
        by_id={p['id']:p for p in projects}
        selected=st.selectbox('Saved project',list(by_id),format_func=lambda key:by_id[key]['name']+' · '+by_id[key]['updated_utc'][:19]+' · '+key[:8],key='project_selected',help='Choose a project to inspect its saved versions or reopen it.')
        meta=by_id[selected]
        if meta['description']:st.write(meta['description'])
        with st.expander('Project storage details'):
            st.caption('Project folder: '+str(repo.repository_root()/selected))
        snapshots=repo.list_snapshots(selected)
        snapshot_id=None
        if snapshots:
            by_snapshot={snap['id']:snap for snap in snapshots}
            snapshot_id=st.selectbox('Saved workflow',list(by_snapshot),format_func=lambda key:by_snapshot[key]['created_utc'][:26]+' · '+by_snapshot[key]['reason']+' · '+key[-8:],key='project_snapshot',help='Choose a snapshot to restore its dataset, settings and results.')
            with st.expander('Objects in this workflow'):
                st.dataframe(by_snapshot[snapshot_id]['inventory'],hide_index=True,width='stretch')
        a,b=st.columns(2)
        if a.button('Open selected project',type='primary'):
            try:
                if S.get('project') and S.project['id']!=selected and not save_project('Before switching projects'):return
                meta,state=repo.load_snapshot(selected,snapshot_id)
                activate_project(meta,state)
            except Exception as error:st.error('Could not open project: '+str(error))
        if b.button('Delete selected project',help='Permanently deletes this project and all its saved data, workflows, models, and activity log.'):
            try:
                repo.delete_project(selected)
                if S.get('project') and S.project['id']==selected:
                    for key in list(S):
                        if key not in (repo.SESSION_DIRECTORY,*KEYS) and not key.startswith('_test_'):del S[key]
                st.rerun()
            except (ValueError,OSError) as error:st.error(str(error))
        st.caption('Deletion is permanent and removes all datasets, workflows, models, and the activity log for this project.')
