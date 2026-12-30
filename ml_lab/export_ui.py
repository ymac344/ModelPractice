"""One Excel file with the session's results."""

from datetime import datetime

import streamlit as st

from ml_lab import repository as repo
from ml_lab.archive import build_report
from ml_lab.portable import STATE_KEYS
from ml_lab.session import eastern, session_fields


def results_workbook(work, session_id, started, project, activity, plots):
    """Build on the download thread without accessing Streamlit session state."""
    session = session_fields(session_id, started, work.get("selected_source", ""))
    activity = [{**row, "time": eastern(datetime.fromisoformat(row["time"]))} for row in activity]
    return build_report(project, work, activity, plots, session)


def export_controls():
    state = st.session_state
    if not state.get("project") or not state.get("runs"):
        return
    work = {k: state[k] for k in STATE_KEYS if k in state}
    details = (state.session_id, state.session_started, state.project.copy(),
               repo.activity_entries(state.project["id"]), state.get("report_plots", {}).copy())
    st.download_button(
        "Export results",
        data=lambda: results_workbook(work, *details),
        file_name=f"mlpractice-results-{state.session_id}.xlsx",
        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        key="sidebar_export",
        width="stretch",
        type="secondary",
        help="Download one Excel file with your settings, experiment scores, final test, plots and activity. "
             "It includes your session ID and start time. It can't be loaded back into the app.",
    )
    st.caption("Session ID: " + state.session_id)
