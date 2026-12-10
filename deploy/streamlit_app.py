"""Deployable V3 entry point with verified bootstrap and per-session uploads."""

import os
from pathlib import Path
import sys
from subprocess import SubprocessError
from zipfile import BadZipFile

import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
for directory in (ROOT, ROOT / "src"):
    sys.path.insert(0, str(directory))

from app.runtime_paths import runtime_root
from deploy.runtime_v3 import ensure_runtime


def bootstrap():
    key = "CRICKPREDICT_BUNDLE_URL"
    url = os.environ.get(key)
    if not url:
        try:
            url = st.secrets[key]
        except (FileNotFoundError, KeyError):
            url = None
    return ensure_runtime(url or None)


def session_squad_reference():
    """Keep user-provided references private to the current hosted session."""
    from app.dashboard_data_v1 import export_csv
    from crickpredict.fantasy.squads_v1 import REFERENCE_FIELDS, read_snapshot_csv
    import pandas as pd

    with st.expander("Import a verified squad reference for this session"):
        st.caption("This hosted profile keeps imports in the current session.")
        st.download_button("Download squad reference template",
                           export_csv(pd.DataFrame(columns=REFERENCE_FIELDS)),
                           "crickpredict_squad_reference_template.csv", "text/csv")
        uploaded = st.file_uploader("Source-attributed squad CSV", type="csv", key="hosted_squad_upload",
                                    max_upload_size=2)
        attested = st.checkbox("I checked the squad entries against their listed sources")
        if st.button("Use squad reference", disabled=uploaded is None):
            try:
                st.session_state["hosted_squad_reference"] = read_snapshot_csv(
                    uploaded.getvalue(), attested=attested,
                )
            except ValueError as error:
                st.error(str(error))
        reference = st.session_state.get("hosted_squad_reference")
        if reference is not None:
            st.caption(f"User-verified sources · Imported locally {reference.retrieved_at}")
            if st.button("Clear session squad reference"):
                del st.session_state["hosted_squad_reference"]
                st.rerun()
        return reference


def main():
    try:
        available = bootstrap()
    except (OSError, ValueError, KeyError, TypeError, BadZipFile, SubprocessError):
        # Bootstrap errors may contain signed URLs. Show only generic diagnostics.
        st.error("Runtime bundle setup failed. Check the approved source, checksum and workspace files.")
        return
    if not available:
        st.info("CrickPredict requires its runtime bundle. Follow the artifact setup in README_V3.md.")
        return

    from app import crickpredict_dashboard_v3 as dashboard

    token = runtime_root.set(available)
    try:
        dashboard.main(squad_provider=session_squad_reference, hosted=True)
    finally:
        runtime_root.reset(token)


if __name__ == "__main__":
    main()
