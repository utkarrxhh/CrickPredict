"""Deployable V3 entry point with verified bootstrap and per-session uploads."""

import os
from pathlib import Path
import sys
from zipfile import BadZipFile

import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
for directory in (ROOT, ROOT / "src"):
    sys.path.insert(0, str(directory))

from deploy.bundle_v3 import install_from_https, ready


@st.cache_resource(show_spinner=False)
def bootstrap():
    if not ready(ROOT):
        url = os.environ.get("CRICKPREDICT_BUNDLE_URL")
        sha = os.environ.get("CRICKPREDICT_BUNDLE_SHA256")
        if not url or not sha:
            return False
        install_from_https(url, sha, ROOT)
    return ready(ROOT)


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
        uploaded = st.file_uploader("Source-attributed squad CSV", type="csv", key="hosted_squad_upload")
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
    except (OSError, ValueError, KeyError, TypeError, BadZipFile):
        # Bootstrap errors may contain signed URLs. Show only generic diagnostics.
        st.error("Runtime bundle setup failed. Check the approved source, checksum and workspace files.")
        return
    if not available:
        st.info("CrickPredict requires its runtime bundle. Follow the artifact setup in README_V3.md.")
        return

    from app import crickpredict_dashboard_v3 as dashboard

    # The hosted entry point has its own squad-provider boundary. The local
    # dashboard keeps the original persistent reference store.
    dashboard.reference_source = session_squad_reference
    dashboard.main()


if __name__ == "__main__":
    main()
