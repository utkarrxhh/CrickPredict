"""Verify the hosted entry point using a locally provisioned, trusted bundle."""

import argparse
from pathlib import Path
import resource
import sys
from time import perf_counter

from streamlit.testing.v1 import AppTest

from deploy.bundle_v3 import ROOT
from deploy.runtime_v3 import ensure_runtime


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--archive", type=Path, required=True)
    args = parser.parse_args()
    started = perf_counter()
    runtime = ensure_runtime(archive=args.archive)
    installed = perf_counter()
    import pyarrow as pa
    import pyarrow.parquet as pq
    assert pa.Codec.is_available("zstd")
    assert pq.ParquetFile(runtime / "data/processed/deliveries.parquet").metadata.num_rows == 260920
    app = AppTest.from_file(str(ROOT / "deploy/streamlit_app.py"), default_timeout=20).run()
    if app.exception:
        raise RuntimeError("Deployment entry point did not initialize")

    first_render = perf_counter()

    def click(label):
        next(button for button in app.button if button.label == label).click().run()
        if app.exception:
            raise RuntimeError(f"Dashboard failed after {label}")

    click("Load MI–RCB example")
    click("Load suggested squads")
    click("Generate optimized Fantasy XI")
    result = app.session_state["selected_lineup"]
    if len(app.session_state["predictions"]) != 22 or result["status"] != "optimal":
        raise RuntimeError("Pilot did not produce the expected predictions and a feasible XI")
    score = result["lineups"][0]["projected_points"]
    if abs(score - 693.7225284576416) > 0.01:
        raise RuntimeError("Pilot objective differs from the verified fixture")
    for view in ("Player Predictions", "Fantasy Team Builder", "Alternative Lineups",
                 "Player Explorer", "Model Analytics"):
        app.radio(key="active_page").set_value(view).run()
        if app.exception:
            raise RuntimeError(f"Hosted runtime failed to render {view}")
    if not any(metric.label == "Eligible observations" and metric.value == "3542" for metric in app.metric):
        raise RuntimeError("The frozen aggregate report did not render")
    second = AppTest.from_file(str(ROOT / "deploy/streamlit_app.py"), default_timeout=20).run()
    if second.exception or "selected_lineup" in second.session_state or "hosted_squad_reference" in second.session_state:
        raise RuntimeError("Separate session inherited another session's state")
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    mib = rss / (1024**2 if sys.platform == "darwin" else 1024)
    print(f"Runtime smoke passed: 22 predictions, optimal XI, objective {score:.12f}, "
          f"3542 eligible observations, PyArrow/Zstd and separate session state.")
    print(f"Provisioning {installed - started:.2f}s; app first render {first_render - started:.2f}s; "
          f"smoke elapsed {perf_counter() - started:.2f}s; process peak RSS {mib:.1f} MiB.")


if __name__ == "__main__":
    main()
