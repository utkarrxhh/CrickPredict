"""Verify the hosted entry point using a locally provisioned, trusted bundle."""

from time import perf_counter

from streamlit.testing.v1 import AppTest

from deploy.bundle_v3 import ROOT, ready


def main():
    if not ready():
        raise RuntimeError("Install the trusted runtime bundle before running the smoke check")
    started = perf_counter()
    app = AppTest.from_file(str(ROOT / "deploy/streamlit_app.py"), default_timeout=20).run()
    if app.exception:
        raise RuntimeError("Deployment entry point did not initialize")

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
    app.radio(key="active_page").set_value("Model Analytics").run()
    if app.exception or not any(metric.label == "Eligible observations" and metric.value == "3542" for metric in app.metric):
        raise RuntimeError("The frozen aggregate report did not render")
    print(f"Runtime smoke passed. Pilot objective {score:.2f}, elapsed {perf_counter() - started:.2f}s.")


if __name__ == "__main__":
    main()
