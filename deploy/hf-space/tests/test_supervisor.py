import pathlib
import sys
import time

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import app as launcher


def spec(name, code):
    return (name, [sys.executable, "-c", code], ".", {})


def test_stops_everything_when_one_child_exits():
    sup = launcher.Supervisor([spec("long", "import time; time.sleep(60)"), spec("short", "raise SystemExit(3)")])
    start = time.time()
    assert sup.run(poll_seconds=0.05) == 3
    assert time.time() - start < 15
    assert all(p.poll() is not None for p in sup.procs.values())  # the long one was terminated


def test_clean_exit_still_reported_as_failure():
    assert launcher.Supervisor([spec("x", "pass")]).run(poll_seconds=0.05) == 1


def test_build_supervisor_wires_localhost_urls_and_tmp_state():
    sup = launcher.build_supervisor({"PORT": "9999"})
    names = [n for n, *_ in sup.specs]
    assert names == ["ingestion", "search", "generation", "gateway"]
    env = sup.specs[0][3]
    assert env["SEARCH_SERVICE_URL"] == "http://127.0.0.1:8002" and env["INDEX_DATA_DIR"].startswith("/tmp")
    gateway_argv = sup.specs[3][1]
    assert gateway_argv[-3:] == ["--host", "0.0.0.0", "--port"] or "9999" in gateway_argv
    assert "0.0.0.0" in gateway_argv and "9999" in gateway_argv
