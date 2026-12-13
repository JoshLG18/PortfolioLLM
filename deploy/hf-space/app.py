"""Entry point for a Hugging Face *Gradio-SDK* Space (the free tier).

The Space only needs *something* serving on port 7860, so this file is a small process
supervisor: it starts the three internal services on localhost plus the authenticated gateway
on 7860, and exits (so the Space restarts) if any of them dies.
"""

import os
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.abspath(__file__))


class Supervisor:
    """Runs a set of child processes; stops them all as soon as any one exits."""

    def __init__(self, specs: list[tuple[str, list[str], str, dict]]):
        self.specs = specs  # (name, argv, cwd, env)
        self.procs: dict[str, subprocess.Popen] = {}

    def start(self) -> None:
        for name, argv, cwd, env in self.specs:
            print(f"[supervisor] starting {name}", flush=True)
            self.procs[name] = subprocess.Popen(argv, cwd=cwd, env=env)

    def stop(self) -> None:
        for proc in self.procs.values():
            if proc.poll() is None:
                proc.terminate()
        deadline = time.time() + 10
        for proc in self.procs.values():
            try:
                proc.wait(timeout=max(0.1, deadline - time.time()))
            except subprocess.TimeoutExpired:
                proc.kill()

    def run(self, poll_seconds: float = 1.0) -> int:
        self.start()
        try:
            while True:
                for name, proc in self.procs.items():
                    code = proc.poll()
                    if code is not None:
                        print(f"[supervisor] {name} exited with {code}; stopping everything", flush=True)
                        return code or 1
                time.sleep(poll_seconds)
        except KeyboardInterrupt:
            return 0
        finally:
            self.stop()


def uvicorn_argv(host: str, port: int) -> list[str]:
    return [sys.executable, "-m", "uvicorn", "app.main:app", "--host", host, "--port", str(port)]


def build_supervisor(environ: dict[str, str] | None = None) -> Supervisor:
    base = dict(os.environ if environ is None else environ)

    # A free Space has no persistent disk: keep state in /tmp (the index rebuilds on restart).
    base.setdefault("INDEX_DATA_DIR", "/tmp/portfolio/index")
    base.setdefault("GITHUB_CACHE_DIR", "/tmp/portfolio/cache")
    base.setdefault("QUOTA_FILE", "/tmp/portfolio/quota/quota.json")
    base["INGESTION_SERVICE_URL"] = "http://127.0.0.1:8001"
    base["SEARCH_SERVICE_URL"] = "http://127.0.0.1:8002"
    base["GENERATION_SERVICE_URL"] = "http://127.0.0.1:8003"

    def service(name: str, host: str, port: int):
        return (name, uvicorn_argv(host, port), os.path.join(ROOT, "services", name), base)

    return Supervisor([
        service("ingestion", "127.0.0.1", 8001),
        service("search", "127.0.0.1", 8002),
        service("generation", "127.0.0.1", 8003),
        service("gateway", "0.0.0.0", int(base.get("PORT", "7860"))),
    ])


if __name__ == "__main__":
    sys.exit(build_supervisor().run())
