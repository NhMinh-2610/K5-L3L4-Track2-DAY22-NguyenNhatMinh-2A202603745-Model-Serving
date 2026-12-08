"""The server context must reap its child on Windows as well as POSIX."""
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from servekit import server


@pytest.mark.parametrize("body_fails", [False, True])
def test_server_context_reaps_child_and_preserves_body_error(monkeypatch, tmp_path, body_fails):
    # Replace only the model executable with a real, cheap child process.
    # Health is independent of inference; termination and waiting stay real.
    original_popen = subprocess.Popen
    children = []

    def launch(*args, **kwargs):
        child = original_popen([sys.executable, "-c", "import time; time.sleep(60)"],
                               stdout=kwargs["stdout"], stderr=kwargs["stderr"])
        children.append(child)
        return child

    monkeypatch.setattr(server, "find", lambda _: sys.executable)
    monkeypatch.setattr(server.subprocess, "Popen", launch)
    monkeypatch.setattr(server, "healthy", lambda _: bool(children))
    log = tmp_path / "server.log"

    def use_context():
        with server.llama_server("dummy.gguf", log=log) as (url, _):
            assert url == "http://127.0.0.1:8792"
            assert children[0].poll() is None
            if body_fails:
                raise LookupError("measurement failed")

    try:
        if body_fails:
            with pytest.raises(LookupError, match="measurement failed"):
                use_context()
        else:
            use_context()
        assert children[0].poll() is not None
        # Renaming fails on Windows if the context leaked its log handle.
        log.rename(tmp_path / "closed.log")
    finally:
        for child in children:
            if child.poll() is None:
                child.terminate()
                child.wait(timeout=5)
