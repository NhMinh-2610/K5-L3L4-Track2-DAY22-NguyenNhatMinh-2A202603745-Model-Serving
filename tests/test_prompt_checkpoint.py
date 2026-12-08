"""Interrupted prompt experiments must keep real client samples and resume safely."""
from contextlib import contextmanager
import importlib.util
import json
from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from servekit.client import Result

STEPS = ROOT / "steps"
sys.path.insert(0, str(STEPS))
spec = importlib.util.spec_from_file_location("prompt_step", STEPS / "2_prompt_order.py")
step = importlib.util.module_from_spec(spec)
spec.loader.exec_module(step)


@pytest.fixture(autouse=True)
def stable_engine(monkeypatch):
    monkeypatch.setattr(step, "version", lambda: "test-engine build 1 CPU")


@contextmanager
def fake_server(model, port, ctx, parallel, extra, **kwargs):
    yield "http://fake", ["llama-server", "-m", model, "-c", str(ctx)] + extra


def result(ttft):
    return Result(ok=True, ttft=ttft, e2e=ttft + 0.1, n_out=8,
                  timings={"prompt_n": 42, "cache_n": 2990})


def test_failed_turn_keeps_client_samples_and_resume_does_not_duplicate(monkeypatch, tmp_path):
    monkeypatch.setattr(step, "ROOT", tmp_path)
    monkeypatch.setattr(step, "llama_server", fake_server)
    replies = iter([result(0.05), result(0.12), Result(ok=False, error="timeout after 300s")])
    monkeypatch.setattr(step, "complete_sync", lambda *a, **kw: next(replies))
    checkpoint = tmp_path / "partial.json"

    with pytest.raises(SystemExit, match="timeout"):
        step.run_variant("model.gguf", "A", 0, 3, 8792, 8,
                         checkpoint=checkpoint, resume=True, ctx=4096)
    saved = json.loads(checkpoint.read_text(encoding="utf-8"))
    assert [(r["turn"], r["ttft_s"], r["cache_n"]) for r in saved["turns"]] == [(0, 0.12, 2990)]
    assert saved["errors"][0]["turn"] == 1

    replies = iter([result(0.06), result(0.14), result(0.16)])
    monkeypatch.setattr(step, "complete_sync", lambda *a, **kw: next(replies))
    final = step.run_variant("model.gguf", "A", 0, 3, 8792, 8,
                             checkpoint=checkpoint, resume=True, ctx=4096)
    assert [(r["turn"], r["ttft_s"]) for r in final["turns"]] == [(0, 0.12), (1, 0.14), (2, 0.16)]
    assert final["ttft_median_s"] == 0.14
    assert final["cache_n_median"] == 2990
    assert final["argv"][final["argv"].index("-c") + 1] == "4096"


def test_resume_rejects_changed_context_instead_of_mixing_experiments(monkeypatch, tmp_path):
    monkeypatch.setattr(step, "ROOT", tmp_path)
    monkeypatch.setattr(step, "llama_server", fake_server)
    monkeypatch.setattr(step, "complete_sync", lambda *a, **kw: result(0.12))
    checkpoint = tmp_path / "partial.json"
    step.run_variant("model.gguf", "A", 0, 1, 8792, 8,
                     checkpoint=checkpoint, resume=True, ctx=4096)
    with pytest.raises(ValueError, match="configuration"):
        step.run_variant("model.gguf", "A", 0, 1, 8792, 8,
                         checkpoint=checkpoint, resume=True, ctx=8192)


@pytest.mark.parametrize("change", ["engine", "LLAMA_ARG_N_GPU_LAYERS", "LLAMA_ARG_THREADS_BATCH"])
def test_resume_rejects_changed_runtime_even_for_completed_checkpoint(monkeypatch, tmp_path, change):
    monkeypatch.setattr(step, "ROOT", tmp_path)
    monkeypatch.setattr(step, "llama_server", fake_server)
    monkeypatch.setattr(step, "complete_sync", lambda *a, **kw: result(0.12))
    checkpoint = tmp_path / "complete.json"
    step.run_variant("model.gguf", "A", 0, 1, 8792, 8, checkpoint=checkpoint, ctx=4096)
    if change == "engine":
        monkeypatch.setattr(step, "version", lambda: "test-engine build 2 GPU")
    else:
        monkeypatch.setenv(change, "changed-runtime")
    with pytest.raises(ValueError, match="configuration"):
        step.run_variant("model.gguf", "A", 0, 1, 8792, 8,
                         checkpoint=checkpoint, resume=True, ctx=4096)


def test_cli_fresh_run_remeasures_but_resume_preserves_measurement_time(monkeypatch, tmp_path):
    monkeypatch.setattr(step, "ROOT", tmp_path)
    monkeypatch.setattr(step, "llama_server", fake_server)
    monkeypatch.setattr(step, "find_model", lambda *a: "model.gguf")
    monkeypatch.setattr(step.svgplot, "lines", lambda *a, **kw: None)
    now = ["2026-12-08T18:00:00+0700"]
    monkeypatch.setattr(step.time, "strftime", lambda *a: now[0])
    monkeypatch.setattr(step, "stamp", lambda engine, **kw: {"created": now[0], "engine": engine, **kw})
    saved, calls = [], []
    monkeypatch.setattr(step, "save", lambda name, data: saved.append(data))

    def complete(*a, **kw):
        calls.append(1)
        return result(0.1 * len(calls))

    monkeypatch.setattr(step, "complete_sync", complete)
    args = ["2_prompt_order.py", "--turns", "1", "--variants", "A:0", "--ctx", "4096"]
    monkeypatch.setattr(sys, "argv", args)
    step.main()
    assert len(calls) == 2  # warm-up + one measured turn
    original = saved[-1]
    now[0] = "2026-12-08T19:00:00+0700"
    monkeypatch.setattr(sys, "argv", args + ["--resume"])
    step.main()
    assert len(calls) == 2
    assert saved[-1]["created"] == original["created"]
    assert saved[-1]["engine"] == original["engine"]
    monkeypatch.setattr(sys, "argv", args)
    step.main()
    assert len(calls) == 4
    assert saved[-1]["created"] == now[0]
    assert saved[-1]["runs"][0]["ttft_median_s"] != original["runs"][0]["ttft_median_s"]


@pytest.mark.parametrize("ctx_args, expected_ctx", [([], 8192), (["--ctx", "4096"], 4096)])
def test_cli_trim_demo_and_variants_use_selected_context(monkeypatch, tmp_path, ctx_args, expected_ctx):
    monkeypatch.setattr(step, "ROOT", tmp_path)
    monkeypatch.setattr(step, "find_model", lambda *a: "model.gguf")
    monkeypatch.setattr(step, "complete_sync", lambda *a, **kw: result(0.12))
    monkeypatch.setattr(step.svgplot, "lines", lambda *a, **kw: None)
    servers, saved = [], []

    @contextmanager
    def recording_server(model, port, ctx, parallel, extra, **kwargs):
        servers.append((ctx, int(extra[extra.index("--cache-reuse") + 1])))
        with fake_server(model, port, ctx, parallel, extra, **kwargs) as server:
            yield server

    monkeypatch.setattr(step, "llama_server", recording_server)
    monkeypatch.setattr(step, "save", lambda name, data: saved.append(data))
    monkeypatch.setattr(sys, "argv", ["2_prompt_order.py", "--trim-demo", "--turns", "1",
                                     "--variants", "A:0", *ctx_args])
    step.main()
    assert servers == [(expected_ctx, 0), (expected_ctx, 256), (expected_ctx, 0)]
    assert len(saved[0]["trim_demo"]) == 4  # old + trimmed prompt for both reuse settings
