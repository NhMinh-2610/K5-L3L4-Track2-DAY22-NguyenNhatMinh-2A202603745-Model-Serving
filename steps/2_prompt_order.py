#!/usr/bin/env python3
"""Task 2 · Prompt order (25′): does putting the clock at the top cost the prefix cache?

Three runs of the same 20 agent turns (~3k-token system + 18 tools, a new question each turn), one slot:

  A    stable block first, time + question last          --cache-reuse 0
  B    time first, then the block                        --cache-reuse 0     (llama.cpp default)
  B'   time first, then the block                        --cache-reuse 256   (reuse chunks by KV shifting)

  python steps/2_prompt_order.py --model models/Qwen3-8B-Q4_K_M.gguf
  python steps/2_prompt_order.py --model ... --turns 20 --variants A:0 B:0 B:256

Optional --trim-demo: what --cache-reuse is actually for. The old prompt starts with a handover note; the new one is
the same prompt with that note removed (a trimmed history). Run with reuse 0 and 256 and compare.

Per turn we keep TTFT (client clock) and llama-server's own prompt_n / cache_n: how many prompt tokens
were computed vs taken from the cache. Do not predict the result in the report before you measure it.
Output: results/prompt_order.json, results/prompt_order.svg
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import statistics
import time

from _common import ROOT, find_model, save, stamp, table

from servekit import svgplot
from servekit.client import complete_sync
from servekit.prompts import NO_THINK, agent_block, load_jsonl, turn_prompt
from servekit.server import llama_server, version


def run_variant(model: str, layout: str, reuse: int, turns: int, port: int, n_predict: int,
                *, checkpoint: Path | None = None, resume: bool = False, ctx: int = 8192) -> dict:
    qs = load_jsonl("questions.jsonl")
    config = {"model": str(Path(model).resolve()), "layout": layout, "reuse": reuse, "turns": turns,
              "n_predict": n_predict, "ctx": ctx, "engine": version(),
              "runtime_env": {k: v for k, v in os.environ.items()
                              if k.startswith("LLAMA_ARG_") or k == "LLAMA_BIN_DIR"}}
    state = {"config": config, "created": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
             "turns": [], "errors": [], "segments": []}
    if checkpoint and resume and checkpoint.exists():
        state = json.loads(checkpoint.read_text(encoding="utf-8"))
        if state.get("config") != config:
            raise ValueError("checkpoint configuration differs; archive it before changing the experiment")
    rows = state["turns"]
    if [r.get("turn") for r in rows] != list(range(len(rows))) or len(rows) > turns or any(
            not r.get("ok") or r.get("ttft_s") is None for r in rows):
        raise ValueError("checkpoint contains invalid or non-contiguous client samples")

    def persist():
        if checkpoint:
            checkpoint.parent.mkdir(parents=True, exist_ok=True)
            tmp = checkpoint.with_suffix(checkpoint.suffix + ".tmp")
            tmp.write_text(json.dumps(state, ensure_ascii=False, indent=1), encoding="utf-8")
            tmp.replace(checkpoint)

    start = len(rows)
    if start < turns:
        suffix = f"-resume{len(state['segments'])}" if state["segments"] else ""
        log = ROOT / "results" / "logs" / f"prompt-{layout}-reuse{reuse}{suffix}.log"
        with llama_server(model, port, ctx, 1, ["--cache-reuse", str(reuse)], log=log) as (url, argv):
            state["argv"] = [Path(argv[0]).name] + argv[1:]
            state["segments"].append({"start_turn": start, "created": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                                      "log": log.relative_to(ROOT).as_posix()})
            persist()
            # Rebuild the previous prompt's cache after a restart; this warm-up is never a measured sample.
            for t in range(start - 1, turns):
                q = qs[(t + 1) % len(qs)]["text"]
                r = complete_sync(url, {"prompt": turn_prompt(layout, t + 1, q), "n_predict": n_predict,
                                        "temperature": 0, "cache_prompt": True, "id_slot": 0})
                if not r.ok:
                    state["errors"].append({"turn": t, "warmup": t < start, "error": r.error})
                    persist()
                    raise SystemExit(f"{layout}/reuse {reuse}, lượt {t}: {r.error}")
                if t >= start:
                    rows.append({"turn": t, **r.row()})
                    persist()
                    print(f"  {layout}/reuse {reuse}: {t + 1}/{turns}, TTFT {r.ttft:.3f}s, "
                          f"cache_n {r.timings.get('cache_n')}", flush=True)
                if t == start:
                    left = r.e2e * (turns - start - 1) / 60
                    if left > 12:
                        print(f"  ⚠ lượt này mất {r.e2e:.0f}s → còn ~{left:.0f} phút cho {layout}·reuse {reuse}. "
                              "Có thể tiếp tục bằng --resume nếu phải dừng.")
    ttft = [x["ttft_s"] for x in rows]
    return {"variant": f"{layout}·reuse {reuse}", "layout": layout, "cache_reuse": reuse, "argv": state["argv"],
            "created": state["created"], "engine": config["engine"],
            "turns": rows, "ttft_median_s": statistics.median(ttft), "ttft_mean_s": statistics.fmean(ttft),
            "prompt_n_median": statistics.median(x["prompt_n"] or 0 for x in rows),
            "cache_n_median": statistics.median(x["cache_n"] or 0 for x in rows),
            "segments": state["segments"], "errors": state["errors"]}


def trim_demo(model: str, port: int, *, ctx: int = 8192) -> list[dict]:
    blk = agent_block()
    wrap = lambda head: (f"<|im_start|>system\n{head}{blk}<|im_end|>\n<|im_start|>user\nĐơn LX12345678 đang ở đâu?<|im_end|>\n"  # noqa: E731
                         f"<|im_start|>assistant\n{NO_THINK}")
    old = wrap("Ghi chú ca trước: xe 29H-123.45 đã về kho HN1 lúc 07:58, đơn LX11112222 bàn giao cho ca sáng.\n\n")
    new = wrap("")
    out = []
    for reuse in (0, 256):
        log = ROOT / "results" / "logs" / f"trim-reuse{reuse}.log"
        with llama_server(model, port, ctx, 1, ["--cache-reuse", str(reuse)], log=log) as (url, _):
            for name, p in (("old: có ghi chú ở đầu", old), ("new: bỏ ghi chú", new)):
                r = complete_sync(url, {"prompt": p, "n_predict": 4, "temperature": 0, "cache_prompt": True, "id_slot": 0})
                out.append({"cache_reuse": reuse, "request": name, **r.row()})
    print(table([[x["cache_reuse"], x["request"], f"{x['ttft_s'] * 1000:.0f}", x["prompt_n"], x["cache_n"]] for x in out],
                ["reuse", "request", "TTFT ms", "prompt_n", "cache_n"]))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model")
    ap.add_argument("--turns", type=int, default=20)
    ap.add_argument("--variants", nargs="*", default=["A:0", "B:0", "B:256"], help="layout:cache-reuse")
    ap.add_argument("--n-predict", type=int, default=8, help="chỉ cần vài token: thí nghiệm đo chữ đầu")
    ap.add_argument("--port", type=int, default=8792)
    ap.add_argument("--ctx", type=int, default=8192, help="context mỗi slot, gồm --trim-demo; 4096 đủ cho prompt lab và tiết kiệm RAM")
    ap.add_argument("--resume", action="store_true", help="chỉ khôi phục lượt cũ cùng engine/cấu hình; bỏ cờ để đo mới")
    ap.add_argument("--trim-demo", action="store_true", help="thêm thí nghiệm nhỏ: bỏ một đoạn đầu thay vì đổi một token")
    a = ap.parse_args()
    model = find_model(a.model, "*Q4_K_M*.gguf")
    trim = trim_demo(model, a.port, ctx=a.ctx) if a.trim_demo else None

    runs = []
    for v in a.variants:
        layout, reuse = v.split(":")
        print(f"… {layout} với --cache-reuse {reuse}: {a.turns} lượt")
        cp = ROOT / "results" / "logs" / f"prompt-{layout}-reuse{reuse}.checkpoint.json"
        runs.append(run_variant(model, layout, int(reuse), a.turns, a.port, a.n_predict,
                                checkpoint=cp, resume=a.resume, ctx=a.ctx))
    print(table([[r["variant"], f"{r['ttft_median_s'] * 1000:.0f}", int(r["prompt_n_median"]), int(r["cache_n_median"])] for r in runs],
                ["biến thể", "TTFT trung vị (ms)", "prompt_n trung vị", "cache_n trung vị"]))
    svgplot.lines(
        ROOT / "results" / "prompt_order.svg",
        [{"name": r["variant"], "pts": [(x["turn"] + 1, x["ttft_s"] * 1000) for x in r["turns"]]} for r in runs],
        title="TTFT theo lượt: cùng token, khác thứ tự", xlabel="lượt", ylabel="TTFT (ms)")
    if len({r["engine"] for r in runs}) != 1:
        raise ValueError("variants were measured with different engine builds; do not combine them")
    save("prompt_order.json", stamp(f"llama.cpp {runs[0]['engine']}",
         created=min(r["created"] for r in runs), model=model.split("/")[-1],
         n_predict=a.n_predict, runs=runs, trim_demo=trim))


if __name__ == "__main__":
    main()
