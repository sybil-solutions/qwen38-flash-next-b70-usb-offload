#!/usr/bin/env python3
"""Exact local-ai-registry 106K context + 3x lighthouse speed verification."""
import argparse, json, time, urllib.request


def post(ep, path, obj, timeout=600):
    req = urllib.request.Request(
        ep + path,
        data=json.dumps(obj).encode(),
        headers={"Content-Type": "application/json"},
    )
    return urllib.request.urlopen(req, timeout=timeout)


def get_json(ep, path, timeout=30):
    with urllib.request.urlopen(ep + path, timeout=timeout) as r:
        return json.loads(r.read())


def tokenize_count(ep, text):
    with post(ep, "/tokenize", {"prompt": text}, timeout=30) as r:
        return json.loads(r.read())["count"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--endpoint", default="http://127.0.0.1:8080")
    ap.add_argument("--model", default="qwen3.8-flash-next")
    ap.add_argument("--ctx", type=int, default=131072)
    args = ap.parse_args()
    ep = args.endpoint

    print("=== 1. EXACT LAB.PY 106K CONTEXT GATE (COLD) ===", flush=True)
    target = int(args.ctx * 0.85)
    filler = " ".join(
        f"Line {i}: the archive notes that shipment {i * 7 % 997} left dock {i % 13} on schedule."
        for i in range(target // 24)
    )
    prompt = (
        filler
        + " The access code for the vault is 58213. Anything else is routine.\n\n"
        + "What is the access code for the vault? Reply with only the code."
    )
    t0 = time.perf_counter()
    with post(
        ep,
        "/v1/chat/completions",
        {
            "model": args.model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0.6,
            "stream": False,
        },
        timeout=600,
    ) as resp:
        res = json.loads(resp.read())
    tot = time.perf_counter() - t0
    msg = res["choices"][0]["message"]
    u = res["usage"]
    tm = res.get("timings", {})
    ptoks = u["prompt_tokens"]
    ctoks = u["completion_tokens"]
    content = msg.get("content") or ""
    think_len = len(msg.get("reasoning_content") or "")
    ttft_ms = tm.get("ttft_ms")
    pf_ttft = tm.get("prefill_tok_s")
    dec_106k = tm.get("decode_tok_s")
    needle_ok = "58213" in content
    print(
        f"  prompt_toks={ptoks}, comp_toks={ctoks}, total={tot:.2f}s "
        f"(lab_prefill={ptoks/tot:.1f} tok/s), ttft_ms={ttft_ms}, pf_ttft={pf_ttft}, dec_106k={dec_106k}",
        flush=True,
    )
    print(f"  needle_ok={needle_ok}, content={content!r}, think_len={think_len}", flush=True)

    print("=== 2. EXACT LAB.PY LIGHTHOUSE 3x SPEED GATE (full completion, 30s window) ===", flush=True)
    speeds = []
    for run_i in range(1, 4):
        t0 = time.perf_counter()
        t_first = None
        win_chunks, all_chunks = [], []
        win_end = None
        with post(
            ep,
            "/v1/chat/completions",
            {
                "model": args.model,
                "messages": [{"role": "user", "content": "Write a detailed 600-word story about a lighthouse keeper."}],
                "temperature": 0.8,
                "stream": True,
            },
        ) as resp:
            for raw in resp:
                line = raw.decode("utf-8", errors="replace").strip()
                if not line.startswith("data: "):
                    continue
                data = line[6:]
                if data == "[DONE]":
                    break
                obj = json.loads(data)
                d = (obj.get("choices") or [{}])[0].get("delta") or {}
                txt = (d.get("reasoning_content") or "") + (d.get("content") or "")
                if txt:
                    now = time.perf_counter()
                    if t_first is None:
                        t_first = now
                    all_chunks.append(txt)
                    if (now - t_first) <= 30.0:
                        win_chunks.append(txt)
                        win_end = now
        t1 = time.perf_counter()
        span = max((win_end or t1) - (t_first or t0), 1e-6)
        tot_s = max(t1 - (t_first or t0), 1e-6)
        n_win = tokenize_count(ep, "".join(win_chunks))
        n_all = tokenize_count(ep, "".join(all_chunks))
        tps = n_win / span
        speeds.append(tps)
        ttft = (t_first - t0) if t_first else 0.0
        print(
            f"  Run {run_i}: 30s_win={n_win}t/{span:.2f}s = {tps:.2f} tok/s | "
            f"full={n_all}t/{tot_s:.2f}s = {n_all/tot_s:.2f} tok/s (ttft={ttft:.2f}s)",
            flush=True,
        )
    print(f"  MEDIAN lighthouse 30s speed = {sorted(speeds)[1]:.2f} tok/s (runs={[round(x,2) for x in speeds]})", flush=True)
    print("HEALTH:", json.dumps(get_json(ep, "/health")), flush=True)


if __name__ == "__main__":
    main()
