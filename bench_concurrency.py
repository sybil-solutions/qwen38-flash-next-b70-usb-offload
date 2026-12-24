"""Live concurrency (C=1, 2, 4) + stochastic MTP (temp=0.0, 0.6, 0.8) benchmark against serve_b70.py."""
import argparse
import concurrent.futures
import json
import time
import urllib.request


PROMPTS = [
    "Write a detailed explanation of how TCP congestion control works, covering slow start, AIMD, and BBR.",
    "Write a detailed story about a lighthouse keeper on a stormy rocky island during winter.",
    "Explain how modern NVMe SSDs handle wear leveling, garbage collection, and write amplification in depth.",
    "Describe the architecture of a Mixture-of-Experts transformer and how sparse routing saves compute.",
]


def stream_one(endpoint: str, model: str, prompt: str, max_tokens: int, temperature: float):
    body = json.dumps({
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": temperature,
        "top_p": 0.95,
        "stream": True,
    }).encode()
    req = urllib.request.Request(
        f"{endpoint}/v1/chat/completions",
        data=body,
        headers={"Content-Type": "application/json"},
    )
    t0 = time.perf_counter()
    t_first = None
    chunks = []
    usage = {}
    with urllib.request.urlopen(req, timeout=600) as resp:
        for raw in resp:
            line = raw.decode("utf-8", errors="replace").strip()
            if not line.startswith("data: "):
                continue
            data = line[6:]
            if data == "[DONE]":
                break
            obj = json.loads(data)
            if obj.get("usage"):
                usage = obj["usage"]
            delta = (obj.get("choices") or [{}])[0].get("delta") or {}
            txt = (delta.get("reasoning_content") or "") + (delta.get("content") or "")
            if txt:
                if t_first is None:
                    t_first = time.perf_counter()
                chunks.append(txt)
    t1 = time.perf_counter()
    full_txt = "".join(chunks)
    # Exact token count via /tokenize
    treq = urllib.request.Request(
        f"{endpoint}/tokenize",
        data=json.dumps({"prompt": full_txt}).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(treq, timeout=30) as tresp:
        ntoks = json.loads(tresp.read())["count"]
    comp_toks = usage.get("completion_tokens") or ntoks
    ttft = (t_first - t0) if t_first else (t1 - t0)
    gen_s = max(t1 - (t_first or t0), 1e-6)
    return {
        "toks": comp_toks,
        "counted_toks": ntoks,
        "ttft_s": ttft,
        "total_s": t1 - t0,
        "gen_s": gen_s,
        "tps": comp_toks / gen_s,
        "preview": full_txt[:80].replace("\n", " "),
    }


def run_concurrency(endpoint: str, model: str, C: int, max_tokens: int, temperature: float):
    t0 = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=C) as ex:
        futs = [
            ex.submit(stream_one, endpoint, model, PROMPTS[i % len(PROMPTS)], max_tokens, temperature)
            for i in range(C)
        ]
        results = [f.result() for f in futs]
    wall = time.perf_counter() - t0
    tot_toks = sum(r["toks"] for r in results)
    avg_ttft = sum(r["ttft_s"] for r in results) / C
    avg_user_tps = sum(r["tps"] for r in results) / C
    agg_tps = tot_toks / max(wall, 1e-6)
    # Decode-only aggregate (exclude max TTFT so pure steady-state throughput is clear too)
    max_ttft = max(r["ttft_s"] for r in results)
    dec_wall = max(wall - max_ttft, 1e-6)
    agg_dec_tps = tot_toks / dec_wall
    row = {
        "C": C,
        "temperature": temperature,
        "max_tokens": max_tokens,
        "total_toks": tot_toks,
        "wall_s": round(wall, 2),
        "avg_ttft_s": round(avg_ttft, 2),
        "per_user_tok_s": round(avg_user_tps, 2),
        "agg_e2e_tok_s": round(agg_tps, 2),
        "agg_dec_tok_s": round(agg_dec_tps, 2),
    }
    print(f"[C={C} temp={temperature}] agg_e2e={row['agg_e2e_tok_s']:.2f} tok/s | agg_dec={row['agg_dec_tok_s']:.2f} tok/s | per_user={row['per_user_tok_s']:.2f} tok/s | ttft={row['avg_ttft_s']:.2f}s | toks={tot_toks} in {wall:.2f}s", flush=True)
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--endpoint", default="http://seros-mac-mini-1:8080")
    ap.add_argument("--model", default="qwen3.8-flash-next")
    ap.add_argument("--max-tokens", type=int, default=160)
    args = ap.parse_args()

    out = []
    # 1. Single-stream MTP across greedy + stochastic temp=0.6 and temp=0.8
    for temp in (0.0, 0.6, 0.8):
        out.append(run_concurrency(args.endpoint, args.model, 1, args.max_tokens, temp))
    # 2. Multi-slot continuous batching concurrency C=2 and C=4 at temp=0.8
    for C in (2, 4):
        out.append(run_concurrency(args.endpoint, args.model, C, args.max_tokens, 0.8))

    print("\nJSON_SUMMARY:", json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
