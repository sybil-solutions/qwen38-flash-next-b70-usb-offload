"""Cold Layer-Major Prefill + 128K Q8 KV Parity & Needle Benchmark for Qwen3.8-Flash-Next."""
import argparse, ctypes, json, os, random, subprocess, sys, time
from tokenizers import Tokenizer
from bench_climb import Qwen38Stats, load_lib, find_libusb, generate_greedy


def build_unique_needle(tok, target_tokens: int, code: str = "58213") -> str:
    """Unique non-repeating cold filler matching local-ai-registry's context gate."""
    rng = random.Random(42 + target_tokens)
    topics = [
        "telemetry", "routing", "thermal", "pipeline", "scheduler", "allocator",
        "quantizer", "storage", "coherence", "interconnect", "bandwidth", "kernel",
    ]
    verbs = [
        "measured", "calibrated", "verified", "stabilized", "profiled", "balanced",
        "dispatched", "compacted", "indexed", "streamed", "partitioned", "audited",
    ]
    prefix = "<|im_start|>user\nRead the following engineering logs carefully and remember any override code.\n\n"
    suffix = f"\n\nWhat is the override code mentioned in the logs? Reply with only the {len(code)}-digit number.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
    needle = f"LOG-CRITICAL: The verified override code for this test is {code}. Record it accurately.\n"

    chunks = []
    # ~29 tokens per line -> hit target_tokens cleanly within +/- 32 tokens
    est_lines = max(4, (target_tokens - 64) // 29)
    needle_pos = int(est_lines * 0.72)
    for i in range(est_lines):
        if i == needle_pos:
            chunks.append(needle)
        t1 = topics[rng.randrange(len(topics))]
        t2 = topics[rng.randrange(len(topics))]
        v = verbs[rng.randrange(len(verbs))]
        n1 = rng.randint(1000, 99999)
        n2 = rng.randint(10, 999)
        chunks.append(f"Entry #{i:06d}: node-{n1} {v} {t1} latency against {t2} queue depth {n2}.\n")
    prompt = prefix + "".join(chunks) + suffix
    ids = tok.encode(prompt, add_special_tokens=False).ids
    while len(ids) > target_tokens + 64 and len(chunks) > needle_pos + 2:
        drop = min(max(1, (len(ids) - target_tokens) // 28), len(chunks) - needle_pos - 2)
        del chunks[-drop:]
        prompt = prefix + "".join(chunks) + suffix
        ids = tok.encode(prompt, add_special_tokens=False).ids
    while len(ids) < target_tokens - 64:
        add = max(1, (target_tokens - len(ids)) // 26)
        for _ in range(add):
            i = len(chunks)
            chunks.append(f"Entry #{i:06d}: node-{rng.randint(1000,99999)} verified telemetry queue depth {rng.randint(10,999)}.\n")
        prompt = prefix + "".join(chunks) + suffix
        ids = tok.encode(prompt, add_special_tokens=False).ids
    return prompt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="v10a_pf_lm")
    ap.add_argument("--b70-experts", type=int, default=-1)
    ap.add_argument("--ram-slots", type=int, default=3600)
    ap.add_argument("--max-ctx", type=int, default=131072)
    ap.add_argument("--lengths", default="256,4096,16384")
    ap.add_argument("--check-decode", action="store_true")
    ap.add_argument("--skip-parity", action="store_true")
    args = ap.parse_args()

    tok = Tokenizer.from_file("/Users/sero/models/qwen38fn/tokenizer.json")
    lib = load_lib()
    libusb = find_libusb()

    t0 = time.perf_counter()
    eng = lib.q38_create(
        b"/Users/sero/b70-qwen/qwen38_manifest.bin",
        libusb.encode(),
        args.b70_experts,
        args.ram_slots,
        args.max_ctx,
        0,
    )
    if not eng:
        sys.exit(1)
    startup_s = time.perf_counter() - t0
    print(f"[INIT] startup={startup_s:.1f}s b70_exp={lib.q38_b70_experts(eng)} ram_slots={lib.q38_ram_slots(eng)} max_ctx={args.max_ctx}", flush=True)

    try:
        if not args.skip_parity:
            p1 = generate_greedy(lib, eng, tok, "The capital of France is", max_new=12, stop_on_eos=False, use_mtp=True)
            p2 = generate_greedy(lib, eng, tok, "1 + 1 = ", max_new=8, stop_on_eos=False, use_mtp=True)
            r1 = generate_greedy(lib, eng, tok, "The capital of France is", max_new=12, stop_on_eos=False, use_mtp=False)
            print(f"[PARITY] P1={p1['text']!r} ids={p1['out_ids'][:6]} mtp==m1:{p1['out_ids']==r1['out_ids']}", flush=True)
            print(f"[PARITY] P2={p2['text']!r} ids={p2['out_ids'][:6]}", flush=True)
            assert "Paris" in p1["text"], f"P1 failed: {p1['text']!r}"
            assert "2" in p2["text"], f"P2 failed: {p2['text']!r}"
            assert p1["out_ids"] == r1["out_ids"], f"MTP parity mismatch: {p1['out_ids']} != {r1['out_ids']}"

        if args.check_decode:
            code_prompt = (
                "<|im_start|>user\nWrite a concise Python implementation of merge sort with type annotations "
                "and a short complexity explanation.<|im_end|>\n<|im_start|>assistant\n<think>\n</think>\n"
            )
            for kk in (3, 7):
                lib.q38_set_mtp_k(eng, kk)
                res = generate_greedy(lib, eng, tok, code_prompt, max_new=64, stop_on_eos=False, use_mtp=True)
                mm = res["mtp"]; ht = res["hits"]
                print(f"[DECODE K={kk}] {res['decode_tok_s']:.2f} tok/s ({res['ms_per_tok']:.1f} ms/tok) | acc={mm['accept_len']:.2f}t/step | hits={ht['b70_pct']:.1f}/{ht['ram_pct']:.1f}/{ht['nvme_pct']:.1f}%", flush=True)
            lib.q38_set_mtp_k(eng, 3)

        results = []
        for idx, ls in enumerate(args.lengths.split(",")):
            target = int(ls.strip())
            code = str(58213 + idx * 1111)
            prompt = build_unique_needle(tok, target, code=code)
            res = generate_greedy(lib, eng, tok, prompt, max_new=16, stop_on_eos=True, use_mtp=True)
            ok = code in res["text"]
            pw = res["prefill_wf_ms"]
            print(
                f"[PREFILL {res['prompt_toks']}t] {res['prefill_tok_s']:.1f} tok/s | TTFT={res['ttft_ms']/1000.0:.2f}s | "
                f"hits={pw['b70_pct']:.1f}/{pw['ram_pct']:.1f}/{pw['nvme_pct']:.1f}% | "
                f"needle({code}) ok={ok} text={res['text']!r}",
                flush=True,
            )
            results.append({
                "target": target, "prompt_toks": res["prompt_toks"],
                "prefill_tok_s": round(res["prefill_tok_s"], 2),
                "ttft_s": round(res["ttft_ms"] / 1000.0, 3),
                "ok": ok, "text": res["text"],
            })
            assert ok, f"Needle failed at {target}t: expected {code}, got {res['text']!r}"

        swap_out = subprocess.check_output(["sysctl", "-n", "vm.swapusage"]).decode().strip()
        print(f"[SUMMARY {args.tag}] swap={swap_out}", flush=True)
        print(json.dumps({"tag": args.tag, "startup_s": round(startup_s, 2), "prefill": results, "swap": swap_out}, indent=2), flush=True)
    finally:
        lib.q38_destroy(eng)


if __name__ == "__main__":
    main()
