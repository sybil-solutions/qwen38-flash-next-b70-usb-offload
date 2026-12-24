"""Standardized benchmark, parity, needle-in-haystack, and ledger harness for Qwen3.8-Flash-Next (B70 + M4 Metal + NVMe)."""
import argparse, ctypes, json, os, statistics, subprocess, sys, time
from pathlib import Path
from tokenizers import Tokenizer

class Qwen38Stats(ctypes.Structure):
    _fields_ = [
        ("tokens_done", ctypes.c_uint64),
        ("b70_hits",    ctypes.c_uint64),
        ("ram_hits",    ctypes.c_uint64),
        ("nvme_misses", ctypes.c_uint64),
        ("ms_total",    ctypes.c_double),
        ("ms_b70_attn", ctypes.c_double),
        ("ms_b70_moe",  ctypes.c_double),
        ("ms_metal",    ctypes.c_double),
        ("ms_nvme",     ctypes.c_double),
        ("ms_ple",      ctypes.c_double),
        ("ms_lmhead",   ctypes.c_double),
        ("ms_usb",      ctypes.c_double),
        ("ms_metal_gpu",ctypes.c_double),
        ("mtp_steps",   ctypes.c_uint64),
        ("mtp_accepted",ctypes.c_uint64),
        ("ms_mtp_draft",ctypes.c_double),
        ("ms_mtp_verify",ctypes.c_double),
        ("ms_mtp_rollback",ctypes.c_double),
    ]

def load_lib(path="/Users/sero/b70-qwen/libqwen38.dylib"):
    lib = ctypes.CDLL(path)
    lib.q38_create.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int]
    lib.q38_create.restype  = ctypes.c_void_p
    lib.q38_reset.argtypes  = [ctypes.c_void_p]
    lib.q38_step.argtypes   = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_void_p]
    lib.q38_step.restype    = ctypes.c_int
    if hasattr(lib, "q38_prefill"):
        lib.q38_prefill.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_int), ctypes.c_int, ctypes.c_int, ctypes.c_void_p]
        lib.q38_prefill.restype  = ctypes.c_int
    if hasattr(lib, "q38_generate_mtp"):
        lib.q38_generate_mtp.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.POINTER(ctypes.c_int)]
        lib.q38_generate_mtp.restype  = ctypes.c_int
        lib.q38_has_mtp.argtypes      = [ctypes.c_void_p]
        lib.q38_has_mtp.restype       = ctypes.c_int
    if hasattr(lib, "q38_set_mtp_k"):
        lib.q38_set_mtp_k.argtypes    = [ctypes.c_void_p, ctypes.c_int]
    lib.q38_get_stats.argtypes   = [ctypes.c_void_p, ctypes.POINTER(Qwen38Stats)]
    lib.q38_reset_stats.argtypes = [ctypes.c_void_p]
    lib.q38_b70_experts.argtypes = [ctypes.c_void_p]
    lib.q38_b70_experts.restype  = ctypes.c_int
    lib.q38_ram_slots.argtypes   = [ctypes.c_void_p]
    lib.q38_ram_slots.restype    = ctypes.c_int
    lib.q38_destroy.argtypes     = [ctypes.c_void_p]
    return lib

def find_libusb():
    for p in [
        os.environ.get("LIBUSB_PATH", ""),
        "/Users/sero/tinygrad/.venv/lib/python3.12/site-packages/libusb_package/libusb-1.0.dylib",
        "/opt/homebrew/lib/libusb-1.0.dylib",
        "/opt/homebrew/opt/libusb/lib/libusb-1.0.dylib",
    ]:
        if p and os.path.exists(p):
            return p
    raise RuntimeError("libusb-1.0.dylib not found")

def generate_greedy(lib, eng, tok, prompt, max_new=64, stop_on_eos=True, use_mtp=False):
    lib.q38_reset(eng)
    lib.q38_reset_stats(eng)
    ids = tok.encode(prompt, add_special_tokens=False).ids
    t0 = time.perf_counter()
    if hasattr(lib, "q38_prefill"):
        arr = (ctypes.c_int * len(ids))(*ids)
        nxt = lib.q38_prefill(eng, arr, len(ids), 1, None)
        if nxt < 0:
            raise RuntimeError(f"q38_prefill failed on {len(ids)} tokens")
    else:
        nxt = -1
        for i, tid in enumerate(ids):
            compute_logits = 1 if i == len(ids) - 1 else 0
            nxt = lib.q38_step(eng, tid, compute_logits, None)
            if nxt < 0:
                raise RuntimeError(f"q38_step failed during prefill i={i}")
    t_pf = time.perf_counter() - t0
    st_pf = Qwen38Stats()
    lib.q38_get_stats(eng, ctypes.byref(st_pf))

    lib.q38_reset_stats(eng)
    td0 = time.perf_counter()
    if use_mtp and hasattr(lib, "q38_generate_mtp") and lib.q38_has_mtp(eng):
        buf = (ctypes.c_int * max_new)()
        n_out = lib.q38_generate_mtp(eng, nxt, max_new, 1 if stop_on_eos else 0, buf)
        if n_out < 0:
            raise RuntimeError("q38_generate_mtp failed")
        out_ids = list(buf[:n_out])
    else:
        out_ids = [nxt]
        for step in range(max_new - 1):
            if stop_on_eos and nxt in (248044, 248046):
                break
            nxt = lib.q38_step(eng, nxt, 1, None)
            if nxt < 0:
                raise RuntimeError(f"q38_step failed during decode step={step}")
            out_ids.append(nxt)
    t_dec = time.perf_counter() - td0
    st_dec = Qwen38Stats()
    lib.q38_get_stats(eng, ctypes.byref(st_dec))
    text = tok.decode(out_ids, skip_special_tokens=False)

    n_dec = max(1, st_dec.tokens_done)
    n_pf  = max(1, st_pf.tokens_done)
    tot_ex = max(1, st_dec.b70_hits + st_dec.ram_hits + st_dec.nvme_misses)
    tot_pf = max(1, st_pf.b70_hits + st_pf.ram_hits + st_pf.nvme_misses)
    return {
        "prompt_toks": len(ids),
        "out_toks": len(out_ids),
        "out_ids": out_ids,
        "text": text,
        "ttft_ms": t_pf * 1000.0,
        "prefill_tok_s": len(ids) / max(t_pf, 1e-6),
        "prefill_wf_ms": {
            "attn": st_pf.ms_b70_attn / n_pf,
            "moe": st_pf.ms_b70_moe / n_pf,
            "metal": st_pf.ms_metal / n_pf,
            "metal_gpu": st_pf.ms_metal_gpu / n_pf,
            "nvme": st_pf.ms_nvme / n_pf,
            "usb": st_pf.ms_usb / n_pf,
            "b70_pct": 100.0 * st_pf.b70_hits / tot_pf,
            "ram_pct": 100.0 * st_pf.ram_hits / tot_pf,
            "nvme_pct": 100.0 * st_pf.nvme_misses / tot_pf,
        },
        "decode_tok_s": (len(out_ids) - 1) / max(t_dec, 1e-6) if len(out_ids) > 1 else 0.0,
        "ms_per_tok": (t_dec * 1000.0) / max(1, len(out_ids) - 1) if len(out_ids) > 1 else 0.0,
        "mtp": {
            "steps": st_dec.mtp_steps,
            "accepted": st_dec.mtp_accepted,
            "accept_len": (st_dec.mtp_accepted / st_dec.mtp_steps) if st_dec.mtp_steps else 0.0,
            "ms_draft_step": (st_dec.ms_mtp_draft / st_dec.mtp_steps) if st_dec.mtp_steps else 0.0,
            "ms_verify_step": (st_dec.ms_mtp_verify / st_dec.mtp_steps) if st_dec.mtp_steps else 0.0,
            "ms_rollback_step": (st_dec.ms_mtp_rollback / st_dec.mtp_steps) if st_dec.mtp_steps else 0.0,
        },
        "waterfall_ms": {
            "total": st_dec.ms_total / n_dec,
            "b70_attn": st_dec.ms_b70_attn / n_dec,
            "b70_moe": st_dec.ms_b70_moe / n_dec,
            "metal": st_dec.ms_metal / n_dec,
            "metal_gpu": st_dec.ms_metal_gpu / n_dec,
            "nvme": st_dec.ms_nvme / n_dec,
            "ple": st_dec.ms_ple / n_dec,
            "lmhead": st_dec.ms_lmhead / n_dec,
            "usb": st_dec.ms_usb / n_dec,
        },
        "hits": {
            "b70_pct": 100.0 * st_dec.b70_hits / tot_ex,
            "ram_pct": 100.0 * st_dec.ram_hits / tot_ex,
            "nvme_pct": 100.0 * st_dec.nvme_misses / tot_ex,
        },
    }

def build_needle_prompt(target_filler_repeats=24):
    filler = (
        "In distributed systems engineering, careful profiling of memory bandwidth, "
        "cache locality, and interconnect latency determines end-to-end throughput. "
        "Engineers measure steady-state distributions across representative workloads "
        "before introducing architectural modifications to production pipelines. "
    )
    half = target_filler_repeats // 2
    body = (filler * half) + "IMPORTANT RECORD: The secret launch code is 749218. " + (filler * half)
    return (
        f"<|im_start|>user\nRead the following notes carefully:\n\n{body}\n\n"
        f"What is the secret launch code? Reply with only the 6-digit number.<|im_end|>\n"
        f"<|im_start|>assistant\n<think>\n</think>\n"
    )

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--b70-experts", type=int, default=-1)
    ap.add_argument("--ram-slots", type=int, default=4000)
    ap.add_argument("--max-ctx", type=int, default=16384)
    ap.add_argument("--whole-layers", type=int, default=0)
    ap.add_argument("--decode-toks", type=int, default=64)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--needle-repeats", type=int, default=4)
    ap.add_argument("--needle-4k", action="store_true")
    ap.add_argument("--skip-needle", action="store_true")
    ap.add_argument("--mtp", action="store_true")
    ap.add_argument("--mtp-k", type=int, default=3)
    ap.add_argument("--compare-k7", action="store_true")
    ap.add_argument("--verify-mtp-parity", action="store_true")
    ap.add_argument("--ledger", default="/Users/sero/b70-qwen/ledger.jsonl")
    args = ap.parse_args()

    tok = Tokenizer.from_file("/Users/sero/models/qwen38fn/tokenizer.json")
    lib = load_lib()
    libusb = find_libusb()

    t_init0 = time.perf_counter()
    eng = lib.q38_create(
        b"/Users/sero/b70-qwen/qwen38_manifest.bin",
        libusb.encode(),
        args.b70_experts,
        args.ram_slots,
        args.max_ctx,
        args.whole_layers,
    )
    if not eng:
        sys.exit(1)
    startup_s = time.perf_counter() - t_init0
    n_b70 = lib.q38_b70_experts(eng)
    n_ram = lib.q38_ram_slots(eng)

    try:
        if args.mtp and hasattr(lib, "q38_set_mtp_k"):
            lib.q38_set_mtp_k(eng, args.mtp_k)
        # 1. Parity checks (+ optional exact token-for-token MTP-off vs MTP-on lossless check!)
        p1 = generate_greedy(lib, eng, tok, "The capital of France is", max_new=12, stop_on_eos=False, use_mtp=args.mtp)
        p2 = generate_greedy(lib, eng, tok, "1 + 1 = ", max_new=8, stop_on_eos=False, use_mtp=args.mtp)
        p3 = generate_greedy(lib, eng, tok, "<|im_start|>user\nWrite a haiku about a fast GPU.<|im_end|>\n<|im_start|>assistant\n<think>\n</think>\n", max_new=32, use_mtp=args.mtp)
        print(f"[PARITY] P1={p1['text']!r} ids={p1['out_ids'][:6]}", flush=True)
        print(f"[PARITY] P2={p2['text']!r} ids={p2['out_ids'][:6]}", flush=True)
        print(f"[PARITY] P3={p3['text']!r}", flush=True)
        assert "Paris" in p1["text"], f"P1 parity failed: {p1['text']!r}"
        assert "2" in p2["text"], f"P2 parity failed: {p2['text']!r}"
        if args.verify_mtp_parity:
            r1 = generate_greedy(lib, eng, tok, "The capital of France is", max_new=12, stop_on_eos=False, use_mtp=False)
            r3 = generate_greedy(lib, eng, tok, "<|im_start|>user\nWrite a haiku about a fast GPU.<|im_end|>\n<|im_start|>assistant\n<think>\n</think>\n", max_new=32, use_mtp=False)
            assert p1["out_ids"] == r1["out_ids"], f"MTP P1 mismatch: {p1['out_ids']} != {r1['out_ids']}"
            assert p3["out_ids"] == r3["out_ids"], f"MTP P3 mismatch: {p3['out_ids']} != {r3['out_ids']}"
            print(f"[MTP PARITY] 100% BIT-EXACT MATCH (P1 accept_len={p1['mtp']['accept_len']:.2f}, P3 accept_len={p3['mtp']['accept_len']:.2f})!", flush=True)

        # 2. Steady-state decode benchmark (repeats -> median)
        code_prompt = (
            "<|im_start|>user\nWrite a concise Python implementation of merge sort with type annotations "
            "and a short complexity explanation.<|im_end|>\n<|im_start|>assistant\n<think>\n</think>\n"
        )
        if args.verify_mtp_parity:
            ref_code = generate_greedy(lib, eng, tok, code_prompt, max_new=args.decode_toks, stop_on_eos=False, use_mtp=False)
            print(f"[M=1 REF] {ref_code['decode_tok_s']:.2f} tok/s ({ref_code['ms_per_tok']:.1f} ms/tok)", flush=True)
        runs = []
        for r in range(args.repeats):
            res = generate_greedy(lib, eng, tok, code_prompt, max_new=args.decode_toks, stop_on_eos=False, use_mtp=args.mtp)
            if args.verify_mtp_parity and r == 0:
                if res["out_ids"] != ref_code["out_ids"]:
                    for ii, (a, b) in enumerate(zip(res["out_ids"], ref_code["out_ids"])):
                        if a != b:
                            print(f"[MTP CODE DIFF] first mismatch at tok {ii}: mtp={a} ref={b}", flush=True)
                            break
                    assert res["out_ids"] == ref_code["out_ids"], "MTP code_prompt mismatch!"
                print(f"[MTP CODE PARITY] 100% BIT-EXACT across all {len(res['out_ids'])} tokens!", flush=True)
            runs.append(res)
            wf = res["waterfall_ms"]
            ht = res["hits"]
            m_info = ""
            if args.mtp and res["mtp"]["steps"]:
                mm = res["mtp"]
                m_info = f" | MTP acc={mm['accept_len']:.2f}t/step (draft={mm['ms_draft_step']:.1f} ver={mm['ms_verify_step']:.1f} rb={mm['ms_rollback_step']:.1f} ms)"
            print(
                f"[DECODE r{r+1}/{args.repeats}] {res['decode_tok_s']:.2f} tok/s ({res['ms_per_tok']:.1f} ms/tok) | "
                f"attn={wf['b70_attn']:.1f} moe={wf['b70_moe']:.1f} (metal={wf['metal']:.1f}[gpu={wf['metal_gpu']:.1f}] nvme={wf['nvme']:.1f}) "
                f"ple={wf['ple']:.1f} lm={wf['lmhead']:.1f} usb={wf['usb']:.1f} | "
                f"hits B70={ht['b70_pct']:.1f}% RAM={ht['ram_pct']:.1f}% NVMe={ht['nvme_pct']:.1f}%{m_info}",
                flush=True,
            )

        if args.compare_k7 and args.mtp and hasattr(lib, "q38_set_mtp_k"):
            for kk in (5, 7):
                lib.q38_set_mtp_k(eng, kk)
                for r in range(args.repeats):
                    res = generate_greedy(lib, eng, tok, code_prompt, max_new=args.decode_toks, stop_on_eos=False, use_mtp=True)
                    wf = res["waterfall_ms"]; ht = res["hits"]; mm = res["mtp"]
                    print(
                        f"[DECODE-K{kk} r{r+1}/{args.repeats}] {res['decode_tok_s']:.2f} tok/s ({res['ms_per_tok']:.1f} ms/tok) | "
                        f"attn={wf['b70_attn']:.1f} moe={wf['b70_moe']:.1f} (metal={wf['metal']:.1f}[gpu={wf['metal_gpu']:.1f}] nvme={wf['nvme']:.1f}) "
                        f"ple={wf['ple']:.1f} lm={wf['lmhead']:.1f} usb={wf['usb']:.1f} | "
                        f"hits B70={ht['b70_pct']:.1f}% RAM={ht['ram_pct']:.1f}% NVMe={ht['nvme_pct']:.1f}% | "
                        f"MTP acc={mm['accept_len']:.2f}t/step (draft={mm['ms_draft_step']:.1f} ver={mm['ms_verify_step']:.1f} rb={mm['ms_rollback_step']:.1f} ms)",
                        flush=True,
                    )
            # Also benchmark a 2nd prompt (prose/explanation) under K=3, K=5, K=7!
            prose_prompt = "<|im_start|>user\nExplain how virtual memory page tables and TLBs work in modern CPUs in 5 clear bullet points.<|im_end|>\n<|im_start|>assistant\n<think>\n</think>\n"
            for kk in (3, 5, 7):
                lib.q38_set_mtp_k(eng, kk)
                rp = generate_greedy(lib, eng, tok, prose_prompt, max_new=64, stop_on_eos=False, use_mtp=True)
                mm = rp["mtp"]
                print(f"[PROSE K={kk}] {rp['decode_tok_s']:.2f} tok/s ({rp['ms_per_tok']:.1f} ms/tok) | MTP acc={mm['accept_len']:.2f}t/step (draft={mm['ms_draft_step']:.1f} ver={mm['ms_verify_step']:.1f} ms) nvme={rp['waterfall_ms']['nvme']:.1f}", flush=True)
            lib.q38_set_mtp_k(eng, args.mtp_k)

        # 3. Needle-in-a-haystack (216t standard + optional 4K long-context QSA sparse indexer check!)
        needle_res = None
        if not args.skip_needle:
            nprompt = build_needle_prompt(args.needle_repeats)
            needle_res = generate_greedy(lib, eng, tok, nprompt, max_new=16, use_mtp=args.mtp)
            needle_ok = "749218" in needle_res["text"]
            pw = needle_res["prefill_wf_ms"]
            print(
                f"[NEEDLE] prompt_toks={needle_res['prompt_toks']} prefill={needle_res['prefill_tok_s']:.2f} tok/s "
                f"TTFT={needle_res['ttft_ms']:.1f} ms (pf ms/t: attn={pw['attn']:.1f} moe={pw['moe']:.1f} "
                f"metal={pw['metal']:.1f}[gpu={pw['metal_gpu']:.1f}] nvme={pw['nvme']:.1f} usb={pw['usb']:.1f} "
                f"hits={pw['b70_pct']:.0f}/{pw['ram_pct']:.0f}/{pw['nvme_pct']:.0f}%) ok={needle_ok} text={needle_res['text']!r}",
                flush=True,
            )
            assert needle_ok, f"Needle check failed: {needle_res['text']!r}"
            if args.needle_4k:
                np4k = build_needle_prompt(96) # ~4K tokens -> exercises QSA Block-4 Sparse Indexer (>2048)!
                r4k = generate_greedy(lib, eng, tok, np4k, max_new=24, use_mtp=args.mtp)
                ok4k = "749218" in r4k["text"]
                pw4 = r4k["prefill_wf_ms"]
                print(
                    f"[NEEDLE-4K] prompt_toks={r4k['prompt_toks']} prefill={r4k['prefill_tok_s']:.2f} tok/s "
                    f"TTFT={r4k['ttft_ms']:.1f} ms (pf ms/t: attn={pw4['attn']:.1f} moe={pw4['moe']:.1f} "
                    f"metal={pw4['metal']:.1f}[gpu={pw4['metal_gpu']:.1f}] nvme={pw4['nvme']:.1f} usb={pw4['usb']:.1f}) "
                    f"ok={ok4k} text={r4k['text']!r}",
                    flush=True,
                )
                assert ok4k, f"4K Needle check failed: {r4k['text']!r}"

        swap_out = subprocess.check_output(["sysctl", "-n", "vm.swapusage"]).decode().strip()
        med_dec = statistics.median([x["decode_tok_s"] for x in runs])
        med_ms  = statistics.median([x["ms_per_tok"] for x in runs])
        mid_run = sorted(runs, key=lambda x: x["decode_tok_s"])[len(runs) // 2]

        rec = {
            "ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "tag": args.tag,
            "b70_experts": n_b70,
            "ram_slots": n_ram,
            "whole_layers": args.whole_layers,
            "max_ctx": args.max_ctx,
            "startup_s": round(startup_s, 2),
            "decode_tok_s_med": round(med_dec, 3),
            "decode_tok_s_all": [round(x["decode_tok_s"], 3) for x in runs],
            "ms_per_tok_med": round(med_ms, 2),
            "waterfall_ms": {k: round(v, 2) for k, v in mid_run["waterfall_ms"].items()},
            "mtp": {k: round(v, 3) if isinstance(v, float) else v for k, v in mid_run["mtp"].items()} if args.mtp else None,
            "hits": {k: round(v, 2) for k, v in mid_run["hits"].items()},
            "prefill_tok_s": round(needle_res["prefill_tok_s"], 3) if needle_res else None,
            "ttft_ms": round(needle_res["ttft_ms"], 1) if needle_res else None,
            "needle_prompt_toks": needle_res["prompt_toks"] if needle_res else None,
            "needle_ok": ("749218" in needle_res["text"]) if needle_res else None,
            "p1_ids": p1["out_ids"][:8],
            "p2_ids": p2["out_ids"][:8],
            "p3_text": p3["text"],
            "code_preview": mid_run["text"][:180],
            "swap": swap_out,
        }
        with open(args.ledger, "a") as f:
            f.write(json.dumps(rec) + "\n")
        print("\n=== LEDGER SUMMARY ===", flush=True)
        print(json.dumps(rec, indent=2), flush=True)
    finally:
        lib.q38_destroy(eng)

if __name__ == "__main__":
    main()
