"""OpenAI-compatible FastAPI server for Qwen3.8-Flash-Next
(3-tier Intel Arc Pro B70 over USB4 + Apple M4 Metal/SME + NVMe, MTP + C=1..4 continuous batching).
"""
import argparse
import asyncio
import ctypes
import json
import os
import queue
import re
import threading
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Union

import jinja2
import uvicorn
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel
from tokenizers import Tokenizer


class Qwen38Stats(ctypes.Structure):
    _fields_ = [
        ("tokens_done",     ctypes.c_uint64),
        ("b70_hits",        ctypes.c_uint64),
        ("ram_hits",        ctypes.c_uint64),
        ("nvme_misses",     ctypes.c_uint64),
        ("ms_total",        ctypes.c_double),
        ("ms_b70_attn",     ctypes.c_double),
        ("ms_b70_moe",      ctypes.c_double),
        ("ms_metal",        ctypes.c_double),
        ("ms_nvme",         ctypes.c_double),
        ("ms_ple",          ctypes.c_double),
        ("ms_lmhead",       ctypes.c_double),
        ("ms_usb",          ctypes.c_double),
        ("ms_metal_gpu",    ctypes.c_double),
        ("mtp_steps",       ctypes.c_uint64),
        ("mtp_accepted",    ctypes.c_uint64),
        ("ms_mtp_draft",    ctypes.c_double),
        ("ms_mtp_verify",   ctypes.c_double),
        ("ms_mtp_rollback", ctypes.c_double),
    ]


TOK_CB = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_int, ctypes.c_void_p)

MODEL_ID = "qwen3.8-flash-next"
VOCAB = 248320
EOS_IDS = {248044, 248046}


def find_libusb() -> str:
    for p in [
        os.environ.get("LIBUSB_PATH", ""),
        "/Users/sero/tinygrad/.venv/lib/python3.12/site-packages/libusb_package/libusb-1.0.dylib",
        "/opt/homebrew/lib/libusb-1.0.dylib",
        "/opt/homebrew/opt/libusb/lib/libusb-1.0.dylib",
    ]:
        if p and os.path.exists(p):
            return p
    raise RuntimeError("libusb-1.0.dylib not found")


def load_chat_template(model_dir: str) -> jinja2.Template:
    path = os.path.join(model_dir, "chat_template.jinja")
    with open(path, "r", encoding="utf-8") as f:
        src = f.read()

    def raise_exception(msg: str):
        raise ValueError(msg)

    env = jinja2.Environment(trim_blocks=False, lstrip_blocks=False)
    env.globals["raise_exception"] = raise_exception
    env.filters["tojson"] = lambda v: json.dumps(v, ensure_ascii=False)
    return env.from_string(src)


def normalize_messages_for_template(messages: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    out = []
    for m in messages:
        nm = dict(m)
        if nm.get("content") is None:
            nm["content"] = ""
        if nm.get("tool_calls"):
            fixed_tcs = []
            for tc in nm["tool_calls"]:
                ntc = dict(tc)
                if "function" in ntc and isinstance(ntc["function"], dict):
                    fn = dict(ntc["function"])
                    args = fn.get("arguments", {})
                    if isinstance(args, str):
                        try:
                            args = json.loads(args) if args.strip() else {}
                        except Exception:
                            args = {}
                    fn["arguments"] = args
                    ntc["function"] = fn
                fixed_tcs.append(ntc)
            nm["tool_calls"] = fixed_tcs
        out.append(nm)
    return out


_TC_BLOCK_RE = re.compile(r"<tool_call>\s*([\s\S]*?)\s*</tool_call>")
_FN_RE = re.compile(r"<function=([^>\n]+)>([\s\S]*?)</function>")
_PARAM_RE = re.compile(r"<parameter=([^>\n]+)>([\s\S]*?)</parameter>")


def parse_tool_calls(text: str):
    calls = []
    for m in _TC_BLOCK_RE.finditer(text):
        block = m.group(1)
        fn_m = _FN_RE.search(block)
        if not fn_m:
            # Fallback JSON tool_call format if ever emitted
            try:
                obj = json.loads(block)
                name = obj.get("name", "")
                args = obj.get("arguments", {})
                if name:
                    calls.append({
                        "id": f"call_{uuid.uuid4().hex[:10]}",
                        "type": "function",
                        "function": {
                            "name": name,
                            "arguments": args if isinstance(args, str) else json.dumps(args, ensure_ascii=False),
                        },
                    })
            except Exception:
                pass
            continue
        fname = fn_m.group(1).strip()
        fbody = fn_m.group(2)
        params: Dict[str, Any] = {}
        for pm in _PARAM_RE.finditer(fbody):
            pk = pm.group(1).strip()
            pv = pm.group(2)
            if pv.startswith("\n"):
                pv = pv[1:]
            if pv.endswith("\n"):
                pv = pv[:-1]
            try:
                params[pk] = json.loads(pv)
            except Exception:
                params[pk] = pv
        calls.append({
            "id": f"call_{uuid.uuid4().hex[:10]}",
            "type": "function",
            "function": {
                "name": fname,
                "arguments": json.dumps(params, ensure_ascii=False),
            },
        })
    cleaned = _TC_BLOCK_RE.sub("", text).strip()
    return calls, cleaned


def split_reasoning_and_content(text: str, starts_in_think: bool):
    reasoning = ""
    content = text
    if "</think>" in text:
        pre, post = text.split("</think>", 1)
        if pre.startswith("<think>"):
            pre = pre[len("<think>"):]
        reasoning = pre.strip()
        content = post.lstrip("\r\n ").rstrip()
    elif starts_in_think:
        # Exhausted max_tokens inside <think> block
        reasoning = text.strip()
        content = ""
    else:
        content = content.replace("<think>", "").replace("</think>", "").strip()
    content = content.replace("<think>", "").replace("</think>", "")
    return reasoning, content


@dataclass
class GenRequest:
    prompt_ids: List[int]
    max_tokens: int
    temperature: float
    top_p: float
    top_k: int
    seed: int
    starts_in_think: bool
    has_tools: bool
    stop_strings: List[str] = field(default_factory=list)
    tok_q: queue.Queue = field(default_factory=queue.Queue)
    async_q: Optional[asyncio.Queue] = None
    loop: Optional[asyncio.AbstractEventLoop] = None
    done_ev: threading.Event = field(default_factory=threading.Event)
    cancelled: bool = False
    error: Optional[str] = None
    out_ids: List[int] = field(default_factory=list)
    finish_reason: str = "stop"
    ttft_ms: float = 0.0
    t_submit: float = field(default_factory=time.perf_counter)
    t_first_tok: float = 0.0
    t_end: float = 0.0

    def push_tok(self, tid: Optional[int]):
        self.tok_q.put(tid)
        if self.async_q is not None and self.loop is not None:
            try:
                self.loop.call_soon_threadsafe(self.async_q.put_nowait, tid)
            except RuntimeError:
                pass


@dataclass
class ActiveSlot:
    slot: int
    kv_base: int
    req: GenRequest
    cur_tok: int
    rng: int
    pos: int


class EngineServer:
    def __init__(self, model_dir: str, b70_dir: str, b70_experts: int, ram_slots: int,
                 max_ctx: int, whole_layers: int, mtp_k: int, default_reasoning_effort: str):
        self.model_dir = model_dir
        self.max_ctx = max_ctx
        self.default_reasoning_effort = default_reasoning_effort
        self.lib = ctypes.CDLL(os.path.join(b70_dir, "libqwen38.dylib"))

        L = self.lib
        L.q38_create.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int]
        L.q38_create.restype  = ctypes.c_void_p
        L.q38_reset.argtypes  = [ctypes.c_void_p]
        L.q38_prefill_sample.argtypes = [
            ctypes.c_void_p, ctypes.POINTER(ctypes.c_int), ctypes.c_int,
            ctypes.c_float, ctypes.c_float, ctypes.c_int, ctypes.c_uint64,
        ]
        L.q38_prefill_sample.restype = ctypes.c_int
        L.q38_generate_mtp_stream.argtypes = [
            ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_float, ctypes.c_float, ctypes.c_int, ctypes.c_uint64,
            ctypes.POINTER(ctypes.c_int), TOK_CB, ctypes.c_void_p,
        ]
        L.q38_generate_mtp_stream.restype = ctypes.c_int
        L.q38_slot_reset.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int]
        L.q38_slot_prefill.argtypes = [
            ctypes.c_void_p, ctypes.c_int, ctypes.c_int,
            ctypes.POINTER(ctypes.c_int), ctypes.c_int,
            ctypes.c_float, ctypes.c_float, ctypes.c_int, ctypes.c_uint64,
        ]
        L.q38_slot_prefill.restype = ctypes.c_int
        L.q38_step_multi.argtypes = [
            ctypes.c_void_p, ctypes.c_int,
            ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_uint64),
            ctypes.POINTER(ctypes.c_int),
        ]
        L.q38_step_multi.restype = ctypes.c_int
        L.q38_has_mtp.argtypes        = [ctypes.c_void_p]
        L.q38_has_mtp.restype         = ctypes.c_int
        L.q38_has_multi_slot.argtypes = [ctypes.c_void_p]
        L.q38_has_multi_slot.restype  = ctypes.c_int
        L.q38_max_slots.argtypes      = [ctypes.c_void_p]
        L.q38_max_slots.restype       = ctypes.c_int
        L.q38_set_mtp_k.argtypes      = [ctypes.c_void_p, ctypes.c_int]
        L.q38_get_stats.argtypes      = [ctypes.c_void_p, ctypes.POINTER(Qwen38Stats)]
        L.q38_reset_stats.argtypes    = [ctypes.c_void_p]
        L.q38_b70_experts.argtypes    = [ctypes.c_void_p]
        L.q38_b70_experts.restype     = ctypes.c_int
        L.q38_ram_slots.argtypes      = [ctypes.c_void_p]
        L.q38_ram_slots.restype       = ctypes.c_int
        L.q38_b70_promotions.argtypes = [ctypes.c_void_p]
        L.q38_b70_promotions.restype  = ctypes.c_uint64
        L.q38_destroy.argtypes        = [ctypes.c_void_p]

        self.tok = Tokenizer.from_file(os.path.join(model_dir, "tokenizer.json"))
        self.chat_tpl = load_chat_template(model_dir)

        t0 = time.perf_counter()
        self.eng = L.q38_create(
            os.path.join(b70_dir, "qwen38_manifest.bin").encode(),
            find_libusb().encode(),
            b70_experts, ram_slots, max_ctx, whole_layers,
        )
        if not self.eng:
            raise RuntimeError("q38_create failed")
        self.startup_s = time.perf_counter() - t0
        self.n_b70 = L.q38_b70_experts(self.eng)
        self.n_ram = L.q38_ram_slots(self.eng)
        self.has_mtp = bool(L.q38_has_mtp(self.eng))
        self.has_multi = bool(L.q38_has_multi_slot(self.eng))
        self.max_slots = int(L.q38_max_slots(self.eng)) if self.has_multi else 1
        self.slot_kv_cap = (max_ctx // self.max_slots) & ~3
        self.mtp_k = mtp_k
        if self.has_mtp:
            L.q38_set_mtp_k(self.eng, mtp_k)

        self._q_lock = threading.Lock()
        self._q_cv = threading.Condition(self._q_lock)
        self._pending: List[GenRequest] = []
        self._stop = False
        self._sched_thr = threading.Thread(target=self._sched_loop, name="b70-sched", daemon=True)
        self._sched_thr.start()

    def submit(self, req: GenRequest):
        with self._q_cv:
            self._pending.append(req)
            self._q_cv.notify()

    def _finish_req(self, req: GenRequest, finish_reason: Optional[str] = None, error: Optional[str] = None):
        if finish_reason is not None:
            req.finish_reason = finish_reason
        if error is not None:
            req.error = error
        req.t_end = time.perf_counter()
        req.push_tok(None)
        req.done_ev.set()

    def _run_single_mtp(self, req: GenRequest) -> Optional[ActiveSlot]:
        """Run C=1 on Slot 0 with whole-resident MTP speculative decoding.
        If another concurrent request arrives while Slot 0 fits in slot_kv_cap,
        preempts cleanly at an exact accepted MTP step and hands back an ActiveSlot
        for multi-slot continuous batching!
        """
        arr = (ctypes.c_int * len(req.prompt_ids))(*req.prompt_ids)
        t0 = time.perf_counter()
        nxt = self.lib.q38_slot_prefill(
            self.eng, 0, 0, arr, len(req.prompt_ids),
            ctypes.c_float(req.temperature), ctypes.c_float(req.top_p),
            ctypes.c_int(req.top_k), ctypes.c_uint64(req.seed),
        )
        if nxt < 0:
            self._finish_req(req, error="q38_slot_prefill failed")
            return None
        req.t_first_tok = time.perf_counter()
        req.ttft_ms = (req.t_first_tok - t0) * 1000.0

        preempted = [False]
        pos_est = [len(req.prompt_ids)]
        hit_eos = [False]

        def on_tok(tid: int, _user) -> int:
            req.out_ids.append(tid)
            pos_est[0] += 1
            if tid in EOS_IDS:
                hit_eos[0] = True
                return 1
            if req.cancelled:
                return 1
            req.push_tok(tid)
            if len(req.out_ids) >= req.max_tokens:
                return 1
            # Promote seamlessly to multi-slot batching after completing this accepted MTP step!
            if self.has_multi and (pos_est[0] + 64 < self.slot_kv_cap):
                now_t = time.perf_counter()
                if any((not p.cancelled) and ((now_t - p.t_submit) >= 0.08) for p in self._pending):
                    preempted[0] = True
                    return 2
            return 0

        cb_fn = TOK_CB(on_tok)
        n_gen = self.lib.q38_generate_mtp_stream(
            self.eng, int(nxt), int(req.max_tokens), 1,
            ctypes.c_float(req.temperature), ctypes.c_float(req.top_p),
            ctypes.c_int(req.top_k), ctypes.c_uint64((req.seed ^ 0xA5A5A5A5) & 0xFFFFFFFFFFFFFFFF),
            None, cb_fn, None,
        )
        if n_gen < 0:
            self._finish_req(req, error="q38_generate_mtp_stream failed")
            return None

        if preempted[0] and not hit_eos[0] and not req.cancelled and len(req.out_ids) < req.max_tokens:
            return ActiveSlot(
                slot=0,
                kv_base=0,
                req=req,
                cur_tok=req.out_ids[-1],
                rng=(req.seed ^ 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF,
                pos=pos_est[0],
            )
        fr = "stop" if hit_eos[0] else ("length" if len(req.out_ids) >= req.max_tokens else "stop")
        self._finish_req(req, finish_reason=fr)
        return None

    def _sched_loop(self):
        active: List[ActiveSlot] = []
        while not self._stop:
            # Prune any cancelled active slots BEFORE admitting new requests or stepping!
            if active:
                kept: List[ActiveSlot] = []
                for a in active:
                    if a.req.cancelled:
                        self._finish_req(a.req, finish_reason="stop")
                    else:
                        kept.append(a)
                active = kept

            with self._q_cv:
                # Drop any cancelled pending requests
                if self._pending:
                    still_p: List[GenRequest] = []
                    for p in self._pending:
                        if p.cancelled:
                            self._finish_req(p, finish_reason="stop")
                        else:
                            still_p.append(p)
                    self._pending = still_p
                while not active and not self._pending and not self._stop:
                    self._q_cv.wait(timeout=0.5)
                if self._stop:
                    break
                # Single-request MTP fast path when idle and only 1 request is queued!
                if not active and len(self._pending) == 1:
                    req = self._pending.pop(0)
                else:
                    req = None
            if req is not None:
                if req.cancelled:
                    self._finish_req(req, finish_reason="stop")
                    continue
                promoted = self._run_single_mtp(req)
                if promoted is not None:
                    active.append(promoted)
                continue

            # Admit pending requests into free slots (0..max_slots-1)
            while len(active) < self.max_slots:
                with self._q_cv:
                    while self._pending and self._pending[0].cancelled:
                        self._finish_req(self._pending.pop(0), finish_reason="stop")
                    if not self._pending:
                        break
                    # Check KV capacity for multi-slot admission
                    cand = self._pending[0]
                    if len(cand.prompt_ids) + 64 >= self.slot_kv_cap:
                        if active:
                            break  # Wait until active multi-slot batch finishes, then give full 128K on slot 0!
                        self._pending.pop(0)
                        self._run_single_mtp(cand)
                        continue
                    nxt_req = self._pending.pop(0)

                used_slots = {a.slot for a in active}
                free_sl = next(s for s in range(self.max_slots) if s not in used_slots)
                kv_base = free_sl * self.slot_kv_cap
                arr = (ctypes.c_int * len(nxt_req.prompt_ids))(*nxt_req.prompt_ids)
                t0 = time.perf_counter()
                first_tok = self.lib.q38_slot_prefill(
                    self.eng, free_sl, kv_base, arr, len(nxt_req.prompt_ids),
                    ctypes.c_float(nxt_req.temperature), ctypes.c_float(nxt_req.top_p),
                    ctypes.c_int(nxt_req.top_k), ctypes.c_uint64(nxt_req.seed),
                )
                if first_tok < 0:
                    self._finish_req(nxt_req, error="q38_slot_prefill failed")
                    continue
                nxt_req.t_first_tok = time.perf_counter()
                nxt_req.ttft_ms = (nxt_req.t_first_tok - t0) * 1000.0
                nxt_req.out_ids.append(int(first_tok))
                if int(first_tok) in EOS_IDS:
                    self._finish_req(nxt_req, finish_reason="stop")
                    continue
                nxt_req.push_tok(int(first_tok))
                if len(nxt_req.out_ids) >= nxt_req.max_tokens or nxt_req.cancelled:
                    self._finish_req(nxt_req, finish_reason="length" if len(nxt_req.out_ids) >= nxt_req.max_tokens else "stop")
                    continue
                active.append(ActiveSlot(
                    slot=free_sl,
                    kv_base=kv_base,
                    req=nxt_req,
                    cur_tok=int(first_tok),
                    rng=((nxt_req.seed ^ 0x517CC1B727220A95) + free_sl + 1) & 0xFFFFFFFFFFFFFFFF,
                    pos=len(nxt_req.prompt_ids),
                ))

            if not active:
                continue

            # Run ONE batched multi-slot decode step across ALL M active slots!
            M = len(active)
            c_slots = (ctypes.c_int * M)(*[a.slot for a in active])
            c_toks  = (ctypes.c_int * M)(*[a.cur_tok for a in active])
            c_temps = (ctypes.c_float * M)(*[a.req.temperature for a in active])
            c_topps = (ctypes.c_float * M)(*[a.req.top_p for a in active])
            c_topks = (ctypes.c_int * M)(*[a.req.top_k for a in active])
            c_rngs  = (ctypes.c_uint64 * M)(*[a.rng for a in active])
            c_out   = (ctypes.c_int * M)()

            rc = self.lib.q38_step_multi(
                self.eng, M, c_slots, c_toks, c_temps, c_topps, c_topks, c_rngs, c_out
            )
            if rc != 0:
                for a in active:
                    self._finish_req(a.req, error="q38_step_multi failed")
                active.clear()
                continue

            still_active: List[ActiveSlot] = []
            for idx, a in enumerate(active):
                tid = int(c_out[idx])
                a.rng = int(c_rngs[idx])
                a.cur_tok = tid
                a.pos += 1
                a.req.out_ids.append(tid)
                if tid in EOS_IDS:
                    self._finish_req(a.req, finish_reason="stop")
                elif a.req.cancelled:
                    self._finish_req(a.req, finish_reason="stop")
                else:
                    a.req.push_tok(tid)
                    if len(a.req.out_ids) >= a.req.max_tokens or a.pos >= self.slot_kv_cap - 1:
                        self._finish_req(a.req, finish_reason="length")
                    else:
                        still_active.append(a)
            active = still_active

    def render_chat(self, messages: List[Dict[str, Any]], tools: Optional[List[Dict[str, Any]]] = None,
                    enable_thinking: bool = True, reasoning_effort: Optional[str] = None) -> str:
        norm = normalize_messages_for_template(messages)
        re_eff = reasoning_effort or self.default_reasoning_effort
        kwargs: Dict[str, Any] = {
            "messages": norm,
            "add_generation_prompt": True,
            "enable_thinking": enable_thinking,
        }
        if re_eff:
            kwargs["reasoning_effort"] = re_eff
        if tools:
            kwargs["tools"] = tools
        return self.chat_tpl.render(**kwargs)


app = FastAPI()
srv: Optional[EngineServer] = None


class ChatReq(BaseModel):
    model: str = MODEL_ID
    messages: List[Dict[str, Any]]
    max_tokens: Optional[int] = None
    max_completion_tokens: Optional[int] = None
    temperature: Optional[float] = 0.6
    top_p: Optional[float] = 0.95
    top_k: Optional[int] = 20
    seed: Optional[int] = None
    stream: bool = False
    tools: Optional[List[Dict[str, Any]]] = None
    tool_choice: Optional[Any] = None
    stop: Optional[Union[str, List[str]]] = None
    reasoning_effort: Optional[str] = None
    chat_template_kwargs: Optional[Dict[str, Any]] = None


class CompReq(BaseModel):
    model: str = MODEL_ID
    prompt: str
    max_tokens: Optional[int] = None
    temperature: Optional[float] = 0.6
    top_p: Optional[float] = 0.95
    top_k: Optional[int] = 20
    seed: Optional[int] = None
    stream: bool = False
    stop: Optional[Union[str, List[str]]] = None


@app.get("/health")
def health():
    st = Qwen38Stats()
    srv.lib.q38_get_stats(srv.eng, ctypes.byref(st))
    tot = max(1, st.b70_hits + st.ram_hits + st.nvme_misses)
    return {
        "status": "ok",
        "model": MODEL_ID,
        "max_ctx": srv.max_ctx,
        "max_slots": srv.max_slots,
        "b70_experts": srv.n_b70,
        "ram_slots": srv.n_ram,
        "mtp_enabled": srv.has_mtp,
        "mtp_k": srv.mtp_k,
        "mtp_accept_len": round(st.mtp_accepted / st.mtp_steps, 2) if st.mtp_steps > 0 else 0.0,
        "startup_s": round(srv.startup_s, 2),
        "tokens_done": st.tokens_done,
        "b70_hit_pct": round(100.0 * st.b70_hits / tot, 2),
        "ram_hit_pct": round(100.0 * st.ram_hits / tot, 2),
        "nvme_miss_pct": round(100.0 * st.nvme_misses / tot, 2),
        "b70_promotions": int(srv.lib.q38_b70_promotions(srv.eng)),
        "ms": {
            "total": round(st.ms_total, 1),
            "b70_attn": round(st.ms_b70_attn, 1),
            "b70_moe": round(st.ms_b70_moe, 1),
            "metal": round(st.ms_metal, 1),
            "metal_gpu": round(st.ms_metal_gpu, 1),
            "nvme": round(st.ms_nvme, 1),
            "ple": round(st.ms_ple, 1),
            "lmhead": round(st.ms_lmhead, 1),
            "usb": round(st.ms_usb, 1),
            "mtp_draft": round(st.ms_mtp_draft, 1),
            "mtp_verify": round(st.ms_mtp_verify, 1),
            "mtp_rollback": round(st.ms_mtp_rollback, 1),
        },
    }


@app.get("/v1/models")
def models():
    return {
        "object": "list",
        "data": [{
            "id": MODEL_ID,
            "object": "model",
            "created": int(time.time()),
            "owned_by": "sybil-solutions",
            "max_model_len": srv.max_ctx,
        }],
    }


@app.post("/tokenize")
async def tokenize_ep(request: Request):
    body = await request.json()
    text = body.get("prompt")
    if text is None:
        text = body.get("content")
    if text is None:
        text = body.get("text", "")
    ids = srv.tok.encode(text, add_special_tokens=False).ids
    return {"tokens": ids, "count": len(ids)}


def _make_seed(seed: Optional[int]) -> int:
    if seed is not None:
        return int(seed) & 0xFFFFFFFFFFFFFFFF
    return (int(time.time_ns()) ^ (uuid.uuid4().int & 0xFFFFFFFFFFFFFFFF)) & 0xFFFFFFFFFFFFFFFF


async def _stream_chat_sse(req: GenRequest, http_req: Request, model: str, cmpl_id: str, created: int):
    in_think = req.starts_in_think
    seen_ids: List[int] = []
    emitted_think_len = 0
    emitted_content_len = 0
    content_start_idx = 0
    # First chunk with role
    yield f"data: {json.dumps({'id': cmpl_id, 'object': 'chat.completion.chunk', 'created': created, 'model': model, 'choices': [{'index': 0, 'delta': {'role': 'assistant'}, 'finish_reason': None}]})}\n\n"
    try:
        while True:
            if await http_req.is_disconnected():
                req.cancelled = True
                return
            try:
                tid = await asyncio.wait_for(req.async_q.get(), timeout=0.01)
            except asyncio.TimeoutError:
                continue
            if tid is None:
                break
            seen_ids.append(tid)
            full = srv.tok.decode(seen_ids, skip_special_tokens=False)
            if in_think:
                end_pos = full.find("</think>")
                if end_pos >= 0:
                    if end_pos > emitted_think_len:
                        piece = full[emitted_think_len:end_pos]
                        emitted_think_len = end_pos
                        yield f"data: {json.dumps({'id': cmpl_id, 'object': 'chat.completion.chunk', 'created': created, 'model': model, 'choices': [{'index': 0, 'delta': {'reasoning_content': piece}, 'finish_reason': None}]})}\n\n"
                    in_think = False
                    after = full[end_pos + len("</think>"):]
                    stripped = after.lstrip("\r\n ")
                    content_start_idx = len(full) - len(stripped)
                    emitted_content_len = content_start_idx
                    if not req.has_tools and len(full) > emitted_content_len:
                        piece = full[emitted_content_len:]
                        emitted_content_len = len(full)
                        yield f"data: {json.dumps({'id': cmpl_id, 'object': 'chat.completion.chunk', 'created': created, 'model': model, 'choices': [{'index': 0, 'delta': {'content': piece}, 'finish_reason': None}]})}\n\n"
                else:
                    safe_end = max(emitted_think_len, len(full) - 8)
                    if safe_end > emitted_think_len:
                        piece = full[emitted_think_len:safe_end]
                        emitted_think_len = safe_end
                        yield f"data: {json.dumps({'id': cmpl_id, 'object': 'chat.completion.chunk', 'created': created, 'model': model, 'choices': [{'index': 0, 'delta': {'reasoning_content': piece}, 'finish_reason': None}]})}\n\n"
            else:
                if not req.has_tools:
                    if len(full) > emitted_content_len:
                        piece = full[emitted_content_len:]
                        emitted_content_len = len(full)
                        yield f"data: {json.dumps({'id': cmpl_id, 'object': 'chat.completion.chunk', 'created': created, 'model': model, 'choices': [{'index': 0, 'delta': {'content': piece}, 'finish_reason': None}]})}\n\n"
        # Flush tail
        full = srv.tok.decode(seen_ids, skip_special_tokens=False)
        finish_reason = req.finish_reason
        if in_think:
            if len(full) > emitted_think_len:
                piece = full[emitted_think_len:]
                yield f"data: {json.dumps({'id': cmpl_id, 'object': 'chat.completion.chunk', 'created': created, 'model': model, 'choices': [{'index': 0, 'delta': {'reasoning_content': piece}, 'finish_reason': None}]})}\n\n"
        elif req.has_tools:
            tail_txt = full[content_start_idx:]
            calls, cleaned = parse_tool_calls(tail_txt)
            if cleaned:
                yield f"data: {json.dumps({'id': cmpl_id, 'object': 'chat.completion.chunk', 'created': created, 'model': model, 'choices': [{'index': 0, 'delta': {'content': cleaned}, 'finish_reason': None}]})}\n\n"
            if calls:
                tc_deltas = [{"index": i, **c} for i, c in enumerate(calls)]
                yield f"data: {json.dumps({'id': cmpl_id, 'object': 'chat.completion.chunk', 'created': created, 'model': model, 'choices': [{'index': 0, 'delta': {'tool_calls': tc_deltas}, 'finish_reason': None}]})}\n\n"
                finish_reason = "tool_calls"
        elif len(full) > emitted_content_len:
            piece = full[emitted_content_len:]
            yield f"data: {json.dumps({'id': cmpl_id, 'object': 'chat.completion.chunk', 'created': created, 'model': model, 'choices': [{'index': 0, 'delta': {'content': piece}, 'finish_reason': None}]})}\n\n"

        yield f"data: {json.dumps({'id': cmpl_id, 'object': 'chat.completion.chunk', 'created': created, 'model': model, 'choices': [{'index': 0, 'delta': {}, 'finish_reason': finish_reason}], 'usage': {'prompt_tokens': len(req.prompt_ids), 'completion_tokens': len(req.out_ids), 'total_tokens': len(req.prompt_ids) + len(req.out_ids)}})}\n\n"
        yield "data: [DONE]\n\n"
    finally:
        req.cancelled = True


@app.post("/v1/chat/completions")
async def chat_completions(req: ChatReq, http_request: Request):
    ctk = req.chat_template_kwargs or {}
    enable_thinking = bool(ctk.get("enable_thinking", True))
    reasoning_effort = req.reasoning_effort or ctk.get("reasoning_effort")
    prompt = srv.render_chat(req.messages, tools=req.tools, enable_thinking=enable_thinking, reasoning_effort=reasoning_effort)
    prompt_ids = srv.tok.encode(prompt, add_special_tokens=False).ids
    if len(prompt_ids) >= srv.max_ctx:
        return JSONResponse(status_code=400, content={"error": {"message": f"prompt ({len(prompt_ids)} tokens) exceeds max_ctx ({srv.max_ctx})", "type": "invalid_request_error"}})
    max_toks = req.max_completion_tokens or req.max_tokens or 4096
    max_toks = max(1, min(int(max_toks), max(1, srv.max_ctx - len(prompt_ids))))
    temp = float(req.temperature) if req.temperature is not None else 0.6
    top_p = float(req.top_p) if req.top_p is not None else 0.95
    top_k = int(req.top_k) if req.top_k is not None else 20
    starts_in_think = prompt.endswith("<think>\n")
    has_tools = bool(req.tools)

    loop = asyncio.get_running_loop()
    greq = GenRequest(
        prompt_ids=prompt_ids,
        max_tokens=max_toks,
        temperature=temp,
        top_p=top_p,
        top_k=top_k,
        seed=_make_seed(req.seed),
        starts_in_think=starts_in_think,
        has_tools=has_tools,
        async_q=asyncio.Queue() if req.stream else None,
        loop=loop if req.stream else None,
    )
    srv.submit(greq)

    cmpl_id = f"chatcmpl-{uuid.uuid4().hex[:12]}"
    created = int(time.time())
    if req.stream:
        return StreamingResponse(
            _stream_chat_sse(greq, http_request, req.model, cmpl_id, created),
            media_type="text/event-stream",
        )

    await asyncio.to_thread(greq.done_ev.wait)
    if greq.error:
        raise RuntimeError(greq.error)
    clean_ids = [i for i in greq.out_ids if i not in EOS_IDS]
    raw_text = srv.tok.decode(clean_ids, skip_special_tokens=False)
    reasoning, content = split_reasoning_and_content(raw_text, starts_in_think)
    tool_calls = []
    finish_reason = greq.finish_reason
    if has_tools:
        tool_calls, content = parse_tool_calls(content)
        if tool_calls:
            finish_reason = "tool_calls"

    msg: Dict[str, Any] = {"role": "assistant", "content": content}
    if reasoning:
        msg["reasoning_content"] = reasoning
    if tool_calls:
        msg["tool_calls"] = tool_calls

    dec_s = max(greq.t_end - greq.t_first_tok, 1e-6)
    pf_s = max(greq.ttft_ms / 1000.0, 1e-6)
    return {
        "id": cmpl_id,
        "object": "chat.completion",
        "created": created,
        "model": req.model,
        "choices": [{"index": 0, "message": msg, "finish_reason": finish_reason}],
        "usage": {
            "prompt_tokens": len(prompt_ids),
            "completion_tokens": len(greq.out_ids),
            "total_tokens": len(prompt_ids) + len(greq.out_ids),
        },
        "timings": {
            "ttft_ms": round(greq.ttft_ms, 1),
            "prefill_tok_s": round(len(prompt_ids) / pf_s, 2),
            "decode_tok_s": round((len(greq.out_ids) - 1) / dec_s, 2) if len(greq.out_ids) > 1 else 0.0,
        },
    }


async def _stream_comp_sse(req: GenRequest, http_req: Request, model: str, cmpl_id: str, created: int):
    seen_ids: List[int] = []
    emitted_len = 0
    try:
        while True:
            if await http_req.is_disconnected():
                req.cancelled = True
                return
            try:
                tid = await asyncio.wait_for(req.async_q.get(), timeout=0.01)
            except asyncio.TimeoutError:
                continue
            if tid is None:
                break
            seen_ids.append(tid)
            full = srv.tok.decode(seen_ids, skip_special_tokens=False)
            if len(full) > emitted_len:
                piece = full[emitted_len:]
                emitted_len = len(full)
                yield f"data: {json.dumps({'id': cmpl_id, 'object': 'text_completion', 'created': created, 'model': model, 'choices': [{'index': 0, 'text': piece, 'finish_reason': None}]})}\n\n"
        yield f"data: {json.dumps({'id': cmpl_id, 'object': 'text_completion', 'created': created, 'model': model, 'choices': [{'index': 0, 'text': '', 'finish_reason': req.finish_reason}]})}\n\n"
        yield "data: [DONE]\n\n"
    finally:
        req.cancelled = True


@app.post("/v1/completions")
async def completions(req: CompReq, http_request: Request):
    prompt_ids = srv.tok.encode(req.prompt, add_special_tokens=False).ids
    if len(prompt_ids) >= srv.max_ctx:
        return JSONResponse(status_code=400, content={"error": {"message": f"prompt ({len(prompt_ids)} tokens) exceeds max_ctx ({srv.max_ctx})", "type": "invalid_request_error"}})
    max_toks = req.max_tokens or 4096
    max_toks = max(1, min(int(max_toks), max(1, srv.max_ctx - len(prompt_ids))))
    temp = float(req.temperature) if req.temperature is not None else 0.6
    top_p = float(req.top_p) if req.top_p is not None else 0.95
    top_k = int(req.top_k) if req.top_k is not None else 20

    loop = asyncio.get_running_loop()
    greq = GenRequest(
        prompt_ids=prompt_ids,
        max_tokens=max_toks,
        temperature=temp,
        top_p=top_p,
        top_k=top_k,
        seed=_make_seed(req.seed),
        starts_in_think=False,
        has_tools=False,
        async_q=asyncio.Queue() if req.stream else None,
        loop=loop if req.stream else None,
    )
    srv.submit(greq)

    cmpl_id = f"cmpl-{uuid.uuid4().hex[:12]}"
    created = int(time.time())
    if req.stream:
        return StreamingResponse(
            _stream_comp_sse(greq, http_request, req.model, cmpl_id, created),
            media_type="text/event-stream",
        )

    await asyncio.to_thread(greq.done_ev.wait)
    if greq.error:
        raise RuntimeError(greq.error)
    clean_ids = [i for i in greq.out_ids if i not in EOS_IDS]
    text = srv.tok.decode(clean_ids, skip_special_tokens=False)
    dec_s = max(greq.t_end - greq.t_first_tok, 1e-6)
    pf_s = max(greq.ttft_ms / 1000.0, 1e-6)
    return {
        "id": cmpl_id,
        "object": "text_completion",
        "created": created,
        "model": req.model,
        "choices": [{"index": 0, "text": text, "finish_reason": greq.finish_reason}],
        "usage": {
            "prompt_tokens": len(prompt_ids),
            "completion_tokens": len(greq.out_ids),
            "total_tokens": len(prompt_ids) + len(greq.out_ids),
        },
        "timings": {
            "ttft_ms": round(greq.ttft_ms, 1),
            "prefill_tok_s": round(len(prompt_ids) / pf_s, 2),
            "decode_tok_s": round((len(greq.out_ids) - 1) / dec_s, 2) if len(greq.out_ids) > 1 else 0.0,
        },
    }


def main():
    global srv
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=8080)
    ap.add_argument("--model-dir", default="/Users/sero/models/qwen38fn")
    ap.add_argument("--b70-dir", default="/Users/sero/b70-qwen")
    ap.add_argument("--b70-experts", type=int, default=-1)
    ap.add_argument("--ram-slots", type=int, default=3800)
    ap.add_argument("--max-ctx", type=int, default=131072)
    ap.add_argument("--whole-layers", type=int, default=0)
    ap.add_argument("--mtp-k", type=int, default=3)
    ap.add_argument("--reasoning-effort", default="low", choices=["low", "medium", "xhigh"])
    args = ap.parse_args()
    srv = EngineServer(
        args.model_dir, args.b70_dir, args.b70_experts, args.ram_slots,
        args.max_ctx, args.whole_layers, args.mtp_k, args.reasoning_effort,
    )
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
