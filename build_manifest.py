"""Build compact binary manifest qwen38_manifest.bin for qwen38_engine.cpp.
Parses model.safetensors.index.json, all 9 shard headers, ngram_embedding.safetensors,
qwen_expert_prior.json, and b70_qwen_kernels.bin ZEBin ELF once (< 1 s).
"""
import argparse, glob, json, os, struct, sys
from pathlib import Path

def _yaml(text):
    lines = [(len(l) - len(l.lstrip(" ")), l.strip()) for l in text.splitlines() if l.strip() and l.strip() not in ("---", "...")]
    def scalar(s):
        s = s.strip()
        if s.startswith("[") and s.endswith("]"): return [scalar(x) for x in s[1:-1].split(",") if x.strip()]
        if s.startswith("'") and s.endswith("'"): return s[1:-1]
        if s in ("true", "false"): return s == "true"
        try: return int(s, 0)
        except ValueError: return s
    def block(i, ind):
        if lines[i][1].startswith("- "):
            out = []
            while i < len(lines) and lines[i][0] == ind and lines[i][1].startswith("- "):
                lines[i] = (ind + 2, lines[i][1][2:])
                item, i = block(i, ind + 2)
                out.append(item)
            return out, i
        out = {}
        while i < len(lines) and lines[i][0] == ind:
            k, _, v = lines[i][1].partition(":")
            i += 1
            if v.strip(): out[k] = scalar(v)
            elif i < len(lines) and (lines[i][0] > ind or (lines[i][0] == ind and lines[i][1].startswith("- "))):
                out[k], i = block(i, lines[i][0])
            else: out[k] = None
        return out, i
    return block(0, lines[0][0])[0]

class Kernel:
    def __init__(self, path, name):
        elf = Path(path).read_bytes()
        shoff = struct.unpack_from("<Q", elf, 0x28)[0]
        shentsize, shnum, shstrndx = struct.unpack_from("<HHH", elf, 0x3A)
        secs = [struct.unpack_from("<IIQQQQIIQQ", elf, shoff + i * shentsize) for i in range(shnum)]
        def nm(s, tab=secs[shstrndx]):
            return elf[tab[4] + s[0] : elf.index(0, tab[4] + s[0])].decode()
        sec = {nm(s): s for s in secs}
        def body(s): return elf[s[4] : s[4] + s[5]]
        isa = bytearray(body(sec[f".text.{name}"]))
        symtab, strtab = sec.get(".symtab"), sec.get(".strtab")
        if f".rel.text.{name}" in sec:
            rel = body(sec[f".rel.text.{name}"])
            for k in range(len(rel) // 16):
                off, info = struct.unpack_from("<QQ", rel, 16 * k)
                st_name = struct.unpack_from("<I", elf, symtab[4] + (info >> 32) * 24)[0]
                sym = elf[strtab[4] + st_name : elf.index(0, strtab[4] + st_name)].decode()
                if sym != "__INTEL_PATCH_CROSS_THREAD_OFFSET_OFF_R0":
                    raise NotImplementedError(f"relocation {sym}")
                struct.pack_into("<I", isa, off, 0)
        self.isa = bytes(isa)
        info = next(k for k in _yaml(body(sec[".ze_info"]).decode())["kernels"] if k["name"] == name)
        env = info["execution_env"]
        self.name, self.simd = name, env["simd_size"]
        self.inline_size = env.get("inline_data_payload_size", 0)
        self.skip = env.get("offset_to_skip_per_thread_data_load", 0)
        self.payload = info.get("payload_arguments", [])
        pt = info.get("per_thread_payload_arguments") or []
        self.local_channels = 0
        if pt:
            if len(pt) == 1 and pt[0].get("arg_type") == "packed_local_ids":
                self.local_channels = 0
            elif (len(pt) != 1 or pt[0].get("arg_type") != "local_id" or pt[0].get("offset") != 0
                  or pt[0].get("size") not in (64, 128, 192)):
                raise NotImplementedError(f"per-thread payload: {pt}")
            self.local_channels = pt[0]["size"] // 64
        self.ct_size = max((a["offset"] + a["size"] for a in self.payload), default=0)
        for k in ("has_stack_calls", "private_size", "spill_size"):
            if env.get(k):
                raise NotImplementedError(f"{name}: execution_env.{k} = {env[k]} not supported")

MODEL_DIR = os.environ.get("MODEL_DIR", "/Users/sero/models/qwen38fn")
B70_DIR   = os.environ.get("B70_DIR", os.path.dirname(os.path.abspath(__file__)))
ZEBIN_PATH = os.path.join(B70_DIR, "b70_qwen_kernels.bin")
BATCH_ZEBIN_PATH = os.path.join(B70_DIR, "b70_batch_kernels.bin")
PRIOR_PATH = os.path.join(B70_DIR, "qwen_expert_prior.json")
OUT_PATH   = os.path.join(B70_DIR, "qwen38_manifest.bin")

TYPE_MAP = {
    "global_id_offset": 0, "local_size": 1, "enqueued_local_size": 1,
    "num_work_groups": 2, "global_size": 3, "work_dimensions": 4,
    "arg_bypointer": 5, "arg_byvalue": 6, "const_base": 7,
}

KERNEL_NAMES = [
    "copy_u4",
    "exl3_had_in", "exl3_k4_splitk", "exl3_k6_splitk", "exl3_reduce_fwht",
    "moe_k4_had_gu", "moe_k4_gu_splitk", "moe_k4_swiglu_hadd", "moe_k4_down_splitk", "moe_k4_down_combine",
    "shared_swiglu_hadd",
    "f16_gemv_f32in", "f16_gemv_f16in",
    "gr_rmsnorm", "gr_silu_post", "gr_up_mix", "gr_apply",
    "gdn_conv_silu", "gdn_delta_norm_step",
    "qsa_norm_rope_kv", "qsa_decode_attn",
    "argmax_stage1", "argmax_stage2",
    "init_streams_from_sram", "pack_batchA_d2h",
    "qsa_norm_rope_kv_dyn", "qsa_decode_attn_dyn",
    "moe_k4_down_combine_dyn",
    "init_streams_and_ple", "ple_gate_norm", "ple_dilated_conv_add", "router_topk10_whole",
    "gr_up_mix_coal", "moe_k4_down_combine_apply_dyn",
    "f16_gemv_f32in_act", "moe_k4_hot_shared_combine", "add_cold_and_gr_apply",
]

BATCH_KERNEL_NAMES = [
    "init_streams_and_ple_batch", "pack_batchA_d2h_batch",
    "f16_gemm_f32in_act_batch", "f16_gemm_f16in_batch",
    "gr_rmsnorm_batch", "gr_up_mix_coal_batch", "gr_apply_batch",
    "ple_gate_norm_batch", "ple_dilated_conv_add_batch",
    "gdn_conv_silu_batch", "gdn_delta_norm_batch",
    "qsa_norm_rope_kv_batch", "qsa_idx_qk_update", "qsa_idx_pool_blocks",
    "qsa_idx_score_blocks", "qsa_idx_select_top512", "qsa_causal_attn_batch",
    "shared_swiglu_hadd_batch_blk",
    "moe_k4_had_gu_grp", "moe_k4_swiglu_hadd_grp", "moe_k4_combine_apply_grp_batch",
    "router_topk10_group_whole_batch",
    "mtp_pre_fc_norms", "mtp_add_eh",
    "argmax_stage1_batch", "argmax_stage2_batch",
    "exl3_had_in_row_batch", "exl3_k5_splitk_batch",
    "mtp_pre_fc_norms_shifted", "mtp_add_eh_batch",
    "qsa_kv_only_batch", "qsa_idx_k_only_batch",
    "ple_conv_replay_only", "gdn_conv_replay_batch", "gdn_delta_replay_batch",
    "f16_gemm_f32in_act_b4", "f16_gemm_f16in_b4", "gr_up_mix_coal_b4",
    "moe_k4_hot_shared_combine_grp_batch", "add_cold_and_gr_apply_batch",
    "gdn_delta_norm_batch_fast", "gdn_rmsnorm_gate_batch", "gdn_conv_silu_pf", "gdn_conv_state_save", "gdn_pre_norm_ab_pf",
    "init_streams_from_vram_batch", "gr_up_add_normed_f16", "gr_rmsnorm_f16_batch", "gr_up_add_normed_h16", "f16_gemm_f16in_act_b4", "router_topk10_pack",
    "xport8_pack_f16_to_q8", "xport8_unpack_add_gr_apply", "shared_gate_mul_init_y",
    "xport4_pack_f16_to_q4", "xport4_unpack_add_gr_apply",
    "moe_k4_had_gu_grp16", "moe_k4_swiglu_hadd_grp16", "moe_k4_accum_grp16_csr",
    "moe_k4_had_gu_grp64", "moe_k4_swiglu_hadd_grp64", "moe_k4_accum_grp64_csr",
    "qsa_norm_rope_kv_q8_batch", "qsa_kv_only_q8_batch", "qsa_causal_attn_q8_batch", "qsa_causal_attn_q8_gqa2",
    "qsa_causal_attn_q8_gqa4_dp4a", "qsa_causal_attn_q8_gqa4_dp4a_v2",
    "topk32_stage1_batch", "topk32_stage2_batch",
    "gr_apply_and_rmsnorm_f16", "xport4_unpack_apply_gr_norm_f16",
    "qsa_idx_select_top512_f16", "gather_emb_bf16_batch", "zero_u4",
    "qsa_idx_qk_update_ring", "qsa_idx_pool_blocks_ring", "qsa_idx_score_blocks_off",
    "qsa_idx_select_top512_fast",
    "ple_dilated_conv_add_multi", "gdn_conv_silu_multi", "gdn_delta_norm_multi",
    "qsa_norm_rope_kv_q8_multi", "qsa_causal_attn_q8_multi",
]

def main():
    global MODEL_DIR, B70_DIR, ZEBIN_PATH, BATCH_ZEBIN_PATH, PRIOR_PATH, OUT_PATH
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", default=MODEL_DIR)
    ap.add_argument("--b70-dir", default=B70_DIR)
    args = ap.parse_args()
    MODEL_DIR = os.path.abspath(args.model_dir)
    B70_DIR = os.path.abspath(args.b70_dir)
    ZEBIN_PATH = os.path.join(B70_DIR, "b70_qwen_kernels.bin")
    BATCH_ZEBIN_PATH = os.path.join(B70_DIR, "b70_batch_kernels.bin")
    PRIOR_PATH = os.path.join(B70_DIR, "qwen_expert_prior.json")
    OUT_PATH = os.path.join(B70_DIR, "qwen38_manifest.bin")
    idx = json.load(open(f"{MODEL_DIR}/model.safetensors.index.json"))["weight_map"]
    shard_files = sorted(glob.glob(f"{MODEL_DIR}/model-*.safetensors"))
    shard_files.append(f"{MODEL_DIR}/ngram_embedding.safetensors")
    shard_id = {os.path.basename(p): i for i, p in enumerate(shard_files)}
    hdrs = {}
    for p in shard_files:
        bn = os.path.basename(p)
        with open(p, "rb") as f:
            hl = struct.unpack("<Q", f.read(8))[0]
            hdrs[bn] = (8 + hl, json.loads(f.read(hl)))

    def loc(key, force_bn=None):
        bn = force_bn or idx[key]
        base, h = hdrs[bn]
        a, b = h[key]["data_offsets"]
        return (shard_id[bn], base + a, b - a)

    # Collect named non-expert tensors (name -> (shard_id, file_off, nbytes))
    named = {}
    def add(alias, key, force_bn=None):
        named[alias] = loc(key, force_bn)

    add("embed_tokens", "model.language_model.embed_tokens.weight")
    add("lm_head.trellis", "lm_head.trellis")
    add("lm_head.suh", "lm_head.suh")
    add("lm_head.svh", "lm_head.svh")
    add("final_hc.hc_norm", "model.language_model.hyper_connection_mixer.hc_norm.weight")
    add("final_hc.down", "model.language_model.hyper_connection_mixer.input_mix_weight_down.weight")
    add("final_hc.up", "model.language_model.hyper_connection_mixer.input_mix_weight_up.weight")

    # PLE tensors (before layer 1)
    pp = "model.language_model.layers.1.ple"
    for suf in ("conv1d.weight", "key_proj.weight", "value_proj.weight", "norm_conv.weight", "norm_key.weight", "norm_query.weight"):
        add(f"ple.{suf}", f"{pp}.{suf}")
    npfx = f"{pp}.ple_embedding.ngram_embedding"
    for suf in ("head_bias", "head_offsets", "head_vocab_sizes", "layer_multipliers", "trellis"):
        add(f"ngram.{suf}", f"{npfx}.{suf}", force_bn="ngram_embedding.safetensors")

    # All 48 layers dense tensors
    for l in range(48):
        lp = f"model.language_model.layers.{l}"
        for site in ("attn_hyper_connection", "mlp_hyper_connection"):
            add(f"L{l}.{site}.hc_norm", f"{lp}.{site}.hc_norm.weight")
            add(f"L{l}.{site}.down",    f"{lp}.{site}.input_mix_weight_down.weight")
            add(f"L{l}.{site}.up",      f"{lp}.{site}.input_mix_weight_up.weight")
            add(f"L{l}.{site}.inject",  f"{lp}.{site}.block_inject_weight.weight")
        if l % 4 != 3:
            # GDN layer
            for p in ("in_proj_qkv", "in_proj_z", "out_proj"):
                for s in ("trellis", "suh", "svh"):
                    add(f"L{l}.gdn.{p}.{s}", f"{lp}.linear_attn.{p}.{s}")
            for p in ("in_proj_a.weight", "in_proj_b.weight", "conv1d.weight", "A_log", "dt_bias", "norm.weight"):
                add(f"L{l}.gdn.{p}", f"{lp}.linear_attn.{p}")
        else:
            # QSA layer
            for p in ("q_proj", "k_proj", "v_proj", "o_proj"):
                for s in ("trellis", "suh", "svh"):
                    add(f"L{l}.qsa.{p}.{s}", f"{lp}.self_attn.{p}.{s}")
            add(f"L{l}.qsa.q_norm", f"{lp}.self_attn.q_norm.weight")
            add(f"L{l}.qsa.k_norm", f"{lp}.self_attn.k_norm.weight")
            # QSA Block-4 Sparse Indexer (for >2048 context!)
            for s in ("trellis", "suh", "svh"):
                add(f"L{l}.qsa.idx_qk.{s}", f"{lp}.self_attn.indexer.index_qk_proj.{s}")
            add(f"L{l}.qsa.idx_qln", f"{lp}.self_attn.indexer.q_layernorm.weight")
            add(f"L{l}.qsa.idx_kln", f"{lp}.self_attn.indexer.k_layernorm.weight")
        add(f"L{l}.router", f"{lp}.mlp.gate.weight")
        add(f"L{l}.shared_gate", f"{lp}.mlp.shared_expert_gate.weight")
        for p in ("gate_proj", "up_proj", "down_proj"):
            for s in ("trellis", "suh", "svh"):
                add(f"L{l}.shared.{p}.{s}", f"{lp}.mlp.shared_expert.{p}.{s}")

    # MTP layer (mtp.layers.0 + pre_fc_norms + K=5 fc_embedding/fc_hidden + final_hc + 512 routed experts!)
    if "mtp.pre_fc_norm_embedding.weight" in idx:
        add("mtp.pre_fc_norm_embedding", "mtp.pre_fc_norm_embedding.weight")
        add("mtp.pre_fc_norm_hidden",    "mtp.pre_fc_norm_hidden.weight")
        for fc in ("fc_embedding", "fc_hidden"):
            for s in ("trellis", "suh", "svh"):
                add(f"mtp.{fc}.{s}", f"mtp.{fc}.{s}")
        add("mtp.final_hc.hc_norm", "mtp.hyper_connection_mixer.hc_norm.weight")
        add("mtp.final_hc.down",    "mtp.hyper_connection_mixer.input_mix_weight_down.weight")
        add("mtp.final_hc.up",      "mtp.hyper_connection_mixer.input_mix_weight_up.weight")
        mp = "mtp.layers.0"
        for site in ("attn_hyper_connection", "mlp_hyper_connection"):
            add(f"mtp.L0.{site}.hc_norm", f"{mp}.{site}.hc_norm.weight")
            add(f"mtp.L0.{site}.down",    f"{mp}.{site}.input_mix_weight_down.weight")
            add(f"mtp.L0.{site}.up",      f"{mp}.{site}.input_mix_weight_up.weight")
            add(f"mtp.L0.{site}.inject",  f"{mp}.{site}.block_inject_weight.weight")
        for p in ("q_proj", "k_proj", "v_proj", "o_proj"):
            for s in ("trellis", "suh", "svh"):
                add(f"mtp.L0.qsa.{p}.{s}", f"{mp}.self_attn.{p}.{s}")
        add("mtp.L0.qsa.q_norm", f"{mp}.self_attn.q_norm.weight")
        add("mtp.L0.qsa.k_norm", f"{mp}.self_attn.k_norm.weight")
        for s in ("trellis", "suh", "svh"):
            add(f"mtp.L0.qsa.idx_qk.{s}", f"{mp}.self_attn.indexer.index_qk_proj.{s}")
        add("mtp.L0.qsa.idx_qln", f"{mp}.self_attn.indexer.q_layernorm.weight")
        add("mtp.L0.qsa.idx_kln", f"{mp}.self_attn.indexer.k_layernorm.weight")
        add("mtp.L0.router",      f"{mp}.mlp.gate.weight")
        add("mtp.L0.shared_gate", f"{mp}.mlp.shared_expert_gate.weight")
        for p in ("gate_proj", "up_proj", "down_proj"):
            for s in ("trellis", "suh", "svh"):
                add(f"mtp.L0.shared.{p}.{s}", f"{mp}.mlp.shared_expert.{p}.{s}")
        for e in range(512):
            sid, off, _ = loc(f"{mp}.mlp.experts.{e}.down_proj.suh")
            sid2, off2, nb2 = loc(f"{mp}.mlp.experts.{e}.up_proj.trellis")
            assert sid == sid2 and (off2 + nb2 - off) == 2476812, f"MTP expert {e} non-contiguous!"
            named[f"mtp.E{e}"] = (sid, off, 2476812)

    # All 24,576 routed experts: (shard_id, file_off) of contiguous 2,476,812-byte blob
    experts = []
    for l in range(48):
        for e in range(512):
            sid, off, _ = loc(f"model.language_model.layers.{l}.mlp.experts.{e}.down_proj.suh")
            experts.append((sid, off))
    assert len(experts) == 24576

    # Frequency-ranked prior order (list of 24,576 global expert indices l*512 + e)
    prior_keys = json.load(open(PRIOR_PATH))["keys"]
    seen = set()
    prior = []
    for k in prior_keys:
        if 0 <= k < 24576 and k not in seen:
            seen.add(k); prior.append(k)
    for k in range(24576):
        if k not in seen: prior.append(k)
    assert len(prior) == 24576

    # Parse ZEBin ELF (.data.const + all 23 kernels)
    elf = Path(ZEBIN_PATH).read_bytes()
    shoff, = struct.unpack_from("<Q", elf, 0x28)
    shentsize, shnum, shstrndx = struct.unpack_from("<HHH", elf, 0x3a)
    secs = [struct.unpack_from("<IIQQQQIIQQ", elf, shoff + i * shentsize) for i in range(shnum)]
    st = secs[shstrndx]
    nm = lambda s: elf[st[4]+s[0]:elf.index(0, st[4]+s[0])].decode()
    sec = {nm(s): s for s in secs}
    const_bytes = elf[sec[".data.const"][4]:sec[".data.const"][4]+sec[".data.const"][5]] if ".data.const" in sec else b""

    kernels_out = []
    for kname in KERNEL_NAMES:
        k = Kernel(ZEBIN_PATH, kname)
        pargs = []
        for a in k.payload:
            if a["arg_type"] in TYPE_MAP:
                pargs.append((TYPE_MAP[a["arg_type"]], a.get("arg_index", 0), a["offset"], a["size"], a.get("source_offset", 0)))
        kernels_out.append((kname, k.simd, k.inline_size, k.skip, k.local_channels, k.ct_size, pargs, k.isa))

    # Append Lever 8+9 batched OpenCL kernels (b70_batch_kernels.bin)
    if os.path.exists(BATCH_ZEBIN_PATH):
        for kname in BATCH_KERNEL_NAMES:
            k = Kernel(BATCH_ZEBIN_PATH, kname)
            pargs = []
            for a in k.payload:
                if a["arg_type"] in TYPE_MAP:
                    pargs.append((TYPE_MAP[a["arg_type"]], a.get("arg_index", 0), a["offset"], a["size"], a.get("source_offset", 0)))
            kernels_out.append((kname, k.simd, k.inline_size, k.skip, k.local_channels, k.ct_size, pargs, k.isa))

    # Append 6 zero-spill grf_count=128 Intel Xe2 ESIMD (dp4a + MUL16 + block_load) M=1 kernels
    # + 8 zero-spill grf_count=128 Xe2 XMX DPAS / Batched / K=5 MTP kernels!
    ESIMD_KERNELS = [
        ("esimd_had_in",          f"{B70_DIR}/esimd_bins128/_ZTS10EsimdHadIn.bin",         "_ZTS10EsimdHadIn"),
        ("esimd_k6_splitk",       f"{B70_DIR}/esimd_bins128/_ZTS17EsimdExl3K6SplitK.bin",  "_ZTS17EsimdExl3K6SplitK"),
        ("esimd_k4_splitk",       f"{B70_DIR}/esimd_bins128/_ZTS17EsimdExl3K4SplitK.bin",  "_ZTS17EsimdExl3K4SplitK"),
        ("esimd_reduce_fwht",     f"{B70_DIR}/esimd_bins128/_ZTS15EsimdReduceFwht.bin",    "_ZTS15EsimdReduceFwht"),
        ("esimd_moe_gu",          f"{B70_DIR}/esimd_bins128/_ZTS18EsimdMoeK4GuSplitK.bin", "_ZTS18EsimdMoeK4GuSplitK"),
        ("esimd_moe_down",        f"{B70_DIR}/esimd_bins128/_ZTS20EsimdMoeK4DownSplitK.bin","_ZTS20EsimdMoeK4DownSplitK"),
        ("esimd_had_in_batch",    f"{B70_DIR}/dpas_bins128/EsimdHadInBatch.bin",           "_ZTS15EsimdHadInBatch"),
        ("esimd_reduce_fwht_batch",f"{B70_DIR}/dpas_bins128/EsimdReduceFwhtBatch.bin",     "_ZTS20EsimdReduceFwhtBatch"),
        ("esimd_Dpas_k6",         f"{B70_DIR}/dpas_bins128/EsimdDpasK6MB4.bin",            "_ZTS14EsimdDpasK6MB4"),
        ("esimd_Dpas_k4",         f"{B70_DIR}/dpas_bins128/EsimdDpasK4MB4.bin",            "_ZTS14EsimdDpasK4MB4"),
        ("esimd_Dpas_k6_m8",      f"{B70_DIR}/dpas_bins128/EsimdDpasK6MB8.bin",            "_ZTS14EsimdDpasK6MB8"),
        ("esimd_Dpas_k4_m8",      f"{B70_DIR}/dpas_bins128/EsimdDpasK4MB8.bin",            "_ZTS14EsimdDpasK4MB8"),
        ("esimd_Dpas_k6_m16",     f"{B70_DIR}/dpas_bins128/EsimdDpasK6MB16.bin",           "_ZTS15EsimdDpasK6MB16"),
        ("esimd_Dpas_k4_m16",     f"{B70_DIR}/dpas_bins128/EsimdDpasK4MB16.bin",           "_ZTS15EsimdDpasK4MB16"),
        ("esimd_Dpas_k6_m64",     f"{B70_DIR}/dpas_bins128/EsimdDpasK6MB64.bin",           "_ZTS15EsimdDpasK6MB64"),
        ("esimd_Dpas_k4_m64",     f"{B70_DIR}/dpas_bins128/EsimdDpasK4MB64.bin",           "_ZTS15EsimdDpasK4MB64"),
        ("esimd_Dpas_k6_m32",     f"{B70_DIR}/dpas_bins128/EsimdDpasK6MB32.bin",           "_ZTS15EsimdDpasK6MB32"),
        ("esimd_Dpas_k5_m16",     f"{B70_DIR}/dpas_bins128/EsimdDpasK5MB16.bin",           "_ZTS15EsimdDpasK5MB16"),
        ("esimd_f16_gemm_dpas",   f"{B70_DIR}/dpas_bins128/EsimdF16GemmDpas.bin",          "_ZTS16EsimdF16GemmDpas"),
        ("esimd_f16_gemm_Dpas16", f"{B70_DIR}/dpas_bins128/EsimdF16GemmDpas16x32.bin",     "_ZTS21EsimdF16GemmDpas16x32"),
        ("esimd_f16_gemm_Dpas32", f"{B70_DIR}/dpas_bins128/EsimdF16GemmDpas32x32.bin",     "_ZTS21EsimdF16GemmDpas32x32"),
        ("esimd_f16_gemm_Dpas64", f"{B70_DIR}/dpas_bins128/EsimdF16GemmDpas64x16.bin",     "_ZTS21EsimdF16GemmDpas64x16"),
        ("esimd_reduce_act32",    f"{B70_DIR}/dpas_bins128/EsimdReduceAct32.bin",          "_ZTS16EsimdReduceAct32"),
        ("esimd_reduce_act16",    f"{B70_DIR}/dpas_bins128/EsimdReduceAct16.bin",          "_ZTS16EsimdReduceAct16"),
        ("esimd_gr_up_mix32",     f"{B70_DIR}/dpas_bins128/EsimdGrUpMixDpas32.bin",        "_ZTS18EsimdGrUpMixDpas32"),
        ("esimd_gdn_delta_pf",    f"{B70_DIR}/dpas_bins128/EsimdGdnDeltaPrefill.bin",      "_ZTS20EsimdGdnDeltaPrefill"),
        ("esimd_Dpas_k5",         f"{B70_DIR}/dpas_bins128/EsimdDpasK5MB4.bin",            "_ZTS14EsimdDpasK5MB4"),
        ("esimd_k5_splitk",       f"{B70_DIR}/dpas_bins128/EsimdExl3K5SplitK.bin",         "_ZTS17EsimdExl3K5SplitK"),
        ("esimd_Dpas_moe_gu",     f"{B70_DIR}/dpas_bins128/EsimdMoeDpasK4Gu.bin",          "_ZTS16EsimdMoeDpasK4Gu"),
        ("esimd_Dpas_moe_dn",     f"{B70_DIR}/dpas_bins128/EsimdMoeDpasK4Down.bin",        "_ZTS18EsimdMoeDpasK4Down"),
        ("esimd_Dpas_moe_gu16",   f"{B70_DIR}/dpas_bins128/EsimdMoeDpasK4GuMB16.bin",      "_ZTS20EsimdMoeDpasK4GuMB16"),
        ("esimd_Dpas_moe_dn16",   f"{B70_DIR}/dpas_bins128/EsimdMoeDpasK4DownMB16.bin",    "_ZTS22EsimdMoeDpasK4DownMB16"),
        ("esimd_Dpas_moe_gu64",   f"{B70_DIR}/dpas_bins128/EsimdMoeDpasK4GuMB64.bin",      "_ZTS20EsimdMoeDpasK4GuMB64"),
        ("esimd_Dpas_moe_dn64",   f"{B70_DIR}/dpas_bins128/EsimdMoeDpasK4DownMB64.bin",    "_ZTS22EsimdMoeDpasK4DownMB64"),
        ("esimd_f16_2d_Dpas32",   f"{B70_DIR}/dpas_bins128/EsimdF16Gemm2D32x32.bin",       "_ZTS19EsimdF16Gemm2D32x32"),
        ("esimd_f16_2d_Dpas64",   f"{B70_DIR}/dpas_bins128/EsimdF16Gemm2D64x16.bin",       "_ZTS19EsimdF16Gemm2D64x16"),
        ("esimd_reduce_silu_f16", f"{B70_DIR}/dpas_bins128/EsimdReduceSiluF16.bin",        "_ZTS18EsimdReduceSiluF16"),
        ("esimd_gr_up_2d_Dpas32", f"{B70_DIR}/dpas_bins128/EsimdGrUpMix2D32x16.bin",       "_ZTS19EsimdGrUpMix2D32x16"),
        ("esimd_gdn_delta_pf8",   f"{B70_DIR}/dpas_bins128/EsimdGdnDeltaPrefill8.bin",     "_ZTS21EsimdGdnDeltaPrefill8"),
        ("esimd_idx_score_Dpas16",f"{B70_DIR}/dpas_bins128/EsimdIdxScoreDpas16x16.bin",    "_ZTS22EsimdIdxScoreDpas16x16"),
        ("esimd_idx_score_Dpas8h4",f"{B70_DIR}/dpas_bins128/EsimdIdxScoreDpas8x16H4.bin",  "_ZTS23EsimdIdxScoreDpas8x16H4"),
        ("esimd_idx_score_Dpas8h4_f16",f"{B70_DIR}/dpas_bins128/EsimdIdxScoreDpas8x16H4F16.bin","_ZTS26EsimdIdxScoreDpas8x16H4F16"),
        ("esimd_gdn_delta_pf4f",  f"{B70_DIR}/dpas_bins128/EsimdGdnDeltaPrefill4Fast.bin", "_ZTS25EsimdGdnDeltaPrefill4Fast"),
        ("esimd_qsa_attn_gqa12_Dpas",f"{B70_DIR}/dpas_bins128/EsimdQsaAttnGqa12Dpas.bin",  "_ZTS21EsimdQsaAttnGqa12Dpas"),
        ("esimd_qsa_dpas_g2",     f"{B70_DIR}/dpas_bins128/EsimdQsaAttnGqa2DpasS8.bin",    "_ZTS22EsimdQsaAttnGqa2DpasS8"),
        ("esimd_qsa_dpas_g4",     f"{B70_DIR}/dpas_bins128/EsimdQsaAttnGqa4DpasS8.bin",    "_ZTS22EsimdQsaAttnGqa4DpasS8"),
    ]
    for alias, path, sym in ESIMD_KERNELS:
        if os.path.exists(path):
            k = Kernel(path, sym)
            pargs = []
            for a in k.payload:
                if a["arg_type"] in TYPE_MAP:
                    pargs.append((TYPE_MAP[a["arg_type"]], a.get("arg_index", 0), a["offset"], a["size"], a.get("source_offset", 0)))
            kernels_out.append((alias, k.simd, k.inline_size, k.skip, k.local_channels, k.ct_size, pargs, k.isa))

    # Write clean binary manifest!
    buf = bytearray()
    buf += struct.pack("<4sIIII", b"Q38M", 1, len(shard_files), len(named), len(kernels_out))
    for p in shard_files:
        pb = p.encode("utf-8")
        buf += struct.pack("<I", len(pb)) + pb
    for name, (sid, off, nb) in sorted(named.items()):
        nb_name = name.encode("utf-8")
        buf += struct.pack("<IIQQ", len(nb_name), sid, off, nb) + nb_name
    for sid, off in experts:
        buf += struct.pack("<IQ", sid, off)
    buf += struct.pack(f"<{len(prior)}I", *prior)
    buf += struct.pack("<I", len(const_bytes)) + const_bytes
    for kname, simd, insz, skip, lch, ctsz, pargs, isa in kernels_out:
        kb = kname.encode("utf-8")
        buf += struct.pack("<I", len(kb)) + kb
        buf += struct.pack("<IIIIIII", simd, insz, skip, lch, ctsz, len(pargs), len(isa))
        for at, ai, off, sz, soff in pargs:
            buf += struct.pack("<iiIII", at, ai, off, sz, soff)
        buf += isa

    Path(OUT_PATH).write_bytes(bytes(buf))
    print(f"Wrote {OUT_PATH}: {len(buf)/1024:.1f} KiB ({len(named)} dense tensors, {len(experts)} experts, {len(kernels_out)} B70 kernels, const={len(const_bytes)} B)")

if __name__ == "__main__":
    main()
