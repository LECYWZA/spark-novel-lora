#!/usr/bin/env python3
"""Checkpoint IO, dequantization and weight mapping for DeepSeek-V4.1-Flash-1214.

Checkpoint formats (verified on the 1214-abliterated export):
  * dense linears: F8_E4M3 weight [out, in] + F8_E8M0 `scale` [out/32, in/32]
    (block 32x32, value = 2**(e-127))
  * routed experts: I8 packed FP4 [out, in/2] + F8_E8M0 `scale` [out, in/32]
    (nibble order: low nibble = even index, high nibble = odd index; scale per 32)
  * Engram tables: F8_E4M3 [rows, 256] + F8_E8M0 [rows, 8] (kept FP8, mmap + row dequant)
  * everything else: BF16 / F32 as stored.

The transformers `deepseek_v41` implementation (PR #50919 branch) fuses the
experts into `mlp.experts.gate_up_proj` [E, 2*inter, hidden] and
`mlp.experts.down_proj` [E, hidden, inter]; this module performs that fusion
while dequantizing, so we never need the full model in memory at once.
"""
import json
import mmap
import os
import re
from collections import defaultdict

import numpy as np
import torch
from safetensors import safe_open

try:
    import watchdog
except Exception:  # standalone tools (CPU tests) may not have it
    watchdog = None


def _touch():
    if watchdog is not None:
        watchdog.touch()

FP4_TABLE = torch.tensor(
    [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
    dtype=torch.float32,
)


# ----------------------------------------------------------------------------
# index / raw tensor reading
# ----------------------------------------------------------------------------
def read_index(model_dir):
    idx = json.load(open(os.path.join(model_dir, "model.safetensors.index.json")))
    return idx["weight_map"]


_SHARD_CACHE = {}


def _open_shard(model_dir, filename):
    """Cached safetensors handle.  Opening a shard costs ~0.2-1s (parses the
    header); a layer has 2300+ tensors, so each shard must be opened once."""
    key = (model_dir, filename)
    sf = _SHARD_CACHE.get(key)
    if sf is None:
        backend = os.environ.get("V41_SAFE_OPEN_BACKEND", "pread")
        sf = safe_open(os.path.join(model_dir, filename), framework="pt", device="cpu", backend=backend)
        _SHARD_CACHE[key] = sf
    return sf


def read_tensor(model_dir, weight_map, name):
    fn = weight_map[name]
    return _open_shard(model_dir, fn).get_tensor(name)


def read_shard_header(model_dir, filename):
    path = os.path.join(model_dir, filename)
    with open(path, "rb") as f:
        n = int.from_bytes(f.read(8), "little")
        hdr = json.loads(f.read(n).decode("utf-8"))
    return hdr, 8 + n


class MmapTensor:
    """Row-addressable mmap of a raw tensor in a safetensors file (uint8 rows)."""

    def __init__(self, model_dir, weight_map, name, dtype_np=np.uint8):
        fn = weight_map[name]
        hdr, data_start = read_shard_header(model_dir, fn)
        meta = hdr[name]
        shape = meta["shape"]
        start, end = meta["data_offsets"]
        self.path = os.path.join(model_dir, fn)
        self.offset = data_start + start
        self.shape = tuple(shape)
        self.dtype_np = dtype_np
        self._mm = None

    def rows(self, ids):
        """ids: 1-D int64 numpy array -> fresh numpy array [len(ids), *shape[1:]]."""
        if self._mm is None:
            f = open(self.path, "rb")
            self._mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
            try:
                # row lookups are random over a ~100 GB table: disable readahead (a 128 KB
                # readahead would turn one 4 KB page fault into 32 pages of wasted IO)
                self._mm.madvise(mmap.MADV_RANDOM)
            except Exception:
                pass
            self._f = f
        mm = self._mm
        n = int(np.prod(self.shape[1:]))
        item = np.dtype(np.uint8).itemsize * n
        # numpy memmap view over the mmap buffer (no copy)
        arr = np.frombuffer(mm, dtype=np.uint8, count=int(np.prod(self.shape)), offset=self.offset)
        arr = arr.reshape(self.shape)
        return np.ascontiguousarray(arr[ids])


# ----------------------------------------------------------------------------
# dequantization
# ----------------------------------------------------------------------------
def e8m0_to_float(scale_u8: torch.Tensor) -> torch.Tensor:
    """F8_E8M0 (stored as raw bytes) -> float32 2**(e-127). Handles NaN=255 as 0."""
    e = scale_u8.view(torch.uint8).to(torch.int32)
    out = torch.ldexp(torch.ones(e.shape, dtype=torch.float32, device=e.device), e - 127)
    return torch.where(e == 255, torch.zeros_like(out), out)


def as_scale_bytes(scale: torch.Tensor) -> torch.Tensor:
    """Accept either a float8_e8m0fnu tensor or a uint8 tensor holding E8M0 bytes."""
    if scale.dtype == torch.uint8:
        return scale
    return scale.view(torch.uint8)


def dequant_fp8_dense(w_fp8: torch.Tensor, scale, block=(32, 32), out_dtype=torch.bfloat16):
    """F8_E4M3 [out,in] with E8M0 block scale [ceil(out/bo), ceil(in/bi)] -> bf16."""
    out, inn = w_fp8.shape
    w = w_fp8.to(torch.float32)
    s = e8m0_to_float(as_scale_bytes(scale))
    bo, bi = block
    s = s.repeat_interleave(bo, 0).repeat_interleave(bi, 1)[:out, :inn]
    return (w * s).to(out_dtype)


def unpack_fp4(w_packed: torch.Tensor) -> torch.Tensor:
    """I8 [..., out, in/2] -> float32 [..., out, in] (low nibble first)."""
    x = w_packed.view(torch.uint8)
    low = (x & 0x0F).to(torch.long)
    high = ((x >> 4) & 0x0F).to(torch.long)
    table = FP4_TABLE.to(device=x.device)
    return torch.stack([table[low], table[high]], dim=-1).flatten(-2)


def dequant_fp4_expert(w_packed: torch.Tensor, scale, out_dtype=torch.bfloat16):
    """I8 packed FP4 [..., out, in/2] + E8M0 [..., out, in/32] -> bf16 [..., out, in]."""
    vals = unpack_fp4(w_packed)  # [out, in] float32
    s = e8m0_to_float(as_scale_bytes(scale))
    s = s.repeat_interleave(32, -1)[..., : vals.shape[-1]]
    return (vals * s).to(out_dtype)


# ----------------------------------------------------------------------------
# checkpoint key -> transformers module parameter mapping
# ----------------------------------------------------------------------------
# Layer-local renames from the checkpoint names to the transformers
# `DeepseekV41DecoderLayer` parameter names.  Order matters.
_RENAMES = [
    (r"^attn\.attn_sink$", "self_attn.sinks"),
    (r"^attn\.kv_norm\.", "self_attn.kv_norm."),
    (r"^attn\.q_norm\.", "self_attn.q_a_norm."),
    (r"^attn\.wq_a\.", "self_attn.q_a_proj."),
    (r"^attn\.wq_b\.", "self_attn.q_b_proj."),
    (r"^attn\.wkv\.", "self_attn.kv_proj."),
    (r"^attn\.wo_a\.", "self_attn.o_a_proj."),
    (r"^attn\.wo_b\.", "self_attn.o_b_proj."),
    (r"^attn\.compressor\.norm\.", "self_attn.compressor.kv_norm."),
    (r"^attn\.compressor\.wkv\.", "self_attn.compressor.kv_proj."),
    (r"^attn\.compressor\.wgate\.", "self_attn.compressor.gate_proj."),
    (r"^attn\.indexer\.wq_b\.", "self_attn.indexer.q_b_proj."),
    (r"^attn\.indexer\.wk\.", "self_attn.indexer.k_proj."),
    (r"^attn\.indexer\.k_norm\.", "self_attn.indexer.k_norm."),
    (r"^attn\.indexer\.weights_proj\.", "self_attn.indexer.selector.weights_proj."),
    (r"^attn_norm\.", "input_layernorm."),
    (r"^ffn_norm\.", "post_attention_layernorm."),
    (r"^hc_attn_fn$", "attn_hc.fn"),
    (r"^hc_attn_base$", "attn_hc.base"),
    (r"^hc_attn_scale$", "attn_hc.scale"),
    (r"^hc_ffn_fn$", "ffn_hc.fn"),
    (r"^hc_ffn_base$", "ffn_hc.base"),
    (r"^hc_ffn_scale$", "ffn_hc.scale"),
    (r"^ffn\.gate\.bias_vl$", "mlp.gate.e_score_correction_bias_vl"),
    (r"^ffn\.gate\.bias$", "mlp.gate.e_score_correction_bias"),
    (r"^ffn\.gate\.weight$", "mlp.gate.weight"),
    (r"^ffn\.shared_experts\.w1\.", "mlp.shared_experts.gate_proj."),
    (r"^ffn\.shared_experts\.w2\.", "mlp.shared_experts.down_proj."),
    (r"^ffn\.shared_experts\.w3\.", "mlp.shared_experts.up_proj."),
    (r"^engram\.embed\.", "ple.ngram_embedding."),
    (r"^engram\.wkv\.", "ple.kv_proj."),
    (r"^engram\.q_weight$", "ple.q_weight"),
    (r"^engram\.k_weight$", "ple.k_weight"),
]
_RENAMES = [(re.compile(p), r) for p, r in _RENAMES]

# target params that must be float32 even if the checkpoint has them in another dtype
_FORCE_F32 = re.compile(r"^(attn_hc\.|ffn_hc\.|self_attn\.sinks$)")

_EXPERT_RE = re.compile(r"^ffn\.experts\.(\d+)\.(w1|w2|w3)\.(weight|scale)$")

# Target parameters expected for a layer with the given attention features.
BASE_TARGETS = [
    "self_attn.sinks",
    "self_attn.q_a_proj.weight",
    "self_attn.q_a_norm.weight",
    "self_attn.q_b_proj.weight",
    "self_attn.kv_proj.weight",
    "self_attn.kv_norm.weight",
    "self_attn.o_a_proj.weight",
    "self_attn.o_b_proj.weight",
    "mlp.gate.weight",
    "mlp.gate.e_score_correction_bias",
    "mlp.gate.e_score_correction_bias_vl",
    "mlp.experts.gate_up_proj",
    "mlp.experts.down_proj",
    "mlp.shared_experts.gate_proj.weight",
    "mlp.shared_experts.up_proj.weight",
    "mlp.shared_experts.down_proj.weight",
    "input_layernorm.weight",
    "post_attention_layernorm.weight",
    "attn_hc.fn",
    "attn_hc.base",
    "attn_hc.scale",
    "ffn_hc.fn",
    "ffn_hc.base",
    "ffn_hc.scale",
]


def map_layer_source_key(local_key):
    """Map a checkpoint layer-local key to (kind, target) where kind is 'rename' or 'expert'."""
    m = _EXPERT_RE.match(local_key)
    if m:
        return "expert", (int(m.group(1)), m.group(2), m.group(3))
    for pat, repl in _RENAMES:
        if pat.search(local_key):
            return "rename", pat.sub(repl, local_key)
    return None, local_key


def split_scale_target(target):
    """'xxx.weight' -> ('xxx', 'weight') etc."""
    if target.endswith(".weight"):
        return target[: -len(".weight")]
    return target


def plan_layer(layer_idx, weight_map, meta_keys):
    """Work out how to build every target parameter of `layer_idx`.

    meta_keys: set of target parameter names (without the layer prefix) that the
    transformers module needs.  Returns dict target -> spec describing sources.
    Raises if a target cannot be built.
    """
    prefix = f"layers.{layer_idx}."
    all_local = {}
    for k in weight_map:
        if k.startswith(prefix):
            all_local[k[len(prefix):]] = k
    local = {lk: full for lk, full in all_local.items() if not _EXPERT_RE.match(lk)}
    renamed = {}
    for lk, full in local.items():
        kind, target = map_layer_source_key(lk)
        if kind != "rename":
            raise ValueError(f"unmapped checkpoint key {full}")
        renamed.setdefault(target, full)

    specs = {}
    for tgt in sorted(meta_keys):
        if tgt == "mlp.experts.gate_up_proj" or tgt == "mlp.experts.down_proj":
            continue
        base = split_scale_target(tgt)
        # quantized dense: weight + .scale
        if tgt.endswith(".weight") and (base + ".scale") in renamed:
            specs[tgt] = {"kind": "fp8", "w": renamed[tgt], "s": renamed[base + ".scale"]}
        elif tgt in renamed:
            specs[tgt] = {"kind": "raw", "src": renamed[tgt]}
        else:
            # try weight_scale_inv style names (not expected for 1214)
            raise ValueError(f"layer {layer_idx}: no source for target {tgt}")

    # experts
    exp_w = defaultdict(dict)
    for lk, full in all_local.items():
        m = _EXPERT_RE.match(lk)
        if m:
            exp_w[int(m.group(1))][m.group(2) + "." + m.group(3)] = full
    if exp_w:
        n = len(exp_w)
        for i in range(n):
            assert set(exp_w[i]) == {"w1.weight", "w1.scale", "w2.weight", "w2.scale", "w3.weight", "w3.scale"}, (layer_idx, i, exp_w[i].keys())
        specs["mlp.experts.gate_up_proj"] = {"kind": "experts_gate_up", "experts": [exp_w[i] for i in range(n)]}
        specs["mlp.experts.down_proj"] = {"kind": "experts_down", "experts": [exp_w[i] for i in range(n)]}
    return specs


def load_layer_tensors(model_dir, weight_map, layer_idx, meta_keys, device="cuda", expert_batch_log=True):
    """Materialize all weights of one decoder layer in bf16/f32 on `device`.

    Returns dict target_name -> tensor.  All source tensors are read from `model_dir`.
    """
    import time as _time
    _touch()
    t_start = _time.time()
    specs = plan_layer(layer_idx, weight_map, meta_keys)
    out = {}

    def _read(name):
        t = read_tensor(model_dir, weight_map, name)
        if os.environ.get("V41_READ_CLONE", "0") == "1":
            t = t.clone()
        return t

    # dense / raw first
    load_log = os.environ.get("V41_LOAD_LOG", "0") == "1"
    for tgt, spec in specs.items():
        _touch()
        if load_log:
            print(f"    layer {layer_idx} dense {spec['kind']} {tgt}", flush=True)
        if spec["kind"] == "fp8":
            w = _read(spec["w"])
            if load_log:
                print(f"    layer {layer_idx} read-w {tgt}", flush=True)
            w = w.to(device)
            if load_log:
                print(f"    layer {layer_idx} h2d-w {tgt}", flush=True)
            s = _read(spec["s"])
            if load_log:
                print(f"    layer {layer_idx} read-s {tgt}", flush=True)
            s = s.to(device)
            t = dequant_fp8_dense(w, s)
            del w, s
        elif spec["kind"] == "raw":
            t = _read(spec["src"]).to(device)
        elif spec["kind"] == "experts_gate_up":
            exps = spec["experts"]
            e0 = exps[0]
            w1 = _read(e0["w1.weight"])
            n_exp = len(exps)
            inter = w1.shape[0]
            hidden = w1.shape[1] * 2
            del w1
            gu = torch.empty((n_exp, 2 * inter, hidden), dtype=torch.bfloat16, device=device)
            # Chunk experts so the fp4 unpack/dequant runs as a few big tensor ops
            # instead of ~4k tiny Python-level launches (measured ~69s/layer vs
            # ~15s/layer with chunk=16; the GPU was mostly idle in the old loop).
            chunk = max(1, int(os.environ.get("V41_EXPERT_CHUNK", "16")))
            for s0 in range(0, n_exp, chunk):
                _touch()
                ed = exps[s0:s0 + chunk]
                w1b = torch.stack([_read(e["w1.weight"]) for e in ed]).to(device)
                s1b = torch.stack([_read(e["w1.scale"]) for e in ed]).to(device)
                w3b = torch.stack([_read(e["w3.weight"]) for e in ed]).to(device)
                s3b = torch.stack([_read(e["w3.scale"]) for e in ed]).to(device)
                a = dequant_fp4_expert(w1b, s1b)
                b = dequant_fp4_expert(w3b, s3b)
                gu[s0:s0 + len(ed), :inter] = a
                gu[s0:s0 + len(ed), inter:] = b
                del a, b, w1b, w3b, s1b, s3b
                if expert_batch_log:
                    print(f"    layer {layer_idx} gate_up {min(s0 + chunk, n_exp)}/{n_exp}", flush=True)
            t = gu
            del gu
        elif spec["kind"] == "experts_down":
            exps = spec["experts"]
            e0 = exps[0]
            w2 = _read(e0["w2.weight"])
            n_exp = len(exps)
            hidden = w2.shape[0]
            inter = w2.shape[1] * 2
            del w2
            dn = torch.empty((n_exp, hidden, inter), dtype=torch.bfloat16, device=device)
            chunk = max(1, int(os.environ.get("V41_EXPERT_CHUNK", "16")))
            for s0 in range(0, n_exp, chunk):
                _touch()
                ed = exps[s0:s0 + chunk]
                w2b = torch.stack([_read(e["w2.weight"]) for e in ed]).to(device)
                s2b = torch.stack([_read(e["w2.scale"]) for e in ed]).to(device)
                dn[s0:s0 + len(ed)] = dequant_fp4_expert(w2b, s2b)
                del w2b, s2b
                if expert_batch_log:
                    print(f"    layer {layer_idx} down {min(s0 + chunk, n_exp)}/{n_exp}", flush=True)
            t = dn
            del dn
        else:
            raise ValueError(spec["kind"])
        if _FORCE_F32.match(tgt):
            t = t.to(torch.float32) if t.dtype != torch.float32 else t
        out[tgt] = t
        del t
    if expert_batch_log:
        print(f"    layer {layer_idx}: loaded {len(out)} tensors in {_time.time()-t_start:.1f}s", flush=True)
    if os.environ.get("V41_DROP_SHARD_CACHE", "1") != "0":
        try:
            drop_shard_cache(model_dir, layer_source_files(weight_map, layer_idx, meta_keys))
        except Exception:
            pass
    return out


def drop_shard_cache(model_dir, files):
    """Close safetensors handles and drop this layer's shard pages from the page cache.

    pread avoids the mmap-H2D stall, but its reads still populate the page cache
    (~7.4GB per layer); on a 128GB Spark that pushed suffix (3 layers ~81GB GPU)
    into OOM.  fadvise(DONTNEED) keeps the cache small.
    """
    for fn in files:
        _SHARD_CACHE.pop((model_dir, fn), None)
    for fn in files:
        p = os.path.join(model_dir, fn)
        try:
            fd = os.open(p, os.O_RDONLY)
            try:
                os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
            finally:
                os.close(fd)
        except Exception:
            pass


def close_shard_cache():
    """Drop every cached safetensors handle so its mmap/file pages can be reclaimed."""
    global _SHARD_CACHE
    _SHARD_CACHE.clear()


def layer_source_files(weight_map, layer_idx, meta_keys):
    """Shard files that `load_layer_tensors` will read for this layer (engram table excluded)."""
    specs = plan_layer(layer_idx, weight_map, meta_keys)
    files = set()
    for spec in specs.values():
        kind = spec["kind"]
        if kind == "fp8":
            files.add(weight_map[spec["w"]])
            files.add(weight_map[spec["s"]])
        elif kind == "raw":
            files.add(weight_map[spec["src"]])
        elif kind == "experts_gate_up":
            for e in spec["experts"]:
                for k in ("w1.weight", "w1.scale", "w3.weight", "w3.scale"):
                    files.add(weight_map[e[k]])
        elif kind == "experts_down":
            for e in spec["experts"]:
                for k in ("w2.weight", "w2.scale"):
                    files.add(weight_map[e[k]])
    return sorted(files)


def prewarm_files(model_dir, files, chunk=32 << 20):
    """Sequentially read shard files once to pull them into the page cache.

    Cold random-ish safetensors reads on the GB10 NVMe were taking 100-450s per
    layer (7.4 GB); a warm page cache loads the same layer in ~6s.  Prewarming
    per layer turns that into a straight sequential read plus the fast load.
    """
    import time as _time
    t0 = _time.time()
    total = 0
    for fn in files:
        p = os.path.join(model_dir, fn)
        with open(p, "rb") as f:
            while True:
                b = f.read(chunk)
                if not b:
                    break
                total += len(b)
    return total, _time.time() - t0


# ----------------------------------------------------------------------------
# top-level weights (embed / head / norm) and Engram tables
# ----------------------------------------------------------------------------
def load_top_tensor(model_dir, weight_map, ckpt_name, device="cuda", out_dtype=None):
    t = read_tensor(model_dir, weight_map, ckpt_name).to(device)
    if out_dtype is not None and t.dtype != out_dtype:
        t = t.to(out_dtype)
    return t


class EngramTable:
    """FP8 Engram table kept mmap'd; row lookups dequantize on the fly."""

    def __init__(self, model_dir, weight_map, layer_idx):
        self.w = MmapTensor(model_dir, weight_map, f"layers.{layer_idx}.engram.embed.weight")
        self.s = MmapTensor(model_dir, weight_map, f"layers.{layer_idx}.engram.embed.scale")
        self.rows_total = self.w.shape[0]

    def lookup_bytes(self, ids_np, chunk=65536):
        """ids_np: int64 numpy array (any shape) -> (weights uint8 [N,256], scales uint8 [N,8])."""
        flat = ids_np.reshape(-1).astype(np.int64)
        n = flat.shape[0]
        out_w = np.empty((n, self.w.shape[1]), dtype=np.uint8)
        out_s = np.empty((n, self.s.shape[1]), dtype=np.uint8)
        for i in range(0, n, chunk):
            j = min(n, i + chunk)
            out_w[i:j] = self.w.rows(flat[i:j])
            out_s[i:j] = self.s.rows(flat[i:j])
        return out_w, out_s


def dequant_engram_rows(w_u8: np.ndarray, s_u8: np.ndarray, device="cuda", out_dtype=torch.bfloat16):
    """uint8 [N,256] (F8_E4M3) + uint8 [N,8] (E8M0) -> bf16 [N,256] on device."""
    w = torch.from_numpy(w_u8).to(device).view(torch.float8_e4m3fn).to(torch.float32)
    s = torch.from_numpy(s_u8).to(device).to(torch.int32)
    sf = torch.ldexp(torch.ones(s.shape, dtype=torch.float32, device=device), s - 127)
    sf = sf.repeat_interleave(32, 1)
    return (w * sf).to(out_dtype)


if __name__ == "__main__":
    import sys
    model_dir = sys.argv[1] if len(sys.argv) > 1 else os.environ.get("V41_MODEL_DIR", "/models/DeepSeek-V4.1-Flash-1214-Abliterated")
    wm = read_index(model_dir)
    print("index keys:", len(wm))
    for layer in (0, 1, 2, 20, 30, 32, 39):
        ks = [k for k in wm if k.startswith(f"layers.{layer}.") and ".experts." not in k]
        print(f"layer {layer}: {len(ks)} non-expert ckpt keys")
