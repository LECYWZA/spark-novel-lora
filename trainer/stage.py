#!/usr/bin/env python3
"""A pipeline stage of DeepSeek-V4.1-Flash-1214: holds a layer range in BF16 and
can run forward (and backward for the trainable suffix stages) over it.

The model code is the `deepseek_v41` implementation from the transformers PR
#50919 branch (installed under PYTHONPATH).  We build it on the `meta` device and
materialize only the layers of this stage from the FP8/FP4 checkpoint, which is
what makes the 40-layer model fit on 4x 128 GB Sparks.
"""
import math
import os
import sys
import time
import types

import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import v41_io
import watchdog

LORA_TARGET_PATHS = [
    "self_attn.q_a_proj",
    "self_attn.kv_proj",
    "self_attn.q_b_proj",
    "self_attn.o_b_proj",
    "mlp.shared_experts.down_proj",
]


class EngramModule(nn.Module):
    """Row-mmap FP8 Engram table with on-the-fly dequantization of looked-up rows."""

    def __init__(self, model_dir, weight_map, layer_idx, device, precomputed_only=False):
        super().__init__()
        self.table = None if precomputed_only else v41_io.EngramTable(model_dir, weight_map, layer_idx)
        self.device = device
        self.weight = torch.empty(1, device=device)  # PLE code only reads .device from it
        self._calls = 0
        self._precomputed = None

    def set_precomputed(self, rows):
        self._precomputed = rows
        return self

    def forward(self, ids):
        if self._precomputed is not None:
            return self._precomputed
        shape = tuple(ids.shape)
        ids_np = ids.detach().to("cpu").numpy()
        w, s = self.table.lookup_bytes(ids_np)
        self._calls += 1
        out = v41_io.dequant_engram_rows(w, s, device=self.device, out_dtype=torch.bfloat16)
        return out.reshape(*shape, out.shape[-1])


def _rebuild_rotary(module, tcfg, device):
    """Replace every DeepseekV41RotaryEmbedding in the module tree with a fresh instance on
    `device`.  Their inv_freq buffers are non-persistent, so a meta-built model keeps them
    on meta (-> 'Cannot copy out of meta tensor'); rebuilding the top-level lm.rotary_emb
    alone is not enough because each compressor owns its own rotary_emb."""
    from transformers.models.deepseek_v41.modeling_deepseek_v41 import DeepseekV41RotaryEmbedding
    n = 0
    for name, child in list(module.named_children()):
        if isinstance(child, DeepseekV41RotaryEmbedding):
            setattr(module, name, DeepseekV41RotaryEmbedding(tcfg).to(device))
            n += 1
        else:
            n += _rebuild_rotary(child, tcfg, device)
    return n


def _set_param_or_buffer(parent, name, tensor):
    if name in parent._parameters:
        parent._parameters[name] = nn.Parameter(tensor, requires_grad=False)
    elif name in parent._buffers:
        parent._buffers[name] = tensor
    else:
        raise KeyError(f"{type(parent).__name__} has no parameter/buffer {name} (params={list(parent._parameters)}, buffers={list(parent._buffers)})")


def _assign_path(root, path, tensor):
    parts = path.split(".")
    parent = root
    for p in parts[:-1]:
        parent = getattr(parent, p)
    _set_param_or_buffer(parent, parts[-1], tensor)


class Stage:
    def __init__(self, model_dir, layers, device="cuda", has_embed=False, has_head=False,
                 engram_layers=(), tok_map_path=None, verbose=True,
                 random_init=False, config_override=None, engram_precomputed_dir=None,
                 prewarm=False, attn_impl="eager", grad_ckpt=False):
        self.model_dir = model_dir
        self.layers = list(layers)
        self.device = device
        self.has_embed = has_embed
        self.has_head = has_head
        self.engram_layers = set(engram_layers)
        self.tok_map_path = tok_map_path
        self.verbose = verbose
        self.random_init = random_init
        self.config_override = config_override
        self.engram_precomputed_dir = engram_precomputed_dir
        self.engram_modules = {}
        self.lora_params = []  # list of (name, param)
        self.lora_modules = []
        self._hasher_present = False
        self.prewarm = prewarm and os.environ.get("V41_PREWARM", "0") == "1"
        self.attn_impl = attn_impl or "eager"
        self.grad_ckpt = bool(grad_ckpt)
        self.build()

    def log(self, *a):
        watchdog.touch()
        if self.verbose:
            print(*a, flush=True)

    # ------------------------------------------------------------------ build
    def build(self):
        from transformers import AutoConfig, AutoModelForCausalLM
        from transformers.models.deepseek_v41.modeling_deepseek_v41 import (
            DeepseekV41RotaryEmbedding,
            DeepseekV41NGramHasher,
            build_ngram_token_map,
        )

        t0 = time.time()
        if self.config_override is not None:
            self.cfg = self.config_override
        else:
            self.cfg = AutoConfig.from_pretrained(self.model_dir)
        self.tcfg = self.cfg.text_config
        self.tcfg._attn_implementation = self.attn_impl
        self.cfg._attn_implementation = self.attn_impl
        self.tcfg._attn_implementation = self.attn_impl
        with torch.device("meta"):
            model = AutoModelForCausalLM.from_config(self.cfg)
        lm = model.model.language_model
        self.model = model
        self.lm = lm
        self.wm = v41_io.read_index(self.model_dir) if (self.model_dir and not self.random_init) else {}
        # with precomputed engram rows neither the hasher nor the FP8 table is needed
        self._hasher_present = bool(self.tcfg.ple_layer_ids) and not self.engram_precomputed_dir

        # small real modules (rotary + ngram hasher) on the device: ALL rotary modules
        # (top-level + every layer compressor) must be rebuilt off meta
        nrot = _rebuild_rotary(lm, self.tcfg, self.device)
        self.log(f"[stage] rebuilt {nrot} rotary modules on {self.device}")
        if self._hasher_present:
            hasher = DeepseekV41NGramHasher(self.tcfg)
            if self.tcfg.ngram_compressed_vocab_size == self.tcfg.vocab_size:
                token_map = torch.arange(self.tcfg.vocab_size)
            else:
                tm_path = self.tok_map_path
                if tm_path is None:
                    tm_path = os.path.join(os.path.dirname(self.model_dir.rstrip("/")), "token_map.pt")
                if os.path.exists(tm_path):
                    token_map = torch.load(tm_path, map_location="cpu")
                else:
                    from transformers import AutoTokenizer
                    tokenizer = AutoTokenizer.from_pretrained(self.model_dir)
                    token_map = build_ngram_token_map(tokenizer)
                    torch.save(token_map, tm_path)
            hasher._buffers["token_map"] = token_map.to(self.device)
            lm.ngram_hasher = hasher.to(self.device)
        else:
            lm.ngram_hasher = None
        self.log(f"[stage] config/meta ready in {time.time()-t0:.1f}s")

        if self.random_init:
            model.to_empty(device=self.device)
            _rebuild_rotary(lm, self.tcfg, self.device)
            if self._hasher_present:
                hasher = DeepseekV41NGramHasher(self.tcfg)
                hasher._buffers["token_map"] = token_map.to(self.device)
                lm.ngram_hasher = hasher.to(self.device)
            with torch.no_grad():
                for n, p in model.named_parameters():
                    p.normal_(0, 0.02)
                for n, b in model.named_buffers():
                    if "e_score_correction_bias" in n:
                        b.zero_()
            self.log(f"[stage] random-init model ready on {self.device} in {time.time()-t0:.1f}s")
            return

        # layers
        for li in self.layers:
            watchdog.touch()
            self.log(f"[stage] layer {li} loading ...")
            t1 = time.time()
            meta_keys = set(lm.layers[li].state_dict().keys())
            meta_keys.discard("ple.ngram_embedding.weight")
            if self.prewarm:
                try:
                    files = v41_io.layer_source_files(self.wm, li, meta_keys)
                    nbytes, psec = v41_io.prewarm_files(self.model_dir, files)
                    self.log(f"[stage] layer {li} prewarm {nbytes/1e9:.1f}GB in {psec:.1f}s")
                    t1 = time.time()   # report pure load time after prewarm
                except Exception as e:  # prewarm is an optimization only
                    self.log(f"[stage] layer {li} prewarm skipped: {e!r}")
            tensors = v41_io.load_layer_tensors(self.model_dir, self.wm, li, meta_keys,
                                                device=self.device,
                                                expert_batch_log=os.environ.get("V41_EXPERT_LOG", "0") == "1")
            watchdog.touch()
            for tgt, t in tensors.items():
                _assign_path(lm.layers[li], tgt, t)
            del tensors
            if li in self.engram_layers:
                mod = EngramModule(self.model_dir, self.wm, li, self.device,
                                   precomputed_only=bool(self.engram_precomputed_dir))
                self.engram_modules[li] = mod
                lm.layers[li].ple.ngram_embedding = mod
            if os.environ.get("V41_CLOSE_SHARDS", "0") == "1":
                v41_io.close_shard_cache()
            # verify no meta tensors left
            for n, p in lm.layers[li].named_parameters():
                if p.device.type == "meta":
                    raise RuntimeError(f"layer {li} param {n} still on meta")
            self.log(f"[stage] layer {li} materialized in {time.time()-t1:.1f}s")

        if self.has_embed:
            t = v41_io.load_top_tensor(self.model_dir, self.wm, "embed.weight", self.device, torch.bfloat16)
            lm.embed_tokens._parameters["weight"] = nn.Parameter(t, requires_grad=False)
            self.log(f"[stage] embed materialized {tuple(t.shape)}")
        if self.has_head:
            t = v41_io.load_top_tensor(self.model_dir, self.wm, "norm.weight", self.device, torch.bfloat16)
            lm.norm._parameters["weight"] = nn.Parameter(t, requires_grad=False)
            h = v41_io.load_top_tensor(self.model_dir, self.wm, "head.weight", self.device, torch.bfloat16)
            model.lm_head._parameters["weight"] = nn.Parameter(h, requires_grad=False)
            self.log(f"[stage] norm+head materialized {tuple(h.shape)}")
        torch.cuda.empty_cache()
        self.log(f"[stage] built layers {self.layers} in {time.time()-t0:.1f}s")

    # ------------------------------------------------------------------- lora
    def attach_lora(self, lora_layers, targets=None, rank=32, alpha=64):
        targets = targets or LORA_TARGET_PATHS
        scale = alpha / rank
        self.lora_scale = scale
        for li in lora_layers:
            layer = self.lm.layers[li]
            for tgt in targets:
                parent = layer
                parts = tgt.split(".")
                for p in parts[:-1]:
                    parent = getattr(parent, p)
                mod = getattr(parent, parts[-1])
                assert isinstance(mod, nn.Linear), (tgt, type(mod))
                in_f = mod.in_features
                out_f = mod.out_features
                lora_A = nn.Parameter(torch.empty(rank, in_f, dtype=torch.bfloat16, device=self.device))
                nn.init.kaiming_uniform_(lora_A, a=math.sqrt(5))
                lora_B = nn.Parameter(torch.zeros(out_f, rank, dtype=torch.bfloat16, device=self.device))
                mod.register_parameter("lora_A", lora_A)
                mod.register_parameter("lora_B", lora_B)
                orig_forward = mod.forward

                def make_forward(orig, m, sc, r):
                    def fwd(x):
                        out = orig(x)
                        A = m.lora_A.to(x.dtype)
                        B = m.lora_B.to(x.dtype)
                        return out + ((x @ A.t()) @ B.t()) * sc
                    return fwd

                mod.forward = make_forward(orig_forward, mod, scale, rank)
                self.lora_params.append((f"layers.{li}.{tgt}.lora_A", lora_A))
                self.lora_params.append((f"layers.{li}.{tgt}.lora_B", lora_B))
                self.lora_modules.append((li, tgt, mod))
        n = sum(p.numel() for _, p in self.lora_params)
        self.log(f"[stage] LoRA attached on layers {lora_layers}: {n/1e6:.2f}M params")
        return n

    def set_engram_precomputed(self, layer_idx, rows):
        mod = self.engram_modules.get(layer_idx)
        if mod is None:
            raise KeyError(f"no engram module for layer {layer_idx}")
        mod.set_precomputed(rows)

    def lora_state(self):
        return {n: p.detach().float().cpu() for n, p in self.lora_params}

    def set_lora_state(self, sd):
        with torch.no_grad():
            for n, p in self.lora_params:
                if n in sd:
                    p.copy_(sd[n].to(p.device).to(p.dtype))

    # -------------------------------------------------------------- forward
    def _make_context(self, input_ids, attention_mask):
        """Replicates DeepseekV41TextModel.forward's pre-layer setup for this batch."""
        from transformers.masking_utils import create_sliding_window_causal_mask, create_compression_mask
        B, T = input_ids.shape
        dummy = torch.zeros((B, T, self.tcfg.hidden_size), dtype=torch.bfloat16, device=self.device)
        mask_kwargs = {"config": self.tcfg, "inputs_embeds": dummy, "attention_mask": attention_mask,
                       "cache": None, "position_ids": None}
        causal = {"sliding_attention": create_sliding_window_causal_mask(**mask_kwargs, allow_is_causal_skip=False)}
        if "compressed_sparse_attention" in self.tcfg.layer_types:
            causal["compression"] = create_compression_mask(**mask_kwargs)
        comp = causal.get("compression")
        if comp is not None:
            position_ids = (comp[:, -T:] - 1).clamp_min(0)
        else:
            position_ids = torch.arange(T, device=self.device).unsqueeze(0).expand(B, T)
        pos_emb = {
            "main": self.lm.rotary_emb(dummy, position_ids=position_ids, layer_type="main"),
            "compress": self.lm.rotary_emb(dummy, position_ids=position_ids, layer_type="compress"),
        }
        ngram = None
        if self._hasher_present:
            ngram = self.lm.ngram_hasher(input_ids, comp, None, None)
        return causal, pos_emb, ngram

    def init_state_prefix(self, input_ids):
        """Stage-0 of the prefix pass: embed the tokens into 4 hyper streams."""
        B, T = input_ids.shape
        with torch.no_grad():
            emb = self.lm.embed_tokens(input_ids)  # [B,T,D] bf16
        hidden = emb.unsqueeze(2).expand(B, T, self.tcfg.hc_mult, self.tcfg.hidden_size).contiguous()
        pre = torch.zeros((B, T, self.tcfg.hc_mult), dtype=torch.float32, device=self.device)
        pre[..., 0] = 1.0
        return hidden, pre

    def run(self, state, input_ids, attention_mask=None, grad=False):
        """Run this stage's layers.

        state: dict with hidden [B,T,hc,D], pre [B,T,hc], selected_entries,
               candidate_entries, shared_kv {layer: (tensor, tensor)}.
        Returns (new_state, info) where info holds the differentiable output
        tensors for backward if grad=True.
        """
        hc = self.tcfg.hc_mult
        T = input_ids.shape[1]
        watchdog.touch()
        if state is None:
            assert self.has_embed
            hidden, pre = self.init_state_prefix(input_ids)
            selected, candidates = None, None
            shared = {}
        else:
            hidden = state["hidden"]
            pre = state["pre"]
            selected = state.get("selected_entries")
            candidates = state.get("candidate_entries")
            shared = dict(state.get("shared_kv") or {})
            if state.get("shared_kv_meta") is not None:
                pass
            if grad:
                hidden = hidden.detach().requires_grad_(True)
                pre = pre.detach().requires_grad_(True)
            else:
                hidden = hidden.detach()
                pre = pre.detach()

        in_hidden, in_pre = (hidden, pre) if grad else (None, None)
        causal, pos_emb, ngram = self._make_context(input_ids, attention_mask)
        for li in self.layers:
            layer = self.lm.layers[li]
            ng = None
            if li in self.engram_layers:
                if ngram is not None:
                    idx = self.tcfg.ple_layer_ids.index(li + 1)
                    ng = ngram[:, :, idx]
                else:
                    # precomputed engram rows: PLE only forwards hash ids to our module, which ignores them
                    ng = torch.zeros((input_ids.shape[0], input_ids.shape[1], 1), dtype=torch.long, device=input_ids.device)
            def _layer_call(_h, _p, _layer=layer, _ng=ng, _pos=pos_emb, _causal=causal, _shared=shared,
                            _selected=selected, _candidates=candidates):
                return _layer(
                    _h,
                    _p,
                    ngram_hash_ids=_ng,
                    ngram_mask=None,
                    image_mask=None,
                    position_embeddings=_pos,
                    attention_mask=_causal,
                    cache=None,
                    shared_kv_states=_shared,
                    selected_entries=_selected,
                    candidate_entries=_candidates,
                )
            if grad and self.grad_ckpt:
                hidden, pre, selected, candidates = torch.utils.checkpoint.checkpoint(
                    _layer_call, hidden, pre, use_reentrant=False, preserve_rng_state=False)
            else:
                hidden, pre, selected, candidates = _layer_call(hidden, pre)
            watchdog.touch()
        new_state = {"hidden": hidden, "pre": pre, "selected_entries": selected,
                     "candidate_entries": candidates, "shared_kv": shared}
        info = None
        if grad:
            info = {"out_hidden": hidden, "out_pre": pre, "in_hidden": in_hidden, "in_pre": in_pre}
        return new_state, info

    def head_logits(self, hidden, pre):
        h = (pre.unsqueeze(-1) * hidden.float()).sum(dim=2).to(hidden.dtype)
        h = self.lm.norm(h)
        return self.model.lm_head(h)

    def loss_from_state(self, state, input_ids, loss_mask, grad=False):
        """Last stage: compute causal-LM loss on positions where loss_mask==1.

        loss_mask[t]=1 means token input_ids[t] is a training target (predicted
        from position t-1).  Returns (loss, n_tokens, info) where info holds the
        input tensors that need gradients for the backward pass.
        """
        hidden = state["hidden"]
        pre = state["pre"]
        if grad:
            # keep an existing autograd graph (last stage runs loss on its own output);
            # only inputs coming from the prefix cache are detached leaves
            if not hidden.requires_grad:
                hidden = hidden.detach().requires_grad_(True)
            if not pre.requires_grad:
                pre = pre.detach().requires_grad_(True)
        else:
            hidden = hidden.detach()
            pre = pre.detach()
        # need logits at positions t-1 for targets at t>=1
        tgt_mask = loss_mask[:, 1:].clone()
        # gather hidden at positions 0..T-2 where the next token is a target
        sel = torch.nonzero(tgt_mask, as_tuple=False)  # [N,2] -> (b, t-1)
        if sel.numel() == 0:
            loss = (hidden.sum() * 0.0 + pre.sum() * 0.0)
            return loss, 0, {"hidden": hidden, "pre": pre, "out": None}
        b_idx = sel[:, 0]
        pos = sel[:, 1]
        h_sel = hidden[b_idx, pos]  # [N, hc, D]
        pre_sel = pre[b_idx, pos]  # [N, hc]
        h_coll = (pre_sel.unsqueeze(-1) * h_sel.float()).sum(dim=1).to(hidden.dtype)
        h_norm = self.lm.norm(h_coll)
        logits = self.model.lm_head(h_norm)  # [N, V] bf16
        targets = input_ids[b_idx, pos + 1]
        logits_f = logits.float()
        loss = F.cross_entropy(logits_f, targets, reduction="sum")
        n = int(targets.numel())
        loss = loss / n
        return loss, n, {"hidden": hidden, "pre": pre, "out": None}

    def grad_inputs(self, loss, info, aux_loss=None):
        """Backward for the last stage; returns (d_hidden, d_pre)."""
        hidden = info["hidden"]
        pre = info["pre"]
        loss.backward()
        return hidden.grad, pre.grad

    def backward_from_grad(self, info, d_hidden, d_pre):
        """Middle/first stage: backward from upstream grad, returns grads for this
        stage's inputs (d_hidden, d_pre); None when the input has no grad path
        (prefix stage 0 starts from the token embedding)."""
        torch.autograd.backward([info["out_hidden"], info["out_pre"]], [d_hidden, d_pre])
        in_h, in_p = info.get("in_hidden"), info.get("in_pre")
        return (in_h.grad if in_h is not None else None), (in_p.grad if in_p is not None else None)
