#!/usr/bin/env python3
"""Tiny CPU mock of Stage, used to test the 4-node pipeline protocol without a GPU/model."""
import math
import os
import sys

import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


class _L(nn.Module):
    def __init__(self, h=8):
        super().__init__()
        self.proj = nn.Linear(h, h, bias=False)


class MockStage:
    def __init__(self, model_dir=None, layers=(), device="cpu", has_embed=False, has_head=False,
                 engram_layers=(), tok_map_path=None, **kw):
        self.layers = list(layers)
        self.device = torch.device(device)
        self.has_embed = has_embed
        self.has_head = has_head
        self.h = 8
        self.rng = torch.Generator().manual_seed(1234)
        self.mods = nn.ModuleList([_L(self.h) for _ in self.layers])
        with torch.no_grad():
            for m in self.mods:
                m.proj.weight.copy_(torch.randn(self.h, self.h, generator=self.rng) * 0.2)
        if has_head:
            self.head = nn.Linear(self.h, 32, bias=False)
            with torch.no_grad():
                self.head.weight.copy_(torch.randn(32, self.h, generator=self.rng) * 0.2)
        else:
            self.head = None
        self.lora_params = []
        self.lora_modules = []

    def attach_lora(self, lora_layers, targets=None, rank=4, alpha=8):
        self.scale = alpha / rank
        for li in lora_layers:
            m = self.mods[self.layers.index(li)]
            A = nn.Parameter(torch.randn(rank, self.h, generator=self.rng) * 0.1)
            B = nn.Parameter(torch.zeros(self.h, rank))
            m.register_parameter("lora_A", A)
            m.register_parameter("lora_B", B)
            self.lora_params += [(f"layers.{li}.A", A), (f"layers.{li}.B", B)]
        print(f"[mock] lora attached {len(self.lora_params)} params", flush=True)
        return sum(p.numel() for _, p in self.lora_params)

    def lora_state(self):
        return {n: p.detach().float().cpu() for n, p in self.lora_params}

    def set_lora_state(self, sd):
        with torch.no_grad():
            for n, p in self.lora_params:
                if n in sd:
                    p.copy_(sd[n].to(p.dtype))

    def run(self, state, input_ids, attention_mask=None, grad=False):
        B, T = input_ids.shape
        if state is None:
            x = torch.zeros(B, T, 4, self.h)
            x[..., 0] = input_ids.float().unsqueeze(-1) / 32.0
            pre = torch.zeros(B, T, 4)
            pre[..., 0] = 1
        else:
            x = state["hidden"]
            pre = state["pre"]
            if grad:
                x = x.detach().requires_grad_(True)
                pre = pre.detach().requires_grad_(True)
            else:
                x = x.detach()
                pre = pre.detach()
        x_in, pre_in = x, pre
        for m in self.mods:
            h = (pre.unsqueeze(-1) * x).sum(2)
            y = m.proj(h)
            if hasattr(m, "lora_A"):
                y = y + ((h @ m.lora_A.t()) @ m.lora_B.t()) * self.scale
            x = x + y.unsqueeze(2) * 0.1
            pre = pre * 0.99
        out = {"hidden": x, "pre": pre, "selected_entries": None, "candidate_entries": None, "shared_kv": {}}
        info = {"out_hidden": x, "out_pre": pre, "in_hidden": x_in, "in_pre": pre_in} if grad else None
        return out, info

    def loss_from_state(self, state, input_ids, loss_mask, grad=False):
        x = state["hidden"]
        pre = state["pre"]
        if grad:
            if not x.requires_grad:
                x = x.detach().requires_grad_(True)
            if not pre.requires_grad:
                pre = pre.detach().requires_grad_(True)
        else:
            x = x.detach()
            pre = pre.detach()
        h = (pre.unsqueeze(-1) * x).sum(2)
        logits = self.head(h)
        tgt = (input_ids % 32)
        loss = F.cross_entropy(logits.reshape(-1, 32).float(), tgt.reshape(-1), reduction="mean")
        return loss, int(tgt.numel()), {"hidden": x, "pre": pre}

    def grad_inputs(self, loss, info):
        loss.backward()
        return info["hidden"].grad, info["pre"].grad

    def backward_from_grad(self, info, d_hidden, d_pre):
        torch.autograd.backward([info["out_hidden"], info["out_pre"]], [d_hidden, d_pre])
        return info["in_hidden"].grad, info["in_pre"].grad


Stage = MockStage
