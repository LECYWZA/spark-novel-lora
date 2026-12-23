#!/usr/bin/env python3
"""4-node pipeline for DeepSeek-V4.1-Flash-1214:

Design lineage (see CITATIONS.md):
  - Boundary-30 / L30-37 17.1M LoRA recipe and 80-tensor adapter layout:
    https://github.com/JordiPosthumus/ExamReflex
  - Spark LoRA slot / deployment target for the exported adapter:
    https://github.com/christopherowen/spark-ds41f
The four-node prefix/suffix TCP pipeline itself is an independent implementation.

  mode=prefix : forward-only groups over layers 0-29 -> h30 boundary cache
  mode=suffix : LoRA training on layers 30-39 from the h30 cache (manual
                pipeline forward/backward across the 4 nodes)

Topology (direct high-speed links between the Sparks):
  node 0 -> node 1 -> node 2 -> node 3 -> back to node 0
  (four Spark nodes on the same direct-attach / switch fabric; addresses are in the config)

Each process runs one stage.  Rank 0 is the coordinator and owns data batching,
caching and checkpoint scheduling; ranks 1..3 follow messages.  Every stage
checkpoints its own LoRA + optimizer state, so training and prefix caching can
both be resumed after an interruption.
"""
import argparse
import io
import json
import math
import os
import socket
import struct
import sys
import threading
import time

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import watchdog

HDR = struct.Struct("<Q")


def send_obj(conn, obj):
    watchdog.touch()
    buf = io.BytesIO()
    torch.save(obj, buf)
    data = buf.getvalue()
    conn.sendall(HDR.pack(len(data)))
    conn.sendall(data)


def recv_exact(conn, n):
    buf = bytearray()
    while len(buf) < n:
        chunk = conn.recv(min(1 << 20, n - len(buf)))
        if not chunk:
            raise EOFError("connection closed")
        buf.extend(chunk)
    return bytes(buf)


def recv_obj(conn):
    watchdog.touch()
    n = HDR.unpack(recv_exact(conn, 8))[0]
    data = recv_exact(conn, n)
    return torch.load(io.BytesIO(data), map_location="cpu", weights_only=False)


def to_device_state(state, device):
    if state is None:
        return None
    out = {}
    for k, v in state.items():
        if k == "shared_kv":
            out[k] = {kk: tuple(t.detach().to(device) for t in vv) for kk, vv in v.items()}
        elif torch.is_tensor(v):
            out[k] = v.detach().to(device)
        else:
            out[k] = v
    return out


def to_cpu_state(state):
    out = {}
    for k, v in state.items():
        if k == "shared_kv":
            out[k] = {kk: tuple(t.detach().cpu() for t in vv) for kk, vv in v.items()}
        elif torch.is_tensor(v):
            out[k] = v.detach().cpu()
        else:
            out[k] = v
    return out


# ---------------------------------------------------------------------------
# TCP link
# ---------------------------------------------------------------------------
def setup_link(cfg, rank):
    nodes = cfg["nodes"]
    me = nodes[rank]

    def _listen(ip, port):
        s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        s.bind((ip, port))
        s.listen(4)
        return s

    def _connect(ip, port, tries=240):
        last = None
        for _ in range(tries):
            try:
                s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
                s.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                s.connect((ip, port))
                return s
            except OSError as e:
                last = e
                time.sleep(0.5)
        raise RuntimeError(f"cannot connect to {ip}:{port}: {last}")

    ls = _listen(me["bind"], me["listen"])
    print(f"[rank{rank}] listening {me['bind']}:{me['listen']}, connecting to {me['peer']}", flush=True)
    conn_out = _connect(me["peer"][0], me["peer"][1])
    conn_in, addr = ls.accept()
    conn_in.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    # handshake
    send_obj(conn_out, {"rank": rank})
    peer = recv_obj(conn_in)
    print(f"[rank{rank}] link up: accepted from {addr}, peer rank {peer.get('rank')}", flush=True)
    return conn_in, conn_out


# ---------------------------------------------------------------------------
# checkpoint helpers
# ---------------------------------------------------------------------------
def _save_ckpt(stage, path, next_batch, opt_state=None):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    obj = {"lora": stage.lora_state() if stage.lora_params else {},
           "optimizer": opt_state,
           "next_batch": next_batch}
    tmp = path + ".tmp"
    torch.save(obj, tmp)
    os.replace(tmp, path)


def _load_ckpt(stage, path):
    obj = torch.load(path, map_location="cpu", weights_only=False)
    stage.set_lora_state(obj["lora"])
    obj["lora"] = None
    return obj


# ---------------------------------------------------------------------------
# generic worker (ranks 1..3)
# ---------------------------------------------------------------------------
def build_stage_for(cfg, rank, layers, has_embed, has_head):
    from stage import Stage

    t0 = time.time()
    st = Stage(model_dir=cfg["model_dir"], layers=layers, device=cfg.get("device", "cuda"),
               has_embed=has_embed, has_head=has_head, engram_layers=cfg.get("engram_layers", []),
               tok_map_path=cfg.get("tok_map_path"),
               engram_precomputed_dir=cfg.get("engram_cache_dir"),
               attn_impl=cfg.get("train", {}).get("attn_impl", "eager"),
               grad_ckpt=bool(cfg.get("train", {}).get("grad_checkpoint", False)))
    print(f"[rank{rank}] stage built layers={layers} in {time.time()-t0:.0f}s", flush=True)
    return st



def _seed_all(seed):
    try:
        torch.manual_seed(int(seed))
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(int(seed))
    except Exception:
        pass


def _batch_manifest(cfg):
    bd = cfg.get("batch_dir", "")
    for p in (os.path.join(bd, "manifest.json"), os.path.join(os.path.dirname(bd), "manifest.json")):
        if p and os.path.exists(p):
            try:
                return json.load(open(p))
            except Exception:
                pass
    return None


def _auto_token_avg(cfg):
    """Average target tokens per batch, used for token-normalized loss."""
    tr = cfg.get("train", {})
    if tr.get("token_norm") is False:
        return 0.0
    ta = float(tr.get("token_avg", 0) or 0)
    if ta > 0:
        return ta
    m = _batch_manifest(cfg)
    if m:
        meta = m.get("meta", m)
        if meta.get("avg_target_tokens"):
            return float(meta["avg_target_tokens"])
        if meta.get("target_tokens") and meta.get("n_batches"):
            return float(meta["target_tokens"]) / max(1, int(meta["n_batches"]))
    return 0.0


def _resolve_total_steps(cfg, n_batches=None):
    tr = cfg.get("train", {})
    if n_batches is None:
        m = _batch_manifest(cfg)
        if m:
            n_batches = int(m.get("meta", m).get("n_batches", 0))
    mb = cfg.get("max_batches") or n_batches
    if not mb:
        return 0
    if tr.get("pref"):
        mb = int(mb) // 2
    return int(math.ceil(int(mb) / max(1, int(tr.get("accum", 1)))))


def _lr_factor(step_idx, total_steps, warmup_frac=0.08, min_lr_frac=0.1):
    if total_steps <= 1:
        return 1.0
    warmup = max(1, int(round(total_steps * warmup_frac)))
    if step_idx < warmup:
        return (step_idx + 1) / warmup
    prog = min(1.0, (step_idx - warmup) / max(1, total_steps - warmup))
    return min_lr_frac + (1.0 - min_lr_frac) * 0.5 * (1.0 + math.cos(math.pi * prog))


def _apply_lr(opt, base_lr, step_idx, total_steps, warmup_frac, min_lr_frac):
    f = _lr_factor(step_idx, total_steps, warmup_frac, min_lr_frac)
    for g in opt.param_groups:
        g["lr"] = base_lr * f
    return base_lr * f



def worker(cfg, rank):
    conn_in, conn_out = setup_link(cfg, rank)   # conn_in: from upstream; conn_out: to downstream
    dev = cfg.get("device", "cuda")
    stage = None
    opt = None
    cur_layers = None
    pending = 0
    accum = int(cfg.get("train", {}).get("accum", 1))
    tr = cfg.get("train", {})
    token_avg = _auto_token_avg(cfg)
    lr_sched = tr.get("lr_schedule", "constant")
    base_lr = float(tr.get("lr", 1e-4))
    warmup_frac = float(tr.get("warmup_frac", 0.08))
    min_lr_frac = float(tr.get("min_lr_frac", 0.1))
    total_steps = _resolve_total_steps(cfg)
    opt_step = 0
    grad_clip = float(cfg.get("train", {}).get("grad_clip", 1.0))
    lc = cfg.get("lora")
    own_ckpt = os.path.join(cfg.get("ckpt_dir", "/tmp"), f"rank{rank}", "latest.pt")
    pref_info = None
    pref_ce = None
    pref_ref_w = 0.0
    pref_n = 0
    while True:
        watchdog.touch()
        msg = recv_obj(conn_in)
        op = msg["op"]
        if op == "build":
            watchdog.touch()
            layers = msg["layers"]
            if stage is not None and layers != cur_layers:
                del stage, opt
                stage, opt = None, None
                torch.cuda.empty_cache()
            if stage is None:
                # has_head is broadcast down the build chain, but only the last
                # stage (rank 3) owns the LM head / norm (~1.3 GB); ranks 1-2
                # must not load it into their unified memory.
                want_head = bool(msg.get("has_head", False)) and rank == 3
                stage = build_stage_for(cfg, rank, layers, msg.get("has_embed", False), want_head)
                if msg.get("lora"):
                    _seed_all(int(cfg.get("train", {}).get("seed", 20261223)) + rank)
                    stage.attach_lora([li for li in lc["layers"] if li in stage.layers], targets=lc.get("targets"), rank=lc["rank"], alpha=lc["alpha"])
                    if stage.lora_params:
                        opt = torch.optim.AdamW([p for _, p in stage.lora_params], lr=cfg["train"]["lr"],
                                                betas=(0.9, 0.95), weight_decay=float(cfg.get("train", {}).get("weight_decay", 0.0)))
                    pending = 0
                cur_layers = layers
                if msg.get("lora") and os.path.exists(own_ckpt):
                    obj = _load_ckpt(stage, own_ckpt)
                    opt_step = int(obj.get("next_batch") or 0) // max(1, accum)
                    if obj.get("optimizer") and opt is not None:
                        opt.load_state_dict(obj["optimizer"])
                    print(f"[rank{rank}] resumed LoRA ckpt {own_ckpt} next_batch={obj.get('next_batch')}", flush=True)
            if rank < 3:
                send_obj(conn_out, {"op": "build", "layers": msg["next_layers"],
                                    "next_layers": msg.get("next_layers2", []),
                                    "has_embed": False, "lora": msg.get("lora", False),
                                    "has_head": msg.get("has_head", False)})
                ack = recv_obj(conn_out)
                assert ack["op"] == "built", ack
            send_obj(conn_in, {"op": "built"})
            watchdog.touch()
            continue
        if op == "fwd":
            watchdog.touch()
            batch = msg["batch"]
            state = to_device_state(msg["state"], dev)
            input_ids = batch["input_ids"].to(dev)
            am = batch.get("attention_mask")
            am = am.to(dev) if am is not None else None
            out_state, _ = stage.run(state, input_ids, attention_mask=am, grad=False)
            if rank < 3:
                send_obj(conn_out, {"op": "fwd", "batch": batch, "state": to_cpu_state(out_state),
                                    "batch_idx": msg.get("batch_idx")})
            else:
                send_obj(conn_out, {"op": "fwd_result", "state": to_cpu_state(out_state),
                                    "batch_idx": msg.get("batch_idx")})
            watchdog.touch()
            continue
        if op == "train_fwd":
            watchdog.touch()
            batch = msg["batch"]
            state = to_device_state(msg["state"], dev)
            input_ids = batch["input_ids"].to(dev)
            am = batch.get("attention_mask")
            am = am.to(dev) if am is not None else None
            out_state, info = stage.run(state, input_ids, attention_mask=am, grad=True)
            pref = msg.get("pref")
            if pref is not None:
                role = pref["role"]
                if rank < 3:
                    send_obj(conn_out, {"op": "train_fwd", "batch": batch, "state": to_cpu_state(out_state),
                                        "batch_idx": msg["batch_idx"], "pref": pref})
                    g = recv_obj(conn_out)
                    if role == "w":
                        assert g["op"] == "pref_hold", g
                        pref_info = info
                        send_obj(conn_in, {"op": "pref_hold", "pair": pref["pair"],
                                           "nll": g.get("nll"), "n": g.get("n")})
                        watchdog.touch()
                        continue
                    assert g["op"] == "grad" and g.get("role") == "l", g
                    dh, dp = stage.backward_from_grad(info, g["d_hidden"].to(dev), g["d_pre"].to(dev))
                    send_obj(conn_in, {"op": "grad", "role": "l", "d_hidden": dh.detach().cpu(),
                                       "d_pre": dp.detach().cpu(), "loss": g.get("loss"), "n": g.get("n"),
                                       "batch_idx": msg["batch_idx"]})
                    g2 = recv_obj(conn_out)
                    assert g2["op"] == "grad" and g2.get("role") == "w", g2
                    dh2, dp2 = stage.backward_from_grad(pref_info, g2["d_hidden"].to(dev), g2["d_pre"].to(dev))
                    send_obj(conn_in, {"op": "grad", "role": "w", "d_hidden": dh2.detach().cpu(),
                                       "d_pre": dp2.detach().cpu(), "loss": g2.get("loss"), "n": g2.get("n"),
                                       "batch_idx": msg["batch_idx"]})
                    pref_info = None
                else:
                    loss_mask = batch["loss_mask"].to(dev)
                    if role == "w":
                        ce_w, n_w, info_w = stage.loss_from_state(out_state, input_ids, loss_mask, grad=True)
                        pref_info = info
                        pref_ce = ce_w
                        pref_n = n_w
                        pref_ref_w = float(batch.get("ref_avglogp", torch.tensor([0.0])).flatten()[0].item())
                        send_obj(conn_in, {"op": "pref_hold", "pair": pref["pair"],
                                           "nll": float(ce_w.detach()), "n": n_w})
                        watchdog.touch()
                        continue
                    ce_l, n_l, info_l = stage.loss_from_state(out_state, input_ids, loss_mask, grad=True)
                    pref_cfg = tr.get("pref", {})
                    beta = float(pref_cfg.get("beta", 0.5))
                    lam = float(pref_cfg.get("lambda", 1.0))
                    ref_l = float(batch.get("ref_avglogp", torch.tensor([0.0])).flatten()[0].item())
                    delta = beta * ((-pref_ce - pref_ref_w) - (-ce_l - ref_l))
                    s_raw = torch.sigmoid(delta)
                    loss_s = -torch.log(s_raw)
                    s = s_raw.detach()
                    a = max(1, accum)
                    c_w = (lam + s * beta) / a
                    c_l = (-s * beta) / a
                    (c_l * ce_l).backward()
                    d_hidden = info["in_hidden"].grad
                    d_pre = info["in_pre"].grad
                    send_obj(conn_in, {"op": "grad", "role": "l", "d_hidden": d_hidden.detach().cpu(),
                                       "d_pre": d_pre.detach().cpu(),
                                       "loss": float((loss_s + lam * ce_w.detach()).detach()),
                                       "n": int(pref_n + n_l), "batch_idx": msg["batch_idx"]})
                    (c_w * pref_ce).backward()
                    d_hidden2 = pref_info["in_hidden"].grad
                    d_pre2 = pref_info["in_pre"].grad
                    send_obj(conn_in, {"op": "grad", "role": "w", "d_hidden": d_hidden2.detach().cpu(),
                                       "d_pre": d_pre2.detach().cpu(),
                                       "loss": float((loss_s + lam * ce_w.detach()).detach()),
                                       "n": int(pref_n + n_l), "batch_idx": msg["batch_idx"]})
                    pref_info = None
            elif rank < 3:
                send_obj(conn_out, {"op": "train_fwd", "batch": batch, "state": to_cpu_state(out_state),
                                    "batch_idx": msg["batch_idx"]})
                g = recv_obj(conn_out)
                assert g["op"] == "grad", g
                d_hidden = g["d_hidden"].to(dev)
                d_pre = g["d_pre"].to(dev)
                dh, dp = stage.backward_from_grad(info, d_hidden, d_pre)
                send_obj(conn_in, {"op": "grad", "d_hidden": dh.detach().cpu(), "d_pre": dp.detach().cpu(),
                                   "loss": g["loss"], "n": g["n"], "batch_idx": g["batch_idx"]})
            else:
                loss_mask = batch["loss_mask"].to(dev)
                loss, n, _ = stage.loss_from_state(out_state, input_ids, loss_mask, grad=True)
                lw = batch.get("loss_weight")
                if lw is not None:
                    lw = float(lw.flatten()[0].item()) if hasattr(lw, "flatten") else float(lw)
                    if lw != 1.0:
                        loss = loss * lw
                # Gradient accumulation: backward() accumulates microbatch gradients.
                # Without dividing by accum, the effective LR would be accum times
                # larger than requested (we hit this: LoRA B norms ~8x the reference
                # adapter and generations degenerated).  Loss is still logged unscaled.
                if token_avg > 0:
                    # token-normalized loss: each target token gets weight 1/(accum*token_avg),
                    # so short dialogue windows do not get ~4x per-token gradient weight.
                    (loss * n / (max(1, accum) * token_avg)).backward()
                else:
                    (loss / max(1, accum)).backward()
                d_hidden = info["in_hidden"].grad
                d_pre = info["in_pre"].grad
                send_obj(conn_in, {"op": "grad", "d_hidden": d_hidden.detach().cpu(),
                                   "d_pre": d_pre.detach().cpu(), "loss": float(loss.detach()),
                                   "n": n, "batch_idx": msg["batch_idx"]})
            # optimizer step in lockstep with rank 0
            if opt is not None:
                pending += 1
                if pending >= accum:
                    if grad_clip and grad_clip > 0:
                        torch.nn.utils.clip_grad_norm_([p for _, p in stage.lora_params], grad_clip)
                    if lr_sched == "cosine" and total_steps > 0:
                        _apply_lr(opt, base_lr, opt_step, total_steps, warmup_frac, min_lr_frac)
                    opt.step()
                    opt_step += 1
                    opt.zero_grad(set_to_none=True)
                    pending = 0
            watchdog.touch()
            continue
        if op == "save":
            # Save on every rank (rank3 has no LoRA params, but its ckpt records
            # next_batch, so export can verify all four ranks reached the same step).
            if opt is not None:
                # flush a partial accumulation window (the final batch count is
                # not always a multiple of accum) before snapshotting
                if pending > 0:
                    if grad_clip and grad_clip > 0:
                        torch.nn.utils.clip_grad_norm_([p for _, p in stage.lora_params], grad_clip)
                    if lr_sched == "cosine" and total_steps > 0:
                        _apply_lr(opt, base_lr, opt_step, total_steps, warmup_frac, min_lr_frac)
                    opt.step()
                    opt_step += 1
                    opt.zero_grad(set_to_none=True)
                    print(f"[rank{rank}] flushed {pending} pending batches before save", flush=True)
                    pending = 0
            _save_ckpt(stage, own_ckpt, msg.get("next_batch"), opt.state_dict() if opt is not None else None)
            print(f"[rank{rank}] saved ckpt {own_ckpt}", flush=True)
            if rank < 3:
                send_obj(conn_out, {"op": "save", "next_batch": msg.get("next_batch")})
                ack = recv_obj(conn_out)
                assert ack["op"] == "saved", ack
                send_obj(conn_in, {"op": "saved"})
            else:
                send_obj(conn_in, {"op": "saved"})
            watchdog.touch()
            continue
        if op == "finish":
            if rank < 3:
                send_obj(conn_out, {"op": "finish"})
            break
        raise ValueError(f"unknown op {op}")


# ---------------------------------------------------------------------------
# rank 0: prefix caching
# ---------------------------------------------------------------------------
def list_batches(batch_dir):
    return sorted(f[:-3] for f in os.listdir(batch_dir) if f.endswith(".pt") and f[:-3].isdigit())


def load_batch(batch_dir, idx):
    return torch.load(os.path.join(batch_dir, f"{idx:06d}.pt"), map_location="cpu", weights_only=False)


def _prefix_forward_pipelined(stage, cfg, layers, dev, gi, n_groups, todo_batches,
                              batch_dir, tmp_in, tmp_out, cache_dir, inflight,
                              conn_in, conn_out):
    """Multi-row in-flight prefix forward.

    Rank0 sends batch i+1.. without waiting for batch i's result; workers already
    loop asynchronously (recv -> run -> send -> recv), so several rows occupy the
    4 stages at once: rank0 computes row n while rank1 computes row n-1, etc.
    A receiver thread writes tmp/cache in FIFO order. This fills the pipeline
    (single-row serial forward leaves each GPU busy only ~25% of the time).
    """
    n = len(todo_batches)
    sem = threading.BoundedSemaphore(max(1, inflight))
    errors = []

    def _receiver():
        try:
            for _ in range(n):
                res = recv_obj(conn_in)
                if res.get("op") != "fwd_result":
                    raise RuntimeError(f"prefix pipelined: unexpected op {res.get('op')}")
                idx = res.get("batch_idx")
                st = res["state"]
                if gi == n_groups - 1:
                    batch = load_batch(batch_dir, idx)
                    rec = {"state": st, "input_ids": batch["input_ids"],
                           "loss_mask": batch["loss_mask"],
                           "attention_mask": batch.get("attention_mask"),
                           "ids": batch.get("ids", [])}
                    p = os.path.join(cache_dir, f"{idx:06d}.pt")
                else:
                    rec = {"state": st}
                    p = os.path.join(tmp_out, f"{idx:06d}.pt")
                tmp = p + ".tmp"
                torch.save(rec, tmp)
                os.replace(tmp, p)
                if gi > 0 and tmp_in is not None:
                    try:
                        os.remove(os.path.join(tmp_in, f"{idx:06d}.pt"))
                    except OSError:
                        pass
                sem.release()
        except Exception as exc:  # receiver dies -> wake sender, then re-raise in main
            import traceback
            traceback.print_exc()
            errors.append(exc)
            try:
                sem.release()
            except Exception:
                pass

    th = threading.Thread(target=_receiver, daemon=True)
    th.start()
    engram_dir = cfg.get("engram_cache_dir")
    engram_layers = cfg.get("engram_layers", [])
    try:
        for bi, (bname, idx) in enumerate(todo_batches):
            watchdog.touch()
            if errors:
                raise errors[0]
            sem.acquire()
            if errors:
                raise errors[0]
            batch = load_batch(batch_dir, idx)
            if gi == 0:
                state_in = None
            else:
                st = torch.load(os.path.join(tmp_in, f"{idx:06d}.pt"),
                                map_location="cpu", weights_only=False)
                state_in = to_device_state(st["state"], dev)
            input_ids = batch["input_ids"].to(dev)
            am = batch.get("attention_mask")
            am = am.to(dev) if am is not None else None
            if engram_dir:
                for li in layers:
                    if li in engram_layers:
                        p = os.path.join(engram_dir, f"layer{li}", f"{idx:06d}.pt")
                        rows = torch.load(p, map_location="cpu", weights_only=False)
                        stage.set_engram_precomputed(li, rows.to(dev))
            out_state, _ = stage.run(state_in, input_ids, attention_mask=am, grad=False)
            watchdog.touch()
            send_obj(conn_out, {"op": "fwd", "batch": batch,
                                "state": to_cpu_state(out_state), "batch_idx": idx})
            del out_state
            if (bi + 1) % 10 == 0:
                print(f"[rank0] group {gi}: {bi+1}/{len(todo_batches)} batches (pipelined inflight={inflight}), "
                      f"{time.strftime('%H:%M:%S')}", flush=True)
            if (bi + 1) % 20 == 0:
                torch.cuda.empty_cache()
    finally:
        th.join(timeout=120)
        if errors:
            raise errors[0]
        if th.is_alive():
            raise RuntimeError("prefix pipelined: receiver thread did not finish")


def run_prefix(cfg, rank):
    from stage import Stage

    assert rank == 0
    conn_in, conn_out = setup_link(cfg, rank)
    dev = cfg.get("device", "cuda")
    groups = cfg["prefix_groups"]
    batch_dir = cfg["batch_dir"]
    tmp_dir = cfg["prefix_tmp_dir"]
    cache_dir = cfg["h30_cache_dir"]
    os.makedirs(tmp_dir, exist_ok=True)
    os.makedirs(cache_dir, exist_ok=True)
    batches = list_batches(batch_dir)
    if cfg.get("max_batches"):
        batches = batches[: int(cfg["max_batches"])]
    start_batch = 0
    done_marker = os.path.join(cache_dir, "manifest_done.json")
    if os.path.exists(done_marker):
        try:
            start_batch = json.load(open(done_marker)).get("n_done", 0)
        except Exception:
            start_batch = 0
    print(f"[rank0] prefix: {len(batches)} batches, groups={len(groups)}, start_batch={start_batch}", flush=True)

    for gi, group in enumerate(groups):
        watchdog.touch()
        layers = group[0]
        tmp_in = os.path.join(tmp_dir, f"group{gi-1}") if gi > 0 else None
        tmp_out = os.path.join(tmp_dir, f"group{gi}")
        os.makedirs(tmp_out, exist_ok=True)
        # which batches still need THIS group? (if none, do not even build/load the stage —
        # saves ~3 min per cached group when resuming or extending a run)
        def _done(idx):
            # final cache counts as done for every group; a tmp of this group or any LATER group
            # also means this group was already consumed (tmp_in is deleted once the next group is written)
            if os.path.exists(os.path.join(cache_dir, f"{idx:06d}.pt")):
                return True
            for k in range(gi, len(groups) - 1):
                if os.path.exists(os.path.join(tmp_dir, f"group{k}", f"{idx:06d}.pt")):
                    return True
            return False

        todo_batches = []
        for bname in batches:
            idx = int(bname)
            if gi == len(groups) - 1:
                if not os.path.exists(os.path.join(cache_dir, f"{idx:06d}.pt")):
                    todo_batches.append((bname, idx))
            else:
                if not _done(idx):
                    todo_batches.append((bname, idx))
        if not todo_batches:
            print(f"[rank0] group {gi}: all {len(batches)} batches cached, skipping stage build", flush=True)
            continue

        stage = Stage(model_dir=cfg["model_dir"], layers=layers, device=dev,
                      has_embed=(gi == 0), has_head=False, engram_layers=cfg.get("engram_layers", []),
                      tok_map_path=cfg.get("tok_map_path"),
                      engram_precomputed_dir=cfg.get("engram_cache_dir"))
        print(f"[rank0] group {gi}: layers {layers} ({len(todo_batches)} batches to run)", flush=True)
        # Build chain: send build to rank1 with nested next_layers for ranks 2,3
        g1, g2, g3 = group[1], group[2], group[3]
        send_obj(conn_out, {"op": "build", "layers": g1, "next_layers": g2,
                            "next_layers2": g3, "has_embed": False, "lora": False,
                            "has_head": False, "next_ckpt": None})
        ack = recv_obj(conn_out)
        assert ack["op"] == "built", ack

        inflight = int(cfg.get("prefix_inflight", os.environ.get("V41_PREFIX_INFLIGHT", "1")))
        if inflight > 1 and len(todo_batches) > 1:
            print(f"[rank0] group {gi}: pipelined prefix inflight={inflight}, {len(todo_batches)} batches", flush=True)
            _prefix_forward_pipelined(stage, cfg, layers, dev, gi, len(groups),
                                      todo_batches, batch_dir, tmp_in, tmp_out, cache_dir, inflight,
                                      conn_in, conn_out)
            if gi == len(groups) - 1:
                last_idx = int(batches[-1]) + 1
                tmp = done_marker + ".tmp"
                json.dump({"n_done": last_idx, "n_batches": len(batches)}, open(tmp, "w"))
                os.replace(tmp, done_marker)
            print(f"[rank0] group {gi} done; freeing stage", flush=True)
            del stage
            torch.cuda.empty_cache()
            continue

        for bi, (bname, idx) in enumerate(todo_batches):
            watchdog.touch()
            batch = load_batch(batch_dir, idx)
            if gi == 0:
                state_in = None
            else:
                st = torch.load(os.path.join(tmp_in, f"{idx:06d}.pt"), map_location="cpu", weights_only=False)
                state_in = to_device_state(st["state"], dev)
            input_ids = batch["input_ids"].to(dev)
            am = batch.get("attention_mask")
            am = am.to(dev) if am is not None else None
            pre_dir = cfg.get("engram_cache_dir")
            if pre_dir:
                for li in layers:
                    if li in cfg.get("engram_layers", []):
                        p = os.path.join(pre_dir, f"layer{li}", f"{idx:06d}.pt")
                        rows = torch.load(p, map_location="cpu", weights_only=False)
                        stage.set_engram_precomputed(li, rows.to(dev))
            out_state, _ = stage.run(state_in, input_ids, attention_mask=am, grad=False)
            watchdog.touch()
            send_obj(conn_out, {"op": "fwd", "batch": batch, "state": to_cpu_state(out_state)})
            res = recv_obj(conn_in)
            assert res["op"] == "fwd_result", res
            st = res["state"]
            if gi == len(groups) - 1:
                rec = {"state": st, "input_ids": batch["input_ids"], "loss_mask": batch["loss_mask"],
                       "attention_mask": batch.get("attention_mask"), "ids": batch.get("ids", [])}
                p = os.path.join(cache_dir, f"{idx:06d}.pt")
            else:
                rec = {"state": st}
                p = os.path.join(tmp_out, f"{idx:06d}.pt")
            tmp = p + ".tmp"
            torch.save(rec, tmp)
            os.replace(tmp, p)
            # free the previous group's intermediate for this batch once the next stage is safely written
            if gi > 0:
                try:
                    os.remove(os.path.join(tmp_in, f"{idx:06d}.pt"))
                except OSError:
                    pass
            if (bi + 1) % 10 == 0:
                print(f"[rank0] group {gi}: {bi+1}/{len(batches)} batches, {time.strftime('%H:%M:%S')}", flush=True)
            del out_state, st
            if (bi + 1) % 20 == 0:
                torch.cuda.empty_cache()
        if gi == len(groups) - 1:
            last_idx = int(batches[-1]) + 1
            tmp = done_marker + ".tmp"
            json.dump({"n_done": last_idx, "n_batches": len(batches)}, open(tmp, "w"))
            os.replace(tmp, done_marker)
        print(f"[rank0] group {gi} done; freeing stage", flush=True)
        del stage
        torch.cuda.empty_cache()
    send_obj(conn_out, {"op": "finish"})
    print("[rank0] prefix finished", flush=True)


# ---------------------------------------------------------------------------
# rank 0: suffix training
# ---------------------------------------------------------------------------
def run_suffix(cfg, rank):
    from stage import Stage

    assert rank == 0
    conn_in, conn_out = setup_link(cfg, rank)
    dev = cfg.get("device", "cuda")
    layout = cfg["suffix_layout"]
    lc = cfg["lora"]
    ckpt_dir = cfg["ckpt_dir"]
    stage_dir = os.path.join(ckpt_dir, "rank0")
    os.makedirs(stage_dir, exist_ok=True)
    ckpt_path = os.path.join(stage_dir, "latest.pt")
    rank_ckpts = [os.path.join(ckpt_dir, f"rank{r}", "latest.pt") for r in range(4)]
    start_batch = 0
    if os.path.exists(ckpt_path):
        obj = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        start_batch = obj.get("next_batch") or 0
    end_batch = start_batch
    processed = False
    print(f"[rank0] suffix: layers={layout[0]}, start_batch={start_batch}", flush=True)

    stage = Stage(model_dir=cfg["model_dir"], layers=layout[0], device=dev, has_embed=False,
                  has_head=False, engram_layers=cfg.get("engram_layers", []),
                  tok_map_path=cfg.get("tok_map_path"),
                  attn_impl=cfg.get("train", {}).get("attn_impl", "eager"),
                  grad_ckpt=bool(cfg.get("train", {}).get("grad_checkpoint", False)))
    _seed_all(int(cfg.get("train", {}).get("seed", 20261223)))
    stage.attach_lora([li for li in lc["layers"] if li in stage.layers], targets=lc.get("targets"), rank=lc["rank"], alpha=lc["alpha"])
    saved_opt = None
    if os.path.exists(ckpt_path):
        obj = _load_ckpt(stage, ckpt_path)
        saved_opt = obj.get("optimizer")
        print(f"[rank0] resumed ckpt next_batch={obj.get('next_batch')}", flush=True)

    opt = torch.optim.AdamW([p for _, p in stage.lora_params], lr=cfg["train"]["lr"],
                            betas=(0.9, 0.95), weight_decay=float(cfg.get("train", {}).get("weight_decay", 0.0)))
    if saved_opt is not None:
        opt.load_state_dict(saved_opt)

    # build chain
    send_obj(conn_out, {"op": "build", "layers": layout[1], "next_layers": layout[2],
                        "next_layers2": layout[3], "has_embed": False, "lora": True,
                        "has_head": True})
    ack = recv_obj(conn_out)
    assert ack["op"] == "built", ack
    print("[rank0] suffix chain built", flush=True)

    cache_dir = cfg["h30_cache_dir"]
    batches = list_batches(cfg["batch_dir"])
    if cfg.get("max_batches"):
        batches = batches[: int(cfg["max_batches"])]
    accum = int(cfg["train"]["accum"])
    tr = cfg.get("train", {})
    lr_sched = tr.get("lr_schedule", "constant")
    base_lr = float(tr.get("lr", 1e-4))
    warmup_frac = float(tr.get("warmup_frac", 0.08))
    min_lr_frac = float(tr.get("min_lr_frac", 0.1))
    total_steps = _resolve_total_steps(cfg, len(batches))
    save_every = int(cfg["train"]["save_every_steps"])
    max_steps = cfg["train"].get("max_steps")
    grad_clip = float(cfg["train"].get("grad_clip", 1.0))
    t0 = time.time()
    step = start_batch // max(accum, 1)
    pending = 0
    losses = []
    ntok_total = 0
    for bi, bname in enumerate(batches):
        watchdog.touch()
        idx = int(bname)
        if idx < start_batch:
            continue
        processed = True
        end_batch = idx + 1
        batch = load_batch(cfg["batch_dir"], idx)
        rec = torch.load(os.path.join(cache_dir, f"{idx:06d}.pt"), map_location="cpu", weights_only=False)
        state = to_device_state(rec["state"], dev)
        hidden = state["hidden"].detach().requires_grad_(True)
        pre = state["pre"].detach().requires_grad_(True)
        st_in = {"hidden": hidden, "pre": pre,
                 "selected_entries": state.get("selected_entries"),
                 "candidate_entries": state.get("candidate_entries"),
                 "shared_kv": state.get("shared_kv")}
        input_ids = batch["input_ids"].to(dev)
        am = batch.get("attention_mask")
        am = am.to(dev) if am is not None else None
        out_state, info = stage.run(st_in, input_ids, attention_mask=am, grad=True)
        send_obj(conn_out, {"op": "train_fwd", "batch": batch, "state": to_cpu_state(out_state),
                            "batch_idx": idx})
        g = recv_obj(conn_out)
        assert g["op"] == "grad", g
        d_hidden = g["d_hidden"].to(dev)
        d_pre = g["d_pre"].to(dev)
        stage.backward_from_grad(info, d_hidden, d_pre)
        watchdog.touch()
        loss = g["loss"]
        ntok = g["n"]

        pending += 1
        ntok_total += ntok
        if pending >= accum:
            if grad_clip and grad_clip > 0:
                torch.nn.utils.clip_grad_norm_([p for _, p in stage.lora_params], grad_clip)
            if lr_sched == "cosine" and total_steps > 0:
                _apply_lr(opt, base_lr, step, total_steps, warmup_frac, min_lr_frac)
            opt.step()
            opt.zero_grad(set_to_none=True)
            pending = 0
            step += 1
            el = time.time() - t0
            print(f"[rank0] step {step} batch {idx} loss={loss:.4f} ntok={ntok} elapsed={el:.0f}s "
                  f"({ntok_total/max(el,1e-6):,.0f} tok/s) lr={opt.param_groups[0]['lr']:.3g}", flush=True)
            if save_every and step % save_every == 0:
                opt_state = opt.state_dict()
                _save_ckpt(stage, ckpt_path, end_batch, opt_state)
                send_obj(conn_out, {"op": "save", "next_batch": end_batch})
                ack = recv_obj(conn_out)
                assert ack["op"] == "saved", ack
                print(f"[rank0] ckpt saved at step {step} next_batch={end_batch}", flush=True)
            if max_steps and step >= max_steps:
                break
        del out_state, info, state, hidden, pre
        if (bi + 1) % 10 == 0:
            torch.cuda.empty_cache()

    if pending > 0:
        # final partial accumulation window: apply it so it is not silently
        # dropped (pilot 1500 % 8 = 4, main 7527 % 8 = 7)
        if grad_clip and grad_clip > 0:
            torch.nn.utils.clip_grad_norm_([p for _, p in stage.lora_params], grad_clip)
        if lr_sched == "cosine" and total_steps > 0:
            _apply_lr(opt, base_lr, step, total_steps, warmup_frac, min_lr_frac)
        opt.step()
        opt.zero_grad(set_to_none=True)
        step += 1
        print(f"[rank0] flushed {pending} pending batches at end (step {step})", flush=True)
        pending = 0
    if processed:
        opt_state = opt.state_dict()
        _save_ckpt(stage, ckpt_path, end_batch, opt_state)
        send_obj(conn_out, {"op": "save", "next_batch": end_batch})
        ack = recv_obj(conn_out)
        assert ack["op"] == "saved", ack
        print(f"[rank0] suffix finished; final ckpt saved next_batch={end_batch}", flush=True)
    else:
        print(f"[rank0] no new batches to train (max_batches <= start_batch={start_batch}); keeping ckpt", flush=True)
    send_obj(conn_out, {"op": "finish"})


def run_suffix_pref(cfg, rank):
    """True pair-loss DPO/SimPO suffix: chosen (w) then rejected (l) per pair.
    Loss = -log sigmoid(beta*((avglogp_w-ref_w)-(avglogp_l-ref_l))) + lambda*CE_w.
    """
    from stage import Stage

    assert rank == 0
    conn_in, conn_out = setup_link(cfg, rank)
    dev = cfg.get("device", "cuda")
    layout = cfg["suffix_layout"]
    lc = cfg["lora"]
    ckpt_dir = cfg["ckpt_dir"]
    stage_dir = os.path.join(ckpt_dir, "rank0")
    os.makedirs(stage_dir, exist_ok=True)
    ckpt_path = os.path.join(stage_dir, "latest.pt")
    start_batch = 0
    if os.path.exists(ckpt_path):
        obj = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        start_batch = int(obj.get("next_batch") or 0)
    start_pair = start_batch // 2
    print(f"[rank0] pref suffix: start_pair={start_pair} next_batch={start_batch}", flush=True)

    stage = Stage(model_dir=cfg["model_dir"], layers=layout[0], device=dev, has_embed=False,
                  has_head=False, engram_layers=cfg.get("engram_layers", []),
                  tok_map_path=cfg.get("tok_map_path"),
                  attn_impl=cfg.get("train", {}).get("attn_impl", "eager"),
                  grad_ckpt=bool(cfg.get("train", {}).get("grad_checkpoint", False)))
    _seed_all(int(cfg.get("train", {}).get("seed", 20261223)))
    stage.attach_lora([li for li in lc["layers"] if li in stage.layers], targets=lc.get("targets"), rank=lc["rank"], alpha=lc["alpha"])
    saved_opt = None
    if os.path.exists(ckpt_path):
        obj = _load_ckpt(stage, ckpt_path)
        saved_opt = obj.get("optimizer")
        print(f"[rank0] resumed pref ckpt next_batch={obj.get('next_batch')}", flush=True)
    tr = cfg.get("train", {})
    opt = torch.optim.AdamW([p for _, p in stage.lora_params], lr=tr["lr"],
                            betas=(0.9, 0.95), weight_decay=float(tr.get("weight_decay", 0.0)))
    if saved_opt is not None:
        opt.load_state_dict(saved_opt)
    send_obj(conn_out, {"op": "build", "layers": layout[1], "next_layers": layout[2],
                        "next_layers2": layout[3], "has_embed": False, "lora": True,
                        "has_head": True})
    ack = recv_obj(conn_out)
    assert ack["op"] == "built", ack
    print("[rank0] pref chain built", flush=True)
    cache_dir = cfg["h30_cache_dir"]
    batches = list_batches(cfg["batch_dir"])
    if cfg.get("max_batches"):
        batches = batches[: int(cfg["max_batches"])]
    n_pairs = len(batches) // 2
    if cfg.get("max_pairs"):
        n_pairs = min(n_pairs, int(cfg["max_pairs"]))
    accum = int(tr["accum"])
    base_lr = float(tr["lr"]); lr_sched = tr.get("lr_schedule", "constant")
    warmup_frac = float(tr.get("warmup_frac", 0.08)); min_lr_frac = float(tr.get("min_lr_frac", 0.1))
    total_steps = int(math.ceil(n_pairs / max(1, accum)))
    save_every = int(tr.get("save_every_steps", 4)); grad_clip = float(tr.get("grad_clip", 1.0))
    step = start_pair // max(1, accum); pending = 0; ntok_total = 0; t0 = time.time(); end_batch = start_pair * 2
    for p in range(start_pair, n_pairs):
        watchdog.touch()
        iw, il = 2 * p, 2 * p + 1
        end_batch = 2 * (p + 1)
        bw = load_batch(cfg["batch_dir"], iw); rw = torch.load(os.path.join(cache_dir, f"{iw:06d}.pt"), map_location="cpu", weights_only=False)
        sw = to_device_state(rw["state"], dev); hw = sw["hidden"].detach().requires_grad_(True); pw = sw["pre"].detach().requires_grad_(True)
        stw = {"hidden": hw, "pre": pw, "selected_entries": sw.get("selected_entries"), "candidate_entries": sw.get("candidate_entries"), "shared_kv": sw.get("shared_kv")}
        outw, infow = stage.run(stw, bw["input_ids"].to(dev), attention_mask=(bw.get("attention_mask").to(dev) if bw.get("attention_mask") is not None else None), grad=True)
        send_obj(conn_out, {"op": "train_fwd", "batch": bw, "state": to_cpu_state(outw), "batch_idx": iw, "pref": {"pair": p, "role": "w"}})
        h = recv_obj(conn_out); assert h["op"] == "pref_hold", h
        bl = load_batch(cfg["batch_dir"], il); rl = torch.load(os.path.join(cache_dir, f"{il:06d}.pt"), map_location="cpu", weights_only=False)
        sl = to_device_state(rl["state"], dev); hl = sl["hidden"].detach().requires_grad_(True); pl = sl["pre"].detach().requires_grad_(True)
        stl = {"hidden": hl, "pre": pl, "selected_entries": sl.get("selected_entries"), "candidate_entries": sl.get("candidate_entries"), "shared_kv": sl.get("shared_kv")}
        outl, infol = stage.run(stl, bl["input_ids"].to(dev), attention_mask=(bl.get("attention_mask").to(dev) if bl.get("attention_mask") is not None else None), grad=True)
        send_obj(conn_out, {"op": "train_fwd", "batch": bl, "state": to_cpu_state(outl), "batch_idx": il, "pref": {"pair": p, "role": "l"}})
        g = recv_obj(conn_out); assert g["op"] == "grad" and g.get("role") == "l", g
        stage.backward_from_grad(infol, g["d_hidden"].to(dev), g["d_pre"].to(dev))
        g2 = recv_obj(conn_out); assert g2["op"] == "grad" and g2.get("role") == "w", g2
        stage.backward_from_grad(infow, g2["d_hidden"].to(dev), g2["d_pre"].to(dev))
        pending += 1; ntok_total += int(g.get("n", 0)); loss = float(g.get("loss", 0.0))
        if pending >= accum:
            if grad_clip and grad_clip > 0:
                torch.nn.utils.clip_grad_norm_([x for _, x in stage.lora_params], grad_clip)
            if lr_sched == "cosine" and total_steps > 0:
                _apply_lr(opt, base_lr, step, total_steps, warmup_frac, min_lr_frac)
            opt.step(); opt.zero_grad(set_to_none=True); pending = 0; step += 1
            el = time.time() - t0
            print(f"[rank0] pref step {step} pair {p} loss={loss:.4f} ntok={g.get('n')} elapsed={el:.0f}s lr={opt.param_groups[0]['lr']:.3g}", flush=True)
            if save_every and step % save_every == 0:
                _save_ckpt(stage, ckpt_path, end_batch, opt.state_dict())
                send_obj(conn_out, {"op": "save", "next_batch": end_batch}); ack = recv_obj(conn_out); assert ack["op"] == "saved", ack
                print(f"[rank0] pref ckpt saved at step {step} next_batch={end_batch}", flush=True)
        del outw, infow, outl, infol, stw, stl, sw, sl, bw, bl, rw, rl
        if (p + 1) % 8 == 0:
            torch.cuda.empty_cache()
    if pending > 0:
        if grad_clip and grad_clip > 0:
            torch.nn.utils.clip_grad_norm_([x for _, x in stage.lora_params], grad_clip)
        if lr_sched == "cosine" and total_steps > 0:
            _apply_lr(opt, base_lr, step, total_steps, warmup_frac, min_lr_frac)
        opt.step(); opt.zero_grad(set_to_none=True); step += 1
        print(f"[rank0] pref flushed {pending} pending pairs at end (step {step})", flush=True)
        pending = 0
    if end_batch > start_pair * 2:
        _save_ckpt(stage, ckpt_path, end_batch, opt.state_dict())
        send_obj(conn_out, {"op": "save", "next_batch": end_batch}); ack = recv_obj(conn_out); assert ack["op"] == "saved", ack
        print(f"[rank0] pref suffix finished; final ckpt next_batch={end_batch}", flush=True)
    else:
        print("[rank0] pref: no new pairs to train", flush=True)
    send_obj(conn_out, {"op": "finish"})


def main():
    watchdog.start()
    if os.environ.get("V41_MOCK") == "1":
        import mock_stage
        sys.modules["stage"] = mock_stage
        print("[pipeline] MOCK stage active", flush=True)
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--rank", type=int, required=True)
    ap.add_argument("--mode", choices=["prefix", "suffix"], required=True)
    ap.add_argument("--mock", action="store_true")
    args = ap.parse_args()
    if args.mock:
        import mock_stage
        sys.modules["stage"] = mock_stage
    cfg = json.load(open(args.config))
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    torch.set_num_threads(8)
    if args.rank == 0:
        if args.mode == "prefix":
            run_prefix(cfg, 0)
        else:
            if cfg.get("train", {}).get("pref"):
                run_suffix_pref(cfg, 0)
            else:
                run_suffix(cfg, 0)
    else:
        worker(cfg, args.rank)


if __name__ == "__main__":
    main()
