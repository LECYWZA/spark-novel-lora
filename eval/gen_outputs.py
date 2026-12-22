#!/usr/bin/env python3
"""Generate model outputs for eval prompts against a vLLM endpoint.

Usage:
  python3 gen_outputs.py --model deepseek-v4.1-flash --tag stock_think --mode think
  python3 gen_outputs.py --model deepseek-v4.1-flash-lora-xxx --tag lora_think --mode think
  python3 gen_outputs.py --model deepseek-v4.1-flash --tag stock_chat --mode chat
"""
import argparse, json, os, sys, time, urllib.request, urllib.error
from concurrent.futures import ThreadPoolExecutor, as_completed

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BASE = os.environ.get('OPENAI_BASE', 'http://127.0.0.1:8888')
KEY = os.environ.get('OPENAI_API_KEY', '')


def call_one(args):
    p, model, mode, max_tokens_override = args
    body = {'model': model, 'messages': [{'role': 'system', 'content': p['system']},
                                          {'role': 'user', 'content': p['user']}],
            'max_tokens': max_tokens_override or p.get('max_tokens', 3000),
            'temperature': 1.0, 'top_p': 1.0}
    if mode == 'chat':
        body['chat_template_kwargs'] = {'thinking_mode': 'chat'}
    hdr = {'Content-Type': 'application/json'}
    if KEY:
        hdr['Authorization'] = 'Bearer ' + KEY
    req = urllib.request.Request(BASE + '/v1/chat/completions', data=json.dumps(body).encode('utf-8'),
                                 headers=hdr)
    t0 = time.time()
    rec = {'id': p['id'], 'type': p.get('type'), 'book': p.get('book'), 'model': model, 'mode': mode}
    try:
        with urllib.request.urlopen(req, timeout=900) as r:
            d = json.load(r)
        ch = d['choices'][0]
        m = ch.get('message') or {}
        rec.update({
            'content': m.get('content') or '',
            'reasoning': m.get('reasoning') or m.get('reasoning_content') or '',
            'finish_reason': ch.get('finish_reason'),
            'usage': d.get('usage'),
            'latency_s': round(time.time() - t0, 1),
            'error': None,
        })
    except Exception as e:
        rec.update({'content': '', 'reasoning': '', 'finish_reason': None, 'usage': None,
                    'latency_s': round(time.time() - t0, 1), 'error': repr(e)})
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', required=True)
    ap.add_argument('--tag', required=True)
    ap.add_argument('--mode', default='think', choices=['think', 'chat'])
    ap.add_argument('--prompts', default=os.path.join(ROOT, 'data/eval/prompts.jsonl'))
    ap.add_argument('--max-tokens', type=int, default=0)
    ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--filter', default='')
    args = ap.parse_args()
    os.makedirs(os.path.join(ROOT, 'data/eval/out'), exist_ok=True)
    prompts = [json.loads(l) for l in open(args.prompts, encoding='utf-8') if l.strip()]
    if args.filter:
        prompts = [p for p in prompts if args.filter in p['id']]
    out_path = os.path.join(ROOT, 'data/eval/out', f'{args.tag}.jsonl')
    done = set()
    if os.path.exists(out_path):
        for l in open(out_path, encoding='utf-8'):
            try:
                r = json.loads(l)
                if not r.get('error'):
                    done.add(r['id'])
            except Exception:
                pass
    todo = [p for p in prompts if p['id'] not in done]
    print(f'tag={args.tag} model={args.model} mode={args.mode} todo={len(todo)} (done={len(done)})', flush=True)
    with open(out_path, 'a', encoding='utf-8') as f, ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(call_one, (p, args.model, args.mode, args.max_tokens)) for p in todo]
        for fut in as_completed(futs):
            r = fut.result()
            f.write(json.dumps(r, ensure_ascii=False) + '\n'); f.flush()
            u = r.get('usage') or {}
            print(f"  {r['id']:28s} ok={r['error'] is None} lat={r['latency_s']}s "
                  f"compl={u.get('completion_tokens')} zh={len(r['content'])} finish={r['finish_reason']} {r['error'] or ''}", flush=True)
    print('DONE', args.tag, flush=True)


if __name__ == '__main__':
    main()
