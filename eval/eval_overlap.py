#!/usr/bin/env python3
"""Plagiarism / memorization check: how much generated text appears verbatim in
the training corpus.

Usage:
  python3 eval_overlap.py --corpus data/train/train_text.txt --outputs data/eval/lora_out.jsonl [--field response]
  python3 eval_overlap.py --corpus data/train/train_text.txt --dir samples/

Method: sample 30-character windows from each output (stride 10, i.e. 3x coverage);
report how many appear anywhere in the training corpus text, plus the longest
verbatim match and a rough "copied span" percentage.  30-char exact spans
almost never occur by chance (human prose), so a low percentage means the model
is not regurgitating training passages.
"""
import argparse, json, sys, os, re


def load_corpus_text(path):
    parts = []
    with open(path, encoding='utf-8') as f:
        for line in f:
            parts.append(line.rstrip('\n'))
    return '\n'.join(parts)


def check_text(text, corpus, win=30, stride=10):
    t = re.sub(r'\s+', '', text)
    if len(t) < 20:
        return {'zh': len(t), 'windows': 0, 'hit': 0, 'hit_pct': 0.0, 'longest_match': 0, 'copied_char_est_pct': 0.0}
    # compact corpus: keep punctuation (corpus text is already prose); we compare on
    # whitespace-stripped strings; build once for efficiency at caller.
    starts = list(range(0, max(0, len(t) - win + 1), stride))
    hit_starts = [i for i in starts if t[i:i + win] in corpus]
    covered = min(len(t), max([i + win for i in hit_starts], default=0))
    longest = 0
    for i in hit_starts:
        # binary-search the longest verbatim extension starting at i (fast: O(log n) corpus scans)
        lo, hi = win, min(len(t) - i, 800)
        best = win
        while lo < hi:
            mid = (lo + hi + 1) // 2
            if t[i:i + mid] in corpus:
                best = mid
                lo = mid
            else:
                hi = mid - 1
        longest = max(longest, best)
    return {'zh': len(t), 'windows': len(starts), 'hit': len(hit_starts),
            'hit_pct': round(100 * len(hit_starts) / max(1, len(starts)), 1),
            'longest_match': longest,
            'copied_char_est_pct': round(100 * covered / max(1, len(t)), 1)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--corpus', required=True, help='whitespace-stripped training corpus text file (one chapter/line ok)')
    ap.add_argument('--outputs', help='jsonl with outputs')
    ap.add_argument('--field', default='response')
    ap.add_argument('--dir', help='directory of .txt outputs')
    ap.add_argument('--id-field', default='id')
    args = ap.parse_args()
    raw = open(args.corpus, encoding='utf-8').read()
    corpus = re.sub(r'\s+', '', raw)
    print(f'corpus chars (no ws): {len(corpus)}', file=sys.stderr)
    items = []
    if args.outputs:
        for line in open(args.outputs, encoding='utf-8'):
            if not line.strip():
                continue
            r = json.loads(line)
            items.append((str(r.get(args.id_field, '?')), r.get(args.field) or ''))
    if args.dir:
        for fn in sorted(os.listdir(args.dir)):
            if fn.endswith('.txt'):
                items.append((fn[:-4], open(os.path.join(args.dir, fn), encoding='utf-8').read()))
    all_hits = []
    for iid, txt in items:
        res = check_text(txt, corpus)
        res['id'] = iid
        all_hits.append(res)
        print(f"{iid:24s} zh={res['zh']:5d} 30字窗口={res['hit']}/{res['windows']} ({res['hit_pct']}%) "
              f"最长连续相同={res['longest_match']} 估计照抄字符={res['copied_char_est_pct']}%")
    if all_hits:
        n = len(all_hits)
        print('SUMMARY', json.dumps({
            'n': n,
            'mean_hit_pct': round(sum(x['hit_pct'] for x in all_hits) / n, 2),
            'max_longest_match': max(x['longest_match'] for x in all_hits),
            'mean_copied_char_est_pct': round(sum(x['copied_char_est_pct'] for x in all_hits) / n, 2),
        }, ensure_ascii=False))
        json.dump(all_hits, open((args.outputs or args.dir) + '.overlap.json', 'w', encoding='utf-8'), ensure_ascii=False, indent=1)


if __name__ == '__main__':
    main()
