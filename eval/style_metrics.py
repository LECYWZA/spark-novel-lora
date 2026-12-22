#!/usr/bin/env python3
"""Style metrics for web-novel prose (AI-taste detection, corpus comparison).

Usage:
  python3 style_metrics.py file1.txt file2.txt ...
  python3 style_metrics.py --jsonl data/eval/out.jsonl --field response
"""
import re, sys, json, statistics

CJK = re.compile(r'[\u4e00-\u9fff]')
DIALOG = re.compile(r'[“"「]([^”"」\n]{1,600})[”"」]')
SENT_SPLIT = re.compile(r'[。！？…!?\n]+')
PARA_SPLIT = re.compile(r'\n\s*\n|\n')

BLACK = ['仿佛时间静止', '空气仿佛凝固', '嘴角勾起', '眼底', '指节发白', '指甲掐进掌心', '呼吸一滞',
         '心中冷笑', '心里一沉', '说不出话来', '不得不说', '某种意义上', '命运的齿轮', '眼神幽暗',
         '一语双关', '微微一震', '心里有数', '不亏就行']
YELLOW_GROUPS = {
    'he_knows': r'他知道|她觉得|他明白|他感觉|他心里',
    'like': r'仿佛|似乎|像是|宛如|如同',
    'sudden': r'瞬间|突然|猛地|猛然|缓缓',
    'gaze': r'目光|眼神|嘴角|笑容',
    'instinct': r'下意识|忍不住|不禁',
}
NEG_PATTERNS = [r'不是[^。！？\n]{0,30}而是', r'不仅[^。！？\n]{0,30}更', r'既[^。！？\n]{0,20}又']
NOHAND = re.compile(r'没(?:有)?(?:抬|说|回|动|接|问|伸|看|再|吭|理|敢|能|想)')


def metrics(text: str) -> dict:
    t = text
    zh = len(CJK.findall(t))
    if zh == 0:
        return {'zh': 0}
    dial_zh = sum(len(CJK.findall(q)) for q in DIALOG.findall(t))
    paras = [p.strip() for p in PARA_SPLIT.split(t) if p.strip()]
    para_lens = [len(CJK.findall(p)) for p in paras]
    para_lens_nz = [x for x in para_lens if x > 0] or [0]
    sents = [s for s in SENT_SPLIT.split(t) if s.strip()]
    sent_lens = [len(CJK.findall(s)) for s in sents]
    sent_lens = [x for x in sent_lens if x > 0] or [0]
    # longest run without punctuation
    runs = [len(CJK.findall(x)) for x in re.split(r'[，。！？；：、“”‘’…—,.!?;:\n]', t)]
    no_punct_long = sum(1 for x in runs if x >= 40)
    black = sum(t.count(w) for w in BLACK)
    yellow = {}
    for k, pat in YELLOW_GROUPS.items():
        yellow[k] = len(re.findall(pat, t))
    neg = sum(len(re.findall(p, t)) for p in NEG_PATTERNS)
    # ending: last paragraph
    last = paras[-1] if paras else ''
    end_q = last.rstrip().endswith(('？', '?', '！', '!', '…'))
    # sentences ending with 总结-ish patterns
    summ = len(re.findall(r'(?:他知道|她明白|这意味着|总有一天|这一刻|从此以后|或许这就是|他知道，)', t))
    return {
        'zh': zh,
        'paras': len(paras),
        'para_median': statistics.median(para_lens_nz) if para_lens_nz else 0,
        'para_mean': round(sum(para_lens_nz) / max(1, len(para_lens_nz)), 1),
        'para_max': max(para_lens_nz),
        'para_over100_pct': round(100 * sum(1 for x in para_lens if x > 100) / max(1, len(para_lens)), 1),
        'short_para_pct': round(100 * sum(1 for x in para_lens if 0 < x <= 30) / max(1, len(para_lens)), 1),
        'sent_mean': round(sum(sent_lens) / max(1, len(sent_lens)), 1),
        'sent_median': statistics.median(sent_lens) if sent_lens else 0,
        'sent_lt10_pct': round(100 * sum(1 for x in sent_lens if x < 10) / max(1, len(sent_lens)), 1),
        'sent_over40_pct': round(100 * sum(1 for x in sent_lens if x > 40) / max(1, len(sent_lens)), 1),
        'no_punct_long_runs': no_punct_long,
        'dialogue_pct': round(100 * dial_zh / zh, 1),
        'black_per_10k': round(10000 * black / zh, 2),
        'yellow_per_10k': {k: round(10000 * v / zh, 2) for k, v in yellow.items()},
        'neg_per_10k': round(10000 * neg / zh, 2),
        'mei_per_10k': round(10000 * t.count('没') / zh, 2),
        'hai_per_10k': round(10000 * t.count('还') / zh, 2),
        'nohand_per_10k': round(10000 * len(NOHAND.findall(t)) / zh, 2),
        'simile_per_10k': round(10000 * len(re.findall(r'像|似的|仿佛|如同|宛如', t)) / zh, 2),
        'summary_cue_per_10k': round(10000 * summ / zh, 2),
        'end_question_exclaim': bool(end_q),
        'end_last_para_zh': len(CJK.findall(last)),
    }


def aggregate(ms: list[dict]) -> dict:
    keys = ['dialogue_pct', 'para_median', 'para_max', 'para_over100_pct', 'sent_mean', 'sent_median',
            'sent_lt10_pct', 'sent_over40_pct', 'black_per_10k', 'neg_per_10k', 'mei_per_10k',
            'hai_per_10k', 'nohand_per_10k', 'simile_per_10k', 'summary_cue_per_10k']
    out = {}
    for k in keys:
        vals = [m[k] for m in ms if m.get('zh', 0) > 100]
        if vals:
            out[k] = {'mean': round(sum(vals) / len(vals), 2), 'median': round(statistics.median(vals), 2),
                      'min': round(min(vals), 2), 'max': round(max(vals), 2)}
    for k in YELLOW_GROUPS:
        vals = [m['yellow_per_10k'][k] for m in ms if m.get('zh', 0) > 100]
        if vals:
            out['yellow_' + k] = {'mean': round(sum(vals) / len(vals), 2), 'median': round(statistics.median(vals), 2)}
    out['n'] = len(ms)
    out['zh_mean'] = round(sum(m['zh'] for m in ms) / max(1, len(ms)), 0)
    return out


def fmt(m: dict) -> str:
    return (f"zh={m['zh']} 对话={m['dialogue_pct']}% 段长中位={m['para_median']} max={m['para_max']} "
            f">100字段={m['para_over100_pct']}% 句长均={m['sent_mean']} 中位={m['sent_median']} "
            f"<10字句={m['sent_lt10_pct']}% >40字句={m['sent_over40_pct']}% 无标点长句={m['no_punct_long_runs']} "
            f"黑名单/万字={m['black_per_10k']} 黄线={m['yellow_per_10k']} 否定式={m['neg_per_10k']} "
            f"没/万字={m['mei_per_10k']} 还/万字={m['hai_per_10k']} 没+动作/万字={m['nohand_per_10k']} "
            f"比喻/万字={m['simile_per_10k']} 总结线索/万字={m['summary_cue_per_10k']}")


if __name__ == '__main__':
    if len(sys.argv) >= 4 and sys.argv[1] == '--jsonl':
        field = sys.argv[3]
        rows = [json.loads(l) for l in open(sys.argv[2], encoding='utf-8') if l.strip()]
        ms = [metrics(r.get(field) or '') for r in rows]
        print(json.dumps(aggregate(ms), ensure_ascii=False, indent=1))
        for r, m in zip(rows, ms):
            print(r.get('id', '?'), fmt(m))
    else:
        for p in sys.argv[1:]:
            t = open(p, encoding='utf-8').read()
            print(p, fmt(metrics(t)))
