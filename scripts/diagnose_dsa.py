import json
import os
from collections import Counter

def run():
    eval_file = 'data/stage10_r1_eval_FIXED.jsonl'
    with open(eval_file, 'r', encoding='utf-8') as f:
        rows = [json.loads(line) for line in f if line.strip()]

    print(f"=== Total rows in {eval_file}: {len(rows)} ===")

    dsa_rows = [r for r in rows if r.get('bug_category') == 'dsa_conceptual' or r.get('row_type') == 'concept']
    dsa_passes = [r for r in dsa_rows if r.get('status') == 'PASS']
    print(f"\nPassing dsa_conceptual rows: {len(dsa_passes)}")
    for idx, r in enumerate(dsa_passes):
        resp = r.get('response', '')
        words = resp.split()
        print(f"\n--- PASSING ROW {idx+1}: {r.get('id')} (Words: {len(words)}) ---")
        print(resp)

    print("=== BREAKDOWN BY BUG_CATEGORY IN STAGE 10 EVAL RESULTS ===")
    cat_stats = {}
    for r in rows:
        cat = r.get('bug_category')
        if cat not in cat_stats:
            cat_stats[cat] = {'total': 0, 'pass': 0, 'fail': 0}
        cat_stats[cat]['total'] += 1
        if r.get('status') == 'PASS':
            cat_stats[cat]['pass'] += 1
        else:
            cat_stats[cat]['fail'] += 1

    sorted_cats = sorted(cat_stats.items(), key=lambda x: (x[1]['fail'] / x[1]['total']), reverse=True)
    for cat, s in sorted_cats:
        fail_rate = (s['fail'] / s['total']) * 100
        pass_rate = (s['pass'] / s['total']) * 100
        print(f"{cat:25s}: Total={s['total']:2d} | Pass={s['pass']:2d} ({pass_rate:5.1f}%) | Fail={s['fail']:2d} ({fail_rate:5.1f}%)")

    print("=== REPRESENTATION IN SEED_V0, PROBE_SET, EVAL_HOLDOUT ===")

    def count_file(path):
        if not os.path.exists(path):
            return Counter(), 0
        with open(path, 'r', encoding='utf-8') as f:
            file_rows = [json.loads(line) for line in f if line.strip()]
        return Counter(r.get('bug_category', 'unknown') for r in file_rows), len(file_rows)

    seed_counts, seed_tot = count_file('data/seed_v0.jsonl')
    probe_counts, probe_tot = count_file('data/probe_set.jsonl')
    holdout_counts, holdout_tot = count_file('data/eval_holdout.jsonl')
    v3_counts, v3_tot = count_file('data/final_v3.jsonl')

    all_categories = sorted(list(set(list(cat_stats.keys()) + list(seed_counts.keys()) + list(probe_counts.keys()) + list(holdout_counts.keys()))))

    print(f"{'Category':25s} | {'seed_v0 (100)':14s} | {'probe (50)':10s} | {'holdout (100)':13s} | {'Combined (3)':12s} | {'final_v3 (1074)':15s}")
    for c in all_categories:
        s_c = seed_counts.get(c, 0)
        p_c = probe_counts.get(c, 0)
        h_c = holdout_counts.get(c, 0)
        comb_3 = s_c + p_c + h_c
        v_c = v3_counts.get(c, 0)
        print(f"{c:25s} | {s_c:14d} | {p_c:10d} | {h_c:13d} | {comb_3:12d} | {v_c:15d}")

if __name__ == '__main__':
    run()
