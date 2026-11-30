"""Stage 10 — Evaluate all 3 models (base, R1, R2) on the holdout set."""

import json
import sys
from pathlib import Path
from collections import defaultdict

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config import DATA_DIR
from pipeline.utils import get_adaption_client, load_jsonl, log_run

SYSTEM_PROMPT = """\
You are CodeSaathi, a Hinglish code-debugging assistant.
Given buggy code and an error message, provide:
1. A Hinglish explanation of the bug
2. The corrected code

Respond in JSON: {"explanation_hinglish": "...", "fixed_code": "..."}
"""

MODEL_IDS = {
    "base": None,
    "r1": None,
    "r2": None,
}


def load_model_ids() -> dict:
    from config import RUN_LOGS_DIR
    log_path = RUN_LOGS_DIR / "run_log.jsonl"
    ids = dict(MODEL_IDS)
    if not log_path.exists():
        return ids
    with open(log_path, "r", encoding="utf-8") as f:
        for line in f:
            try:
                entry = json.loads(line.strip())
                stage = entry.get("stage", "")
                result = entry.get("result", {})
                if stage == "stage4_train_r1" and result.get("model_id"):
                    ids["r1"] = result["model_id"]
                    if not ids["base"]:
                        params = entry.get("params", {})
                        ids["base"] = params.get("base_model_id")
                elif stage == "stage9_train_r2" and result.get("model_id"):
                    ids["r2"] = result["model_id"]
            except json.JSONDecodeError:
                continue
    return ids


def evaluate_model(client, model_id: str, model_name: str, eval_rows: list[dict]) -> dict:
    from verifier.run_verifier import verify_single

    total = len(eval_rows)
    pass_count = 0
    fail_count = 0
    category_stats = defaultdict(lambda: {"total": 0, "pass": 0, "fail": 0})

    for i, row in enumerate(eval_rows):
        print(f"\r [{model_name}] Evaluating {i + 1}/{total}...", end="", flush=True)

        buggy_code = row.get("buggy_code", "")
        error_msg = row.get("error_message", "")
        test_case = row.get("test_case", {})
        language = row.get("language", "python")
        category = row.get("category", "unknown")

        category_stats[category]["total"] += 1

        try:
            prompt = (
                f"Language: {language}\n"
                f"Buggy code:\n```\n{buggy_code}\n```\n"
                f"Error: {error_msg}\n"
                f"Fix this bug and explain in Hinglish."
            )
            kwargs = {
                "messages": [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": prompt},
                ],
            }
            if model_id:
                kwargs["model"] = model_id

            response = client.responses.create(**kwargs)
            resp_text = (
                getattr(response, "content", None)
                or getattr(response, "text", None)
                or response.get("content", "")
            )
            try:
                parsed = json.loads(resp_text)
                fixed_code = parsed.get("fixed_code", "")
            except json.JSONDecodeError:
                fixed_code = resp_text
        except Exception as e:
            fail_count += 1
            category_stats[category]["fail"] += 1
            continue

        try:
            result = verify_single(
                buggy_code=buggy_code,
                proposed_fix=fixed_code,
                test_case=test_case,
                language=language,
            )
            if result.get("status") == "PASS":
                pass_count += 1
                category_stats[category]["pass"] += 1
            else:
                fail_count += 1
                category_stats[category]["fail"] += 1
        except Exception:
            fail_count += 1
            category_stats[category]["fail"] += 1

    print()
    return {
        "model_name": model_name,
        "model_id": model_id,
        "total": total,
        "pass_count": pass_count,
        "fail_count": fail_count,
        "pass_rate": round(pass_count / max(total, 1), 4),
        "category_breakdown": dict(category_stats),
    }


def main():
    print("STAGE 10 — Evaluate All Models")

    client = get_adaption_client()

    eval_path = DATA_DIR / "seeds" / "eval_holdout.jsonl"
    try:
        eval_rows = load_jsonl(eval_path)
        print(f"Loaded {len(eval_rows)} holdout rows from {eval_path}")
    except FileNotFoundError:
        print(f"{eval_path} not found")
        sys.exit(1)

    model_ids = load_model_ids()
    print(f"\nModel IDs:")
    for name, mid in model_ids.items():
        print(f"  {name}: {mid or '(not found — will use default)'}")

    results = {}
    for model_name in ["base", "r1", "r2"]:
        print(f"Evaluating: {model_name}")
        model_id = model_ids.get(model_name)
        result = evaluate_model(client, model_id, model_name, eval_rows)
        results[model_name] = result

    results_path = DATA_DIR / "evaluation_results.json"
    results_path.parent.mkdir(parents=True, exist_ok=True)
    with open(results_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"\nResults saved → {results_path}")

    breakdown = {}
    all_categories = set()
    for model_name, result in results.items():
        for cat in result.get("category_breakdown", {}):
            all_categories.add(cat)

    for cat in sorted(all_categories):
        breakdown[cat] = {}
        for model_name, result in results.items():
            cat_stats = result.get("category_breakdown", {}).get(cat, {})
            cat_total = cat_stats.get("total", 0)
            cat_pass = cat_stats.get("pass", 0)
            breakdown[cat][model_name] = {
                "total": cat_total,
                "pass": cat_pass,
                "pass_rate": round(cat_pass / max(cat_total, 1), 4),
            }

    breakdown_path = DATA_DIR / "evaluation_breakdown.json"
    with open(breakdown_path, "w", encoding="utf-8") as f:
        json.dump(breakdown, f, indent=2, ensure_ascii=False)
    print(f"Breakdown saved → {breakdown_path}")

    print(f"MODEL COMPARISON")
    print(f"{'Model':<10} {'Total':>8} {'Pass':>8} {'Fail':>8} {'Pass Rate':>10}")
    for model_name in ["base", "r1", "r2"]:
        r = results[model_name]
        print(
            f"{model_name:<10} {r['total']:>8} {r['pass_count']:>8} "
            f"{r['fail_count']:>8} {r['pass_rate']:>9.1%}"
        )

    print(f"\nPASS RATE BY CATEGORY")
    print(f"{'Category':<25} {'Base':>8} {'R1':>8} {'R2':>8}")
    for cat in sorted(all_categories):
        base_rate = breakdown[cat].get("base", {}).get("pass_rate", 0)
        r1_rate = breakdown[cat].get("r1", {}).get("pass_rate", 0)
        r2_rate = breakdown[cat].get("r2", {}).get("pass_rate", 0)
        print(f"{cat:<25} {base_rate:>7.1%} {r1_rate:>7.1%} {r2_rate:>7.1%}")

    log_run(
        stage="stage10_evaluate",
        params={"eval_rows": len(eval_rows), "models": list(model_ids.keys())},
        result={
            "results_path": str(results_path),
            "breakdown_path": str(breakdown_path),
            "summary": {
                m: {"pass_rate": r["pass_rate"]} for m, r in results.items()
            },
        },
    )
    print("\nStage 10 complete.")


if __name__ == "__main__":
    main()
