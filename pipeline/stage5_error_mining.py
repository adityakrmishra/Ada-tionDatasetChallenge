"""Stage 5 — Error mining on the Round 1 model."""

import json
import sys
from pathlib import Path
from collections import Counter

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config import DATA_DIR
from pipeline.utils import get_adaption_client, load_jsonl, save_jsonl, log_run


SYSTEM_PROMPT = """\
You are CodeSaathi, a Hinglish code-debugging assistant.
Given buggy code and an error message, provide:
1. A Hinglish explanation of the bug
2. The corrected code

Respond in JSON: {"explanation_hinglish": "...", "fixed_code": "..."}
"""


def main():
    print("STAGE 5 — Error Mining (Round 1)")

    client = get_adaption_client()

    probe_path = DATA_DIR / "seeds" / "probe_set.jsonl"
    try:
        probes = load_jsonl(probe_path)
        print(f"Loaded {len(probes)} probes from {probe_path}")
    except FileNotFoundError:
        print(f"{probe_path} not found — ensure probe_set.jsonl exists")
        sys.exit(1)

    try:
        from verifier.run_verifier import verify_single
    except ImportError:
        print("Verifier module not found.")
        sys.exit(1)

    failure_categories = Counter()
    total = len(probes)
    pass_count = 0
    fail_count = 0
    failures = []

    for i, probe in enumerate(probes):
        print(f"\r Processing probe {i + 1}/{total}...", end="", flush=True)

        buggy_code = probe.get("buggy_code", "")
        error_msg = probe.get("error_message", "")
        test_case = probe.get("test_case", {})
        language = probe.get("language", "python")
        category = probe.get("category", "unknown")

        try:
            prompt = (
                f"Language: {language}\n"
                f"Buggy code:\n```\n{buggy_code}\n```\n"
                f"Error: {error_msg}\n"
                f"Fix this bug and explain in Hinglish."
            )
            response = client.responses.create(
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": prompt},
                ],
            )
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
            print(f"\nModel call failed for probe {i + 1}: {e}")
            failure_categories[category] += 1
            fail_count += 1
            failures.append({**probe, "failure_reason": f"model_error: {e}"})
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
            else:
                fail_count += 1
                failure_categories[category] += 1
                failures.append({
                    **probe,
                    "model_fix": fixed_code,
                    "verifier_result": result,
                    "failure_reason": "verifier_fail",
                })
        except Exception as e:
            fail_count += 1
            failure_categories[category] += 1
            failures.append({**probe, "failure_reason": f"verifier_error: {e}"})

    print()

    ranked = []
    for cat, count in failure_categories.most_common():
        ranked.append({
            "category": cat,
            "count": count,
            "percentage": round(100 * count / max(total, 1), 1),
        })

    analysis_path = DATA_DIR / "failure_analysis_r1.json"
    analysis_path.parent.mkdir(parents=True, exist_ok=True)
    with open(analysis_path, "w", encoding="utf-8") as f:
        json.dump(ranked, f, indent=2, ensure_ascii=False)
    print(f"Failure analysis saved → {analysis_path}")

    print(f"Error Mining Summary (Round 1)")
    print(f"  Total probes:  {total}")
    print(f"  PASS:          {pass_count}  ({100 * pass_count / max(total, 1):.1f}%)")
    print(f"  FAIL:          {fail_count}  ({100 * fail_count / max(total, 1):.1f}%)")
    print(f"\n  Top failure categories:")
    for entry in ranked[:5]:
        print(f"    {entry['category']}: {entry['count']} ({entry['percentage']}%)")

    log_run(
        stage="stage5_error_mining",
        params={"probe_count": total},
        result={
            "pass_count": pass_count,
            "fail_count": fail_count,
            "top_failures": ranked[:5],
            "analysis_path": str(analysis_path),
        },
    )
    print("\nStage 5 complete.")


if __name__ == "__main__":
    main()
