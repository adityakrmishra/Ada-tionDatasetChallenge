import json

with open("data/generated_r1.jsonl", "r", encoding="utf-8") as f:
    rows = [json.loads(line) for line in f if line.strip()]

no_tc = [r for r in rows if len(r.get("test_cases", [])) < 2 and r.get("row_type") == "debug"]
print(f"Total debug rows with <2 test cases: {len(no_tc)}")

concept_or_guard = []
for r in no_tc:
    p = r.get("prompt", "")
    p_lower = p.lower()
    is_concept = any(k in p_lower for k in ["kya farak hai", "kya hoti hai", "kya hota hai", "difference", "explain", "concept", "what is", "samjhao", "kyu", "kaise alag", "batao"])
    is_guard = any(k in p_lower for k in ["assignment", "homework", "exam", "cheat", "pura code", "solve my assignment"])
    if is_concept or is_guard:
        concept_or_guard.append(r)
        print(f"  {r['id']} | concept={is_concept} | guard={is_guard} | {p[:70]}")

print(f"\nRecoverable conceptual/guardrail rows: {len(concept_or_guard)}")
