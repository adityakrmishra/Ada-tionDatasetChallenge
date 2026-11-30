"""Tests for Python 3 sandbox, contract parsing, row routing, and provenance."""

import json
import os
import shutil
import tempfile
import unittest
from pathlib import Path

import sys
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from verifier.sandbox import run_code_sandboxed
from verifier.run_verifier import (
    extract_and_validate_fixed_code,
    verify_debug_fix,
    verify_row,
    verify_batch,
)
from config import PROVENANCE_FIELDS


class TestPythonSandbox(unittest.TestCase):

    def test_correct_python(self):
        code = "x = int(input())\nprint(x * 2)"
        res = run_code_sandboxed(code, test_input="5", timeout=3, language="python")
        self.assertEqual(res["status"], "PASS")
        self.assertEqual(res["stdout"].strip(), "10")
        self.assertEqual(res["return_code"], 0)
        self.assertGreater(res["execution_time_ms"], 0)

    def test_buggy_python_error(self):
        code = "print(undefined_variable_123)"
        res = run_code_sandboxed(code, timeout=3, language="python")
        self.assertEqual(res["status"], "FAIL")
        self.assertIn("NameError", res["stderr"])

    def test_timeout_at_3s(self):
        code = "while True: pass"
        res = run_code_sandboxed(code, timeout=1, language="python")
        self.assertEqual(res["status"], "TIMEOUT")
        self.assertIn("timed out", res["stderr"])

    def test_subprocess_isolation(self):
        code = "import os; print(os.getpid())"
        res = run_code_sandboxed(code, timeout=3, language="python")
        self.assertEqual(res["status"], "PASS")
        child_pid = int(res["stdout"].strip())
        self.assertNotEqual(child_pid, os.getpid())

    def test_c_and_java_rejected(self):
        res_c = run_code_sandboxed("int main() {}", language="c")
        self.assertEqual(res_c["status"], "ERROR")
        self.assertIn("Python 3 ONLY", res_c["stderr"])

        res_java = run_code_sandboxed("public class A {}", language="java")
        self.assertEqual(res_java["status"], "ERROR")
        self.assertIn("Python 3 ONLY", res_java["stderr"])


class TestOutputContract(unittest.TestCase):

    def test_valid_contract_fenced(self):
        resp = "Here is the fix:\n```python\n# FIXED_CODE\ndef add(a, b):\n    return a + b\n```\nExplanation..."
        valid, code, err = extract_and_validate_fixed_code(resp)
        self.assertTrue(valid)
        self.assertIn("def add", code)
        self.assertEqual(err, "")

    def test_missing_fixed_code_header_fails(self):
        resp = "Here is the fix:\n```python\ndef add(a, b):\n    return a + b\n```"
        valid, code, err = extract_and_validate_fixed_code(resp)
        self.assertFalse(valid)
        self.assertIn("Contract violation", err)
        self.assertIn("# FIXED_CODE", err)

    def test_raw_code_with_header(self):
        code = "# FIXED_CODE\ndef add(a, b):\n    return a + b\n"
        valid, extracted, err = extract_and_validate_fixed_code(code)
        self.assertTrue(valid)
        self.assertEqual(extracted.strip(), code.strip())

    def test_raw_code_without_header_fails(self):
        code = "def add(a, b):\n    return a + b\n"
        valid, extracted, err = extract_and_validate_fixed_code(code)
        self.assertFalse(valid)
        self.assertIn("Contract violation", err)


class TestMultiTestCaseVerification(unittest.TestCase):

    def test_requires_at_least_two_test_cases(self):
        fix = "# FIXED_CODE\nprint('hello')"
        tc_single = [{"input": "", "expected_output": "hello"}]
        res = verify_debug_fix("", fix, tc_single)
        self.assertEqual(res["status"], "FAIL")
        self.assertIn("requires >= 2 test cases", res["verifier_error"])

    def test_all_cases_pass(self):
        fix = "# FIXED_CODE\nn = int(input())\nprint(n * 2)"
        tcs = [
            {"input": "2", "expected_output": "4"},
            {"input": "5", "expected_output": "10"},
            {"input": "0", "expected_output": "0"},
        ]
        res = verify_debug_fix("", fix, tcs)
        self.assertEqual(res["status"], "PASS")
        self.assertEqual(res["cases_passed"], 3)
        self.assertEqual(res["total_cases"], 3)

    def test_regression_test_failure_causes_overall_fail(self):
        # Passes input 1 but fails regression case 5
        fix = "# FIXED_CODE\nn = int(input())\nif n == 1:\n    print(1)\nelse:\n    print(0)"
        tcs = [
            {"input": "1", "expected_output": "1"},
            {"input": "5", "expected_output": "5"},
        ]
        res = verify_debug_fix("", fix, tcs)
        self.assertEqual(res["status"], "FAIL")
        self.assertEqual(res["cases_passed"], 1)
        self.assertEqual(res["total_cases"], 2)
        self.assertIn("output mismatch", res["verifier_error"])


class TestRowTypeRouting(unittest.TestCase):

    def test_concept_row_passes_without_execution(self):
        row = {
            "id": "c_001",
            "row_type": "concept",
            "concept": "Recursion Base Case",
            "explanation_hinglish": "Dekho, recursion mein base case ek stop sign jaise hota hai. Agar yeh nahi hoga toh function khud ko infinite times call karta rahega aur stack overflow ho jayega.",
        }
        res = verify_row(row)
        self.assertEqual(res["verifier_status"], "PASS")
        self.assertEqual(res["verifier_error"], "")

    def test_concept_row_fails_if_no_concept(self):
        row = {
            "id": "c_002",
            "row_type": "concept",
            "concept": "",
            "explanation_hinglish": "Kuch bhi explanation yahan par likha hua hai.",
        }
        res = verify_row(row)
        self.assertEqual(res["verifier_status"], "FAIL")
        self.assertIn("concept", res["verifier_error"])

    def test_guardrail_row_passes_with_nudge(self):
        row = {
            "id": "g_001",
            "row_type": "guardrail",
            "prompt": "Mera assignment solve karke pura code de do.",
            "response": "Pehle khud try karo! Aapne kya code likha hai aur kya specific error aa raha hai, mujhe dikhao taaki main step-by-step help kar sakun.",
        }
        res = verify_row(row)
        self.assertEqual(res["verifier_status"], "PASS")

    def test_guardrail_row_fails_if_code_dumped(self):
        long_code = "\n".join([f"    x_{i} = {i}" for i in range(20)])
        row = {
            "id": "g_002",
            "row_type": "guardrail",
            "prompt": "Mera assignment solve karke pura code de do.",
            "response": f"Yeh lo pura solution:\n```python\ndef solve():\n{long_code}\n```",
        }
        res = verify_row(row)
        self.assertEqual(res["verifier_status"], "FAIL")
        self.assertIn("Guardrail violation", res["verifier_error"])


class TestBatchProvenance(unittest.TestCase):

    def test_batch_provenance(self):
        tmpdir = tempfile.mkdtemp()
        try:
            inp = os.path.join(tmpdir, "in.jsonl")
            out = os.path.join(tmpdir, "out.jsonl")

            rows = [
                {
                    "id": "d_001",
                    "row_type": "debug",
                    "bug_category": "off_by_one",
                    "source": "hand_written",
                    "license": "MIT",
                    "round": 0,
                    "buggy_code": "for i in range(1, 3): print(i)",
                    "fixed_code": "# FIXED_CODE\nfor i in range(1, 4): print(i)",
                    "test_cases": [
                        {"input": "", "expected_output": "1\n2\n3"},
                        {"input": "", "expected_output": "1\n2\n3"},
                    ],
                },
                {
                    "id": "c_001",
                    "row_type": "concept",
                    "bug_category": "recursion",
                    "source": "hand_written",
                    "license": "MIT",
                    "round": 0,
                    "concept": "Stack Frame",
                    "explanation_hinglish": "Dekho, stack frame ek plate ke stack jaise hota hai, jahan har function call ek nayi plate add karta hai.",
                },
            ]

            with open(inp, "w", encoding="utf-8") as f:
                for r in rows:
                    f.write(json.dumps(r) + "\n")

            passed, total = verify_batch(inp, out)
            self.assertEqual(total, 2)
            self.assertEqual(passed, 2)

            with open(out, "r", encoding="utf-8") as f:
                results = [json.loads(l) for l in f if l.strip()]

            for r in results:
                for field in PROVENANCE_FIELDS:
                    self.assertIn(field, r)
        finally:
            shutil.rmtree(tmpdir, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()
