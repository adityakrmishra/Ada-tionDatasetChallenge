"""Isolated Python 3 subprocess sandbox with memory and timeout caps."""

import os
import sys
import time
import tempfile
import subprocess
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import VERIFIER_TIMEOUT, MAX_OUTPUT_BYTES, MEMORY_LIMIT_MB


def _truncate(text: str, limit: int = MAX_OUTPUT_BYTES) -> str:
    if not text:
        return ""
    if len(text.encode("utf-8", errors="replace")) > limit:
        return text[:limit] + "\n... [truncated]"
    return text


def _subprocess_kwargs() -> dict:
    kwargs = {}
    if sys.platform == "win32":
        # Suppress flashing console windows during batch sandbox verification on Windows
        kwargs["creationflags"] = subprocess.CREATE_NO_WINDOW
    return kwargs


def run_code_sandboxed(
    code: str,
    test_input: str = "",
    timeout: int = VERIFIER_TIMEOUT,
    language: str = "python",
) -> dict:
    """Run Python 3 code in an isolated subprocess with memory and output limits."""
    lang = language.strip().lower()
    if lang not in ("python", "python3", "py"):
        return {
            "status": "ERROR",
            "stdout": "",
            "stderr": f"Unsupported language '{language}'. CodeSaathi is Python 3 ONLY.",
            "return_code": -1,
            "execution_time_ms": 0.0,
        }

    tmp = None
    try:
        memory_wrapper = f"""# -*- coding: utf-8 -*-
import sys

# Platform-specific memory limits
try:
    if sys.platform != 'win32':
        import resource
        mem_limit_bytes = {MEMORY_LIMIT_MB} * 1024 * 1024
        resource.setrlimit(resource.RLIMIT_AS, (mem_limit_bytes, mem_limit_bytes))
except Exception:
    pass

"""
        full_code = memory_wrapper + code

        tmp = tempfile.NamedTemporaryFile(
            mode="w", suffix=".py", delete=False, encoding="utf-8"
        )
        tmp.write(full_code)
        tmp.close()

        start = time.perf_counter()
        result = subprocess.run(
            [sys.executable, "-I", tmp.name],  # -I isolates Python from user site/env
            input=test_input,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
            **_subprocess_kwargs(),
        )
        elapsed = (time.perf_counter() - start) * 1000

        status = "PASS" if result.returncode == 0 else "FAIL"
        return {
            "status": status,
            "stdout": _truncate(result.stdout),
            "stderr": _truncate(result.stderr),
            "return_code": result.returncode,
            "execution_time_ms": round(elapsed, 2),
        }

    except subprocess.TimeoutExpired:
        return {
            "status": "TIMEOUT",
            "stdout": "",
            "stderr": f"Execution timed out after {timeout}s",
            "return_code": -1,
            "execution_time_ms": round(timeout * 1000, 2),
        }
    except Exception as exc:
        return {
            "status": "ERROR",
            "stdout": "",
            "stderr": f"Execution error: {str(exc)}",
            "return_code": -1,
            "execution_time_ms": 0.0,
        }
    finally:
        if tmp and os.path.exists(tmp.name):
            try:
                os.unlink(tmp.name)
            except OSError:
                pass
