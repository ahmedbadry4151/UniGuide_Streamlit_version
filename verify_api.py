"""Verify live FastAPI server endpoints on Lightning AI."""

from __future__ import annotations

import json
import subprocess
import sys
import time
import requests


def main() -> None:
    proc = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "api:app", "--host", "127.0.0.1", "--port", "8011"],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    try:
        base = "http://127.0.0.1:8011"
        ready = False
        for _ in range(45):
            if proc.poll() is not None:
                break
            try:
                r = requests.get(f"{base}/health", timeout=2)
                if r.status_code == 200:
                    ready = True
                    break
            except Exception:
                pass
            time.sleep(1)

        if not ready:
            proc.terminate()
            out, _ = proc.communicate(timeout=5)
            raise RuntimeError(f"Server did not become ready. Output:\n{out}")

        print("=== GET /health ===")
        print(json.dumps(requests.get(f"{base}/health", timeout=5).json(), indent=2, ensure_ascii=False))

        print("\n=== GET /stats ===")
        stats = requests.get(f"{base}/stats", timeout=5).json()
        print(json.dumps({k: v for k, v in stats.items() if k != "colleges"}, indent=2, ensure_ascii=False))

        print("\n=== POST /retrieve (Arabic SVNU Medicine) ===")
        r_ret = requests.post(
            f"{base}/retrieve",
            json={"question": "ازاي اقدم في كلية الطب جامعة جنوب الوادي الأهلية كطالب وافد؟", "top_k": 2},
            timeout=10,
        )
        ret_data = r_ret.json()
        print("Status:", r_ret.status_code, "| Count:", ret_data["count"])
        for c in ret_data["chunks"]:
            print(" ", c["chunk_id"], c["similarity"], c["metadata"]["college"], c["metadata"]["university_type"])

        print("\n=== POST /ask (Out of scope Arabic) ===")
        r_oos = requests.post(
            f"{base}/ask",
            json={"question": "ما هي عاصمة فرنسا؟"},
            timeout=10,
        )
        print("Status:", r_oos.status_code)
        print(json.dumps(r_oos.json(), indent=2, ensure_ascii=False))

        print("\n=== POST /ask (In-scope without GEMINI_API_KEY configured) ===")
        r_nokey = requests.post(
            f"{base}/ask",
            json={"question": "كيف يقدم الطالب المصري في كلية الهندسة؟"},
            timeout=10,
        )
        print("Status:", r_nokey.status_code, "| Body:", r_nokey.json())
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()


if __name__ == "__main__":
    main()
