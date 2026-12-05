"""Match 4 grader contract, pinned to the organisers' own words.

Source: lablab.build email "MC4: Opportunity to Fix Your 0/10 Submission Score",
4 Dec 2026. Our v2 image scored 0/10 because we guessed the output schema
({"answer", "citations", "confidence"}) and froze that guess into the tests, so
87/87 passed while the grader found no `source_urls`. Each test below quotes one
point of that email. Change a test here only when the organisers change the contract,
and record where the new wording came from.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import app  # noqa: E402


def _run(tmp_path: Path, *argv: str) -> subprocess.CompletedProcess:
    pages = tmp_path / "pages"
    pages.mkdir(exist_ok=True)
    env = {"MC3_OUTPUT_DIR": str(tmp_path / "out"), "MC3_READER": "none",
           "PATH": "/usr/bin:/bin", "PYTHONPATH": str(ROOT)}
    return subprocess.run([sys.executable, str(ROOT / "app.py"), *argv, "--pages", str(pages)],
                          env=env, capture_output=True, text=True, timeout=60)


def test_point1_uses_the_find_id_supplied_by_the_grader(tmp_path):
    """'Uses the --find-id value supplied by the grader.'"""
    proc = _run(tmp_path, "--find-id", "find_03", "--query", "Who is the CEO?")
    assert proc.returncode == 0, proc.stderr
    assert sorted(p.name for p in (tmp_path / "out").iterdir()) == ["find_03_output.json"]


def test_point2_default_output_path_is_app_output():
    """'Saves results to /app/output/<find-id>_output.json (e.g. /app/output/find_03_output.json).'"""
    code = "import app; print(app.OUTPUT_DIR)"
    env = {k: v for k, v in os.environ.items() if k != "MC3_OUTPUT_DIR"}
    env["PYTHONPATH"] = str(ROOT)
    out = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, timeout=60)
    assert out.stdout.strip() == "/app/output", out.stderr


def test_point3_answer_and_source_urls_list_even_if_empty(tmp_path):
    """'Includes both answer and source_urls in the JSON, with source_urls as a list, even if empty.'"""
    proc = _run(tmp_path, "--find-id", "find_01", "--query", "Unanswerable?")
    assert proc.returncode == 0, proc.stderr
    out = json.loads((tmp_path / "out" / "find_01_output.json").read_text())
    for key in app.MC4_REQUIRED_KEYS:
        assert key in out, f"grader key {key!r} missing: {sorted(out)}"
    assert isinstance(out["answer"], str)
    assert out["source_urls"] == []


def test_point3_source_urls_carry_the_cited_pages(tmp_path, monkeypatch):
    """A found answer must put its page URLs in source_urls, not only in citations."""
    url = "https://www.example.org/about"
    monkeypatch.setattr(app, "READER", "none")
    monkeypatch.setattr(app, "answer_web", lambda *a, **k: ("Jane Doe", [url, url], 0.9))
    app.run_web("find_07", "Who is the CEO?", None, None, output_dir=tmp_path)
    out = json.loads((tmp_path / "find_07_output.json").read_text())
    assert out["answer"] == "Jane Doe"
    assert out["source_urls"] == [url]


def test_point3_every_mc4_write_path_uses_the_payload_builder():
    """No hand-written MC4 dict may bypass mc4_payload (that is how a key gets dropped)."""
    src = (ROOT / "app.py").read_text()
    assert '{"answer": "", "citations": [], "confidence": 0.0}' not in src
    assert src.count("mc4_payload(") >= 4  # definition + empty pre-write + result + empty-question


def test_point4_mandated_base_and_code_at_app_app_py():
    """'Uses ... the required AMD base image, and has its code at /app/app.py.'"""
    dockerfile = (ROOT / "Dockerfile").read_text()
    from_lines = [line for line in dockerfile.splitlines() if line.startswith("FROM ")]
    assert from_lines == ["FROM rocm/pytorch:rocm10.0_ubuntu26.04_py3.14_pytorch_release_2.13.0"]
    assert "COPY app.py server.py /app/" in dockerfile
