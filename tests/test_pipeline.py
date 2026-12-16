import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from loop_faqs import load_questions, to_one_liner
from core.rag_engine import HYBRID_RETRIEVAL_QUERY


def test_cli_help():
    res = subprocess.run([sys.executable, "main.py", "--help"], capture_output=True, text=True)
    assert res.returncode == 0
    for cmd in ("ingest", "stats", "ask", "cypher"):
        assert cmd in res.stdout


def test_questions_file_loaded():
    questions = load_questions("dpdp_questions.txt")
    assert len(questions) >= 100
    assert all(q.endswith("?") for q in questions)


def test_one_liner_sanitizer():
    raw = "1. The DPDP Act protects individuals' digital personal data.\nIt also regulates companies."
    cleaned = to_one_liner(raw)
    assert "\n" not in cleaned
    assert cleaned == "The DPDP Act protects individuals' digital personal data."


def test_hybrid_retrieval_query_present():
    assert "MATCH" in HYBRID_RETRIEVAL_QUERY


def test_dpdp_questions_no_duplicates():
    questions = load_questions("dpdp_questions.txt")
    assert len(questions) == len(set(questions))


def test_dpdp_questions_no_duplicates():
    questions = load_questions("dpdp_questions.txt")
    assert len(questions) == len(set(questions))
