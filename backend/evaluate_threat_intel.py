"""Measure how often the search finds the right ATT&CK technique.

knowledge/test_questions.json holds two sets of questions, each with the
techniques that count as correct. "tuning" was used to choose the search method,
so "fresh", which was written afterwards, is the fairer score. All questions and
answers were written by hand for this project and are not an official benchmark.

Usage: python evaluate_threat_intel.py
"""
import json

from threat_intel import KNOWLEDGE, ThreatIntel


def rank(intel, question, accept):
    """Position of the first correct technique, starting at 1, or inf if missed."""
    found = [t["id"] for t, _ in intel.search(question, limit=len(intel.techniques))]
    return min((found.index(a) + 1 for a in accept if a in found), default=float("inf"))


def main():
    intel = ThreatIntel()
    sets = json.loads((KNOWLEDGE.parent / "test_questions.json").read_text(encoding="utf-8"))
    for name, questions in sets.items():
        ranks = [rank(intel, q["question"], q["accept"]) for q in questions]
        print(f"\n{name}: {len(ranks)} questions")
        for top in (1, 3, 5):
            hits = sum(r <= top for r in ranks)
            print(f"  correct technique in the top {top}: {hits}/{len(ranks)} ({hits / len(ranks):.0%})")
        for q, r in zip(questions, ranks):
            if r > 5:
                print(f"  missed (position {r}): {q['question']}")


if __name__ == "__main__":
    main()
