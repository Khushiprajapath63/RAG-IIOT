"""Search MITRE ATT&CK for ICS with a plain-language description.

Usage: python threat_intel.py "a device answers ARP for other devices"
"""
import json
import sys
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer

KNOWLEDGE = Path(__file__).parent / "knowledge" / "ics_attack.json"


class ThreatIntel:
    def __init__(self, path=KNOWLEDGE):
        kb = json.loads(Path(path).read_text(encoding="utf-8"))
        self.version, self.license = kb["version"], kb["license"]
        self.techniques = {t["id"]: t for t in kb["techniques"]}
        # Pieces of words (3 to 5 letters) instead of whole words, so "flooded"
        # also finds "flooding". See evaluate_threat_intel.py for how well it works.
        self.vectorizer = TfidfVectorizer(
            analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True)
        self.matrix = self.vectorizer.fit_transform(
            self._document(t) for t in self.techniques.values())

    def _document(self, technique):
        """Name, parent name, description and real-world examples of a technique."""
        parent = self.techniques.get(technique["id"].split(".")[0], technique)
        return " ".join([parent["name"], technique["name"], technique["description"],
                         *technique["examples"]])

    def search(self, text, limit=5):
        """Return [(technique, similarity from 0 to 1)], best first."""
        scores = (self.matrix @ self.vectorizer.transform([text]).T).toarray().ravel()
        best = scores.argsort(kind="stable")[::-1][:limit]
        techniques = list(self.techniques.values())
        return [(techniques[i], float(scores[i])) for i in best if scores[i] > 0]


if __name__ == "__main__":
    if len(sys.argv) < 2:
        raise SystemExit(__doc__)
    sys.stdout.reconfigure(encoding="utf-8")
    for technique, score in ThreatIntel().search(" ".join(sys.argv[1:])):
        print(f"{score:.2f}  {technique['id']}  {technique['name']}\n      {technique['url']}")
