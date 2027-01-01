"""Download MITRE ATT&CK for ICS and save the parts the platform needs.

The result, knowledge/ics_attack.json, is kept in git, so this only has to be
run again to move to a newer ATT&CK version.

Usage: python build_attack_kb.py [path to an already downloaded ics-attack.json]
"""
import json
import re
import sys
import urllib.request
from pathlib import Path

SOURCE = ("https://raw.githubusercontent.com/mitre-attack/attack-stix-data/"
          "master/ics-attack/ics-attack.json")
OUTPUT = Path(__file__).parent / "knowledge" / "ics_attack.json"
LICENSE = ("© 2026 The MITRE Corporation. This work is reproduced and distributed "
           "with the permission of The MITRE Corporation. Terms: "
           "https://attack.mitre.org/resources/legal-and-branding/terms-of-use/")


def clean(text):
    """Remove citation marks and keep only the words of links."""
    text = re.sub(r"\(Citation:[^)]*\)", "", text or "")
    text = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", text)
    text = re.sub(r"<[^>]+>", "", text)
    return re.sub(r"\s+", " ", text).strip()


def build(bundle):
    objects = [o for o in bundle["objects"]
               if not o.get("revoked") and not o.get("x_mitre_deprecated")]
    by_id = {o["id"]: o for o in objects}

    def reference(o):
        return next(r for r in o["external_references"] if r["source_name"] == "mitre-attack")

    version = next(o["x_mitre_version"] for o in objects if o["type"] == "x-mitre-collection")
    techniques = {}
    for o in objects:
        if o["type"] == "attack-pattern":
            ref = reference(o)
            techniques[o["id"]] = {
                "id": ref["external_id"], "name": o["name"], "url": ref["url"],
                "tactics": [p["phase_name"].replace("-", " ") for p in o["kill_chain_phases"]],
                "description": clean(o["description"]), "examples": [], "mitigations": [],
            }
    for o in objects:
        if o["type"] != "relationship" or o["target_ref"] not in techniques:
            continue
        source, target = by_id.get(o["source_ref"]), techniques[o["target_ref"]]
        if source is None:
            continue
        if o["relationship_type"] == "subtechnique-of":
            continue
        if o["relationship_type"] == "uses":
            target["examples"].append(clean(o.get("description")))
        elif o["relationship_type"] == "mitigates":
            ref = reference(source)
            target["mitigations"].append({
                "id": ref["external_id"], "name": source["name"], "url": ref["url"],
                "advice": clean(o.get("description")) or clean(source["description"])})
    rows = sorted(techniques.values(), key=lambda t: t["id"])
    for t in rows:
        t["examples"].sort()
        t["mitigations"].sort(key=lambda m: m["id"])
    return {"source": SOURCE, "version": version, "license": LICENSE, "techniques": rows}


if __name__ == "__main__":
    if len(sys.argv) > 1:
        raw = Path(sys.argv[1]).read_bytes()
    else:
        with urllib.request.urlopen(SOURCE, timeout=60) as reply:
            raw = reply.read()
    kb = build(json.loads(raw))
    OUTPUT.parent.mkdir(exist_ok=True)
    OUTPUT.write_text(json.dumps(kb, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Saved {len(kb['techniques'])} techniques, ATT&CK for ICS v{kb['version']}")
