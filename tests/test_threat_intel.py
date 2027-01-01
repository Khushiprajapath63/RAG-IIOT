import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))
from alert_profiles import ENTERPRISE, PROFILES
from build_attack_kb import build, clean
from threat_intel import KNOWLEDGE, ThreatIntel

INTEL = ThreatIntel()


def test_every_profile_points_to_real_techniques():
    for profile in PROFILES.values():
        assert profile["techniques"] and all(i in INTEL.techniques for i in profile["techniques"])
        assert all(i in ENTERPRISE for i in profile.get("enterprise", []))
        assert (profile["fit"] == "partial") == ("gap" in profile)


def test_search_finds_the_reviewed_technique():
    for name, profile in PROFILES.items():
        found = [t["id"] for t, _ in INTEL.search(profile["query"])]
        assert set(found) & set(profile["techniques"]), name


def test_test_questions_use_real_techniques():
    sets = json.loads((KNOWLEDGE.parent / "test_questions.json").read_text(encoding="utf-8"))
    for q in sets["tuning"] + sets["fresh"]:
        assert all(i in INTEL.techniques for i in q["accept"]), q


def test_search_without_any_shared_letters_finds_nothing():
    assert INTEL.search("") == []


def test_clean_removes_citations_and_links():
    assert clean("See [Port Scan](https://x.y/a).(Citation: NIST 2020)\n Done") == "See Port Scan. Done"


def test_build_skips_revoked_and_deprecated_entries():
    def technique(number, **extra):
        return {"type": "attack-pattern", "id": f"t{number}", "name": f"Name {number}",
                "description": "d", "kill_chain_phases": [{"phase_name": "initial-access"}],
                "external_references": [{"source_name": "mitre-attack",
                                         "external_id": f"T{number}", "url": "u"}], **extra}

    mitigation = {"type": "course-of-action", "id": "m1", "name": "Fix", "description": "do it",
                  "external_references": [{"source_name": "mitre-attack",
                                           "external_id": "M1", "url": "u"}]}
    link = {"type": "relationship", "relationship_type": "mitigates", "id": "r",
            "source_ref": "m1", "target_ref": "t1"}
    kb = build({"objects": [{"type": "x-mitre-collection", "id": "c", "x_mitre_version": "1"},
                            technique(1), technique(2, revoked=True),
                            technique(3, x_mitre_deprecated=True), mitigation, link,
                            {**link, "target_ref": "t2"}]})
    assert [t["id"] for t in kb["techniques"]] == ["T1"]
    assert kb["techniques"][0]["mitigations"][0]["advice"] == "do it"
