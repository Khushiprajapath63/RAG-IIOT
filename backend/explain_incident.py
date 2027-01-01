"""Explain the alerts in a packet capture with MITRE ATT&CK for ICS.

Usage: python explain_incident.py capture.pcap [more.pcap ...] [--out report.md]
Needs models/capture_hybrid.pkl from train_capture_hybrid.py.

The report is filled in from templates, so it needs no language model and says
nothing that is not in alert_profiles.py, the capture or ATT&CK.
"""
import argparse
import socket
import sys
from collections import Counter, defaultdict
from pathlib import Path

from alert_profiles import ARP_SPOOFING, ENTERPRISE, PROFILES
from arp_spoof_detector import ARP_REPLY, ARP_REQUEST, REQUEST_TIMEOUT, scan as scan_arp
from capture_features import extract, parse, read_capture
from capture_hybrid import CaptureHybrid
from scan_capture import scan
from threat_intel import ThreatIntel

MODEL = Path(__file__).parent / "models" / "capture_hybrid.pkl"
# A search result below this similarity is not shown. Chosen by looking at a few
# searches; it is not a probability.
MIN_SIMILARITY = 0.20
# A few unrequested replies also happen on a healthy network.
MIN_FORGED_REPLIES = 3


def spoofing_victims(path, claims):
    """Return {MAC: {spoofer MAC: forged ARP replies it was sent}}.

    `claims` is {spoofer MAC: addresses it claimed}. Replies that the receiver had
    just asked for are not counted, because they can be honest.
    """
    sent, asked = defaultdict(Counter), {}
    for time, frame, _ in read_capture(path):
        arp = parse(frame)[5] if len(frame) >= 14 else None
        spoofer = frame[6:12].hex(":")
        if arp and arp[0] == ARP_REQUEST:
            asked[frame[6:12], frame[38:42]] = time
        if (arp and arp[0] == ARP_REPLY and not frame[0] & 1
                and socket.inet_ntoa(arp[1]) in claims.get(spoofer, ())
                and time - asked.get((frame[:6], arp[1]), float("-inf")) > REQUEST_TIMEOUT):
            sent[frame[:6].hex(":")][spoofer] += 1
    return {mac: {s: n for s, n in counts.items() if n >= MIN_FORGED_REPLIES}
            for mac, counts in sent.items()}


def behaviour(rows):
    """Describe what a device did, from its packet features, in plain words.

    Each sentence comes with search words. The limits are rough guesses for what
    a sensor or gateway does not normally do in the 60 seconds the features cover.
    """
    top = rows.max(numeric_only=True)
    found = []
    if top["arp_addresses"] >= 2:
        found.append((f"claimed {top['arp_addresses']:.0f} IP addresses in ARP messages",
                      PROFILES[ARP_SPOOFING]["query"]))
    if top["target_ports"] >= 50:
        found.append((f"contacted {top['target_ports']:.0f} different ports within a minute",
                      "port scan of open ports and services"))
    if top["target_devices"] >= 20:
        found.append((f"contacted {top['target_devices']:.0f} devices within a minute",
                      "discovery of remote systems on the network"))
    if top["sent_packets"] >= 10_000:
        found.append((f"sent {top['sent_packets']:,.0f} packets within a minute",
                      "high volume of requests, denial of service"))
    return found


def collect(path, model):
    """Return {alert name: devices that raised it}, ARP spoofing first."""
    alerts = defaultdict(list)
    for _, mac, claimed in scan_arp(path)[3]:
        alerts[ARP_SPOOFING].append({"device": mac, "claimed": claimed})
    for (mac, name), (packets, share) in sorted(
            scan(path, model).items(), key=lambda a: -a[1][0]):
        alerts[name].append({"device": mac, "packets": packets, "share": share})
    if not alerts:
        return {}

    table = extract(path)
    opened = (table["weight"] * table["syn"] * (1 - table["ack"])).groupby(table["sender"]).sum()
    claims = {d["device"]: d["claimed"] for d in alerts[ARP_SPOOFING]}
    victims = spoofing_victims(path, claims) if claims else {}
    for name, devices in alerts.items():
        for d in devices:
            d["opened"] = opened.get(d["device"], 0)  # absent if only ARP flagged it
            d["spoofed_by"] = victims.get(d["device"], {})
            if name not in PROFILES:
                d["behaviour"] = behaviour(table[table["sender"] == d["device"]])
                d["spoofer"] = d["device"] in claims
    return {name: devices for name, devices in alerts.items() if devices}


def _technique(technique):
    return f"[{technique['id']} {technique['name']}]({technique['url']})"


def _mitigations(intel, ids):
    """Each mitigation once, with the advice ATT&CK gives for these techniques."""
    seen, lines = set(), []
    for technique in (intel.techniques[i] for i in ids):
        for m in technique["mitigations"]:
            if m["id"] not in seen and m["name"] != "Mitigation Limited or Not Effective":
                seen.add(m["id"])
                lines.append(f"- **{m['name']}** ([{m['id']}]({m['url']}), for "
                             f"{technique['id']}): {m['advice']}")
    return lines


def _leads(intel, queries, exclude=()):
    """Techniques similar to any of the queries, best first."""
    scores = {}
    for query in queries:
        for technique, score in intel.search(query):
            if technique["id"] not in exclude and score >= MIN_SIMILARITY:
                scores[technique["id"]] = max(score, scores.get(technique["id"], 0))
    best = sorted(scores.items(), key=lambda s: -s[1])[:3]
    return [f"- {_technique(intel.techniques[i])} (similarity {score:.2f})" for i, score in best]


def _device(d):
    """One line of evidence about a device."""
    facts = []
    if "claimed" in d:
        facts.append(f"claimed {', '.join(d['claimed'])}")
    if "packets" in d:
        facts.append(f"about {d['packets']:,.0f} packets, {d['share']:.0%} of what it sent")
    if d["opened"] >= 1:
        facts.append(f"sent about {d['opened']:,.0f} requests to open a TCP connection")
    facts += [f"was sent {n} forged ARP replies by {mac}, so it is probably a victim"
              for mac, n in d["spoofed_by"].items()]
    return f"- `{d['device']}`: {'; '.join(facts)}"


def explain_known(name, devices, intel):
    profile = PROFILES[name]
    ids = profile["techniques"]
    lines = [f"## {profile['title']}", "", profile["meaning"], "", "**Devices involved:**", "",
             *map(_device, devices)]
    if name != ARP_SPOOFING:
        lines += ["", "The model names the traffic, not the culprit, so attacker and target can "
                  "both be listed."]
    if "opens" in profile:
        lines[-1] += (" In this kind of attack, the one that opens the connections is usually "
                      f"the {profile['opens']}.")
    label = {"direct": "ATT&CK for ICS match", "partial": "Closest in ATT&CK for ICS, "
             "not an exact match"}[profile["fit"]]
    lines += ["", f"**{label}:**", ""]
    lines += [f"- {_technique(intel.techniques[i])} "
              f"({', '.join(intel.techniques[i]['tactics'])})" for i in ids]
    if "gap" in profile:
        lines += ["", profile["gap"]]
    if "enterprise" in profile:
        names = ", ".join(
            f"[{i} {ENTERPRISE[i]}](https://attack.mitre.org/techniques/{i.replace('.', '/')})"
            for i in profile["enterprise"])
        lines += ["", f"ATT&CK for Enterprise has a closer match: {names}."]
    lines += ["", "**Do first** (general advice, not from ATT&CK):", ""]
    lines += [f"{n}. {step}" for n, step in enumerate(profile["first_steps"], 1)]
    lines += ["", "**Prevent it next time** (from ATT&CK):", ""]
    lines += _mitigations(intel, ids) or ["ATT&CK lists no mitigation for this."]
    related = _leads(intel, [profile["query"]], exclude=ids)
    if related:
        lines += ["", "**Related techniques found by search,** not confirmed:", "", *related]
    return lines


def explain_unknown(name, devices, intel):
    lines = ["## Unusual traffic that matches no known attack", "",
             f"The models raised \"{name}\": they flagged this traffic but could not name it. "
             "It may be a new kind of attack, or harmless traffic from a device the models "
             "were not trained on."]
    unexplained = False
    for d in devices:
        lines += ["", _device(d)]
        if d["behaviour"]:
            lines += ["  - What stands out: it "
                      + "; it ".join(text for text, _ in d["behaviour"]) + "."]
        if d["spoofer"]:
            lines += ["  - This device is also the ARP spoofer above, so this is probably part "
                      "of that attack."]
        elif d["spoofed_by"]:
            lines += ["  - This may be a side effect of the ARP spoofing, so look at the "
                      "spoofing device first."]
        else:
            unexplained = True
            leads = _leads(intel, [words for _, words in d["behaviour"]])
            if leads:
                lines += ["  - Techniques worth checking, found by searching ATT&CK for that "
                          "behaviour. These are leads, not a match:"]
                lines += [f"    {lead}" for lead in leads]
            else:
                lines += ["  - Nothing it did is specific enough to search ATT&CK, so no "
                          "technique is suggested."]
    if unexplained:
        lines += ["", "**Do first** (general advice, not from ATT&CK):", "",
                  "1. Find out what the device is and whether it is new or was changed recently.",
                  "2. If nobody can explain the traffic, isolate the device and keep the capture."]
    return lines


def report(name, alerts, intel):
    lines = [f"# Incident report: {name}", ""]
    if not alerts:
        return "\n".join(lines + ["No alerts. This does not prove that the traffic is safe.", ""])
    for alert, devices in alerts.items():
        explain = explain_known if alert in PROFILES else explain_unknown
        lines += [*explain(alert, devices, intel), ""]
    lines += ["---", f"Based on MITRE ATT&CK for ICS v{intel.version}. {intel.license}", ""]
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("captures", nargs="+")
    parser.add_argument("--out", help="save the report to this file instead of printing it")
    args = parser.parse_args()
    if args.out and Path(args.out).resolve() in [Path(c).resolve() for c in args.captures]:
        parser.error("--out would overwrite a capture")
    model, intel = CaptureHybrid.load(MODEL), ThreatIntel()
    text = "\n".join(report(Path(path).name, collect(path, model), intel)
                     for path in args.captures)
    if args.out:
        Path(args.out).write_text(text, encoding="utf-8")
        print(f"Saved {args.out}")
    else:
        sys.stdout.reconfigure(encoding="utf-8")
        print(text)


if __name__ == "__main__":
    main()
