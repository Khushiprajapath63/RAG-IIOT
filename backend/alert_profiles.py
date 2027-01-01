"""What each alert from scan_capture.py means, and its ATT&CK for ICS match.

The matches were chosen by reading ATT&CK, not by the search, so that a known
alert always gets the same answer. "fit" says how good the match is:
  direct   ATT&CK for ICS describes this attack
  partial  ATT&CK for ICS only has something broader or a likely consequence
"opens" says who usually opens the connections in such an attack, which helps to
tell attacker and target apart. "gap" says what ATT&CK for ICS is missing, and
"enterprise" names the closer technique in ATT&CK for Enterprise, which covers
office IT and websites.
"opens" and "first_steps" are general knowledge and do not come from ATT&CK.
"""

ENTERPRISE = {
    "T1059.007": "JavaScript",
    "T1110": "Brute Force",
    "T1190": "Exploit Public-Facing Application",
    "T1486": "Data Encrypted for Impact",
    "T1505.003": "Web Shell",
    "T1595.002": "Vulnerability Scanning",
}

ARP_SPOOFING = "ARP spoofing (MITM)"


def _flood(kind, how, **extra):
    return {
        "title": f"{kind} flood (denial of service)",
        "meaning": f"Someone sends {how} to overload a target, so that real "
                   "sensor data and commands can no longer get through.",
        "query": "flood of packets overwhelms a device so it stops responding, denial of service",
        "fit": "direct", "techniques": ["T0814"],
        "first_steps": ["Block or rate-limit the sender at the switch or firewall.",
                        "Check that the targeted device still answers and still reports data."],
        **extra,
    }


PROFILES = {
    ARP_SPOOFING: {
        "title": "Man-in-the-middle by ARP spoofing",
        "meaning": "A device told others that it owns IP addresses it should not have. "
                   "Their traffic then passes through it, so it can read, change or drop it.",
        "query": "adversary in the middle ARP poisoning intercepts and modifies network traffic",
        "fit": "direct", "techniques": ["T0830"],
        "first_steps": ["Disconnect the spoofing device from the network.",
                        "Clear the ARP tables of the affected devices.",
                        "Treat passwords sent unencrypted during the attack as stolen."],
    },
    "DDoS HTTP Flood Attacks": _flood("HTTP", "large numbers of web requests", opens="attacker"),
    "DDoS ICMP Flood Attacks": _flood("ICMP", "large numbers of ping packets"),
    "DDoS TCP SYN Flood Attacks": _flood("TCP SYN", "large numbers of half-open connections",
                                         opens="attacker"),
    "DDoS UDP Flood Attacks": _flood("UDP", "large numbers of UDP packets"),
    "Port Scanning attack": {
        "title": "Port scan",
        "meaning": "Someone tries many ports to find out which services are running. "
                   "This is usually preparation for a later attack.",
        "opens": "attacker",
        "query": "port scan to find open ports and running services",
        "fit": "direct", "techniques": ["T0846.001"],
        "first_steps": ["Find out whether this is an approved scan by your own team.",
                        "If not, block the scanning device and review which services it reached."],
    },
    "Vulnerability scanner attack": {
        "title": "Vulnerability scan",
        "meaning": "Someone tests services for known weaknesses. "
                   "This is usually preparation for breaking in.",
        "opens": "attacker",
        "query": "scanning services and gathering system information to find weaknesses",
        "fit": "partial", "techniques": ["T0846.001", "T0888"],
        "gap": "ATT&CK for ICS covers port scans and collecting system information, but "
               "not vulnerability scanning itself.",
        "enterprise": ["T1595.002"],
        "first_steps": ["Find out whether this is an approved scan by your own team.",
                        "If not, block the scanning device and update the services it tested."],
    },
    "Password attacks": {
        "title": "Password guessing",
        "meaning": "Someone tries many passwords to log in to a service.",
        "opens": "attacker",
        "query": "stolen or default credentials used to log in to accounts",
        "fit": "partial", "techniques": ["T0859"],
        "gap": "ATT&CK for ICS has no technique for guessing passwords. Valid Accounts is "
               "what the attacker gains if a guess succeeds. Brute Force I/O (T0806) sounds "
               "similar but is about changing process values, not passwords.",
        "enterprise": ["T1110"],
        "first_steps": ["Check the login records for a successful login by the attacker.",
                        "Change the passwords of the targeted accounts and limit login attempts."],
    },
    "SQL injection attack": {
        "title": "SQL injection",
        "meaning": "Someone sends database commands hidden in web requests, to read or "
                   "change data behind a web application.",
        "opens": "attacker",
        "query": "exploit a weakness in an internet-facing web application",
        "fit": "partial", "techniques": ["T0819"],
        "gap": "ATT&CK for ICS covers attacks on exposed applications in general and does "
               "not single out SQL injection.",
        "enterprise": ["T1190"],
        "first_steps": ["Check the web and database logs for requests from the attacker.",
                        "Fix the application so that it uses parameterised queries."],
    },
    "XSS attacks": {
        "title": "Cross-site scripting (XSS)",
        "meaning": "Someone tries to place a script in a web page, so that it runs in "
                   "the browser of anyone who opens the page.",
        "opens": "attacker",
        "query": "malicious script runs in the browser of a user who visits a website",
        "fit": "partial", "techniques": ["T0819", "T0817"],
        "gap": "ATT&CK for ICS has no technique for cross-site scripting. The closest ones "
               "are attacking the web application and infecting its visitors.",
        "enterprise": ["T1059.007"],
        "first_steps": ["Check the web application for stored scripts and remove them.",
                        "Make the application escape everything that users enter."],
    },
    "Uploading attack": {
        "title": "Malicious file upload",
        "meaning": "Someone tries to upload a harmful file to a web server, often to "
                   "control the server through it.",
        "opens": "attacker",
        "query": "exploit a web application to place a malicious file on a server",
        "fit": "partial", "techniques": ["T0819"],
        "gap": "ATT&CK for ICS covers attacks on exposed applications in general and does "
               "not single out file uploads.",
        "enterprise": ["T1505.003"],
        "first_steps": ["Look for new files in the upload folders of the web server.",
                        "Allow only expected file types and do not let uploads run."],
    },
    "Backdoor_attack": {
        "title": "Backdoor traffic",
        "meaning": "The traffic looks like a hidden remote connection that lets an attacker "
                   "control a device.",
        "opens": "infected device",
        "query": "malware command and control channel over common protocols and ports",
        "fit": "partial", "techniques": ["T0869", "T0885"],
        "gap": "ATT&CK for ICS describes how such connections communicate, not the backdoor "
               "program itself.",
        "first_steps": ["Isolate the devices involved and check their running programs and connections.",
                        "Restore a device from a trusted copy if a backdoor is found."],
    },
    "Ransomware attack": {
        "title": "Ransomware activity",
        "meaning": "The traffic looks like that of malware that locks files and demands money.",
        "opens": "infected device",
        "query": "ransomware makes systems unavailable and production is lost",
        "fit": "partial", "techniques": ["T0826", "T0828"],
        "gap": "ATT&CK for ICS describes the consequences of ransomware, but not the "
               "encryption of files.",
        "enterprise": ["T1486"],
        "first_steps": ["Isolate the infected device at once, and do not switch it off before "
                        "someone has looked at it.",
                        "Check that your backups are intact and disconnected."],
    },
}
