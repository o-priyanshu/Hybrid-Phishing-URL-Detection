"""
heuristics.py  --  STAGE 1: fast rule-based checks that explain WHY.

WHY THIS FILE EXISTS
    Rules are instant, need no trained model, and each one produces a
    human-readable sentence. These sentences are the "Explainable AI" (XAI)
    output shown to the user.

DATA FLOW
    IN : URL string (from hybrid.py)
    OUT: {"score": 0.0-1.0, "flags": [ {rule, severity, weight, message}, ... ]}

    URL -> parse_url() -> extract_features() -> if-statements below -> flags

    Called by: hybrid.py, Colab Step 12 (ablation / blend tuning)
    Calls    : urlparse_utils.parse_url, features.extract_features and helpers

HOW THE SCORE WORKS
    Every triggered rule adds its `weight`. The total is capped at 1.0.
    Example: raw IP (0.35) + '@' symbol (0.35) = 0.70.
    The weights are hand-picked starting values (say so in the paper).

WHAT CHANGED IN THIS VERSION
    * Brand matching is whole-word (no more "purchase" -> "chase").
    * Brand in the SUBDOMAIN stays high severity; brand only in the PATH of an
      unrelated domain is medium/low (github.com/microsoft/vscode is normal).
    * New rule "brand_lookalike": paypal-verify.com, amazon-support.net ...
      (brand word inside the registered domain, but the domain is not the brand).
    * New rules for PATH tricks the model cannot see in host/domain-only modes:
      "domain_in_path" (another site's address inside the path, e.g.
      evil.it/x/login.skype.com/...) and "long_hex_token".
    * rule_lift(): the part of the rule score that is allowed to RAISE a verdict
      above the model's (medium/high flags; low flags only when a high flag corroborates).
    * Rule changes never need retraining.

TO ADD A NEW RULE
    1. (optional) add a new feature in features.py (then RETRAIN the model!)
    2. add an `if` block inside run_rules() calling add(...)
"""
from dataclasses import dataclass, asdict

import re

from .features import BRANDS, brand_hits, embedded_domains, extract_features
from .urlparse_utils import parse_url


@dataclass
class Flag:
    """One triggered warning. Becomes a JSON object in the API response.

    rule     : short id, e.g. "raw_ip" (handy for logs and the UI)
    severity : "low" | "medium" | "high" (UI can colour-code it)
    weight   : how much this flag adds to the heuristic score
    message  : the sentence shown to the user explaining the warning
    """
    rule: str
    severity: str
    weight: float
    message: str


def rule_lift(flags: list) -> float:
    """How far the rules alone may push the final score up (0..1).

    * medium/high flags always count.
    * low flags (long URL, lure words, odd port...) count ONLY when at least
      one high-severity flag is present, so weak signals can never make a
      normal site suspicious by themselves, but they do add up once a strong
      signal has corroborated them.
    Used by hybrid.py and by the notebook's Step 12, so both agree.
    """
    has_high = any(f["severity"] == "high" for f in flags)
    counted = ("low", "medium", "high") if has_high else ("medium", "high")
    return min(sum(f["weight"] for f in flags if f["severity"] in counted), 1.0)


def run_rules(url: str) -> dict:
    """Run every rule on one URL.

    IN : url (str)
    OUT: dict with
         "score": float 0..1   (how suspicious the rules think it is)
         "flags": list of dicts (one per triggered rule; empty = nothing found)
    """
    p = parse_url(url)          # URL pieces (host, path, ...)
    f = extract_features(p)     # numbers/booleans computed from the pieces
    flags = []

    def add(rule, sev, w, msg):
        flags.append(Flag(rule, sev, w, msg))

    # ---- RULES ----
    if f["has_ip_host"]:
        add("raw_ip", "high", 0.35, "Host is a raw IP address, not a domain name.")
    if p.userinfo:
        add("at_symbol", "high", 0.35,
            "'@' makes the browser ignore everything before it; real host is hidden.")
    elif f["has_at_symbol"]:
        # '@' only inside the path (medium.com/@user, youtube.com/@channel) is normal
        add("at_in_path", "low", 0.05, "'@' appears inside the path.")
    if f["is_shortener"]:
        add("shortener", "medium", 0.20, "URL shortener hides the real destination.")

    # Brand impersonation (feature already guarantees: brand word in
    # subdomain/path AND no brand word in the real domain)
    if f["brand_outside_domain"]:
        sub_hits = brand_hits(p.subdomain)
        if sub_hits:
            add("brand_impersonation", "high", 0.35,
                f"Brand name ({', '.join(sorted(sub_hits))}) appears in the subdomain, "
                f"but the real domain is {p.registered_domain}.")
        else:
            add("brand_in_path", "medium", 0.15,
                f"Brand name ({', '.join(sorted(brand_hits(p.path)))}) appears in the path "
                f"of an unrelated domain ({p.registered_domain}).")

    # Lookalike: brand word INSIDE the registered domain, e.g. paypal-verify.com
    if not p.is_ip and p.domain not in BRANDS:
        dom_hits = brand_hits(p.domain)
        if dom_hits:
            add("brand_lookalike", "medium", 0.25,
                f"Domain '{p.domain}' contains the brand name "
                f"'{sorted(dom_hits)[0]}' but is not that brand's own domain.")

    # Another website's address written inside the PATH:
    #   nobell.it/.../login.skype.com/...  -> the real host is nobell.it
    others = [d for d in embedded_domains(p.path)
              if parse_url(d).registered_domain != p.registered_domain]
    if others:
        shown = others[0]
        if brand_hits(shown):
            add("domain_in_path", "high", 0.35,
                f"The path contains the address '{shown}' to look like that site, "
                f"but the real website is {p.registered_domain}.")
        else:
            add("domain_in_path", "medium", 0.25,
                f"The path contains another website address ('{shown}'); "
                f"the real website is {p.registered_domain}.")

    if any(re.fullmatch(r"[0-9a-f]{20,}", seg) for seg in p.path.lower().split("/")):
        add("long_hex_token", "low", 0.10,
            "Path has a long random-looking token (phishing kits often give each victim a unique ID).")

    if f["num_subdomains"] >= 3:
        add("deep_subdomains", "medium", 0.20,
            f"{f['num_subdomains']} subdomain levels; often used to bury the real domain.")
    if f["suspicious_tld"]:
        add("risky_tld", "medium", 0.15, f".{p.suffix} is heavily abused for phishing.")
    if f["has_punycode"]:
        add("punycode", "high", 0.30, "Punycode (xn--) can disguise lookalike characters.")
    # entropy > 3.8 AND long host: short hosts naturally score odd, so the
    # length check avoids false alarms
    if f["entropy_host"] > 3.8 and len(p.host) > 15:
        add("high_entropy", "medium", 0.20,
            f"Host looks randomly generated (entropy {f['entropy_host']:.2f}).")
    if f["num_hyphens_host"] >= 3:
        add("many_hyphens", "low", 0.10, "Many hyphens in hostname (e.g. secure-login-bank).")
    if f["lure_word_count"] >= 2:
        add("lure_words", "low", 0.10, "Multiple credential-lure words in URL.")
    if f["nonstandard_port"]:
        add("odd_port", "low", 0.10, f"Non-standard port {p.port}.")
    if f["url_length"] > 90:
        add("long_url", "low", 0.05, f"Unusually long URL ({f['url_length']} chars).")

    score = min(sum(fl.weight for fl in flags), 1.0)
    return {"score": round(score, 3), "flags": [asdict(x) for x in flags]}