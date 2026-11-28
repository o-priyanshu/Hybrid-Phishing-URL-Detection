"""
features.py  --  turn a URL into the 23 NUMBERS the Random Forest understands.

WHY THIS FILE EXISTS
    Machine-learning models cannot read text. They need a fixed list of
    numbers per URL. This file defines that list (FEATURE_NAMES) and the
    code that computes it.

DATA FLOW
    IN : URL string from the user (Flask)  OR  a URL row from the dataset (Colab)
    OUT: a list of 23 numbers in a FIXED order -> fed to model.predict_proba()

    URL string
       -> model_input()               (full URL / host / registered domain,
                                       depending on DATA_MODE; shared by Colab+Flask)
       -> urlparse_utils.parse_url()  (pieces)
       -> extract_features()          (dict: feature name -> number)
       -> vectorize()                 (list of numbers, order = FEATURE_NAMES)

    Called by: heuristics.run_rules(), hybrid.py, Colab training
    Calls    : urlparse_utils.parse_url

IMPORTANT RULE (read this before editing!)
    The Random Forest in model.pkl was trained on this exact feature logic.
    If you add, remove, reorder or CHANGE how a feature is computed, you MUST
    retrain the model. feature_fingerprint() detects this: Colab saves it in
    model_meta.json and hybrid.py refuses a model whose fingerprint differs.

WHAT CHANGED IN THIS VERSION
    * Brand and lure words are matched as WHOLE WORDS, not substrings
      ("chase" no longer matches "purchase", "apple" no longer matches
      "pineapple", "account" no longer matches "accounts.google.com").
    * Text is lower-cased before brand matching (/PayPal/ is now caught).
    * model_input() and feature_fingerprint() added.
    * Feature NAMES and ORDER are unchanged (still 23).

DEBUGGING TIP
    To see every feature for one URL:
        from engine.features import extract_features
        from engine.urlparse_utils import parse_url
        print(extract_features(parse_url("http://192.168.1.5/login")))
"""
import hashlib
import json
import math
import re
from collections import Counter

from .urlparse_utils import ParsedURL, parse_url

# ---- Word lists used by features and rules (edit to tune detection) -------
SHORTENERS = {"bit.ly", "tinyurl.com", "t.co", "goo.gl", "ow.ly", "is.gd",
              "buff.ly", "rebrand.ly", "cutt.ly", "shorturl.at", "tiny.cc"}
# TLDs (endings) that appear very often in phishing campaigns
SUSPICIOUS_TLDS = {"zip", "mov", "top", "xyz", "tk", "ml", "ga", "cf", "gq",
                   "click", "link", "work", "support", "country", "rest"}
# Brand names attackers like to impersonate
BRANDS = {"paypal", "apple", "microsoft", "google", "amazon", "netflix",
          "facebook", "instagram", "whatsapp", "dhl", "fedex", "chase",
          "wellsfargo", "hsbc", "binance", "coinbase", "dropbox", "linkedin",
          "skype", "outlook", "onedrive", "icloud", "yahoo", "ebay", "adobe",
          "telegram", "twitter", "docusign", "wetransfer", "zoom", "spotify",
          "airbnb", "usps", "santander", "barclays", "citibank", "americanexpress",
          "bankofamerica", "paytm", "phonepe", "sbi", "hdfc", "icici"}
# Words that try to make you type a password
LURE_WORDS = {"login", "signin", "verify", "secure", "account", "update",
              "confirm", "banking", "password", "wallet", "suspend", "unlock",
              "verification", "validate", "authenticate", "recover", "webscr",
              "signon", "credentials"}

# Data modes: what part of the URL the model sees (set in Colab, saved in
# model_meta.json, honoured by hybrid.py)
#   full_url    : the whole URL (best, needs legit URLs WITH paths)
#   host_only   : just the hostname
#   domain_only : just "domain.suffix" (fairest when legit data is Tranco domains,
#                 because Tranco has no subdomains but phishing hosts often do)
DATA_MODES = ("full_url", "host_only", "domain_only")

_ALPHA_RE = re.compile(r"[a-z]+")


def alpha_tokens(text: str) -> set:
    """Lower-case letter-only words in `text`: 'paypal-verify1.com' -> {paypal, verify, com}."""
    return set(_ALPHA_RE.findall(text.lower()))


def brand_hits(text: str) -> set:
    """Brand names that appear in `text` as whole words."""
    return BRANDS & alpha_tokens(text)


# Endings that identify a website address written INSIDE a path
# (e.g. ".../login.skype.com/..."). File extensions (php, png, css, js) are
# deliberately not here.
_EMBEDDED_TLDS = {"com", "net", "org", "edu", "gov", "info", "biz", "io", "co",
                  "me", "tv", "app", "dev", "in", "uk", "us", "de", "fr", "ru",
                  "cn", "jp", "br", "au", "ca", "it", "es", "nl", "xyz", "top",
                  "site", "online", "club", "live", "shop", "store", "support"}
_EMBEDDED_RE = re.compile(r"(?:[a-z0-9-]+\.)+[a-z]{2,24}")


def embedded_domains(path: str) -> list:
    """Website addresses written inside a URL path, lower-cased.

    '/x/login.SkyPe.com/en/' -> ['login.skype.com'].  A path that contains
    another site's address is a classic phishing trick: the user reads the
    familiar name but the real host is the part before the first '/'.
    """
    found = []
    for m in _EMBEDDED_RE.finditer(path.lower()):
        text = m.group(0)
        if text.rsplit(".", 1)[1] in _EMBEDDED_TLDS:
            found.append(text)
    return found


def shannon_entropy(s: str) -> float:
    """Measure how 'random' a string looks (higher = more random).

    IN : any string, e.g. "xk3j9qpz"
    OUT: a float. "aaaa" -> 0.0 (very predictable); random text -> ~3-4.5
    """
    if not s:
        return 0.0
    n = len(s)
    return -sum((c / n) * math.log2(c / n) for c in Counter(s).values())


def extract_features(p: ParsedURL) -> dict:
    """Compute all features for one parsed URL.

    IN : p (ParsedURL from parse_url)
    OUT: dict like {"url_length": 42, "has_ip_host": 0, ...}  (23 entries)

    Note: scheme (http/https) and 'www.' are NOT used on purpose. They mostly
    reflect HOW the dataset was collected, not whether a site is phishing,
    and would make the model look better than it really is (data leakage).
    """
    # "full" = the URL without scheme: host + path + ?query
    full = p.host + p.path + (("?" + p.query) if p.query else "")
    # Brand in the subdomain or path but NOT as a word of the real domain = faking
    outside = p.subdomain + "/" + p.path
    brand_in_domain = bool(brand_hits(p.domain))

    return {
        # ---- length features ----
        "url_length": len(full),
        "host_length": len(p.host),
        "path_length": len(p.path),
        "query_length": len(p.query),
        # ---- hostname structure ----
        "num_dots_host": p.host.count("."),
        "num_subdomains": len(p.subdomain.split(".")) if p.subdomain else 0,
        "num_hyphens_host": p.host.count("-"),
        "num_digits_host": sum(c.isdigit() for c in p.host),
        "digit_ratio_url": sum(c.isdigit() for c in full) / max(len(full), 1),
        # ---- classic red flags (0 = no, 1 = yes) ----
        "has_ip_host": int(p.is_ip),
        "has_at_symbol": int(bool(p.userinfo) or "@" in p.path),
        # ---- randomness ----
        "entropy_host": shannon_entropy(p.host),
        "entropy_path": shannon_entropy(p.path + p.query),
        # ---- URL shape ----
        "num_special_chars": len(re.findall(r"[?=&%_~#]", full)),
        "path_depth": p.path.count("/"),
        "has_double_slash_path": int("//" in p.path),
        # port None/80/443 are normal; anything else is odd
        "nonstandard_port": int(p.port not in (None, 80, 443)),
        # ---- lookup-list features ----
        "is_shortener": int(p.host in SHORTENERS),
        "suspicious_tld": int(p.suffix.split(".")[-1] in SUSPICIOUS_TLDS),
        "has_punycode": int("xn--" in p.host),
        "brand_outside_domain": int(bool(brand_hits(outside)) and not brand_in_domain),
        "lure_word_count": len(LURE_WORDS & alpha_tokens(full)),
        "longest_host_label": max((len(l) for l in p.host.split(".")), default=0),
    }


# The ORDERED list of feature names (the model expects this exact order).
FEATURE_NAMES = list(extract_features(parse_url("example.com")).keys())


def model_input(url: str, mode: str) -> str:
    """The text the model should see for `url` under a given data mode.

    Used by BOTH the Colab notebook (building the dataset) and hybrid.py
    (analysing a user's URL), so the two can never disagree.
    Raises ValueError for malformed URLs (caller decides what to do).
    """
    if mode == "full_url":
        return url
    p = parse_url(url)
    if mode == "host_only":
        return p.host
    if mode == "domain_only":
        return p.registered_domain
    raise ValueError(f"Unknown data mode {mode!r}; expected one of {DATA_MODES}")


def vectorize(url: str) -> list:
    """URL string -> list of 23 numbers for the model (order = FEATURE_NAMES)."""
    f = extract_features(parse_url(url))
    return [f[k] for k in FEATURE_NAMES]


# ---- Stale-model guard ----------------------------------------------------
_FINGERPRINT_URLS = (
    "google.com", "www.google.com", "mail.iitr.ac.in",
    "accounts.google.com/signin?continue=https://mail.google.com",
    "http://192.168.1.5/login", "http://0xC0A80101/",
    "http://user@evil.com:8080/a/b?c=1", "paypal.secure.evil.top/login?x=1",
    "https://paypal-verify.com/account/update", "bit.ly/3abc",
    "xn--pple-43d.com", "www.bbc.co.uk/news", "example.com/r?u=https://evil.com",
    "a.b.c.d.example.xyz/x//y", "https://github.com/microsoft/vscode",
    "shop.example.com/purchase/pineapple", "localhost", "evil.com\\@good.com/x",
    "nobell.it/70ffb52d079109dca5664cce6f317373782/login.SkyPe.com/en/cgi-bin/verification/login/70ffb52d",
)


def feature_fingerprint() -> str:
    """Short hash of the feature values for a fixed set of URLs.

    It changes whenever ANY feature or parser logic changes. Colab stores it
    in model_meta.json; hybrid.py compares it, so a model trained on old
    feature logic can never be loaded silently.
    """
    rows = [[round(float(v), 6) for v in vectorize(u)] for u in _FINGERPRINT_URLS]
    blob = json.dumps([FEATURE_NAMES, rows], sort_keys=True)
    return hashlib.sha256(blob.encode()).hexdigest()[:16]