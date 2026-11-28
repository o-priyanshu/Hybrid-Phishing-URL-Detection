"""
hybrid.py  --  the "conductor": runs Stage 1 + Stage 2 and merges the results.

WHY THIS FILE EXISTS
    Flask should NOT know how rules, ML and SHAP work. It should call ONE
    function and get ONE finished answer. This file is that single entry point.

DATA FLOW
    IN : a URL string (from the Flask route)
    OUT: one dict (JSON-ready) with the verdict, risk score and all reasons

        URL
         |-- heuristics.run_rules(url) -------> flags shown to the user  (Stage 1)
         |-- features.model_input(url, mode) -> text the model sees
         |        |-- vectorize() ------------> 23 numbers
         |        |-- model.predict_proba() --> ML probability           (Stage 2)
         |        |-- ShapExplainer.explain() -> top model factors       (XAI)
         v
      blend + allowlist + verdict  ->  result dict

MODEL METADATA (models/model_meta.json, written by the Colab notebook)
    data_mode            : "full_url" | "host_only" | "domain_only"
    feature_names        : checked against features.py
    feature_fingerprint  : checked against features.feature_fingerprint(), so a
                           model trained with OLD feature/parser logic is rejected
    best_hybrid_settings : {w, floor, thr, sus(optional)} tuned on validation data

WHAT CHANGED IN THIS VERSION
    1. "suspicious" cut-off no longer collapses to 0.05 when thr is 0.35.
       It uses best["sus"] if the notebook saved one, else max(0.6*thr, 0.15).
    2. Stale-model guard now covers parser/feature LOGIC (fingerprint).
    3. The rule score used in the blend is computed on the SAME text the
       notebook tuned it on (host / domain in those modes). The flags shown
       to the user still come from the full URL.
    4. Small allowlist of well-known legit sites (see ALLOW_* below).
    5. data_mode "domain_only" supported; model_input() is shared with Colab.
    6. RULE LIFT: in model mode the rules can still RAISE the verdict. A model
       that only sees the domain (domain_only / host_only) cannot see the path,
       so phishing such as  evil.it/x/login.skype.com/...  looked "safe".
       Now: final = max(blend, rule_lift), where rule_lift counts only
       medium/high flags of the FULL url (see heuristics.rule_lift).

HOW THE FINAL SCORE IS BUILT
    1. blend  = w * ml_probability + (1 - w) * rule_score
    2. safety floor: if ANY "high" rule fired, final >= floor
    3. rule lift: final = max(final, rule_lift(flags of the full url))
    4. allowlist: a trusted site (no '@', no redirect-looking query) is capped
       below the "suspicious" cut-off
    5. verdict: < suspicious_at safe, < phishing_at suspicious, else phishing
"""
import time

from .explain import ShapExplainer
from .features import DATA_MODES, FEATURE_NAMES, feature_fingerprint, model_input, vectorize
from .heuristics import rule_lift, run_rules
from .urlparse_utils import parse_url

# ---- Default settings (used when model_meta.json has no tuned values) ------
ML_WEIGHT = 0.70
HIGH_FLAG_FLOOR = 0.50
SUSPICIOUS_AT = 0.35
PHISHING_AT = 0.65
MAX_URL_LEN = 2048

# ---- Allowlist -------------------------------------------------------------
# ALLOW_DOMAINS: the whole registered domain is trusted (all subdomains).
# ALLOW_HOSTS  : only this exact host is trusted (use for domains that also
#                host user content, e.g. docs.google.com / forms: NOT listed).
# Never add free-hosting or user-content domains (github.io, blogspot.com,
# web.app, sites.google.com, ...): anyone can publish phishing there.
# "www." is stripped by the parser, so write entries without it.
ALLOW_DOMAINS = {
    "wikipedia.org", "microsoft.com", "apple.com", "amazon.com", "amazon.in",
    "paypal.com", "netflix.com", "nytimes.com", "bbc.com", "bbc.co.uk",
    "mozilla.org", "python.org", "stackoverflow.com", "anthropic.com",
    "openai.com", "flipkart.com", "irctc.co.in", "sbi.co.in", "hdfcbank.com",
    "icicibank.com", "uidai.gov.in", "incometax.gov.in", "india.gov.in",
}
ALLOW_HOSTS = {
    "google.com", "accounts.google.com", "mail.google.com", "maps.google.com",
    "youtube.com", "github.com",
}


def load_model(path: str):
    """Load the trained Random Forest saved from Colab (None if file missing)."""
    import os
    if not os.path.exists(path):
        return None
    import joblib
    return joblib.load(path)


def load_meta(path: str):
    """Load model_meta.json written by the Colab notebook (None if missing)."""
    import json
    import os
    if not os.path.exists(path):
        return None
    with open(path, encoding="utf-8") as f:
        return json.load(f)


class HybridDetector:
    """Holds the model + explainer so they are created ONCE, not per request."""

    def __init__(self, model=None, meta=None, allow_domains=None, allow_hosts=None):
        self.model = model
        self.explainer = None
        meta = meta or {}
        self.allow_domains = set(ALLOW_DOMAINS if allow_domains is None else allow_domains)
        self.allow_hosts = set(ALLOW_HOSTS if allow_hosts is None else allow_hosts)

        self.data_mode = meta.get("data_mode", "full_url")
        if self.data_mode not in DATA_MODES:
            raise ValueError(f"Unknown data_mode {self.data_mode!r} in model_meta.json.")

        # Blend settings: module defaults, overridden by values tuned in Colab
        self.ml_weight = ML_WEIGHT
        self.floor = HIGH_FLAG_FLOOR
        self.phishing_at = PHISHING_AT
        self.suspicious_at = SUSPICIOUS_AT
        best = meta.get("best_hybrid_settings")
        if model is not None and best:
            self.ml_weight = float(best["w"])
            self.floor = float(best["floor"])
            self.phishing_at = float(best["thr"])
            if best.get("sus") is not None:
                self.suspicious_at = float(best["sus"])
            else:
                # proportional band; never above the phishing cut-off
                self.suspicious_at = min(max(self.phishing_at * 0.6, 0.15), self.phishing_at)

        if model is not None:
            if meta.get("feature_names") not in (None, FEATURE_NAMES):
                raise ValueError("model_meta.json feature_names differ from features.py. "
                                 "Retrain the model in Colab with the CURRENT engine/.")
            if meta.get("feature_fingerprint") != feature_fingerprint():
                raise ValueError(
                    "This model was trained with different feature/parser logic than the "
                    "current engine/ (or model_meta.json has no feature_fingerprint). "
                    "Retrain in Colab with the CURRENT engine/ and save "
                    "'feature_fingerprint': feature_fingerprint() in model_meta.json.")
            expected = getattr(model, "n_features_in_", len(FEATURE_NAMES))
            if expected != len(FEATURE_NAMES):
                raise ValueError(f"Model expects {expected} features but features.py "
                                 f"produces {len(FEATURE_NAMES)}. Retrain in Colab.")
            self.phish_idx = list(model.classes_).index(1)
            self.explainer = ShapExplainer(model, FEATURE_NAMES)

    @property
    def mode(self) -> str:
        return "hybrid" if self.model is not None else "rules-only"

    def _verdict(self, score: float) -> str:
        if score >= self.phishing_at:
            return "phishing"
        if score >= self.suspicious_at:
            return "suspicious"
        return "safe"

    def _is_allowlisted(self, pu) -> bool:
        """True for a trusted host with no sign of the usual abuse tricks."""
        if pu.is_ip or pu.userinfo or not pu.host:
            return False
        if pu.port not in (None, 80, 443):
            return False
        blob = (pu.path + "?" + pu.query).lower()
        # open-redirect style links (google.com/url?q=http://evil...) are NOT trusted
        if "http" in blob or "@" in blob or "//" in pu.path or "%2f%2f" in blob:
            return False
        return pu.host in self.allow_hosts or pu.registered_domain in self.allow_domains

    def analyze(self, url: str) -> dict:
        """Analyze ONE url. This is the function Flask calls.

        OUT keys: ok, url, verdict, risk_score (0-100), ml_probability,
                  heuristic_score, heuristic_flags, model_factors, url_parts,
                  thresholds, mode, data_mode, allowlisted, latency_ms
        """
        start = time.perf_counter()
        url = (url or "").strip()

        # ---- 1. Validate input ----
        if not url:
            return {"ok": False, "error": "Please enter a URL."}
        if len(url) > MAX_URL_LEN:
            return {"ok": False, "error": f"URL longer than {MAX_URL_LEN} characters."}
        try:
            pu = parse_url(url)
            model_in = model_input(url, self.data_mode)
        except ValueError:
            return {"ok": False, "error": "Could not parse this URL (malformed)."}

        # ---- 2. Stage 1: rules (flags for the user come from the full URL) ----
        rules = run_rules(url)
        # The blend must use rules computed on the same text the notebook tuned
        # them on, otherwise the tuned weights do not apply.
        score_rules = rules
        if self.model is not None and self.data_mode != "full_url":
            score_rules = run_rules(model_in)
        h_score = score_rules["score"]

        # ---- 3. Stage 2: ML + SHAP ----
        ml_prob, factors = None, []
        if self.model is not None:
            vec = vectorize(model_in)
            ml_prob = float(self.model.predict_proba([vec])[0][self.phish_idx])
            factors = self.explainer.explain(vec)

        # ---- 4. Combine ----
        if ml_prob is None:
            final = h_score
        else:
            final = self.ml_weight * ml_prob + (1 - self.ml_weight) * h_score
        if any(f["severity"] == "high" for f in score_rules["flags"]):
            final = max(final, self.floor)
        # Rule lift: rules may raise, never lower, the verdict. This is what
        # catches path tricks that a domain/host-only model cannot see.
        if self.model is not None:
            final = max(final, rule_lift(rules["flags"]))
        final = min(max(final, 0.0), 1.0)

        # ---- 5. Allowlist cap ----
        allowlisted = self._is_allowlisted(pu)
        if allowlisted:
            final = min(final, max(self.suspicious_at - 0.01, 0.0))

        url_parts = {
            "userinfo": pu.userinfo, "host": pu.host, "is_ip": pu.is_ip,
            "subdomain": pu.subdomain, "domain": pu.domain, "suffix": pu.suffix,
            "path": pu.path + (("?" + pu.query) if pu.query else ""),
        }

        return {
            "ok": True,
            "url": url,
            "url_parts": url_parts,
            "thresholds": {"suspicious": self.suspicious_at, "phishing": self.phishing_at},
            "verdict": self._verdict(final),
            "risk_score": round(final * 100, 1),
            "ml_probability": None if ml_prob is None else round(ml_prob, 4),
            "heuristic_score": rules["score"],
            "heuristic_flags": rules["flags"],
            "model_factors": factors,
            "mode": self.mode,
            "data_mode": self.data_mode,
            "allowlisted": allowlisted,
            "latency_ms": round((time.perf_counter() - start) * 1000, 2),
        }