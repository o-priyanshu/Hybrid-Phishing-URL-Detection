"""
explain.py  --  SHAP: explain what the RANDOM FOREST itself weighed.

WHY THIS FILE EXISTS
    heuristics.py explains the RULES. But the ML model decides using 23
    numbers in a way humans can't read. SHAP assigns each feature a "push":
    positive = pushed toward phishing, negative = pushed toward legitimate.

DATA FLOW
    IN : the trained Random Forest (loaded from models/model.pkl) and
         the 23-number vector of ONE url (from features.vectorize)
    OUT: list of the top-K features, e.g.
         [{"feature": "entropy_host", "label": "hostname randomness",
           "value": 4.1, "impact": 0.18, "direction": "phishing"}, ...]

    Flask startup : ShapExplainer(model, FEATURE_NAMES)   (create ONCE)
    Each request  : explainer.explain(vectorize(url))     (fast)

    Called by: hybrid.py / Flask
    Calls    : the external `shap` library (optional; app still works without it)

DEBUGGING TIP
    If explain() returns [] -> `shap` is not installed or failed to start.
    Check with:  python -c "import shap; print(shap.__version__)"
"""
import numpy as np

# Raw column names -> friendly text shown in the UI
FEATURE_LABELS = {
    "url_length": "URL length", "host_length": "hostname length",
    "path_length": "path length", "query_length": "query-string length",
    "num_dots_host": "dots in hostname", "num_subdomains": "subdomain depth",
    "num_hyphens_host": "hyphens in hostname", "num_digits_host": "digits in hostname",
    "digit_ratio_url": "share of digits in URL", "has_ip_host": "IP-address host",
    "has_at_symbol": "'@' symbol", "entropy_host": "hostname randomness",
    "entropy_path": "path randomness", "num_special_chars": "special characters",
    "path_depth": "path depth", "has_double_slash_path": "'//' inside path",
    "nonstandard_port": "non-standard port", "is_shortener": "URL shortener",
    "suspicious_tld": "high-abuse TLD", "has_punycode": "punycode characters",
    "brand_outside_domain": "brand name outside real domain",
    "lure_word_count": "credential-lure words", "longest_host_label": "longest hostname label",
}


def _phish_contribs(sv, row_idx, phish_idx):
    """Pull out the 'toward phishing' SHAP numbers for one sample.

    WHY: different `shap` versions return different shapes:
      old versions: a LIST with one array per class
      new versions: ONE 3-D array (samples, features, classes)
    This function hides that difference.

    IN : sv = raw output of shap_values(); row_idx = which sample (0 for us);
         phish_idx = column position of the "phishing" class (label 1)
    OUT: 1-D numpy array, one SHAP value per feature (length 23)
    """
    if isinstance(sv, list):                       # old format
        return np.asarray(sv[phish_idx])[row_idx]
    sv = np.asarray(sv)
    if sv.ndim == 3:                               # new format
        return sv[row_idx, :, phish_idx]
    return sv[row_idx]                             # single-output case


class ShapExplainer:
    """Wraps SHAP so the rest of the app needs only two lines of code."""

    def __init__(self, model, feature_names):
        """Create the explainer (do this ONCE at app start; it is slowish).

        IN : model = trained RandomForestClassifier
             feature_names = features.FEATURE_NAMES (same order as training)
        """
        self.names = feature_names
        # model.classes_ is e.g. [0, 1]; we need the position of class 1
        # (phishing) so we read the right column of SHAP output.
        self.phish_idx = list(model.classes_).index(1)
        try:
            import shap  # imported here so a missing library doesn't crash startup
            self._explainer = shap.TreeExplainer(model)
        except Exception:
            self._explainer = None   # explain() will return [] in this case

    def explain(self, vector, top_k=5):
        """Explain ONE prediction.

        IN : vector = list of 23 numbers (from features.vectorize(url))
             top_k  = how many features to return
        OUT: list of dicts, sorted by strongest influence first.
             impact > 0 -> pushed toward phishing; impact < 0 -> toward legit.
        """
        if self._explainer is None:
            return []
        # Model expects 2-D input: 1 row x 23 columns
        x = np.asarray(vector, dtype=float).reshape(1, -1)
        # check_additivity=False avoids a harmless rounding error on forests
        sv = self._explainer.shap_values(x, check_additivity=False)
        contrib = _phish_contribs(sv, 0, self.phish_idx)
        # argsort(-abs) = indices from biggest to smallest influence
        order = np.argsort(-np.abs(contrib))[:top_k]
        return [{
            "feature": self.names[i],
            "label": FEATURE_LABELS.get(self.names[i], self.names[i]),
            "value": float(x[0, i]),               # the feature's actual value
            "impact": round(float(contrib[i]), 4),
            "direction": "phishing" if contrib[i] > 0 else "legitimate",
        } for i in order]
