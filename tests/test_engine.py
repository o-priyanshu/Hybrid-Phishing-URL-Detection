"""
tests/test_engine.py  --  automatic checks that the engine behaves correctly.

HOW TO RUN (from the phishguard/ folder, venv active):
    python -m unittest discover -s tests -v

WHY TESTS HELP YOUR PROJECT
    * Prove to your examiner that each rule/feature does what you claim.
    * Catch mistakes immediately after you edit features.py or heuristics.py.
    The ML part is tested only if scikit-learn is installed; the tiny model
    used here is trained on 10 example URLs (it is NOT the real model).

WHAT THE NEW TESTS GUARD AGAINST (the real-world false positives / negatives)
    * "www." changing features, multi-part suffixes (ac.in, gov.in) misparsed
    * brand / lure words matching INSIDE other words (purchase, pineapple, accounts)
    * brand names in a path being treated like impersonation
    * the "suspicious" threshold collapsing to 0.05
    * a model trained on old feature logic being loaded silently
"""
import unittest

from engine.features import (FEATURE_NAMES, feature_fingerprint, model_input,
                             shannon_entropy, vectorize)
from engine.heuristics import run_rules
from engine.hybrid import HybridDetector
from engine.urlparse_utils import parse_url


def feat(url):
    """Feature dict for one URL (name -> value)."""
    return dict(zip(FEATURE_NAMES, vectorize(url)))


def good_meta(**extra):
    """A model_meta.json that passes the stale-model checks."""
    meta = {"feature_names": FEATURE_NAMES, "feature_fingerprint": feature_fingerprint()}
    meta.update(extra)
    return meta


class ParserTests(unittest.TestCase):
    def test_splits_parts(self):
        p = parse_url("http://user@a.b.paypal.co.uk:8080/x/y?q=1")
        self.assertEqual((p.subdomain, p.domain, p.suffix), ("a.b", "paypal", "co.uk"))
        self.assertEqual((p.userinfo, p.port, p.path, p.query), ("user", 8080, "/x/y", "q=1"))

    def test_scheme_is_optional(self):
        self.assertEqual(parse_url("example.com/a").host, "example.com")

    def test_ip_detection_including_disguised(self):
        for host in ("192.168.1.5", "3232235777", "0xC0A80101"):
            self.assertTrue(parse_url(f"http://{host}/").is_ip, host)
        self.assertFalse(parse_url("http://example.com/").is_ip)

    def test_malformed_url_raises_valueerror(self):
        with self.assertRaises(ValueError):
            parse_url("http://[::1")

    def test_www_is_stripped(self):
        p = parse_url("https://www.google.com/x")
        self.assertEqual((p.host, p.subdomain, p.domain), ("google.com", "", "google"))
        self.assertEqual(parse_url("www.com").host, "www.com")   # not a real "www." prefix

    def test_multi_part_suffixes(self):
        p = parse_url("mail.iitr.ac.in")
        self.assertEqual((p.subdomain, p.domain, p.suffix), ("mail", "iitr", "ac.in"))
        p = parse_url("https://uidai.gov.in/x")
        self.assertEqual((p.subdomain, p.domain, p.suffix), ("", "uidai", "gov.in"))
        self.assertEqual(parse_url("www.bbc.co.uk/news").registered_domain, "bbc.co.uk")

    def test_scheme_inside_query_does_not_break_host(self):
        p = parse_url("example.com/redirect?u=https://evil.com")
        self.assertEqual((p.host, p.query), ("example.com", "u=https://evil.com"))

    def test_backslash_is_a_slash(self):
        self.assertEqual(parse_url("http://evil.com\\@good.com/x").host, "evil.com")

    def test_single_label_host(self):
        p = parse_url("http://localhost:5000/")
        self.assertEqual((p.domain, p.suffix, p.registered_domain), ("localhost", "", "localhost"))

    def test_unicode_host_becomes_punycode(self):
        self.assertEqual(parse_url("http://münchen.de/").host, "xn--mnchen-3ya.de")

    def test_registered_domain(self):
        self.assertEqual(parse_url("a.b.paypal.co.uk").registered_domain, "paypal.co.uk")
        self.assertEqual(parse_url("http://1.2.3.4/x").registered_domain, "1.2.3.4")


class FeatureTests(unittest.TestCase):
    def test_vector_length_matches_names(self):
        self.assertEqual(len(vectorize("example.com/a?b=1")), len(FEATURE_NAMES))
        self.assertEqual(len(FEATURE_NAMES), 23)

    def test_entropy_bounds(self):
        self.assertEqual(shannon_entropy(""), 0.0)
        self.assertEqual(shannon_entropy("aaaa"), 0.0)
        self.assertGreater(shannon_entropy("abcdefgh"), 2.9)

    def test_scheme_and_www_do_not_change_features(self):
        # Guards against dataset leakage: http vs https and www must not matter
        self.assertEqual(vectorize("http://example.com/a"), vectorize("https://example.com/a"))
        self.assertEqual(vectorize("www.example.com/a"), vectorize("example.com/a"))

    def test_subdomain_count(self):
        self.assertEqual(feat("a.b.c.d.example.com")["num_subdomains"], 4)
        self.assertEqual(feat("mail.iitr.ac.in")["num_subdomains"], 1)

    def test_brand_words_match_whole_words_only(self):
        self.assertEqual(feat("shop.example.com/purchase/pineapple")["brand_outside_domain"], 0)
        self.assertEqual(feat("paypal.evil.com/x")["brand_outside_domain"], 1)
        self.assertEqual(feat("evil.com/PayPal/login")["brand_outside_domain"], 1)   # case-insensitive
        self.assertEqual(feat("login.paypal.com/x")["brand_outside_domain"], 0)      # real brand domain

    def test_lure_words_match_whole_words_only(self):
        self.assertEqual(feat("accounts.google.com")["lure_word_count"], 0)
        self.assertEqual(feat("evil.com/login/verify")["lure_word_count"], 2)

    def test_model_input_modes(self):
        self.assertEqual(model_input("www.a.b.com/x?y=1", "full_url"), "www.a.b.com/x?y=1")
        self.assertEqual(model_input("www.a.b.com/x?y=1", "host_only"), "a.b.com")
        self.assertEqual(model_input("www.a.b.com/x?y=1", "domain_only"), "b.com")
        self.assertEqual(model_input("http://1.2.3.4/x", "domain_only"), "1.2.3.4")
        with self.assertRaises(ValueError):
            model_input("example.com", "nonsense")

    def test_fingerprint_is_stable_and_short(self):
        fp = feature_fingerprint()
        self.assertEqual(fp, feature_fingerprint())
        self.assertEqual(len(fp), 16)


class RuleTests(unittest.TestCase):
    def rules(self, url):
        return {f["rule"] for f in run_rules(url)["flags"]}

    def test_clean_url_has_no_flags(self):
        self.assertEqual(self.rules("https://www.wikipedia.org/wiki/Phishing"), set())

    def test_genuine_sites_are_not_flagged(self):
        # Regression tests for the substring / subdomain false positives
        for url in ("https://accounts.google.com/signin",
                    "https://shop.example.com/purchase/pineapple",
                    "https://mail.iitr.ac.in/"):
            self.assertEqual(self.rules(url), set(), url)

    def test_raw_ip(self):
        self.assertIn("raw_ip", self.rules("http://192.168.1.5/login"))

    def test_at_symbol(self):
        self.assertIn("at_symbol", self.rules("http://google.com@evil.com/"))

    def test_shortener(self):
        self.assertIn("shortener", self.rules("http://bit.ly/abc"))

    def test_brand_impersonation_but_not_real_brand(self):
        self.assertIn("brand_impersonation", self.rules("http://paypal.evil-site.com/login"))
        self.assertNotIn("brand_impersonation", self.rules("https://www.paypal.com/signin"))

    def test_brand_in_path_is_only_medium(self):
        flags = run_rules("https://github.com/microsoft/vscode")["flags"]
        self.assertEqual([f["rule"] for f in flags], ["brand_in_path"])
        self.assertEqual(flags[0]["severity"], "medium")

    def test_brand_lookalike_domain(self):
        self.assertIn("brand_lookalike", self.rules("https://paypal-verify.com/account/update"))
        self.assertNotIn("brand_lookalike", self.rules("https://www.paypal.com/signin"))

    def test_reported_skype_phishing_url(self):
        # Real miss: model saw only "nobell.it", rules saw nothing in the path
        url = ("nobell.it/70ffb52d079109dca5664cce6f317373782/login.SkyPe.com/"
               "en/cgi-bin/verification/login/70ffb52d")
        found = self.rules(url)
        for rule in ("domain_in_path", "brand_in_path", "lure_words", "long_hex_token"):
            self.assertIn(rule, found)
        self.assertGreaterEqual(run_rules(url)["score"], 0.65)

    def test_domain_in_path_has_no_false_positives(self):
        for url in ("https://example.com/docs/example.com/x",      # same site
                    "https://site.com/static/app.min.js",          # file names
                    "https://cdn.example.org/img/logo.png"):
            self.assertNotIn("domain_in_path", self.rules(url), url)

    def test_at_sign_in_path_is_not_a_high_flag(self):
        flags = run_rules("https://medium.com/@someone/post")["flags"]
        self.assertEqual([f["rule"] for f in flags], ["at_in_path"])
        self.assertEqual(flags[0]["severity"], "low")

    def test_score_is_capped_at_one(self):
        r = run_rules("http://paypal.secure-login.verify.account.evil.top/update")
        self.assertLessEqual(r["score"], 1.0)


class HybridRulesOnlyTests(unittest.TestCase):
    def setUp(self):
        self.d = HybridDetector(None)          # no model -> rules-only mode

    def test_mode(self):
        self.assertEqual(self.d.mode, "rules-only")

    def test_bad_inputs_are_rejected_not_crashed(self):
        for bad in ("", "   ", "x" * 5000, "http://[::1"):
            r = self.d.analyze(bad)
            self.assertFalse(r["ok"], bad[:20])
            self.assertIn("error", r)

    def test_result_shape(self):
        r = self.d.analyze("http://192.168.1.5/login")
        for key in ("verdict", "risk_score", "heuristic_flags", "model_factors",
                    "url_parts", "thresholds", "latency_ms", "allowlisted"):
            self.assertIn(key, r)

    def test_high_flag_floor_prevents_safe_verdict(self):
        self.assertNotEqual(self.d.analyze("http://192.168.1.5/login")["verdict"], "safe")

    def test_unknown_data_mode_is_rejected(self):
        with self.assertRaises(ValueError):
            HybridDetector(None, {"data_mode": "bogus"})


class AllowlistTests(unittest.TestCase):
    def setUp(self):
        self.d = HybridDetector(None)

    def test_trusted_site_is_safe_even_with_informational_flags(self):
        r = self.d.analyze("https://github.com/microsoft/vscode")
        self.assertTrue(r["allowlisted"])
        self.assertEqual(r["verdict"], "safe")

    def test_subdomain_of_allowed_domain(self):
        self.assertTrue(self.d.analyze("https://en.wikipedia.org/wiki/Cat")["allowlisted"])

    def test_user_content_hosts_are_not_trusted(self):
        for url in ("https://docs.google.com/forms/d/abc", "https://someone.github.io/login"):
            self.assertFalse(self.d.analyze(url)["allowlisted"], url)

    def test_redirect_and_at_tricks_defeat_the_allowlist(self):
        for url in ("https://google.com/url?q=http://evil.top",
                    "http://google.com@evil.com/",
                    "http://192.168.1.5/login",
                    "https://wikipedia.org:8443/x"):
            r = self.d.analyze(url)
            self.assertFalse(r["allowlisted"], url)
        self.assertNotEqual(self.d.analyze("http://google.com@evil.com/")["verdict"], "safe")


class HybridWithModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            from sklearn.ensemble import RandomForestClassifier
        except ImportError:
            raise unittest.SkipTest("scikit-learn not installed")
        good = ["google.com/a", "bbc.co.uk/news", "github.com/u/r", "wikipedia.org/wiki/Cat", "amazon.com/dp/B00"]
        bad = ["192.168.1.5/login", "paypal.secure-login.verify.evil.top/a", "user@bit.ly/x",
               "xk3j9qpzvb8w2.top/verify/account", "1.2.3.4:8080/signin/update"]
        cls.model = RandomForestClassifier(n_estimators=20, random_state=0).fit(
            [vectorize(u) for u in good + bad], [0] * 5 + [1] * 5)

    def test_hybrid_mode_returns_probability(self):
        r = HybridDetector(self.model, good_meta()).analyze("http://paypal.secure-login.evil.top/x")
        self.assertEqual(r["mode"], "hybrid")
        self.assertTrue(0.0 <= r["ml_probability"] <= 1.0)

    def test_wrong_feature_count_is_rejected(self):
        class Fake:
            n_features_in_ = 5
            classes_ = [0, 1]
        with self.assertRaises(ValueError):
            HybridDetector(Fake(), good_meta())

    def test_stale_feature_names_in_meta_are_rejected(self):
        with self.assertRaises(ValueError):
            HybridDetector(self.model, {"feature_names": ["old_feature"]})

    def test_missing_or_wrong_fingerprint_is_rejected(self):
        # Same feature names but trained with old parser/feature logic
        with self.assertRaises(ValueError):
            HybridDetector(self.model, {"feature_names": FEATURE_NAMES})
        with self.assertRaises(ValueError):
            HybridDetector(self.model, good_meta(feature_fingerprint="0000000000000000"))

    def test_app_refuses_stale_model(self):
        from app import create_app
        with self.assertRaises(ValueError):
            create_app(model=self.model, meta={})

    def test_meta_overrides_settings_and_host_only_mode(self):
        meta = good_meta(data_mode="host_only",
                         best_hybrid_settings={"w": 0.6, "floor": 0.0, "thr": 0.5})
        d = HybridDetector(self.model, meta)
        self.assertEqual((d.ml_weight, d.floor, d.phishing_at), (0.6, 0.0, 0.5))
        r = d.analyze("http://example.com/some/long/path?x=1")
        self.assertTrue(r["ok"])
        self.assertEqual(r["data_mode"], "host_only")

    def test_domain_only_mode_works(self):
        d = HybridDetector(self.model, good_meta(data_mode="domain_only"))
        r = d.analyze("https://mail.iitr.ac.in/inbox")
        self.assertTrue(r["ok"])
        self.assertEqual(r["data_mode"], "domain_only")

    def test_suspicious_threshold_does_not_collapse(self):
        # Regression: thr 0.35 used to give suspicious_at = 0.05
        d = HybridDetector(self.model, good_meta(
            best_hybrid_settings={"w": 1.0, "floor": 0.0, "thr": 0.35}))
        self.assertAlmostEqual(d.suspicious_at, 0.21)
        self.assertLess(d.suspicious_at, d.phishing_at)

    def test_explicit_suspicious_value_from_meta_is_used(self):
        d = HybridDetector(self.model, good_meta(
            best_hybrid_settings={"w": 1.0, "floor": 0.0, "thr": 0.5, "sus": 0.2}))
        self.assertEqual(d.suspicious_at, 0.2)

    def test_rules_can_lift_verdict_when_model_cannot_see_the_path(self):
        # domain_only model sees just "nobell.it"; the path rules must still catch it
        url = ("nobell.it/70ffb52d079109dca5664cce6f317373782/login.SkyPe.com/"
               "en/cgi-bin/verification/login/70ffb52d")
        for mode in ("domain_only", "host_only", "full_url"):
            d = HybridDetector(self.model, good_meta(data_mode=mode))
            r = d.analyze(url)
            self.assertNotEqual(r["verdict"], "safe", mode)
            self.assertGreaterEqual(r["risk_score"], 65.0, mode)

    def test_weak_flags_alone_do_not_lift(self):
        d = HybridDetector(self.model, good_meta(data_mode="domain_only"))
        r = d.analyze("https://example.com:8443/" + "a" * 90)    # odd_port + long_url (low only)
        self.assertLess(r["risk_score"], 30.0)

    def test_allowlist_caps_the_model_score(self):
        d = HybridDetector(self.model, good_meta())
        r = d.analyze("https://github.com/microsoft/vscode")
        self.assertTrue(r["allowlisted"])
        self.assertEqual(r["verdict"], "safe")


class FlaskApiTests(unittest.TestCase):
    def setUp(self):
        from app import create_app
        self.client = create_app(use_saved_model=False).test_client()

    def test_home_page_and_static_files(self):
        for path in ("/", "/static/css/style.css", "/static/js/app.js"):
            r = self.client.get(path)
            self.assertEqual(r.status_code, 200, path)
            r.close()

    def test_analyze_ok_and_errors(self):
        ok = self.client.post("/api/analyze", json={"url": "http://192.168.1.5/login"})
        self.assertEqual(ok.status_code, 200)
        self.assertEqual(self.client.post("/api/analyze", json={"url": ""}).status_code, 400)
        self.assertEqual(self.client.post("/api/analyze", json={"url": 123}).status_code, 400)
        self.assertEqual(self.client.post("/api/analyze", data="not json").status_code, 400)


if __name__ == "__main__":
    unittest.main()