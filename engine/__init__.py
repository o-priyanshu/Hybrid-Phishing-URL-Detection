"""
engine/  --  the "brain" of PhishGuard (no Flask code lives here).

This file is empty on purpose: its only job is to tell Python
"this folder is a package", so you can write:
    from engine.features import vectorize

THE BIG PICTURE (how a URL travels through the engine)
------------------------------------------------------
    user types URL
         |
         v
    urlparse_utils.parse_url()   -> splits URL into host, path, domain, ...
         |
         +--------------------------+
         v                          v
    heuristics.run_rules()     features.vectorize()
    (Stage 1: rules)           (turns URL into 23 numbers)
         |                          |
         |                          v
         |                    Random Forest (model.pkl)   <- trained in Colab
         |                          |
         |                          v
         |                    explain.ShapExplainer       (why did the model decide?)
         v                          v
    "flags" (human reasons)    "model_factors" (top features)
          +-------- hybrid.py (NOT written yet) combines everything --------+

FILES IN THIS PACKAGE
    urlparse_utils.py : splits a URL into parts (used by everything else)
    features.py       : computes the 23 numeric features for the ML model
    heuristics.py     : Stage 1 rule engine, returns readable warning flags
    explain.py        : SHAP, explains the ML model's decision
"""
