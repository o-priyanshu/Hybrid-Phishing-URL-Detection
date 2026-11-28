# PhishGuard: Explainable Hybrid Phishing URL Detection

Real-time phishing URL detector combining **Stage 1: heuristic rules** with **Stage 2: a Random Forest**,
explained to the user with **rule flags** and **SHAP feature contributions**. Flask backend, plain HTML/CSS/JS front end.

## 1. Folder structure (what each file does)

```
phishguard/
├── app.py                  Flask entry point: loads model, builds detector, registers routes
├── config.py               Paths and debug switch
├── requirements.txt        Libraries (pin to your Colab versions!)
├── engine/                 The brain (no Flask code)
│   ├── urlparse_utils.py   Splits a URL into host/subdomain/domain/suffix/path (shared parser)
│   ├── features.py         23 numeric features for the Random Forest (+ vectorize())
│   ├── heuristics.py       Stage 1 rules -> human-readable flags + rule score
│   ├── explain.py          SHAP wrapper -> top features for ONE prediction
│   └── hybrid.py           Runs Stage 1 + Stage 2 + SHAP, blends scores, returns the final dict
├── routes/
│   └── predict.py          GET /, POST /api/analyze, GET /api/health
├── static/                 Plain front end (no templating)
│   ├── index.html          Page structure
│   ├── css/style.css       Looks
│   └── js/app.js           Calls the API and draws the result
├── models/                 PUT model.pkl AND model_meta.json HERE (from Colab)
├── notebooks/
│   └── train_colab.ipynb   Dataset build, EDA, training, SHAP, ablation, export
├── tests/
│   └── test_engine.py      23 automatic tests
└── docs/
    └── PAPER_NOTES.md      Paper outline, figure map, limitations, viva Q&A
```

## 2. Run the web app (VS Code)

```
python -m venv venv
venv\Scripts\activate            # Windows   (Linux/Mac: source venv/bin/activate)
pip install -r requirements.txt
python app.py                    # open http://127.0.0.1:5000
```
Without `models/model.pkl` the app runs in **rules-only mode** (the page says so). With the model it runs the full hybrid.

## 3. Train the model (Google Colab)

1. Zip your `engine/` folder as `engine.zip` (the zip must contain the `engine/` folder at top level).
2. Download the raw data (Tranco top list, PhishTank verified CSV, OpenPhish feed) and upload to `/content/data/`.
3. Open `notebooks/train_colab.ipynb`, run top to bottom. Decide `DATA_MODE` first (see below).
4. Download the zip it produces and copy **`model.pkl` and `model_meta.json`** into `models/`.
5. Pin the library versions printed at the end of the notebook in `requirements.txt`.
6. Copy nothing else by hand: `model_meta.json` carries the tuned blend settings and the data mode, and Flask reads them automatically.

**DATA_MODE (important):** Tranco gives bare domains; phishing feeds give full URLs. Mixed naively, the model learns "has a path = phishing".
`full_url` (recommended): set `RUN_CRAWL = True` once to collect legit URLs with paths, then switch the mode.
`host_only`: fair but weaker; Flask then feeds only the hostname to the model (handled automatically through `model_meta.json`).

## 4. Tests

```
python -m unittest discover -s tests -v
```

## 5. How a request flows

```
Browser (app.js) --POST {"url"}--> routes/predict.py --> HybridDetector.analyze()
   Stage 1: heuristics.run_rules(url)            -> rule score + flags
   Stage 2: features.vectorize -> RandomForest   -> phishing probability
            explain.ShapExplainer                -> top feature contributions
   blend: ml_weight*prob + (1-ml_weight)*rules, high-severity floor, thresholds -> verdict
<-- JSON {verdict, risk_score, heuristic_flags, model_factors, url_parts, ...} --
```

## 6. Editing rules of thumb
* Change a **feature** (features.py): you must retrain `model.pkl`. The app refuses a model whose feature list differs.
* Change a **rule** (heuristics.py): no retraining needed.
* Change **blend settings**: re-run Step 12 of the notebook (tuned on validation data), do not hand-pick.
* Only the URL **text** is analysed. The server never visits the link.
