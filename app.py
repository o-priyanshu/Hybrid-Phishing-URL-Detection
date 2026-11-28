"""
app.py  --  Flask entry point. Run this file to start the website.

    python app.py        then open  http://127.0.0.1:5000

WHAT HAPPENS AT STARTUP (in order)
    1. config.py gives us MODEL_PATH
    2. hybrid.load_model(MODEL_PATH) -> trained model, or None if missing
       hybrid.load_meta(META_PATH)   -> training settings, or None if missing
    3. HybridDetector(model, meta)   -> ONE detector object, built once
    4. the detector is stored inside the Flask app, so every route can
       reach it with current_app.extensions["detector"]
    5. routes/predict.py is attached as a "blueprint" (a group of routes)

WHY AN "APP FACTORY" (create_app function)?
    It makes the app testable: a test can call create_app() with a fake
    model instead of the real file.

DATA FLOW
    Browser -> routes/predict.py -> HybridDetector.analyze() -> JSON -> Browser

    Calls: config, engine.hybrid, routes.predict
"""
from flask import Flask

import config
from engine.hybrid import HybridDetector, load_meta, load_model
from routes.predict import bp as predict_bp


def create_app(model=None, use_saved_model=True, meta=None):
    """Build and return the configured Flask app.

    IN : model           = a ready model object (used by tests); optional
         use_saved_model = if True and model is None, load models/model.pkl
         meta            = settings dict (tests); else read models/model_meta.json
    OUT: Flask app object
    """
    app = Flask(__name__)  # __name__ tells Flask where templates/ and static/ are

    if model is None and use_saved_model:
        model = load_model(config.MODEL_PATH)   # None if file is missing
        if meta is None:
            meta = load_meta(config.META_PATH)  # None if file is missing

    # Store the detector where all routes can find it (built ONCE, reused)
    app.extensions["detector"] = HybridDetector(model, meta)

    app.register_blueprint(predict_bp)          # attach the routes
    return app


if __name__ == "__main__":
    # Only runs with `python app.py`, not when imported by tests.
    create_app().run(debug=config.DEBUG)
