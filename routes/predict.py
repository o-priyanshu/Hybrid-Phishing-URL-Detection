"""
routes/predict.py  --  the web endpoints (what the browser can ask for).

ENDPOINTS
    GET  /             -> the web page (static/index.html, plain HTML/CSS/JS)
    POST /api/analyze  -> analyze one URL, returns JSON
    GET  /api/health   -> quick "is the server alive and which mode?" check

DATA FLOW FOR /api/analyze
    browser JavaScript  --POST {"url": "..."}-->  analyze()
        -> detector.analyze(url)            (engine/hybrid.py does all the work)
        -> jsonify(result)  --JSON-->  browser JavaScript draws the result

SECURITY NOTES (good viva material)
    * We only ANALYZE THE TEXT of the URL. We never open/fetch it, so the
      server cannot be tricked into contacting internal addresses (SSRF) or
      downloading malware.
    * Input is validated inside HybridDetector.analyze (empty / too long).
    * The page shows the user's URL back to them, so static/js/app.js uses
      textContent (never innerHTML) to prevent XSS.

    Called by: Flask (registered in app.py)
    Calls    : the detector stored in current_app.extensions["detector"]
"""
from flask import Blueprint, current_app, jsonify, request, send_from_directory

# A Blueprint = a named bundle of routes, attached to the app in app.py
bp = Blueprint("predict", __name__)


def _detector():
    """Fetch the single HybridDetector created in app.create_app()."""
    return current_app.extensions["detector"]


@bp.get("/")
def index():
    """Send the plain HTML page. Flask does NO templating here: the page is a
    normal static file; its JavaScript asks /api/health for the engine mode.
    (CSS and JS are served by Flask's built-in /static/... route.)"""
    return send_from_directory(current_app.static_folder, "index.html")


@bp.post("/api/analyze")
def analyze():
    """Analyze a URL sent as JSON: {"url": "http://..."}.

    OUT: 200 + result dict on success
         400 + {"ok": false, "error": "..."} if the input is bad
    """
    # silent=True -> returns None instead of crashing on invalid/missing JSON
    data = request.get_json(silent=True) or {}
    url = data.get("url", "")
    if not isinstance(url, str):          # e.g. {"url": 123} or a list
        return jsonify({"ok": False, "error": "'url' must be a string."}), 400

    result = _detector().analyze(url)
    return jsonify(result), (200 if result["ok"] else 400)


@bp.get("/api/health")
def health():
    """Tiny status endpoint, handy while debugging deployment."""
    return jsonify({"status": "ok", "mode": _detector().mode})
