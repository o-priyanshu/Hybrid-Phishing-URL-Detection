"""
config.py  --  all settings in ONE place so you never hunt through code.

DATA FLOW
    Read by: app.py (create_app)
    Nothing here calls other files.

Paths are built from this file's own location, so the app works no matter
which folder you launch it from (VS Code terminal, double-click, etc.).
"""
import os

# Folder that contains this file = the project root ("phishguard/")
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Where Colab's trained Random Forest should be placed.
# If this file does not exist the app still runs in "rules-only" mode.
MODEL_PATH = os.path.join(BASE_DIR, "models", "model.pkl")

# Metadata written by the Colab notebook next to model.pkl (training mode,
# tuned blend settings, feature list). Optional: defaults are used if absent.
META_PATH = os.path.join(BASE_DIR, "models", "model_meta.json")

# Flask debug mode: auto-reload + detailed error pages.
# Environment variable lets you switch it off in production without editing code:
#   set PHISHGUARD_DEBUG=0   (Windows)   /   export PHISHGUARD_DEBUG=0  (Linux/Mac)
DEBUG = os.environ.get("PHISHGUARD_DEBUG", "1") == "1"
