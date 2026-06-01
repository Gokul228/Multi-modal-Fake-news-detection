"""Load settings from environment (PyCharm Run/Debug → Environment variables, or a .env file)."""
import os
from pathlib import Path

try:
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:
    pass

BASE_DIR = Path(__file__).resolve().parent

MYSQL_HOST = os.environ.get("MYSQL_HOST", "localhost")
MYSQL_USER = os.environ.get("MYSQL_USER", "root")
MYSQL_PASSWORD = os.environ.get("MYSQL_PASSWORD", "")
MYSQL_DATABASE = os.environ.get("MYSQL_DATABASE", "25fakenews")
# Older MySQL (e.g. 5.0) has no utf8mb4; mysql-connector defaults to utf8mb4 and fails with error 1115.
MYSQL_CHARSET = os.environ.get("MYSQL_CHARSET", "utf8")

# Matches your repo folder name (capital S)
STATIC_DIR = BASE_DIR / "Static"
UPLOAD_DIR = STATIC_DIR / "uploads"

MODEL_PATH = os.environ.get("MODEL_PATH", str(BASE_DIR / "model.pt"))
BERT_MODEL_NAME = os.environ.get("BERT_MODEL_NAME", "distilbert-base-uncased")
IMAGE_MODEL_PATH = os.environ.get("IMAGE_MODEL_PATH", str(BASE_DIR / "xception.h5"))

# Text model inference (DistilBERT max positions 512). Old app used 30 tokens — too short.
TEXT_MAX_LEN = min(int(os.environ.get("TEXT_MAX_LEN", "128")), 512)
# Below this softmax max (e.g. 0.58), show "Uncertain" instead of forcing Fake/Real.
TEXT_CONFIDENCE_THRESHOLD = float(os.environ.get("TEXT_CONFIDENCE_THRESHOLD", "0.58"))

# Admin panel (override in .env for production)
ADMIN_USERNAME = (os.environ.get("ADMIN_USERNAME") or "admin").strip()
ADMIN_PASSWORD = (os.environ.get("ADMIN_PASSWORD") or "admin").strip()
