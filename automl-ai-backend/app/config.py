"""Settings read from the environment. Limits are sized for a single small instance."""
import os

from dotenv import load_dotenv

load_dotenv()


def _int(name: str, default: int) -> int:
    return int(os.getenv(name, str(default)))


# Required by the server; app.utils.mongodb_client refuses to start without it. The ML code alone does not need it.
MONGODB_URI = os.getenv("MONGODB_URI", "")
MONGODB_DB = os.getenv("MONGODB_DB", "automl_ai")
MONGODB_COLLECTION = os.getenv("MONGODB_COLLECTION", "ml_jobs")

# Optional. Without it the assistant answers 503 and everything else works.
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")

# AniExplorer is an add-on. Set to 0 to run the workbench without it.
ANIEXPLORER_ENABLED = os.getenv("ANIEXPLORER_ENABLED", "1").strip().lower() not in ("0", "false", "no", "off")

# Frontend URLs for CORS


def origins(*values: str) -> list[str]:
    """Addresses from comma-separated settings. A browser sends an origin without a trailing slash, so one is dropped."""
    return [u.strip().rstrip("/") for value in values for u in value.split(",") if u.strip()]


ALLOWED_ORIGINS = origins(
    os.getenv("FRONTEND_URLS", "http://localhost:5173"), os.getenv("PRODUCTION_FRONTEND_URL", "")
)

REQUEST_TIMEOUT_DEFAULT = _int("REQUEST_TIMEOUT_DEFAULT", 30)
# A case study's live run fits one model both ways, loading the libraries first on a server that has just started.
# Kept below the 90 seconds the web app waits.
LIVE_RUN_TIMEOUT = _int("LIVE_RUN_TIMEOUT", 75)

# Rate limits, requests per minute
RATE_LIMIT_UPLOAD_PER_SESSION = _int("RATE_LIMIT_UPLOAD_PER_SESSION", 2)
RATE_LIMIT_UPLOAD_PER_IP = _int("RATE_LIMIT_UPLOAD_PER_IP", 10)
RATE_LIMIT_OTHER_PER_SESSION = _int("RATE_LIMIT_OTHER_PER_SESSION", 120)
RATE_LIMIT_OTHER_PER_IP = _int("RATE_LIMIT_OTHER_PER_IP", 240)

SESSION_DAYS = 7

# Dataset limits
MAX_UPLOAD_BYTES = _int("MAX_UPLOAD_BYTES", 15 * 1024 * 1024)
# An XLSX file is a zip archive: its size on disk says little about the memory needed to read it.
MAX_XLSX_UNPACKED_BYTES = _int("MAX_XLSX_UNPACKED_BYTES", 64 * 1024 * 1024)
MAX_ROWS = _int("MAX_ROWS", 600_000)
MAX_COLUMNS = _int("MAX_COLUMNS", 200)
MAX_CELLS = _int("MAX_CELLS", 6_000_000)

# Recipe and training limits
MAX_STEPS = 40
MAX_FEATURES = _int("MAX_FEATURES", 500)
MAX_ONEHOT_CATEGORIES = 100
MAX_TRAIN_ROWS = _int("MAX_TRAIN_ROWS", 80_000)
MAX_SVM_ROWS = _int("MAX_SVM_ROWS", 10_000)
MAX_CONCURRENT_TRAINING_JOBS = _int("MAX_CONCURRENT_TRAINING_JOBS", 1)
MAX_QUEUED_TRAINING_JOBS = _int("MAX_QUEUED_TRAINING_JOBS", 3)

# Prediction limits
MAX_PREDICT_BYTES = _int("MAX_PREDICT_BYTES", 5 * 1024 * 1024)
MAX_PREDICT_ROWS = _int("MAX_PREDICT_ROWS", 10_000)
MAX_CONCURRENT_PREDICTIONS = _int("MAX_CONCURRENT_PREDICTIONS", 2)
# Reading a table is the largest short-lived use of memory: six 12 MB uploads at once took over 800 MB.
MAX_CONCURRENT_PARSES = _int("MAX_CONCURRENT_PARSES", 1)

# What is kept in this process's memory
MODEL_TTL_SECONDS = _int("MODEL_TTL_SECONDS", 45 * 60)
MAX_MODELS = _int("MAX_MODELS", 24)
MAX_MODELS_PER_SESSION = 8
MAX_MODEL_BYTES = _int("MAX_MODEL_BYTES", 40 * 1024 * 1024)
MAX_MODEL_TOTAL_BYTES = _int("MAX_MODEL_TOTAL_BYTES", 60 * 1024 * 1024)
MAX_CACHED_SESSIONS = _int("MAX_CACHED_SESSIONS", 20)
MAX_CACHED_DATA_BYTES = _int("MAX_CACHED_DATA_BYTES", 80 * 1024 * 1024)
