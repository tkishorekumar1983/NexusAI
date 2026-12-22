import os
from pathlib import Path
from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[3]
load_dotenv(PROJECT_ROOT / ".env")

APP_NAME = os.getenv(
    "APP_NAME",
    "Enterprise AI Knowledge & Agent Platform"
)

OLLAMA_BASE_URL = os.getenv(
    "OLLAMA_BASE_URL",
    "http://127.0.0.1:11434"
).rstrip("/")

DEFAULT_MODEL = os.getenv(
    "DEFAULT_MODEL",
    "llama3.2:3b"
)

OLLAMA_TIMEOUT = float(
    os.getenv("OLLAMA_TIMEOUT", "600")
)

MAX_GENERATION_TOKENS = int(
    os.getenv("MAX_GENERATION_TOKENS", "1024")
)

DATABASE_PATH = Path(
    os.getenv(
        "DATABASE_PATH",
        str(PROJECT_ROOT / "backend" / "storage" / "enterprise_ai.db")
    )
)

UPLOADS_DIR = Path(
    os.getenv(
        "UPLOADS_DIR",
        str(PROJECT_ROOT / "backend" / "storage" / "uploads")
    )
)
JWT_SECRET_KEY = os.getenv("JWT_SECRET_KEY", "")

JWT_ALGORITHM = os.getenv(
    "JWT_ALGORITHM",
    "HS256"
)

ACCESS_TOKEN_EXPIRE_MINUTES = int(
    os.getenv("ACCESS_TOKEN_EXPIRE_MINUTES", "30")
)

if not JWT_SECRET_KEY:
    raise RuntimeError(
        "JWT_SECRET_KEY is missing. Configure it in the project .env file."
    )

if len(JWT_SECRET_KEY) < 32:
    raise RuntimeError(
        "JWT_SECRET_KEY must contain at least 32 characters."
    )

if JWT_ALGORITHM != "HS256":
    raise RuntimeError(
        "Only HS256 is currently supported."
    )

if ACCESS_TOKEN_EXPIRE_MINUTES < 1:
    raise RuntimeError(
        "ACCESS_TOKEN_EXPIRE_MINUTES must be at least 1."
    )
# JWT Authentication Configuration

JWT_SECRET_KEY = os.getenv("JWT_SECRET_KEY", "")

JWT_ALGORITHM = os.getenv(
    "JWT_ALGORITHM",
    "HS256"
)

ACCESS_TOKEN_EXPIRE_MINUTES = int(
    os.getenv("ACCESS_TOKEN_EXPIRE_MINUTES", "30")
)

if not JWT_SECRET_KEY:
    raise RuntimeError(
        "JWT_SECRET_KEY is missing. Configure it in the project .env file."
    )

if len(JWT_SECRET_KEY) < 32:
    raise RuntimeError(
        "JWT_SECRET_KEY must contain at least 32 characters."
    )

if JWT_ALGORITHM != "HS256":
    raise RuntimeError(
        "Only HS256 is currently supported."
    )

if ACCESS_TOKEN_EXPIRE_MINUTES < 1:
    raise RuntimeError(
        "ACCESS_TOKEN_EXPIRE_MINUTES must be at least 1."
    )
