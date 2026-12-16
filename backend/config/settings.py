import os
from pathlib import Path

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR.parent / ".env")


def env_bool(name: str, default: bool = False) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def env_list(name: str, default: list[str] | None = None) -> list[str]:
    raw = os.getenv(name)
    if raw is None:
        return list(default or [])
    return [item.strip() for item in raw.split(",") if item.strip()]


# Core Django
SECRET_KEY = os.getenv("DJANGO_SECRET_KEY", "local-development-only")
DEBUG = env_bool("DJANGO_DEBUG", default=False)
ALLOWED_HOSTS = env_list("DJANGO_ALLOWED_HOSTS", default=["localhost", "127.0.0.1"])
CORS_ALLOWED_ORIGINS = env_list("CORS_ALLOWED_ORIGINS", default=["http://localhost:5173"])

# Careers-specific
CAREERS_DEV_AUTH = env_bool("CAREERS_DEV_AUTH", default=False)

# Screening (services/screening). Off: the API behaves as before the screening service existed
# and its endpoints return 404. On: uploads queue extraction for the screening worker instead of
# extracting text in the request.
SCREENING_ENABLED = env_bool("SCREENING_ENABLED", default=False)
# Job listings from employers' public job boards beside employer-posted jobs (api/external_jobs.py).
EXTERNAL_JOBS_ENABLED = env_bool("EXTERNAL_JOBS_ENABLED", default=True)
APP_VERSION = os.getenv("APP_VERSION", "dev")

# Clerk authentication (spec 04). CLERK_ISSUER is the instance's Frontend API URL; the JWKS
# URL defaults to "<issuer>/.well-known/jwks.json". CLERK_AUTHORIZED_PARTIES is the list of
# portal origins allowed in the token's "azp" claim.
CLERK_ISSUER = os.getenv("CLERK_ISSUER", "")
# "or", not a getenv default: a blank "CLERK_JWKS_URL=" line (as in .env.example) sets the
# variable to "", which must still fall back to the issuer's JWKS URL.
CLERK_JWKS_URL = os.getenv("CLERK_JWKS_URL") or (
    f"{CLERK_ISSUER.rstrip('/')}/.well-known/jwks.json" if CLERK_ISSUER else ""
)
CLERK_AUTHORIZED_PARTIES = env_list("CLERK_AUTHORIZED_PARTIES", default=[])

INSTALLED_APPS = [
    "django.contrib.contenttypes",
    "django.contrib.staticfiles",
    "corsheaders",
    "rest_framework",
    "drf_spectacular",
    "api",
]

MIDDLEWARE = [
    "corsheaders.middleware.CorsMiddleware",
    "django.middleware.common.CommonMiddleware",
]

ROOT_URLCONF = "config.urls"
TEMPLATES = []
WSGI_APPLICATION = "config.wsgi.application"

# MongoDB is intentionally accessed through PyMongo rather than Django's ORM.
# This keeps the document model flexible while the API is being designed.
MONGODB_URI = os.getenv("MONGODB_URI", "mongodb://localhost:27017")
MONGODB_DATABASE = os.getenv("MONGODB_DATABASE", "career_portal")

# Resume storage (spec 03): local | s3
RESUME_STORAGE = os.getenv("RESUME_STORAGE", "local")
RESUME_LOCAL_ROOT = os.getenv("RESUME_LOCAL_ROOT", str(BASE_DIR / "var"))
RESUME_S3_BUCKET = os.getenv("RESUME_S3_BUCKET", "")
RESUME_S3_REGION = os.getenv("RESUME_S3_REGION", "us-west-2")

# Real authentication (Clerk) is always first; development bearer auth is appended only
# when CAREERS_DEV_AUTH is true (spec 04, Requirement 1.1). The spec 01 system check
# (careers.E001) forbids CAREERS_DEV_AUTH while DEBUG is false, so dev auth never reaches
# production.
_AUTHENTICATION_CLASSES = ["api.auth_clerk.ClerkAuthentication"]
if CAREERS_DEV_AUTH:
    _AUTHENTICATION_CLASSES.append("api.auth.DevBearerAuthentication")

REST_FRAMEWORK = {
    "DEFAULT_AUTHENTICATION_CLASSES": _AUTHENTICATION_CLASSES,
    "DEFAULT_PERMISSION_CLASSES": ["rest_framework.permissions.IsAuthenticated"],
    "UNAUTHENTICATED_USER": None,  # required: django.contrib.auth is not installed
    "DEFAULT_SCHEMA_CLASS": "drf_spectacular.openapi.AutoSchema",
    "EXCEPTION_HANDLER": "api.errors.exception_handler",
    "DEFAULT_RENDERER_CLASSES": ["rest_framework.renderers.JSONRenderer"],
    "DEFAULT_PARSER_CLASSES": [
        "rest_framework.parsers.JSONParser",
        "rest_framework.parsers.MultiPartParser",
    ],
}

SPECTACULAR_SETTINGS = {
    "TITLE": "Careers API",
    "VERSION": APP_VERSION,
    "SERVE_INCLUDE_SCHEMA": False,
    "COMPONENT_SPLIT_REQUEST": True,
    "SERVE_PERMISSIONS": ["rest_framework.permissions.AllowAny"],
    "SERVE_AUTHENTICATION": [],
}

STATIC_URL = "static/"
DEFAULT_AUTO_FIELD = "django.db.models.BigAutoField"
