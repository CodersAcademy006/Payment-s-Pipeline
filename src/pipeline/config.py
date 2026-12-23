import os

SQLALCHEMY_DATABASE_URI = os.environ.get("DATABASE_URL")
SQLALCHEMY_TRACK_MODIFICATIONS = False
SECRET_KEY = os.environ.get("SECRET_KEY")
MAX_CONTENT_LENGTH = 64 * 1024
ALLOW_LIVE = os.environ.get("ALLOW_LIVE", "false").lower() == "true"
PROVIDER_API_KEY = os.environ.get("PROVIDER_API_KEY")
PROVIDER_BASE_URL = os.environ.get("PROVIDER_BASE_URL")
