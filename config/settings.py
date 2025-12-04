import os
from dotenv import load_dotenv
from pathlib import Path

# load .env in config/ if present
env_path = Path(__file__).parent / ".env"
if env_path.exists():
    load_dotenv(env_path)
else:
    load_dotenv()  # fall back to any system env vars

FLASK_HOST = os.getenv("FLASK_HOST", "0.0.0.0")
FLASK_PORT = int(os.getenv("FLASK_PORT", 5000))
FLASK_DEBUG = os.getenv("FLASK_DEBUG", "False").lower() in ("1", "true", "yes")

CAMERA_INDEX = int(os.getenv("CAMERA_INDEX", 1))
DATABASE_URL = os.getenv("DATABASE_URL", "sqlite:///attendance.db")

TELEGRAM_BOT_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN")
TELEGRAM_DEFAULT_CHAT_ID = os.getenv("TELEGRAM_DEFAULT_CHAT_ID")

ESP32_BASE_URL = os.getenv("ESP32_BASE_URL")


