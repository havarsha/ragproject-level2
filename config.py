import os
from dotenv import load_dotenv

load_dotenv()

# ==============================
# API Key
# ==============================

GROQ_API_KEY = os.getenv("GROQ_API_KEY")

# ==============================
# Project Paths
# ==============================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

UPLOAD_FOLDER = os.path.join(BASE_DIR, "uploads")

DB_PATH = os.path.join(BASE_DIR, "db")