import os

# rag.py creates the Gemini client at import time, which needs a key to exist.
# A dummy value keeps the tests off the real key, and lets them run without a .env.
os.environ["GOOGLE_API_KEY"] = "test-key"
