EMBED_MODEL = "all-MiniLM-L6-v2"
GENERATION_MODEL = "gemini-2.5-flash"

# Chunk sizes are in characters, not tokens.
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200

# MMR picks MMR_K varied chunks out of the MMR_FETCH_K closest ones.
MMR_K = 5
MMR_FETCH_K = 20
MMR_LAMBDA = 0.5  # 1 = only relevance, 0 = only variety

# How many first-page chunks to add for "what is this paper about" questions.
ANCHOR_K = 10

# Papers are dropped this long after upload, even if the tab stays open.
SESSION_TTL_SECONDS = 2 * 60 * 60
