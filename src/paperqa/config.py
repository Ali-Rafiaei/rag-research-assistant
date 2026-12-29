from pydantic import Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Defaults for the app. An environment variable with the same name overrides one,
    e.g. CHUNK_SIZE=500. Bad values stop the app at startup."""

    # .env also holds GOOGLE_API_KEY, which isn't a field here, so ignore extras.
    # Error messages would otherwise print those extras, including the key.
    model_config = SettingsConfigDict(
        env_file=".env", extra="ignore", hide_input_in_errors=True
    )

    embed_model: str = "all-MiniLM-L6-v2"
    generation_model: str = "gemini-2.5-flash"

    # Chunk sizes are in characters, not tokens.
    chunk_size: int = Field(1000, gt=0)
    chunk_overlap: int = Field(200, ge=0)

    # MMR picks mmr_k varied chunks out of the mmr_fetch_k closest ones.
    mmr_k: int = Field(5, gt=0)
    mmr_fetch_k: int = Field(20, gt=0)
    mmr_lambda: float = Field(0.5, ge=0, le=1)  # 1 = only relevance, 0 = only variety

    # How many first-page chunks to add for "what is this paper about" questions.
    anchor_k: int = Field(10, gt=0)

    # Papers are dropped this long after upload, even if the tab stays open.
    session_ttl_seconds: int = Field(2 * 60 * 60, gt=0)

    # Upload limits, so one visitor can't overload the app.
    max_files: int = Field(10, gt=0)
    max_file_mb: int = Field(30, gt=0)

    @model_validator(mode="after")
    def check_related_values(self):
        if self.chunk_overlap >= self.chunk_size:
            raise ValueError("CHUNK_OVERLAP must be smaller than CHUNK_SIZE")
        if self.mmr_fetch_k < self.mmr_k:
            raise ValueError("MMR_FETCH_K must be at least MMR_K")
        return self


settings = Settings()
