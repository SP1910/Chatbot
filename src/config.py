import os
from dotenv import load_dotenv
from pydantic import BaseModel, Field


load_dotenv()

class Settings(BaseModel):
    google_api_key: str
    gemini_model: str
    max_messages_before_summary: int
    keep_last_n: int
    temperature: float

    def validate_settings(self) -> None:
        if not self.google_api_key:
            raise ValueError("API Key not found.")

def get_settings() ->Settings:
    settings = Settings(
        google_api_key=os.getenv("GOOGLE_API_KEY", ""),
        gemini_model=os.getenv("GEMINI_MODEL", "gemini-2.5-flash"),
        max_messages_before_summary=int(os.getenv("MAX_MESSAGES_BEFORE_SUMMARY", 6)),
        keep_last_n=int(os.getenv("KEEP_LAST_N", 2)),
        temperature=float(os.getenv("MODEL_TEMPERATURE", 0.3)),
    )

    settings.validate_settings()

    return settings