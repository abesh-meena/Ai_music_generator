from fastapi import APIRouter
from pydantic import BaseModel, Field
from modules.lyrics.service import generate_lyrics

router = APIRouter(prefix="/api/v1/lyrics", tags=["1. Lyrics Module (Qwen 2.5)"])

class LyricsRequest(BaseModel):
    prompt: str = Field(..., example="Moonlight rain")
    genre: str = Field("auto", example="lofi")
    language: str = Field("en", example="en")

class LyricsResponse(BaseModel):
    lyrics: str
    status: str = "success"

@router.post("/generate", response_model=LyricsResponse)
async def generate_lyrics_endpoint(req: LyricsRequest):
    """Generate lyrics using Qwen 2.5 / Gemini LLM."""
    lyrics_text = generate_lyrics(req.prompt, req.genre, req.language)
    return {"lyrics": lyrics_text, "status": "success"}
