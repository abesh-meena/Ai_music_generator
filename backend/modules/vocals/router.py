import os
import uuid
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field
from modules.vocals.service import generate_vocals
from pedalboard.io import AudioFile

router = APIRouter(prefix="/api/v1/vocals", tags=["2. Vocals Module (Bark / TTS)"])

class VocalsRequest(BaseModel):
    lyrics: str = Field(..., example="Underneath the starry sky\nWatching quiet moments fly")
    language: str = Field("en", example="en")

class VocalsResponse(BaseModel):
    task_id: str
    file_url: str
    duration_seconds: float
    status: str = "success"

@router.post("/generate", response_model=VocalsResponse)
async def generate_vocals_endpoint(req: VocalsRequest):
    """Generate audio vocals from lyrics using Suno Bark / gTTS."""
    try:
        vocals_np, sr = generate_vocals(req.lyrics, req.language)
        task_id = str(uuid.uuid4())
        os.makedirs("outputs", exist_ok=True)
        filename = f"{task_id}_vocals.mp3"
        output_path = os.path.join("outputs", filename)
        
        audio_2d = vocals_np.reshape(1, -1) if vocals_np.ndim == 1 else vocals_np
        with AudioFile(output_path, 'w', sr, audio_2d.shape[0]) as f:
            f.write(audio_2d)
            
        duration = float(audio_2d.shape[-1] / sr)
        return {
            "task_id": task_id,
            "file_url": f"/audio/{filename}",
            "duration_seconds": round(duration, 2),
            "status": "success"
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Vocal synthesis failed: {str(e)}")
