import os
import uuid
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field
from modules.instrumental.service import generate_instrumental
from pedalboard.io import AudioFile

router = APIRouter(prefix="/api/v1/instrumental", tags=["3. Instrumental Module (MusicGen)"])

class InstrumentalRequest(BaseModel):
    prompt: str = Field(..., example="Lo-Fi acoustic guitar ambient beat")
    genre: str = Field("lofi", example="lofi")
    duration: int = Field(15, ge=5, le=30, example=15)

class InstrumentalResponse(BaseModel):
    task_id: str
    file_url: str
    duration_seconds: float
    status: str = "success"

@router.post("/generate", response_model=InstrumentalResponse)
async def generate_instrumental_endpoint(req: InstrumentalRequest):
    """Generate backing instrumental track using Meta MusicGen Small."""
    try:
        beat_np, sr = generate_instrumental(req.prompt, req.genre, req.duration)
        task_id = str(uuid.uuid4())
        os.makedirs("outputs", exist_ok=True)
        filename = f"{task_id}_beat.mp3"
        output_path = os.path.join("outputs", filename)
        
        beat_2d = beat_np.reshape(1, -1) if beat_np.ndim == 1 else beat_np
        with AudioFile(output_path, 'w', sr, beat_2d.shape[0]) as f:
            f.write(beat_2d)
            
        duration = float(beat_2d.shape[-1] / sr)
        return {
            "task_id": task_id,
            "file_url": f"/audio/{filename}",
            "duration_seconds": round(duration, 2),
            "status": "success"
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Instrumental generation failed: {str(e)}")
