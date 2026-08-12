import os
import uuid
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field
from modules.mixing.service import mix_audio, TARGET_SR
from pedalboard.io import AudioFile

router = APIRouter(prefix="/api/v1/mixing", tags=["4. Mixing Module (Pedalboard DSP)"])

class MixRequest(BaseModel):
    vocal_file: str = Field(..., example="task_id_vocals.mp3")
    beat_file: str = Field(..., example="task_id_beat.mp3")
    target_duration: int = Field(15, example=15)

class MixResponse(BaseModel):
    task_id: str
    mixed_file_url: str
    duration_seconds: float
    status: str = "success"

@router.post("/process", response_model=MixResponse)
async def process_mix_endpoint(req: MixRequest):
    """Mix separate vocal and beat files into a studio mastered song."""
    vocal_path = os.path.join("outputs", req.vocal_file.replace("/audio/", ""))
    beat_path = os.path.join("outputs", req.beat_file.replace("/audio/", ""))
    
    if not os.path.exists(vocal_path) or not os.path.exists(beat_path):
        raise HTTPException(status_code=404, detail="Vocal or beat audio file not found in outputs directory.")
        
    try:
        with AudioFile(vocal_path) as vf:
            vocals_np = vf.read(vf.frames)
            vocal_sr = vf.samplerate
            
        with AudioFile(beat_path) as bf:
            beat_np = bf.read(bf.frames)
            beat_sr = bf.samplerate
            
        mixed, sr = mix_audio(vocals_np, vocal_sr, beat_np, beat_sr, req.target_duration)
        
        task_id = str(uuid.uuid4())
        filename = f"{task_id}_mix.mp3"
        output_path = os.path.join("outputs", filename)
        
        with AudioFile(output_path, 'w', sr, mixed.shape[0]) as f:
            f.write(mixed)
            
        duration = float(mixed.shape[-1] / sr)
        return {
            "task_id": task_id,
            "mixed_file_url": f"/audio/{filename}",
            "duration_seconds": round(duration, 2),
            "status": "success"
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Mixing process failed: {str(e)}")
