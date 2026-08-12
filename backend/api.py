import os
import uuid
from fastapi import APIRouter, HTTPException, BackgroundTasks
from fastapi.responses import FileResponse

from schemas import GenerateRequest
from pipeline import generate_full_song
import state

router = APIRouter(tags=["Full Song Orchestrator"])


@router.post("/generate")
async def generate_music(req: GenerateRequest, background_tasks: BackgroundTasks):
    task_id = str(uuid.uuid4())
    state.create_task(task_id)
    background_tasks.add_task(generate_full_song, task_id, req.prompt, req.duration, req.genre, req.language)
    return {"task_id": task_id, "status": "queued"}


@router.get("/status/{task_id}")
async def get_status(task_id: str):
    if task_id not in state.GENERATION_QUEUE:
        raise HTTPException(status_code=404, detail="Task not found")
    return state.GENERATION_QUEUE[task_id]


@router.get("/audio/{filename}")
async def get_audio(filename: str):
    file_path = os.path.join("outputs", filename)
    if not os.path.exists(file_path):
        raise HTTPException(status_code=404, detail="Audio file not found")
    
    # Determine media type from extension
    if filename.endswith(".mp3"):
        media_type = "audio/mpeg"
    else:
        media_type = "audio/wav"
    
    return FileResponse(file_path, media_type=media_type)


@router.get("/health")
async def health_check():
    import torch
    return {
        "status": "ok",
        "device": "cuda" if torch.cuda.is_available() else "cpu",
        "active_tasks": len([
            t for t in state.GENERATION_QUEUE.values()
            if t.get("status") == "generating"
        ]),
    }
