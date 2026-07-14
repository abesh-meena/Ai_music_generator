# Global state for the AI Music Studio pipeline
import torch
import gc

# Task queue with detailed step tracking
# Each task entry looks like:
# {
#     "status": "queued" | "generating" | "completed" | "error",
#     "step": "lyrics" | "vocals" | "instrumental" | "mixing" | None,
#     "step_label": "✍️ Writing Lyrics...",
#     "progress": 0-100,
#     "lyrics": "generated lyrics text..." | None,
#     "file_url": "/audio/task_id.mp3" | None,
#     "error": "error message" | None
# }
GENERATION_QUEUE = {}


def clear_gpu_memory():
    """Aggressively clear GPU memory between model loads.
    
    This is critical for 4GB VRAM — without this, the next model
    won't have enough room to load.
    """
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.synchronize()


def update_task(task_id: str, **kwargs):
    """Helper to update a task's state in the queue."""
    if task_id in GENERATION_QUEUE:
        GENERATION_QUEUE[task_id].update(kwargs)


def create_task(task_id: str):
    """Initialize a new task with default state."""
    GENERATION_QUEUE[task_id] = {
        "status": "queued",
        "step": None,
        "step_label": "⏳ In Queue...",
        "progress": 0,
        "lyrics": None,
        "file_url": None,
        "error": None,
    }
