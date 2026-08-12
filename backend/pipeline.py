import os
import traceback
import state
from modules.lyrics.service import generate_lyrics
from modules.vocals.service import generate_vocals
from modules.instrumental.service import generate_instrumental
from modules.mixing.service import mix_audio
from pedalboard.io import AudioFile

OUTPUT_DIR = "outputs"

def generate_full_song(task_id: str, prompt: str, duration: int, genre: str, language: str):
    """Run the complete Lyrics → Vocals → Instrumental → Mix pipeline.
    
    Each model is loaded and unloaded sequentially to stay within 4GB VRAM.
    Updates task state at each step for frontend progress tracking.
    """
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    try:
        # ── Step 1: Lyrics ──
        state.update_task(
            task_id,
            status="generating",
            step="lyrics",
            step_label="✍️ Writing Lyrics...",
            progress=10,
        )
        lyrics = generate_lyrics(prompt, genre, language)
        state.update_task(task_id, lyrics=lyrics, progress=25)
        
        # ── Step 2: Vocals ──
        state.update_task(
            task_id,
            step="vocals",
            step_label="🎤 Recording Vocals...",
            progress=30,
        )
        vocals, vocal_sr = generate_vocals(lyrics, language)
        state.update_task(task_id, progress=55)
        
        # ── Step 3: Instrumental ──
        state.update_task(
            task_id,
            step="instrumental",
            step_label="🎸 Creating Beat...",
            progress=60,
        )
        instrumental, instr_sr = generate_instrumental(prompt, genre, duration)
        state.update_task(task_id, progress=80)
        
        # ── Step 4: Mix & Export ──
        state.update_task(
            task_id,
            step="mixing",
            step_label="🎛️ Mixing & Mastering...",
            progress=85,
        )
        mixed, final_sr = mix_audio(vocals, vocal_sr, instrumental, instr_sr, duration)
        
        # Save Isolated Vocals
        vocals_2d = vocals.reshape(1, -1) if vocals.ndim == 1 else vocals
        vocals_path = os.path.join(OUTPUT_DIR, f"{task_id}_vocals.mp3")
        with AudioFile(vocals_path, 'w', vocal_sr, vocals_2d.shape[0]) as f:
            f.write(vocals_2d)
            
        # Save Isolated Beat
        beat_2d = instrumental.reshape(1, -1) if instrumental.ndim == 1 else instrumental
        beat_path = os.path.join(OUTPUT_DIR, f"{task_id}_beat.mp3")
        with AudioFile(beat_path, 'w', instr_sr, beat_2d.shape[0]) as f:
            f.write(beat_2d)
        
        # Save Final Mix
        file_path = os.path.join(OUTPUT_DIR, f"{task_id}.mp3")
        with AudioFile(file_path, 'w', final_sr, mixed.shape[0]) as f:
            f.write(mixed)
            
        state.update_task(
            task_id, 
            status="completed", 
            step_label="✅ Finalizing...",
            progress=100, 
            file_url=f"/audio/{task_id}.mp3",
            vocals_url=f"/audio/{task_id}_vocals.mp3",
            beat_url=f"/audio/{task_id}_beat.mp3"
        )
        print(f"[DONE] Songs saved for task: {task_id}")
        
    except Exception as e:
        print(f"[ERROR] Pipeline failed: {e}")
        traceback.print_exc()
        state.update_task(
            task_id,
            status="error",
            step_label="❌ Generation Failed",
            error=str(e),
        )
        state.clear_gpu_memory()
