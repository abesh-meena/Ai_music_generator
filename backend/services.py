"""
AI Music Studio — Sequential Pipeline for 4GB VRAM

Generates a complete song in 4 steps:
1. Lyrics (Qwen 1.5B) → 2. Vocals (Bark Small) → 3. Instrumental (MusicGen Small) → 4. Mix (Pedalboard)

Each model is loaded, used, then fully unloaded before the next one loads.
This keeps VRAM usage under 4GB at all times.
"""

import os
import numpy as np
import torch
import state

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
OUTPUT_DIR = "outputs"
TARGET_SR = 32000  # Consistent sample rate for final mix


# ════════════════════════════════════════════════════════════════
# STEP 1: LYRICS GENERATION — Qwen 2.5 1.5B Instruct
# ════════════════════════════════════════════════════════════════

def generate_lyrics(prompt: str, genre: str, language: str) -> str:
    """Generate lyrics using Gemini API.
    
    Returns: A string containing 4 lines of lyrics.
    """
    print("[Step 1/4] Generating lyrics with Gemini API...")
    from google import genai
    from google.genai import types
    import os
    from dotenv import load_dotenv
    
    load_dotenv()
    
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key or api_key == "your_api_key_here":
        raise ValueError("GEMINI_API_KEY is not set. Please add it to the .env file in the backend directory.")
        
    client = genai.Client(api_key=api_key)
    
    if language == "hi":
        system_instruction = "आप एक बेहतरीन हिंदी गीतकार हैं। दिए गए विषय पर 4 पंक्तियों का एक सुंदर, अर्थपूर्ण और काव्यात्मक हिंदी गीत (Devanagari script में) लिखें। केवल 4 पंक्तियां ही आउटपुट में दें।"
        user_prompt = f"विषय: {prompt}"
    else:
        system_instruction = "You are a professional songwriter. Write a short, poetic song with exactly 4 lines in English. Only output the 4 lines of lyrics, nothing else."
        user_prompt = f"Write a song matching this mood/theme: {prompt}"
        
    response = client.models.generate_content(
        model="gemini-3.5-flash",
        contents=f"{system_instruction}\n\n{user_prompt}",
        config=types.GenerateContentConfig(
            temperature=0.7,
            max_output_tokens=150,
        )
    )
    
    lyrics = response.text.strip()
    
    # Force cap to exactly 4 non-empty lines to prevent length explosion
    lines = [line.strip() for line in lyrics.split('\n') if line.strip()]
    capped_lyrics = '\n'.join(lines[:4])
    
    print(f"[Step 1/4] Lyrics generated via Gemini.\n{capped_lyrics}")
    
    return capped_lyrics


# ════════════════════════════════════════════════════════════════
# STEP 2: VOCAL GENERATION — Bark Small
# ════════════════════════════════════════════════════════════════

def generate_vocals(lyrics: str, language: str) -> tuple[np.ndarray, int]:
    """Generate spoken vocals from lyrics using Google TTS API.
    
    Returns: (audio_array, sample_rate)
    """
    print("[Step 2/4] Generating vocals using Google TTS...")
    from gtts import gTTS
    import librosa
    import os
    import tempfile
    
    # gTTS supports 'hi' for Hindi and 'en' for English
    lang_code = 'hi' if language == 'hi' else 'en'
    
    tts = gTTS(text=lyrics, lang=lang_code, slow=False)
    
    with tempfile.NamedTemporaryFile(suffix=".mp3", delete=False) as temp_audio:
        temp_path = temp_audio.name
        
    tts.save(temp_path)
    
    # Load with librosa to get numpy array
    audio_np, sample_rate = librosa.load(temp_path, sr=None)
    
    # Clean up temp file
    try:
        os.remove(temp_path)
    except:
        pass
        
    print(f"[Step 2/4] Vocals generated via gTTS ({len(audio_np)/sample_rate:.1f}s).")
    return audio_np, sample_rate


# ════════════════════════════════════════════════════════════════
# STEP 3: INSTRUMENTAL GENERATION — MusicGen Small
# ════════════════════════════════════════════════════════════════

def generate_instrumental(prompt: str, genre: str, duration: int) -> tuple[np.ndarray, int]:
    """Generate instrumental music using MusicGen Small.
    
    VRAM Usage: ~2.5 GB
    Returns: (audio_array, sample_rate)
    """
    print(f"[Step 3/4] Loading MusicGen Small for instrumental ({duration}s)...")
    
    from transformers import AutoProcessor, MusicgenForConditionalGeneration
    
    processor = AutoProcessor.from_pretrained("facebook/musicgen-small")
    model = MusicgenForConditionalGeneration.from_pretrained(
        "facebook/musicgen-small"
    ).to(DEVICE)
    
    sample_rate = model.config.audio_encoder.sampling_rate  # 32000
    
    # Enhanced prompt with genre context
    if genre and genre.lower() != "auto":
        music_prompt = f"{genre} style, {prompt}, instrumental beat, high quality"
    else:
        music_prompt = f"{prompt}, instrumental beat, high quality"
    
    inputs = processor(
        text=[music_prompt],
        padding=True,
        return_tensors="pt",
    )
    inputs = {k: v.to(DEVICE) for k, v in inputs.items()}
    
    # ~50 tokens per second of audio
    max_new_tokens = int(duration * 50)
    
    with torch.inference_mode():
        # Added guidance_scale=3.5 for much better quality beats
        audio_values = model.generate(
            **inputs, 
            max_new_tokens=max_new_tokens,
            do_sample=True,
            guidance_scale=3.5,
        )
    
    audio_np = audio_values[0, 0].cpu().numpy().astype(np.float32)
    
    # Cleanup — free VRAM for mixing
    del model, processor, inputs, audio_values
    state.clear_gpu_memory()
    print(f"[Step 3/4] Instrumental generated ({len(audio_np)/sample_rate:.1f}s). VRAM cleared.")
    
    return audio_np, sample_rate


# ════════════════════════════════════════════════════════════════
# STEP 4: PROFESSIONAL AUDIO MIXING — Pedalboard + librosa
# ════════════════════════════════════════════════════════════════

def mix_audio(
    vocals: np.ndarray,
    vocal_sr: int,
    instrumental: np.ndarray,
    instr_sr: int,
    target_duration: int,
) -> tuple[np.ndarray, int]:
    """Mix vocals and instrumental with studio-quality effects.
    
    Uses Spotify's Pedalboard for professional audio processing:
    - Vocals: NoiseGate → Highpass → Compressor → Reverb → Gain
    - Instrumental: LowShelf → Compressor → Gain (ducked)
    - Master: Limiter (prevents clipping)
    
    No GPU needed — pure CPU processing.
    Returns: (mixed_audio, sample_rate)
    """
    print("[Step 4/4] Mixing audio with Pedalboard effects...")
    
    import librosa
    from pedalboard import (
        Pedalboard, Compressor, Reverb, Gain, NoiseGate,
        HighpassFilter, LowShelfFilter, Limiter, HighShelfFilter
    )
    
    # ── A: Resample both tracks to TARGET_SR ──
    # librosa uses high-quality polyphase filtering (broadcast quality)
    if vocal_sr != TARGET_SR:
        vocals = librosa.resample(vocals, orig_sr=vocal_sr, target_sr=TARGET_SR)
    if instr_sr != TARGET_SR:
        instrumental = librosa.resample(instrumental, orig_sr=instr_sr, target_sr=TARGET_SR)
    
    # Ensure correct shape for Pedalboard: (channels, samples)
    if vocals.ndim == 1:
        vocals = vocals.reshape(1, -1)
    if instrumental.ndim == 1:
        instrumental = instrumental.reshape(1, -1)
    
    # ── B: Vocal Processing Chain ──
    vocal_board = Pedalboard([
        NoiseGate(threshold_db=-30, ratio=10, release_ms=250), # Silence background noise from Bark
        HighpassFilter(cutoff_frequency_hz=120),      # Remove low-freq rumble
        HighShelfFilter(cutoff_frequency_hz=3000, gain_db=3.0), # Add crispness/clarity to vocals
        Compressor(threshold_db=-18, ratio=3.5),      # Even out dynamics
        Reverb(room_size=0.25, wet_level=0.15),       # Subtle depth
        Gain(gain_db=2.0),                            # Slight boost
    ])
    vocals = vocal_board(vocals, TARGET_SR)
    
    # ── C: Instrumental Processing Chain ──
    instr_board = Pedalboard([
        LowShelfFilter(cutoff_frequency_hz=200, gain_db=2.0),  # Warm bass
        Compressor(threshold_db=-15, ratio=2.0),                # Gentle compression
        Gain(gain_db=-3.0),                                     # Duck below vocals
    ])
    instrumental = instr_board(instrumental, TARGET_SR)
    
    # ── D: Enforce Exact Duration & Normalize ──
    target_samples = target_duration * TARGET_SR
    
    if vocals.shape[-1] > target_samples:
        vocals = vocals[:, :target_samples]
    elif vocals.shape[-1] < target_samples:
        vocals = np.pad(vocals, ((0, 0), (0, target_samples - vocals.shape[-1])))
        
    if instrumental.shape[-1] > target_samples:
        instrumental = instrumental[:, :target_samples]
    elif instrumental.shape[-1] < target_samples:
        instrumental = np.pad(instrumental, ((0, 0), (0, target_samples - instrumental.shape[-1])))
        
    # Normalize peak volume to 1.0 to ensure consistent mixing levels
    if np.max(np.abs(vocals)) > 0:
        vocals = vocals / np.max(np.abs(vocals))
    if np.max(np.abs(instrumental)) > 0:
        instrumental = instrumental / np.max(np.abs(instrumental))
    
    # ── E: Mix with volume balance ──
    # Vocals slightly louder, instrumental ducked for clarity
    mixed = vocals * 0.85 + instrumental * 0.45
    
    # ── F: Final Mastering — Limiter ──
    master_board = Pedalboard([
        Limiter(threshold_db=-1.0),  # Hard ceiling at -1dB
    ])
    mixed = master_board(mixed, TARGET_SR)
    
    print(f"[Step 4/4] Mix complete ({mixed.shape[-1]/TARGET_SR:.1f}s).")
    
    return mixed, TARGET_SR


# ════════════════════════════════════════════════════════════════
# ORCHESTRATOR — Runs the full pipeline
# ════════════════════════════════════════════════════════════════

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
        
        # Export as MP3 using Pedalboard's AudioFile
        from pedalboard.io import AudioFile
        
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
        import traceback
        traceback.print_exc()
        state.update_task(
            task_id,
            status="error",
            step_label="❌ Generation Failed",
            error=str(e),
        )
        # Always try to clean up GPU memory on error
        state.clear_gpu_memory()
