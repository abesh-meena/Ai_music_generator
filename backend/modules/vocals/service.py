import os
import tempfile
import numpy as np
import torch
import state

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

def generate_vocals(lyrics: str, language: str) -> tuple[np.ndarray, int]:
    """Generate spoken/singing vocals from lyrics using Bark / TTS with gTTS fallback.
    
    Returns: (audio_array, sample_rate)
    """
    print("[Step 2/4] Generating vocals...")
    
    try:
        from transformers import AutoProcessor, BarkModel
        print("[Step 2/4] Loading Bark model for expressive vocals...")
        processor = AutoProcessor.from_pretrained("suno/bark-small")
        model = BarkModel.from_pretrained("suno/bark-small").to(DEVICE)
        
        voice_preset = "v2/hi_speaker_0" if language == "hi" else "v2/en_speaker_6"
        inputs = processor(text=[lyrics], voice_preset=voice_preset, return_tensors="pt").to(DEVICE)
        
        with torch.inference_mode():
            audio_array = model.generate(**inputs)
            
        audio_np = audio_array.cpu().numpy().squeeze().astype(np.float32)
        sample_rate = model.generation_config.sample_rate
        
        del model, processor, inputs, audio_array
        state.clear_gpu_memory()
        print(f"[Step 2/4] Vocals generated via Bark ({len(audio_np)/sample_rate:.1f}s). VRAM cleared.")
        return audio_np, sample_rate
        
    except Exception as bark_err:
        print(f"[Step 2/4 Info] Bark model skipped/unavailable ({bark_err}). Using fast gTTS synthesis...")
        
    from gtts import gTTS
    from pedalboard.io import AudioFile
    
    lang_code = 'hi' if language == 'hi' else 'en'
    tts = gTTS(text=lyrics, lang=lang_code, slow=False)
    
    with tempfile.NamedTemporaryFile(suffix=".mp3", delete=False) as temp_audio:
        temp_path = temp_audio.name
        
    tts.save(temp_path)
    
    with AudioFile(temp_path) as f:
        audio_np = f.read(f.frames)
        sample_rate = f.samplerate
        
    if audio_np.ndim > 1:
        audio_np = audio_np.mean(axis=0)
        
    try:
        os.remove(temp_path)
    except:
        pass
        
    print(f"[Step 2/4] Vocals generated via gTTS ({len(audio_np)/sample_rate:.1f}s).")
    return audio_np, sample_rate
