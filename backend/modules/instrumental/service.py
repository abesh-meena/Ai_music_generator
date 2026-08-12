import numpy as np
import torch
import state

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

def generate_instrumental(prompt: str, genre: str, duration: int) -> tuple[np.ndarray, int]:
    """Generate instrumental music using Meta MusicGen Small.
    
    Returns: (audio_array, sample_rate)
    """
    print(f"[Step 3/4] Loading MusicGen Small for instrumental ({duration}s)...")
    
    from transformers import AutoProcessor, MusicgenForConditionalGeneration
    
    processor = AutoProcessor.from_pretrained("facebook/musicgen-small")
    model = MusicgenForConditionalGeneration.from_pretrained(
        "facebook/musicgen-small"
    ).to(DEVICE)
    
    sample_rate = model.config.audio_encoder.sampling_rate
    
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
    
    max_new_tokens = int(duration * 50)
    
    with torch.inference_mode():
        audio_values = model.generate(
            **inputs, 
            max_new_tokens=max_new_tokens,
            do_sample=True,
            guidance_scale=3.5,
        )
    
    audio_np = audio_values[0, 0].cpu().numpy().astype(np.float32)
    
    del model, processor, inputs, audio_values
    state.clear_gpu_memory()
    print(f"[Step 3/4] Instrumental generated ({len(audio_np)/sample_rate:.1f}s). VRAM cleared.")
    
    return audio_np, sample_rate
