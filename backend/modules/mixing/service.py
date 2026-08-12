import numpy as np

TARGET_SR = 32000

def resample_audio(audio_np: np.ndarray, orig_sr: int, target_sr: int) -> np.ndarray:
    """Resample audio array without depending on librosa/numba."""
    if orig_sr == target_sr:
        return audio_np
        
    try:
        from scipy.signal import resample_poly
        from math import gcd
        g = gcd(orig_sr, target_sr)
        up = target_sr // g
        down = orig_sr // g
        return resample_poly(audio_np, up, down, axis=-1).astype(np.float32)
    except Exception:
        old_length = audio_np.shape[-1]
        new_length = int(old_length * target_sr / orig_sr)
        x_old = np.linspace(0, 1, old_length)
        x_new = np.linspace(0, 1, new_length)
        if audio_np.ndim == 1:
            return np.interp(x_new, x_old, audio_np).astype(np.float32)
        else:
            res = np.zeros((audio_np.shape[0], new_length), dtype=np.float32)
            for ch in range(audio_np.shape[0]):
                res[ch] = np.interp(x_new, x_old, audio_np[ch])
            return res

def mix_audio(
    vocals: np.ndarray,
    vocal_sr: int,
    instrumental: np.ndarray,
    instr_sr: int,
    target_duration: int,
) -> tuple[np.ndarray, int]:
    """Mix vocals and instrumental with studio-quality Pedalboard effects."""
    print("[Step 4/4] Mixing audio with Pedalboard effects...")
    
    from pedalboard import (
        Pedalboard, Compressor, Reverb, Gain, NoiseGate,
        HighpassFilter, LowShelfFilter, Limiter, HighShelfFilter
    )
    
    if vocal_sr != TARGET_SR:
        vocals = resample_audio(vocals, orig_sr=vocal_sr, target_sr=TARGET_SR)
    if instr_sr != TARGET_SR:
        instrumental = resample_audio(instrumental, orig_sr=instr_sr, target_sr=TARGET_SR)
    
    if vocals.ndim == 1:
        vocals = vocals.reshape(1, -1)
    if instrumental.ndim == 1:
        instrumental = instrumental.reshape(1, -1)
    
    vocal_board = Pedalboard([
        NoiseGate(threshold_db=-30, ratio=10, release_ms=250),
        HighpassFilter(cutoff_frequency_hz=120),
        HighShelfFilter(cutoff_frequency_hz=3000, gain_db=3.0),
        Compressor(threshold_db=-18, ratio=3.5),
        Reverb(room_size=0.25, wet_level=0.15),
        Gain(gain_db=2.0),
    ])
    vocals = vocal_board(vocals, TARGET_SR)
    
    instr_board = Pedalboard([
        LowShelfFilter(cutoff_frequency_hz=200, gain_db=2.0),
        Compressor(threshold_db=-15, ratio=2.0),
        Gain(gain_db=-3.0),
    ])
    instrumental = instr_board(instrumental, TARGET_SR)
    
    target_samples = target_duration * TARGET_SR
    
    if vocals.shape[-1] > target_samples:
        vocals = vocals[:, :target_samples]
    elif vocals.shape[-1] < target_samples:
        vocals = np.pad(vocals, ((0, 0), (0, target_samples - vocals.shape[-1])))
        
    if instrumental.shape[-1] > target_samples:
        instrumental = instrumental[:, :target_samples]
    elif instrumental.shape[-1] < target_samples:
        instrumental = np.pad(instrumental, ((0, 0), (0, target_samples - instrumental.shape[-1])))
        
    if np.max(np.abs(vocals)) > 0:
        vocals = vocals / np.max(np.abs(vocals))
    if np.max(np.abs(instrumental)) > 0:
        instrumental = instrumental / np.max(np.abs(instrumental))
    
    mixed = vocals * 0.85 + instrumental * 0.45
    
    master_board = Pedalboard([
        Limiter(threshold_db=-1.0),
    ])
    mixed = master_board(mixed, TARGET_SR)
    
    print(f"[Step 4/4] Mix complete ({mixed.shape[-1]/TARGET_SR:.1f}s).")
    return mixed, TARGET_SR
