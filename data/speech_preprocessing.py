"""Speech signal preprocessing and MFCC feature extraction."""

import numpy as np
import librosa
from scipy.signal import medfilt


def apply_spectral_subtraction(audio: np.ndarray, noise_frames: int = 5, spectral_floor: float = 0.05) -> np.ndarray:
    """
    Apply spectral subtraction to attenuate background noise.
    
    Args:
        audio: 1D audio waveform
        noise_frames: Initial frames assumed to be noise profile
        spectral_floor: Minimum gain factor to prevent musical noise
    """
    if len(audio) < 1024:
        return audio
        
    stft = librosa.stft(audio, n_fft=512, hop_length=256)
    magnitude, phase = np.abs(stft), np.angle(stft)
    
    # Estimate noise profile from initial frames
    noise_profile = np.mean(magnitude[:, :min(noise_frames, magnitude.shape[1])], axis=1, keepdims=True)
    
    # Subtract noise magnitude
    cleaned_mag = np.maximum(magnitude - noise_profile, spectral_floor * magnitude)
    
    # Reconstruct time-domain signal
    cleaned_stft = cleaned_mag * np.exp(1j * phase)
    cleaned_audio = librosa.istft(cleaned_stft, hop_length=256, length=len(audio))
    return cleaned_audio


def apply_vad_trim(audio: np.ndarray, top_db: int = 25) -> np.ndarray:
    """Trim silence using Voice Activity Detection based on energy threshold."""
    trimmed, _ = librosa.effects.trim(audio, top_db=top_db)
    if len(trimmed) == 0:
        return audio
    return trimmed


def preprocess_audio(
    file_path: str,
    target_sr: int = 22050,
    apply_vad: bool = True,
    apply_noise_sub: bool = True
) -> np.ndarray:
    """
    Load and preprocess audio signal following paper pipeline:
    1. Resample to 22,050 Hz
    2. Spectral subtraction for background noise reduction
    3. Voice Activity Detection (VAD) silence trimming
    """
    audio, sr = librosa.load(file_path, sr=target_sr, mono=True)
    
    if apply_noise_sub:
        audio = apply_spectral_subtraction(audio)
        
    if apply_vad:
        audio = apply_vad_trim(audio)
        
    return audio


def extract_speech_features(
    audio: np.ndarray,
    sr: int = 22050,
    n_mfcc: int = 40,
    n_fft: int = 512,
    hop_length: int = 512,
    max_len: int = 500
) -> np.ndarray:
    """
    Extract rich 64-dimensional acoustic features:
    - 40 MFCCs
    - 13 Delta MFCCs (capturing rate of pitch and energy change)
    - 7 Spectral Contrast bands (harmonic/resonance vs harshness discriminator)
    - 1 Pitch contour (YIN algorithm)
    - 1 RMS Energy contour
    - 1 Spectral Centroid (brightness)
    - 1 Spectral Rolloff
    
    Standardized to fixed shape (500, 64) with per-utterance CMVN normalization.
    """
    if len(audio) < n_fft:
        audio = np.pad(audio, (0, n_fft - len(audio)), mode='constant')
        
    # 1. 40 MFCCs: (40, T)
    mfccs = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=n_mfcc, n_fft=n_fft, hop_length=hop_length)
    
    # 2. 13 Delta MFCCs: (13, T)
    mfcc_deltas = librosa.feature.delta(mfccs[:13], order=1)
    
    # 3. 7 Spectral Contrast: (7, T)
    contrast = librosa.feature.spectral_contrast(y=audio, sr=sr, n_fft=n_fft, hop_length=hop_length, n_bands=6)
    
    # 4. RMS Energy: (1, T)
    rms = librosa.feature.rms(y=audio, frame_length=n_fft, hop_length=hop_length)
    
    # 5. Spectral Centroid: (1, T)
    centroid = librosa.feature.spectral_centroid(y=audio, sr=sr, n_fft=n_fft, hop_length=hop_length)
    
    # 6. Spectral Rolloff: (1, T)
    rolloff = librosa.feature.spectral_rolloff(y=audio, sr=sr, n_fft=n_fft, hop_length=hop_length)
    
    # 7. Pitch F0: (1, T)
    try:
        f0 = librosa.yin(audio, fmin=50, fmax=500, sr=sr, frame_length=n_fft, hop_length=hop_length)
        f0 = np.nan_to_num(f0, nan=0.0)[np.newaxis, :]
    except Exception:
        f0 = np.zeros((1, mfccs.shape[1]), dtype=np.float32)

    # Align time steps
    min_t = min(mfccs.shape[1], mfcc_deltas.shape[1], contrast.shape[1], rms.shape[1], centroid.shape[1], rolloff.shape[1], f0.shape[1])
    
    # Stack all features -> Shape: (64, min_t)
    features_64 = np.vstack([
        mfccs[:, :min_t],
        mfcc_deltas[:, :min_t],
        contrast[:, :min_t],
        rms[:, :min_t],
        centroid[:, :min_t],
        rolloff[:, :min_t],
        f0[:, :min_t]
    ])
    
    # Transpose to (min_t, 64)
    feat_transposed = features_64.T
    
    # Standardize length to fixed max_len (500)
    current_len = feat_transposed.shape[0]
    if current_len < max_len:
        pad_width = ((0, max_len - current_len), (0, 0))
        feat_fixed = np.pad(feat_transposed, pad_width, mode='constant', constant_values=0)
    else:
        feat_fixed = feat_transposed[:max_len, :]
        
    # Per-utterance CMVN normalization (zero mean, unit variance)
    mean = np.mean(feat_fixed, axis=0, keepdims=True)
    std = np.std(feat_fixed, axis=0, keepdims=True) + 1e-8
    feat_norm = (feat_fixed - mean) / std
    
    return feat_norm.astype(np.float32)
