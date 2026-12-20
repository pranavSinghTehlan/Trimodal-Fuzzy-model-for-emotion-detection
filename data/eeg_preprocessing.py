"""EEG signal preprocessing, ICA artifact removal, windowing, and PSD extraction."""

import numpy as np
from scipy.signal import butter, filtfilt, welch
from sklearn.decomposition import FastICA


def bandpass_filter(
    data: np.ndarray,
    lowcut: float = 0.5,
    highcut: float = 50.0,
    fs: float = 256.0,
    order: int = 4
) -> np.ndarray:
    """
    Apply Butterworth bandpass filter to eliminate low-frequency drift and high-frequency noise.
    
    Args:
        data: EEG signal array (channels, samples) or (samples, channels)
        lowcut: Lower cutoff frequency (Hz)
        highcut: Higher cutoff frequency (Hz)
        fs: Sampling rate (Hz)
        order: Filter order
    """
    nyq = 0.5 * fs
    low = max(lowcut / nyq, 0.001)
    high = min(highcut / nyq, 0.999)
    b, a = butter(order, [low, high], btype='band')
    
    # Filter along the time axis (axis=0)
    if data.ndim == 1:
        return filtfilt(b, a, data)
    else:
        return filtfilt(b, a, data, axis=0)


def remove_artifacts_ica(data: np.ndarray, n_components: int = 4) -> np.ndarray:
    """
    Apply FastICA to decompose mixed EEG signals and remove artifact components (muscle, blinks).
    
    Args:
        data: EEG signal array of shape (samples, channels)
    """
    if data.shape[1] < 2:
        return data
        
    n_comp = min(n_components, data.shape[1])
    try:
        ica = FastICA(n_components=n_comp, random_state=42, max_iter=200)
        sources = ica.fit_transform(data)
        
        # Identify and suppress high-kurtosis/high-variance artifact source components
        kurtosis = np.mean((sources - np.mean(sources, axis=0)) ** 4, axis=0) / (np.var(sources, axis=0) ** 2 + 1e-8)
        artifact_indices = np.where(kurtosis > 5.0)[0]
        if len(artifact_indices) > 0 and len(artifact_indices) < n_comp:
            sources[:, artifact_indices] = 0.0
            
        cleaned_data = ica.inverse_transform(sources)
        return cleaned_data
    except Exception:
        # Fallback if ICA fails to converge on short segment
        return data


def normalize_signal(data: np.ndarray) -> np.ndarray:
    """Normalize EEG signals to zero mean and unit variance (Z-score normalization)."""
    mean = np.mean(data, axis=0, keepdims=True)
    std = np.std(data, axis=0, keepdims=True) + 1e-8
    return (data - mean) / std


def segment_signal(
    data: np.ndarray,
    fs: float = 256.0,
    window_sec: float = 1.0,
    overlap_ratio: float = 0.5
) -> np.ndarray:
    """
    Segment normalized EEG signal into overlapping windows (1s window, 50% overlap).
    
    Returns:
        np.ndarray of shape (num_segments, window_samples, channels)
    """
    window_samples = int(window_sec * fs)
    step_samples = int(window_samples * (1.0 - overlap_ratio))
    
    total_samples = data.shape[0]
    if total_samples < window_samples:
        # Pad with zeros
        pad_len = window_samples - total_samples
        data = np.pad(data, ((0, pad_len), (0, 0)), mode='constant')
        total_samples = window_samples
        
    segments = []
    for start in range(0, total_samples - window_samples + 1, step_samples):
        segments.append(data[start : start + window_samples, :])
        
    if len(segments) == 0:
        segments.append(data[:window_samples, :])
        
    return np.array(segments, dtype=np.float32)


def extract_psd_features(
    data: np.ndarray,
    fs: float = 256.0,
    bands: dict = None
) -> np.ndarray:
    """
    Extract Power Spectral Density (PSD) features across specific frequency bands.
    Bands:
      - Theta (4-8 Hz)
      - Alpha / Neutral (8-13 Hz / 5-25 Hz)
      - Beta (13-30 Hz)
      - Gamma (30-50 Hz)
    """
    if bands is None:
        bands = {
            "theta": (4, 8),
            "alpha_neutral": (5, 25),
            "beta": (13, 30),
            "gamma": (30, 50)
        }
        
    freqs, psd = welch(data, fs=fs, nperseg=min(256, len(data)), axis=0)
    
    features = []
    for band_name, (low, high) in bands.items():
        idx = np.logical_and(freqs >= low, freqs <= high)
        if np.sum(idx) > 0:
            band_power = np.mean(psd[idx], axis=0)
        else:
            band_power = np.zeros(psd.shape[1] if psd.ndim > 1 else 1)
        features.append(band_power)
        
    return np.concatenate(features, axis=-1).astype(np.float32)


def preprocess_eeg(
    raw_data: np.ndarray,
    fs: float = 256.0,
    apply_ica: bool = True,
    window_sec: float = 1.0,
    overlap: float = 0.5
) -> np.ndarray:
    """
    Complete EEG preprocessing pipeline:
    1. Bandpass filter
    2. ICA artifact removal
    3. Z-score normalization
    4. Overlapping window segmentation
    """
    filtered = bandpass_filter(raw_data, lowcut=0.5, highcut=50.0, fs=fs)
    
    if apply_ica:
        cleaned = remove_artifacts_ica(filtered)
    else:
        cleaned = filtered
        
    normed = normalize_signal(cleaned)
    segments = segment_signal(normed, fs=fs, window_sec=window_sec, overlap_ratio=overlap)
    return segments


def extract_eeg_features(
    eeg_segment: np.ndarray,
    fs: float = 256.0,
    target_seq_len: int = 500,
    num_channels: int = 4
) -> np.ndarray:
    """
    Standardize EEG segment to fixed sequence tensor (target_seq_len, num_channels).
    
    Returns:
        np.ndarray of shape (target_seq_len, num_channels)
    """
    if eeg_segment.ndim == 1:
        eeg_segment = eeg_segment[:, np.newaxis]
        
    curr_len, channels = eeg_segment.shape
    if channels < num_channels:
        eeg_segment = np.pad(eeg_segment, ((0, 0), (0, num_channels - channels)), mode='constant')
    elif channels > num_channels:
        eeg_segment = eeg_segment[:, :num_channels]
        
    if curr_len < target_seq_len:
        pad_len = target_seq_len - curr_len
        eeg_fixed = np.pad(eeg_segment, ((0, pad_len), (0, 0)), mode='edge')
    else:
        eeg_fixed = eeg_segment[:target_seq_len, :]
        
    return eeg_fixed.astype(np.float32)
