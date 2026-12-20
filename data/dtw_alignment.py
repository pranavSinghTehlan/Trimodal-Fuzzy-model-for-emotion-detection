"""Dynamic Time Warping (DTW) temporal alignment between Speech and EEG feature sequences."""

import numpy as np
from scipy.spatial.distance import cdist


def dtw_distance_matrix(seq1: np.ndarray, seq2: np.ndarray) -> np.ndarray:
    """Compute pairwise Euclidean distance matrix between two feature sequences."""
    return cdist(seq1, seq2, metric='euclidean')


def dynamic_time_warping(
    seq_speech: np.ndarray,
    seq_eeg: np.ndarray
) -> tuple[np.ndarray, np.ndarray, float]:
    """
    Compute Dynamic Time Warping alignment between speech and EEG feature sequences.
    
    Args:
        seq_speech: Sequence of shape (T_speech, D_speech)
        seq_eeg: Sequence of shape (T_eeg, D_eeg)
        
    Returns:
        aligned_speech: (T_aligned, D_speech)
        aligned_eeg: (T_aligned, D_eeg)
        distance: Accumulated DTW distance
    """
    # If dimensions differ, project or compute DTW on energy/magnitude profiles
    if seq_speech.shape[1] != seq_eeg.shape[1]:
        # Compute 1D energy envelopes for temporal warping path computation
        env_speech = np.linalg.norm(seq_speech, axis=1, keepdims=True)
        env_eeg = np.linalg.norm(seq_eeg, axis=1, keepdims=True)
        cost_matrix = dtw_distance_matrix(env_speech, env_eeg)
    else:
        cost_matrix = dtw_distance_matrix(seq_speech, seq_eeg)

    N, M = cost_matrix.shape
    dtw_acc = np.zeros((N + 1, M + 1))
    dtw_acc[0, 1:] = np.inf
    dtw_acc[1:, 0] = np.inf

    for i in range(1, N + 1):
        for j in range(1, M + 1):
            cost = cost_matrix[i - 1, j - 1]
            dtw_acc[i, j] = cost + min(
                dtw_acc[i - 1, j],      # Insertion
                dtw_acc[i, j - 1],      # Deletion
                dtw_acc[i - 1, j - 1]   # Match
            )

    # Traceback optimal path
    i, j = N, M
    path = []
    while i > 0 and j > 0:
        path.append((i - 1, j - 1))
        min_prev = min(dtw_acc[i - 1, j], dtw_acc[i, j - 1], dtw_acc[i - 1, j - 1])
        if min_prev == dtw_acc[i - 1, j - 1]:
            i -= 1
            j -= 1
        elif min_prev == dtw_acc[i - 1, j]:
            i -= 1
        else:
            j -= 1

    path.reverse()
    speech_indices = [p[0] for p in path]
    eeg_indices = [p[1] for p in path]

    aligned_speech = seq_speech[speech_indices]
    aligned_eeg = seq_eeg[eeg_indices]
    total_distance = dtw_acc[N, M]

    return aligned_speech, aligned_eeg, float(total_distance)


def align_features_dtw(
    speech_feat: np.ndarray,
    eeg_feat: np.ndarray,
    target_length: int = 500
) -> tuple[np.ndarray, np.ndarray]:
    """
    Align speech and EEG features using DTW and interpolate/resample to target_length.
    
    Args:
        speech_feat: Shape (T1, D1)
        eeg_feat: Shape (T2, D2)
        target_length: Desired synchronized sequence length (default: 500)
    """
    aligned_sp, aligned_ee, _ = dynamic_time_warping(speech_feat, eeg_feat)
    
    # Resample aligned paths to target_length
    curr_len = aligned_sp.shape[0]
    if curr_len != target_length:
        indices = np.linspace(0, curr_len - 1, target_length).astype(int)
        aligned_sp = aligned_sp[indices]
        aligned_ee = aligned_ee[indices]

    return aligned_sp.astype(np.float32), aligned_ee.astype(np.float32)
