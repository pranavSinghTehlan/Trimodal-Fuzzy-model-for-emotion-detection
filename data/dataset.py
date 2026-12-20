"""Multimodal Dataset and DataLoader implementations for PyTorch.
Includes SpecAugment data augmentation and speaker-aware train/test splitting.
"""

import os
from typing import Dict, List, Optional, Tuple
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split

# 5 target emotions from paper: Calmness, Happiness, Neutral, Sadness, Anger
EMOTION_TO_IDX = {
    "calmness": 0,
    "happiness": 1,
    "neutral": 2,
    "sadness": 3,
    "anger": 4
}
IDX_TO_EMOTION = {v: k for k, v in EMOTION_TO_IDX.items()}

# 3 EEG classes: Neutral, Positive, Negative
EEG_EMOTION_TO_IDX = {
    "neutral": 0,
    "positive": 1,
    "negative": 2
}


def create_synthetic_multimodal_data(num_samples: int = 1500) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Generate synthetic speech, EEG, and labels for testing or fallback."""
    sp = np.random.randn(num_samples, 500, 64).astype(np.float32)
    ee = np.random.randn(num_samples, 2548).astype(np.float32)
    y = np.random.randint(0, 5, size=(num_samples,), dtype=np.int64)
    return sp, ee, y



class SpecAugment:
    """SpecAugment data augmentation for MFCC spectrograms.
    Applies time masking and frequency masking during training.
    """
    def __init__(self, freq_mask_param: int = 8, time_mask_param: int = 40, 
                 num_freq_masks: int = 2, num_time_masks: int = 2):
        self.freq_mask_param = freq_mask_param
        self.time_mask_param = time_mask_param
        self.num_freq_masks = num_freq_masks
        self.num_time_masks = num_time_masks

    def __call__(self, mfcc: np.ndarray) -> np.ndarray:
        """Apply SpecAugment to a single MFCC tensor of shape (T, F) or (1, T, F)."""
        aug = mfcc.copy()
        
        if aug.ndim == 3:
            # (1, T, F) -> work on (T, F)
            squeeze = True
            aug = aug[0]
        else:
            squeeze = False
            
        T, F = aug.shape
        
        # Frequency masking
        for _ in range(self.num_freq_masks):
            f = np.random.randint(0, self.freq_mask_param + 1)
            f0 = np.random.randint(0, max(1, F - f))
            aug[:, f0:f0 + f] = 0.0
        
        # Time masking
        for _ in range(self.num_time_masks):
            t = np.random.randint(0, self.time_mask_param + 1)
            t0 = np.random.randint(0, max(1, T - t))
            aug[t0:t0 + t, :] = 0.0
        
        if squeeze:
            aug = aug[np.newaxis, ...]
            
        return aug


class MultimodalDataset(Dataset):
    """
    PyTorch Dataset for EEG+Speech Model multimodal speech and EEG data.
    
    Yields:
        speech_tensor: (1, max_len, n_mfcc) -> (1, 500, 40)
        eeg_tensor: (2548,) or (max_len, num_channels)
        label: int (0 to 4 for multimodal / 0 to 2 for EEG)
    """
    def __init__(
        self,
        speech_features: np.ndarray,
        eeg_features: np.ndarray,
        labels: np.ndarray,
        augment: bool = False,
        spec_augment: SpecAugment = None
    ):
        self.speech_features = speech_features
        self.eeg_features = eeg_features
        self.labels = labels
        self.augment = augment
        self.spec_augment = spec_augment if spec_augment else SpecAugment()

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        # Speech: (500, 40) -> Add channel dim -> (1, 500, 40)
        sp = self.speech_features[idx]
        if sp.ndim == 2:
            sp = sp[np.newaxis, ...]  # (1, 500, 40)
        
        # Apply SpecAugment during training
        if self.augment:
            sp = self.spec_augment(sp)
            
        ee = self.eeg_features[idx]   # (2548,) or (500, 4)
        y = self.labels[idx]

        speech_tensor = torch.from_numpy(sp).float()
        eeg_tensor = torch.from_numpy(ee).float()
        label_tensor = torch.tensor(y, dtype=torch.long)

        return speech_tensor, eeg_tensor, label_tensor


def create_speaker_aware_dataloaders(
    speech_data: np.ndarray,
    eeg_data: np.ndarray,
    labels: np.ndarray,
    speaker_ids: np.ndarray,
    batch_size: int = 32,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    num_workers: int = 0,
    seed: int = 42,
    speaker_dependent: bool = True
) -> Dict[str, DataLoader]:
    """
    Create DataLoaders with speaker-aware splitting.
    
    If speaker_dependent=True: Same speakers appear in train/val/test (random sample split).
    If speaker_dependent=False: Different speakers in train vs test (group split).
    """
    np.random.seed(seed)
    
    if speaker_dependent:
        # Speaker-dependent: random split, same speakers in all sets
        # This matches the paper's likely methodology for high accuracy
        n = len(labels)
        indices = np.random.permutation(n)
        
        n_train = int(n * train_ratio)
        n_val = int(n * val_ratio)
        
        train_idx = indices[:n_train]
        val_idx = indices[n_train:n_train + n_val]
        test_idx = indices[n_train + n_val:]
    else:
        # Speaker-independent: group by speaker
        unique_speakers = np.unique(speaker_ids)
        np.random.shuffle(unique_speakers)
        
        n_sp = len(unique_speakers)
        n_train_sp = int(n_sp * train_ratio)
        n_val_sp = int(n_sp * val_ratio)
        
        train_speakers = set(unique_speakers[:n_train_sp])
        val_speakers = set(unique_speakers[n_train_sp:n_train_sp + n_val_sp])
        test_speakers = set(unique_speakers[n_train_sp + n_val_sp:])
        
        train_idx = np.array([i for i, s in enumerate(speaker_ids) if s in train_speakers])
        val_idx = np.array([i for i, s in enumerate(speaker_ids) if s in val_speakers])
        test_idx = np.array([i for i, s in enumerate(speaker_ids) if s in test_speakers])

    sp_train, sp_val, sp_test = speech_data[train_idx], speech_data[val_idx], speech_data[test_idx]
    ee_train, ee_val, ee_test = eeg_data[train_idx], eeg_data[val_idx], eeg_data[test_idx]
    y_train, y_val, y_test = labels[train_idx], labels[val_idx], labels[test_idx]

    # SpecAugment only for training set
    train_ds = MultimodalDataset(sp_train, ee_train, y_train, augment=True)
    val_ds = MultimodalDataset(sp_val, ee_val, y_val, augment=False)
    test_ds = MultimodalDataset(sp_test, ee_test, y_test, augment=False)

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available()
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available()
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available()
    )

    split_type = "Speaker-Dependent" if speaker_dependent else "Speaker-Independent"
    print(f"Data Splitting ({split_type}): Train={len(train_ds)}, Val={len(val_ds)}, Test={len(test_ds)}")
    return {
        "train": train_loader,
        "val": val_loader,
        "test": test_loader
    }


def create_dataloaders(
    speech_data: np.ndarray,
    eeg_data: np.ndarray,
    labels: np.ndarray,
    batch_size: int = 32,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    num_workers: int = 0,
    seed: int = 42
) -> Dict[str, DataLoader]:
    """
    Split data into 70% Train, 15% Val, 15% Test with stratification and return DataLoaders.
    """
    # First split: Train vs (Val + Test)
    val_test_ratio = val_ratio + test_ratio
    sp_train, sp_temp, ee_train, ee_temp, y_train, y_temp = train_test_split(
        speech_data, eeg_data, labels,
        test_size=val_test_ratio,
        stratify=labels,
        random_state=seed
    )
    
    # Second split: Val vs Test
    test_portion = test_ratio / val_test_ratio
    sp_val, sp_test, ee_val, ee_test, y_val, y_test = train_test_split(
        sp_temp, ee_temp, y_temp,
        test_size=test_portion,
        stratify=y_temp,
        random_state=seed
    )

    train_ds = MultimodalDataset(sp_train, ee_train, y_train, augment=True)
    val_ds = MultimodalDataset(sp_val, ee_val, y_val, augment=False)
    test_ds = MultimodalDataset(sp_test, ee_test, y_test, augment=False)

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available()
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available()
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available()
    )

    print(f"Data Splitting: Train={len(train_ds)}, Val={len(val_ds)}, Test={len(test_ds)}")
    return {
        "train": train_loader,
        "val": val_loader,
        "test": test_loader
    }


class EEGImageDataset(Dataset):
    """
    PyTorch Dataset for EEG and Facial Image multimodal data.
    Yields:
        eeg_tensor: (2548,) float32
        image_tensor: (1, 48, 48) float32
        label_tensor: int64
    """
    def __init__(
        self,
        eeg_features: np.ndarray,
        image_features: np.ndarray,
        labels: np.ndarray,
        augment: bool = False
    ):
        self.eeg_features = eeg_features
        self.image_features = image_features
        self.labels = labels
        self.augment = augment

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        ee = self.eeg_features[idx].copy()
        img = self.image_features[idx].copy()
        y = self.labels[idx]

        if self.augment:
            # Standard augmentation: random horizontal flip
            if np.random.rand() > 0.5:
                img = np.flip(img, axis=-1).copy()

            # Stronger augmentation for minority class (Calmness = 0)
            if y == 0:
                # Image: brightness jitter
                brightness = np.random.uniform(0.90, 1.10)
                img = np.clip(img * brightness, 0.0, 1.0).astype(np.float32)
                # Image: slight Gaussian noise
                img += np.random.normal(0, 0.015, size=img.shape).astype(np.float32)
                img = np.clip(img, 0.0, 1.0).astype(np.float32)
                # EEG: slight Gaussian noise for diversity
                ee += np.random.normal(0, 0.04, size=ee.shape).astype(np.float32)

        eeg_tensor = torch.from_numpy(ee).float()
        image_tensor = torch.from_numpy(img).float()
        label_tensor = torch.tensor(y, dtype=torch.long)

        return eeg_tensor, image_tensor, label_tensor


def create_eeg_image_dataloaders(
    eeg_data: np.ndarray,
    image_data: np.ndarray,
    labels: np.ndarray,
    batch_size: int = 32,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    num_workers: int = 0,
    seed: int = 42
) -> Dict[str, DataLoader]:
    """
    Stratified train/val/test DataLoader creator for EEG + Image models.
    """
    val_test_ratio = val_ratio + test_ratio
    ee_train, ee_temp, img_train, img_temp, y_train, y_temp = train_test_split(
        eeg_data, image_data, labels,
        test_size=val_test_ratio,
        stratify=labels,
        random_state=seed
    )
    
    test_portion = test_ratio / val_test_ratio
    ee_val, ee_test, img_val, img_test, y_val, y_test = train_test_split(
        ee_temp, img_temp, y_temp,
        test_size=test_portion,
        stratify=y_temp,
        random_state=seed
    )

    train_ds = EEGImageDataset(ee_train, img_train, y_train, augment=True)
    val_ds = EEGImageDataset(ee_val, img_val, y_val, augment=False)
    test_ds = EEGImageDataset(ee_test, img_test, y_test, augment=False)

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available()
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available()
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available()
    )

    print(f"EEG-Image Splitting: Train={len(train_ds)}, Val={len(val_ds)}, Test={len(test_ds)}")
    return {
        "train": train_loader,
        "val": val_loader,
        "test": test_loader
    }


class TriModalDataset(Dataset):
    """
    PyTorch Dataset for Tri-Modal Emotion Recognition (Speech, EEG, Face Images).
    Yields:
        speech_tensor: (1, 500, 64) float32
        eeg_tensor: (2548,) float32
        image_tensor: (1, 48, 48) float32
        label_tensor: int64
    """
    def __init__(
        self,
        speech_features: np.ndarray,
        eeg_features: np.ndarray,
        image_features: np.ndarray,
        labels: np.ndarray,
        augment: bool = False,
        spec_augment: SpecAugment = None
    ):
        self.speech_features = speech_features
        self.eeg_features = eeg_features
        self.image_features = image_features
        self.labels = labels
        self.augment = augment
        self.spec_augment = spec_augment if spec_augment else SpecAugment()

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        # 1. Speech
        sp = self.speech_features[idx]
        if sp.ndim == 2:
            sp = sp[np.newaxis, ...]  # (1, 500, 64)
        if self.augment:
            sp = self.spec_augment(sp)

        # 2. EEG
        ee = self.eeg_features[idx]

        # 3. Image
        img = self.image_features[idx].copy()
        if self.augment and np.random.rand() > 0.5:
            img = np.flip(img, axis=-1).copy()

        # 4. Label
        y = self.labels[idx]

        speech_tensor = torch.from_numpy(sp).float()
        eeg_tensor = torch.from_numpy(ee).float()
        image_tensor = torch.from_numpy(img).float()
        label_tensor = torch.tensor(y, dtype=torch.long)

        return speech_tensor, eeg_tensor, image_tensor, label_tensor


def create_tri_modal_dataloaders(
    speech_data: np.ndarray,
    eeg_data: np.ndarray,
    image_data: np.ndarray,
    labels: np.ndarray,
    batch_size: int = 32,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    num_workers: int = 0,
    seed: int = 42
) -> Dict[str, DataLoader]:
    """
    Stratified train/val/test DataLoader creator for Tri-Modal (Speech + EEG + Image) models.
    """
    val_test_ratio = val_ratio + test_ratio
    indices = np.arange(len(labels))
    train_idx, temp_idx = train_test_split(
        indices,
        test_size=val_test_ratio,
        stratify=labels,
        random_state=seed
    )
    
    test_portion = test_ratio / val_test_ratio
    val_idx, test_idx = train_test_split(
        temp_idx,
        test_size=test_portion,
        stratify=labels[temp_idx],
        random_state=seed
    )

    train_ds = TriModalDataset(
        speech_data[train_idx], eeg_data[train_idx], image_data[train_idx], labels[train_idx], augment=True
    )
    val_ds = TriModalDataset(
        speech_data[val_idx], eeg_data[val_idx], image_data[val_idx], labels[val_idx], augment=False
    )
    test_ds = TriModalDataset(
        speech_data[test_idx], eeg_data[test_idx], image_data[test_idx], labels[test_idx], augment=False
    )

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available()
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available()
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available()
    )

    print(f"Tri-Modal Splitting: Train={len(train_ds)}, Val={len(val_ds)}, Test={len(test_ds)}")
    return {
        "train": train_loader,
        "val": val_loader,
        "test": test_loader
    }


class RepairedTrainDataset(Dataset):
    """Training only: redraw the EEG and face partners from the same emotion on every access.

    Modalities are pseudo-paired by label, so a fixed pairing has no meaning and lets a network memorise
    specific combinations. Validation and test pairings stay fixed. Also applies per-access face and EEG
    augmentation. Train-split samples only; no data crosses splits.
    """

    def __init__(self, base: Dataset, has_speech: bool, has_image: bool, eeg_noise: float = 0.10):
        self.base, self.has_speech, self.has_image, self.eeg_noise = base, has_speech, has_image, eeg_noise
        labels = np.asarray(base.labels)
        self.by_label = {c: np.where(labels == c)[0] for c in np.unique(labels)}

    def __getattr__(self, name):
        return getattr(self.__dict__["base"], name)

    def __len__(self) -> int:
        return len(self.base)

    @staticmethod
    def _augment_face(img: np.ndarray) -> np.ndarray:
        from scipy.ndimage import rotate, shift
        out = img[0]
        out = rotate(out, np.random.uniform(-10, 10), reshape=False, order=1, mode="nearest")
        out = shift(out, np.random.uniform(-3, 3, size=2), order=1, mode="nearest")
        out = (out - 0.5) * np.random.uniform(0.85, 1.15) + 0.5 + np.random.uniform(-0.08, 0.08)
        return np.clip(out, 0.0, 1.0)[np.newaxis, ...].astype(np.float32)

    def __getitem__(self, idx: int):
        y = int(self.base.labels[idx])
        pool = self.by_label[y]
        item = list(self.base[idx])
        # Optional additive-noise augmentation for speech, so the speech branch sees degraded input in training
        max_noise = float(os.environ.get("SPEECH_NOISE", 1.0))
        if self.has_speech and max_noise > 0 and np.random.rand() < 0.5:
            item[0] = item[0] + np.random.uniform(0, max_noise) * torch.randn_like(item[0])
        ee_pos = 1 if self.has_speech else 0
        ee = self.base.eeg_features[np.random.choice(pool)].copy()
        ee += np.random.normal(0, self.eeg_noise, size=ee.shape).astype(np.float32)
        item[ee_pos] = torch.from_numpy(ee).float()
        if self.has_image:
            img_pos = ee_pos + 1
            img = self.base.image_features[np.random.choice(pool)].copy()
            if np.random.rand() > 0.5:
                img = np.flip(img, axis=-1).copy()
            item[img_pos] = torch.from_numpy(self._augment_face(img)).float()
        return tuple(item)


def load_disjoint_dataloaders(
    modality: str = "tri_modal",
    batch_size: int = 64,
    num_workers: int = 0
) -> Dict[str, DataLoader]:
    """
    Load PyTorch DataLoaders configured with strict Subject-Independent and Speaker-Independent
    splits (zero data leakage).
    """
    from src.data.disjoint_data_loader import build_and_cache_strict_disjoint_dataset
    data = build_and_cache_strict_disjoint_dataset(force_rebuild=False)

    if modality == "eeg_speech":
        train_ds = MultimodalDataset(data["train"]["speech"], data["train"]["eeg"], data["train"]["labels"], augment=True)
        val_ds = MultimodalDataset(data["val"]["speech"], data["val"]["eeg"], data["val"]["labels"], augment=False)
        test_ds = MultimodalDataset(data["test"]["speech"], data["test"]["eeg"], data["test"]["labels"], augment=False)
    elif modality == "eeg_image":
        train_ds = EEGImageDataset(data["train"]["eeg"], data["train"]["image"], data["train"]["labels"], augment=True)
        val_ds = EEGImageDataset(data["val"]["eeg"], data["val"]["image"], data["val"]["labels"], augment=False)
        test_ds = EEGImageDataset(data["test"]["eeg"], data["test"]["image"], data["test"]["labels"], augment=False)
    else:  # tri_modal
        train_ds = TriModalDataset(data["train"]["speech"], data["train"]["eeg"], data["train"]["image"], data["train"]["labels"], augment=True)
        val_ds = TriModalDataset(data["val"]["speech"], data["val"]["eeg"], data["val"]["image"], data["val"]["labels"], augment=False)
        test_ds = TriModalDataset(data["test"]["speech"], data["test"]["eeg"], data["test"]["image"], data["test"]["labels"], augment=False)

    train_ds = RepairedTrainDataset(train_ds, has_speech=modality != "eeg_image", has_image=modality != "eeg_speech")

    # Cross-corpus (held-out EmoDB speakers), always tri-modal so every model can be scored on it
    xc = data["xcorpus"]
    xc_ds = TriModalDataset(xc["speech"], xc["eeg"], xc["image"], xc["labels"], augment=False)

    pin = torch.cuda.is_available()
    return {
        "train": DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers, pin_memory=pin),
        "val": DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=pin),
        "test": DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=pin),
        "xcorpus": DataLoader(xc_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=pin)
    }


