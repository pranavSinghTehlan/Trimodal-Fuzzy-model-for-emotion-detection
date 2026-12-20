"""Facial Image Preprocessing and Caching Pipeline.
Loads 48x48 face images from data/images/, aligns them with affective speech and EEG sentiment labels,
and caches image tensors for CUDA GPU training.
"""

import os
import glob
import numpy as np
from PIL import Image
from typing import Dict, List, Tuple, Optional


# CK+ (peak frames only) has no calm or neutral category. Calmness and Neutral therefore share the
# lowest-intensity expression pool (contempt); the face cannot separate them, EEG valence does
# (POSITIVE vs NEUTRAL). Surprise and fear are excluded: they do not correspond to any target class.
EMOTION_TO_FACE_CATEGORIES = {
    0: ["contempt"],             # Calmness: low-intensity expression
    1: ["happy"],                # Happiness
    2: ["contempt"],             # Neutral: low-intensity expression (shared with Calmness)
    3: ["sadness"],              # Sadness
    4: ["anger", "disgust"]      # Anger: negative, high arousal
}


def preprocess_single_image(image_path: str, img_size: int = 48) -> np.ndarray:
    """
    Load, grayscale, resize, and normalize a single face image.
    
    Args:
        image_path: Path to face image file (.png, .jpg, etc.)
        img_size: Target square dimension (default 48x48)
        
    Returns:
        np.ndarray with shape (1, img_size, img_size), float32 in [0, 1]
    """
    if not os.path.exists(image_path):
        raise FileNotFoundError(f"Image not found at path: {image_path}")
        
    img = Image.open(image_path).convert("L")
    img = img.resize((img_size, img_size), Image.Resampling.BILINEAR)
    arr = np.asarray(img, dtype=np.float32) / 255.0
    # Add channel dimension: (1, 48, 48)
    return arr[np.newaxis, ...]


def load_raw_face_pools(image_dir: str = "data/images", img_size: int = 48) -> Dict[str, List[np.ndarray]]:
    """
    Scan all emotion subdirectories in data/images and load image arrays into category pools.
    """
    categories = ["anger", "contempt", "disgust", "fear", "happy", "sadness", "surprise"]
    pools = {cat: [] for cat in categories}
    
    for cat in categories:
        cat_dir = os.path.join(image_dir, cat)
        if not os.path.exists(cat_dir):
            continue
            
        for filepath in glob.glob(os.path.join(cat_dir, "*.*")):
            if filepath.lower().endswith((".png", ".jpg", ".jpeg")):
                try:
                    img_arr = preprocess_single_image(filepath, img_size=img_size)
                    pools[cat].append(img_arr)
                except Exception:
                    continue
                    
    total_imgs = sum(len(v) for v in pools.values())
    print(f"Loaded {total_imgs} raw face images across categories: { {k: len(v) for k, v in pools.items()} }")
    return pools


def build_and_cache_image_dataset(
    image_dir: str = "data/images",
    processed_dir: str = "data/processed",
    img_size: int = 48,
    force_rebuild: bool = False
) -> np.ndarray:
    """
    Build and cache image tensors aligned with existing speech & EEG dataset (labels.npy).
    
    Returns:
        np.ndarray of shape (N, 1, img_size, img_size) float32
    """
    os.makedirs(processed_dir, exist_ok=True)
    cache_path = os.path.join(processed_dir, f"image_features_{img_size}x{img_size}.npy")
    labels_path = os.path.join(processed_dir, "labels.npy")
    
    if not force_rebuild and os.path.exists(cache_path):
        print(f"Loading pre-cached image tensors from {cache_path}...")
        image_data = np.load(cache_path)
        print(f"Loaded Image Tensors: {image_data.shape}, dtype={image_data.dtype}")
        return image_data
        
    if not os.path.exists(labels_path):
        raise FileNotFoundError(f"labels.npy not found in {processed_dir}. Run build_and_cache_real_dataset() first.")
        
    labels = np.load(labels_path)
    pools = load_raw_face_pools(image_dir, img_size=img_size)
    
    # Emotion-specific image arrays
    emotion_to_images: Dict[int, List[np.ndarray]] = {}
    for emo_idx, cat_list in EMOTION_TO_FACE_CATEGORIES.items():
        imgs = []
        for cat in cat_list:
            imgs.extend(pools[cat])
        if len(imgs) == 0:
            # Fallback if category was empty: use any available image
            for cat in pools:
                imgs.extend(pools[cat])
        emotion_to_images[emo_idx] = imgs
        
    print("Aligning facial images with affective dataset labels...")
    aligned_images = []
    counters = {k: 0 for k in emotion_to_images}
    
    rng = np.random.RandomState(42)
    for y in labels:
        img_list = emotion_to_images[int(y)]
        idx = counters[int(y)] % len(img_list)
        counters[int(y)] += 1
        
        base_img = img_list[idx].copy()
        # Random horizontal flip for augmentation diversity during alignment
        if rng.rand() > 0.5:
            base_img = np.flip(base_img, axis=-1).copy()
            
        aligned_images.append(base_img)
        
    image_data = np.array(aligned_images, dtype=np.float32)
    print(f"Caching aligned image tensors to {cache_path}...")
    np.save(cache_path, image_data)
    print(f"Successfully cached image tensors: {image_data.shape} ({image_data.nbytes / 1024 / 1024:.2f} MB)")
    return image_data
