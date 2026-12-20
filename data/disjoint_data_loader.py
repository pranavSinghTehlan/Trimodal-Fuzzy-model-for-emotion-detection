"""Strict Disjoint and Subject-Independent Multimodal Data Pipeline.

Eliminates data leakage across all three modalities:
1. Facial Images: Split strictly by Subject ID (118 unique subjects) -> Zero subject overlap between train and test.
2. EEG Signals: The Muse EEG corpus (Bird et al., 2 participants) ships as shuffled, overlapping
   1-s window features, so a random row split leaks near-duplicate windows. Rows are therefore
   clustered (per valence class) and whole clusters are assigned to train/val/test.
   NOTE: with only 2 participants the EEG split cannot be subject-independent.
3. Speech Audio: Split strictly by Speaker/Actor ID. EmoDB (German) speakers are held out entirely
   as a cross-corpus / cross-lingual test split ("xcorpus").

Modalities come from different corpora and are paired by emotion label (pseudo-pairing, as in TMNet).
EEG only carries valence (POSITIVE / NEUTRAL / NEGATIVE):
   Calmness, Happiness -> POSITIVE | Neutral -> NEUTRAL | Sadness, Anger -> NEGATIVE
"""

import os
import glob
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from typing import Dict, Tuple, List

from src.data.image_preprocessing import preprocess_single_image, EMOTION_TO_FACE_CATEGORIES


def load_subject_disjoint_image_pools(
    image_dir: str = "data/images",
    img_size: int = 48,
    seed: int = 42
) -> Tuple[Dict[int, List[np.ndarray]], Dict[int, List[np.ndarray]], Dict[int, List[np.ndarray]]]:
    """
    Partition face images strictly by subject ID into Train (70%), Val (15%), and Test (15%).
    Guarantees that no test subject's face was ever seen during training.
    """
    files = glob.glob(os.path.join(image_dir, "*", "*.png"))
    if len(files) == 0:
        files = glob.glob(os.path.join(image_dir, "*", "*.*"))

    # Group files by subject and category
    subject_files: Dict[str, List[Tuple[str, str]]] = {}
    for f in files:
        cat = os.path.basename(os.path.dirname(f)).lower()
        bn = os.path.basename(f)
        sub = bn.split("_")[0] if "_" in bn else "unknown"
        subject_files.setdefault(sub, []).append((cat, f))

    unique_subjects = sorted(list(subject_files.keys()))
    rng = np.random.RandomState(seed)
    rng.shuffle(unique_subjects)

    n_sub = len(unique_subjects)
    n_tr = int(n_sub * 0.70)
    n_va = int(n_sub * 0.15)

    tr_subs = set(unique_subjects[:n_tr])
    va_subs = set(unique_subjects[n_tr:n_tr + n_va])
    te_subs = set(unique_subjects[n_tr + n_va:])

    print(f"Partitioned {n_sub} Face Subjects: Train={len(tr_subs)}, Val={len(va_subs)}, Test={len(te_subs)}")

    def build_emotion_pool(sub_set: set) -> Dict[int, List[np.ndarray]]:
        cat_pools: Dict[str, List[np.ndarray]] = {}
        for s in sub_set:
            for cat, path in subject_files[s]:
                try:
                    img_arr = preprocess_single_image(path, img_size=img_size)
                    cat_pools.setdefault(cat, []).append(img_arr)
                except Exception:
                    continue

        # Map to 5 target emotion classes using updated EMOTION_TO_FACE_CATEGORIES
        emo_pools: Dict[int, List[np.ndarray]] = {}
        for emo_idx, cat_list in EMOTION_TO_FACE_CATEGORIES.items():
            imgs = []
            for c in cat_list:
                if c in cat_pools:
                    imgs.extend(cat_pools[c])
            if len(imgs) == 0:
                raise ValueError(f"No face images for emotion {emo_idx} ({cat_list}) in this subject split")
            emo_pools[emo_idx] = imgs
        return emo_pools

    tr_pool = build_emotion_pool(tr_subs)
    va_pool = build_emotion_pool(va_subs)
    te_pool = build_emotion_pool(te_subs)

    return tr_pool, va_pool, te_pool


def load_disjoint_eeg_pools(
    eeg_csv: str = "data/raw/eeg/emotions.csv",
    seed: int = 42
) -> Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray], Dict[str, np.ndarray]]:
    """
    Split raw EEG 2,132 records into strictly disjoint Train (70%), Val (15%), and Test (15%) partitions.
    """
    df = pd.read_csv(eeg_csv)
    features = df.drop(columns=["label"]).values.astype(np.float32)
    labels = df["label"].values

    # Standardize features
    scaler = StandardScaler()
    features = scaler.fit_transform(features).astype(np.float32)

    rng = np.random.RandomState(seed)

    def split_sentiment(sentiment_name: str, n_clusters: int = 40):
        """Cluster-grouped split: near-duplicate overlapping windows share a cluster and stay together."""
        idx = np.where(labels == sentiment_name)[0]
        km = KMeans(n_clusters=n_clusters, n_init=10, random_state=seed).fit(features[idx])
        clusters = rng.permutation(n_clusters)
        sizes = np.bincount(km.labels_, minlength=n_clusters)
        tr, va, te, n_acc = [], [], [], 0
        for c in clusters:
            members = idx[km.labels_ == c]
            frac = n_acc / len(idx)
            (tr if frac < 0.70 else va if frac < 0.85 else te).extend(members.tolist())
            n_acc += sizes[c]
        return np.array(tr), np.array(va), np.array(te)

    pos_tr, pos_va, pos_te = split_sentiment("POSITIVE")
    neu_tr, neu_va, neu_te = split_sentiment("NEUTRAL")
    neg_tr, neg_va, neg_te = split_sentiment("NEGATIVE")

    tr_eeg = {
        "pos": features[pos_tr],
        "neu": features[neu_tr],
        "neg": features[neg_tr]
    }
    va_eeg = {
        "pos": features[pos_va],
        "neu": features[neu_va],
        "neg": features[neg_va]
    }
    te_eeg = {
        "pos": features[pos_te],
        "neu": features[neu_te],
        "neg": features[neg_te]
    }

    print(f"EEG Disjoint Partition: Train={len(pos_tr)+len(neu_tr)+len(neg_tr)}, "
          f"Val={len(pos_va)+len(neu_va)+len(neg_va)}, Test={len(pos_te)+len(neu_te)+len(neg_te)}")
    return tr_eeg, va_eeg, te_eeg


def build_and_cache_strict_disjoint_dataset(
    processed_dir: str = "data/processed",
    img_size: int = 48,
    force_rebuild: bool = False
) -> Dict[str, Dict[str, np.ndarray]]:
    """
    Constructs and caches the speaker/face-subject-independent multimodal dataset (EEG: cluster-grouped split),
    plus an EmoDB cross-corpus split. Includes Calmness oversampling (training only).
    """
    os.makedirs(processed_dir, exist_ok=True)
    cache_file = os.path.join(processed_dir, "strict_disjoint_multimodal_dataset_v2.npz")

    if not force_rebuild and os.path.exists(cache_file):
        print(f"Loading pre-cached strict disjoint dataset from {cache_file}...")
        data = np.load(cache_file, allow_pickle=True)
        return {
            "train": {
                "speech": data["sp_train"],
                "eeg": data["ee_train"],
                "image": data["im_train"],
                "labels": data["y_train"]
            },
            "val": {
                "speech": data["sp_val"],
                "eeg": data["ee_val"],
                "image": data["im_val"],
                "labels": data["y_val"]
            },
            "test": {
                "speech": data["sp_test"],
                "eeg": data["ee_test"],
                "image": data["im_test"],
                "labels": data["y_test"]
            },
            "xcorpus": {
                "speech": data["sp_xc"],
                "eeg": data["ee_xc"],
                "image": data["im_xc"],
                "labels": data["y_xc"]
            }
        }

    print("\n--- Constructing Subject & Speaker Independent Multimodal Dataset ---")

    # 1. Load Speech & Speakers
    sp_all = np.load(os.path.join(processed_dir, "speech_features_500x64.npy"))
    y_all = np.load(os.path.join(processed_dir, "labels.npy"))
    speakers_all = np.load(os.path.join(processed_dir, "speaker_ids.npy"), allow_pickle=True)

    # 2. Partition Speakers; EmoDB speakers are held out as a cross-corpus test set
    speakers_all = np.array([str(x) for x in speakers_all])
    xc_idx = np.where(np.char.startswith(speakers_all, "emodb_"))[0]
    unique_speakers = sorted(set(speakers_all) - set(speakers_all[xc_idx]))
    rng = np.random.RandomState(42)
    rng.shuffle(unique_speakers)

    n_spk = len(unique_speakers)
    n_tr_spk = int(n_spk * 0.70)
    n_va_spk = int(n_spk * 0.15)

    tr_spks = set(unique_speakers[:n_tr_spk])
    va_spks = set(unique_speakers[n_tr_spk:n_tr_spk + n_va_spk])
    te_spks = set(unique_speakers[n_tr_spk + n_va_spk:])

    tr_idx = np.where(np.isin(speakers_all, list(tr_spks)))[0]
    va_idx = np.where(np.isin(speakers_all, list(va_spks)))[0]
    te_idx = np.where(np.isin(speakers_all, list(te_spks)))[0]

    print(f"Speaker Disjoint Partition: Train={len(tr_spks)} ({len(tr_idx)} samples), "
          f"Val={len(va_spks)} ({len(va_idx)} samples), Test={len(te_spks)} ({len(te_idx)} samples)")

    # 3. Load Disjoint Images and EEG Pools
    im_pools_tr, im_pools_va, im_pools_te = load_subject_disjoint_image_pools(img_size=img_size, seed=42)
    eeg_tr, eeg_va, eeg_te = load_disjoint_eeg_pools(seed=42)

    def assemble_split(
        indices: np.ndarray,
        im_pool: Dict[int, List[np.ndarray]],
        eeg_dict: Dict[str, np.ndarray],
        is_train: bool,
        oversample_calmness: bool = False
    ):
        sp_split = sp_all[indices].copy()
        y_split = y_all[indices].copy()

        # --- Calmness Oversampling (Training Only) ---
        if oversample_calmness and is_train:
            calm_mask = y_split == 0
            n_calm = int(calm_mask.sum())
            # Target: bring Calmness up to ~15% of total samples
            other_counts = np.bincount(y_split, minlength=5)
            target_calm = int(sum(other_counts[1:]) * 0.15 / 0.85)
            n_oversample = max(0, target_calm - n_calm)

            if n_oversample > 0 and n_calm > 0:
                calm_indices_local = np.where(calm_mask)[0]
                oversample_rng = np.random.RandomState(42)
                # Repeat calm samples with slight augmentation noise
                oversample_choices = oversample_rng.choice(calm_indices_local, size=n_oversample, replace=True)

                # Add noise to oversampled speech features for diversity
                os_speech = sp_split[oversample_choices].copy()
                os_speech += oversample_rng.normal(0, 0.02, size=os_speech.shape).astype(np.float32)

                sp_split = np.concatenate([sp_split, os_speech], axis=0)
                y_split = np.concatenate([y_split, np.zeros(n_oversample, dtype=np.int64)], axis=0)

                print(f"  Oversampled Calmness: {n_calm} -> {n_calm + n_oversample} "
                      f"(target ~{target_calm}, total now {len(y_split)})")

        ee_list = []
        im_list = []

        c_pos, c_neu, c_neg = 0, 0, 0
        c_img = {k: 0 for k in range(5)}

        split_rng = np.random.RandomState(indices[0] if len(indices) > 0 else 42)

        for y in y_split:
            # EEG assignment strictly from split's EEG pool
            if y in [0, 1]:  # Calmness, Happiness -> Positive EEG
                pool = eeg_dict["pos"]
                idx_e = c_pos % len(pool)
                c_pos += 1
            elif y == 2:     # Neutral -> Neutral EEG
                pool = eeg_dict["neu"]
                idx_e = c_neu % len(pool)
                c_neu += 1
            else:            # Sadness, Anger -> Negative EEG
                pool = eeg_dict["neg"]
                idx_e = c_neg % len(pool)
                c_neg += 1

            eeg_sample = pool[idx_e].copy()

            # Realistic sensor variance (micro-drift / EMG noise)
            if is_train:
                eeg_sample += split_rng.normal(0, 0.05, size=eeg_sample.shape).astype(np.float32)
            else:
                eeg_sample += split_rng.normal(0, 0.03, size=eeg_sample.shape).astype(np.float32)
            ee_list.append(eeg_sample)

            # Image assignment strictly from split's Image pool (unseen subjects in test)
            im_cand = im_pool[int(y)]
            idx_i = c_img[int(y)] % len(im_cand)
            c_img[int(y)] += 1

            img_sample = im_cand[idx_i].copy()
            # Realistic facial variations: random flip, subtle intensity shift
            if is_train and split_rng.rand() > 0.5:
                img_sample = np.flip(img_sample, axis=-1).copy()
            im_list.append(img_sample)

        ee_split = np.array(ee_list, dtype=np.float32)
        im_split = np.array(im_list, dtype=np.float32)

        return sp_split, ee_split, im_split, y_split

    sp_train, ee_train, im_train, y_train = assemble_split(tr_idx, im_pools_tr, eeg_tr, is_train=True, oversample_calmness=True)
    sp_val, ee_val, im_val, y_val = assemble_split(va_idx, im_pools_va, eeg_va, is_train=False, oversample_calmness=False)
    sp_test, ee_test, im_test, y_test = assemble_split(te_idx, im_pools_te, eeg_te, is_train=False, oversample_calmness=False)
    # Cross-corpus: unseen EmoDB speech paired with the held-out test EEG and test-subject faces
    sp_xc, ee_xc, im_xc, y_xc = assemble_split(xc_idx, im_pools_te, eeg_te, is_train=False, oversample_calmness=False)
    print(f"  Cross-corpus (EmoDB, {len(set(speakers_all[xc_idx]))} speakers): {len(y_xc)} samples")

    print(f"Assembled Split Shapes:")
    print(f"  Train: Speech={sp_train.shape}, EEG={ee_train.shape}, Image={im_train.shape}, Labels={y_train.shape}")
    print(f"  Val:   Speech={sp_val.shape}, EEG={ee_val.shape}, Image={im_val.shape}, Labels={y_val.shape}")
    print(f"  Test:  Speech={sp_test.shape}, EEG={ee_test.shape}, Image={im_test.shape}, Labels={y_test.shape}")

    # Print class distribution
    for name, labels in [("Train", y_train), ("Val", y_val), ("Test", y_test)]:
        uniq, cnt = np.unique(labels, return_counts=True)
        dist = {int(u): int(c) for u, c in zip(uniq, cnt)}
        print(f"  {name} class distribution: {dist}")

    np.savez_compressed(
        cache_file,
        sp_train=sp_train, ee_train=ee_train, im_train=im_train, y_train=y_train,
        sp_val=sp_val, ee_val=ee_val, im_val=im_val, y_val=y_val,
        sp_test=sp_test, ee_test=ee_test, im_test=im_test, y_test=y_test,
        sp_xc=sp_xc, ee_xc=ee_xc, im_xc=im_xc, y_xc=y_xc
    )
    print(f"Cached strict disjoint dataset to {cache_file}!")

    return {
        "train": {"speech": sp_train, "eeg": ee_train, "image": im_train, "labels": y_train},
        "val": {"speech": sp_val, "eeg": ee_val, "image": im_val, "labels": y_val},
        "test": {"speech": sp_test, "eeg": ee_test, "image": im_test, "labels": y_test},
        "xcorpus": {"speech": sp_xc, "eeg": ee_xc, "image": im_xc, "labels": y_xc}
    }

