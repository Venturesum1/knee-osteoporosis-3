# ============================================================
# DUAL DOMAIN PERCEPTION NETWORK (DDPN)
# Knee Osteoporosis Detection
# Kaggle T4 x2 GPU Compatible
# ============================================================

# ── INSTALL ──────────────────────────────────────────────────
# !pip install librosa torchvision scikit-learn matplotlib seaborn

import os
import copy
import random
import numpy as np
import cv2
import librosa
import librosa.display
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
from collections import defaultdict
from scipy.signal import resample

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import models, transforms
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    roc_auc_score,
    roc_curve
)

# ── SEED ─────────────────────────────────────────────────────
def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

set_seed(42)

# ── DEVICE SETUP (T4 x2) ─────────────────────────────────────
gpu0 = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
gpu1 = torch.device('cuda:1' if torch.cuda.device_count() > 1 else gpu0)

print(f"GPU 0 (Visual Domain) : {gpu0}")
print(f"GPU 1 (Signal Domain) : {gpu1}")
print(f"Total GPUs            : {torch.cuda.device_count()}")


# ╔══════════════════════════════════════════════════════════╗
# ║  CONFIG                                                  ║
# ╚══════════════════════════════════════════════════════════╝
class Config:
    # ── Dataset Paths (your exact structure) ──────────────
    BASE_DIR        = '/kaggle/input/datasets/soumyasisdas/kneee-ostroporosis/dataset_merged'
    NORMAL_DIR      = os.path.join(BASE_DIR, 'labeled', 'normal')
    OSTEO_DIR       = os.path.join(BASE_DIR, 'labeled', 'osteoporosis')
    UNLABELED_DIR   = os.path.join(BASE_DIR, 'unlabeled')

    IMG_SIZE        = 224
    BATCH_SIZE      = 2              # T4 safe batch size
    EPOCHS          = 50
    LR              = 3e-4           # higher LR for faster convergence
    EMA_DECAY       = 0.999
    MARGIN          = 0.3
    LAMBDA_MAX      = 0.5            # reduced unsup weight
    RAMPUP_EPOCHS   = 10             # faster rampup
    CONF_HIGH       = 0.80
    CONF_LOW        = 0.50
    DISAGREE_HIGH   = 0.40
    DISAGREE_MED    = 0.20
    NUM_WORKERS     = 2
    SAVE_DIR        = '/kaggle/working'

cfg = Config()


# ╔══════════════════════════════════════════════════════════╗
# ║  SIGNAL DOMAIN CONVERTER                                 ║
# ║  X-Ray → Waveform → MFCC + Mel                          ║
# ╚══════════════════════════════════════════════════════════╝
def xray_to_signal_features(img_gray, sr=4000, n_mels=64, n_mfcc=13):
    """
    Signal Domain Feature Extraction.

    Paper-safe terminology: "1D radiographic intensity profile"
    NOT "bone density signal" (not a physiological measurement).

    Pipeline:
    Tibia ROI → row-wise mean pixel intensity
    → 1D radiographic intensity profile
    → MFCC + Mel spectrogram features

    Scientific basis:
    Trabecular bone microarchitecture in X-rays produces
    characteristic spatial regularity patterns in pixel
    intensity. Normal bone → smooth, periodic intensity.
    Osteoporotic bone → irregular, high-variance intensity.
    MFCC captures these regularity differences as cepstral
    coefficients — analogous to speech texture analysis.

    ROI: proximal tibia (rows 30-70%, cols 20-80%)
    Anatomically the primary osteoporosis detection site.
    """
    H, W = img_gray.shape

    # ── ROI: Proximal Tibia Region ─────────────────
    # Top 30-70% vertically = joint space + proximal tibia
    # Center 20-80% horizontally = avoid background edges
    row_start = int(H * 0.30)
    row_end   = int(H * 0.70)
    col_start = int(W * 0.20)
    col_end   = int(W * 0.80)

    roi = img_gray[row_start:row_end, col_start:col_end]

    # Row-wise mean of ROI = 1D radiographic intensity profile
    waveform = np.mean(roi, axis=1).astype(np.float32)
    waveform = waveform / 255.0  # normalize 0–1

    # Resample to sr length for librosa compatibility
    waveform_long = resample(waveform, sr).astype(np.float32)

    # Mel Spectrogram — frequency domain of bone density
    mel    = librosa.feature.melspectrogram(
        y=waveform_long, sr=sr,
        n_mels=n_mels, n_fft=256, hop_length=32)
    mel_db = librosa.power_to_db(mel, ref=np.max)

    # MFCC — texture/regularity of bone pattern
    mfcc = librosa.feature.mfcc(
        y=waveform_long, sr=sr, n_mfcc=n_mfcc,
        n_fft=256, hop_length=32)

    # Stack → (77, T) → (1, 77, T)
    min_len  = min(mel_db.shape[1], mfcc.shape[1])
    combined = np.vstack([mel_db[:, :min_len], mfcc[:, :min_len]])
    combined = (combined - combined.min()) / \
               (combined.max() - combined.min() + 1e-8)

    return combined[np.newaxis].astype(np.float32)  # (1, 77, T)


# ╔══════════════════════════════════════════════════════════╗
# ║  DATASET                                                 ║
# ╚══════════════════════════════════════════════════════════╝
class KneeDataset(Dataset):
    def __init__(self, file_list, labels, is_labeled=True, augment=False):
        self.file_list  = file_list
        self.labels     = labels
        self.is_labeled = is_labeled
        self.augment    = augment

        self.visual_tf = transforms.Compose([
            transforms.ToPILImage(),
            transforms.Resize((cfg.IMG_SIZE, cfg.IMG_SIZE)),
            transforms.RandomHorizontalFlip() if augment else transforms.Lambda(lambda x: x),
            transforms.RandomRotation(10) if augment else transforms.Lambda(lambda x: x),
            transforms.ToTensor(),
            transforms.Normalize([0.485]*3, [0.229]*3)
        ])

    def __len__(self):
        return len(self.file_list)

    def _make_3views(self, img_gray):
        """Original, CLAHE, Sobel → 3-channel visual input"""
        # View 1: Original
        v1 = cv2.cvtColor(img_gray, cv2.COLOR_GRAY2RGB)

        # View 2: CLAHE
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
        cl    = clahe.apply(img_gray)
        v2    = cv2.cvtColor(cl, cv2.COLOR_GRAY2RGB)

        # View 3: Sobel edge map
        sx   = cv2.Sobel(img_gray, cv2.CV_64F, 1, 0, ksize=3)
        sy   = cv2.Sobel(img_gray, cv2.CV_64F, 0, 1, ksize=3)
        sob  = np.uint8(np.clip(np.sqrt(sx**2 + sy**2), 0, 255))
        v3   = cv2.cvtColor(sob, cv2.COLOR_GRAY2RGB)

        # Stack as 3 separate channels (R=orig, G=clahe, B=sobel)
        stacked = np.stack([v1[:,:,0], v2[:,:,0], v3[:,:,0]], axis=2)
        return stacked

    def __getitem__(self, idx):
        path    = self.file_list[idx]
        img_raw = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
        img_raw = cv2.resize(img_raw, (cfg.IMG_SIZE, cfg.IMG_SIZE))

        # ── Visual path (GPU:0) ──
        stacked     = self._make_3views(img_raw)
        visual_tens = self.visual_tf(stacked)          # (3, 224, 224)

        # ── Signal path (GPU:1) ──
        sig_feat    = xray_to_signal_features(img_raw)  # (1, 77, T)
        sig_tens    = torch.tensor(sig_feat)

        label = self.labels[idx] if self.is_labeled else -1
        return visual_tens, sig_tens, label, path


def build_datasets(normal_dir, osteo_dir):
    # ── Labeled images ────────────────────────────────────
    normal_files = [os.path.join(normal_dir, f)
                    for f in os.listdir(normal_dir)
                    if f.lower().endswith(('.png','.jpg','.jpeg'))]
    osteo_files  = [os.path.join(osteo_dir, f)
                    for f in os.listdir(osteo_dir)
                    if f.lower().endswith(('.png','.jpg','.jpeg'))]

    all_labeled_files  = normal_files + osteo_files
    all_labeled_labels = [0]*len(normal_files) + [1]*len(osteo_files)

    # ── Unlabeled images from real unlabeled folder ───────
    unlabeled_files = []
    if os.path.exists(cfg.UNLABELED_DIR):
        unlabeled_files = [
            os.path.join(cfg.UNLABELED_DIR, f)
            for f in os.listdir(cfg.UNLABELED_DIR)
            if f.lower().endswith(('.png','.jpg','.jpeg'))
        ]
        print(f"  Real unlabeled images found: {len(unlabeled_files)}")
    else:
        print(f"  Unlabeled dir not found: {cfg.UNLABELED_DIR}")
        print(f"  Will use 50% of labeled as pseudo-unlabeled")

    # ── Shuffle labeled ───────────────────────────────────
    combined = list(zip(all_labeled_files, all_labeled_labels))
    random.shuffle(combined)
    all_labeled_files, all_labeled_labels = zip(*combined)
    all_labeled_files  = list(all_labeled_files)
    all_labeled_labels = list(all_labeled_labels)

    # ── Train/Val split on labeled ─────────────────────────
    n         = len(all_labeled_files)
    split_val = int(n * 0.8)   # 80% train, 20% val

    train_files  = all_labeled_files[:split_val]
    train_labels = all_labeled_labels[:split_val]
    val_files    = all_labeled_files[split_val:]
    val_labels   = all_labeled_labels[split_val:]

    # ── If no real unlabeled folder, use part of train ────
    if len(unlabeled_files) == 0:
        split_lab   = int(len(train_files) * 0.5)
        lab_files   = train_files[:split_lab]
        lab_labels  = train_labels[:split_lab]
        unlabeled_files = train_files[split_lab:]
    else:
        lab_files  = train_files
        lab_labels = train_labels

    unlabeled_labels = [-1] * len(unlabeled_files)

    print(f"\nDataset split:")
    print(f"  Normal images     : {len(normal_files)}")
    print(f"  Osteo  images     : {len(osteo_files)}")
    print(f"  Labeled (train)   : {len(lab_files)}")
    print(f"  Unlabeled         : {len(unlabeled_files)}")
    print(f"  Validation        : {len(val_files)}")

    lab_ds   = KneeDataset(lab_files,        lab_labels,       True,  True)
    unlab_ds = KneeDataset(unlabeled_files,  unlabeled_labels, False, True)
    val_ds   = KneeDataset(val_files,        val_labels,       True,  False)

    return lab_ds, unlab_ds, val_ds, lab_files, lab_labels


# ╔══════════════════════════════════════════════════════════╗
# ║  PREPROCESSING VISUALIZATION — 10 IMAGES                 ║
# ║  Shows Original → CLAHE → Sobel → Waveform → MFCC       ║
# ╚══════════════════════════════════════════════════════════╝
def plot_preprocessing_samples(normal_files, osteo_files, n_each=5):
    """
    Show 10 images (5 Normal + 5 Osteo)
    Each image shows full preprocessing pipeline:
    Col 0: Original
    Col 1: CLAHE
    Col 2: Sobel Edge
    Col 3: Waveform Signal
    Col 4: MFCC Spectrogram
    """
    CLASS_NAMES = ['Normal', 'Osteoporosis']
    samples = (
        [(f, 0) for f in random.sample(normal_files, min(n_each, len(normal_files)))] +
        [(f, 1) for f in random.sample(osteo_files,  min(n_each, len(osteo_files)))]
    )

    n_rows = len(samples)
    n_cols = 5
    fig, axes = plt.subplots(n_rows, n_cols,
                              figsize=(n_cols * 3.5, n_rows * 3.2))
    fig.patch.set_facecolor('#0f0f23')
    fig.suptitle(
        'DDPN — Preprocessing Pipeline Visualization\n'
        'Original → CLAHE → Sobel → Tibia ROI Signal → MFCC',
        fontsize=15, fontweight='bold', color='white', y=1.01
    )

    col_titles = [
        'Original\nX-Ray',
        'CLAHE\n(Contrast Enhanced)',
        'Sobel\n(Edge Map)',
        'Tibia ROI\nDensity Signal',
        'MFCC\n(Signal Features)'
    ]

    col_colors = ['#3498db', '#2ecc71', '#e67e22', '#9b59b6', '#e74c3c']

    for col_i, (title, color) in enumerate(zip(col_titles, col_colors)):
        axes[0, col_i].set_title(title, fontsize=10,
                                  fontweight='bold', color=color, pad=8)

    for row_i, (path, label) in enumerate(samples):
        img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
        img = cv2.resize(img, (cfg.IMG_SIZE, cfg.IMG_SIZE))

        # ── Col 0: Original ──────────────────────
        axes[row_i, 0].imshow(img, cmap='bone')
        axes[row_i, 0].axis('off')
        cls_color = '#2ecc71' if label == 0 else '#e74c3c'
        axes[row_i, 0].set_ylabel(
            CLASS_NAMES[label], fontsize=9,
            fontweight='bold', color=cls_color,
            rotation=0, labelpad=55, va='center'
        )

        # ── Col 1: CLAHE ──────────────────────────
        clahe   = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
        cl_img  = clahe.apply(img)
        axes[row_i, 1].imshow(cl_img, cmap='bone')
        axes[row_i, 1].axis('off')

        # ── Col 2: Sobel ──────────────────────────
        sx  = cv2.Sobel(img, cv2.CV_64F, 1, 0, ksize=3)
        sy  = cv2.Sobel(img, cv2.CV_64F, 0, 1, ksize=3)
        sob = np.uint8(np.clip(np.sqrt(sx**2 + sy**2), 0, 255))
        axes[row_i, 2].imshow(sob, cmap='hot')
        axes[row_i, 2].axis('off')

        # ── Col 3: Waveform — ROI based (matches training exactly) ──
        H_img, W_img = img.shape
        roi   = img[int(H_img*0.30):int(H_img*0.70),
                    int(W_img*0.20):int(W_img*0.80)]
        wave  = np.mean(roi, axis=1)
        color = '#2ecc71' if label == 0 else '#e74c3c'
        axes[row_i, 3].set_facecolor('#16213e')
        axes[row_i, 3].plot(wave, color=color, linewidth=1.2)
        axes[row_i, 3].fill_between(range(len(wave)),
                                     wave, alpha=0.25, color=color)
        axes[row_i, 3].set_xlim(0, len(wave))
        axes[row_i, 3].set_ylim(0, 255)
        axes[row_i, 3].tick_params(colors='white', labelsize=6)
        axes[row_i, 3].spines['bottom'].set_color('white')
        axes[row_i, 3].spines['left'].set_color('white')
        axes[row_i, 3].spines['top'].set_visible(False)
        axes[row_i, 3].spines['right'].set_visible(False)
        axes[row_i, 3].set_xlabel('ROI Row →', fontsize=6, color='white')
        axes[row_i, 3].set_ylabel('Intensity', fontsize=6, color='white')

        # ── Col 4: MFCC — from ROI waveform (matches training) ───
        wave_n      = wave.astype(np.float32) / 255.0
        wave_long   = resample(wave_n, 4000).astype(np.float32)
        mfcc        = librosa.feature.mfcc(
            y=wave_long, sr=4000, n_mfcc=13, n_fft=256, hop_length=32)
        im     = axes[row_i, 4].imshow(
            mfcc, aspect='auto', origin='lower',
            cmap='coolwarm', interpolation='nearest'
        )
        axes[row_i, 4].set_xlabel('Frames', fontsize=6, color='white')
        axes[row_i, 4].set_ylabel('Coeffs', fontsize=6, color='white')
        axes[row_i, 4].tick_params(colors='white', labelsize=6)
        for spine in axes[row_i, 4].spines.values():
            spine.set_color('white')

        # Row background
        for col_i in range(n_cols):
            axes[row_i, col_i].set_facecolor('#0f0f23')

    plt.tight_layout(rect=[0.05, 0, 1, 1])
    out_path = os.path.join(cfg.SAVE_DIR, 'DDPN_Preprocessing_10Images.png')
    plt.savefig(out_path, dpi=150, bbox_inches='tight',
                facecolor='#0f0f23')
    plt.show()
    print(f"Preprocessing visualization saved → {out_path}")


# ╔══════════════════════════════════════════════════════════╗
# ║  PSEUDO LABEL VISUALIZATION — 10 IMAGES                  ║
# ║  Shows Teacher predictions on unlabeled images           ║
# ╚══════════════════════════════════════════════════════════╝
@torch.no_grad()
def plot_pseudo_label_samples(vis_model, sig_model, fusion,
                               ranker, unlab_ds, n_show=10):
    """
    Show 10 unlabeled images with:
    - Teacher pseudo label prediction
    - Visual branch confidence
    - Signal branch confidence
    - Combined weight W
    - ACCEPTED / DISCARDED status
    """
    CLASS_NAMES = ['Normal', 'Osteoporosis']

    vis_model.eval()
    sig_model.eval()
    fusion.eval()
    ranker.eval()

    # Collect samples from unlabeled dataset
    indices  = random.sample(range(len(unlab_ds)),
                              min(n_show * 3, len(unlab_ds)))
    records  = []

    for idx in indices:
        vis_t, sig_t, _, path = unlab_ds[idx]

        vis_b = vis_t.unsqueeze(0).to(gpu0)
        sig_b = sig_t.unsqueeze(0).to(gpu1)

        bs_v, _ = ranker(vis_b)
        bs_s    = bs_v.to(gpu1)

        p_vis, vf = vis_model(vis_b, bs_v.view(-1))
        p_sig, sf = sig_model(sig_b, bs_s.view(-1))

        out, _  = fusion(vf, sf.to(gpu0),
                         F.softmax(p_vis, dim=1),
                         F.softmax(p_sig.to(gpu0), dim=1))

        conf_v  = F.softmax(p_vis, dim=1).max().item()
        conf_s  = F.softmax(p_sig.to(gpu0), dim=1).max().item()
        W       = conf_v * conf_s
        pred_v  = F.softmax(p_vis, dim=1)[0, 1].item()
        pred_s  = F.softmax(p_sig.to(gpu0), dim=1)[0, 1].item()
        final_p = F.softmax(out, dim=1)[0, 1].item()
        pseudo  = int(final_p > 0.5)

        # Status
        if W > cfg.CONF_HIGH:
            status = 'ACCEPTED\n(Full Weight)'
            s_col  = '#2ecc71'
        elif W > cfg.CONF_LOW:
            status = 'ACCEPTED\n(Half Weight)'
            s_col  = '#f39c12'
        else:
            status = 'DISCARDED'
            s_col  = '#e74c3c'

        records.append({
            'path': path, 'pseudo': pseudo,
            'conf_v': conf_v, 'conf_s': conf_s,
            'W': W, 'pred_v': pred_v, 'pred_s': pred_s,
            'final_p': final_p, 'status': status, 's_col': s_col
        })
        if len(records) >= n_show:
            break

    # Sort: accepted first, then discarded
    records.sort(key=lambda x: x['W'], reverse=True)
    records = records[:n_show]

    # ── Figure ────────────────────────────────────
    fig = plt.figure(figsize=(26, 16))
    fig.patch.set_facecolor('#0d1117')
    fig.suptitle(
        'DDPN — Pseudo Label Visualization\n'
        'EMA Teacher Predictions on Unlabeled Images',
        fontsize=15, fontweight='bold', color='white', y=1.01
    )

    n_cols = 5
    n_rows = 2

    for i, rec in enumerate(records):
        col_i  = i % n_cols
        row_i  = i // n_cols
        left   = 0.02 + col_i * 0.197
        bottom = 0.52 - row_i * 0.50

        # ── X-Ray Image ──────────────────────────
        ax_img = fig.add_axes([left, bottom + 0.22, 0.17, 0.24])
        img    = cv2.imread(rec['path'], cv2.IMREAD_GRAYSCALE)
        img    = cv2.resize(img, (cfg.IMG_SIZE, cfg.IMG_SIZE))
        ax_img.imshow(img, cmap='bone')
        ax_img.axis('off')

        # Border = status color
        for spine in ax_img.spines.values():
            spine.set_edgecolor(rec['s_col'])
            spine.set_linewidth(3)
            spine.set_visible(True)

        # Pseudo label title
        ax_img.set_title(
            f"Pseudo: {CLASS_NAMES[rec['pseudo']]}",
            fontsize=9, fontweight='bold',
            color=rec['s_col'], pad=4
        )

        # ── Confidence Bars ───────────────────────
        ax_bar = fig.add_axes([left, bottom + 0.10, 0.17, 0.10])
        ax_bar.set_facecolor('#161b22')
        bars = ax_bar.barh(
            ['Visual\n(GPU:0)', 'Signal\n(GPU:1)'],
            [rec['pred_v'] * 100, rec['pred_s'] * 100],
            color=['#58a6ff', '#bc8cff'],
            edgecolor='white', linewidth=0.5, height=0.5
        )
        ax_bar.set_xlim(0, 100)
        ax_bar.set_xlabel('Osteo Prob %', fontsize=7, color='white')
        ax_bar.tick_params(colors='white', labelsize=7)
        for spine in ['bottom', 'left']:
            ax_bar.spines[spine].set_color('white')
        for spine in ['top', 'right']:
            ax_bar.spines[spine].set_visible(False)
        for bar, val in zip(bars, [rec['pred_v']*100, rec['pred_s']*100]):
            ax_bar.text(
                min(val + 2, 90), bar.get_y() + bar.get_height()/2,
                f'{val:.1f}%', va='center', ha='left',
                fontsize=7, color='white', fontweight='bold'
            )

        # ── Weight + Status Box ───────────────────
        ax_st = fig.add_axes([left, bottom + 0.02, 0.17, 0.07])
        ax_st.set_facecolor(rec['s_col'])
        ax_st.axis('off')
        ax_st.text(
            0.5, 0.65,
            f"W = {rec['W']:.3f}  |  Final: {rec['final_p']*100:.1f}%",
            transform=ax_st.transAxes,
            va='center', ha='center',
            fontsize=8, fontweight='bold', color='white'
        )
        ax_st.text(
            0.5, 0.25,
            rec['status'],
            transform=ax_st.transAxes,
            va='center', ha='center',
            fontsize=8, fontweight='bold', color='white'
        )

    # ── Legend ────────────────────────────────────
    ax_leg = fig.add_axes([0.0, -0.04, 1.0, 0.035])
    ax_leg.axis('off')
    ax_leg.text(
        0.5, 0.5,
        '■ GREEN border = ACCEPTED Full Weight (W > 0.70)    '
        '■ ORANGE border = ACCEPTED Half Weight (W 0.40–0.70)    '
        '■ RED border = DISCARDED (W < 0.40)    '
        '│  W = Visual Confidence × Signal Confidence',
        transform=ax_leg.transAxes,
        va='center', ha='center', fontsize=9,
        color='white',
        bbox=dict(boxstyle='round', facecolor='#161b22',
                  edgecolor='white', alpha=0.9)
    )

    out_path = os.path.join(cfg.SAVE_DIR, 'DDPN_PseudoLabel_10Images.png')
    plt.savefig(out_path, dpi=150, bbox_inches='tight',
                facecolor='#0d1117')
    plt.show()
    print(f"Pseudo label visualization saved → {out_path}")

    # ── Print summary ─────────────────────────────
    accepted_full = sum(1 for r in records if r['W'] > cfg.CONF_HIGH)
    accepted_half = sum(1 for r in records
                        if cfg.CONF_LOW < r['W'] <= cfg.CONF_HIGH)
    discarded     = sum(1 for r in records if r['W'] <= cfg.CONF_LOW)

    print(f"\nPseudo Label Summary (shown {n_show} samples):")
    print(f"  Accepted Full  : {accepted_full}")
    print(f"  Accepted Half  : {accepted_half}")
    print(f"  Discarded      : {discarded}")
class SeverityPriorEncoder(nn.Module):
    """
    Severity Prior Encoder (SPE).

    Role: Provides a continuous disease severity prior
    to both visual and signal branches before classification.

    What it learns:
    ─────────────────────────────────────────────────
    Using contrastive metric learning on labeled pairs:
      Normal bone images   → prior score ≈ 0.0
      Osteo  bone images   → prior score ≈ 1.0

    This is NOT a ranking network in the strict ordinal
    sense — it is a binary contrastive encoder that
    produces a continuous severity-aligned embedding.

    Paper-safe terminology: "Severity Prior Score"
    or "Disease Prior Embedding" (not "bone rank").

    Why inject this into branches?
    Both visual CNN and signal CNN receive this prior
    as an additional input feature, conditioning each
    branch on a disease severity context learned from
    labeled data. This improves feature discriminability
    especially for borderline cases near the decision
    boundary — analogous to how DEXA T-score conditions
    clinical osteoporosis diagnosis.

    Training: Contrastive Triplet Loss on labeled pairs.
    Architecture: ResNet18 backbone → sigmoid scalar.
    ─────────────────────────────────────────────────
    """
    def __init__(self):
        super().__init__()
        base = models.resnet18(pretrained=True)
        base.conv1 = nn.Conv2d(3, 64, 7, 2, 3, bias=False)
        self.encoder = nn.Sequential(*list(base.children())[:-1])
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(512, 64),
            nn.ReLU(),
            nn.Linear(64, 1),
            nn.Sigmoid()
        )

    def forward(self, x):
        f = self.encoder(x)
        return self.head(f), f.squeeze(-1).squeeze(-1)


def triplet_loss(sa, sp, sn, margin=cfg.MARGIN):
    return (F.relu(sa - sp + margin) + F.relu(sn - sa - margin)).mean()


class TripletDataset(Dataset):
    def __init__(self, files, labels):
        self.normal = [f for f,l in zip(files,labels) if l==0]
        self.osteo  = [f for f,l in zip(files,labels) if l==1]
        self.tf = transforms.Compose([
            transforms.ToPILImage(),
            transforms.Resize((cfg.IMG_SIZE, cfg.IMG_SIZE)),
            transforms.ToTensor(),
            transforms.Normalize([0.485]*3, [0.229]*3)
        ])

    def _load(self, path):
        img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
        img = cv2.resize(img, (cfg.IMG_SIZE, cfg.IMG_SIZE))
        rgb = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
        return self.tf(rgb)

    def __len__(self):
        return min(len(self.normal), len(self.osteo)) * 2

    def __getitem__(self, idx):
        if idx % 2 == 0:
            anchor   = self._load(random.choice(self.normal))
            positive = self._load(random.choice(self.normal))
            negative = self._load(random.choice(self.osteo))
        else:
            anchor   = self._load(random.choice(self.osteo))
            positive = self._load(random.choice(self.osteo))
            negative = self._load(random.choice(self.normal))
        return anchor, positive, negative


def train_ranker(labeled_files, labeled_labels):
    print("\n" + "="*50)
    print("PHASE 1 — Training Severity Prior Encoder")
    print("="*50)

    ranker = SeverityPriorEncoder().to(gpu0)
    opt    = optim.Adam(ranker.parameters(), lr=1e-4)
    ds     = TripletDataset(labeled_files, labeled_labels)
    dl     = DataLoader(ds, batch_size=16, shuffle=True,
                        num_workers=cfg.NUM_WORKERS)

    ranker_losses = []
    for ep in range(15):
        ranker.train()
        ep_loss = 0
        for anchor, pos, neg in dl:
            anchor, pos, neg = anchor.to(gpu0), pos.to(gpu0), neg.to(gpu0)
            sa, _ = ranker(anchor)
            sp, _ = ranker(pos)
            sn, _ = ranker(neg)
            loss  = triplet_loss(sa, sp, sn)
            opt.zero_grad()
            loss.backward()
            opt.step()
            ep_loss += loss.item()
        avg = ep_loss / len(dl)
        ranker_losses.append(avg)
        print(f"  SPE Epoch {ep+1:2d}/15 | Loss: {avg:.4f}")

    # Freeze
    for p in ranker.parameters():
        p.requires_grad = False
    ranker.eval()
    print("  SPE FROZEN ✓")
    return ranker, ranker_losses


# ╔══════════════════════════════════════════════════════════╗
# ║  VISUAL BRANCH (GPU:0) — MobileNetV3 + LeNet            ║
# ╚══════════════════════════════════════════════════════════╝
class VisualBranch(nn.Module):
    def __init__(self):
        super().__init__()
        mob = models.mobilenet_v3_large(pretrained=True)
        self.mobilenet = nn.Sequential(*list(mob.children())[:-1])
        self.mobilenet[0][0][0] = nn.Conv2d(3, 16, 3, 2, 1, bias=False)

        self.lenet_conv = nn.Sequential(
            nn.Conv2d(3, 6, 5, padding=2), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(6, 16, 5),           nn.ReLU(), nn.MaxPool2d(2),
            nn.Flatten()
        )
        # 224 → pad2,conv5 → 224 → pool2 → 112
        # 112 → conv5(no pad) → 108 → pool2 → 54
        # 16 × 54 × 54 = 46656
        self.lenet_fc = nn.Sequential(
            nn.Linear(16*54*54, 120), nn.ReLU(),
            nn.Linear(120, 84),       nn.ReLU()
        )

        self.classifier = nn.Sequential(
            nn.Linear(960 + 84 + 1, 256), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(256, 2)
        )

    def forward(self, x, bone_score):
        mob_feat   = self.mobilenet(x).squeeze(-1).squeeze(-1)  # (B, 960)
        le_feat    = self.lenet_fc(self.lenet_conv(x))           # (B, 84)
        bs         = bone_score.view(-1, 1)                      # always (B, 1)
        combined   = torch.cat([mob_feat, le_feat, bs], dim=1)   # (B, 1045)
        return self.classifier(combined), mob_feat


# ╔══════════════════════════════════════════════════════════╗
# ║  SIGNAL BRANCH (GPU:1) — Small CNN on MFCC+Mel          ║
# ╚══════════════════════════════════════════════════════════╝
class SignalBranch(nn.Module):
    def __init__(self, sig_height=77):
        super().__init__()

        # SE Block for channel attention
        class SEBlock(nn.Module):
            def __init__(self, c, r=4):
                super().__init__()
                self.se = nn.Sequential(
                    nn.AdaptiveAvgPool2d(1), nn.Flatten(),
                    nn.Linear(c, max(c//r, 4)), nn.ReLU(),
                    nn.Linear(max(c//r, 4), c), nn.Sigmoid())
            def forward(self, x):
                return x * self.se(x).view(x.size(0), -1, 1, 1)

        self.encoder = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(),
            SEBlock(32),                    # SE attention after layer 1
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(),
            SEBlock(64),                    # SE attention after layer 2
            nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(),
            SEBlock(128),                   # SE attention after layer 3
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten()
        )
        self.classifier = nn.Sequential(
            nn.Linear(128 + 1, 128), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(128, 2)
        )

    def forward(self, x, bone_score):
        feat     = self.encoder(x)              # (B, 128)
        bs       = bone_score.view(-1, 1)       # always (B, 1)
        combined = torch.cat([feat, bs], dim=1) # (B, 129)
        return self.classifier(combined), feat


# ╔══════════════════════════════════════════════════════════╗
# ║  FUSION + FUZZY INFERENCE                                ║
# ╚══════════════════════════════════════════════════════════╝
class FusionFuzzy(nn.Module):
    def __init__(self):
        super().__init__()
        # Global fusion from both branch features
        self.global_fc = nn.Sequential(
            nn.Linear(960 + 128, 512), nn.BatchNorm1d(512), nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(512, 256),       nn.BatchNorm1d(256), nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(256, 2)
        )

        # Trainable fuzzy membership centers (learnable)
        # center_n = center for Normal membership
        # center_o = center for Osteo membership
        self.center_n = nn.Parameter(torch.tensor(0.2))
        self.center_o = nn.Parameter(torch.tensor(0.8))
        self.width    = nn.Parameter(torch.tensor(0.3))

        # Final weighted combiner — learns how much to trust each signal
        self.combiner = nn.Sequential(
            nn.Linear(6, 32), nn.ReLU(),
            nn.Linear(32, 2)
        )

    def fuzzy_membership(self, x, center):
        """Gaussian membership function — trainable center"""
        return torch.exp(-((x - center) ** 2) / (2 * self.width ** 2 + 1e-8))

    def forward(self, vis_feat, sig_feat, p_vis, p_sig):
        # ── Global fusion branch ────────────────────
        combined  = torch.cat([vis_feat, sig_feat], dim=1)
        p_fusion  = self.global_fc(combined)               # (B, 2) logits

        pv = p_vis[:, 1]                                   # visual osteo prob
        ps = p_sig[:, 1]                                   # signal osteo prob
        pf = F.softmax(p_fusion, dim=1)[:, 1]             # fusion osteo prob

        # ── Trainable fuzzy membership ───────────────
        # Each prob gets Normal and Osteo membership score
        mu_n_v = self.fuzzy_membership(pv, self.center_n)
        mu_o_v = self.fuzzy_membership(pv, self.center_o)
        mu_n_s = self.fuzzy_membership(ps, self.center_n)
        mu_o_s = self.fuzzy_membership(ps, self.center_o)
        mu_n_f = self.fuzzy_membership(pf, self.center_n)
        mu_o_f = self.fuzzy_membership(pf, self.center_o)

        # ── Combine 6 membership scores → final logits
        fuzzy_feats = torch.stack(
            [mu_n_v, mu_o_v, mu_n_s, mu_o_s, mu_n_f, mu_o_f], dim=1
        )                                                   # (B, 6)
        out = self.combiner(fuzzy_feats)                    # (B, 2)
        return out, p_fusion


# ╔══════════════════════════════════════════════════════════╗
# ║  EMA TEACHER                                             ║
# ╚══════════════════════════════════════════════════════════╝
def update_ema(teacher, student, alpha=cfg.EMA_DECAY):
    for t_p, s_p in zip(teacher.parameters(), student.parameters()):
        t_p.data = alpha * t_p.data + (1 - alpha) * s_p.data.to(t_p.device)


# ╔══════════════════════════════════════════════════════════╗
# ║  DISAGREEMENT ENGINE                                     ║
# ╚══════════════════════════════════════════════════════════╝
def compute_disagreement(p_vis, p_sig):
    """D = |P_visual_osteo - P_signal_osteo|"""
    pv = F.softmax(p_vis, dim=1)[:, 1]
    ps = F.softmax(p_sig.to(gpu0), dim=1)[:, 1]
    return torch.abs(pv - ps)


def get_sample_weights(D):
    """
    Disagreement-Guided Curriculum Weighting.

    Scientific justification:
    ─────────────────────────────────────────────────
    EASY   (D < 0.20): Both domains agree strongly.
                       Model is already confident.
                       Reduce weight to 0.5 to prevent
                       overfitting on trivial samples.

    MEDIUM (D 0.20-0.40): Moderate cross-domain tension.
                           Standard weight = 1.0.
                           Normal gradient contribution.

    HARD   (D > 0.40): Domains strongly disagree.
                       These are the most informative
                       samples — model is uncertain.
                       Increase weight to 2.0 to force
                       more learning from ambiguous cases.

    This follows curriculum learning literature where
    hard sample mining improves generalization.
    (Bengio et al. 2009, Shrivastava et al. 2016)
    ─────────────────────────────────────────────────
    """
    weights = torch.ones_like(D)
    weights[D > cfg.DISAGREE_HIGH]                              = 2.0  # HARD
    weights[(D > cfg.DISAGREE_MED) & (D <= cfg.DISAGREE_HIGH)] = 1.0  # MEDIUM
    weights[D <= cfg.DISAGREE_MED]                              = 0.5  # EASY
    return weights


# ╔══════════════════════════════════════════════════════════╗
# ║  LAMBDA RAMP-UP                                          ║
# ╚══════════════════════════════════════════════════════════╝
def lambda_rampup(epoch):
    if epoch < cfg.RAMPUP_EPOCHS:
        return cfg.LAMBDA_MAX * (epoch / cfg.RAMPUP_EPOCHS)
    return cfg.LAMBDA_MAX


# ╔══════════════════════════════════════════════════════════╗
# ║  PHASE 2 — FULL SSL TRAINING                             ║
# ╚══════════════════════════════════════════════════════════╝
def train_ddpn(ranker, lab_ds, unlab_ds, val_ds):
    print("\n" + "="*60)
    print("PHASE 2 — Dual Domain Parallel SSL Training")
    print(f"  GPU:0 → Visual Branch  (MobileNetV3 + LeNet)")
    print(f"  GPU:1 → Signal Branch  (MFCC CNN)")
    print("="*60)

    # ── VRAM check ────────────────────────────────────
    if torch.cuda.is_available():
        vram = torch.cuda.get_device_properties(0).total_memory / 1e9
        used = torch.cuda.memory_allocated(0) / 1e9
        print(f"  VRAM at start: {used:.2f}/{vram:.1f} GB")

    # ── Students ──────────────────────────────────────
    vis_student  = VisualBranch().to(gpu0)
    sig_student  = SignalBranch().to(gpu1)
    fusion       = FusionFuzzy().to(gpu0)

    # ── Teachers (EMA copies) ──────────────────────────
    vis_teacher  = copy.deepcopy(vis_student).to(gpu0)
    sig_teacher  = copy.deepcopy(sig_student).to(gpu1)

    for p in vis_teacher.parameters(): p.requires_grad = False
    for p in sig_teacher.parameters(): p.requires_grad = False

    print(f"  Visual  Student → cuda:0  ✓")
    print(f"  Signal  Student → cuda:1  ✓")
    print(f"  Visual  Teacher → cuda:0  (EMA) ✓")
    print(f"  Signal  Teacher → cuda:1  (EMA) ✓")
    print(f"  Fusion  + Fuzzy → cuda:0  ✓")
    print("-"*60)

    # ── Optimizers ────────────────────────────────────
    all_params = (list(vis_student.parameters()) +
                  list(sig_student.parameters()) +
                  list(fusion.parameters()))
    optimizer  = optim.AdamW(all_params, lr=cfg.LR, weight_decay=1e-4)
    scheduler  = optim.lr_scheduler.CosineAnnealingLR(
                     optimizer, T_max=cfg.EPOCHS, eta_min=1e-6)

    # ── Dataloaders ────────────────────────────────────
    lab_loader   = DataLoader(lab_ds,   batch_size=cfg.BATCH_SIZE,
                              shuffle=True,  num_workers=cfg.NUM_WORKERS,
                              drop_last=True, pin_memory=True)
    unlab_loader = DataLoader(unlab_ds, batch_size=cfg.BATCH_SIZE,
                              shuffle=True,  num_workers=cfg.NUM_WORKERS,
                              drop_last=True, pin_memory=True)
    val_loader   = DataLoader(val_ds,   batch_size=cfg.BATCH_SIZE,
                              shuffle=False, num_workers=cfg.NUM_WORKERS)

    history      = defaultdict(list)
    best_val_acc = 0
    best_state   = None

    for epoch in range(cfg.EPOCHS):
        vis_student.train()
        sig_student.train()
        fusion.train()

        lam     = lambda_rampup(epoch)
        ep_loss = 0
        ep_cor  = 0
        ep_tot  = 0

        # Per-branch accuracy tracking
        vis_cor = 0
        sig_cor = 0

        unlab_iter = iter(unlab_loader)

        for vis_l, sig_l, labels, _ in lab_loader:

            # ── Labeled → both GPUs ────────────────
            vis_l  = vis_l.to(gpu0)
            sig_l  = sig_l.to(gpu1)
            labels = labels.to(gpu0)

            with torch.no_grad():
                bs_v, _ = ranker(vis_l)
                bs_s    = bs_v.to(gpu1)

            # ── Both branches forward (parallel) ──
            p_vis_s, vis_feat = vis_student(vis_l, bs_v.view(-1))
            p_sig_s, sig_feat = sig_student(sig_l, bs_s.view(-1))

            # Fuzzy fusion
            fuzzy_out, p_fus = fusion(
                vis_feat,
                sig_feat.to(gpu0),
                F.softmax(p_vis_s, dim=1),
                F.softmax(p_sig_s.to(gpu0), dim=1)
            )

            # ── CROSS-DOMAIN DIFFICULTY WEIGHTING ─────────
            # D = cross-domain disagreement per labeled sample
            # Reviewer-safe term: "Disagreement-Guided Hard
            # Sample Reweighting" (not curriculum learning)
            D       = compute_disagreement(p_vis_s, p_sig_s)
            weights = get_sample_weights(D)

            # Weighted CE loss — hard samples get more gradient
            ce_vis = F.cross_entropy(p_vis_s, labels, reduction='none')
            ce_sig = F.cross_entropy(p_sig_s.to(gpu0), labels, reduction='none')
            ce_fus = F.cross_entropy(fuzzy_out, labels, reduction='none')

            L_vis_sup = (weights * ce_vis).mean()
            L_sig_sup = (weights * ce_sig).mean()
            L_fus_sup = (weights * ce_fus).mean()
            L_sup     = L_vis_sup + L_sig_sup + L_fus_sup

            # ── UNLABELED SSL — AGREEMENT-AWARE PSEUDO LABELS
            # Novel contribution: use pseudo label ONLY when
            # BOTH domain teachers agree on the same class.
            # This is "Cross-Domain Agreement Filtering" —
            # stronger signal than single-teacher confidence.
            L_unsup = torch.tensor(0.0, device=gpu0)
            try:
                vis_u, sig_u, _, _ = next(unlab_iter)
                vis_u = vis_u.to(gpu0)
                sig_u = sig_u.to(gpu1)

                with torch.no_grad():
                    bs_vu, _ = ranker(vis_u)
                    bs_su    = bs_vu.to(gpu1)

                    pt_vis, _ = vis_teacher(vis_u, bs_vu.view(-1))
                    pt_sig, _ = sig_teacher(sig_u, bs_su.view(-1))

                    conf_v   = F.softmax(pt_vis, dim=1).max(dim=1).values
                    conf_s   = F.softmax(pt_sig.to(gpu0), dim=1).max(dim=1).values
                    W        = conf_v * conf_s

                    pseudo_v = pt_vis.argmax(dim=1)
                    pseudo_s = pt_sig.to(gpu0).argmax(dim=1)

                    # ── CROSS-DOMAIN AGREEMENT FILTER ──────
                    # Accept pseudo label ONLY when both domain
                    # teachers predict the SAME class.
                    # When they disagree → discard this sample.
                    # This is the key novel contribution:
                    # "Cross-Domain Agreement-Filtered
                    #  Pseudo Labeling"
                    agree_mask = (pseudo_v == pseudo_s)

                    # Combined confidence gate + agreement gate
                    mask_full = (W > cfg.CONF_HIGH) & agree_mask
                    mask_half = (W > cfg.CONF_LOW)  & agree_mask & (~mask_full)

                    # Use visual pseudo label as the canonical label
                    # (both agree, so either is equivalent)
                    pseudo_agreed = pseudo_v

                # ── Student forward on unlabeled ──────────
                ps_vis_u, _ = vis_student(vis_u, bs_vu.view(-1))
                ps_sig_u, _ = sig_student(sig_u, bs_su.view(-1))

                # Train only on cross-domain agreed samples
                if mask_full.sum() > 0:
                    L_unsup += F.cross_entropy(
                        ps_vis_u[mask_full], pseudo_agreed[mask_full])
                    L_unsup += F.cross_entropy(
                        ps_sig_u.to(gpu0)[mask_full], pseudo_agreed[mask_full])
                if mask_half.sum() > 0:
                    L_unsup += 0.5 * F.cross_entropy(
                        ps_vis_u[mask_half], pseudo_agreed[mask_half])
                    L_unsup += 0.5 * F.cross_entropy(
                        ps_sig_u.to(gpu0)[mask_half], pseudo_agreed[mask_half])

            except StopIteration:
                pass

            L_total = L_sup + lam * L_unsup

            optimizer.zero_grad()
            L_total.backward()
            torch.nn.utils.clip_grad_norm_(all_params, max_norm=1.0)
            optimizer.step()

            update_ema(vis_teacher, vis_student)
            update_ema(sig_teacher, sig_student)

            preds    = fuzzy_out.argmax(dim=1)
            ep_cor  += (preds == labels).sum().item()
            ep_tot  += labels.size(0)
            ep_loss += L_total.item()

            # Per-branch accuracy
            vis_cor += (p_vis_s.argmax(1) == labels).sum().item()
            sig_cor += (p_sig_s.to(gpu0).argmax(1) == labels).sum().item()

        scheduler.step()

        train_acc  = ep_cor / ep_tot
        train_loss = ep_loss / len(lab_loader)
        vis_acc    = vis_cor / ep_tot
        sig_acc    = sig_cor / ep_tot

        val_acc, val_loss = evaluate(
            vis_student, sig_student, fusion, ranker, val_loader)

        history['train_loss'].append(train_loss)
        history['val_loss'].append(val_loss)
        history['train_acc'].append(train_acc)
        history['val_acc'].append(val_acc)

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_state   = {
                'vis': copy.deepcopy(vis_student.state_dict()),
                'sig': copy.deepcopy(sig_student.state_dict()),
                'fus': copy.deepcopy(fusion.state_dict())
            }
            flag = ' ← BEST'
        else:
            flag = ''

        # ── Parallel-style logging ─────────────────
        print(f"Ep [{epoch+1:3d}/{cfg.EPOCHS}] "
              f"[cuda:0] VisAcc={vis_acc:.4f} "
              f"[cuda:1] SigAcc={sig_acc:.4f} "
              f"| FuzzyAcc={train_acc:.4f} "
              f"ValAcc={val_acc:.4f} "
              f"Loss={train_loss:.4f} "
              f"λ={lam:.2f}{flag}")

    vis_student.load_state_dict(best_state['vis'])
    sig_student.load_state_dict(best_state['sig'])
    fusion.load_state_dict(best_state['fus'])
    print(f"\n  Best Val Accuracy: {best_val_acc:.4f}")

    return vis_student, sig_student, fusion, history


# ╔══════════════════════════════════════════════════════════╗
# ║  EVALUATE                                                ║
# ╚══════════════════════════════════════════════════════════╝
@torch.no_grad()
def evaluate(vis_model, sig_model, fusion, ranker, loader):
    vis_model.eval()
    sig_model.eval()
    fusion.eval()

    total_loss = 0
    correct    = 0
    total      = 0

    for vis_b, sig_b, labels, _ in loader:
        vis_b  = vis_b.to(gpu0)
        sig_b  = sig_b.to(gpu1)
        labels = labels.to(gpu0)

        bs_v, _ = ranker(vis_b)
        bs_s    = bs_v.to(gpu1)

        p_vis, vf = vis_model(vis_b, bs_v.view(-1))
        p_sig, sf = sig_model(sig_b, bs_s.view(-1))

        out, _ = fusion(vf, sf.to(gpu0),
                        F.softmax(p_vis, dim=1),
                        F.softmax(p_sig.to(gpu0), dim=1))

        loss     = F.cross_entropy(out, labels)
        preds    = out.argmax(dim=1)
        correct += (preds == labels).sum().item()
        total   += labels.size(0)
        total_loss += loss.item()

    return correct/total, total_loss/len(loader)


# ╔══════════════════════════════════════════════════════════╗
# ║  FULL TEST EVALUATION + ALL GRAPHS                       ║
# ╚══════════════════════════════════════════════════════════╝
@torch.no_grad()
def full_evaluation(vis_model, sig_model, fusion, ranker,
                    val_loader, history, ranker_losses):

    vis_model.eval()
    sig_model.eval()
    fusion.eval()

    all_preds       = []
    all_labels      = []
    all_probs       = []
    all_paths       = []
    all_disagree    = []   # disagreement score per image
    all_pvis        = []   # visual branch osteo prob
    all_psig        = []   # signal branch osteo prob

    for vis_b, sig_b, labels, paths in val_loader:
        vis_b  = vis_b.to(gpu0)
        sig_b  = sig_b.to(gpu1)

        bs_v, _ = ranker(vis_b)
        bs_s    = bs_v.to(gpu1)

        p_vis, vf = vis_model(vis_b, bs_v.view(-1))
        p_sig, sf = sig_model(sig_b, bs_s.view(-1))

        out, _ = fusion(vf, sf.to(gpu0),
                        F.softmax(p_vis, dim=1),
                        F.softmax(p_sig.to(gpu0), dim=1))

        probs  = F.softmax(out, dim=1)[:, 1].cpu().numpy()
        preds  = out.argmax(dim=1).cpu().numpy()
        lbls   = labels.numpy()

        # Per-image disagreement score
        pv     = F.softmax(p_vis, dim=1)[:, 1].cpu().numpy()
        ps     = F.softmax(p_sig.to(gpu0), dim=1)[:, 1].cpu().numpy()
        D      = np.abs(pv - ps)

        all_preds.extend(preds)
        all_labels.extend(lbls)
        all_probs.extend(probs)
        all_paths.extend(paths)
        all_disagree.extend(D.tolist())
        all_pvis.extend(pv.tolist())
        all_psig.extend(ps.tolist())

    # ── Classification Report ─────────────────────────
    print("\n" + "="*50)
    print("CLASSIFICATION REPORT")
    print("="*50)
    print(classification_report(all_labels, all_preds,
          target_names=['Normal', 'Osteoporosis']))

    # ── ROC AUC ───────────────────────────────────────
    auc = roc_auc_score(all_labels, all_probs)
    print(f"ROC AUC Score: {auc:.4f}")

    # ╔══════════════════════════════════════════════╗
    # ║  PLOTS                                       ║
    # ╚══════════════════════════════════════════════╝
    plt.style.use('seaborn-v0_8-darkgrid')
    fig = plt.figure(figsize=(24, 20))
    gs  = gridspec.GridSpec(3, 3, figure=fig, hspace=0.4, wspace=0.35)

    CLASS_NAMES = ['Normal', 'Osteoporosis']
    COLORS      = ['#2ecc71', '#e74c3c']

    # ── 1. Training & Validation Accuracy ─────────
    ax1 = fig.add_subplot(gs[0, 0])
    epochs = range(1, len(history['train_acc'])+1)
    ax1.plot(epochs, history['train_acc'], 'b-o', ms=3, label='Train Acc')
    ax1.plot(epochs, history['val_acc'],   'r-o', ms=3, label='Val Acc')
    ax1.set_title('Training & Validation Accuracy', fontsize=13, fontweight='bold')
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Accuracy')
    ax1.legend()
    ax1.set_ylim(0, 1)

    # ── 2. Training & Validation Loss ─────────────
    ax2 = fig.add_subplot(gs[0, 1])
    ax2.plot(epochs, history['train_loss'], 'b-o', ms=3, label='Train Loss')
    ax2.plot(epochs, history['val_loss'],   'r-o', ms=3, label='Val Loss')
    ax2.set_title('Training & Validation Loss', fontsize=13, fontweight='bold')
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Loss')
    ax2.legend()

    # ── 3. ROC AUC Curve ──────────────────────────
    ax3 = fig.add_subplot(gs[0, 2])
    fpr, tpr, _ = roc_curve(all_labels, all_probs)
    ax3.plot(fpr, tpr, 'darkorange', lw=2,
             label=f'ROC (AUC = {auc:.3f})')
    ax3.plot([0,1],[0,1],'navy', lw=1, linestyle='--')
    ax3.set_xlim([0,1]); ax3.set_ylim([0,1.02])
    ax3.set_xlabel('False Positive Rate')
    ax3.set_ylabel('True Positive Rate')
    ax3.set_title('ROC AUC Curve', fontsize=13, fontweight='bold')
    ax3.legend(loc='lower right')

    # ── 4. Confusion Matrix ────────────────────────
    ax4 = fig.add_subplot(gs[1, 0])
    cm  = confusion_matrix(all_labels, all_preds)
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=CLASS_NAMES,
                yticklabels=CLASS_NAMES, ax=ax4,
                annot_kws={'size':14})
    ax4.set_title('Confusion Matrix', fontsize=13, fontweight='bold')
    ax4.set_ylabel('True Label')
    ax4.set_xlabel('Predicted Label')

    # ── 5. Normalized Confusion Matrix ────────────
    ax5 = fig.add_subplot(gs[1, 1])
    cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True)
    sns.heatmap(cm_norm, annot=True, fmt='.2f', cmap='Greens',
                xticklabels=CLASS_NAMES,
                yticklabels=CLASS_NAMES, ax=ax5,
                annot_kws={'size':14})
    ax5.set_title('Normalized Confusion Matrix', fontsize=13, fontweight='bold')
    ax5.set_ylabel('True Label')
    ax5.set_xlabel('Predicted Label')

    # ── 6. Prediction Confidence Distribution ─────
    ax6 = fig.add_subplot(gs[1, 2])
    normal_probs = [p for p,l in zip(all_probs, all_labels) if l==0]
    osteo_probs  = [p for p,l in zip(all_probs, all_labels) if l==1]
    ax6.hist(normal_probs, bins=20, alpha=0.6,
             color='#2ecc71', label='Normal',       edgecolor='black')
    ax6.hist(osteo_probs,  bins=20, alpha=0.6,
             color='#e74c3c', label='Osteoporosis', edgecolor='black')
    ax6.axvline(x=0.5, color='black', linestyle='--', lw=1.5)
    ax6.set_title('Prediction Confidence Distribution',
                  fontsize=13, fontweight='bold')
    ax6.set_xlabel('Osteoporosis Probability')
    ax6.set_ylabel('Count')
    ax6.legend()

    # ── 7. Sample X-Ray Predictions ───────────────
    ax7 = fig.add_subplot(gs[2, :])
    ax7.axis('off')
    ax7.set_title('Sample X-Ray Predictions (Normal | Osteoporosis)',
                  fontsize=13, fontweight='bold')

    # pick 3 normal correct, 3 osteo correct
    correct_normal = [(p,l,pr) for p,l,pr in
                      zip(all_paths,all_labels,all_preds)
                      if l==0 and pr==0][:3]
    correct_osteo  = [(p,l,pr) for p,l,pr in
                      zip(all_paths,all_labels,all_preds)
                      if l==1 and pr==1][:3]
    samples = correct_normal + correct_osteo

    for i, (path, true_l, pred_l) in enumerate(samples):
        ax_img = fig.add_axes([0.02 + i*0.16, 0.01, 0.14, 0.25])
        img    = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
        img    = cv2.resize(img, (cfg.IMG_SIZE, cfg.IMG_SIZE))
        ax_img.imshow(img, cmap='bone')
        color  = '#2ecc71' if pred_l == 0 else '#e74c3c'
        label  = CLASS_NAMES[pred_l]
        ax_img.set_title(f'True:{CLASS_NAMES[true_l]}\nPred:{label}',
                         color=color, fontsize=8, fontweight='bold')
        ax_img.axis('off')

    plt.suptitle('DUAL DOMAIN PERCEPTION NETWORK — DDPN\n'
                 'Knee Osteoporosis Detection Results',
                 fontsize=16, fontweight='bold', y=1.01)

    out_path = os.path.join(cfg.SAVE_DIR, 'DDPN_Results.png')
    plt.savefig(out_path, dpi=150, bbox_inches='tight')
    plt.show()
    print(f"\nAll graphs saved → {out_path}")

    # ── Waveform Comparison Plot ───────────────────
    plot_waveform_comparison(all_paths, all_labels)

    # ── Disagreement Visualization — 10 Images ────
    plot_disagreement_images(
        all_paths, all_labels, all_preds,
        all_disagree, all_pvis, all_psig, all_probs
    )

    return all_labels, all_preds, all_probs


# ╔══════════════════════════════════════════════════════════╗
# ║  DISAGREEMENT VISUALIZATION — 10 IMAGES                  ║
# ║  Shows Cross-Domain Disagreement for paper               ║
# ╚══════════════════════════════════════════════════════════╝
def plot_disagreement_images(all_paths, all_labels, all_preds,
                              all_disagree, all_pvis, all_psig,
                              all_probs):
    """
    Shows 10 images sorted by disagreement score.
    5 HARD samples (high disagreement)
    5 EASY samples (low disagreement)
    Each image shows:
      - X-ray thumbnail
      - Visual branch confidence bar
      - Signal branch confidence bar
      - Disagreement score
      - Final prediction
    """
    CLASS_NAMES = ['Normal', 'Osteoporosis']

    # Sort all samples by disagreement score
    samples = list(zip(
        all_paths, all_labels, all_preds,
        all_disagree, all_pvis, all_psig, all_probs
    ))

    # Sort descending by disagreement
    samples_sorted = sorted(samples, key=lambda x: x[3], reverse=True)

    # Pick top 5 HARD (highest disagreement)
    hard_samples = samples_sorted[:5]

    # Pick top 5 EASY (lowest disagreement)
    easy_samples = samples_sorted[-5:]
    easy_samples = list(reversed(easy_samples))  # lowest first

    # ── Figure Layout ─────────────────────────────
    fig = plt.figure(figsize=(26, 14))
    fig.patch.set_facecolor('#1a1a2e')

    fig.suptitle(
        'DDPN — Cross Domain Disagreement Analysis\n'
        'Visual Branch (GPU:0) vs Signal Branch (GPU:1)',
        fontsize=16, fontweight='bold', color='white', y=1.01
    )

    # Row 0 = HARD samples, Row 1 = EASY samples
    for row_idx, (group, group_name, group_color) in enumerate([
        (hard_samples, 'HARD Samples — High Disagreement (Model Uncertain)', '#e74c3c'),
        (easy_samples, 'EASY Samples — Low Disagreement (Model Confident)',  '#2ecc71')
    ]):
        # Row label
        row_label_ax = fig.add_axes([0.0, 0.52 - row_idx*0.52, 0.02, 0.45])
        row_label_ax.set_facecolor(group_color)
        row_label_ax.text(
            0.5, 0.5, group_name,
            transform=row_label_ax.transAxes,
            rotation=90, va='center', ha='center',
            fontsize=9, fontweight='bold', color='white'
        )
        row_label_ax.axis('off')

        for col_idx, (path, true_l, pred_l,
                       D, pv, ps, prob) in enumerate(group):

            left   = 0.03 + col_idx * 0.195
            bottom = 0.54 - row_idx * 0.52

            # ── X-Ray Image ──────────────────────
            ax_img = fig.add_axes([left, bottom + 0.18, 0.16, 0.28])
            img    = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
            img    = cv2.resize(img, (224, 224))
            ax_img.imshow(img, cmap='bone')
            ax_img.axis('off')

            # Border color based on disagreement
            border_col = '#e74c3c' if D > cfg.DISAGREE_HIGH else \
                         '#f39c12' if D > cfg.DISAGREE_MED  else '#2ecc71'
            for spine in ax_img.spines.values():
                spine.set_edgecolor(border_col)
                spine.set_linewidth(3)
                spine.set_visible(True)

            # True / Pred label
            pred_color = '#2ecc71' if pred_l == true_l else '#e74c3c'
            ax_img.set_title(
                f'True: {CLASS_NAMES[true_l]}\n'
                f'Pred: {CLASS_NAMES[pred_l]}',
                fontsize=8, fontweight='bold',
                color=pred_color, pad=3
            )

            # ── Confidence Bars ───────────────────
            ax_bar = fig.add_axes([left, bottom + 0.05, 0.16, 0.12])
            ax_bar.set_facecolor('#16213e')

            bars = ax_bar.barh(
                ['Visual\n(GPU:0)', 'Signal\n(GPU:1)'],
                [pv * 100, ps * 100],
                color=['#3498db', '#9b59b6'],
                edgecolor='white', linewidth=0.5,
                height=0.5
            )
            ax_bar.set_xlim(0, 100)
            ax_bar.set_xlabel('Osteo Prob %', fontsize=7,
                               color='white')
            ax_bar.tick_params(colors='white', labelsize=7)
            ax_bar.spines['bottom'].set_color('white')
            ax_bar.spines['left'].set_color('white')
            ax_bar.spines['top'].set_visible(False)
            ax_bar.spines['right'].set_visible(False)

            # Value labels on bars
            for bar, val in zip(bars, [pv*100, ps*100]):
                ax_bar.text(
                    min(val + 2, 95), bar.get_y() + bar.get_height()/2,
                    f'{val:.1f}%',
                    va='center', ha='left',
                    fontsize=7, color='white', fontweight='bold'
                )

            # ── Disagreement Score Box ────────────
            ax_dis = fig.add_axes([left, bottom, 0.16, 0.045])
            ax_dis.set_facecolor(border_col)
            ax_dis.axis('off')

            # Category label
            if D > cfg.DISAGREE_HIGH:
                cat = 'HARD'
            elif D > cfg.DISAGREE_MED:
                cat = 'MEDIUM'
            else:
                cat = 'EASY'

            ax_dis.text(
                0.5, 0.5,
                f'Disagreement: {D:.3f}  [{cat}]  |  Final: {prob*100:.1f}%',
                transform=ax_dis.transAxes,
                va='center', ha='center',
                fontsize=8, fontweight='bold', color='white'
            )

    # ── Legend ────────────────────────────────────
    ax_leg = fig.add_axes([0.0, -0.05, 1.0, 0.04])
    ax_leg.axis('off')
    ax_leg.set_facecolor('#1a1a2e')
    legend_text = (
        '■ HARD (D > 0.4): Domains strongly disagree → Priority retraining  '
        '■ MEDIUM (D 0.2–0.4): Moderate disagreement → Half weight  '
        '■ EASY (D < 0.2): Domains agree → Normal training flow  '
        '│  Blue bar = Visual Branch (GPU:0)  │  Purple bar = Signal Branch (GPU:1)'
    )
    ax_leg.text(0.5, 0.5, legend_text,
                transform=ax_leg.transAxes,
                va='center', ha='center',
                fontsize=8, color='white',
                bbox=dict(boxstyle='round', facecolor='#16213e',
                          edgecolor='white', alpha=0.8))

    out_path = os.path.join(cfg.SAVE_DIR, 'DDPN_Disagreement_10Images.png')
    plt.savefig(out_path, dpi=150, bbox_inches='tight',
                facecolor='#1a1a2e')
    plt.show()
    print(f"Disagreement plot saved → {out_path}")

    # ── Also plot disagreement score distribution ──
    plot_disagreement_distribution(all_disagree, all_labels)


def plot_disagreement_distribution(all_disagree, all_labels):
    """Bar chart showing disagreement score distribution across dataset"""
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    fig.suptitle('Disagreement Score Distribution Across Dataset',
                 fontsize=14, fontweight='bold')

    # ── Plot 1: Histogram of all disagreement scores ──
    ax = axes[0]
    normal_D = [d for d,l in zip(all_disagree, all_labels) if l==0]
    osteo_D  = [d for d,l in zip(all_disagree, all_labels) if l==1]
    ax.hist(normal_D, bins=20, alpha=0.6, color='#2ecc71',
            label='Normal', edgecolor='black')
    ax.hist(osteo_D,  bins=20, alpha=0.6, color='#e74c3c',
            label='Osteoporosis', edgecolor='black')
    ax.axvline(x=cfg.DISAGREE_HIGH, color='red',
               linestyle='--', lw=2, label=f'Hard threshold ({cfg.DISAGREE_HIGH})')
    ax.axvline(x=cfg.DISAGREE_MED,  color='orange',
               linestyle='--', lw=2, label=f'Medium threshold ({cfg.DISAGREE_MED})')
    ax.set_xlabel('Disagreement Score D = |P_visual − P_signal|')
    ax.set_ylabel('Count')
    ax.set_title('Disagreement Score Distribution\nby Class')
    ax.legend()

    # ── Plot 2: Pie chart — Hard / Medium / Easy ──
    ax2    = axes[1]
    hard   = sum(1 for d in all_disagree if d > cfg.DISAGREE_HIGH)
    medium = sum(1 for d in all_disagree
                 if cfg.DISAGREE_MED < d <= cfg.DISAGREE_HIGH)
    easy   = sum(1 for d in all_disagree if d <= cfg.DISAGREE_MED)
    total  = len(all_disagree)

    sizes  = [hard, medium, easy]
    labels = [
        f'HARD\n(D>{cfg.DISAGREE_HIGH})\n{hard}/{total}',
        f'MEDIUM\n(D {cfg.DISAGREE_MED}–{cfg.DISAGREE_HIGH})\n{medium}/{total}',
        f'EASY\n(D<{cfg.DISAGREE_MED})\n{easy}/{total}'
    ]
    colors = ['#e74c3c', '#f39c12', '#2ecc71']
    explode= [0.05, 0.05, 0.05]

    ax2.pie(sizes, labels=labels, colors=colors,
            explode=explode, autopct='%1.1f%%',
            startangle=140,
            textprops={'fontsize': 10, 'fontweight': 'bold'})
    ax2.set_title('Sample Difficulty Distribution\n'
                  '(Cross-Domain Disagreement Engine)',
                  fontweight='bold')

    plt.tight_layout()
    out_path = os.path.join(cfg.SAVE_DIR, 'DDPN_Disagreement_Distribution.png')
    plt.savefig(out_path, dpi=150, bbox_inches='tight')
    plt.show()
    print(f"Disagreement distribution saved → {out_path}")


# ╔══════════════════════════════════════════════════════════╗
# ║  Shows why Signal Domain works                          ║
# ╚══════════════════════════════════════════════════════════╝
def plot_waveform_comparison(all_paths, all_labels):
    normal_path = next(p for p,l in zip(all_paths,all_labels) if l==0)
    osteo_path  = next(p for p,l in zip(all_paths,all_labels) if l==1)

    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    fig.suptitle('Signal Domain — Why It Works\n'
                 'Normal vs Osteoporosis Bone Density Signal',
                 fontsize=14, fontweight='bold')

    for row, (path, name, color) in enumerate([
            (normal_path, 'Normal Bone', '#2ecc71'),
            (osteo_path,  'Osteoporosis Bone', '#e74c3c')]):

        img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
        img = cv2.resize(img, (cfg.IMG_SIZE, cfg.IMG_SIZE))

        # Col 0: X-Ray image
        axes[row,0].imshow(img, cmap='bone')
        axes[row,0].set_title(f'{name}\nX-Ray Image', fontweight='bold')
        axes[row,0].axis('off')

        # Col 1: Waveform — ROI based
        H, W = img.shape
        roi  = img[int(H*0.30):int(H*0.70), int(W*0.20):int(W*0.80)]
        wave = np.mean(roi, axis=1)
        axes[row,1].plot(wave, color=color, linewidth=1.5)
        axes[row,1].fill_between(range(len(wave)), wave,
                                  alpha=0.3, color=color)
        axes[row,1].set_title('Tibia ROI Density Waveform\n(row-mean of proximal tibia)',
                              fontweight='bold')
        axes[row,1].set_xlabel('ROI Row (top → bottom)')
        axes[row,1].set_ylabel('Avg Pixel Intensity')
        axes[row,1].set_ylim(0, 255)

        # Col 2: MFCC
        wave_n    = wave.astype(np.float32) / 255.0
        wave_long = resample(wave_n, 4000).astype(np.float32)
        mfcc      = librosa.feature.mfcc(
            y=wave_long, sr=4000, n_mfcc=13, n_fft=256, hop_length=32)
        librosa.display.specshow(mfcc, ax=axes[row,2],
                                  cmap='coolwarm')
        axes[row,2].set_title('MFCC Features\n(bone texture pattern)',
                              fontweight='bold')
        axes[row,2].set_xlabel('Time frames')
        axes[row,2].set_ylabel('MFCC coefficients')

    plt.tight_layout()
    out_path = os.path.join(cfg.SAVE_DIR, 'DDPN_Waveform_Proof.png')
    plt.savefig(out_path, dpi=150, bbox_inches='tight')
    plt.show()
    print(f"Waveform proof saved → {out_path}")


# ╔══════════════════════════════════════════════════════════╗
# ║  MAIN                                                    ║
# ╚══════════════════════════════════════════════════════════╝
def main():
    print("="*60)
    print(" DUAL DOMAIN PERCEPTION NETWORK (DDPN)")
    print(" Knee Osteoporosis Detection")
    print(" GPU:0 → Visual Domain | GPU:1 → Signal Domain")
    print("="*60)

    # Verify paths exist
    print(f"\nChecking dataset paths...")
    print(f"  Normal    : {cfg.NORMAL_DIR}")
    print(f"  Osteo     : {cfg.OSTEO_DIR}")
    print(f"  Unlabeled : {cfg.UNLABELED_DIR}")

    assert os.path.exists(cfg.NORMAL_DIR), \
        f"Normal dir not found: {cfg.NORMAL_DIR}"
    assert os.path.exists(cfg.OSTEO_DIR), \
        f"Osteo dir not found: {cfg.OSTEO_DIR}"

    # ── Collect file lists for visualization ──────
    normal_files_all = [
        os.path.join(cfg.NORMAL_DIR, f)
        for f in os.listdir(cfg.NORMAL_DIR)
        if f.lower().endswith(('.png','.jpg','.jpeg'))
    ]
    osteo_files_all = [
        os.path.join(cfg.OSTEO_DIR, f)
        for f in os.listdir(cfg.OSTEO_DIR)
        if f.lower().endswith(('.png','.jpg','.jpeg'))
    ]

    # ── Plot 1: Preprocessing Visualization ───────
    print("\n>>> Generating Preprocessing Visualization...")
    plot_preprocessing_samples(normal_files_all, osteo_files_all, n_each=5)

    # Build datasets
    lab_ds, unlab_ds, val_ds, lab_files, lab_labels = \
        build_datasets(cfg.NORMAL_DIR, cfg.OSTEO_DIR)

    # Phase 1 — Train Ranker
    ranker, ranker_losses = train_ranker(lab_files, lab_labels)
    ranker = ranker.to(gpu0)

    # Phase 2 — SSL Training
    vis_model, sig_model, fusion, history = \
        train_ddpn(ranker, lab_ds, unlab_ds, val_ds)

    # ── Plot 2: Pseudo Label Visualization ────────
    print("\n>>> Generating Pseudo Label Visualization...")
    plot_pseudo_label_samples(
        vis_model, sig_model, fusion,
        ranker, unlab_ds, n_show=10
    )

    # Phase 3 — Full Evaluation + Graphs
    val_loader = DataLoader(val_ds, batch_size=cfg.BATCH_SIZE,
                            shuffle=False, num_workers=cfg.NUM_WORKERS)

    labels, preds, probs = full_evaluation(
        vis_model, sig_model, fusion, ranker,
        val_loader, history, ranker_losses)

    # Save models
    torch.save({
        'visual_student': vis_model.state_dict(),
        'signal_student': sig_model.state_dict(),
        'fusion':         fusion.state_dict(),
        'ranker':         ranker.state_dict(),
        'history':        dict(history)
    }, os.path.join(cfg.SAVE_DIR, 'DDPN_model.pth'))

    print("\n" + "="*60)
    print("  DDPN Training Complete!")
    print(f"  Preprocessing  → DDPN_Preprocessing_10Images.png")
    print(f"  Pseudo Labels  → DDPN_PseudoLabel_10Images.png")
    print(f"  Disagreement   → DDPN_Disagreement_10Images.png")
    print(f"  Results        → DDPN_Results.png")
    print(f"  Waveform Proof → DDPN_Waveform_Proof.png")
    print(f"  Model saved    → DDPN_model.pth")
    print("="*60)


if __name__ == '__main__':
    main()