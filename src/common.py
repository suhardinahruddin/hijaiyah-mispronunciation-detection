"""common.py - utilitas bersama untuk pipeline pelafalan hijaiyah.

File ini ditulis ulang (identik) oleh setiap notebook ke  <PROJECT_DIR>/src/common.py
sehingga setiap notebook dapat dijalankan sendiri-sendiri setelah runtime berhenti.
"""
COMMON_VERSION = "1.1"

import os, sys, json, random, hashlib, re, time
from pathlib import Path
import numpy as np
import pandas as pd

# ----------------------------------------------------------------------------
# Konstanta label
# ----------------------------------------------------------------------------
SIFAT_COLS = ["jahr_hams", "syiddah_tawassuth_rakhawah", "istila_istifal",
              "ithbaq_infitah", "idzlaq_ishmat"]
# urutan kelas tiap head sifat (indeks = label numerik)
SIFAT_CLASSES = {
    "jahr_hams": ["jahr", "hams"],
    "syiddah_tawassuth_rakhawah": ["syiddah", "tawassuth", "rakhawah"],
    "istila_istifal": ["istifal", "istila"],
    "ithbaq_infitah": ["infitah", "ithbaq"],
    "idzlaq_ishmat": ["ishmat", "idzlaq"],
}
HEADS = ["letter"] + SIFAT_COLS
ERROR_TYPES = ["none", "substitusi_huruf", "distorsi_sifat"]   # untuk evaluasi turunan
KEY_FIELDS = ["realized_letter", "error_type", "is_correct"] + SIFAT_COLS

SPLIT_RATIOS = {"70_15_15": (0.70, 0.15, 0.15), "80_10_10": (0.80, 0.10, 0.10)}

# ----------------------------------------------------------------------------
# Konfigurasi
# ----------------------------------------------------------------------------
DEFAULT_CONFIG = {
    # umum
    "SEED": 42,
    # berkas input (relatif terhadap PROJECT_DIR; boleh path absolut)
    "LABEL_CSV": "data/label_hijaiyah.csv",
    "KAMUS_CSV": "data/kamus_sifat_target.csv",
    "AUDIO_ROOT": "audio",
    # konsolidasi label
    "LABEL_POLICY": "agree_only",            # agree_only | annotator | final_file
    "LABEL_ANNOTATOR": "ANN1",               # dipakai bila LABEL_POLICY = annotator
    "FINAL_LABEL_CSV": "data/label_final_adjudikasi.csv",   # dipakai bila final_file
    "EXCLUDE_NOISE": True,                   # buang audio noise_tidak_layak / tidak_dikenali
    "MIN_CONFIDENCE": 1,                     # 1 = tidak ada penyaringan
    # preprocessing audio
    "SR": 16000,
    "TRIM_TOP_DB": 30,
    "TRIM_PAD_MS": 100,
    "PEAK_NORM": 0.95,
    "TARGET_DURATION_S": None,               # None = otomatis dari persentil durasi
    "DURATION_PERCENTILE": 99,
    "MIN_DURATION_S": 1.0,
    "MAX_DURATION_S": 3.0,
    "PAD_MODE": "center",                    # center | right
    "SHARD_SIZE": 500,
    "IO_THREADS": 2,
    # split
    "SPLIT_RATIO": "70_15_15",               # 70_15_15 | 80_10_10
    "SPLIT_SEARCH_SEEDS": 200,
    "FORCE_RESPLIT": False,
    # augmentasi (hanya train, sesudah split)
    "AUG_ENABLED": True,
    "AUG_FACTOR": 4,
    "AUG_NOISE_PROB": 0.8,
    "AUG_NOISE_SNR_DB": [15, 35],
    "AUG_GAIN_DB": [-6, 6],
    "AUG_SHIFT_MS": 100,
    "AUG_REVERB_PROB": 0.3,
    "AUG_REVERB_RT60_S": [0.1, 0.4],
    # mel spectrogram
    "N_FFT": 512,
    "WIN_LENGTH": 400,
    "HOP_LENGTH": 160,
    "N_MELS": 128,
    "FMIN": 20,
    "FMAX": 8000,
    "TOP_DB": 80,
    "FEAT_CHUNK": 1000,
    # arsitektur
    "MODELS": ["cnn", "crnn", "crnn_attn"],
    "CNN_CHANNELS": [32, 64, 128, 256],
    "CONVS_PER_BLOCK": 2,
    "LSTM_HIDDEN": 128,
    "LSTM_LAYERS": 1,
    "NECK_DIM": 256,
    "DROPOUT": 0.3,
    # training multi-task
    "TRAIN_SEEDS": [42],
    "EPOCHS": 40,
    "BATCH_SIZE": 64,
    "LR": 1e-3,
    "WEIGHT_DECAY": 1e-4,
    "WARMUP_EPOCHS": 2,
    "PATIENCE": 8,
    "LABEL_SMOOTHING": 0.05,
    "GRAD_CLIP": 1.0,
    "AMP": True,
    "LOSS_WEIGHTING": "fixed",               # fixed | uncertainty
    "LOSS_WEIGHTS": {"letter": 1.0, "jahr_hams": 0.5, "syiddah_tawassuth_rakhawah": 0.5,
                     "istila_istifal": 0.5, "ithbaq_infitah": 0.5, "idzlaq_ishmat": 0.5},
    "SIFAT_CLASS_WEIGHT": "sqrt_inv",        # sqrt_inv | none
    "SPECAUGMENT_ONLINE": False,
    "SPEC_FREQ_MASK": 16,
    "SPEC_TIME_MASK": 20,
    "FORCE_RETRAIN": False,
    # evaluasi
    "BOOTSTRAP_N": 1000,
    "FORCE_REEVAL": False,
    # --- tambahan versi 1.1 ---
    "LABEL_MODE": "heard",                   # heard = head huruf dilatih pada huruf terdengar; target = huruf yang diminta
    "ARCHIVE_ON_CHANGE": True,               # checkpoint lama diarsipkan (bukan error) bila konfigurasi training berubah
    "HP_GRID": [{"lr": 1e-3, "wd": 1e-4, "dropout": 0.3}, {"lr": 3e-4, "wd": 1e-4, "dropout": 0.3},
                {"lr": 3e-4, "wd": 1e-2, "dropout": 0.1}, {"lr": 3e-4, "wd": 1e-3, "dropout": 0.5},
                {"lr": 1e-3, "wd": 1e-2, "dropout": 0.3}, {"lr": 2e-3, "wd": 1e-2, "dropout": 0.3}],
    "HP_SEEDS": [100, 101],                  # seed khusus pencarian hp (terpisah dari seed final)
    "HP_EPOCHS": 25,
    "LEAK_COS": 0.90,                        # ambang kemiripan sidik jari mel untuk kandidat near-duplikat
    "LEAK_CORR": 0.95,                       # ambang korelasi gelombang untuk konfirmasi near-duplikat
    "USE_LEAK_GROUPS": True,
    "DEDUP_OTOMATIS": True,
    "VERIF_MODELS": ["crnn_attn"],
    "VERIF_VARIANTS": ["cond", "nocond"],
    "VERIF_SEEDS": [42, 43, 44],
    "VERIF_EMB_DIM": 32,
    "VERIF_AUX_LETTER_W": 0.5,
    "VERIF_EPOCHS": 40,
    "VERIF_PATIENCE": 8,
    "ULANGI_MIN_COVERAGE": 0.8,
    "BLIND_N": 150,
    "BLIND_SEED": 7,
    "SSL_MODEL": "microsoft/wavlm-base-plus",
    "SSL_LAYER": 6,
}


def load_config(project_dir):
    """Muat config.json; buat bila belum ada; tambahkan kunci baru dari DEFAULT_CONFIG."""
    project_dir = Path(project_dir)
    project_dir.mkdir(parents=True, exist_ok=True)
    f = project_dir / "config.json"
    cfg = json.loads(json.dumps(DEFAULT_CONFIG))
    if f.exists():
        saved = json.loads(f.read_text(encoding="utf-8"))
        cfg.update(saved)
        added = [k for k in DEFAULT_CONFIG if k not in saved]
        if added:
            print("Kunci konfigurasi baru ditambahkan:", len(added), "kunci")
            save_config(project_dir, cfg)
    else:
        save_config(project_dir, cfg)
        print("config.json dibuat dengan nilai bawaan:", f)
    return cfg


def save_config(project_dir, cfg):
    atomic_write_text(Path(project_dir) / "config.json",
                      json.dumps(cfg, indent=2, ensure_ascii=False))


class Paths:
    def __init__(self, project_dir, cfg):
        r = Path(project_dir)
        self.root = r
        self.data = r / "data"
        self.audio_root = r / cfg["AUDIO_ROOT"]
        self.proc = r / "processed"
        self.feats = r / "features"
        self.ckpt = r / "checkpoints"
        self.results = r / "results"
        self.reports = r / "reports"
        self.src = r / "src"
        self.label_csv = r / cfg["LABEL_CSV"]
        self.kamus_csv = r / cfg["KAMUS_CSV"]
        self.labels_final = self.data / "labels_final.csv"
        self.splits_csv = self.data / "splits.csv"
        self.splits_meta = self.data / "splits_meta.json"
        for d in [self.data, self.proc, self.feats, self.ckpt, self.results,
                  self.reports, self.src, self.results / "figures"]:
            d.mkdir(parents=True, exist_ok=True)


# ----------------------------------------------------------------------------
# Utilitas umum
# ----------------------------------------------------------------------------
def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def file_hash(path, n=16):
    h = hashlib.sha1()
    with open(path, "rb") as f:
        for blk in iter(lambda: f.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()[:n]


def atomic_write_text(path, text):
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def atomic_write_csv(df, path, **kw):
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    df.to_csv(tmp, index=False, encoding="utf-8-sig", **kw)
    os.replace(tmp, path)


def atomic_savez(path, **arrays):
    """Simpan .npz secara atomik: berkas parsial tidak pernah terlihat saat runtime putus."""
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as f:
        np.savez(f, **arrays)
    os.replace(tmp, path)


def save_json(obj, path):
    atomic_write_text(path, json.dumps(obj, indent=2, ensure_ascii=False, default=str))


def load_json(path, default=None):
    path = Path(path)
    if not path.exists():
        return default
    return json.loads(path.read_text(encoding="utf-8"))


def strip_harakat(s):
    """Hapus tanda baca Arab (fathah, kasrah, dhammah, sukun, tasydid, dst.)."""
    return re.sub(r"[ً-ٰٟ]", "", str(s)).strip()


def gpu_report():
    try:
        import torch
        if torch.cuda.is_available():
            p = torch.cuda.get_device_properties(0)
            print(f"GPU: {p.name} | {p.total_memory/1e9:.1f} GB | torch {torch.__version__}")
            return True
        print("PERINGATAN: GPU tidak terdeteksi. Pilih Runtime > Change runtime type > T4 GPU.")
    except ImportError:
        print("torch belum terpasang.")
    return False


# ----------------------------------------------------------------------------
# Kamus sifat & label
# ----------------------------------------------------------------------------
def load_kamus(paths):
    k = pd.read_csv(paths.kamus_csv, dtype=str, encoding="utf-8-sig", keep_default_na=False)
    k.columns = k.columns.str.strip()
    k = k.apply(lambda s: s.str.strip())
    letters = k["target_letter"].tolist()
    assert len(letters) == 28 and len(set(letters)) == 28, "Kamus harus berisi 28 huruf unik"
    std = {r["target_letter"]: {c: r[c] for c in SIFAT_COLS} for _, r in k.iterrows()}
    for l, d in std.items():
        for c in SIFAT_COLS:
            assert d[c] in SIFAT_CLASSES[c], f"Nilai kamus tidak dikenal: {l} {c}={d[c]}"
    return k, letters, std


def std_index_matrix(letters, std):
    """Matriks (28, 5): indeks kelas sifat standar tiap huruf."""
    M = np.zeros((len(letters), len(SIFAT_COLS)), dtype=np.int64)
    for i, l in enumerate(letters):
        for j, c in enumerate(SIFAT_COLS):
            M[i, j] = SIFAT_CLASSES[c].index(std[l][c])
    return M


def encode_labels(df, letters, label_mode="heard"):
    """Ubah label teks menjadi indeks. Nilai di luar kelas (mis. 'ambigu') -> -100 (diabaikan)."""
    l2i = {l: i for i, l in enumerate(letters)}
    y = {"letter": df["realized_letter"].map(l2i).fillna(-100).astype(np.int64).values}
    for c in SIFAT_COLS:
        m = {v: i for i, v in enumerate(SIFAT_CLASSES[c])}
        y[c] = df[c].map(m).fillna(-100).astype(np.int64).values
    y["target"] = df["target_base"].map(l2i).astype(np.int64).values
    if label_mode == "target":
        y["letter"] = y["target"].copy()
    return y


def verification_labels(df, letters, std_idx):
    """Label verifikasi: dev (N,5) = 1 bila sifat terdengar berbeda dari kamus target, 0 bila sama, -1 bila diabaikan;
    overall (N,) = 1 bila salah, 0 bila benar, -1 bila tidak diketahui."""
    y = encode_labels(df, letters)
    tgt = y["target"]
    dev = np.full((len(df), len(SIFAT_COLS)), -1, dtype=np.int64)
    for j, c in enumerate(SIFAT_COLS):
        ok = y[c] != -100
        dev[ok, j] = (y[c][ok] != std_idx[tgt[ok], j]).astype(np.int64)
    ic = df["is_correct"].astype(str).values
    overall = np.where(ic == "0", 1, np.where(ic == "1", 0, -1)).astype(np.int64)
    return {"dev": dev, "overall": overall, "target": tgt, "letter": y["letter"]}


def boot_speaker(speakers, fn, n=1000, seed=0):
    """Bootstrap yang mengambil ulang SPEAKER. fn(idx) -> nilai skalar atau vektor, idx = indeks sampel terpilih."""
    speakers = np.asarray(speakers)
    by = {s: np.where(speakers == s)[0] for s in np.unique(speakers)}
    keys = np.array(list(by))
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n):
        pick = rng.choice(keys, size=len(keys), replace=True)
        out.append(fn(np.concatenate([by[k] for k in pick])))
    return np.array(out, dtype=float)


def holm(pvals):
    """Koreksi Holm-Bonferroni. Mengembalikan p yang disesuaikan, urutan sama dengan input."""
    p = np.asarray(pvals, dtype=float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    running = 0.0
    m = len(p)
    for rank, i in enumerate(order):
        running = max(running, (m - rank) * p[i])
        adj[i] = min(1.0, running)
    return adj


def derive_predictions(pred_letter, pred_sifat, target_idx, std_idx):
    """Turunkan 'benar/salah' dan jenis kesalahan dari prediksi huruf + sifat.

    pred_sifat: array (N, 5) indeks kelas. std_idx: matriks (28, 5) dari std_index_matrix.
    Return: is_correct (0/1), error_type (0=none, 1=substitusi_huruf, 2=distorsi_sifat)
    """
    sifat_ok = (pred_sifat == std_idx[target_idx]).all(axis=1)
    letter_ok = pred_letter == target_idx
    correct = letter_ok & sifat_ok
    et = np.where(correct, 0, np.where(~letter_ok, 1, 2))
    return correct.astype(int), et


# ----------------------------------------------------------------------------
# Fitur
# ----------------------------------------------------------------------------
def load_split_features(paths, split):
    """Gabungkan seluruh chunk fitur sebuah split (urutan nama berkas = urutan tetap)."""
    d = paths.feats / split
    files = sorted(d.glob("*.npz"))
    if not files:
        raise FileNotFoundError(f"Tidak ada chunk fitur di {d}. Jalankan notebook 04.")
    X, ids, aug, parent = [], [], [], []
    for f in files:
        z = np.load(f, allow_pickle=False)
        X.append(z["X"]); ids.append(z["ids"]); aug.append(z["is_aug"]); parent.append(z["parent"])
    return {"X": np.concatenate(X), "ids": np.concatenate(ids),
            "is_aug": np.concatenate(aug), "parent": np.concatenate(parent)}


def load_norm_stats(paths):
    z = np.load(paths.feats / "norm_stats.npz")
    return z["mean"].astype(np.float32), z["std"].astype(np.float32)


def check_split_consistency(paths, meta_path, name):
    """Pastikan tahap hilir dibuat dari split yang sama dengan splits.csv saat ini."""
    meta = load_json(meta_path)
    if meta is None:
        raise FileNotFoundError(f"{meta_path} tidak ada. Jalankan notebook sebelumnya ({name}).")
    cur = file_hash(paths.splits_csv)
    if meta.get("split_hash") != cur:
        raise RuntimeError(
            f"splits.csv berubah sejak {name} dijalankan (hash {meta.get('split_hash')} != {cur}). "
            "Jalankan ulang notebook tahap berikutnya dari tahap yang terdampak.")
    return meta
