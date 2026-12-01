"""Metrik evaluasi pengenalan wajah (numpy murni, mudah diuji).

Definisi (dipakai juga di laporan):

* Sampel uji: satu citra uji. ``true_id`` = NIM bila orangnya terdaftar,
  ``None`` bila orang tidak terdaftar (impostor / open-set).
* Keputusan pada threshold t: ambil identitas terdekat; diterima bila jarak <= t,
  selain itu ditolak ("UNKNOWN"). Citra tanpa wajah terdeteksi dianggap ditolak.
* Akurasi, precision, recall, F1, confusion matrix: dihitung pada keputusan itu,
  dengan kelas = semua identitas terdaftar + "UNKNOWN".
* FRR  = orang terdaftar yang ditolak (termasuk tidak terdeteksi) / semua sampel terdaftar.
* MisID = orang terdaftar yang dikenali sebagai orang lain / semua sampel terdaftar.
* FAR  = orang tidak terdaftar yang diterima / semua sampel tidak terdaftar.
* Kurva verifikasi (ROC/EER): skor genuine = jarak sampel ke identitas aslinya;
  skor impostor = jarak sampel ke tiap identitas lain. FAR(t)=P(impostor<=t),
  FRR(t)=P(genuine>t). Citra tanpa deteksi tidak ikut (dilaporkan terpisah sbg FTA).
"""
from dataclasses import dataclass, field

import numpy as np

UNKNOWN = "UNKNOWN"


@dataclass
class Sample:
    path: str
    scenario: str
    true_id: object            # NIM (str) atau None bila tidak terdaftar
    detected: bool
    dist: object = None        # np.ndarray jarak ke tiap identitas (urutan = ids) atau None
    ms_pre: float = 0.0
    ms_detect: float = 0.0
    ms_encode: float = 0.0
    ms_match: float = 0.0

    @property
    def ms_total(self):
        return self.ms_pre + self.ms_detect + self.ms_encode + self.ms_match


# ------------------------------------------------------------------ keputusan
def decide(sample, ids, tau):
    """NIM hasil keputusan, atau UNKNOWN bila ditolak/tidak terdeteksi."""
    if not sample.detected or sample.dist is None:
        return UNKNOWN
    j = int(np.argmin(sample.dist))
    return ids[j] if float(sample.dist[j]) <= tau else UNKNOWN


def classify_outcome(sample, pred):
    if sample.true_id is not None:
        if not sample.detected:
            return "TIDAK_TERDETEKSI"
        if pred == sample.true_id:
            return "BENAR"
        if pred == UNKNOWN:
            return "DITOLAK_SALAH"
        return "SALAH_IDENTITAS"
    return "TOLAK_BENAR" if pred == UNKNOWN else "DITERIMA_SALAH"


# ------------------------------------------------------ confusion matrix & PRF
def confusion_matrix(y_true, y_pred, labels):
    idx = {l: i for i, l in enumerate(labels)}
    cm = np.zeros((len(labels), len(labels)), dtype=int)
    for t, p in zip(y_true, y_pred):
        cm[idx[t], idx[p]] += 1
    return cm


def prf_from_cm(cm):
    """Precision, recall, F1, support per kelas (baris = sebenarnya, kolom = prediksi)."""
    tp = np.diag(cm).astype(float)
    pred_sum = cm.sum(axis=0).astype(float)
    true_sum = cm.sum(axis=1).astype(float)
    with np.errstate(divide="ignore", invalid="ignore"):
        precision = np.where(pred_sum > 0, tp / pred_sum, 0.0)
        recall = np.where(true_sum > 0, tp / true_sum, 0.0)
        denom = precision + recall
        f1 = np.where(denom > 0, 2 * precision * recall / denom, 0.0)
    return precision, recall, f1, true_sum.astype(int)


def _safe_ratio(a, b):
    return float(a) / b if b else float("nan")


def evaluate_at_threshold(samples, ids, tau):
    """Seluruh metrik klasifikasi/identifikasi pada satu threshold."""
    labels = list(ids) + [UNKNOWN]
    y_true, y_pred = [], []
    for s in samples:
        y_true.append(s.true_id if s.true_id is not None else UNKNOWN)
        y_pred.append(decide(s, ids, tau))
    cm = confusion_matrix(y_true, y_pred, labels)
    precision, recall, f1, support = prf_from_cm(cm)

    n = len(samples)
    known = [(t, p, s) for t, p, s in zip(y_true, y_pred, samples) if s.true_id is not None]
    unknown = [(t, p, s) for t, p, s in zip(y_true, y_pred, samples) if s.true_id is None]
    n_known, n_unknown = len(known), len(unknown)

    rejected_known = sum(1 for t, p, _ in known if p == UNKNOWN)
    misid = sum(1 for t, p, _ in known if p not in (t, UNKNOWN))
    accepted_unknown = sum(1 for t, p, _ in unknown if p != UNKNOWN)

    det_known = [s for _, _, s in known if s.detected]
    rank1 = _safe_ratio(
        sum(1 for s in det_known if ids[int(np.argmin(s.dist))] == s.true_id), len(det_known))

    mask = support > 0
    weights = support[mask] / support[mask].sum() if mask.any() else np.array([])
    return {
        "tau": float(tau),
        "n": n, "n_known": n_known, "n_unknown": n_unknown,
        "accuracy": _safe_ratio(np.trace(cm), n),
        "precision_macro": float(precision[mask].mean()) if mask.any() else float("nan"),
        "recall_macro": float(recall[mask].mean()) if mask.any() else float("nan"),
        "f1_macro": float(f1[mask].mean()) if mask.any() else float("nan"),
        "precision_weighted": float((precision[mask] * weights).sum()) if mask.any() else float("nan"),
        "recall_weighted": float((recall[mask] * weights).sum()) if mask.any() else float("nan"),
        "f1_weighted": float((f1[mask] * weights).sum()) if mask.any() else float("nan"),
        "rank1_accuracy": rank1,
        "frr": _safe_ratio(rejected_known, n_known),
        "misid": _safe_ratio(misid, n_known),
        "far": _safe_ratio(accepted_unknown, n_unknown),
        "fta": _safe_ratio(sum(1 for s in samples if not s.detected), n),
        "detection_rate": _safe_ratio(sum(1 for s in samples if s.detected), n),
        "labels": labels,
        "confusion_matrix": cm,
        "per_class": {l: {"precision": float(precision[i]), "recall": float(recall[i]),
                          "f1": float(f1[i]), "support": int(support[i])}
                      for i, l in enumerate(labels)},
    }


# -------------------------------------------------------- kurva verifikasi
def collect_scores(samples, ids):
    """Skor genuine & impostor (jarak) dari sampel yang wajahnya terdeteksi."""
    idx = {i: k for k, i in enumerate(ids)}
    genuine, impostor = [], []
    for s in samples:
        if not s.detected or s.dist is None:
            continue
        d = np.asarray(s.dist, dtype=float)
        if s.true_id is not None and s.true_id in idx:
            k = idx[s.true_id]
            genuine.append(d[k])
            impostor.extend(np.delete(d, k).tolist())
        else:
            impostor.extend(d.tolist())
    return np.array(genuine, dtype=float), np.array(impostor, dtype=float)


def far_frr_curves(genuine, impostor, thresholds):
    thr = np.asarray(thresholds, dtype=float)
    if len(impostor):
        far = np.searchsorted(np.sort(impostor), thr, side="right") / len(impostor)
    else:
        far = np.full(thr.shape, np.nan)
    if len(genuine):
        frr = 1.0 - np.searchsorted(np.sort(genuine), thr, side="right") / len(genuine)
    else:
        frr = np.full(thr.shape, np.nan)
    return far, frr


def equal_error_rate(genuine, impostor):
    """(EER, threshold_EER) pada semua threshold kandidat."""
    if len(genuine) == 0 or len(impostor) == 0:
        return float("nan"), float("nan")
    thr = np.unique(np.concatenate([genuine, impostor]))
    far, frr = far_frr_curves(genuine, impostor, thr)
    i = int(np.argmin(np.abs(far - frr)))
    return float((far[i] + frr[i]) / 2), float(thr[i])


def auc_score(genuine, impostor):
    """AUC = P(jarak genuine < jarak impostor) + 0.5 P(sama)."""
    if len(genuine) == 0 or len(impostor) == 0:
        return float("nan")
    s = np.sort(impostor)
    n = len(s)
    right = np.searchsorted(s, genuine, side="right")
    left = np.searchsorted(s, genuine, side="left")
    return float(np.mean(((n - right) + 0.5 * (right - left)) / n))


def threshold_at_far(genuine, impostor, target, grid):
    """Threshold terbesar pada grid dengan FAR <= target (TAR maksimum di batas itu).
    NaN bila tidak ada threshold yang memenuhi."""
    if len(genuine) == 0 or len(impostor) == 0:
        return float("nan")
    grid = np.asarray(grid, dtype=float)
    far, _ = far_frr_curves(genuine, impostor, grid)
    ok = np.where(far <= target)[0]
    return float(grid[ok.max()]) if len(ok) else float("nan")


def roc_points(genuine, impostor):
    """(FAR, TAR) berurutan untuk digambar sebagai kurva ROC."""
    if len(genuine) == 0 or len(impostor) == 0:
        return np.array([]), np.array([])
    thr = np.concatenate([[-np.inf], np.unique(np.concatenate([genuine, impostor])), [np.inf]])
    far, frr = far_frr_curves(genuine, impostor, thr)
    return far, 1.0 - frr


# ------------------------------------------------------------------ waktu
def timing_stats(values_ms):
    v = np.asarray(values_ms, dtype=float)
    if len(v) == 0:
        return {"mean": float("nan"), "median": float("nan"), "p95": float("nan"),
                "std": float("nan"), "n": 0}
    return {"mean": float(v.mean()), "median": float(np.median(v)),
            "p95": float(np.percentile(v, 95)), "std": float(v.std()), "n": int(len(v))}
