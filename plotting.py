"""Grafik evaluasi (matplotlib opsional)."""
import numpy as np

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    AVAILABLE = True
except Exception:  # pragma: no cover
    AVAILABLE = False


def plot_confusion(cm, labels, path, title):
    if not AVAILABLE:
        return
    n = len(labels)
    size = max(4.5, 0.55 * n + 2.5)
    fig, ax = plt.subplots(figsize=(size, size * 0.9))
    ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(n)); ax.set_yticks(range(n))
    ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=8)
    ax.set_yticklabels(labels, fontsize=8)
    ax.set_xlabel("Prediksi"); ax.set_ylabel("Sebenarnya"); ax.set_title(title, fontsize=10)
    top = cm.max() if cm.size else 1
    for i in range(n):
        for j in range(n):
            if cm[i, j]:
                ax.text(j, i, str(cm[i, j]), ha="center", va="center", fontsize=8,
                        color="white" if cm[i, j] > top / 2 else "black")
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def plot_distance_hist(genuine, impostor, tau, path, title):
    if not AVAILABLE or len(genuine) == 0 or len(impostor) == 0:
        return
    fig, ax = plt.subplots(figsize=(6.5, 4))
    bins = np.linspace(0, max(1.0, float(max(genuine.max(), impostor.max())) + 0.05), 50)
    ax.hist(impostor, bins=bins, alpha=0.6, density=True, label=f"Impostor (n={len(impostor)})", color="#d62728")
    ax.hist(genuine, bins=bins, alpha=0.6, density=True, label=f"Genuine (n={len(genuine)})", color="#2ca02c")
    ax.axvline(tau, color="k", ls="--", label=f"Threshold {tau:.2f}")
    ax.set_xlabel("Jarak Euclidean"); ax.set_ylabel("Kerapatan"); ax.set_title(title, fontsize=10)
    ax.legend(); fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def plot_roc(curves, path):
    """curves: {label: (far, tar, eer)}"""
    if not AVAILABLE or not curves:
        return
    fig, ax = plt.subplots(figsize=(5.5, 5))
    for label, (far, tar, eer) in curves.items():
        if len(far):
            ax.plot(far, tar, label=f"{label} (EER {eer * 100:.1f}%)")
    ax.plot([0, 1], [0, 1], "k:", lw=0.8)
    ax.set_xscale("symlog", linthresh=1e-3); ax.set_xlim(0, 1); ax.set_ylim(0, 1.02)
    ax.set_xlabel("FAR"); ax.set_ylabel("TAR (1 - FRR)"); ax.set_title("Kurva ROC")
    ax.grid(alpha=0.3); ax.legend(fontsize=8); fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def plot_bars(rows, keys, path, title):
    """rows: list of (label, {key: value}); batang berkelompok per key."""
    if not AVAILABLE or not rows:
        return
    fig, ax = plt.subplots(figsize=(max(6, 1.3 * len(keys) + 2), 4))
    w = 0.8 / len(rows)
    x = np.arange(len(keys))
    for i, (label, vals) in enumerate(rows):
        y = [0 if v is None or v != v else v for v in (vals.get(k) for k in keys)]
        ax.bar(x + i * w - 0.4 + w / 2, y, w, label=label)
    ax.set_xticks(x); ax.set_xticklabels(keys, fontsize=9)
    ax.set_ylim(0, 1.05); ax.set_title(title, fontsize=10); ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.3); fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)
