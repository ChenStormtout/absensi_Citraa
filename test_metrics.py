"""Uji unit metrik (tanpa kamera/dlib):  python test_metrics.py"""
import numpy as np

import metrics as M

IDS = ["1", "2", "3"]


def S(true_id, dist, detected=True, scenario="x"):
    return M.Sample("p", scenario, true_id, detected, None if dist is None else np.array(dist, float))


def test_decision_and_outcomes():
    s = S("1", [0.3, 0.8, 0.9])
    assert M.decide(s, IDS, 0.5) == "1"
    assert M.decide(s, IDS, 0.2) == M.UNKNOWN
    assert M.decide(S("1", None, detected=False), IDS, 0.9) == M.UNKNOWN
    assert M.classify_outcome(s, "1") == "BENAR"
    assert M.classify_outcome(s, "2") == "SALAH_IDENTITAS"
    assert M.classify_outcome(s, M.UNKNOWN) == "DITOLAK_SALAH"
    assert M.classify_outcome(S("1", None, False), M.UNKNOWN) == "TIDAK_TERDETEKSI"
    assert M.classify_outcome(S(None, [.9, .9, .9]), M.UNKNOWN) == "TOLAK_BENAR"
    assert M.classify_outcome(S(None, [.2, .9, .9]), "1") == "DITERIMA_SALAH"


def test_metrics_hand_computed():
    samples = [
        S("1", [0.30, 0.80, 0.90]),      # benar
        S("1", [0.60, 0.40, 0.90]),      # salah identitas (jadi 2) pada tau=0.5
        S("2", [0.80, 0.35, 0.90]),      # benar
        S("2", [0.80, 0.70, 0.90]),      # ditolak (FRR)
        S("3", None, detected=False),    # tidak terdeteksi -> ditolak
        S(None, [0.90, 0.90, 0.90]),     # tolak benar
        S(None, [0.45, 0.90, 0.90]),     # diterima salah (FAR)
    ]
    r = M.evaluate_at_threshold(samples, IDS, 0.5)
    assert r["n"] == 7 and r["n_known"] == 5 and r["n_unknown"] == 2
    assert abs(r["accuracy"] - 3 / 7) < 1e-12          # benar:2 + tolak benar:1
    assert abs(r["frr"] - 2 / 5) < 1e-12               # sampel 4 dan 5
    assert abs(r["misid"] - 1 / 5) < 1e-12
    assert abs(r["far"] - 1 / 2) < 1e-12
    assert abs(r["fta"] - 1 / 7) < 1e-12
    assert abs(r["rank1_accuracy"] - 3 / 4) < 1e-12    # 4 terdeteksi; argmin benar: s1,s3,s4
    cm = r["confusion_matrix"]
    assert cm.sum() == 7 and np.trace(cm) == 3
    # kelas "1": prediksi=2 (s1, s7), benar=1 -> precision 1/2 ; recall 1/2
    assert abs(r["per_class"]["1"]["precision"] - 0.5) < 1e-12
    assert abs(r["per_class"]["1"]["recall"] - 0.5) < 1e-12


def test_curves_eer_auc():
    rng = np.random.default_rng(0)
    g = rng.normal(0.35, 0.05, 500)
    i = rng.normal(0.80, 0.06, 5000)
    eer, thr = M.equal_error_rate(g, i)
    assert eer < 0.01 and 0.4 < thr < 0.7
    assert M.auc_score(g, i) > 0.999
    # distribusi identik -> AUC ~ 0.5, EER ~ 0.5
    a = rng.normal(0.5, 0.1, 2000)
    b = rng.normal(0.5, 0.1, 2000)
    assert abs(M.auc_score(a, b) - 0.5) < 0.05
    assert abs(M.equal_error_rate(a, b)[0] - 0.5) < 0.05
    far, tar = M.roc_points(g, i)
    assert far[0] == 0 and abs(tar[0]) < 1e-12 and far[-1] == 1 and tar[-1] == 1
    assert np.all(np.diff(far) >= 0) and np.all(np.diff(tar) >= 0)
    grid = np.arange(0.2, 0.9, 0.005)
    t = M.threshold_at_far(g, i, 0.01, grid)
    assert 0.5 < t < 0.8
    assert M.far_frr_curves(g, i, [t])[0][0] <= 0.01
    # kasus tepi
    assert np.isnan(M.equal_error_rate(np.array([]), i)[0])


def test_collect_scores():
    samples = [S("1", [0.3, 0.8, 0.9]), S(None, [0.7, 0.6, 0.5]), S("2", None, False)]
    g, i = M.collect_scores(samples, IDS)
    assert g.tolist() == [0.3] and sorted(i.tolist()) == [0.5, 0.6, 0.7, 0.8, 0.9]


def test_timing():
    t = M.timing_stats([10, 20, 30])
    assert t["mean"] == 20 and t["median"] == 20 and t["n"] == 3
    assert np.isnan(M.timing_stats([])["mean"])


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("OK  ", name)
    print("Semua uji metrik lulus.")
