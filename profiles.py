"""Profil ketat-longgarnya pengenalan. Modul ringan (tanpa dlib/OpenCV) agar bisa
dibaca oleh antarmuka Streamlit tanpa memuat pustaka berat."""
from dataclasses import dataclass


@dataclass(frozen=True)
class Profile:
    name: str
    threshold: float
    margin: float
    k_mean: int
    single_penalty: float
    dual_view: bool
    min_face_px: int
    min_sharpness: float
    brightness: tuple
    yaw: tuple
    jitters: int


PROFILES = {
    "standar": Profile("standar", 0.50, 0.03, 2, 0.02, False, 80, 20.0, (40, 220), (0.25, 0.75), 1),
    "ketat": Profile("ketat", 0.45, 0.06, 2, 0.03, True, 110, 35.0, (55, 205), (0.32, 0.68), 2),
    "sangat_ketat": Profile("sangat_ketat", 0.40, 0.08, 2, 0.04, True, 130, 50.0, (65, 195), (0.38, 0.62), 3),
    # Pembanding untuk evaluasi saja (meniru prototipe awal: tanpa gerbang kualitas, tanpa margin, 1 pandangan).
    "baseline": Profile("baseline", 0.45, 0.0, 1, 0.0, False, 0, 0.0, (0, 255), (0.0, 1.0), 1),
}
APP_PROFILES = ("standar", "ketat", "sangat_ketat")
DEFAULT_PROFILE = "ketat"

# Foto pendaftaran: yaw lebih longgar (diminta menoleh sedikit), gerbang lain tetap ketat.
ENROLL_YAW = (0.22, 0.78)
ENROLL_SAME_PERSON_MAX = 0.50   # ketiga foto pendaftaran harus orang yang sama


def get_profile(p):
    if isinstance(p, Profile):
        return p
    if p not in PROFILES:
        raise ValueError(f"Profil harus salah satu dari {list(PROFILES)}")
    return PROFILES[p]


