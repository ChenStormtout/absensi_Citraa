import json
import os
from pathlib import Path
import subprocess
import sys
from threading import Lock

import streamlit as st


@st.cache_resource
def photo_request_lock():
    return Lock()


def submit_photo(photo_bytes, action, nim="", name="", pin=""):
    request = json.dumps({"action": action, "nim": nim, "name": name, "pin": pin}).encode("utf-8")
    worker_path = Path(__file__).with_name("face_worker.py")
    try:
        with photo_request_lock():
            completed = subprocess.run(
                [sys.executable, "-B", str(worker_path)],
                input=request + b"\n" + photo_bytes,
                capture_output=True,
                timeout=45,
                creationflags=subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0,
            )
        if completed.returncode:
            print(f"[FACE WORKER] Proses berhenti dengan kode {completed.returncode:#x}.", flush=True)
            return "error", "Pemeriksaan wajah terhenti. Coba lagi dengan foto baru."
        return json.loads(completed.stdout)
    except subprocess.TimeoutExpired:
        return "error", "Pemeriksaan wajah terlalu lama. Silakan coba lagi."
    except (OSError, ValueError):
        return "error", "Pemeriksaan wajah tidak dapat dijalankan. Silakan coba lagi."


def clear_result():
    st.session_state.pop("photo_result", None)


st.set_page_config(page_title="Absensi Wajah", page_icon="📷", layout="wide")
st.html("""
<style>
.stApp, .stApp button, .stApp [data-testid="stHeading"] h3 {
    font-family: "Segoe UI", system-ui, sans-serif;
}
.stApp .block-container {
    max-width: 1120px;
    padding-top: 4.25rem;
    padding-bottom: 3rem;
}
.attendance-banner {
    background: linear-gradient(112deg, #102b3d 0%, #143c4b 66%, #0a605b 100%);
    color: #fff;
    border-radius: 20px;
    padding: clamp(1.5rem, 5vw, 3.25rem);
    margin-bottom: 0.45rem;
}
.attendance-banner .course {
    color: #a9eada;
    font-size: 0.875rem;
    font-weight: 700;
    letter-spacing: 0.11em;
    text-transform: uppercase;
}
.attendance-banner h1 {
    color: #fff;
    font-size: clamp(2.5rem, 6vw, 4rem);
    letter-spacing: -0.045em;
    line-height: 1.05;
    margin: 0.5rem 0 0.65rem;
    padding: 0;
}
.attendance-banner p {
    color: #e1eff2;
    font-size: 1.05rem;
    margin: 0;
}
.st-key-camera_panel, .st-key-status_panel, .st-key-instructions_panel {
    background: #fff;
    border-radius: 16px;
}
[data-testid="stHeading"] h3 {
    font-size: 1.3rem;
    letter-spacing: -0.025em;
}
@media (max-width: 640px) {
    .stApp .block-container { padding-top: 3.25rem; }
}
</style>
<header class="attendance-banner">
    <div class="course">Pengolahan Citra Digital · 2026</div>
    <h1>Absensi Wajah</h1>
    <p>Gunakan kamera untuk mencatat kehadiran atau mendaftarkan wajah.</p>
</header>
""")

mode = st.radio(
    "Pilih layanan",
    ["Catat kehadiran", "Daftar wajah"],
    horizontal=True,
    on_change=clear_result,
)
registering = mode == "Daftar wajah"
action = "register" if registering else "attendance"
camera_column, status_column = st.columns([3, 2], gap="medium")

with camera_column, st.container(border=True, key="camera_panel"):
    st.subheader("Pendaftaran wajah" if registering else "Kamera absensi", anchor=False)
    nim = name = ""
    if registering:
        nim = st.text_input("NIM", max_chars=40, on_change=clear_result).strip()
        name = st.text_input("Nama lengkap", max_chars=100, on_change=clear_result).strip()
    if registering:
        st.markdown("Klik **Take Photo** untuk mengambil foto baru khusus pendaftaran.")
    else:
        st.markdown("Izinkan akses kamera, lalu klik **Take Photo** untuk mengambil foto.")
    photo = st.camera_input(
        "Foto wajah",
        key="registration_photo" if registering else "attendance_photo",
        label_visibility="collapsed",
        on_change=clear_result,
    )
    if st.button(
        "Simpan pendaftaran" if registering else "Catat kehadiran",
        type="primary",
        use_container_width=True,
        disabled=photo is None or (registering and (not nim or not name)),
    ):
        with st.spinner("Memeriksa wajah…"):
            st.session_state.photo_result = submit_photo(photo.getvalue(), action, nim, name)

with status_column:
    with st.container(border=True, key="status_panel"):
        st.subheader("Status pendaftaran" if registering else "Status kehadiran", anchor=False)
        result = st.session_state.get("photo_result")
        if result:
            status, message, *details = result
            if status == "review" and photo is not None:
                st.warning(message)
                if os.environ.get("ABSENSI_ADMIN_PIN"):
                    with st.form("identity_review", clear_on_submit=True):
                        st.markdown("**Verifikasi petugas**")
                        st.write("Cocokkan identitas orang di depan kamera dengan kartu mahasiswa.")
                        verified_nim = nim
                        if not registering:
                            verified_nim = st.text_input("NIM sesuai kartu mahasiswa", max_chars=40)
                        pin = st.text_input("PIN petugas", type="password", max_chars=128)
                        if st.form_submit_button("Konfirmasi identitas"):
                            if not verified_nim.strip() or not pin:
                                st.error("Isi NIM dan PIN petugas.")
                            else:
                                with st.spinner("Memeriksa verifikasi petugas…"):
                                    st.session_state.photo_result = submit_photo(
                                        photo.getvalue(), action, verified_nim.strip(), name, pin
                                    )
                                st.rerun()
                else:
                    st.info("Hubungi petugas. PIN petugas belum dikonfigurasi pada server.")
            elif status != "review":
                getattr(st, status)(message)
            if details:
                result_name, result_nim, *times = details
                st.text(f"Nama  {result_name}\nNIM     {result_nim}")
                if times:
                    st.text(f"Waktu  {times[0]}")
        elif registering and (not nim or not name):
            st.info("Isi NIM dan nama lengkap untuk mendaftar.")
        elif photo is not None:
            st.info("Foto siap diperiksa.")
        elif registering:
            st.info("Ambil foto baru untuk melanjutkan pendaftaran.")
        else:
            st.info("Menunggu foto dari kamera.")

    with st.container(border=True, key="instructions_panel"):
        st.subheader("Sebelum mengambil foto", anchor=False)
        st.markdown("""
- Posisikan satu wajah di tengah kamera.
- Hadap ke depan dengan pencahayaan yang cukup.
""")
