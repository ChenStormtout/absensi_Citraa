"""Absensi pengenalan wajah (Streamlit).  Jalankan:

    set ABSENSI_ADMIN_PIN=123456          (Windows)   |   export ABSENSI_ADMIN_PIN=123456
    streamlit run streamlit_app.py

Pemrosesan wajah berjalan di worker.py (subproses) agar crash dlib tidak menjatuhkan server.
"""
import csv
import io
import json
import os
import subprocess
import sys
from pathlib import Path

import streamlit as st

import config
from profiles import APP_PROFILES, DEFAULT_PROFILE, PROFILES

WORKER = Path(__file__).with_name("worker.py")
MAX_PHOTO_BYTES = 8 * 1024 * 1024
REG_STEPS = ["Hadap lurus ke kamera", "Sedikit menoleh ke kiri", "Sedikit menoleh ke kanan"]

st.set_page_config(page_title="Absensi Wajah", page_icon="🧑‍🎓", layout="centered")


def call_worker(request, photos):
    for number, photo in enumerate(photos, 1):
        if len(photo) > MAX_PHOTO_BYTES:
            return {
                "status": "error",
                "message": f"Foto {number} terlalu besar. Ambil ulang dengan resolusi lebih kecil.",
                "foto_ulang": number,
            }
    req = dict(request, sizes=[len(p) for p in photos])
    try:
        proc = subprocess.run([sys.executable, str(WORKER)], input=json.dumps(req).encode() + b"\n" + b"".join(photos),
                              capture_output=True, timeout=180, cwd=str(WORKER.parent), env=os.environ.copy())
    except subprocess.TimeoutExpired:
        return {"status": "error", "message": "Pemrosesan terlalu lama. Coba lagi."}
    lines = proc.stdout.decode("utf-8", "replace").strip().splitlines()
    try:
        return json.loads(lines[-1])
    except (IndexError, ValueError):
        return {"status": "error", "message": "Pemrosesan gagal (worker berhenti tak terduga). Periksa instalasi dlib/face_recognition."}


def show_result(r):
    kind = {"success": st.success, "info": st.info, "warning": st.warning, "error": st.error, "review": st.warning}
    kind.get(r.get("status"), st.info)(r.get("message", ""))
    if r.get("status") in ("success", "info") and r.get("name"):
        c1, c2, c3 = st.columns(3)
        c1.metric("Nama", r["name"])
        c2.metric("NIM", r["nim"])
        c3.metric("Waktu", r.get("waktu", "-").split(" ")[-1])


def clear_attendance():
    st.session_state.pop("att_photo", None)
    st.session_state.pop("att_result", None)


def clear_registration():
    for key in ("reg_photos", "reg_result", "reg_nim", "reg_name", "reg_pin"):
        st.session_state.pop(key, None)


def clear_page():
    clear_attendance()
    clear_registration()


profile_name = os.environ.get("ABSENSI_PROFILE") or DEFAULT_PROFILE
if profile_name not in APP_PROFILES:
    profile_name = DEFAULT_PROFILE
prof = PROFILES[profile_name]

st.title("Absensi Wajah")
st.caption(f"Profil pengenalan: **{prof.name}** · threshold {prof.threshold:.2f} · margin {prof.margin:.2f} · "
           f"{'dua pandangan (mentah + CLAHE)' if prof.dual_view else 'satu pandangan'}")
if not os.environ.get("ABSENSI_ADMIN_PIN"):
    st.warning("PIN petugas belum diatur di server (ABSENSI_ADMIN_PIN). Pendaftaran dan rekap dinonaktifkan.")

page = st.radio(
    "Halaman",
    ["Catat kehadiran", "Daftar wajah (petugas)", "Rekap"],
    horizontal=True,
    label_visibility="collapsed",
    on_change=clear_page,
)

# ----------------------------------------------------------------- absen
if page == "Catat kehadiran":
    st.write("Hadap kamera dengan wajah lurus, cahaya cukup, dan hanya satu orang di dalam bingkai.")
    photo = st.camera_input("Ambil foto wajah", key="att_cam", on_change=clear_attendance)
    if photo is not None and st.button("Catat kehadiran", type="primary", key="att_go"):
        with st.spinner("Memproses wajah..."):
            st.session_state.att_photo = photo.getvalue()
            st.session_state.att_result = call_worker({"action": "attend", "profile": profile_name}, [photo.getvalue()])
    res = st.session_state.get("att_result")
    if res:
        show_result(res)
        if res.get("status") == "review":
            with st.form("review_form"):
                st.caption("Khusus petugas: periksa identitas peserta secara langsung.")
                pin = st.text_input("PIN petugas", type="password")
                nim = st.text_input("NIM peserta")
                if st.form_submit_button("Verifikasi petugas"):
                    with st.spinner("Memverifikasi..."):
                        st.session_state.att_result = call_worker(
                            {"action": "attend", "profile": profile_name, "pin": pin, "nim": nim},
                            [st.session_state.att_photo])
                    st.rerun()

# --------------------------------------------------------------- daftar
elif page == "Daftar wajah (petugas)":
    st.write(f"Pendaftaran memakai **{config.REG_PHOTOS} foto** (lurus, kiri, kanan) agar pengenalan lebih akurat. "
             "Hanya petugas yang dapat mendaftarkan wajah.")
    c1, c2, c3 = st.columns(3)
    reg_nim = c1.text_input("NIM", key="reg_nim")
    reg_name = c2.text_input("Nama", key="reg_name")
    reg_pin = c3.text_input("PIN petugas", type="password", key="reg_pin")
    photos = st.session_state.setdefault("reg_photos", [None] * config.REG_PHOTOS)
    if len(photos) < config.REG_PHOTOS:
        photos.extend([None] * (config.REG_PHOTOS - len(photos)))
    step = next((index for index, photo in enumerate(photos) if photo is None), None)
    reg_result = st.session_state.get("reg_result")
    if reg_result:
        show_result(reg_result)
    if reg_result and reg_result.get("status") == "success":
        st.button("Daftar peserta lain", on_click=clear_registration)
    elif step is not None:
        st.subheader(f"Foto {step + 1} dari {config.REG_PHOTOS}: {REG_STEPS[step]}")
        retained = [str(index) for index, photo in enumerate(photos, 1) if photo is not None]
        if retained:
            st.caption(f"Foto yang sudah diambil: {', '.join(retained)}.")
        shot = st.camera_input("Ambil foto", key=f"reg_cam_{step}")
        if shot is not None:
            photos[step] = shot.getvalue()
            st.session_state.pop("reg_result", None)
            st.rerun()
    else:
        cols = st.columns(config.REG_PHOTOS)
        for index, (col, photo, label) in enumerate(zip(cols, photos, REG_STEPS)):
            col.image(photo, caption=label)
            if col.button(f"Ambil ulang foto {index + 1}", key=f"reg_retake_{index}"):
                photos[index] = None
                st.session_state.pop("reg_result", None)
                st.rerun()
        if st.button("Daftarkan", type="primary", key="reg_go"):
            with st.spinner("Memeriksa kualitas foto dan mendaftarkan..."):
                r = call_worker({"action": "register", "profile": profile_name, "nim": reg_nim,
                                 "name": reg_name, "pin": reg_pin}, photos)
            st.session_state.reg_result = r
            if r.get("status") == "success":
                st.session_state.pop("reg_photos", None)
            retake = r.get("foto_ulang")
            if retake is not None:
                photos[retake - 1] = None
            st.rerun()

# ---------------------------------------------------------------- rekap
else:
    st.write("Rekap kehadiran (khusus petugas).")
    r1, r2 = st.columns(2)
    rk_pin = r1.text_input("PIN petugas", type="password", key="rk_pin")
    rk_date = r2.date_input("Tanggal", key="rk_date")
    if st.button("Tampilkan rekap", key="rk_go"):
        rr = call_worker({"action": "rekap", "pin": rk_pin, "tanggal": rk_date.strftime("%Y-%m-%d")}, [])
        if rr.get("status") != "success":
            show_result(rr)
        else:
            st.success(rr["message"])
            rows = rr.get("rows", [])
            if rows:
                st.dataframe(rows, use_container_width=True, hide_index=True)
                buf = io.StringIO()
                w = csv.DictWriter(buf, fieldnames=list(rows[0].keys()))
                w.writeheader()
                w.writerows(rows)
                st.download_button("Unduh CSV", buf.getvalue().encode("utf-8"),
                                   file_name=f"absensi_{rr['tanggal']}.csv", mime="text/csv")
