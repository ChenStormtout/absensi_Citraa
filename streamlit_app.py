"""Absensi pengenalan wajah (Streamlit).  Jalankan:

    set ABSENSI_ADMIN_PIN=123456          (Windows)   |   export ABSENSI_ADMIN_PIN=123456
    streamlit run streamlit_app.py

Pemrosesan wajah berjalan di worker.py (subproses) agar crash dlib tidak menjatuhkan server.
"""
import csv
import io
import os
import time

import cv2
import streamlit as st

import config
from live_attend import AutoCapture, draw_overlay
from profiles import APP_PROFILES, DEFAULT_PROFILE, PROFILES
from worker_client import call_worker

try:
    from streamlit_webrtc import WebRtcMode, webrtc_streamer
    from live_attend import LiveProcessor
    HAS_RTC = LiveProcessor is not None
except Exception:
    HAS_RTC = False

REG_STEPS = ["Hadap lurus ke kamera", "Sedikit menoleh ke kiri", "Sedikit menoleh ke kanan"]

st.set_page_config(page_title="Absensi Wajah", page_icon="🎓", layout="centered")


def show_result(r):
    kind = {"success": st.success, "info": st.info, "warning": st.warning, "error": st.error, "review": st.warning}
    kind.get(r.get("status"), st.info)(r.get("message", ""))
    if r.get("status") in ("success", "info") and r.get("name"):
        c1, c2, c3 = st.columns(3)
        c1.metric("Nama", r["name"])
        c2.metric("NIM", r["nim"])
        c3.metric("Waktu", r.get("waktu", "-").split(" ")[-1])


profile_name = os.environ.get("ABSENSI_PROFILE") or DEFAULT_PROFILE
if profile_name not in APP_PROFILES:
    profile_name = DEFAULT_PROFILE
prof = PROFILES[profile_name]

st.title("Absensi Wajah")
st.caption(f"Profil pengenalan: **{prof.name}** · threshold {prof.threshold:.2f} · margin {prof.margin:.2f} · "
           f"{'dua pandangan (mentah + CLAHE)' if prof.dual_view else 'satu pandangan'}")
if not os.environ.get("ABSENSI_ADMIN_PIN"):
    st.warning("PIN petugas belum diatur di server (ABSENSI_ADMIN_PIN). Pendaftaran dan rekap dinonaktifkan.")

tab_att, tab_reg, tab_rekap = st.tabs(["Catat kehadiran", "Daftar wajah (petugas)", "Rekap"])


# ----------------------------------------------------------------- review
def review_form(photos, key, on_done=None):
    with st.form(f"review_form_{key}"):
        st.caption("Khusus petugas: periksa identitas peserta secara langsung.")
        pin = st.text_input("PIN petugas", type="password")
        nim = st.text_input("NIM peserta")
        if st.form_submit_button("Verifikasi petugas"):
            with st.spinner("Memverifikasi..."):
                r = call_worker({"action": "attend", "profile": profile_name, "pin": pin, "nim": nim}, photos)
            if key == "manual":
                st.session_state.att_result = r
                st.rerun()
            show_result(r)
            if r.get("status") in ("success", "info") and on_done:
                on_done()


# ------------------------------------------------------- mode otomatis (OpenCV)
def auto_attend_opencv():
    st.write("Hadapkan wajah ke kamera. Sistem mendeteksi stabilitas wajah secara **otomatis** "
             "(~0,7 detik), mengambil 3 frame, dan mencatat kehadiran tanpa klik tombol foto.")

    col_cam, col_ctrl = st.columns([2, 1])
    cam_active = col_cam.toggle("Kamera Aktif (Otomatis)", value=True, key="cv_cam_active")
    cam_index = col_ctrl.number_input("Indeks Kamera", min_value=0, max_value=5, value=config.CAMERA_INDEX, step=1)

    photos = st.session_state.get("live_review")
    if photos:
        st.warning("Wajah mirip dengan lebih dari satu peserta. Petugas perlu memeriksa.")
        def done():
            st.session_state.pop("live_review", None)
            if "auto_cap" in st.session_state:
                st.session_state.auto_cap.reset()
        review_form(photos, "live_cv", on_done=done)
        if st.button("Lewati dan ulangi", key="live_cv_skip"):
            done()
            st.rerun()
        return

    if not cam_active:
        st.info("Kamera dijeda. Aktifkan sakelar di atas untuk memulai absensi otomatis.")
        return

    if "auto_cap" not in st.session_state or st.session_state.get("auto_cap_profile") != profile_name:
        st.session_state.auto_cap = AutoCapture(profile=profile_name)
        st.session_state.auto_cap_profile = profile_name

    cap_engine = st.session_state.auto_cap
    frame_slot = st.empty()
    status_slot = st.empty()

    vc = cv2.VideoCapture(int(cam_index))
    vc.set(cv2.CAP_PROP_FRAME_WIDTH, config.CAMERA_WIDTH)
    vc.set(cv2.CAP_PROP_FRAME_HEIGHT, config.CAMERA_HEIGHT)

    if not vc.isOpened():
        st.error(f"Kamera indeks {int(cam_index)} tidak dapat dibuka. Ubah indeks kamera atau gunakan Mode Manual.")
        return

    last_key = None
    try:
        while st.session_state.get("cv_cam_active", True):
            ok, frame = vc.read()
            if not ok:
                status_slot.error("Gagal membaca stream kamera.")
                break

            ov = cap_engine.step(frame)
            annotated = draw_overlay(frame.copy(), ov)
            frame_slot.image(cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB), channels="RGB", use_container_width=True)

            snap = cap_engine.snapshot()
            res = snap["result"] or {}
            cur_key = (snap["state"], res.get("status"), snap["hint"])
            if cur_key != last_key:
                last_key = cur_key
                with status_slot.container():
                    if snap["state"] == "RESULT" and res:
                        show_result(res)
                    else:
                        st.info(snap["hint"])

            if snap["state"] == "RESULT" and res.get("status") == "review":
                st.session_state.live_review = snap["photos"]
                st.rerun()

            time.sleep(0.03)
    finally:
        vc.release()


# ------------------------------------------------------- mode otomatis (WebRTC)
def auto_attend_webrtc():
    st.write("Tekan **START**, izinkan kamera, lalu hadapkan wajah. Absen tercatat **otomatis** setelah wajah stabil "
             "(tanpa menekan tombol foto). Sistem mengambil 3 frame dan memakai suara mayoritas.")
    LiveProcessor.profile = profile_name
    ctx = webrtc_streamer(
        key="absen_live",
        mode=WebRtcMode.SENDRECV,
        rtc_configuration={},  # lokal/offline tanpa ketergantungan STUN eksternal
        media_stream_constraints={"video": {"width": {"ideal": 640}, "height": {"ideal": 480}}, "audio": False},
        video_processor_factory=LiveProcessor,
        async_processing=True,
    )
    box = st.empty()
    last = None
    while ctx.state.playing:
        vp = ctx.video_processor
        snap = vp.cap.snapshot() if vp else None
        if snap:
            key = (snap["state"], (snap["result"] or {}).get("status"), snap["hint"])
            if key != last:
                last = key
                with box.container():
                    if snap["state"] == "RESULT" and snap["result"]:
                        show_result(snap["result"])
                    else:
                        st.info(snap["hint"])
            r = snap["result"] or {}
            if snap["state"] == "RESULT" and r.get("status") == "review":
                st.session_state.live_review = snap["photos"]
                break
        time.sleep(0.3)
    photos = st.session_state.get("live_review")
    if photos:
        st.warning("Wajah mirip dengan lebih dari satu peserta. Petugas perlu memeriksa.")
        def done():
            st.session_state.pop("live_review", None)
            if ctx.video_processor:
                ctx.video_processor.cap.reset()
        review_form(photos, "live_rtc", on_done=done)
        if st.button("Lewati dan ulangi", key="live_rtc_skip"):
            done()
            st.rerun()


# ----------------------------------------------------------------- manual
def manual_attend():
    st.write("Hadap kamera dengan wajah lurus, cahaya cukup, dan hanya satu orang di dalam bingkai.")
    photo = st.camera_input("Ambil foto wajah", key="att_cam")
    if photo is not None and st.button("Catat kehadiran", type="primary", key="att_go"):
        with st.spinner("Memproses wajah..."):
            st.session_state.att_photo = [photo.getvalue()]
            st.session_state.att_result = call_worker({"action": "attend", "profile": profile_name}, [photo.getvalue()])
    res = st.session_state.get("att_result")
    if res:
        show_result(res)
        if res.get("status") == "review":
            review_form(st.session_state.att_photo, "manual")


with tab_att:
    modes = ["Otomatis (Kamera Langsung)", "Manual (Ambil Foto)"]
    if HAS_RTC:
        modes.insert(1, "Otomatis (WebRTC Browser)")
    mode = st.radio("Mode Absensi", modes, horizontal=True, key="att_mode")

    if mode == "Otomatis (Kamera Langsung)":
        auto_attend_opencv()
    elif mode == "Otomatis (WebRTC Browser)":
        auto_attend_webrtc()
    else:
        manual_attend()


# --------------------------------------------------------------- daftar
with tab_reg:
    st.write(f"Pendaftaran memakai **{config.REG_PHOTOS} foto** (lurus, kiri, kanan) agar pengenalan lebih akurat. "
             "Hanya petugas yang dapat mendaftarkan wajah.")
    c1, c2, c3 = st.columns(3)
    reg_nim = c1.text_input("NIM", key="reg_nim")
    reg_name = c2.text_input("Nama", key="reg_name")
    reg_pin = c3.text_input("PIN petugas", type="password", key="reg_pin")
    photos = st.session_state.setdefault("reg_photos", [])
    step = len(photos)
    if step < config.REG_PHOTOS:
        st.subheader(f"Foto {step + 1} dari {config.REG_PHOTOS}: {REG_STEPS[step]}")
        shot = st.camera_input("Ambil foto", key=f"reg_cam_{step}")
        if shot is not None:
            photos.append(shot.getvalue())
            st.rerun()
    else:
        cols = st.columns(config.REG_PHOTOS)
        for col, p, label in zip(cols, photos, REG_STEPS):
            col.image(p, caption=label)
        b1, b2 = st.columns(2)
        if b1.button("Daftarkan", type="primary", key="reg_go"):
            with st.spinner("Memeriksa kualitas foto dan mendaftarkan..."):
                r = call_worker({"action": "register", "profile": profile_name, "nim": reg_nim,
                                 "name": reg_name, "pin": reg_pin}, photos)
            st.session_state.reg_result = r
            if r.get("status") == "success":
                st.session_state.reg_photos = []
        if b2.button("Ulangi foto", key="reg_reset"):
            st.session_state.reg_photos = []
            st.session_state.pop("reg_result", None)
            st.rerun()
    if st.session_state.get("reg_result"):
        show_result(st.session_state.reg_result)


# ---------------------------------------------------------------- rekap
with tab_rekap:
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