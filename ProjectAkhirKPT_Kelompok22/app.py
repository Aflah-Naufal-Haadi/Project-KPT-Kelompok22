"""Kalkulator Simulasi Probabilitas Monte Carlo — estimasi π (Serial vs Parallel)."""
import math

import streamlit as st

from plots import scaling_plot, scaling_time_plot, scatter_plot, speedup_bar, time_bar
from simulation import (
    MAX_SIMULATIONS,
    available_workers,
    measure_rate,
    run_parallel,
    run_serial,
    sample_points,
    worker_ladder,
)

st.set_page_config(page_title="Monte Carlo π", page_icon="🎯", layout="wide")

st.markdown(
    """
<style>
.block-container {padding-top: 2rem; max-width: 1200px;}
h1 {letter-spacing: -0.02em;}
.sub {color:#8A94A7; margin-top:-0.6rem; margin-bottom:1.2rem;}
div[data-testid="stMetric"] {
    background:#131A26; border:1px solid #243044; border-radius:14px; padding:14px 16px;
}
div[data-testid="stMetricValue"] {font-size:1.5rem;}
.stButton>button {
    border-radius:12px; font-weight:600; height:3rem;
}
@media (max-width: 640px) {.block-container {padding: 1rem 0.8rem;}}
</style>
""",
    unsafe_allow_html=True,
)

CPU = available_workers()
WARN_N, DANGER_N = 20_000_000, 50_000_000


@st.cache_data(show_spinner=False)
def get_rate() -> float:
    """Kecepatan 1 proses (titik/detik) — dihitung sekali untuk estimasi waktu."""
    return measure_rate()


def estimate_seconds(n: int, workers: int, bench: bool) -> tuple[float, float]:
    """Perkiraan kasar (serial_saja, total_semua_langkah) dalam detik."""
    s = n / get_rate()
    cores = max(1, CPU)
    total = s + s / min(workers, cores) + 0.5 + 0.05 * workers
    if bench:
        total += sum(s / min(w, cores) + 0.5 + 0.05 * w for w in worker_ladder(max(2, CPU)) if w > 1)
    return s, total


def fmt_time(sec: float) -> str:
    if sec < 60:
        return f"{sec:.0f} detik" if sec >= 10 else f"{sec:.1f} detik"
    return f"{sec / 60:.1f} menit"


# ---------- Header ----------
st.title("🎯 Monte Carlo π")
st.markdown(
    '<div class="sub">Estimasi π dengan titik acak di dalam persegi satuan — '
    "bandingkan eksekusi <b>Serial</b> vs <b>Parallel</b> secara langsung.</div>",
    unsafe_allow_html=True,
)

# ---------- Sidebar / kontrol ----------
with st.sidebar:
    st.header("⚙️ Pengaturan")
    preset = st.selectbox(
        "Preset jumlah simulasi",
        ["Kustom", "10.000", "100.000", "1.000.000", "5.000.000", "10.000.000",
         "50.000.000", "100.000.000"],
        index=3,
    )
    preset_val = None if preset == "Kustom" else int(preset.replace(".", ""))
    n = st.number_input(
        "Jumlah simulasi (titik)",
        min_value=10_000,
        max_value=MAX_SIMULATIONS,
        value=preset_val or 1_000_000,
        step=10_000,
        disabled=preset_val is not None,
        help="Rentang 10.000 – 100.000.000 percobaan.",
    )
    if preset_val is not None:
        n = preset_val
    use_all = st.toggle(
        "Gunakan semua core CPU", value=False,
        help=f"Otomatis memakai seluruh {CPU} core logis yang terdeteksi.",
    )
    workers = st.slider(
        "Jumlah worker (core)", 1, max(2, CPU),
        max(2, CPU) if use_all else (min(max(2, CPU), 4) if CPU > 1 else 2),
        disabled=use_all,
        help=f"Terdeteksi {CPU} core logis di mesin ini.",
    )
    if use_all:
        workers = CPU
    seed = st.number_input("Seed acak", 0, 2**31 - 1, 42, help="Seed sama → hasil Serial & Parallel identik.")
    include_startup = st.toggle(
        "Hitung waktu startup proses", value=True,
        help="ON: waktu pembuatan proses worker ikut dihitung (realistis). "
             "OFF: hanya waktu komputasi murni.",
    )
    do_scaling = st.toggle(
        "Benchmark skalabilitas", value=False,
        help="Jalankan Parallel dengan 1, 2, 4, … hingga semua worker tersedia untuk melihat kurva speedup (lebih lama).",
    )
    show_pts = st.slider("Titik pada visualisasi", 1_000, 20_000, 6_000, 1_000)
    # ---- estimasi waktu & peringatan jumlah simulasi besar
    est_serial, est_total = estimate_seconds(int(n), int(workers), do_scaling)
    st.caption(f"⏳ Perkiraan kasar: Serial ≈ {fmt_time(est_serial)}, "
               f"seluruh proses ≈ {fmt_time(est_total)}")
    if n >= DANGER_N:
        st.error(f"⚠️ {n:,} simulasi sangat besar. Proses bisa memakan waktu lama dan membuat "
                 "CPU penuh. Jangan menutup tab selama berjalan; laptop sebaiknya dicolok ke listrik.")
    elif n >= WARN_N:
        st.warning(f"⚠️ {n:,} simulasi cukup besar — proses mungkin butuh waktu lebih lama.")
    if do_scaling and est_total > 60:
        st.warning(f"Benchmark skalabilitas menjalankan beberapa putaran; perkiraan total "
                   f"≈ {fmt_time(est_total)}. Kurangi jumlah simulasi jika terlalu lama.")
    run = st.button("▶ Jalankan Simulasi", type="primary", width="stretch")
    st.caption(f"💻 {CPU} core logis tersedia")

# ---------- Eksekusi ----------
if run:
    with st.status("Menjalankan simulasi…", expanded=True) as status:
        st.write(f"Serial — {n:,} titik, 1 proses…")
        bar = st.progress(0.0)
        serial = run_serial(int(n), int(seed), progress=lambda f: bar.progress(f))
        bar.empty()
        st.write(f"✓ Serial selesai: {serial.seconds:.3f}s")

        st.write(f"Parallel — {workers} worker…")
        bar = st.progress(0.0)
        try:
            par = run_parallel(int(n), workers, int(seed), include_startup,
                               progress=lambda f: bar.progress(f))
        except Exception as e:  # BrokenProcessPool dll.
            status.update(label="Parallel gagal", state="error")
            st.error(f"Proses parallel gagal: {type(e).__name__}: {e}")
            st.info("Coba jalankan dengan: `python -m streamlit run app.py`, "
                    "kurangi jumlah worker, atau tutup aplikasi berat lain (memori habis).")
            st.stop()
        bar.empty()
        st.write(f"✓ Parallel selesai: {par.seconds:.3f}s")

        scaling = None
        if do_scaling:
            ladder = worker_ladder(max(2, CPU))
            times = []
            for w in ladder:
                if w == 1:
                    times.append(serial.seconds)  # 1 worker = baseline Serial
                    continue
                st.write(f"Benchmark {w} worker…")
                try:
                    r = run_parallel(int(n), w, int(seed), include_startup)
                except Exception as e:
                    st.error(f"Benchmark {w} worker gagal: {type(e).__name__}: {e}")
                    break
                times.append(r.seconds)
            ladder = ladder[: len(times)]
            scaling = (ladder, times, [serial.seconds / t for t in times])
        status.update(label="Simulasi selesai ✅", state="complete", expanded=False)

    x, y, inside = sample_points(min(show_pts, int(n)), int(seed))
    st.session_state["res"] = dict(
        serial=serial, par=par, scaling=scaling, pts=(x, y, inside), include_startup=include_startup
    )

res = st.session_state.get("res")

if not res:
    st.info("Atur parameter di sidebar, lalu klik **▶ Jalankan Simulasi**. "
            "Di layar kecil, buka sidebar lewat ikon ›  di kiri atas.")
    st.stop()

serial, par = res["serial"], res["par"]
speedup = serial.seconds / par.seconds if par.seconds > 0 else float("inf")
efficiency = speedup / par.workers * 100

# ---------- Metrik ----------
c1, c2, c3 = st.columns(3)
c1.metric("Estimasi π", f"{par.pi:.6f}", f"error {par.error:.2e}", delta_color="off")
c2.metric("π sebenarnya", f"{math.pi:.6f}")
c3.metric("Jumlah simulasi", f"{par.n:,}")

c4, c5, c6, c7 = st.columns(4)
c4.metric("⏱ Serial", f"{serial.seconds:.3f} s")
c5.metric(f"⚡ Parallel ({par.workers} worker)", f"{par.seconds:.3f} s")
c6.metric("🚀 Speedup", f"{speedup:.2f}×",
          "lebih cepat" if speedup > 1 else "lebih lambat", delta_color="normal" if speedup > 1 else "inverse")
c7.metric("Efisiensi", f"{efficiency:.0f}%", help="Speedup ÷ jumlah worker. 100% = skala sempurna.")

if serial.inside == par.inside:
    st.success(f"Verifikasi: hasil Serial & Parallel identik ({par.inside:,} titik di dalam lingkaran).")
else:
    st.warning("Hasil Serial dan Parallel berbeda — seharusnya identik untuk seed yang sama.")

st.caption(f"🔎 Bukti eksekusi: Serial memakai **{serial.processes_used}** proses, "
           f"Parallel memakai **{par.processes_used}** proses berbeda "
           f"(PID: {', '.join(str(p) for p in sorted(par.pids)[:12])}"
           f"{'…' if par.processes_used > 12 else ''}).")

if speedup < 1:
    st.caption("ℹ️ Parallel lebih lambat? Overhead membuat proses & mengirim data bisa melebihi "
               "keuntungannya pada jumlah simulasi kecil. Coba naikkan jumlah simulasi.")

# ---------- Grafik ----------
st.divider()
left, right = st.columns(2)
with left:
    st.subheader("Visualisasi titik")
    x, y, inside = res["pts"]
    st.pyplot(scatter_plot(x, y, inside, par.pi), width="stretch")
with right:
    st.subheader("Performa")
    st.pyplot(time_bar(serial.seconds, par.seconds, par.workers), width="stretch")

st.divider()
st.subheader("Speedup")
sl, sr = st.columns(2)
with sl:
    st.pyplot(speedup_bar(speedup, par.workers), width="stretch")
with sr:
    if res["scaling"]:
        ws, ts, sp = res["scaling"]
        st.pyplot(scaling_plot(ws, sp), width="stretch")
    else:
        st.info("Aktifkan **Benchmark skalabilitas** di sidebar untuk melihat kurva speedup "
                "pada 1, 2, 4, … hingga semua worker.")

if res["scaling"]:
    st.subheader("Skalabilitas")
    ws, ts, sp = res["scaling"]
    cl, cr = st.columns([1, 1])
    with cl:
        st.pyplot(scaling_time_plot(ws, ts), width="stretch")
    with cr:
        st.dataframe(
            {"Worker": ws, "Waktu (s)": [round(t, 3) for t in ts],
             "Speedup (×)": [round(s, 2) for s in sp],
             "Efisiensi (%)": [round(s / w * 100) for w, s in zip(ws, sp)]},
            hide_index=True, width="stretch",
        )
        st.caption("Baris 1 worker = baseline Serial.")

with st.expander("Bagaimana cara kerjanya?"):
    st.markdown(
        """
- Titik acak `(x, y)` dibuat di persegi `[0,1]×[0,1]`. Titik dengan `x²+y² ≤ 1` jatuh di dalam seperempat lingkaran.
- Rasio titik di dalam terhadap total ≈ π/4, sehingga **π ≈ 4 × (di dalam / total)**.
- Simulasi dipecah menjadi potongan 250.000 titik dengan seed independen (`SeedSequence.spawn`).
  **Serial** memprosesnya berurutan, **Parallel** membagikannya ke `ProcessPoolExecutor`.
- Karena potongan & seed sama, kedua mode menghasilkan estimasi yang persis sama — hanya waktunya yang berbeda.
"""
    )
