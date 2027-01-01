# 🎯 Monte Carlo π — Serial vs Parallel

Aplikasi web (Streamlit) untuk mengestimasi nilai **π** dengan metode Monte Carlo dan
membandingkan waktu eksekusi **Serial (1 proses)** vs **Parallel (`ProcessPoolExecutor`)**.

## Fitur
- Jumlah simulasi 10.000 – **100.000.000** (preset atau kustom)
- Pilih jumlah worker/core, atau aktifkan **Gunakan semua core CPU** (otomatis)
- Hasil: estimasi π, error, waktu Serial & Parallel, speedup, efisiensi
- Bukti eksekusi: jumlah proses (PID) berbeda yang benar-benar bekerja
- Grafik perbandingan waktu, grafik speedup (vs ideal), dan visualisasi titik di dalam/luar lingkaran
- Benchmark skalabilitas: 1, 2, 4, … hingga semua worker tersedia, lengkap dengan grafik waktu,
  kurva speedup, dan tabel efisiensi
- Estimasi waktu & peringatan otomatis untuk jumlah simulasi besar (≥ 20 juta) serta progress bar
- Tanpa database; semua dihitung lokal

## Struktur
```
monte-carlo-pi/
├── app.py            # UI Streamlit
├── simulation.py     # logika Monte Carlo (serial & parallel)
├── plots.py          # grafik Matplotlib
├── requirements.txt
└── .streamlit/config.toml   # tema gelap
```

## Instalasi
Butuh Python 3.9+.

```bash
cd monte-carlo-pi
python -m venv .venv

# macOS / Linux
source .venv/bin/activate
# Windows (PowerShell)
.venv\Scripts\Activate.ps1

pip install -r requirements.txt
```

## Menjalankan
```bash
python -m streamlit run app.py
```
Buka `http://localhost:8501` (biasanya terbuka otomatis).

## Tips membaca hasil
- Pada jumlah simulasi kecil (≤ 100.000), Parallel bisa **lebih lambat** karena overhead
  membuat proses. Coba 5–10 juta titik untuk melihat speedup nyata.
- Matikan "Hitung waktu startup proses" untuk melihat waktu komputasi murni.
- Simulasi ≥ 20 juta menampilkan peringatan, ≥ 50 juta peringatan keras. Waktu pada sidebar adalah
  perkiraan kasar hasil kalibrasi singkat di mesin Anda.
- Di Windows jumlah worker dibatasi 61 (batas `ProcessPoolExecutor`).
- Speedup maksimum dibatasi jumlah **core fisik**; worker melebihi itu jarang menambah kecepatan.
- Seed sama → Serial dan Parallel menghasilkan estimasi π yang identik (ada pesan verifikasi).

## Catatan teknis
Fungsi worker (`count_inside`) ada di level modul `simulation.py` agar kompatibel dengan metode
`spawn` multiprocessing di Windows/macOS. Setiap potongan 250.000 titik memakai
`numpy.random.SeedSequence.spawn` sehingga aliran acak independen dan hasil reproducible.
