# ANN Backpropagation: Prediksi CO (UCI Air Quality)

Aplikasi desktop (CustomTkinter) untuk memprediksi `CO(GT)` dengan ANN Backpropagation
yang dibangun dari awal memakai NumPy, divalidasi terhadap perhitungan Excel.

> Status: **skeleton**. Modul di `src/` belum berisi implementasi.

## Jadwal

| Target | Pekerjaan |
|---|---|
| 30 Des 2026 | `src/core/` dan unit test |
| 5 Jan 2027 | `manual_ann.xlsx` sinkron dengan Python |
| 10 Jan 2027 | GUI |
| 13 Jan 2027 | Integrasi dan bug fix |
| 16 Jan 2027 | Laporan PDF dan PPT |
| **18 Jan 2027** | **Batas kumpul: PDF, PPT, link Drive open access** |
| **21 Jan 2027** | **Presentasi offline** |

Tanggal selain dua yang tebal adalah target internal usulan.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python -m src.main
pytest
```

## Dataset

Unduh UCI Air Quality, simpan sebagai `data/raw/AirQualityUCI.csv`.

- Parsing: `sep=";"`, `decimal=","`, nilai `-200` = missing
- Fitur (urutan tetap): `PT08.S1(CO)`, `C6H6(GT)`, `NOx(GT)`, `NO2(GT)`
- Target: `CO(GT)`
- Drop baris missing pada 5 kolom di atas, split kronologis 80/20
- Min-max di-fit hanya pada data train

## Struktur

```
data/{raw,processed}/   dataset asli dan hasil preprocessing
src/core/               activations, network, optimizers, metrics
src/data/               loader, preprocessing, scaler
src/gui/                app, panel parameter, plot loss, prediksi
validation/             bobot awal, sampel 5 baris, generator dan file Excel
tests/                  kecocokan Python vs Excel (toleransi 1e-9)
docs/                   PRD, arsitektur, laporan
```

## Kontrak matematika

`X (N×4)`, `W1 (4×h)`, `b1 (1×h)`, `W2 (h×1)`, `b2 (1×1)`. Default `h = 3`, validasi `N = 5`.

```
z1 = X·W1 + b1            a1 = sigmoid(z1)
y_hat = a1·W2 + b2                              (output linear)
L  = 1/(2N) · Σ(y_hat − y)²
delta2 = y_hat − y
dW2 = a1ᵀ·delta2 / N      db2 = mean(delta2)
delta1 = (delta2·W2ᵀ) ⊙ a1 ⊙ (1 − a1)
dW1 = Xᵀ·delta1 / N       db1 = mean(delta1, axis=0)
```

`X`, `y`, `y_hat` di atas adalah nilai ternormalisasi.

| Optimizer | Update (`g` = gradien, `eps = 1e-8`) |
|---|---|
| SGD | `θ -= lr·g` |
| AdaGrad | `G += g²; θ -= lr·g/(√G + eps)` |
| RMSprop | `v = 0.9v + 0.1g²; θ -= lr·g/(√v + eps)` |
| Adam | `m = 0.9m + 0.1g; v = 0.999v + 0.001g²; θ -= lr·(m/(1−0.9ᵗ))/(√(v/(1−0.999ᵗ)) + eps)` |

State optimizer (`G`, `v`, `m`) mulai dari 0, `t` mulai dari 1.

## Metrik

Dihitung pada skala asli (setelah denormalisasi).

```
MSE  = mean((y − y_hat)²)
MAPE = mean(|y − y_hat| / |y|) × 100    hanya baris dengan |y| > 1e-8
```

Baris dengan `y = 0` dikeluarkan dari MAPE dan jumlahnya dilaporkan.
Jika semua baris nol, hasilnya `N/A`.

## Aturan Excel

- Kerangka digenerate `validation/build_excel.py` (openpyxl); sel hitung berisi rumus hidup
- Tanpa array formula dan tanpa `MMULT`/`TRANSPOSE`
- Feedforward: rumus eksplisit per sel, mis. `=A2*w11 + B2*w21 + C2*w31 + D2*w41 + b1`
- Gradien: `=SUMPRODUCT(kolom_X, kolom_delta)/N`
- MAPE per baris: `=IF(ABS(y)<=1E-8,"",ABS((y-y_hat)/y)*100)`
- MAPE total: `=IFERROR(AVERAGE(range),"N/A")`

Urutan sheet: `01_Normalisasi`, `02_Init_Bobot`, `03_Feedforward`, `04_Error`, `05_Backprop`,
`06a_SGD`, `06b_AdaGrad`, `06c_RMSprop`, `06d_Adam`, `07_Iterasi2_Adam`, `08_Evaluasi`.

## Tim dan branch

| Peran | Folder | Branch |
|---|---|---|
| A: Core ANN | `src/core/` | `feat/core-ann` |
| B: GUI | `src/gui/`, `src/main.py` | `feat/gui` |
| C: Data dan Excel | `src/data/`, `validation/` | `feat/data-excel` |
| D: Dokumentasi/QA | `tests/`, `docs/` | `feat/docs-qa` |

Alur: branch fitur → PR ke `dev` (1 reviewer) → `main` hanya untuk rilis stabil.

## Inisialisasi repo (sekali, oleh satu orang)

Buat repo kosong di GitHub, lalu dari folder ini:

```bash
git init -b main
git add .
git commit -m "chore: initial project skeleton"
git remote add origin <URL_REPO>
git push -u origin main
git switch -c dev
git push -u origin dev
```

Anggota lain:

```bash
git clone <URL_REPO> && cd <NAMA_FOLDER>
git switch dev
git switch -c feat/<peran>
```
