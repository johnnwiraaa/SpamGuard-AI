# SMS Spam Detection: Data Pipeline

Pipeline data untuk klasifikasi spam/bukan spam (`super_sms_dataset.csv`, 67.010 pesan) sebagai
persiapan fine-tuning **DistilRoBERTa** (`distilroberta-base`) dan **DeBERTa-v3-xsmall** (`microsoft/deberta-v3-xsmall`).
Kode di-versioning dengan **Git**, data dengan **DVC**.

Label: `0` = ham (bukan spam), `1` = spam.

- **Petunjuk pemakaian data untuk training:** [DATA_CARD.md](DATA_CARD.md)
- **EDA data bersih:** [notebooks/eda_sms_spam.ipynb](notebooks/eda_sms_spam.ipynb)

## Alur pipeline

```
data/raw/super_sms_dataset.csv  (dilacak DVC)
        │
   [clean]     src/clean.py        → data/processed/sms_clean.csv     reports/clean_report.json
        │
   [validate]  src/validate.py     → reports/validation.json          (gagal = pipeline berhenti)
        │
   [split]     src/split.py        → data/processed/{train,val,test}.csv   reports/split.json
        │
   [profile]   src/profile_data.py → reports/profile.json             (panjang token + cek bias)
```

Parameter ada di [`params.yaml`](params.yaml), stage di [`dvc.yaml`](dvc.yaml), dan hash setiap input/output
tercatat di `dvc.lock`. Jadi setiap commit Git menunjuk ke versi data yang pasti.

## Cleaning

| Langkah | Baris dibuang |
|---|---|
| Teks atau label kosong | 2 |
| Label selain 0/1 | 0 |
| Teks lebih pendek dari `min_length` | 0 |
| Teks sama dengan label berbeda (ambigu) | 0 |
| Duplikat (setelah lowercase + rapikan spasi) | 95 |
| **Hasil akhir** | **66.913** (26.093 spam, 40.820 ham) |

Teks dinormalisasi secukupnya: HTML entity (`&amp;`), Unicode NFKC, karakter rusak (`�`), karakter kontrol, dan spasi berlebih.

**Yang sengaja tidak dilakukan**, karena modelnya transformer:
- Tidak di-lowercase. Kedua tokenizer *cased*, dan HURUF BESAR adalah sinyal spam.
- URL, angka, simbol mata uang, dan emoji tidak dihapus. Ini ciri spam yang penting.
- Tidak ada stemming, penghapusan stopword, atau penghapusan tanda baca. Model pretrained butuh kalimat utuh.

## Split train / val / test (80/10/10)

| Split | Baris | Rasio spam |
|---|---|---|
| train | 53.531 | 0,390 |
| val | 6.691 | 0,390 |
| test | 6.691 | 0,390 |

- **Stratified:** proporsi spam sama di semua split.
- **Group-aware (anti-leakage):** pesan yang hanya beda angka atau tanda baca (misalnya template spam
  `"Your OTP is 1234"` vs `"Your OTP is 9876"`) dianggap satu grup dan selalu masuk split yang sama.
  Ada 1.825 baris dalam grup seperti ini. Tanpa cara ini, model bisa "menghafal" template dari train
  dan skor di test jadi terlalu tinggi. Stage `split` gagal kalau ada grup yang bocor.
- `val` dipakai untuk early stopping dan pemilihan hyperparameter. `test` hanya dipakai sekali di akhir.

## Profil untuk model (`reports/profile.json`)

| | DistilRoBERTa | DeBERTa-v3-xsmall |
|---|---|---|
| Median token | 25 | 25 |
| p99 token | 85 | 81 |
| Terpotong di `max_length=128` | 0,18% | 0,16% |
| Pesan berisi token `[UNK]` | 0% | 0% |

→ Pakai **`max_length=128`** untuk kedua model. Kalau parameter diubah dan lebih dari 1% pesan terpotong, pipeline gagal.

### ⚠️ Shortcut gaya tulisan

Sekitar 22% pesan ditulis **huruf kecil semua tanpa tanda baca**, dan **88% di antaranya spam**.
Di pesan lain hanya 25% yang spam. Kemungkinan besar ini artefak dari sumber dataset yang digabung,
bukan ciri spam yang sesungguhnya. Model bisa belajar "huruf kecil = spam".

Saran untuk tahap training/evaluasi: laporkan metrik **terpisah** untuk subset `lowercase_no_punct` dan subset lainnya
(fungsi `lowercase_no_punct` ada di `src/profile_data.py`), dan uji juga dengan pesan ham yang di-lowercase.

## Cara pakai

File data (CSV) **tidak disimpan di repo ini**. Repo hanya berisi kode pipeline dan "sidik jari" data (file `.dvc` & `dvc.lock`).
Pilih sesuai kebutuhan:

### A. Cuma mau training model → unduh data siap pakai

Unduh `sms-spam-dataset-v1.0.zip` dari halaman
[**Releases**](https://github.com/johnnwiraaa/SpamGuard-AI/releases) (rilis `data-v1.0`), lalu ekstrak.
Isinya `train.csv`, `val.csv`, `test.csv`, `DATA_CARD.md`, dan EDA. Tidak perlu menjalankan pipeline.

```python
from datasets import load_dataset
ds = load_dataset("csv", data_files={"train": "train.csv", "validation": "val.csv", "test": "test.csv"},
                  keep_default_na=False)
id2label = {0: "ham", 1: "spam"}
```

### B. Mau menjalankan ulang pipeline cleaning

Butuh [uv](https://docs.astral.sh/uv/) dan file mentah `super_sms_dataset.csv` (minta ke pemilik repo).

```bash
git clone https://github.com/johnnwiraaa/SpamGuard-AI.git
cd SpamGuard-AI/data-pipeline
uv sync                                    # install dependensi
# taruh super_sms_dataset.csv ke folder data/raw/
uv run dvc repro                           # jalankan clean → validate → split → profile
uv run dvc metrics show                    # ringkasan semua report
uv run pytest                              # unit test
```

Hasilnya muncul di `data/processed/`. Karena seed-nya tetap, hasilnya identik dengan isi zip v1.0.

Untuk membuka EDA: `uv sync --group eda`, lalu buka `notebooks/eda_sms_spam.ipynb`.

## Versioning data

Setiap versi data dicatat lewat commit Git, dan file datanya dibagikan sebagai zip.

| Versi | Tag | Isi |
|---|---|---|
| v1.0 | `data-v1.0` | 66.913 pesan, split 80/10/10 (data asli setelah dibersihkan) |

Cara membuat versi baru (misalnya ada tambahan data):

```bash
# 1. ganti data/raw/super_sms_dataset.csv dengan file baru, lalu:
uv run dvc add data/raw/super_sms_dataset.csv   # catat sidik jari data baru
uv run dvc repro                                # jalankan ulang pipeline

# 2. lihat apa yang berubah dibanding versi sebelumnya
uv run dvc metrics diff data-v1.0
uv run dvc params diff data-v1.0

# 3. simpan versi baru
git add data/raw/super_sms_dataset.csv.dvc dvc.lock reports/ params.yaml
git commit -m "data: dataset v1.1"
git tag -a data-v1.1 -m "Dataset v1.1"
git push origin main data-v1.1

# 4. bagikan zip train/val/test yang baru ke tim
```

Kembali ke versi lama: `git checkout data-v1.0`, lalu taruh file mentah versi tersebut di `data/raw/` dan jalankan `uv run dvc repro`.

## Penyimpanan data

Repo ini **tidak memakai remote DVC** (penyimpanan data di cloud), jadi `dvc pull` dan `dvc push` tidak dipakai.
Data hasil olahan dibagikan sebagai zip di [Releases](https://github.com/johnnwiraaa/SpamGuard-AI/releases), sedangkan file mentah disimpan oleh penanggung jawab data.

Kalau nanti butuh penyimpanan data di cloud (misalnya supaya `dvc pull` bisa dipakai), pilihan gratis yang umum:
- **DagsHub**: `uv run dvc remote add -d origin https://dagshub.com/<user>/<repo>.dvc`
- **Google Drive**: `uv run dvc remote add -d gdrive gdrive://<folder-id>` (perlu `uv add dvc-gdrive`)
