# SMS Spam Dataset (versi bersih) v1.0

Dataset untuk klasifikasi SMS **spam / bukan spam**. Sudah dibersihkan dan dibagi, jadi siap langsung dipakai untuk fine-tuning.
Pipeline lengkap: https://github.com/sinvicted/sms-spam-data-pipeline

## Isi

| File | Baris | Rasio spam | Dipakai untuk |
|---|---|---|---|
| `train.csv` | 53.531 | 39,0% | training |
| `val.csv` | 6.691 | 39,0% | early stopping & tuning hyperparameter |
| `test.csv` | 6.691 | 39,0% | evaluasi akhir (pakai **sekali** saja) |

Kolom:
- `text`: isi SMS
- `label`: `0` = ham (bukan spam), `1` = spam

```python
id2label = {0: "ham", 1: "spam"}
label2id = {"ham": 0, "spam": 1}
```

## Cara memuat

```python
from datasets import load_dataset
ds = load_dataset("csv", data_files={"train": "train.csv", "validation": "val.csv", "test": "test.csv"},
                  keep_default_na=False)
```

Pakai `keep_default_na=False` supaya SMS seperti "NA" atau "null" tidak terbaca sebagai nilai kosong.

## Rekomendasi untuk model

- **`max_length=128`** untuk `distilroberta-base` maupun `microsoft/deberta-v3-xsmall`.
  Dengan batas ini hanya sekitar 0,2% pesan yang terpotong. Median panjang pesan sekitar 25 token.
- **Jangan bersihkan teksnya lagi.** Jangan lowercase dan jangan hapus URL, angka, atau tanda baca.
  Kedua tokenizer membedakan huruf besar/kecil, dan ciri-ciri itu adalah sinyal spam.
- Kelas tidak seimbang (39% spam). Laporkan **F1, precision, dan recall untuk kelas spam**, jangan hanya akurasi.
- **Semua anggota tim pakai split yang sama ini**, jangan membuat split sendiri, supaya hasil antar model bisa dibandingkan.

## Yang sudah dilakukan

1. Buang baris dengan teks/label kosong (2 baris)
2. Normalisasi teks: HTML entity (`&amp;`), Unicode NFKC, karakter rusak, karakter kontrol, spasi berlebih
3. Buang duplikat (95 baris)
4. Split 80/10/10, stratified dan **anti-leakage**: pesan yang hanya beda angka/tanda baca
   (template spam yang sama) selalu masuk split yang sama, jadi skor test tidak terlalu optimistis.

Total: 67.010 → 66.913 baris (26.093 spam, 40.820 ham).

## ⚠️ Perhatian: shortcut gaya tulisan

Sekitar **22%** pesan ditulis huruf kecil semua tanpa tanda baca, dan **88%** di antaranya spam.
Di pesan lainnya hanya sekitar 25% yang spam. Ini kemungkinan artefak dari penggabungan beberapa sumber data,
jadi model bisa belajar "huruf kecil = spam" alih-alih isi pesannya.

Saran: laporkan metrik test **terpisah** untuk dua kelompok ini:

```python
import pandas as pd
test = pd.read_csv("test.csv", keep_default_na=False)
lower = (test.text == test.text.str.lower()) & ~test.text.str.contains(r"[.,!?']")
# hitung F1 untuk test[lower] dan test[~lower] secara terpisah
```
