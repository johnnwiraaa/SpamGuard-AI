# SpamGuard AI · DeBERTa-v3-xsmall

`inference.py` memakai antarmuka yang sama seperti eksperimen DistilRoBERTa. Fungsi `load_model(path)` mengembalikan model dan tokenizer. Fungsi `predict_spam(text, model, tokenizer)` mengembalikan `label`, `confidence`, `spam_probability`, dan `ham_probability`. Inferensi berjalan di CPU dan membaca hingga 128 token.

## Siapkan model

Ekstrak arsip `deberta-v3-xsmall-spamguard-v1.zip` ke luar checkout Git. Folder `deberta_v3_xsmall` di dalam arsip memuat bobot, konfigurasi, dan tokenizer SentencePiece. Di PowerShell yang dipakai untuk menjalankan aplikasi, arahkan variabel ini ke folder model hasil ekstrak.

```powershell
$env:SPAMGUARD_DEBERTA_MODEL_DIR = 'D:\Models\deberta_v3_xsmall'
Get-FileHash -Algorithm SHA256 "$env:SPAMGUARD_DEBERTA_MODEL_DIR\model.safetensors"
```

SHA-256 bobot epoch 2 adalah `09fd721e7b0fff933c6f0bf941386dcb767af3fc3fdf171c10127d3e667b7d1f`. DistilRoBERTa tetap memakai variabel `SPAMGUARD_MODEL_DIR`.

## Pasang dependensi inferensi

Dari root repo, aktifkan environment Streamlit yang dipakai tim. Untuk environment baru di Windows, pasang PyTorch CPU terlebih dahulu.

```powershell
python -m pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r experiments/deberta_v3_xsmall/requirements.txt
```

## Panggil dari Streamlit

Contoh ini untuk aplikasi yang dijalankan dari root repo. Beri alias pada fungsi DeBERTa jika aplikasi juga mengimpor fungsi DistilRoBERTa.

```python
import os
import streamlit as st

from experiments.deberta_v3_xsmall.inference import (
    load_model as load_deberta_model,
    predict_spam as predict_deberta_spam,
)

@st.cache_resource
def get_deberta(model_dir):
    return load_deberta_model(model_dir)

with st.form("deberta-check"):
    sms = st.text_area("Masukkan satu SMS berbahasa Inggris")
    submitted = st.form_submit_button("Periksa SMS")

if submitted:
    model_dir = os.getenv("SPAMGUARD_DEBERTA_MODEL_DIR")
    if not sms.strip():
        st.warning("Masukkan isi SMS terlebih dahulu.")
    elif not model_dir:
        st.error("Atur SPAMGUARD_DEBERTA_MODEL_DIR ke folder model.")
    else:
        try:
            model, tokenizer = get_deberta(model_dir)
            result = predict_deberta_spam(sms, model, tokenizer)
        except (OSError, ValueError):
            st.error("Periksa lokasi dan versi file model DeBERTa.")
        else:
            st.write(f"Prediksi: {result['label'].upper()}")
            st.write(f"Skor spam: {result['spam_probability']:.2%}")
```

## Training dan evaluasi

Buka [notebook evaluasi DeBERTa](DeBERTa-evaluasi-Colab.ipynb) untuk melihat tabel metrik, grafik, dan confusion matrix langsung di GitHub.

Buat environment training terpisah dan pasang `requirements-train.txt`. Untuk training di GPU, pasang build PyTorch CUDA yang cocok dengan perangkat. Siapkan tiga CSV SMS Spam Dataset v1.0 dan arahkan `--data-dir` ke foldernya. [GitHub Releases](https://github.com/johnnwiraaa/SpamGuard-AI/releases)

```powershell
python -m pip install -r experiments/deberta_v3_xsmall/requirements-train.txt
python experiments/deberta_v3_xsmall/train.py train --data-dir "D:\path\to\dataset" --model-dir models/deberta-retrained --run-dir runs/deberta --epochs 3 --batch-size 16 --bf16
python experiments/deberta_v3_xsmall/train.py evaluate --data-dir "D:\path\to\dataset" --model-dir models/deberta-retrained --run-dir runs/deberta --metrics-file runs/deberta/test.json
```

Pakai `--bf16` untuk mengulang konfigurasi training asli jika GPU mendukungnya. Model terbaik dipilih dari epoch 2 dengan F1 validation 99,40%. Precision, recall, dan F1 spam pada test masing-masing 99,31%, 99,08%, dan 99,19%. Split bawaan masih memuat beberapa varian template antar-split. [Laporan evaluasi](reports/evaluation.json)

Perintah `train` mencetak durasi, checkpoint terbaik, dan tabel metrik per epoch, lalu menyimpan `training_history.png` di folder `reports/` dalam `--run-dir`. Kolom `train_loss_log` memperkirakan loss per epoch dari interval logging Trainer.

Perintah `evaluate` mencetak tabel validation dan test, classification report per kelas, serta jumlah false positive dan false negative. Plot `confusion_matrix.png` disimpan di folder laporan yang sama. Kamu bisa menjalankannya dengan checkpoint yang sudah ada melalui `--model-dir`. Jika `--run-dir` juga berisi `checkpoints/trainer_state.json` dari run yang sama, laporan training ikut ditampilkan.
