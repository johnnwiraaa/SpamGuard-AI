# SpamGuard AI · DistilRoBERTa

Untuk integrasi Streamlit, ikuti langkah 1–3. Model berjalan di CPU tanpa dataset atau training ulang. [experiment1.ipynb](./experiment1.ipynb) berisi eksperimen lengkap untuk SMS berbahasa Inggris.

## 1. Buat environment di laptop sendiri

Buka **Anaconda Prompt** di folder utama repo `SpamGuard-AI`. Jalankan perintah berikut satu per satu. Jika environment sudah ada, lewati perintah `conda create`.

```bat
cd experiments\distilroberta
conda create -n distil-roberta --override-channels -c conda-forge python=3.11 pip -y
conda activate distil-roberta
python -m pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python -m pip check
python -c "import sys, torch, transformers, streamlit; print(sys.executable, torch.__version__, transformers.__version__, streamlit.__version__)"
```

Saat membuka terminal baru, aktifkan lagi environment dan masuk ke folder eksperimen. Untuk instalasi Axel di flashdisk gunakan `conda activate E:\DeepLearning\envs\distil-roberta`.

## 2. Siapkan model hasil fine-tuning

Minta arsip **`distilroberta-spamguard-v1.zip`** kepada Axel. Ekstrak dan pilih folder `distilroberta` di dalamnya. Simpan di luar repo dan pastikan keempat file berikut berada langsung di dalam folder yang sama.

- `model.safetensors` (328.492.280 byte)
- `config.json`
- `tokenizer.json`
- `tokenizer_config.json`

Contoh untuk Windows. Sesuaikan lokasi dengan komputer masing-masing. Variabel ini berlaku di jendela terminal yang sama.

```bat
set "SPAMGUARD_MODEL_DIR=D:\Models\distilroberta"
certutil -hashfile "%SPAMGUARD_MODEL_DIR%\model.safetensors" SHA256
```

SHA-256 bobot Experiment 1

```text
1A8CD7A01DC3D154BDE403B91AE7DBF09899618154554E7B603A684542E095FE
```

Jika hasil berbeda, periksa versi model dengan Axel. Instalasi paket tidak menyertakan bobot. Checkpoint dasar `distilbert/distilroberta-base` belum dilatih untuk membedakan spam dan ham.

## 3. Hubungkan ke Streamlit

Untuk uji lokal, simpan contoh ini sebagai `app.py` di sebelah [inference.py](./inference.py). Jika aplikasi berada di root repo, ganti baris impor menjadi `from experiments.distilroberta.inference import load_model, predict_spam`. Gunakan model dari tim dan hindari menyimpan isi SMS pengguna. Model dan tokenizer dimuat sekali melalui [st.cache_resource](https://docs.streamlit.io/develop/api-reference/caching-and-state/st.cache_resource). Restart aplikasi setelah mengganti bobot di lokasi yang sama.

```python
import os
import streamlit as st
from inference import load_model, predict_spam

@st.cache_resource
def get_model(folder):
    return load_model(folder)

folder = os.getenv("SPAMGUARD_MODEL_DIR")
if not folder:
    st.error("Atur SPAMGUARD_MODEL_DIR sebelum menjalankan aplikasi.")
    st.stop()

try:
    model, tokenizer = get_model(folder)
except (OSError, ValueError):
    st.error("Periksa folder dan versi model SpamGuard.")
    st.stop()

st.title("SpamGuard AI")
text = st.text_area("Masukkan SMS berbahasa Inggris")
if st.button("Periksa"):
    if text.strip():
        result = predict_spam(text, model, tokenizer)
        st.write("Prediksi", result["label"].upper())
        st.write(f"Skor spam {result['spam_probability']:.2%}")
    else:
        st.warning("Masukkan satu pesan SMS.")
```

Untuk mengecek model tanpa antarmuka, jalankan perintah ini dari folder eksperimen setelah langkah 2. Hasil yang diharapkan adalah `ham`.

```bat
python -c "import os; from inference import load_model, predict_spam; m,t = load_model(os.environ['SPAMGUARD_MODEL_DIR']); print(predict_spam('Can you bring the notes to class tomorrow?', m, t)['label'])"
```

Dari folder tempat menyimpan `app.py`, jalankan perintah berikut.

```bat
python -m streamlit run app.py
```

| Input untuk uji cepat | Hasil yang diharapkan |
| --- | --- |
| Can you bring the notes to class tomorrow? | HAM |
| Congratulations! You won a free prize. Reply WIN now to claim it. | SPAM |
| Kosong atau hanya spasi | Peringatan input kosong |

`predict_spam` mengembalikan `label`, `confidence`, `spam_probability`, dan `ham_probability`. Kelas 0 adalah ham, kelas 1 spam. Model memprediksi spam saat skor spam ≥ 0,5. Skor satu pesan tidak menjamin kebenaran prediksi. Pertahankan kapitalisasi, angka, URL dan tanda baca. Model dapat berubah prediksi saat kapitalisasi berubah dan hanya membaca hingga 128 token.

## Opsional · Jalankan ulang eksperimen GPU

Untuk mereplikasi training, gunakan environment Python 3.11 terpisah dengan GPU NVIDIA dan driver yang kompatibel. Dari folder eksperimen, gunakan [PyTorch CUDA 12.6](https://pytorch.org/get-started/previous-versions/) sebagai pengganti instalasi CPU di langkah 1.

```bat
conda create -n distil-roberta-train --override-channels -c conda-forge python=3.11 pip -y
conda activate distil-roberta-train
python -m pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/cu126
python -m pip install -r requirements-train.txt
python -m pip check
python -c "import torch; print(torch.cuda.is_available())"
python -m ipykernel install --user --name distil-roberta-train --display-name "distil-roberta-train"
```

1. Pastikan hasil pengecekan CUDA adalah `True`. Pilih kernel `distil-roberta-train` di VS Code.
2. Ambil dataset v1.0 dari [Releases](https://github.com/johnnwiraaa/SpamGuard-AI/releases). Arahkan `data_path` ke folder berisi `train.csv`, `val.csv`, dan `test.csv`. Pertahankan pembagian aslinya.
3. Sesuaikan `HF_HOME`, `checkpoint_path`, dan `model_path` di sel awal serta sel pemuatan ulang. Gunakan folder keluaran terpisah dari model yang dipakai aplikasi.
4. Notebook memakai `local_files_only=True`. Pada komputer baru, jalankan sel pertama lalu unduh [checkpoint dasar](https://huggingface.co/distilbert/distilroberta-base) satu kali ke cache yang sama melalui sel sementara berikut.

```python
from huggingface_hub import snapshot_download
snapshot_download(pretrained_model, allow_patterns=["*.json", "merges.txt", "model.safetensors"])
```

5. Jalankan sel berikutnya secara berurutan. Pilih checkpoint berdasarkan F1 spam validasi, lalu gunakan test hanya untuk evaluasi akhir.

Versi paket utama mengikuti environment Experiment 1. Streamlit dan ipywidgets merupakan tambahan untuk aplikasi dan tampilan notebook. Simpan data, cache, checkpoint, dan bobot di luar Git.
