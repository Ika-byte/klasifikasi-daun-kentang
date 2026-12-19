# Aplikasi Streamlit Klasifikasi Penyakit Daun Kentang

## Isi folder
- `app.py`: antarmuka aplikasi Streamlit dan proses prediksi.
- `style.css`: seluruh tema tampilan (warna, font, animasi). Ubah warna di bagian `:root` dan kelas `.k-early`, `.k-late`, `.k-healthy`.
- `.streamlit/config.toml`: tema dasar Streamlit (warna slider, toggle, dan sejenisnya).
- `requirements.txt`: daftar dependensi Python.
- `best_model.keras`: salin model hasil ekspor notebook ke folder ini.
- `model_config.json`: salin konfigurasi model hasil ekspor notebook ke folder ini.

## Menyiapkan file model dari Google Colab
Notebook Anda menyimpan model dan konfigurasi pada:
`/content/drive/MyDrive/final_project_ml_kentang/app/`

Salin dari folder tersebut:
- `best_model.keras`
- `model_config.json`

Letakkan keduanya sejajar dengan `app.py` dan `requirements.txt`.

## Menjalankan di komputer
Disarankan menggunakan Python 3.10 atau 3.11.

Buka terminal pada folder ini, lalu jalankan:

```bash
python -m venv .venv
```

Windows:
```bash
.venv\Scripts\activate
```

macOS/Linux:
```bash
source .venv/bin/activate
```

Install dependensi:
```bash
pip install -r requirements.txt
```

Jalankan aplikasi:
```bash
streamlit run app.py
```

Browser biasanya terbuka otomatis pada alamat lokal yang ditampilkan terminal.

## Catatan penting
Aplikasi membaca `class_names`, `img_size`, dan `use_clahe` dari `model_config.json`.
Dengan demikian, preprocessing CLAHE mengikuti konfigurasi model yang diekspor notebook.
Notebook Anda harus sudah menjalankan sel ekspor model (sel terakhir) agar kedua file model tersedia.

## Catatan tampilan
- Font (Fraunces dan Figtree) dimuat dari Google Fonts, jadi perlu internet saat pertama dibuka. Tanpa internet, aplikasi memakai font cadangan sistem.
- Teks pada kotak unggah ("Tarik dan lepas...", "Pilih file") diganti ke Bahasa Indonesia lewat CSS. Bila versi Streamlit diganti dan teks kembali ke bahasa Inggris, selektor di `style.css` bagian `stFileUploaderDropzone` perlu disesuaikan.
- Animasi otomatis dinonaktifkan bagi pengguna yang mengaktifkan "reduce motion" di perangkatnya.
- Logika model, preprocessing (resize dan CLAHE), dan format `model_config.json` tidak berubah.
