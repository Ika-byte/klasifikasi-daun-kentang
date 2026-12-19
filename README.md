# 🥔 Klasifikasi Penyakit Daun Kentang — Ruang Periksa

![Python](https://img.shields.io/badge/Python-3.11%20%7C%203.14-2e7d4f?style=for-the-badge&logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-Community%20Cloud-1b5e3a?style=for-the-badge&logo=streamlit&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-Keras%20CNN-2e7d4f?style=for-the-badge&logo=tensorflow&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-Headless-1b5e3a?style=for-the-badge&logo=opencv&logoColor=white)
![Status](https://img.shields.io/badge/Status-Live%20Demo-success?style=for-the-badge)

**Ruang Periksa** adalah aplikasi web berbasis **Streamlit** dan **Deep Learning (CNN)** yang dirancang untuk membantu mengidentifikasi kondisi kesehatan daun kentang secara cepat dari sebuah foto. Aplikasi ini mengklasifikasikan daun ke dalam tiga kategori utama: **Early Blight**, **Late Blight**, dan **Healthy**, lengkap dengan tingkat keyakinan (*confidence score*), visualisasi *preprocessing*, serta edukasi dan saran perawatan awal.

> 🔗 **Demo Aplikasi Langsung:**  
> 👉 [https://klasifikasi-daun-kentang-ika2026.streamlit.app](https://klasifikasi-daun-kentang-ika2026.streamlit.app)

---

## 📋 Daftar Isi

1. [Latar Belakang & Tujuan](#-latar-belakang--tujuan)
2. [Fitur Utama](#-fitur-utama)
3. [Kelas Penyakit yang Dikenali](#-kelas-penyakit-yang-dikenali)
4. [Alur Kerja Aplikasi](#-alur-kerja-aplikasi)
5. [Struktur Proyek](#-struktur-proyek)
6. [Teknologi yang Digunakan](#-teknologi-yang-digunakan)
7. [Cara Menjalankan Secara Lokal](#-cara-menjalankan-secara-lokal)
8. [Panduan Penggunaan & Format Konfigurasi](#-panduan-penggunaan--format-konfigurasi)
9. [Tips Pengambilan Foto](#-tips-pengambilan-foto)
10. [Deployment ke Streamlit Community Cloud](#-deployment-ke-streamlit-community-cloud)
11. [Troubleshooting Umum](#-troubleshooting-umum)
12. [Batasan & Disclaimer](#-batasan--disclaimer)
13. [Lisensi & Kontribusi](#-lisensi--kontribusi)

---

## 🎯 Latar Belakang & Tujuan

Penyakit daun pada tanaman kentang seperti *Early Blight* dan *Late Blight* dapat menurunkan hasil panen secara drastis jika tidak dikenali dan ditangani sejak dini. Aplikasi ini hadir sebagai alat bantu visual berbasis kecerdasan buatan yang mudah digunakan untuk:
- Mengenali **3 kondisi daun kentang** (*Early blight*, *Late blight*, dan *Healthy*) dari foto.
- Memberikan **tingkat keyakinan prediksi** agar pengguna tahu kapan harus berhati-hati terhadap hasil yang meragukan.
- Menyediakan **informasi edukatif dan saran perawatan awal** dalam satu antarmuka yang bersih dan ramah pengguna.

---

## ✨ Fitur Utama

- **Klasifikasi Real-Time berbasis Deep Learning:** Prediksi cepat menggunakan model CNN berformat `.keras` atau `.h5`.
- **Panel Pengaturan Model di Sidebar (*Ruang Periksa*):**
  - Unggah file model (`.keras` / `.h5`) secara langsung tanpa perlu mengubah kode.
  - Unggah file `model_config.json` (opsional) untuk menyesuaikan parameter input dan nama kelas.
  - Indikator status model aktif (**Model Siap** / **Config Diunggah**).
- **Ambang Peringatan Keyakinan (*Confidence Threshold*):** Slider interaktif (default **70%**) untuk memberi peringatan ketika keyakinan model berada di bawah batas aman.
- **Visualisasi Preprocessing:** *Toggle* untuk menampilkan foto daun setelah diproses sebelum dimasukkan ke model.
- **4 Tab Navigasi Terstruktur:**
  - **Klasifikasi:** Area unggah foto daun, hasil prediksi, probabilitas per kelas, dan saran awal.
  - **Kenali Penyakit:** Penjelasan gejala visual dan penanganan awal untuk tiap kondisi daun.
  - **Cara Kerja:** Gambaran alur dari foto mentah hingga keluarnya prediksi model.
  - **Tentang:** Tujuan aplikasi, batasan model, tips foto yang baik, serta penampil isi `model_config.json`.

---

## 🌿 Kelas Penyakit yang Dikenali

| Kelas | Kondisi | Ciri Visual Umum | Saran Awal |
| :--- | :--- | :--- | :--- |
| **Early Blight** | Bercak daun awal (*Alternaria solani*) | Bercak cokelat tua melingkar konsentris seperti pola target, sering dimulai dari daun bawah. | Pangkas daun yang terinfeksi parah, jaga jarak tanam & sirkulasi udara, hindari menyiram daun secara langsung. |
| **Late Blight** | Hawar daun (*Phytophthora infestans*) | Bercak gelap kebasahan yang cepat meluas di tepi/tengah daun, kadang disertai lapisan jamur putih di sisi bawah saat lembap. | Segera isolasi/buang bagian tanaman yang terinfeksi agar tidak menyebar cepat dan pantau kelembapan kebun. |
| **Healthy** | Daun sehat | Warna hijau segar dan merata tanpa bercak nekrosis atau lesi basah. | Pertahankan pola penyiraman teratur, pemupukan berimbang, dan pemantauan rutin. |

---

## 🔄 Alur Kerja Aplikasi

```text
[ Unggah Foto Daun ]
         │
         ▼
[ Preprocessing Gambar ]  ──► Resize ke ukuran input model (mis. 224×224), konversi warna, & normalisasi
         │
         ▼
[ Inferensi Model CNN ]   ──► Memproses array gambar menggunakan model (.keras / .h5)
         │
         ▼
[ Evaluasi Ambang Batas ] ──► Membandingkan skor tertinggi dengan Ambang Peringatan (%)
         │
         ▼
[ Hasil & Rekomendasi ]   ──► Menampilkan kelas prediksi, tingkat keyakinan, & saran perawatan awal
