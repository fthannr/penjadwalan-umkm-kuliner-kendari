# Aplikasi Streamlit: Penjadwalan UMKM Kuliner Kendari saat Pemadaman Listrik

Isi folder: `app.py` (antarmuka), `inti.py` (logika yang sama dengan notebook), `requirements.txt`, folder `model/`.

## 1. Siapkan berkas model (dari notebook Anda)
Jalankan notebook sampai sel 12. Salin empat berkas dari folder `output/` ke folder `model/`:
`model_nb.pkl`, `model_rf.pkl`, `konfigurasi.json`, `aturan.json`.
Sel 12 juga mencetak baris `scikit-learn==x.y.z`. **Ganti** baris `scikit-learn==GANTI_DENGAN_VERSI_DARI_NOTEBOOK`
di `requirements.txt` dengan baris itu. Versi yang berbeda antara pelatihan dan aplikasi bisa membuat model gagal dimuat.
Selama baris itu belum diganti, instalasi sengaja gagal.

## 2. (Opsional) Uji di komputer sendiri
```
pip install -r requirements.txt
streamlit run app.py
```
Coba beberapa masukan, termasuk pemadaman yang melewati tengah malam, dan ubah nilai CF di bagian "Lihat/ubah aturan".

## 3. Terbitkan agar bisa dicoba orang lain (Streamlit Community Cloud)
1. Buat repositori GitHub, unggah semua berkas (termasuk `model/` dan `requirements.txt`), lakukan commit.
2. Buka share.streamlit.io, masuk dengan akun GitHub, pilih **New app**, pilih repositori, cabang (biasanya `main`), dan berkas utama `app.py`, lalu **Deploy**.
3. Anda mendapat alamat `https://<nama>.streamlit.app`. Pakai alamat itu untuk kode QR di poster dan README.
4. Setiap perubahan yang Anda push ke GitHub otomatis tampil di aplikasi.

## Catatan penting
- **Aplikasi tidur** bila 12 jam tanpa pengunjung (dokumentasi resmi Streamlit). Buka alamatnya beberapa menit sebelum demo.
- **Siapkan cadangan lokal** (`streamlit run app.py` di laptop) jika internet ruang presentasi bermasalah.
- Repositori mungkin dapat dilihat publik. **Jangan mengunggah data pribadi.** Data sintetis boleh, asalkan dinyatakan sintetis.
- Batas sumber daya layanan gratis dapat berubah tanpa pemberitahuan. Model Anda kecil sehingga seharusnya aman.
- Cantumkan di README repositori: asal data (UMKM sintetis dengan bantuan AI, log pemadaman dari pemberitaan), mode label, dan pernyataan penggunaan AI.

## Seluruh alur lewat browser (tanpa memasang apa pun)
1. **Colab** (browser): jalankan notebook, lalu unduh empat berkas dari `output/` lewat panel Files.
2. **GitHub** (browser): buat repositori baru, **Add file > Upload files**, seret semua berkas (termasuk `model/`). Unggah lewat browser dibatasi sekitar 25 MB per berkas;
   notebook menyimpan model dengan `compress=3` agar muat. Bila `model_rf.pkl` tetap lebih besar, kurangi `n_estimators` di notebook lalu latih ulang.
3. **share.streamlit.io** (browser): New app, pilih repositori, `app.py`, Deploy.

Alternatif tanpa GitHub: Hugging Face Spaces (pilih Streamlit, unggah berkas lewat tab Files). Cara ini belum saya uji, dan tampilan formulirnya dapat berubah.
Satu syarat tetap berlaku: `requirements.txt` harus berisi versi scikit-learn yang sama dengan yang dicetak notebook.
