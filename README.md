# Prediksi Skor Pertandingan Liga Primer Inggris (EPL)

Aplikasi Streamlit ini menggunakan **28 fitur pra-pertandingan** untuk memperkirakan skor dan peluang tiga hasil pertandingan EPL. Model utama XGBoost memprediksi kemenangan tuan rumah (H), seri (D), atau kemenangan tim tamu (A). Dua model regresi memperkirakan jumlah gol masing-masing tim.

Versi ini mempertahankan 21 fitur awal dan menambahkan **7 fitur** yang mengukur kekuatan tim dengan Elo, performa selama 20 laga, serta hasil kandang dan tandang selama 12 laga. Semua fitur berasal dari riwayat pertandingan yang sama.

## Menjalankan aplikasi

Gunakan Python 3.12 untuk mengikuti lingkungan pengujian proyek. Buka terminal di folder yang berisi `app.py`, lalu jalankan perintah berikut.

```bash
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Instalasi dependensi cukup dilakukan sekali per lingkungan Python. Saat pertama kali dijalankan, aplikasi memerlukan internet jika berkas data belum tersedia. Tunggu hingga data dan model siap, lalu buka alamat lokal yang ditampilkan Streamlit.

1. Buka **Prediksi Pertandingan** dan pilih dua tim berbeda.
2. Klik **Prediksi Skor Pertandingan** untuk melihat skor, peluang H/D/A, kontribusi fitur melalui SHAP, dan statistik kedua tim.
3. Buka **Statistik Tim & Klasemen Liga** untuk membandingkan performa kandang dan tandang per musim.
4. Buka **Tentang Sistem & Model** untuk memeriksa jumlah laga serta hasil evaluasi. Menu **Kuesioner Usabilitas** menampung penilaian pengguna.

> **Batas data** — Konfigurasi penelitian mencakup musim 2016/17 hingga 2025/26. Pilihan tim mengikuti musim terakhir yang berhasil dimuat. Periksa tanggal terakhir di bilah samping sebelum menafsirkan simulasi. Pertandingan setelah tanggal itu belum memengaruhi prediksi.

## Struktur proyek

| Berkas | Peran |
|---|---|
| [app.py](app.py) | Menampilkan empat menu aplikasi dan menjalankan prediksi. |
| [requirements.txt](requirements.txt) | Mendata pustaka Python yang diperlukan. |
| [data_utils.py](data_utils.py) | Membaca, membersihkan, dan memvalidasi data per musim. |
| [features.py](features.py) | Menyusun 28 fitur untuk pelatihan dan simulasi. |
| [models.py](models.py) | Melatih dan mengevaluasi model, memilih skor, serta menghitung kontribusi SHAP. |
| [standings.py](standings.py) | Menghitung klasemen dan statistik tiap tim. |
| [sheets_utils.py](sheets_utils.py) | Membaca dan menyimpan respons kuesioner melalui Google Sheets. |

## Data pertandingan

Untuk setiap musim, [data_utils.py](data_utils.py) memeriksa CSV lokal di folder `data/`, kemudian mencoba [Football-Data.co.uk](https://www.football-data.co.uk/englandm.php) dan [DataHub](https://datahub.io/football/english-premier-league). Contoh nama berkas lokal adalah `data/season-2526.csv`.

Satu musim lengkap memuat 380 pertandingan, 20 tim, dan 38 pertandingan per tim. Aplikasi memeriksa jumlah tersebut serta rentang tanggal. Jika sebagian musim gagal dimuat, aplikasi memberi tahu pengguna dan memakai musim yang lolos pemeriksaan. Jika tidak ada data EPL yang valid, aplikasi menghentikan prediksi.

Untuk mereplikasi penelitian, pertahankan `DEFAULT_SEASONS` dan pastikan aplikasi memuat **10 musim atau 3.800 pertandingan**.

## Daftar 28 fitur

[features.py](features.py) mengurutkan laga secara kronologis dan menghitung fitur sebelum memasukkan hasil laga tersebut ke riwayat. Riwayat dapat melintasi pergantian musim. Jika jumlah laga belum mencapai batas jendela, perhitungan memakai riwayat yang tersedia.

### Tujuh fitur tambahan

Dalam rumus selisih berikut, nilai tim kandang dikurangi nilai tim tandang. Gol bersih berarti gol yang dicetak dikurangi gol yang diterima.

| Fitur | Perhitungan |
|---|---|
| `elo_gap` | Selisih peringkat Elo kedua tim sebelum pertandingan. |
| `elo_total` | Jumlah peringkat Elo kedua tim sebelum pertandingan. |
| `gd_gap` | Selisih rata-rata gol bersih kedua tim dalam 20 laga terakhir masing-masing. |
| `sot_gap` | Selisih rata-rata tembakan tepat sasaran bersih dalam 20 laga terakhir. Untuk setiap tim, tembakan tepat sasaran lawan dikurangkan dari tembakan tepat sasaran tim tersebut. |
| `venue_gap` | Rata-rata gol bersih tuan rumah dalam 12 laga kandang terakhir dikurangi rata-rata gol bersih tim tamu dalam 12 laga tandang terakhir. |
| `home_attack` | Rata-rata gol yang dicetak tuan rumah ditambah rata-rata gol yang masuk ke gawang tim tamu, masing-masing dalam 20 laga terakhir. |
| `away_attack` | Rata-rata gol yang dicetak tim tamu ditambah rata-rata gol yang masuk ke gawang tuan rumah, masing-masing dalam 20 laga terakhir. |

Setiap tim memulai riwayat dengan Elo 1.500. Saat menghitung ekspektasi hasil, model memberi keunggulan 55 poin kepada tuan rumah. Setelah pertandingan, Elo diperbarui dengan faktor K sebesar 24. Dua fitur serangan memakai semua lokasi pertandingan. Hanya `venue_gap` yang memisahkan riwayat menurut lokasi.

### Dua puluh satu fitur awal

Sembilan ukuran berikut dihitung untuk masing-masing tim dari lima laga terakhir sehingga menghasilkan **18 fitur**. Awalan `home_` dan `away_` menunjukkan peran tim pada laga yang akan diprediksi.

| Ukuran | Tuan rumah | Tim tamu |
|---|---|---|
| Rata-rata gol dicetak | `home_form_gf` | `away_form_gf` |
| Rata-rata kebobolan | `home_form_ga` | `away_form_ga` |
| Rata-rata poin per laga | `home_form_points` | `away_form_points` |
| Rata-rata tembakan | `home_form_shots` | `away_form_shots` |
| Rata-rata tembakan tepat sasaran | `home_form_sot` | `away_form_sot` |
| Rata-rata tembakan lawan | `home_form_shots_faced` | `away_form_shots_faced` |
| Rata-rata tembakan tepat sasaran lawan | `home_form_sot_faced` | `away_form_sot_faced` |
| Proporsi tembakan sendiri yang tepat sasaran | `home_form_shot_accuracy` | `away_form_shot_accuracy` |
| Proporsi tembakan lawan yang tepat sasaran | `home_form_def_pressure` | `away_form_def_pressure` |

**Tiga fitur pertemuan langsung** menggunakan seluruh pertemuan sebelumnya di dalam dataset, termasuk saat posisi kandang dan tandang terbalik.

| Fitur | Perhitungan |
|---|---|
| `h2h_matches` | Jumlah pertemuan kedua tim. |
| `h2h_home_win_rate` | Proporsi kemenangan tim yang saat ini menjadi tuan rumah. |
| `h2h_avg_goal_diff` | Rata-rata selisih gol dari sudut pandang tim yang saat ini menjadi tuan rumah. |

## Cara membaca prediksi

[models.py](models.py) membandingkan XGBoost, Random Forest, dan Logistic Regression untuk klasifikasi. XGBoost dan Random Forest juga memprediksi jumlah gol. Aplikasi menggunakan XGBoost untuk simulasi pertandingan.

- **Probabilitas dan keputusan.** Grafik menampilkan probabilitas asli model. Saat memilih hasil pertandingan, aplikasi mengalikan peluang seri dengan bobot hasil validasi. Karena itu, aplikasi bisa memilih seri meski batang D lebih rendah daripada H atau A.
- **Skor akhir.** Dua regresor XGBoost dengan tujuan Poisson memperkirakan rata-rata gol tuan rumah dan tim tamu. Aplikasi memilih pasangan skor dengan peluang tertinggi yang sesuai dengan keputusan H/D/A, dengan asumsi jumlah gol kedua tim saling independen.
- **Penjelasan SHAP.** Nilai positif mendukung kelas hasil yang dipilih dan nilai negatif mengurangi dukungan terhadapnya. SHAP menjelaskan keluaran klasifikasi sebelum pembobotan seri. Besarnya kontribusi tidak menunjukkan jumlah gol.

## Pelatihan dan evaluasi

Aplikasi memakai 3.230 laga pertama (85%) untuk pelatihan dan 570 laga terakhir (15%) untuk pengujian. Pemisahan mengikuti urutan pertandingan sehingga laga pada tanggal yang sama dapat masuk ke dua bagian. Riwayat fitur diperbarui setelah setiap laga, termasuk selama pengujian.

Untuk memilih bobot seri, setiap model dilatih pada 2.584 laga pertama dan divalidasi pada 646 laga berikutnya. Bobot dari 1,0 hingga 1,6 diuji dengan kenaikan 0,1. Model memilih bobot dengan jumlah akurasi dan F1 makro tertinggi. Median untuk mengisi fitur kosong dihitung dari bagian latih pada setiap tahap.

Setelah evaluasi selesai, aplikasi melatih ulang model klasifikasi dan kedua regresor XGBoost dengan seluruh riwayat yang tersedia untuk simulasi berikutnya.

### Hasil pada 570 laga uji

| Model | Akurasi H/D/A | Presisi makro | Recall makro | F1 makro |
|---|---:|---:|---:|---:|
| XGBoost | 49,47% | 44,13% | 44,75% | 43,60% |
| Random Forest | 49,12% | 44,15% | 44,40% | 43,30% |
| Logistic Regression | 46,32% | 42,98% | 42,79% | 42,63% |

| Model | RMSE | MAE | Skor persis |
|---|---:|---:|---:|
| XGBoost | 1,119 | 0,895 | 68 dari 570 (11,93%) |
| Random Forest | 1,128 | 0,901 | 64 dari 570 (11,23%) |

Akurasi H/D/A mengukur ketepatan hasil menang, seri, atau kalah. Skor persis mengharuskan jumlah gol kedua tim benar. Contohnya, prediksi 2–1 untuk hasil aktual 1–0 benar untuk kelas H, tetapi salah untuk skor persis. RMSE dan MAE mengukur galat estimasi gol sebelum pemilihan skor.

Lihat [EVALUASI.md](EVALUASI.md) untuk parameter dan perbandingan dengan versi awal. Hasil dapat berubah jika data atau versi pustaka berbeda.

## Pengujian otomatis

Kedua pengujian bersifat opsional. Jalankan dari folder proyek setelah memasang dependensi. Streamlit tidak perlu dibuka terlebih dahulu.

```bash
python check.py
python test_ui.py
```

| Skrip | Pemeriksaan |
|---|---|
| [check.py](check.py) | Memeriksa 3.800 laga, 28 fitur, pembagian 3.230/570, konsistensi fitur laga terakhir, jumlah probabilitas, dan kesesuaian skor dengan kelas hasil. Skrip juga mencetak metrik dan contoh prediksi. |
| [test_ui.py](test_ui.py) | Menggunakan Streamlit AppTest untuk membuka aplikasi, menekan tombol prediksi, memeriksa tampilan skor, dan memastikan sedikitnya dua tabel muncul di menu Tentang Sistem & Model. |

Setiap skrip mencetak `OK` di akhir jika semua pemeriksaan lulus. Jika `check.py` berhenti pada pemeriksaan jumlah laga, periksa musim yang gagal dimuat dan berkas CSV di folder `data/`.

## Kuesioner usabilitas dan Google Sheets

Kuesioner System Usability Scale (SUS) terdiri dari 10 pernyataan dengan pilihan 1–5. Untuk butir ganjil, skor kontribusi adalah jawaban dikurangi 1. Untuk butir genap, skor kontribusi adalah 5 dikurangi jawaban. Jumlah kontribusi dikalikan 2,5 untuk memperoleh skor SUS pada skala 0–100.

[Pengelola Google Sheets](sheets_utils.py) menyimpan respons ke Google Sheets jika terkonfigurasi. Jika konfigurasi belum tersedia atau penulisan gagal, aplikasi mencoba menyimpan jawaban ke `usability_responses.csv`. Pada layanan hosting dengan penyimpanan sementara, berkas lokal dapat hilang saat aplikasi dijalankan ulang.

### Konfigurasi Google Sheets opsional

1. Buat spreadsheet dan salin ID dari URL dokumen.
2. Di [Google Cloud Console](https://console.cloud.google.com/), aktifkan Google Sheets API dan Google Drive API untuk proyek yang digunakan.
3. Buat akun layanan dan unduh kunci JSON. Bagikan spreadsheet kepada alamat `client_email` akun layanan dengan akses Editor.
4. Isi `.streamlit/secrets.toml` mengikuti contoh di bagian awal `sheets_utils.py`. Masukkan ID spreadsheet pada bagian `[gsheets]` dan kredensial akun pada bagian `[gcp_service_account]`.
5. Pada Streamlit Community Cloud, masukkan konfigurasi melalui **Settings → Secrets**. Periksa lokasi penyimpanan yang ditampilkan di halaman kuesioner.

Simpan kunci JSON, `.streamlit/secrets.toml`, respons kuesioner, dan cache model di luar repositori publik.
