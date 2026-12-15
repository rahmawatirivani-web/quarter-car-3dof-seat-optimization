# Pemodelan dan Optimasi Dinamika Non-Linier Quarter-Car 3-DOF

Repositori ini berisi kode sumber simulasi Python, grafik hasil analisis, dan dokumen laporan proyek akhir mata kuliah **Fisika Komputasi** — Program Studi Fisika, FPMIPA, Universitas Pendidikan Indonesia (2026).

## Anggota Kelompok 8
* Aulia Shinta Pratama
* Refy Hidayanti
* Rivani Rahmawati
* Zahrina Salsabila

## Ringkasan Proyek
Proyek ini memodelkan sistem suspensi vertikal kendaraan menggunakan pendekatan ***quarter-car* tiga derajat kebebasan (3-DOF) non-linier** yang mencakup fenomena *tire lift-off* (roda terangkat dari aspal) dan *suspension bump stop* (gaya pegas kubik pembatas suspensi). Sistem persamaan diferensial biasa (*state-space*) diselesaikan secara numerik menggunakan metode adaptif **Runge-Kutta Orde 4/5 (RK45)** melalui pustaka `SciPy`.

### Temuan Utama (Kecepatan Uji 40 km/jam)
* **Konfigurasi Optimum:** Kekakuan jok $k_3 = 4.000\text{ N/m}$ dan koefisien redaman $c_3 = 600\text{ N}\cdot\text{s/m}$.
* **Reduksi Puncak Kejutan:** Memangkas puncak percepatan sasis ($12{,}31\text{ m/s}^2$) sebesar **71,5%** sehingga penumpang hanya menerima $3{,}50\text{ m/s}^2$.
* **Peningkatan Kenyamanan (ISO 2631-1):** Menurunkan percepatan efektif ($a_{\text{rms}}$) sebesar **31,0%** dari $1{,}97\text{ m/s}^2$ (*baseline*) menjadi $1{,}36\text{ m/s}^2$.
* **Validasi Numerik & Fisis:** Galat relatif gabungan di bawah **0,03%** ($\text{rtol} = 10^{-6}$, $N_t = 2.000$), sistem stabil asimtotik menuju titik kesetimbangan $(0,0)$, dan mendisipasikan **99,80%** energi tumbukan dalam 2 detik.

## Artikel & Dokumentasi Tambahan
* **Artikel Penjelasan (Medium):** [Baca Artikel Lengkap Kelompok 8 di Medium]([TEMPEL_LINK_MEDIUM_KALIAN_DI_SINI](https://medium.com/@rahmawatirivani/pemodelan-dan-optimasi-dinamika-non-linier-quarter-car-3-dof-untuk-isolasi-kejutan-jok-penumpang-630ce12ff063))
## Pustaka Python yang Digunakan
* `numpy`
* `scipy`
* `matplotlib`
