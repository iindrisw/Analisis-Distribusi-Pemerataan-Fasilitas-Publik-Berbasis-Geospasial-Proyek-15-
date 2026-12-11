# Proyek 15 - Public Facility Distribution Analysis
**Data sintetis** (label wajib). Jangan menyimpulkan kondisi aktual dari hasilnya.

## Menjalankan
    pip install -r requirements.txt
    python proyek15.py          # cleaning, analisis, ekspor, 5 HTML di output/
    python proyek15.py --dash   # dashboard Dash (filter kategori -> KPI + 5 grafik)

## Memakai data nyata
Letakkan `data/raw/fasilitas.csv` (nama, kategori, latitude, longitude, kapasitas) dan
`data/raw/wilayah.geojson` (kode_wilayah, nama_wilayah, jumlah_penduduk). Sumber: BPS, OSM, Ina-Geoportal,
WorldPop. Catat tanggal akses & lisensi.

## Metode
1. Cleaning: numerik, NaN, duplikat, rentang koordinat, kapasitas > 0, titik di luar wilayah dibuang (dilaporkan).
2. CRS: EPSG:4326; luas wilayah dihitung di UTM lokal (`estimate_utm_crs`).
3. Spatial join `within`; agregasi per wilayah & kategori.
4. KPI: jumlah; fasilitas/km²; fasilitas per 1000 penduduk.
5. Pemerataan per kategori: Gini & CV dari rasio per 1000 penduduk antarwilayah, jumlah wilayah tanpa fasilitas.

## Kerangka laporan (isi setelah menjalankan)
- Insight (min. 5): bandingkan Gini tiap kategori; wilayah rasio tertinggi/terendah; beda pola jumlah vs rasio;
  wilayah kosong per kategori; kapasitas vs jumlah.
- Bias (min. 2): titik pada batas polygon tidak masuk `within`; rasio per penduduk mengabaikan
  mobilitas lintas wilayah; fasilitas dihitung setara tanpa bobot kapasitas/ukuran; data sintetis.
- Rekomendasi: validasi dengan data nyata, tambah analisis buffer/jarak, bobot kapasitas.