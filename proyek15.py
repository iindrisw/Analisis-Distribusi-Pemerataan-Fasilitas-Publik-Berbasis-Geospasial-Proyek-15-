"""Proyek 15 - Public Facility Distribution Analysis (GeoPandas + Plotly).
DATA SINTETIS: seluruh data dibangkitkan acak untuk demonstrasi. Bukan kondisi aktual.
Jalankan:  python proyek15.py          -> data, hasil, 5 HTML + dashboard.html
           python proyek15.py --dash   -> Dash app (filter dengan callback)
Ganti data sintetis dengan data nyata: lihat fungsi muat_data() & README.md."""
import json, sys, os
import numpy as np, pandas as pd, geopandas as gpd
import plotly.express as px
from shapely.geometry import box

KATEGORI = ["Kesehatan", "Pendidikan", "Ibadah", "Olahraga", "Taman", "Pemerintahan"]
os.makedirs("data/raw", exist_ok=True)
os.makedirs("data/processed", exist_ok=True)
os.makedirs("output", exist_ok=True)

# ---------- 1. Data sintetis (ganti dengan data nyata bila ada) ----------
def buat_data_sintetis(seed=42, n=1200):
    rng = np.random.default_rng(seed)
    x0, y0, step, k = 107.00, -6.50, 0.02, 6          # grid 6x6 = 36 wilayah fiktif
    rows = []
    for i in range(k):
        for j in range(k):
            rows.append(dict(
                kode_wilayah=f"W{i}{j:02d}",
                nama_wilayah=f"Wilayah {chr(65+i)}{j+1}",
                jumlah_penduduk=int(rng.integers(5_000, 60_000)),
                geometry=box(x0 + j * step, y0 + i * step, x0 + (j + 1) * step, y0 + (i + 1) * step)
            ))
    w = gpd.GeoDataFrame(rows, crs="EPSG:4326")
    w.to_file("data/raw/wilayah.geojson", driver="GeoJSON")

    # bobot sebaran per kategori berbeda (sebagian kategori terpusat) agar pemerataan bisa dibandingkan
    cx, cy = x0 + k * step / 2, y0 + k * step / 2
    recs = []
    for kat, conc in zip(KATEGORI, [0.5, 0.3, 0.2, 1.2, 1.0, 1.5]):
        m = n // len(KATEGORI)
        lon = rng.normal(cx, k * step * conc / 2.5, m)
        lat = rng.normal(cy, k * step * conc / 2.5, m)
        cap = rng.integers(20, 500, m)
        recs.append(pd.DataFrame(dict(
            nama=[f"{kat} {i}" for i in range(m)],
            kategori=kat,
            latitude=lat,
            longitude=lon,
            kapasitas=cap
        )))
    df = pd.concat(recs, ignore_index=True)

    kotor = df.sample(15, random_state=1).copy()       # sisipkan data kotor
    kotor.loc[kotor.index[:5], "latitude"] = np.nan
    kotor.loc[kotor.index[5:8], "longitude"] = 999
    kotor.loc[kotor.index[8:10], "kapasitas"] = -5
    df = pd.concat([df, kotor, df.sample(10, random_state=2)], ignore_index=True)  # + duplikat
    df.to_csv("data/raw/fasilitas.csv", index=False)
    return df, w

def muat_data():
    if not os.path.exists("data/raw/fasilitas.csv"):
        return buat_data_sintetis()
    return pd.read_csv("data/raw/fasilitas.csv"), gpd.read_file("data/raw/wilayah.geojson")

# ---------- 2. Cleaning + CRS ----------
def bersihkan(df, w):
    log = {"baris_awal": len(df)}
    for c in ["latitude", "longitude", "kapasitas"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df = df.dropna(subset=["latitude", "longitude", "kapasitas", "kategori"]).drop_duplicates()
    df = df[df.latitude.between(-90, 90) & df.longitude.between(-180, 180) & (df.kapasitas > 0)]
    df["kategori"] = df.kategori.astype(str).str.strip().str.title()
    if w.crs is None:
        raise ValueError("CRS wilayah tidak diketahui")
    w = w.to_crs(4326)
    w["kode_wilayah"] = w.kode_wilayah.astype(str)
    g = gpd.GeoDataFrame(df, geometry=gpd.points_from_xy(df.longitude, df.latitude), crs="EPSG:4326")
    j = gpd.sjoin(g, w[["kode_wilayah", "geometry"]], how="left", predicate="within")
    log["di_luar_wilayah"] = int(j.kode_wilayah.isna().sum())
    j = j.dropna(subset=["kode_wilayah"]).drop(columns="index_right")
    j = j[~j.index.duplicated()]
    log["baris_bersih"] = len(j)
    utm = w.estimate_utm_crs()
    w["luas_km2"] = w.to_crs(utm).area / 1e6
    return j, w, log

# ---------- 3. Analisis ----------
def gini(x):
    x = np.sort(np.asarray(x, float))
    n = len(x)
    return 0.0 if x.sum() == 0 else float((2 * np.arange(1, n + 1) - n - 1) @ x / (n * x.sum()))

def peta_stat(j, w, kat=None):
    d = j if not kat or kat == "Semua" else j[j.kategori == kat]
    s = d.groupby("kode_wilayah").agg(jumlah=("nama", "size"), kapasitas=("kapasitas", "sum")).reset_index()
    p = w.merge(s, on="kode_wilayah", how="left")
    p[["jumlah", "kapasitas"]] = p[["jumlah", "kapasitas"]].fillna(0)   # data sintetis: cakupan lengkap
    p["per_km2"] = p.jumlah / p.luas_km2
    p["per_1000"] = p.jumlah / p.jumlah_penduduk.where(p.jumlah_penduduk > 0) * 1000
    return p

def pemerataan(j, w):
    r = []
    for k in KATEGORI:
        p = peta_stat(j, w, k)
        r.append(dict(
            kategori=k,
            jumlah=int(p.jumlah.sum()),
            gini_per_1000=gini(p.per_1000),
            cv_per_1000=p.per_1000.std() / p.per_1000.mean(),
            wilayah_tanpa_fasilitas=int((p.jumlah == 0).sum())
        ))
    return pd.DataFrame(r).sort_values("gini_per_1000")

# ---------- 4. Visualisasi ----------
def figs(j, w, kat="Semua"):
    d = j if kat == "Semua" else j[j.kategori == kat]
    p = peta_stat(j, w, kat)
    gj = json.loads(p.to_json())
    c = dict(lat=float(w.geometry.centroid.y.mean()), lon=float(w.geometry.centroid.x.mean()))

    f1 = px.scatter_map(
        d, lat="latitude", lon="longitude", color="kategori", hover_name="nama",
        hover_data=["kapasitas"], center=c, zoom=11, opacity=0.75,
        map_style="open-street-map", title="Sebaran Fasilitas (Data Sintetis)"
    )
    f1.update_layout(height=420, margin=dict(l=10, r=10, t=45, b=10))

    f2 = px.choropleth_map(
        p, geojson=gj, locations="kode_wilayah", featureidkey="properties.kode_wilayah",
        color="per_1000", hover_name="nama_wilayah", hover_data=["jumlah", "per_km2"],
        center=c, zoom=11, opacity=0.72, color_continuous_scale="YlOrRd",
        map_style="open-street-map", labels={"per_1000": "Fasilitas / 1000 pddk"},
        title="Fasilitas per 1000 Penduduk"
    )
    f2.update_layout(height=420, margin=dict(l=10, r=10, t=45, b=10))

    ag = d.groupby(["kategori", "kode_wilayah"]).size().reset_index(name="jumlah")
    ag = ag.merge(w[["kode_wilayah", "nama_wilayah"]], on="kode_wilayah")
    f3 = px.sunburst(ag, path=["kategori", "nama_wilayah"], values="jumlah", title="Kategori -> Wilayah")
    f3.update_layout(height=400, margin=dict(l=10, r=10, t=45, b=10))

    f4 = px.bar(
        p.sort_values("per_1000", ascending=False), x="nama_wilayah", y="per_1000",
        labels={"per_1000": "Fasilitas / 1000 pddk", "nama_wilayah": "Wilayah"},
        title="Rasio per Wilayah"
    )
    f4.update_layout(height=400, margin=dict(l=10, r=10, t=45, b=30), xaxis_tickangle=-35)

    f5 = px.pie(
        j.groupby("kategori").size().reset_index(name="jumlah"),
        names="kategori", values="jumlah", hole=0.35,
        title="Komposisi Kategori (Seluruh Data)"
    )
    f5.update_layout(height=400, margin=dict(l=10, r=10, t=45, b=10))

    kpi = dict(
        jumlah=int(len(d)),
        per_km2=len(d) / w.luas_km2.sum(),
        per_1000=len(d) / w.jumlah_penduduk.sum() * 1000
    )
    return [f1, f2, f3, f4, f5], kpi, p

# ---------- 5. Dash (filter kategori, KPI & grafik via callback) ----------
def jalankan_dash(j, w):
    from dash import Dash, dcc, html, Input, Output

    app = Dash(__name__)
    card_style = {
        "backgroundColor": "#ffffff",
        "border": "1px solid #e2e8f0",
        "borderRadius": "10px",
        "padding": "16px",
        "boxShadow": "0 1px 3px rgba(0,0,0,0.05)",
    }
    kpi_box = {
        "flex": "1",
        "minWidth": "180px",
        "backgroundColor": "#f8fafc",
        "border": "1px solid #e2e8f0",
        "borderRadius": "8px",
        "padding": "12px 16px",
    }

    app.layout = html.Div(
        style={"backgroundColor": "#f1f5f9", "minHeight": "100vh", "padding": "24px", "fontFamily": "system-ui, sans-serif"},
        children=[
            html.Div(
                style={**card_style, "maxWidth": "1280px", "margin": "0 auto 18px auto"},
                children=[
                    html.Div(
                        style={"display": "flex", "justifyContent": "space-between", "alignItems": "center", "flexWrap": "wrap", "gap": "12px"},
                        children=[
                            html.Div([
                                html.H2("Pemerataan Fasilitas Publik", style={"margin": "0 0 4px 0", "color": "#0f172a"}),
                                html.Div("Data sintetis untuk simulasi analisis geospasial — bukan kondisi aktual.", style={"fontSize": "13px", "color": "#475569"}),
                            ]),
                            html.Span("DATA SINTETIS", style={"backgroundColor": "#fef3c7", "color": "#92400e", "padding": "4px 10px", "borderRadius": "999px", "fontSize": "12px", "fontWeight": "700"}),
                        ],
                    ),
                    html.Div(style={"marginTop": "14px", "maxWidth": "340px"}, children=[
                        html.Label("Filter Kategori", style={"fontSize": "13px", "fontWeight": "600", "color": "#334155", "display": "block", "marginBottom": "6px"}),
                        dcc.Dropdown(["Semua"] + KATEGORI, "Semua", id="kat", clearable=False),
                    ]),
                    html.Div(id="kpi", style={"display": "flex", "gap": "14px", "flexWrap": "wrap", "marginTop": "16px"}),
                ],
            ),
            html.Div(
                style={"maxWidth": "1280px", "margin": "0 auto", "display": "grid", "gridTemplateColumns": "repeat(auto-fit, minmax(480px, 1fr))", "gap": "16px"},
                children=[
                    html.Div(dcc.Graph(id="g0"), style=card_style),
                    html.Div(dcc.Graph(id="g1"), style=card_style),
                    html.Div(dcc.Graph(id="g2"), style=card_style),
                    html.Div(dcc.Graph(id="g3"), style=card_style),
                    html.Div(dcc.Graph(id="g4"), style={**card_style, "gridColumn": "1 / -1"}),
                ],
            ),
        ],
    )

    @app.callback(
        [Output("kpi", "children")] + [Output(f"g{i}", "figure") for i in range(5)],
        Input("kat", "value"),
    )
    def upd(kat):
        fs, k, _ = figs(j, w, kat)
        t = [
            html.Div(style=kpi_box, children=[
                html.Div("Jumlah Fasilitas", style={"fontSize": "12px", "color": "#64748b"}),
                html.Div(f"{k['jumlah']}", style={"fontSize": "22px", "fontWeight": "700", "color": "#0f172a"}),
            ]),
            html.Div(style=kpi_box, children=[
                html.Div("Fasilitas / km²", style={"fontSize": "12px", "color": "#64748b"}),
                html.Div(f"{k['per_km2']:.2f}", style={"fontSize": "22px", "fontWeight": "700", "color": "#0f172a"}),
            ]),
            html.Div(style=kpi_box, children=[
                html.Div("Per 1000 Penduduk", style={"fontSize": "12px", "color": "#64748b"}),
                html.Div(f"{k['per_1000']:.2f}", style={"fontSize": "22px", "fontWeight": "700", "color": "#0f172a"}),
            ]),
        ]
        return [t] + fs

    app.run(debug=False)

if __name__ == "__main__":
    df, w = muat_data()
    j, w, log = bersihkan(df, w)
    print("Log cleaning:", log, "| CRS:", w.crs)
    fs, kpi, p = figs(j, w)
    for i, f in enumerate(fs, 1):
        f.write_html(f"output/visualisasi_{i}.html", include_plotlyjs=True)
    pm = pemerataan(j, w)
    print(pm.round(3).to_string(index=False))
    pm.to_csv("data/processed/pemerataan_kategori.csv", index=False)
    j.drop(columns="geometry").to_csv("data/processed/fasilitas_bersih.csv", index=False)
    p.to_file("data/processed/hasil_analisis.geojson", driver="GeoJSON")
    p.drop(columns="geometry").to_csv("data/processed/hasil_analisis.csv", index=False)
    print("KPI:", kpi)
    if "--dash" in sys.argv:
        jalankan_dash(j, w)