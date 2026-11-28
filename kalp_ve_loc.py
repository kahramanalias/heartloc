# =============================================================================
#  İLÇE DÜZEYİ KALP HASTALIĞI ÖLÜMLÜLÜĞÜNDE MEKÂNSAL SIZINTI
#  Spatial Leakage in Ecological Machine Learning — tek hücrelik Colab betiği
#
#  Ne yapar:
#    1) Beş açık veri kaynağını otomatik indirir (CDC / Census / USGS / USDA / CHR)
#    2) 5 haneli FIPS üzerinden birleştirir, sızıntı denetimi yapar
#    3) Rastgele K-katlamalı CV ile mekânsal blok CV'yi aynı modellerde karşılaştırır
#    4) İyimserlik farkını (optimism gap) Friedman + Wilcoxon ile sınar
#    5) Artıklarda Moran's I permütasyon testi yapar
#    6) 7 şekil (600 dpi PNG + PDF) + 5 çizelge (CSV + LaTeX) + zip paketi üretir
#
#  Çalıştır ve bekle. Sonunda /content/sonuclar_paketi.zip iner.
#  Süre: ~15-30 dk (indirme hızına bağlı)
# =============================================================================

# ------------------------------- 0. KURULUM ---------------------------------
import os, sys, io, json, time, zipfile, warnings, hashlib, textwrap
warnings.filterwarnings("ignore")

def _pip(pkgs):
    import subprocess
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", *pkgs],
                   check=False, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

try:
    import shap  # noqa
    HAS_SHAP = True
except Exception:
    _pip(["shap"])
    try:
        import shap  # noqa
        HAS_SHAP = True
    except Exception:
        HAS_SHAP = False

import numpy as np
import pandas as pd
import requests
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from scipy import stats
from sklearn.linear_model import RidgeCV
from sklearn.ensemble import RandomForestRegressor, HistGradientBoostingRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.model_selection import KFold, GroupKFold
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.inspection import permutation_importance, PartialDependenceDisplay
from sklearn.cluster import KMeans
from sklearn.neighbors import NearestNeighbors

RS = 42
np.random.seed(RS)

OUT   = "/content/sonuclar";  os.makedirs(OUT, exist_ok=True)
CACHE = "/content/veri";      os.makedirs(CACHE, exist_ok=True)
FIG   = os.path.join(OUT, "sekiller"); os.makedirs(FIG, exist_ok=True)
TAB   = os.path.join(OUT, "cizelgeler"); os.makedirs(TAB, exist_ok=True)

DPI = 600
plt.rcParams.update({
    "figure.dpi": 110, "savefig.dpi": DPI, "savefig.bbox": "tight",
    "font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9,
    "legend.fontsize": 8, "xtick.labelsize": 8, "ytick.labelsize": 8,
    "axes.grid": True, "grid.alpha": 0.25, "grid.linewidth": 0.5,
    "axes.spines.top": False, "axes.spines.right": False,
    "font.family": "DejaVu Sans",
})

LOG = []
def log(msg):
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True); LOG.append(line)

def savefig(fig, name):
    p_png = os.path.join(FIG, f"{name}.png"); p_pdf = os.path.join(FIG, f"{name}.pdf")
    fig.savefig(p_png, dpi=DPI); fig.savefig(p_pdf)
    plt.close(fig); log(f"  şekil kaydedildi: {name}.png / .pdf ({DPI} dpi)")

def savetab(df, name, caption=""):
    df.to_csv(os.path.join(TAB, f"{name}.csv"), index=False)
    with open(os.path.join(TAB, f"{name}.tex"), "w") as f:
        f.write(df.to_latex(index=False, float_format="%.4f", caption=caption,
                            label=f"tab:{name}", escape=True))
    log(f"  çizelge kaydedildi: {name}.csv / .tex")

log("=" * 78)
log("MEKÂNSAL SIZINTI ANALİZİ — BAŞLIYOR")
log("=" * 78)

# --------------------------- 1. VERİ İNDİRME --------------------------------
SESSION = requests.Session()
SESSION.headers.update({"User-Agent": "Mozilla/5.0 (research; county-health-ml)"})

def fetch(url, dest=None, timeout=120, tries=3, min_bytes=512, sessiz=False):
    """URL'yi indirir, önbelleğe alır, bayt döndürür. Başarısızsa None."""
    if dest:
        p = os.path.join(CACHE, dest)
        if os.path.exists(p) and os.path.getsize(p) > min_bytes:
            return open(p, "rb").read()
    for k in range(tries):
        # önce requests, olmazsa urllib (Colab'da bazı ana bilgisayarlarda
        # requests/urllib3 TLS-proxy sorunu yaşanabiliyor)
        for yol in ("requests", "urllib"):
            try:
                if yol == "requests":
                    r = SESSION.get(url, timeout=timeout)
                    kod, icerik = r.status_code, r.content
                else:
                    import urllib.request
                    rq = urllib.request.Request(
                        url, headers={"User-Agent": "Mozilla/5.0 (research)"})
                    with urllib.request.urlopen(rq, timeout=timeout) as resp:
                        kod, icerik = resp.status, resp.read()
                if kod == 200 and len(icerik) >= min_bytes:
                    if dest:
                        open(os.path.join(CACHE, dest), "wb").write(icerik)
                    return icerik
                if not sessiz:
                    log(f"    [{yol}] HTTP {kod} ({len(icerik)} bayt) — {url[:80]}")
            except Exception as e:
                if not sessiz:
                    log(f"    [{yol}] deneme {k+1}: {type(e).__name__} — {url[:80]}")
        time.sleep(2 + 3 * k)
    return None

def fetch_json_sayfali(base, sayfa=50000, ust_sinir=500000, ek=""):
    """Socrata sayfalama: boş dizi ([]) veri sonu demektir, hata değil."""
    rows, off = [], 0
    while off < ust_sinir:
        b = fetch(f"{base}?$limit={sayfa}&$offset={off}{ek}",
                  dest=None, min_bytes=2, tries=2, sessiz=True)
        if b is None:
            break
        try:
            chunk = json.loads(b)
        except Exception:
            break
        if not chunk:
            break
        rows.extend(chunk)
        off += sayfa
    return rows

def fetch_any(urls, dest=None, **kw):
    for u in urls:
        b = fetch(u, dest=dest, **kw)
        if b is not None:
            log(f"    ✓ {u[:100]}")
            return b, u
    return None, None

KAYNAK_DURUM = {}

# --- 1a. CDC: ilçe düzeyi kalp hastalığı ölüm hızı (Socrata) -----------------
log("1a. CDC kalp hastalığı ölümlülüğü (ilçe, yaşa standardize)...")
CDC_IDS = [("mri7-5jtw", "2022-2024"), ("55yu-xksw", "2019-2021"),
           ("jiwm-ppbh", "2018-2020"), ("i2vk-mgdh", "2013-2015")]
cdc = None
cdc_donem = None
for ds_id, donem in CDC_IDS:
    probe = fetch(f"https://data.cdc.gov/resource/{ds_id}.json?$limit=1",
                  min_bytes=2, tries=2)
    if probe is None:
        continue
    try:
        cols = list(json.loads(probe)[0].keys())
    except Exception:
        continue
    log(f"    {ds_id} ({donem}) sütunlar: {cols}")
    rows = fetch_json_sayfali(f"https://data.cdc.gov/resource/{ds_id}.json")
    if rows:
        cdc = pd.DataFrame(rows)
        cdc_donem = donem
        log(f"    ✓ {ds_id}: {len(cdc):,} ham satır")
        break
if cdc is None:
    raise SystemExit("CDC verisi alınamadı — betik durdu. data.cdc.gov erişimini kontrol et.")

def pick_l(cols, *cands):
    low = {str(c).lower(): c for c in cols}
    for c in cands:
        if c in low:
            return low[c]
    return None

def pick(df, *cands):
    low = {c.lower(): c for c in df.columns}
    for c in cands:
        if c in low:
            return low[c]
    return None

c_geo  = pick(cdc, "geographiclevel", "geolevel")
c_val  = pick(cdc, "data_value", "datavalue", "value")
c_fips = pick(cdc, "locationid", "location_id", "cnty_fips", "countyfips")
c_s1   = pick(cdc, "stratification1", "stratificationcategory1_value")
c_s2   = pick(cdc, "stratification2")
c_lat  = pick(cdc, "y_lat", "latitude", "lat")
c_lon  = pick(cdc, "x_long", "x_lon", "longitude", "lon", "long")
c_st   = pick(cdc, "locationabbr", "stateabbr", "state")
c_name = pick(cdc, "locationdesc", "countyname", "location_desc")
c_topic= pick(cdc, "topic")

m = pd.Series(True, index=cdc.index)
if c_geo:   m &= cdc[c_geo].astype(str).str.lower().eq("county")
if c_s1:    m &= cdc[c_s1].astype(str).str.lower().eq("overall")
if c_s2:    m &= cdc[c_s2].astype(str).str.lower().eq("overall")
if c_topic: m &= cdc[c_topic].astype(str).str.contains("heart", case=False, na=False)
cdc = cdc.loc[m].copy()
log(f"    süzme sonrası (County / Overall / Overall): {len(cdc):,} satır")

y = pd.DataFrame({
    "fips": cdc[c_fips].astype(str).str.extract(r"(\d+)")[0].str.zfill(5),
    "kalp_olum_hizi": pd.to_numeric(cdc[c_val], errors="coerce"),
})
for src, dst in [(c_lat, "lat"), (c_lon, "lon")]:
    if src:
        y[dst] = pd.to_numeric(cdc[src], errors="coerce")
if c_st:   y["eyalet"] = cdc[c_st].astype(str).values
if c_name: y["ilce_ad"] = cdc[c_name].astype(str).values

# bazı sürümlerde koordinat 'geolocation' içinde POINT(lon lat) olarak gelir
if "lat" not in y.columns or y["lat"].isna().all():
    gcol = pick(cdc, "geolocation", "georeference")
    if gcol is not None:
        gg = cdc[gcol].apply(lambda v: v.get("coordinates") if isinstance(v, dict) else None)
        y["lon"] = gg.apply(lambda v: v[0] if isinstance(v, (list, tuple)) else np.nan).values
        y["lat"] = gg.apply(lambda v: v[1] if isinstance(v, (list, tuple)) else np.nan).values

y = y.dropna(subset=["fips", "kalp_olum_hizi"]).drop_duplicates("fips").reset_index(drop=True)
log(f"    ✓ hedef değişken: {len(y):,} benzersiz ilçe, dönem {cdc_donem}")
KAYNAK_DURUM["CDC kalp ölümlülüğü"] = f"OK ({len(y)} ilçe, {cdc_donem})"

# --- 1a-2. SECENEK: CDC WONDER duzlestirilmemis ilce olum sayimlari -------
# CDC'nin yayimladigi ilce hizlari MEKANSAL OLARAK DUZLESTIRILMISTIR. Duzlestirilmemis
# olcum icin WONDER'dan elle indirme gerekir (ilce dusegi API'den kapali):
#   1) https://wonder.cdc.gov/ucd-icd10-expanded.html adresine git, sartlari kabul et
#   2) Group Results By: County
#   3) Demographics > Ten-Year Age Groups: 35-44 ... 85+
#   4) Years: 2018-2022  |  Cause of Death > ICD-10 Codes: I00-I09, I11, I13, I20-I51
#   5) Other Options: "Export Results" isaretle, Age-Adjusted Rates'i sec
#   6) inen .txt dosyasini /content/veri/wonder.txt olarak yukle
# Dosya varsa hedef degisken ondan alinir ve duzlestirme sinirliligi ortadan kalkar.
WONDER = os.path.join(CACHE, "wonder.txt")
if os.path.exists(WONDER):
    log("1a-2. CDC WONDER duzlestirilmemis dosyasi bulundu, hedef ondan alinacak...")
    try:
        w = pd.read_csv(WONDER, sep="\t", dtype=str)
        w.columns = [c.strip() for c in w.columns]
        fc = [c for c in w.columns if c.lower() in ("county code", "county_code")][0]
        rc = [c for c in w.columns if "age adjusted rate" in c.lower()]
        dc = [c for c in w.columns if c.lower() == "deaths"]
        w = w[w[fc].notna()].copy()
        w["fips"] = w[fc].astype(str).str.extract(r"(\d+)")[0].str.zfill(5)
        # "Unreliable", "Suppressed", "Missing" degerleri sayisala cevrilirken NaN olur
        w["kalp_olum_hizi"] = pd.to_numeric(w[rc[0]].astype(str).str.replace(
            r"[^0-9.]", "", regex=True), errors="coerce")
        if dc:
            w["olum_sayisi"] = pd.to_numeric(w[dc[0]], errors="coerce")
            w = w[w["olum_sayisi"] >= 10]        # baskilanmis/guvenilmez hucreler
        w = w.dropna(subset=["kalp_olum_hizi"]).drop_duplicates("fips")
        onceki = len(y)
        y = (y.drop(columns=["kalp_olum_hizi"])
               .merge(w[["fips", "kalp_olum_hizi"]], on="fips", how="inner"))
        cdc_donem = "WONDER (duzlestirilmemis)"
        log(f"    ✓ WONDER: {len(y):,} ilce (onceki {onceki:,}); hedef ARTIK DUZLESTIRILMEMIS")
        KAYNAK_DURUM["Hedef degisken"] = f"CDC WONDER duzlestirilmemis ({len(y)} ilce)"
    except Exception as e:
        log(f"    ! WONDER okunamadi ({type(e).__name__}: {e}); duzlestirilmis CDC hizlari kullanilacak")
else:
    log("1a-2. WONDER dosyasi yok (/content/veri/wonder.txt) — duzlestirilmis CDC hizlari kullaniliyor")

# --- 1b. Merkez koordinatları (Census Gazetteer) — CDC'de yoksa -------------
if "lat" not in y.columns or y["lat"].isna().mean() > 0.05:
    log("1b. Census Gazetteer ilçe merkez koordinatları...")
    gz, _ = fetch_any([
        "https://www2.census.gov/geo/docs/maps-data/data/gaz/2023_Gazetteer/2023_Gaz_counties_national.zip",
        "https://www2.census.gov/geo/docs/maps-data/data/gaz/2022_Gazetteer/2022_Gaz_counties_national.zip",
        "https://www2.census.gov/geo/docs/maps-data/data/gaz/2021_Gazetteer/2021_Gaz_counties_national.zip",
    ], dest="gazetteer.zip")
    if gz:
        with zipfile.ZipFile(io.BytesIO(gz)) as z:
            nm = [n for n in z.namelist() if n.lower().endswith((".txt", ".csv"))][0]
            gdf = pd.read_csv(z.open(nm), sep="\t", dtype=str, encoding="latin-1")
        gdf.columns = [c.strip().upper() for c in gdf.columns]
        gdf["fips"] = gdf["GEOID"].str.zfill(5)
        gdf["lat"] = pd.to_numeric(gdf["INTPTLAT"], errors="coerce")
        gdf["lon"] = pd.to_numeric(gdf["INTPTLONG"], errors="coerce")
        y = y.drop(columns=[c for c in ["lat", "lon"] if c in y.columns]) \
             .merge(gdf[["fips", "lat", "lon"]], on="fips", how="left")
        log(f"    ✓ koordinat eşleşen: {y['lat'].notna().sum():,}")

y = y.dropna(subset=["lat", "lon"]).reset_index(drop=True)

# --- yalnızca kıta ABD (CONUS): AK/HI/PR/VI/GU/AS/MP mekânsal aykırı, blok
#     dengesini bozuyor ve n=2'lik katlamalar üretiyor ---------------------
HARIC_EYALET_FIPS = {"02", "15", "60", "66", "69", "72", "78"}
onceki = len(y)
y = y[~y["fips"].str[:2].isin(HARIC_EYALET_FIPS)]
y = y[(y.lat.between(24.0, 49.5)) & (y.lon.between(-125.0, -66.5))].reset_index(drop=True)
log(f"    CONUS süzgeci: {onceki:,} → {len(y):,} ilçe ({onceki-len(y)} dışlandı)")

# --- 1c. Census ACS 5 yıllık: sosyoekonomik değişkenler ---------------------
ACS_DENE = False   # Colab'dan api.census.gov erişilemiyorsa False bırak
log("1c. Census ACS " + ("deneniyor..." if ACS_DENE else "ATLANDI — SES, USDA/CHR kaynaklarindan aliniyor"))
ACS_VARS = {
    "B01003_001E": "nufus",
    "B01002_001E": "medyan_yas",
    "B19013_001E": "medyan_hane_geliri",
    "B17001_001E": "_yoksulluk_payda",
    "B17001_002E": "_yoksulluk_pay",
    "B15003_001E": "_egitim_payda",
    "B15003_022E": "_lisans",
    "B15003_023E": "_yuksek_lisans",
    "B15003_024E": "_meslek_doktora",
    "B15003_025E": "_doktora",
    "B23025_003E": "_isgucu",
    "B23025_005E": "_issiz",
    "B02001_001E": "_irk_payda",
    "B02001_003E": "_siyahi",
    "B03003_003E": "_hispanik",
    "B25077_001E": "medyan_konut_degeri",
}
acs = None
for yil in ([2023, 2022] if ACS_DENE else []):
    url = ("https://api.census.gov/data/%d/acs/acs5?get=NAME,%s&for=county:*&in=state:*"
            % (yil, ",".join(ACS_VARS.keys())))
    b = fetch(url, dest=f"acs_{yil}.json", timeout=60, tries=2)
    if b is None:
        continue
    try:
        arr = json.loads(b)
        acs = pd.DataFrame(arr[1:], columns=arr[0])
        log(f"    ✓ ACS {yil}: {len(acs):,} ilçe")
        break
    except Exception as e:
        log(f"    ACS {yil} ayrıştırma hatası: {e}")
if acs is not None:
    acs["fips"] = acs["state"].str.zfill(2) + acs["county"].str.zfill(3)
    for v in ACS_VARS:
        acs[v] = pd.to_numeric(acs[v], errors="coerce")
    acs = acs.rename(columns=ACS_VARS)
    acs.loc[acs["medyan_hane_geliri"] < 0, "medyan_hane_geliri"] = np.nan
    acs.loc[acs["medyan_konut_degeri"] < 0, "medyan_konut_degeri"] = np.nan
    acs["yoksulluk_orani"]  = 100 * acs["_yoksulluk_pay"] / acs["_yoksulluk_payda"]
    acs["lisans_ustu_pay"]  = 100 * acs[["_lisans", "_yuksek_lisans", "_meslek_doktora",
                                         "_doktora"]].sum(axis=1) / acs["_egitim_payda"]
    acs["issizlik_orani"]   = 100 * acs["_issiz"] / acs["_isgucu"]
    acs["siyahi_pay"]       = 100 * acs["_siyahi"] / acs["_irk_payda"]
    acs["hispanik_pay"]     = 100 * acs["_hispanik"] / acs["_irk_payda"]
    acs["log_nufus"]        = np.log10(acs["nufus"].clip(lower=1))
    acs = acs[["fips", "medyan_yas", "medyan_hane_geliri", "medyan_konut_degeri",
               "yoksulluk_orani", "lisans_ustu_pay", "issizlik_orani",
               "siyahi_pay", "hispanik_pay", "log_nufus", "nufus"]]
    KAYNAK_DURUM["Census ACS"] = f"OK ({len(acs)} ilçe)"
else:
    KAYNAK_DURUM["Census ACS"] = "BAŞARISIZ"
    acs = pd.DataFrame({"fips": []})

# --- 1d. USGS pestisit kullanımı (ScienceBase üzerinden) --------------------
log("1d. USGS ilçe düzeyi tarımsal pestisit kullanımı...")
pest = None
SB_ITEMS = ["6081a924d34e8564d68661a1",   # 2019 preliminary
            "5e95c13a82ce172707f25252"]   # 1992-2017 (yedek, eyalet düzeyi)
for item in SB_ITEMS:
    b = fetch(f"https://www.sciencebase.gov/catalog/item/{item}?format=json&fields=files",
              min_bytes=64, tries=2)
    if b is None:
        continue
    try:
        files = json.loads(b).get("files", [])
    except Exception:
        continue
    cand = [f for f in files if f.get("name", "").lower().endswith((".txt", ".csv", ".zip"))]
    log(f"    ScienceBase {item}: {[f['name'] for f in cand][:6]}")
    for f in cand:
        raw = fetch(f["downloadUri"], dest=f["name"])
        if raw is None:
            continue
        try:
            if f["name"].lower().endswith(".zip"):
                with zipfile.ZipFile(io.BytesIO(raw)) as z:
                    inner = [n for n in z.namelist() if n.lower().endswith((".txt", ".csv"))][0]
                    df = pd.read_csv(z.open(inner), sep=None, engine="python", dtype=str)
            else:
                df = pd.read_csv(io.BytesIO(raw), sep=None, engine="python", dtype=str)
        except Exception as e:
            log(f"      okunamadı {f['name']}: {e}")
            continue
        df.columns = [c.strip().upper() for c in df.columns]
        need = {"STATE_FIPS_CODE", "COUNTY_FIPS_CODE"}
        if not need.issubset(df.columns):
            continue
        kg = [c for c in df.columns if "KG" in c]
        if not kg:
            continue
        kgc = "EPEST_HIGH_KG" if "EPEST_HIGH_KG" in kg else kg[0]
        df["fips"] = (df["STATE_FIPS_CODE"].str.zfill(2) + df["COUNTY_FIPS_CODE"].str.zfill(3))
        df[kgc] = pd.to_numeric(df[kgc], errors="coerce")
        g = df.groupby("fips").agg(
            pestisit_toplam_kg=(kgc, "sum"),
            pestisit_bilesik_sayisi=("COMPOUND", "nunique") if "COMPOUND" in df.columns
            else (kgc, "size"))
        pest = g.reset_index()
        log(f"    ✓ pestisit: {len(pest):,} ilçe ({f['name']}, sütun {kgc})")
        break
    if pest is not None:
        break
if pest is None:
    # ScienceBase otomatik erişimi reddedebiliyor (HTTP 403). Bu durumda ilk analizde
    # ScienceBase'ten alınan 2019 ilçe toplamları (depodaki veri/usgs_pestisit_2019_ilce.csv) kullanılır.
    YEREL = ["veri/usgs_pestisit_2019_ilce.csv", "/content/heartloc/veri/usgs_pestisit_2019_ilce.csv",
             "/content/heartloc_dogrula/veri/usgs_pestisit_2019_ilce.csv", "/content/veri/usgs_pestisit_2019_ilce.csv"]
    yol = next((y for y in YEREL if os.path.exists(y)), None)
    raw = open(yol, "rb").read() if yol else fetch(
        "https://raw.githubusercontent.com/kahramanalias/heartloc/main/veri/usgs_pestisit_2019_ilce.csv",
        dest="usgs_pestisit_2019_ilce.csv", min_bytes=1000)
    if raw is not None:
        pest = pd.read_csv(io.BytesIO(raw), dtype={"fips": str})
        pest["fips"] = pest["fips"].str.zfill(5)
        log(f"    ScienceBase erişilemedi; arşivlenmiş 2019 ilçe toplamları kullanılıyor ({len(pest):,} ilçe, {yol or 'GitHub'})")
if pest is not None:
    KAYNAK_DURUM["USGS pestisit"] = f"OK ({len(pest)} ilçe)"
else:
    KAYNAK_DURUM["USGS pestisit"] = "BAŞARISIZ — analiz pestisitsiz sürer"
    pest = pd.DataFrame({"fips": []})

# --- 1e. USDA Food Environment Atlas ---------------------------------------
log("1e. USDA Food Environment Atlas (gıda ortamı + sosyoekonomik)...")
fea = None
# hedefe komşu sağlık sonuçları ASLA alınmaz (sızıntı): PCT_DIABETES, PCT_OBESE
FEA_ISTEK = [
    # gıda ortamı
    "FFRPTH", "FSRPTH", "GROCPTH", "SUPERCPTH", "CONVSPTH", "SPECSPTH",
    "PCT_LACCESS_POP", "PCT_LACCESS_LOWI", "RECFACPTH", "SNAPSPTH",
    "FOODINSEC", "PC_FFRSALES", "MILK_PRICE",
    # sosyoekonomik (ACS düşerse yedek kaynak)
    "MEDHHINC", "POVRATE", "CHILDPOVRATE", "PERPOV", "METRO", "POPLOSS",
    "PCT_65OLDER", "PCT_18YOUNGER", "PCT_NHBLACK", "PCT_HISP", "PCT_NHASIAN",
    "PCT_NHNA", "POPULATION_ESTIMATE", "2010 CENSUS POPULATION",
]
FEA_YASAK = ["PCT_DIABETES", "PCT_OBESE", "PCT_HSPA"]
b, _ = fetch_any([
    "https://www.ers.usda.gov/sites/default/files/_laserfiche/DataFiles/80526/FoodEnvironmentAtlas.xls",
    "https://www.ers.usda.gov/webdocs/DataFiles/80526/FoodEnvironmentAtlas.xls",
], dest="food_atlas.bin")
if b is not None:
    try:
        _pip(["xlrd", "openpyxl"])
        xl = pd.ExcelFile(io.BytesIO(b))
        parts = []
        for s in xl.sheet_names:
            if s.upper() in ("READ_ME", "VARIABLE LIST", "SUPPLEMENTAL DATA - COUNTY",
                             "SUPPLEMENTAL DATA - STATE"):
                continue
            try:
                d = xl.parse(s)
            except Exception:
                continue
            fcol = [c for c in d.columns
                    if str(c).upper().replace(" ", "_") in ("FIPS", "FIPS_CODE", "COUNTY_FIPS")]
            if not fcol:
                continue
            d = d.rename(columns={fcol[0]: "fips"})
            d["fips"] = d["fips"].astype(str).str.extract(r"(\d+)")[0].str.zfill(5)
            sec = [c for c in d.columns
                   if any(k in str(c).upper() for k in FEA_ISTEK)
                   and not any(k in str(c).upper() for k in FEA_YASAK)]
            if sec:
                parts.append(d[["fips"] + sec].groupby("fips").first())
        if parts:
            fea = pd.concat(parts, axis=1)
            fea = fea.loc[:, ~fea.columns.duplicated()].reset_index()
            # en güncel yıl sürümünü tut (ör. MEDHHINC15 varsa MEDHHINC10'u at)
            fea = fea.dropna(axis=1, how="all")
            log(f"    ✓ gıda+SES: {len(fea):,} ilçe, {fea.shape[1]-1} değişken")
            log(f"      → {list(fea.columns[1:])}")
    except Exception as e:
        log(f"    Food Atlas ayrıştırılamadı: {e}")
if fea is not None and len(fea):
    KAYNAK_DURUM["USDA gıda ortamı + SES"] = f"OK ({len(fea)} ilçe, {fea.shape[1]-1} değişken)"
else:
    KAYNAK_DURUM["USDA gıda ortamı + SES"] = "BAŞARISIZ"
    fea = pd.DataFrame({"fips": []})

# --- 1f. CDC PLACES: davranışsal risk + ruhsal sıkıntı (refah vekili) -------
# NOT: CHR analitik dosyası 2025 sürümünde etiket satırı taşımıyor ve ölçüt
# kodları (vNNN) sürümden sürüme kayıyor. PLACES aynı Socrata API'sinde ve
# ölçüt kimlikleri (measureid) kararlı; refah vekili buradan alınıyor.
log("1f. CDC PLACES (davranışsal risk + sık ruhsal sıkıntı)...")
# hedefe komşu KALP-DAMAR ölçütleri ALINMAZ (sızıntı): CHD, STROKE, BPHIGH,
# HIGHCHOL, CHOLSCREEN, BPMED, DIABETES, OBESITY
PLACES_ISTEK = {
    "MHLTH":      "sik_ruhsal_sikinti",
    "DEPRESSION": "depresyon_yayginligi",
    "CSMOKING":   "sigara_orani",
    "BINGE":      "asiri_alkol_orani",
    "LPA":        "fiziksel_hareketsizlik",
    "SLEEP":      "yetersiz_uyku",
    "ACCESS2":    "sigortasiz_pay",
    "CHECKUP":    "yillik_kontrol_orani",
    "GHLTH":      "kotu_saglik_algisi",
    "ISOLATION":  "sosyal_izolasyon",
    "FOODSTAMP":  "gida_yardimi",
    "FOODINSECU": "gida_guvencesizligi",
    "EMOTIONSPT": "sosyal_destek_yoklugu",
}
places = None
for ds_id in ["fu4u-a9bh", "swc5-untb", "i46a-9kgh"]:
    probe = fetch(f"https://data.cdc.gov/resource/{ds_id}.json?$limit=1",
                  min_bytes=2, tries=2)
    if probe is None:
        continue
    try:
        pcols = list(json.loads(probe)[0].keys())
    except Exception:
        continue
    log(f"    PLACES {ds_id} sütunlar: {pcols}")
    c_mid = pick_l(pcols, "measureid", "measure_id")
    c_lid = pick_l(pcols, "locationid", "countyfips")
    c_dvt = pick_l(pcols, "data_value_type")
    c_dv  = pick_l(pcols, "data_value")
    if not (c_mid and c_lid and c_dv):
        log("    ! beklenen sütunlar yok, sonraki sürüm deneniyor")
        continue
    olcut = "','".join(PLACES_ISTEK)
    temel = f"{c_mid} in('{olcut}')"
    for kosul in ([f"{temel} AND {c_dvt} like '%25ge-adjusted%25'", temel]
                  if c_dvt else [temel]):
        rows = fetch_json_sayfali(
            f"https://data.cdc.gov/resource/{ds_id}.json",
            ek=f"&$select={c_lid},{c_mid},{c_dv}"
               f"&$where={kosul.replace(' ', '%20')}")
        if rows:
            break
    if rows:
        p = pd.DataFrame(rows)
        p["fips"] = p[c_lid].astype(str).str.extract(r"(\d+)")[0].str.zfill(5)
        p[c_dv] = pd.to_numeric(p[c_dv], errors="coerce")
        places = (p.pivot_table(index="fips", columns=c_mid, values=c_dv, aggfunc="mean")
                    .rename(columns=PLACES_ISTEK).reset_index())
        places.columns.name = None
        log(f"    ✓ PLACES {ds_id}: {len(places):,} ilçe, {places.shape[1]-1} ölçüt "
            f"→ {list(places.columns[1:])}")
        break
if places is not None and len(places) and places.shape[1] > 1:
    KAYNAK_DURUM["CDC PLACES"] = f"OK ({len(places)} ilçe, {places.shape[1]-1} ölçüt)"
else:
    KAYNAK_DURUM["CDC PLACES"] = "BAŞARISIZ — refah vekili olmadan sürer"
    places = pd.DataFrame({"fips": []})

# --------------------------- 2. BİRLEŞTİRME ---------------------------------
log("2. Kaynakları 5 haneli FIPS üzerinden birleştirme...")
df = y.copy()
for name, part in [("ACS", acs), ("pestisit", pest), ("gıda+SES", fea), ("PLACES", places)]:
    if part is None or len(part) == 0 or part.shape[1] < 2:
        log(f"    - {name}: atlandı (veri yok)")
        continue
    yeni = [c for c in part.columns if c != "fips" and c not in df.columns]
    if not yeni:
        log(f"    - {name}: tüm sütunlar zaten mevcut, atlandı")
        continue
    df = df.merge(part[["fips"] + yeni], on="fips", how="left")
    esl = 100 * df[yeni].notna().any(axis=1).mean()
    log(f"    + {name}: {len(yeni)} sütun eklendi, eşleşme %{esl:.1f}")

# --- nüfus: ACS yoksa FEA/CHR'den türet -------------------------------------
if "nufus" not in df.columns or df.get("nufus", pd.Series(dtype=float)).isna().mean() > 0.5:
    aday = [c for c in df.columns
            if any(k in str(c).upper() for k in
                   ["POPULATION_ESTIMATE", "2010 CENSUS POPULATION", "NUFUS_CHR"])]
    if aday:
        en_iyi = max(aday, key=lambda c: pd.to_numeric(df[c], errors="coerce").notna().sum())
        df["nufus"] = pd.to_numeric(df[en_iyi], errors="coerce")
        log(f"    nüfus '{en_iyi}' sütunundan alındı (ACS yok)")
if "nufus" in df.columns and df["nufus"].notna().sum() > 0:
    df["log_nufus"] = np.log10(pd.to_numeric(df["nufus"], errors="coerce").clip(lower=1))

# --- pestisit: yoğunluk ve log dönüşümü -------------------------------------
if "pestisit_toplam_kg" in df.columns:
    df["pestisit_toplam_kg"] = pd.to_numeric(df["pestisit_toplam_kg"], errors="coerce").fillna(0.0)
    df["log_pestisit_kg"] = np.log10(df["pestisit_toplam_kg"] + 1)
    if "nufus" in df.columns and df["nufus"].notna().sum() > 0:
        oran = df["pestisit_toplam_kg"] / pd.to_numeric(df["nufus"], errors="coerce").clip(lower=1)
        df["log_pestisit_kisi_basi"] = np.log10(oran + 1e-6)
    df = df.drop(columns=["pestisit_toplam_kg"], errors="ignore")

# --- en az bir bağlamsal kaynak gerekli -------------------------------------
bagimsiz_sayisi = df.shape[1] - 7
if bagimsiz_sayisi < 5:
    raise SystemExit(
        "Yalnızca hedef değişken indirilebildi (bağımsız değişken < 5). "
        "cizelge0b_veri_kaynaklari çıktısına bak; başarısız kaynakları elle "
        "/content/veri klasörüne koyup betiği yeniden çalıştır.")

# --------------------- 3. SIZINTI VE VERİ KALİTESİ DENETİMİ -----------------
log("3. Sızıntı ve veri kalitesi denetimi...")
DENETIM = []

def audit(ad, gecti, detay):
    DENETIM.append({"denetim": ad, "sonuc": "GEÇTİ" if gecti else "UYARI", "detay": detay})
    log(f"    [{'GEÇTİ' if gecti else 'UYARI'}] {ad}: {detay}")

audit("FIPS benzersizliği", df["fips"].is_unique, f"{df['fips'].duplicated().sum()} yinelenen")

TARGET = "kalp_olum_hizi"
ID_COLS = ["fips", "ilce_ad", "eyalet", "lat", "lon", "nufus"]
feat_cols = [c for c in df.columns if c not in ID_COLS + [TARGET]]

# hedefle neredeyse birebir korele değişken var mı? (sızıntı işareti)
korr = {}
for c in feat_cols:
    s = pd.to_numeric(df[c], errors="coerce")
    if s.notna().sum() > 100 and s.nunique() > 3:
        korr[c] = abs(np.corrcoef(s.fillna(s.median()), df[TARGET])[0, 1])
supheli = [c for c, v in korr.items() if v > 0.95]
audit("Hedefle |r|>0.95 değişken yok", len(supheli) == 0, f"şüpheli: {supheli}")

# eksiklik
eksik = df[feat_cols].isna().mean().sort_values(ascending=False)
cok_eksik = eksik[eksik > 0.30].index.tolist()
if cok_eksik:
    df = df.drop(columns=cok_eksik)
    feat_cols = [c for c in feat_cols if c not in cok_eksik]
audit("%30'dan fazla eksik sütun atıldı", True, f"atılan: {cok_eksik if cok_eksik else 'yok'}")

# sabit / tekil sütunlar
sabit = [c for c in feat_cols if df[c].nunique(dropna=True) <= 1]
df = df.drop(columns=sabit); feat_cols = [c for c in feat_cols if c not in sabit]
audit("Sabit sütun yok", len(sabit) == 0, f"atılan: {sabit if sabit else 'yok'}")

# ham nüfus benzeri sütunlar (log_nufus zaten var) — eşdoğrusallık
nufus_gibi = [c for c in feat_cols if any(k in str(c).upper() for k in
              ["POPULATION_ESTIMATE", "CENSUS POPULATION", "NUFUS_CHR", "POP_"])]
df = df.drop(columns=nufus_gibi); feat_cols = [c for c in feat_cols if c not in nufus_gibi]
audit("Ham nüfus kopyaları atıldı", True, f"atılan: {nufus_gibi if nufus_gibi else 'yok'}")

# USDA Atlas aynı ölçütün birkaç yılını taşıyor (GROCPTH11 / GROCPTH16 gibi):
# yalnızca EN GÜNCEL yıl sürümü kalsın
import re as _re
taban = {}
for c in feat_cols:
    m = _re.match(r"^(.*?)(\d{2})$", str(c))
    if m:
        taban.setdefault(m.group(1), []).append((int(m.group(2)), c))
yil_kopya = []
for tb, lst in taban.items():
    if len(lst) > 1:
        lst.sort()
        yil_kopya += [c for _, c in lst[:-1]]
df = df.drop(columns=yil_kopya); feat_cols = [c for c in feat_cols if c not in yil_kopya]
audit("Eski yıl sürümleri atıldı", True, f"{len(yil_kopya)} sütun")

# değişim/yüzde-değişim türevleri (PCH_, CH_) atılır: aynı ölçütün farkı
degisim = [c for c in feat_cols if str(c).upper().startswith(("PCH_", "CH_"))]
df = df.drop(columns=degisim); feat_cols = [c for c in feat_cols if c not in degisim]
audit("Değişim türevleri atıldı", True, f"{len(degisim)} sütun")

# |r| > 0.95 eşdoğrusal çiftlerde ikinciyi at
Xn = df[feat_cols].apply(pd.to_numeric, errors="coerce")
R = Xn.corr().abs().values
at = set()
for a in range(len(feat_cols)):
    if feat_cols[a] in at:
        continue
    for b_ in range(a + 1, len(feat_cols)):
        if not np.isnan(R[a, b_]) and R[a, b_] > 0.95:
            at.add(feat_cols[b_])
df = df.drop(columns=list(at)); feat_cols = [c for c in feat_cols if c not in at]
audit("Eşdoğrusal (|r|>0.95) kopyalar atıldı", True,
      f"{len(at)} sütun: {sorted(at) if at else 'yok'}")

df = df.dropna(subset=[TARGET]).reset_index(drop=True)
audit("Analiz örneklemi", len(df) > 1500, f"n = {len(df):,} ilçe, p = {len(feat_cols)} değişken")

X = df[feat_cols].apply(pd.to_numeric, errors="coerce").values.astype(float)
yv = df[TARGET].values.astype(float)
coords = df[["lat", "lon"]].values

log(f"    → SON TABLO: n={len(df):,}, p={len(feat_cols)}")
log(f"    → değişkenler: {feat_cols}")

# ------------------- 4. MEKÂNSAL BLOKLAR ------------------------------------
log("4. Mekânsal blok oluşturma (döndürülmüş eşit-sayılı ızgara)...")
NX, NY = 5, 2          # ızgara: 5 dikey şerit x 2 hücre
N_BLOCKS = NX * NY     # türetiliyor; ikisi asla ayrışamaz
# kaba eş-alan dönüşüm: boylam, ortalama enleme göre daraltılır
xy = np.c_[coords[:, 1] * np.cos(np.deg2rad(coords[:, 0].mean())), coords[:, 0]]

def dengeli_bloklar(xy_, seed=RS, nx=NX, ny=NY):
    """Eşit SAYIDA ilçe içeren, coğrafi olarak bitişik bloklar.

    KMeans dengesiz kümeler üretiyor (n=2'lik katlamalar R2'yi bozuyor); bunun
    yerine koordinatlar tohuma bağlı bir açıyla döndürülür, önce nx eşit-sayılı
    dikey şeride, her şerit de ny eşit-sayılı hücreye bölünür.
    """
    aci = np.random.default_rng(seed).uniform(0, np.pi)
    R_ = np.array([[np.cos(aci), -np.sin(aci)], [np.sin(aci), np.cos(aci)]])
    P = xy_ @ R_.T
    blok = np.empty(len(P), dtype=int)
    serit = pd.qcut(P[:, 0], nx, labels=False, duplicates="drop")
    for s in np.unique(serit):
        m = serit == s
        blok[m] = s * ny + pd.qcut(P[m, 1], ny, labels=False, duplicates="drop")
    return blok

blocks = dengeli_bloklar(xy, RS)
df["blok"] = blocks
boy = np.bincount(blocks)
log(f"    ✓ {N_BLOCKS} blok, boyutlar: {boy.tolist()} (en küçük {boy.min()})")
if boy.min() < 100:
    log("    ! UYARI: en küçük blok < 100; katlama-içi R2 kararsız olabilir")

# ek duyarlılık rejimi: eyalet gruplarını dışarıda bırakma
ey_blok = None
if "eyalet" in df.columns:
    ey = df["eyalet"].astype(str).values
    n_ey = len(np.unique(ey))
    if n_ey >= N_BLOCKS:
        ey_blok = pd.factorize(ey)[0] % N_BLOCKS   # eyaletler bölünmeden gruplanır
        log(f"    ✓ eyalet rejimi: {n_ey} eyalet, {N_BLOCKS} grup")
    else:
        log(f"    - eyalet rejimi atlandı: yalnızca {n_ey} eyalet var "
            f"({N_BLOCKS} grup gerekiyor)")

# ------------------- 5. MODELLER VE CV REJİMLERİ ----------------------------
log("5. Modeller ve üç çapraz doğrulama rejimi (yinelemeli)...")
N_REPEAT = 10          # n=5 ile Wilcoxon p 0,0625 tabanina takiliyor
CKPT = os.path.join(OUT, "cv_checkpoint.csv")
VAR_TOPLAM = float(np.var(yv, ddof=1))     # havuzlanmış R2 için genel varyans

def make_models(seed=RS):
    return {
        "Ridge": Pipeline([("imp", SimpleImputer(strategy="median")),
                           ("sc", StandardScaler()),
                           ("m", RidgeCV(alphas=np.logspace(-3, 4, 40)))]),
        "RandomForest": Pipeline([("imp", SimpleImputer(strategy="median")),
                                  ("m", RandomForestRegressor(
                                      n_estimators=250, min_samples_leaf=3,
                                      n_jobs=-1, random_state=seed))]),
        "HistGB": Pipeline([("m", HistGradientBoostingRegressor(
                                      max_iter=400, learning_rate=0.06,
                                      max_leaf_nodes=31, l2_regularization=1.0,
                                      early_stopping=True, random_state=seed))]),
    }
MODEL_ADLARI = list(make_models().keys()) + ["Yalnizca_cografya"]
REJIMLER = ["Rastgele", "Mekânsal"] + (["Eyalet"] if ey_blok is not None else [])

def bir_gecis(model_ad, seed, rejim):
    """Tek model + tohum + rejim: katlama dışı tahminler ve katlama metrikleri."""
    if rejim == "Rastgele":
        spl, grp = KFold(N_BLOCKS, shuffle=True, random_state=seed), None
    elif rejim == "Mekânsal":
        spl, grp = GroupKFold(N_BLOCKS), dengeli_bloklar(xy, seed)
    else:
        spl, grp = GroupKFold(N_BLOCKS), ey_blok
    Xd = xy if model_ad == "Yalnizca_cografya" else X
    oof = np.full(len(yv), np.nan)
    satir = []
    for k, (tr, te) in enumerate(spl.split(Xd, yv, grp)):
        if model_ad == "Yalnizca_cografya":
            mdl = Pipeline([("m", RandomForestRegressor(
                n_estimators=250, min_samples_leaf=3, n_jobs=-1, random_state=seed))])
        else:
            mdl = make_models(seed)[model_ad]
        mdl.fit(Xd[tr], yv[tr])
        p = mdl.predict(Xd[te]); oof[te] = p
        satir.append({"rejim": rejim, "model": model_ad, "tohum": seed, "katlama": k,
                      "R2_katlama": r2_score(yv[te], p),
                      "RMSE": float(np.sqrt(mean_squared_error(yv[te], p))),
                      "MAE": mean_absolute_error(yv[te], p), "n_test": len(te),
                      "blok_ici_var": float(np.var(yv[te], ddof=1))})
    return pd.DataFrame(satir), oof

t0 = time.time()
cv = pd.read_csv(CKPT) if os.path.exists(CKPT) else pd.DataFrame()
if len(cv):
    log(f"    kontrol noktasından sürdürülüyor ({len(cv)} satır)")
OOF, HAVUZ = {}, []
for s in range(N_REPEAT):
    seed = RS + 1000 * s
    for rejim in REJIMLER:
        for ad in MODEL_ADLARI:
            if len(cv) and ((cv.tohum == seed) & (cv.rejim == rejim) & (cv.model == ad)).any():
                continue
            d, oof = bir_gecis(ad, seed, rejim)
            cv = pd.concat([cv, d], ignore_index=True)
            cv.to_csv(CKPT, index=False)
            # HAVUZLANMIŞ metrik: tüm katlama dışı tahminler tek havuzda
            gecerli = ~np.isnan(oof)
            mse = float(np.mean((yv[gecerli] - oof[gecerli]) ** 2))
            HAVUZ.append({"rejim": rejim, "model": ad, "tohum": seed,
                          "R2_havuz": 1 - mse / VAR_TOPLAM,
                          "RMSE_havuz": float(np.sqrt(mse)),
                          "MAE_havuz": float(np.mean(np.abs(yv[gecerli] - oof[gecerli])))})
            if s == 0:
                OOF[(ad, rejim)] = oof
    log(f"    yineleme {s+1}/{N_REPEAT} bitti ({time.time()-t0:.0f} sn)")
log(f"    ✓ CV tamamlandı: {len(cv):,} katlama kaydı, {time.time()-t0:.1f} sn")

havuz = pd.DataFrame(HAVUZ)
havuz.to_csv(os.path.join(OUT, "havuzlanmis_metrikler.csv"), index=False)

# ---- ANA ÇİZELGE: havuzlanmış (birincil) + katlama-içi (ikincil) ----------
kat = (cv.groupby(["rejim", "model", "tohum"])[["R2_katlama", "RMSE"]].mean()
         .reset_index().rename(columns={"R2_katlama": "R2_katlama_ort"}))
rep = havuz.merge(kat, on=["rejim", "model", "tohum"])
ozet = (rep.groupby(["rejim", "model"])[["R2_havuz", "RMSE_havuz", "MAE_havuz",
                                         "R2_katlama_ort"]]
          .agg(["mean", "std"]).round(4).reset_index())
ozet.columns = ["_".join([c for c in col if c]).strip("_") for col in ozet.columns]
savetab(ozet, "cizelge2_cv_karsilastirma",
        "Çapraz doğrulama rejimlerine göre model başarımı. Birincil ölçüt "
        "havuzlanmış (tüm katlama dışı tahminler tek havuzda) R2 ve RMSE'dir; "
        "katlama-içi R2 ortalaması karşılaştırma için verilmiştir.")

# ---- iyimserlik farkı: tohum düzeyinde eşleştirilmiş ----------------------
def boot_ci(d, B=10000, seed=RS):
    rng = np.random.default_rng(seed)
    return np.percentile(rng.choice(d, size=(B, len(d)), replace=True).mean(axis=1),
                         [2.5, 97.5])

gap = []
for karsi in [r for r in REJIMLER if r != "Rastgele"]:
    for ad in MODEL_ADLARI:
        r = rep.query("model == @ad and rejim == 'Rastgele'").sort_values("tohum")
        s = rep.query("model == @ad and rejim == @karsi").sort_values("tohum")
        for olcut, ad_ol in [("R2_havuz", "R2"), ("RMSE_havuz", "RMSE")]:
            d = r[olcut].values - s[olcut].values
            W = stats.wilcoxon(r[olcut].values, s[olcut].values)
            lo, hi = boot_ci(d)
            gap.append({"karsilastirma": f"Rastgele vs {karsi}", "model": ad,
                        "olcut": ad_ol, "rastgele": r[olcut].mean(),
                        "digeri": s[olcut].mean(), "fark": d.mean(),
                        "GA_alt": lo, "GA_ust": hi,
                        "goreli_%": (100 * d.mean() / r[olcut].mean()
                                     if abs(r[olcut].mean()) > 0.05 else np.nan),
                        "wilcoxon_W": W.statistic, "p": W.pvalue})
gap = pd.DataFrame(gap).round(4)
savetab(gap, "cizelge3_iyimserlik_farki",
        "Rastgele CV'den mekânsal/eyalet CV'ye geçişte başarım kaybı; tohum "
        "düzeyinde eşleştirilmiş Wilcoxon testi ve %95 bootstrap güven aralığı")
log("\n" + gap.query("olcut == 'R2'").to_string(index=False) + "\n")

# ---- coğrafyanın payı: özellik setinin coğrafya ÜSTÜNE kattığı değer ------
kazanc = []
for rejim in REJIMLER:
    cog = rep.query("model == 'Yalnizca_cografya' and rejim == @rejim")["R2_havuz"].mean()
    for ad in MODEL_ADLARI[:-1]:
        tam = rep.query("model == @ad and rejim == @rejim")["R2_havuz"].mean()
        kazanc.append({"rejim": rejim, "model": ad, "R2_yalnizca_cografya": cog,
                       "R2_tam_model": tam, "ozelliklerin_ek_katkisi": tam - cog})
kazanc = pd.DataFrame(kazanc).round(4)
savetab(kazanc, "cizelge7_cografyanin_payi",
        "Özellik setinin yalnızca koordinat kullanan taban çizgisi üzerine "
        "kattığı ek açıklayıcılık")
log("\n" + kazanc.to_string(index=False) + "\n")

# ---- Friedman ------------------------------------------------------------
sat = []
for rejim in REJIMLER:
    fr = stats.friedmanchisquare(*[rep.query("model == @m and rejim == @rejim")
                                   .sort_values("tohum")["R2_havuz"].values
                                   for m in MODEL_ADLARI])
    sat.append({"test": f"Friedman — {rejim} CV, {len(MODEL_ADLARI)} model, "
                        f"{N_REPEAT} yineleme",
                "istatistik": fr.statistic, "p": fr.pvalue})
savetab(pd.DataFrame(sat).round(6), "cizelge4_friedman",
        "Modeller arası Friedman testleri (havuzlanmış R2 üzerinden)")

# ------------------- 6. ARTIKLARDA MORAN'S I --------------------------------
log("6. Artıklarda mekânsal otokorelasyon (Moran's I, kNN=8, 999 permütasyon)...")

def morans_i(vals, xy_, k=8, perms=999, seed=RS):
    """Satır standartlaştırılmış kNN ağırlıklarıyla Moran's I + permütasyon p."""
    nn = NearestNeighbors(n_neighbors=k + 1).fit(xy_)
    _, idx = nn.kneighbors(xy_)
    idx = idx[:, 1:]                       # kendini dışla
    z = np.asarray(vals, float) - np.mean(vals)
    I = float((z @ z[idx].mean(axis=1)) / (z @ z))   # W satır standart → n/S0 = 1
    rng = np.random.default_rng(seed)
    null = np.empty(perms)
    for i in range(perms):
        zp = rng.permutation(z)
        null[i] = (zp @ zp[idx].mean(axis=1)) / (zp @ zp)
    p = (np.sum(np.abs(null) >= abs(I)) + 1) / (perms + 1)
    return I, p, null

moran_rows, moran_null = [], {}
I0, p0, null0 = morans_i(yv, xy)
moran_rows.append({"model": "ham hedef (referans)", "rejim": "—",
                   "Moran_I": I0, "p_perm": p0})
for (ad, rejim), oof in OOF.items():
    res = yv - oof
    I, p, null = morans_i(res, xy)
    moran_rows.append({"model": ad, "rejim": rejim, "Moran_I": I, "p_perm": p})
    moran_null[(ad, rejim)] = (I, null)
moran = pd.DataFrame(moran_rows).round(4)
savetab(moran, "cizelge5_morans_i",
        "Katlama dışı artıklarda mekânsal otokorelasyon (kNN=8, 999 permütasyon)")
log("\n" + moran.to_string(index=False) + "\n")

# ------------------- 7. DEĞİŞKEN ÖNEMİ (mekânsal blok dışında) --------------
log("7. Permütasyon değişken önemi (mekânsal blok dışında ölçülüyor)...")
imp_acc = np.zeros((N_BLOCKS, len(feat_cols)))
gkf, grp0 = GroupKFold(N_BLOCKS), dengeli_bloklar(xy, RS)
for k, (tr, te) in enumerate(gkf.split(X, yv, grp0)):
    m = make_models()["HistGB"]; m.fit(X[tr], yv[tr])
    r = permutation_importance(m, X[te], yv[te], n_repeats=10,
                               random_state=RS, scoring="r2", n_jobs=-1)
    imp_acc[k] = r.importances_mean
imp = (pd.DataFrame({"degisken": feat_cols,
                     "onem_ort": imp_acc.mean(0),
                     "onem_std": imp_acc.std(0)})
       .sort_values("onem_ort", ascending=False).reset_index(drop=True))
savetab(imp.round(5), "cizelge6_degisken_onemi",
        "HistGB için mekânsal blok CV altında permütasyon değişken önemi")

# SHAP (varsa) — mekânsal blok dışı örneklem üzerinde
if HAS_SHAP:
    try:
        import shap
        tr, te = next(iter(gkf.split(X, yv, grp0)))
        ms = make_models()["HistGB"]; ms.fit(X[tr], yv[tr])
        ex = shap.Explainer(ms.named_steps["m"], X[tr][:1000], feature_names=feat_cols)
        sv = ex(X[te][:800], check_additivity=False)
        fig = plt.figure(figsize=(6.2, 4.6))
        shap.plots.beeswarm(sv, max_display=15, show=False)
        plt.title("SHAP values (held-out spatial block)", fontsize=10)
        savefig(plt.gcf(), "sekil8_shap")
    except Exception as e:
        log(f"    SHAP atlandı: {e}")

# betimsel istatistik çizelgesi
desc = df[[TARGET] + feat_cols].describe().T.reset_index().rename(columns={"index": "degisken"})
savetab(desc.round(3), "cizelge1_betimsel", "Analiz değişkenlerinin betimsel istatistikleri")

# ---------------------------- 8. ŞEKİLLER -----------------------------------
log("8. Şekiller üretiliyor (600 dpi)...")
C_RAND, C_SPAT = "#4C72B0", "#C44E52"

# Şekil 1 — hedefin coğrafi dağılımı
fig, ax = plt.subplots(figsize=(7.2, 4.2))
sc = ax.scatter(df["lon"], df["lat"], c=yv, s=5, cmap="RdYlBu_r",
                vmin=np.percentile(yv, 2), vmax=np.percentile(yv, 98), linewidths=0)
ax.set_xlim(-127, -66); ax.set_ylim(23, 51); ax.set_aspect(1.25)
ax.set_xlabel("Longitude (°)"); ax.set_ylabel("Latitude (°)")
ax.set_title("Age-adjusted heart disease mortality per 100,000")
plt.colorbar(sc, ax=ax, shrink=0.8, label="Deaths per 100,000")
ax.grid(alpha=0.15)
savefig(fig, "sekil1_hedef_haritasi")

# Şekil 2 — mekânsal bloklar
fig, ax = plt.subplots(figsize=(7.2, 4.2))
ax.scatter(df["lon"], df["lat"], c=blocks, s=5, cmap="tab10", linewidths=0)
ax.set_xlim(-127, -66); ax.set_ylim(23, 51); ax.set_aspect(1.25)
ax.set_xlabel("Longitude (°)"); ax.set_ylabel("Latitude (°)")
ax.set_title(f"{N_BLOCKS} equal-count spatial blocks")
ax.grid(alpha=0.15)
savefig(fig, "sekil2_mekansal_bloklar")

# Şekil 3 — rejimler arası havuzlanmış R2
fig, ax = plt.subplots(figsize=(7.0, 3.8))
models = MODEL_ADLARI; xpos = np.arange(len(models))
w = 0.8 / len(REJIMLER)
renk = {"Rastgele": C_RAND, "Mekânsal": C_SPAT, "Eyalet": "#8C8C8C"}
for i_, rj in enumerate(REJIMLER):
    mu = [rep.query("rejim == @rj and model == @m")["R2_havuz"].mean() for m in models]
    sd = [rep.query("rejim == @rj and model == @m")["R2_havuz"].std() for m in models]
    ax.bar(xpos + (i_ - (len(REJIMLER) - 1) / 2) * w, mu, w, yerr=sd, capsize=3,
           color=renk.get(rj, "#999999"), label=f"{rj} CV",
           edgecolor="white", linewidth=0.6)
ax.set_xticks(xpos)
ax.set_xticklabels([m.replace("_", "\n") for m in models])
ax.set_ylabel("Pooled out-of-fold $R^2$"); ax.axhline(0, color="k", lw=0.7)
ax.set_title(f"Random vs spatial cross-validation ({N_REPEAT} repetitions)")
ax.legend(frameon=False, ncol=len(REJIMLER))
savefig(fig, "sekil3_r2_karsilastirma")

# Şekil 4 — yineleme düzeyinde eşleştirilmiş fark (Rastgele − Mekânsal)
fig, ax = plt.subplots(figsize=(6.2, 3.6))
data = []
for m in models:
    r = rep.query("model == @m and rejim == 'Rastgele'").sort_values("tohum")["R2_havuz"].values
    s = rep.query("model == @m and rejim == 'Mekânsal'").sort_values("tohum")["R2_havuz"].values
    data.append(r - s)
bp = ax.boxplot(data, patch_artist=True, widths=0.5)
ax.set_xticks(np.arange(1, len(models) + 1))
ax.set_xticklabels([m.replace("_", "\n") for m in models])
for b in bp["boxes"]:
    b.set(facecolor="#DDE3EE", edgecolor="#33415C")
for i_, d_ in enumerate(data):
    ax.scatter(np.full(len(d_), i_ + 1) + np.random.uniform(-0.09, 0.09, len(d_)),
               d_, s=18, color="#33415C", alpha=0.75, zorder=3, linewidths=0)
ax.axhline(0, color=C_SPAT, lw=1.0, ls="--")
ax.set_ylabel("$R^2_{random} - R^2_{spatial}$ (pooled)")
ax.set_title("Paired optimism gap per repetition")
savefig(fig, "sekil4_iyimserlik_farki")

# Şekil 4b — katlama-içi R2'nin blok-içi varyansa bağımlılığı (artefakt kanıtı)
sub = cv.query("rejim == 'Mekânsal'")
fig, ax = plt.subplots(figsize=(5.6, 3.6))
for m, c in zip(models, ["#4C72B0", "#C44E52", "#55828B", "#8C8C8C"]):
    q = sub.query("model == @m")
    ax.scatter(np.sqrt(q["blok_ici_var"]), q["R2_katlama"], s=14, alpha=0.6,
               color=c, label=m, linewidths=0)
ax.axhline(0, color="k", lw=0.7)
ax.axvline(np.sqrt(VAR_TOPLAM), color="k", ls=":", lw=0.9)
ax.text(np.sqrt(VAR_TOPLAM), ax.get_ylim()[0], " overall SD", fontsize=7, va="bottom")
ax.set_xlabel("Within-block outcome SD"); ax.set_ylabel("Fold-wise $R^2$")
ax.set_title("Fold-wise $R^2$ depends on block variance;\npooled $R^2$ is immune")
ax.legend(frameon=False, fontsize=7)
savefig(fig, "sekil4b_katlama_artefakti")

# Şekil 5 — değişken önemi
fig, ax = plt.subplots(figsize=(6.0, 4.6))
top = imp.head(15).iloc[::-1]
ax.barh(top["degisken"], top["onem_ort"], xerr=top["onem_std"],
        color="#55828B", capsize=2.5, edgecolor="white", linewidth=0.5)
ax.set_xlabel("Decrease in $R^2$ (permutation importance)")
ax.set_title("Permutation importance under spatial block CV (HistGB)")
savefig(fig, "sekil5_degisken_onemi")

# Şekil 6 — Moran's I permütasyon dağılımı
mevcut = [key for key in moran_null if key[0] == "HistGB"] or list(moran_null)[:2]
fig, axes = plt.subplots(1, len(mevcut), figsize=(3.7 * len(mevcut), 3.2), sharey=True)
axes = np.atleast_1d(axes)
for ax, key in zip(axes, mevcut):
    I, null = moran_null[key]
    ax.hist(null, bins=40, color="#C8CFD8", edgecolor="white", linewidth=0.4)
    ax.axvline(I, color=C_SPAT, lw=1.6)
    ax.set_title(f"{key[1]} CV residuals ({key[0]})\nMoran's I = {I:.3f}")
    ax.set_xlabel("Moran's I")
axes[0].set_ylabel("Permutation frequency")
fig.suptitle(f"Residual spatial autocorrelation "
             f"(raw outcome I = {I0:.3f}, 999 permutations)", y=1.04)
savefig(fig, "sekil6_morans_i")

# Şekil 7 — kısmi bağımlılık (ilgi değişkenleri)
ilgi = [c for c in ["log_pestisit_kg", "sik_ruhsal_sikinti", "sosyal_dernek_yogunlugu",
                    "FFRPTH16", "yoksulluk_orani", "medyan_hane_geliri"]
        if c in feat_cols][:4]
if len(ilgi) >= 2:
    mfin = make_models()["HistGB"]; mfin.fit(X, yv)
    fig, axes = plt.subplots(1, len(ilgi), figsize=(2.4 * len(ilgi), 2.8), sharey=True)
    PartialDependenceDisplay.from_estimator(
        mfin, X, [feat_cols.index(c) for c in ilgi], feature_names=feat_cols,
        ax=axes, line_kw={"color": "#2F4858", "lw": 1.6})
    for ax, c in zip(np.atleast_1d(axes), ilgi):
        ax.set_title(c, fontsize=8)
    fig.suptitle("Partial dependence for selected predictors", y=1.06)
    savefig(fig, "sekil7_kismi_bagimlilik")

# ---------------------- 9. DENETİM + KAYNAK RAPORU --------------------------
savetab(pd.DataFrame(DENETIM), "cizelge0_sizinti_denetimi", "Veri kalitesi ve sızıntı denetimi")
kaynak = pd.DataFrame([{"kaynak": k, "durum": v} for k, v in KAYNAK_DURUM.items()])
savetab(kaynak, "cizelge0b_veri_kaynaklari", "Veri kaynağı erişim durumu")

df.to_csv(os.path.join(OUT, "analiz_tablosu.csv"), index=False)
cv.to_csv(os.path.join(OUT, "cv_ham_sonuclar.csv"), index=False)
open(os.path.join(OUT, "calisma_kaydi.txt"), "w").write("\n".join(LOG))

zpath = "/content/sonuclar_paketi.zip"
with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED) as z:
    for root, _, files in os.walk(OUT):
        for fn in files:
            fp = os.path.join(root, fn)
            z.write(fp, os.path.relpath(fp, OUT))

log("=" * 78)
log("BİTTİ")
log(f"  n = {len(df):,} ilçe, p = {len(feat_cols)} değişken, dönem {cdc_donem}")
for _, r in gap.query("olcut == 'R2' and karsilastirma == 'Rastgele vs Mekânsal'").iterrows():
    log(f"  {r['model']:<18} havuzlanmış R2  rastgele {r['rastgele']:.3f} → "
        f"mekansal {r['digeri']:.3f}  (fark {r['fark']:.3f} "
        f"[{r['GA_alt']:.3f}, {r['GA_ust']:.3f}], p={r['p']:.4f})")
for _, r in kazanc.iterrows():
    log(f"  {r['rejim']:<9} {r['model']:<14} ozelliklerin cografya ustune ek katkisi: "
        f"{r['ozelliklerin_ek_katkisi']:+.3f}")
log(f"  paket: {zpath}")
log("=" * 78)

try:
    from google.colab import files as _f
    _f.download(zpath)
except Exception:
    pass