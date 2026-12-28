from pathlib import Path
import altair as alt
import numpy as np
import pandas as pd
import streamlit as st
from model_service import ModelService

MODEL_DIR = Path(__file__).parent / "models"
RISK = ["Low", "Moderate", "High", "Critical"]          # urutan tingkat keparahan
WARNA = ["#47c6a5", "#7768ee", "#f0a65a", "#df6d65"]
MODELS = {"mlp": "MLP", "tabnet": "TabNet"}
GROUPS = {
    "Profil lahan": ["year", "region", "country", "crop", "farm_size_hectares", "farm_type", "soil_type", "irrigation_type"],
    "Teknologi": ["ai_system_used", "technology_stack", "ai_adoption_score", "mechanization_index",
                  "iot_sensor_density_per_ha", "drone_usage_hours_per_month", "satellite_monitoring_score"],
    "Lingkungan dan input": ["avg_temperature_c", "annual_rainfall_mm", "soil_moisture_percent",
                             "fertilizer_kg_per_ha", "pesticide_litre_per_ha", "water_use_m3_per_ha"],
}

st.set_page_config(page_title="AgriRisk AI", page_icon="🌾", layout="wide")


@st.cache_resource
def load_service():
    return ModelService(MODEL_DIR)


service = load_service()
if not service.ready:
    st.error(f"Model gagal dimuat. Periksa folder models/. {service.error or ''}")
    st.stop()
FIELDS = {f["name"]: f for f in service.get_form_fields()}


EXTRA = """
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@500;700;800&display=swap');
@import url('https://cdn.jsdelivr.net/npm/bootstrap-icons@1.11.3/font/bootstrap-icons.min.css');
"""
EXTRA_END = """
.block-container{max-width:1300px;padding-top:4rem}
h1,h2,h3{font-family:Manrope,sans-serif!important}
[data-testid="stBaseButton-primaryFormSubmit"],[data-testid="stBaseButton-primary"]{background:#7768ee;border-color:#7768ee}
.risk-name,.stat-value,.form-section-head h3,.step-number{font-family:Manrope,"DM Sans",sans-serif!important}
[data-testid="stForm"]{border:0;padding:0}
[data-testid="stVerticalBlockBorderWrapper"]{background:#fff}
.st-key-s1,.st-key-s2,.st-key-s3{background:#fff;border-radius:15px}
@media(max-width:760px){.welcome-row h1{font-size:28px!important}}
"""


CSS = r"""
:root{--ink:#20233a;--muted:#85899d;--line:#ececf3;--paper:#f7f8fc;--purple:#7768ee;--purple-dark:#6655df;--navy:#20233d;--green:#47c6a5}*{box-sizing:border-box}body{margin:0;background:var(--paper);color:var(--ink);font-family:'DM Sans',sans-serif;font-size:14px}.app-shell{min-height:100vh}.sidebar{width:252px;background:var(--navy);color:#fff;position:fixed;inset:0 auto 0 0;padding:28px 18px;display:flex;flex-direction:column;z-index:20}.brand{display:flex;align-items:center;gap:11px;color:#fff;text-decoration:none;font:800 20px Manrope,sans-serif;padding:0 10px 42px}.brand-mark{height:34px;width:34px;border-radius:11px;background:linear-gradient(135deg,#9b8fff,#6555e4);display:grid;place-items:center;font-size:16px}.brand-ai{color:#a99fff}.nav-caption{font-size:10px;letter-spacing:1.5px;font-weight:700;color:#777c9c;padding:0 12px 12px}.side-nav{display:grid;gap:6px}.side-nav .nav-link{display:flex;align-items:center;gap:13px;color:#aeb2c9;padding:12px 13px;border-radius:10px;font-weight:500;transition:.2s}.side-nav .nav-link i{font-size:17px}.side-nav .nav-link:hover,.side-nav .nav-link.active{background:rgba(132,117,255,.17);color:#fff}.side-nav .nav-link.active{box-shadow:inset 3px 0 #9588ff}.sidebar-bottom{margin-top:auto}.status-card{display:flex;align-items:center;gap:11px;background:rgba(255,255,255,.06);border:1px solid rgba(255,255,255,.07);border-radius:12px;padding:13px}.status-dot,.live-pill span{width:7px;height:7px;border-radius:50%;background:#4fd1a1;box-shadow:0 0 0 4px rgba(79,209,161,.13)}.status-card strong,.status-card small{display:block}.status-card strong{font-size:11px}.status-card small{font-size:10px;color:#9298b4;margin-top:3px}.sidebar-foot{color:#7f84a2;font-size:10px;line-height:1.7;padding:20px 8px 0}.sidebar-foot span{color:#5f6585}.main-area{margin-left:252px;min-height:100vh}.topbar{height:72px;background:#fff;border-bottom:1px solid var(--line);display:flex;align-items:center;justify-content:space-between;padding:0 42px;position:sticky;top:0;z-index:10}.breadcrumb-label{font-size:12px;color:#9a9db0}.breadcrumb-label i{font-size:9px;margin:0 9px}.breadcrumb-label span{color:#34374f;font-weight:600}.topbar-right{display:flex;align-items:center;gap:20px}.live-pill{font-size:9px;letter-spacing:1px;color:#7d8298;font-weight:700;display:flex;align-items:center;gap:9px}.live-pill span{width:6px;height:6px}.avatar{width:34px;height:34px;border-radius:50%;background:#eeeaff;color:#6c5de5;display:grid;place-items:center;font-size:11px;font-weight:700}.page-content{padding:38px 42px 20px;max-width:1500px;margin:auto}.welcome-row{display:grid;grid-template-columns:1.3fr .7fr;align-items:center;min-height:270px;background:linear-gradient(110deg,#fff 55%,#f0efff);border:1px solid var(--line);border-radius:18px;padding:34px 42px;overflow:hidden;position:relative}.eyebrow{font-size:9px;letter-spacing:1.55px;color:#8b8da4;font-weight:700;margin-bottom:12px}.eyebrow-line{display:inline-block;width:20px;height:2px;background:var(--purple);vertical-align:middle;margin-right:8px}.welcome-row h1,.page-intro h1{font:800 clamp(29px,3vw,42px)/1.13 Manrope,sans-serif;letter-spacing:-1.7px;margin:0 0 12px}.welcome-row h1 span{color:var(--purple)}.lead-copy,.page-intro p{color:#85899c;line-height:1.75;max-width:560px;font-size:13px}.hero-actions{display:flex;align-items:center;gap:24px;margin-top:22px}.btn-primary-soft{background:var(--purple);color:#fff;border:0;border-radius:9px;padding:12px 17px;font-size:12px;font-weight:700;box-shadow:0 8px 18px #7768ee30}.btn-primary-soft:hover{background:var(--purple-dark);color:#fff;transform:translateY(-1px)}.text-link{color:#6d60dc;text-decoration:none;font-size:11px;font-weight:700}.text-link i{margin-left:5px}.hero-art{height:220px;position:relative;display:grid;place-items:center}.orbit{position:absolute;border:1px solid #d9d5ff;border-radius:50%;transform:rotate(-24deg)}.orbit-one{width:220px;height:140px}.orbit-two{width:270px;height:180px;transform:rotate(25deg)}.hero-plant{width:116px;height:116px;border-radius:36px;background:linear-gradient(145deg,#9386ff,#6252df);display:grid;place-items:center;color:white;font-size:55px;box-shadow:0 20px 40px #7668e84d;transform:rotate(-8deg)}.float-chip{position:absolute;background:#fff;padding:10px 13px;border-radius:9px;box-shadow:0 8px 25px #34345c12;font-size:10px;font-weight:700;color:#656981}.float-chip i{color:var(--purple);margin-right:6px}.chip-top{top:26px;right:5px}.chip-bottom{bottom:18px;left:8px}.section-head{display:flex;align-items:end;justify-content:space-between;margin:30px 0 16px}.section-head h2{font:700 19px Manrope,sans-serif;margin:0;letter-spacing:-.5px}.section-note{font-size:10px;color:#9a9db0}.stats-grid{display:grid;grid-template-columns:repeat(4,1fr);gap:14px}.stat-card,.model-card,.panel-card{background:#fff;border:1px solid var(--line);border-radius:14px;padding:19px}.stat-top{display:flex;align-items:center;justify-content:space-between;color:#85899c;font-size:11px}.stat-icon{width:33px;height:33px;border-radius:10px;display:grid;place-items:center;font-size:15px}.purple{background:#f0edff;color:#7768ee}.blue{background:#eaf5ff;color:#55a6e8}.green{background:#e9faf5;color:#37b994}.orange{background:#fff4e8;color:#e49a4d}.stat-value{font:800 27px Manrope,sans-serif;margin:12px 0 3px;letter-spacing:-1px}.stat-foot{font-size:10px;color:#a0a3b4}.model-grid{display:grid;grid-template-columns:repeat(2,1fr);gap:14px}.model-card{padding:22px;transition:.2s}.model-card:hover{transform:translateY(-3px);box-shadow:0 12px 30px #34345c0c}.model-card-head{display:flex;align-items:center;justify-content:space-between;margin-bottom:18px}.model-symbol{height:42px;width:42px;border-radius:12px;display:grid;place-items:center;font-size:19px}.symbol-purple{background:#f0edff;color:#7768ee}.symbol-blue{background:#eaf5ff;color:#55a6e8}.model-tag,.mini-label{font-size:8px;letter-spacing:1.2px;color:#999bb0;font-weight:700}.model-card h3,.panel-title h3,.insight-panel h3{font:700 15px Manrope,sans-serif;margin:0 0 8px}.model-card p,.panel-title p{color:#9295a8;font-size:11px;line-height:1.7;margin:0}.model-meta{display:flex;gap:18px;color:#85899c;font-size:10px;margin:17px 0}.model-meta i{color:var(--purple);margin-right:4px}.card-arrow{display:flex;justify-content:space-between;border-top:1px solid var(--line);padding-top:13px;text-decoration:none;color:#6d60dc;font-size:10px;font-weight:700}.chart-grid{display:grid;grid-template-columns:1.1fr .9fr;gap:14px}.panel-title{display:flex;justify-content:space-between;align-items:start;margin-bottom:16px}.chart-wrap{height:245px;max-width:420px;margin:auto}.insight-panel{background:linear-gradient(145deg,#fff,#f7f5ff)}.insight-icon{height:38px;width:38px;border-radius:11px;background:#eeeaff;color:#7567e8;display:grid;place-items:center;font-size:17px;margin-bottom:18px}.insight-panel h3{font-size:18px;max-width:250px;line-height:1.4}.insight-panel p{font-size:11px;line-height:1.8;color:#85899c;margin-top:10px}.insight-foot{border-top:1px solid #e9e6fa;padding-top:14px;margin-top:18px;font-size:10px;color:#6f65c8}.insight-foot i{margin-right:6px}.page-intro{margin:8px 0 28px}.page-intro h1{font-size:32px}.page-intro p{max-width:720px}.prediction-form{display:grid;gap:15px}.form-section{background:#fff;border:1px solid var(--line);border-radius:15px;padding:24px}.form-section-head{display:flex;align-items:center;gap:13px;margin-bottom:22px}.step-number{height:34px;width:34px;border-radius:10px;background:#f0edff;color:#7566e8;display:grid;place-items:center;font:700 12px Manrope}.form-section-head h3{font:700 15px Manrope;margin:0 0 4px}.form-section-head p{font-size:10px;color:#9a9db0;margin:0}.form-grid{display:grid;grid-template-columns:repeat(3,1fr);gap:17px}.field-group label{font-size:10px;color:#666a80;font-weight:700;margin-bottom:7px}.form-control,.form-select{border-color:#e9eaf1;border-radius:8px;min-height:42px;font-size:11px;color:#464a60}.form-control:focus,.form-select:focus{border-color:#a49aff;box-shadow:0 0 0 3px #7768ee14}.form-submit-row{display:flex;align-items:center;justify-content:space-between;padding:7px 2px;color:#a0a3b3;font-size:10px}.notice-card{display:flex;gap:14px;background:#f2f0ff;border:1px solid #e8e4ff;border-radius:12px;padding:17px;color:#7568d8}.notice-card>i{font-size:19px}.notice-card strong{font-size:12px;color:#4c477e}.notice-card p{font-size:11px;color:#777b96;margin:5px 0 0;line-height:1.7}.notice-card code{color:#5c50c4}.results-section{margin-top:35px}.results-section h2{font:700 22px Manrope;margin:0}.result-caption{font-size:11px;color:#9295a8}.result-grid{display:grid;grid-template-columns:repeat(2,1fr);gap:14px;margin-top:18px}.result-card{background:#fff;border:1px solid var(--line);border-radius:14px;padding:22px}.result-head{display:flex;justify-content:space-between;color:#85899c;font-size:11px;font-weight:700}.result-model-icon{color:var(--purple)}.risk-name{font:800 29px Manrope;margin:18px 0 15px}.risk-critical{color:#df6d65}.risk-high{color:#e69b4b}.risk-low{color:#39b991}.risk-moderate{color:#7768ee}.confidence-row{display:flex;justify-content:space-between;font-size:10px;color:#85899c}.confidence-row strong{color:#35384f}.confidence-progress{height:5px;background:#f0f0f5;margin:8px 0 18px}.confidence-progress .progress-bar{background:var(--purple)}.probability-list{display:grid;gap:8px}.probability-item{display:flex;justify-content:space-between;font-size:10px;color:#888ca0}.evaluation-grid,.about-grid{display:grid;grid-template-columns:repeat(2,1fr);gap:15px}.data-table{font-size:10px;white-space:nowrap}.data-table th{color:#9295a8;font-weight:700;border-bottom-color:#ececf3}.data-table td{color:#555970}.empty-state,.small-muted{font-size:11px;color:#9a9db0}.about-hero{display:flex;align-items:center;gap:22px;background:linear-gradient(110deg,#fff,#f1efff);border:1px solid var(--line);border-radius:15px;padding:28px;margin-bottom:15px}.about-icon{height:72px;width:72px;flex:0 0 72px;border-radius:20px;background:#7768ee;color:#fff;display:grid;place-items:center;font-size:32px}.about-hero h2{font:700 20px Manrope;margin:5px 0 8px}.about-hero p{font-size:11px;color:#898da1;margin:0;line-height:1.7}.process-list{list-style:none;padding:0;margin:20px 0 0;display:grid;gap:14px}.process-list li{display:flex;gap:12px;align-items:start;color:#777b90;font-size:11px;line-height:1.6}.process-list li span{color:#7768ee;font-weight:700}.feature-count{display:flex;align-items:center;gap:15px;padding:15px 0;border-bottom:1px solid var(--line)}.feature-count strong{font:800 26px Manrope;color:#7768ee}.feature-count span{font-size:11px;color:#777b90}.footer{display:flex;justify-content:space-between;color:#a2a5b4;font-size:9px;padding:30px 2px 10px}.mobile-menu{display:none;border:0;background:none;font-size:22px;color:#444}.alert{font-size:12px}.evaluation-grid .panel-card{min-width:0}@media(max-width:1100px){.page-content{padding:28px 25px}.topbar{padding:0 25px}.stats-grid{grid-template-columns:repeat(2,1fr)}.form-grid{grid-template-columns:repeat(2,1fr)}}@media(max-width:760px){.sidebar{transform:translateX(-100%);transition:.25s}.sidebar.open{transform:translateX(0)}.main-area{margin-left:0}.mobile-menu{display:block}.topbar{height:62px;padding:0 17px}.page-content{padding:22px 16px}.welcome-row{grid-template-columns:1fr;padding:27px 23px}.hero-art{height:160px;margin-top:10px}.hero-plant{width:85px;height:85px;font-size:42px}.orbit-one{width:180px;height:110px}.orbit-two{width:220px;height:145px}.stats-grid{gap:9px}.stat-card{padding:14px}.stat-value{font-size:22px}.model-grid,.chart-grid,.evaluation-grid,.about-grid,.result-grid{grid-template-columns:1fr}.form-grid{grid-template-columns:1fr}.form-section{padding:18px}.form-submit-row{align-items:start;gap:15px;flex-direction:column}.footer{gap:10px;flex-direction:column}.live-pill{display:none}.about-hero{align-items:start;padding:20px}.about-icon{height:54px;width:54px;flex-basis:54px;font-size:24px}}
.explain-list{display:grid;gap:13px}.explain-row{display:grid;grid-template-columns:190px 1fr 45px;align-items:center;gap:12px;font-size:10px;color:#73778d}.explain-row strong{text-align:right;color:#4b4f66}.explain-track{height:7px;background:#f0eff8;border-radius:20px;overflow:hidden}.explain-fill{height:100%;background:linear-gradient(90deg,#9b8eff,#6d5de4);border-radius:20px}@media(max-width:760px){.explain-row{grid-template-columns:115px 1fr 38px}}
.stApp{background:#f7f8fc;color:#20233a}
.status-card strong{color:#fff!important}
.stApp header{background:transparent}
[data-testid="stSidebar"]{background:#20233d!important}
[data-testid="stSidebarNav"] a span,[data-testid="stSidebarHeader"] button span{color:#fff!important}
[data-testid="stSidebarNav"] a:hover,[data-testid="stSidebarNav"] a[aria-current="page"]{background:#474b66!important}
"""
LOGO = "data:image/svg+xml;base64,PHN2ZyB4bWxucz0naHR0cDovL3d3dy53My5vcmcvMjAwMC9zdmcnIHdpZHRoPScxNzAnIGhlaWdodD0nMzQnPjxyZWN0IHdpZHRoPSczNCcgaGVpZ2h0PSczNCcgcng9JzExJyBmaWxsPScjNzc2OGVlJy8+PGcgZmlsbD0nI2ZmZic+PHJlY3QgeD0nOScgeT0nOScgd2lkdGg9JzcnIGhlaWdodD0nOScvPjxyZWN0IHg9JzE4JyB5PSc5JyB3aWR0aD0nNycgaGVpZ2h0PSc1Jy8+PHJlY3QgeD0nOScgeT0nMjAnIHdpZHRoPSc3JyBoZWlnaHQ9JzUnLz48cmVjdCB4PScxOCcgeT0nMTYnIHdpZHRoPSc3JyBoZWlnaHQ9JzknLz48L2c+PHRleHQgeD0nNDQnIHk9JzIzJyBmb250LWZhbWlseT0nc2Fucy1zZXJpZicgZm9udC13ZWlnaHQ9JzgwMCcgZm9udC1zaXplPScxOCcgZmlsbD0nI2ZmZic+QWdyaVJpc2sgPHRzcGFuIGZpbGw9JyNhOTlmZmYnPkFJPC90c3Bhbj48L3RleHQ+PC9zdmc+Cg=="


def html(x):
    st.html(x)


def intro(eyebrow, title, text):
    html(f"<div class='page-intro'><div class='eyebrow'>{eyebrow}</div><h1>{title}</h1><p>{text}</p></div>")


def head(eyebrow, title):
    html(f"<div class='section-head'><div><div class='eyebrow'>{eyebrow}</div><h2>{title}</h2></div></div>")


def csv(name):
    return pd.read_csv(MODEL_DIR / name)


def bar(df, x, y, color, scale, **kw):
    return alt.Chart(df).mark_bar().encode(
        x=x, y=y, color=alt.Color(color, scale=scale, legend=alt.Legend(orient="top", title=None)), **kw)


MODEL_SCALE = alt.Scale(domain=["MLP", "TabNet"], range=["#7768ee", "#55a6e8"])


def overview():
    html("<section class='welcome-row'><div><div class='eyebrow'><span class='eyebrow-line'></span> AGRICULTURE INTELLIGENCE PLATFORM</div>"
         "<h1>Risk insights,<br><span>built for foresight.</span></h1><p class='lead-copy'>An intelligent view of agricultural risk patterns using "
         "machine learning models trained on modern farming data.</p></div><div class='hero-art'><div class='orbit orbit-one'></div>"
         "<div class='orbit orbit-two'></div><div class='hero-plant'><i class='bi bi-flower1'></i></div><div class='float-chip chip-top'>"
         "<i class='bi bi-activity'></i> Risk analytics</div><div class='float-chip chip-bottom'><i class='bi bi-cpu'></i> MLP + TabNet</div></div></section>")
    st.page_link(PAGES["predict"], label="Run a prediction", icon=":material/auto_fix_high:")
    head("AT A GLANCE", "Dataset overview")
    html("<div class='stats-grid'>" + "".join(
        f"<div class='stat-card'><div class='stat-top'><span>{a}</span><span class='stat-icon {c}'><i class='bi bi-{i}'></i></span></div>"
        f"<div class='stat-value'>{v}</div><div class='stat-foot'>{f}</div></div>" for a, v, f, c, i in [
            ("Total records", "75,000", "Agriculture records", "purple", "database"),
            ("Original columns", "36", "Dataset attributes", "blue", "layout-three-columns"),
            ("Model features", "21", "13 numeric, 8 categorical", "green", "diagram-3"),
            ("Risk categories", "04", "Critical, High, Low, Moderate", "orange", "shield-check")]) + "</div>")
    head("MODEL WORKSPACE", "Two models. One objective.")
    html("<div class='model-grid'>" + "".join(
        f"<div class='model-card'><div class='model-card-head'><div class='model-symbol symbol-{c}'><i class='bi bi-{i}'></i></div>"
        f"<span class='model-tag'>{t}</span></div><h3>{n}</h3><p>{d}</p></div>" for c, i, t, n, d in [
            ("purple", "bezier2", "DEEP LEARNING", "Multi-Layer Perceptron", "A feedforward neural network with stacked dense layers, batch normalization and dropout."),
            ("blue", "grid-3x3-gap", "ATTENTIVE LEARNING", "TabNet Classifier", "Attention-based tabular learning that uses sequential feature selection for predictions.")]) + "</div>")
    head("DATA DISTRIBUTION", "Risk category composition")
    left, right = st.columns([1.2, 1])
    with left, st.container(border=True):
        d = pd.DataFrame({"Class": ["Moderate", "High", "Low", "Critical"], "Percent": [78.74, 17.01, 4.09, 0.16]})
        st.altair_chart(alt.Chart(d).mark_arc(innerRadius=85).encode(
            theta="Percent:Q", tooltip=["Class", "Percent"],
            color=alt.Color("Class:N", scale=alt.Scale(domain=list(d.Class), range=["#7768ee", "#55a6e8", "#47c6a5", "#f0a65a"]),
                            legend=alt.Legend(orient="bottom", title=None))).properties(height=270))
    with right:
        html("<div class='panel-card insight-panel'><div class='insight-icon'><i class='bi bi-lightbulb'></i></div><div class='eyebrow'>KEY OBSERVATION</div>"
             "<h3>Imbalanced target classes</h3><p>The original dataset is dominated by the <strong>Moderate</strong> category. Random oversampling "
             "was applied only to the training split, before preprocessing.</p><div class='insight-foot'>Validation and test data remain unchanged.</div></div>")


def tunggal():
    intro("INTERACTIVE AI TOOL", "Predict agricultural risk",
          "Enter the farm and technology characteristics below. Both trained models will analyze the same input.")
    with st.form("form"):
        values = {}
        sections = [("Farm profile", "Basic location and cultivation information"),
                    ("Smart agriculture adoption", "Technology usage and digital farming indicators"),
                    ("Environmental & resource factors", "Climate, soil and farm input indicators")]
        for num, ((title, sub), names) in enumerate(zip(sections, GROUPS.values()), 1):
            with st.container(border=True, key=f"s{num}"):
                html(f"<div class='form-section-head' style='margin:0'><span class='step-number'>0{num}</span><div><h3>{title}</h3><p>{sub}</p></div></div>")
                cols = st.columns(3)
                for i, n in enumerate(names):
                    f = FIELDS[n]
                    if f["kind"] == "number":
                        d = int(f["default"]) if n == "year" else float(f["default"])
                        values[n] = cols[i % 3].number_input(f["label"], value=d)
                    else:
                        values[n] = cols[i % 3].selectbox(f["label"], f["options"])
        kirim = st.form_submit_button("Analyze risk", type="primary")
    if not kirim:
        st.info("Isi data, lalu tekan Analyze risk. Nilai awal memakai median data latih.")
        return
    res = service.predict(values)
    for col, (key, nama) in zip(st.columns(2, gap="large"), MODELS.items()):
        r = res[key]
        with col:
            rows = "".join(f"<div class='probability-item'><span>{p['label']}</span><span>{p['value']:.1f}%</span></div>" for p in r["probabilities"])
            html(f"<div class='result-card'><div class='result-head'><span>{nama}</span><i class='bi bi-cpu result-model-icon'></i></div>"
                 f"<div class='risk-name risk-{r['prediction'].lower()}'>{r['prediction']}</div><div class='confidence-row'><span>Prediction confidence</span>"
                 f"<strong>{r['confidence']:.1f}%</strong></div><div style='height:5px;background:#f0f0f5;margin:8px 0 18px'><div style='height:5px;"
                 f"width:{r['confidence']}%;background:#7768ee'></div></div><div class='probability-list'>{rows}</div></div>")
    if res["mlp"]["prediction"] != res["tabnet"]["prediction"]:
        st.warning("Kedua model tidak sepakat. Perlakukan hasil ini dengan hati-hati.")
    prob = pd.DataFrame([{"Kelas": p["label"], "Persen": p["value"], "Model": n}
                         for k, n in MODELS.items() for p in res[k]["probabilities"]])
    st.subheader("Probabilitas per kelas")
    st.altair_chart(bar(prob, alt.X("Kelas:N", sort=RISK, title=None), alt.Y("Persen:Q", title="%"),
                        "Model:N", MODEL_SCALE, xOffset="Model:N", tooltip=["Model", "Kelas", "Persen"]))
    if res["explanation"]:
        st.subheader("Fitur yang paling diperhatikan TabNet")
        e = pd.DataFrame(res["explanation"])
        st.altair_chart(alt.Chart(e).mark_bar(color="#7768ee").encode(
            x=alt.X("importance:Q", title="Bobot atensi"), y=alt.Y("feature:N", sort="-x", title=None)))
        st.caption("Bobot atensi model, bukan bukti hubungan sebab akibat.")


def template():
    rng = np.random.default_rng(42)
    return pd.DataFrame([{n: (f["default"] if f["kind"] == "number" else rng.choice(f["options"]))
                          for n, f in FIELDS.items()} for _ in range(5)])


def batch():
    intro("BATCH TESTING", "Batch risk prediction", "Unggah CSV berisi 21 kolom fitur. Jika ada kolom `risk_category`, akurasinya ikut dihitung.")
    st.download_button("Unduh contoh CSV", template().to_csv(index=False), "contoh_batch.csv", "text/csv")
    file = st.file_uploader("File CSV", type="csv")
    if not file:
        return
    try:
        df = pd.read_csv(file)
    except Exception as exc:
        st.error(f"CSV tidak bisa dibaca: {exc}")
        return
    wajib = service.metadata["feature_columns"]
    hilang = [c for c in wajib if c not in df.columns]
    if hilang or df.empty:
        st.error("Kolom belum ada: " + ", ".join(hilang) if hilang else "File tidak berisi data.")
        return
    bersih = df.copy()
    for n, f in FIELDS.items():
        if f["kind"] == "number":
            bersih[n] = pd.to_numeric(df[n], errors="coerce")
            rusak = int((bersih[n].isna() & df[n].notna()).sum())
            if rusak:
                st.warning(f"{n}: {rusak} nilai bukan angka, diganti median.")
        else:
            asing = int((~df[n].astype(str).isin(f["options"]) & df[n].notna()).sum())
            if asing:
                st.warning(f"{n}: {asing} nilai tidak dikenal model.")
    hasil = pd.concat([df, service.predict_batch(bersih)], axis=1)

    sepakat = (hasil.prediksi_mlp == hasil.prediksi_tabnet).mean()
    a, b = st.columns(2)
    a.metric("Jumlah baris", f"{len(hasil):,}", border=True)
    b.metric("Kedua model sepakat", f"{sepakat:.1%}", border=True)
    jumlah = pd.DataFrame([{"Kelas": r, "Model": n, "Jumlah": int((hasil[f"prediksi_{k}"] == r).sum())}
                           for k, n in MODELS.items() for r in RISK])
    st.altair_chart(bar(jumlah, alt.X("Kelas:N", sort=RISK, title=None), "Jumlah:Q",
                        "Model:N", MODEL_SCALE, xOffset="Model:N"))
    if "risk_category" in df:
        ada = df.risk_category.isin(RISK)
        if ada.any():
            st.subheader("Evaluasi terhadap label asli")
            for col, (k, n) in zip(st.columns(2), MODELS.items()):
                y, p = df.risk_category[ada], hasil.loc[ada, f"prediksi_{k}"]
                col.metric(f"Akurasi {n}", f"{(y == p).mean():.1%}")
                col.dataframe(pd.crosstab(y, p, rownames=["Asli"], colnames=["Prediksi"])
                              .reindex(index=RISK, columns=RISK, fill_value=0))
    st.dataframe(hasil, hide_index=True)
    st.download_button("Unduh hasil prediksi", hasil.to_csv(index=False), "hasil_prediksi.csv",
                       "text/csv", type="primary")


def evaluasi():
    intro("MODEL PERFORMANCE", "Model evaluation", "Performance of both models on the test data.")
    for tab, (k, n) in zip(st.tabs(list(MODELS.values())), MODELS.items()):
        with tab:
            st.subheader("Classification report")
            st.dataframe(csv(f"classification_report_{k}.csv"), hide_index=True)
            st.subheader("Confusion matrix")
            cm = csv(f"confusion_matrix_{k}.csv")
            cm = cm.set_index(cm.columns[0]).loc[RISK, RISK]
            d = cm.rename_axis("Asli").reset_index().melt("Asli", var_name="Prediksi", value_name="Jumlah")
            d["Proporsi"] = d.Jumlah / d.groupby("Asli").Jumlah.transform("sum")
            base = alt.Chart(d).encode(x=alt.X("Prediksi:N", sort=RISK), y=alt.Y("Asli:N", sort=RISK))
            st.altair_chart(base.mark_rect().encode(
                color=alt.Color("Proporsi:Q", scale=alt.Scale(scheme="purples"), legend=None))
                + base.mark_text(fontSize=14).encode(text="Jumlah:Q", color=alt.condition(
                    "datum.Proporsi > 0.55", alt.value("white"), alt.value("black"))), height=320)
    st.subheader("F1 per kelas")
    f1 = csv("class_f1_comparison.csv").melt("Kelas", var_name="Model", value_name="F1")
    st.altair_chart(bar(f1, alt.X("Kelas:N", sort=RISK, title=None), "F1:Q", "Model:N",
                        MODEL_SCALE, xOffset="Model:N"))
    st.subheader("Waktu training (detik)")
    st.dataframe(csv("training_time.csv"), hide_index=True)


def about():
    intro("PROJECT DOCUMENTATION", "About AgriRisk AI", "A machine-learning research project for classifying agricultural risk categories from farm, technology, environmental and resource attributes.")
    html("<div class='about-hero'><div class='about-icon'><i class='bi bi-flower3'></i></div><div><span class='model-tag'>TABULAR MACHINE LEARNING</span>"
         "<h2>Understanding agricultural risk through data</h2><p>The system compares Multi-Layer Perceptron and TabNet to classify records into Critical, High, Low and Moderate.</p></div></div>")
    steps = ["Define predictors and target <code>risk_category</code>.", "Split into training, validation and test sets using stratification.",
             "Apply Random Oversampling to training data only, before preprocessing.", "Fit separate preprocessing pipelines for MLP and TabNet.",
             "Train, evaluate and compare both models."]
    html("<div class='about-grid'><div class='panel-card'><div class='eyebrow'>DATA PREPARATION</div><h3>Leakage-aware workflow</h3><ol class='process-list'>"
         + "".join(f"<li><span>0{i}</span> {t}</li>" for i, t in enumerate(steps, 1))
         + "</ol></div><div class='panel-card'><div class='eyebrow'>MODEL INPUTS</div><h3>21 selected features</h3><div class='feature-count'><strong>13</strong><span>Numeric attributes</span></div>"
         "<div class='feature-count'><strong>08</strong><span>Categorical attributes</span></div><p class='small-muted'>Risk scores, production and yield outcomes, profit and recommended action were excluded to reduce target leakage.</p></div></div>")
    html("<div class='notice-card'><i class='bi bi-exclamation-triangle'></i><div><strong>Research prototype disclaimer</strong><p>Predictions reflect patterns learned from a research dataset and are not verified real-world risk assessments.</p></div></div>")


PAGES = {
    "overview": st.Page(overview, title="Overview", icon=":material/dashboard:", default=True),
    "predict": st.Page(tunggal, title="Risk prediction", icon=":material/auto_fix_high:"),
    "batch": st.Page(batch, title="Batch prediction", icon=":material/table_view:"),
    "evaluation": st.Page(evaluasi, title="Model evaluation", icon=":material/trending_up:"),
    "about": st.Page(about, title="About project", icon=":material/info:"),
}
gaya = "\n".join(b for b in (EXTRA + CSS + EXTRA_END).splitlines() if b.strip())
st.markdown(f"<style>{gaya}</style>", unsafe_allow_html=True)
st.logo(LOGO, size="large")
page = st.navigation(list(PAGES.values()))
st.sidebar.html("<div class='status-card'><div class='status-dot'></div><div><strong>AI system status</strong><small>Models loaded</small></div></div>")
page.run()
