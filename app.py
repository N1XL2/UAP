from pathlib import Path
import altair as alt
import numpy as np
import pandas as pd
import streamlit as st
from model_service import ModelService

MODEL_DIR = Path(__file__).parent / "models"
RISK = ["Low", "Moderate", "High", "Critical"]          # urutan tingkat keparahan
WARNA = ["#3E8E5A", "#C9A227", "#D9722C", "#B3362D"]
MODELS = {"mlp": "MLP", "tabnet": "TabNet"}
GROUPS = {
    "Profil lahan": ["year", "region", "country", "crop", "farm_size_hectares", "farm_type", "soil_type", "irrigation_type"],
    "Teknologi": ["ai_system_used", "technology_stack", "ai_adoption_score", "mechanization_index",
                  "iot_sensor_density_per_ha", "drone_usage_hours_per_month", "satellite_monitoring_score"],
    "Lingkungan dan input": ["avg_temperature_c", "annual_rainfall_mm", "soil_moisture_percent",
                             "fertilizer_kg_per_ha", "pesticide_litre_per_ha", "water_use_m3_per_ha"],
}

st.set_page_config(page_title="Risiko Pertanian", page_icon="🌾", layout="wide")


@st.cache_resource
def load_service():
    return ModelService(MODEL_DIR)


service = load_service()
if not service.ready:
    st.error(f"Model gagal dimuat. Periksa folder models/. {service.error or ''}")
    st.stop()
FIELDS = {f["name"]: f for f in service.get_form_fields()}


def csv(name):
    return pd.read_csv(MODEL_DIR / name)


def bar(df, x, y, color, scale, **kw):
    return alt.Chart(df).mark_bar().encode(
        x=x, y=y, color=alt.Color(color, scale=scale, legend=alt.Legend(orient="top", title=None)), **kw)


MODEL_SCALE = alt.Scale(domain=["MLP", "TabNet"], range=["#1F5C3F", "#A97B45"])


def skala_risiko(label):
    """Penggaris risiko: kategori terpilih diwarnai penuh."""
    cells = "".join(
        f"<div style='flex:1;text-align:center;padding:10px 2px;border-bottom:8px solid {c};"
        f"background:{c if r == label else 'transparent'};color:{'#fff' if r == label else '#5d6b60'};"
        f"font-weight:{700 if r == label else 400}'>{r}</div>" for r, c in zip(RISK, WARNA))
    st.html(f"<div style='display:flex;gap:3px'>{cells}</div>")


def ringkasan():
    st.title("Klasifikasi risiko pertanian")
    st.write("Perbandingan MLP dan TabNet pada data pertanian dengan 21 fitur dan 4 kategori risiko.")
    for col, (k, v) in zip(st.columns(4), [("Data", "75.000"), ("Fitur numerik", "13"),
                                           ("Fitur kategorikal", "8"), ("Kelas risiko", "4")]):
        col.metric(k, v, border=True)
    kiri, kanan = st.columns(2, gap="large")
    with kiri:
        st.subheader("Distribusi kelas asli")
        d = pd.DataFrame({"Kelas": RISK, "Persen": [4.09, 78.74, 17.01, 0.16]})
        st.altair_chart(bar(d, alt.X("Persen:Q", title="%"), alt.Y("Kelas:N", sort=RISK, title=None),
                            "Kelas:N", alt.Scale(domain=RISK, range=WARNA), tooltip=["Kelas", "Persen"]))
        st.caption("Sangat tidak seimbang. Oversampling hanya diterapkan pada data latih.")
    with kanan:
        st.subheader("Skor pada data uji")
        m = csv("comparison_metrics.csv").melt("Model", var_name="Metrik", value_name="Skor")
        st.altair_chart(bar(m, alt.X("Metrik:N", title=None), alt.Y("Skor:Q", scale=alt.Scale(domain=[0, 1])),
                            "Model:N", MODEL_SCALE, xOffset="Model:N", tooltip=["Model", "Metrik", "Skor"]))


def tunggal():
    st.title("Uji satu data")
    with st.form("form"):
        values = {}
        for tab, names in zip(st.tabs(list(GROUPS)), GROUPS.values()):
            cols = tab.columns(3)
            for i, n in enumerate(names):
                f = FIELDS[n]
                if f["kind"] == "number":
                    d = int(f["default"]) if n == "year" else float(f["default"])
                    values[n] = cols[i % 3].number_input(f["label"], value=d)
                else:
                    values[n] = cols[i % 3].selectbox(f["label"], f["options"])
        kirim = st.form_submit_button("Prediksi risiko", type="primary")
    if not kirim:
        st.info("Isi ketiga tab, lalu tekan Prediksi risiko. Nilai awal memakai median data latih.")
        return
    res = service.predict(values)
    for col, (key, nama) in zip(st.columns(2, gap="large"), MODELS.items()):
        r = res[key]
        with col:
            st.subheader(f"{nama}: {r['prediction']}")
            skala_risiko(r["prediction"])
            st.caption(f"Keyakinan {r['confidence']:.1f}%")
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
        st.altair_chart(alt.Chart(e).mark_bar(color="#A97B45").encode(
            x=alt.X("importance:Q", title="Bobot atensi"), y=alt.Y("feature:N", sort="-x", title=None)))
        st.caption("Bobot atensi model, bukan bukti hubungan sebab akibat.")


def template():
    rng = np.random.default_rng(42)
    return pd.DataFrame([{n: (f["default"] if f["kind"] == "number" else rng.choice(f["options"]))
                          for n, f in FIELDS.items()} for _ in range(5)])


def batch():
    st.title("Uji banyak data")
    st.write("Unggah CSV berisi 21 kolom fitur. Jika ada kolom `risk_category`, akurasinya ikut dihitung.")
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
    st.title("Evaluasi model")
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
                color=alt.Color("Proporsi:Q", scale=alt.Scale(scheme="greens"), legend=None))
                + base.mark_text(fontSize=14).encode(text="Jumlah:Q", color=alt.condition(
                    "datum.Proporsi > 0.55", alt.value("white"), alt.value("black"))), height=320)
    st.subheader("F1 per kelas")
    f1 = csv("class_f1_comparison.csv").melt("Kelas", var_name="Model", value_name="F1")
    st.altair_chart(bar(f1, alt.X("Kelas:N", sort=RISK, title=None), "F1:Q", "Model:N",
                        MODEL_SCALE, xOffset="Model:N"))
    st.subheader("Waktu training (detik)")
    st.dataframe(csv("training_time.csv"), hide_index=True)


st.navigation([
    st.Page(ringkasan, title="Ringkasan", default=True),
    st.Page(tunggal, title="Uji satu data"),
    st.Page(batch, title="Uji banyak data"),
    st.Page(evaluasi, title="Evaluasi model"),
], position="top").run()
