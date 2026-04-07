import streamlit as st
import numpy as np
import pandas as pd
import joblib
from PIL import Image
import plotly.express as px

# ==========================================
# PAGE CONFIG
# ==========================================
st.set_page_config(page_title="Alpukat Ripeness - Manual Step analysis", page_icon="🥑", layout="wide")

# Custom Styling
st.markdown("""
<style>
    .math-step {
        background-color: #f0f4f8;
        padding: 15px;
        border-radius: 10px;
        border-left: 5px solid #2e7d32;
        font-family: 'Source Code Pro', monospace;
        margin-bottom: 20px;
    }
    .result-highlight {
        background-color: #e8f5e9;
        padding: 10px;
        border-radius: 5px;
        font-weight: bold;
        color: #1b5e20;
    }
    .step-title {
        color: #2e7d32;
        border-bottom: 2px solid #a5d6a7;
        padding-bottom: 5px;
        margin-top: 30px;
    }
</style>
""", unsafe_allow_html=True)

# ==========================================
# ASSETS & DATA
# ==========================================
@st.cache_resource
def load_all_assets():
    try:
        model = joblib.load("model.pkl")
        scaler = joblib.load("scaler_lo.pkl")
        ohe = joblib.load("ohe.pkl")
        le = joblib.load("label_encoder.pkl")
        return model, scaler, ohe, le
    except:
        return None, None, None, None

model, scaler, ohe, le = load_all_assets()

# Stats for 11 Features (Derived from Excel and Scaler)
# For the first 7, we use the loaded scaler. For the others, we use constants from Excel analysis.
PRIMARY_FEATURES = ["Firmness", "Hue", "Saturation", "Brightness", "Sound", "Weight", "Size"]
ENGINEERED_FEATURES = ["Density", "FW_Ratio", "FS_Interaction", "ColorIndex"]
ALL_NUM_FEATURES = PRIMARY_FEATURES + ENGINEERED_FEATURES

# Internal means/stds for engineered features (Calculated from Excel Template)
# Density Mean: 1.24, Std: 0.52
# FW_Ratio Mean: 0.22, Std: 0.15
# FS_Interaction Mean: 3724, Std: 3068
# ColorIndex Mean: 68.29, Std: 35.78
ENGINEERED_STATS = {
    "Density": {"mean": 1.244, "std": 0.524},
    "FW_Ratio": {"mean": 0.228, "std": 0.156},
    "FS_Interaction": {"mean": 3724.05, "std": 3068.84},
    "ColorIndex": {"mean": 68.29, "std": 35.78}
}

# ==========================================
# CORE LOGIC
# ==========================================
def calculate_ripeness(raw_inputs, color_cat):
    # raw_inputs: [Firmness, Hue, Saturation, Brightness, Sound, Weight, Size]
    
    st.header("📋 Laporan Analisis Manual Kematangan")
    
    # STEP 1: FEATURE ENGINEERING (PELENGKAPAN FITUR)
    st.subheader("1️⃣ Ekstraksi & Engineering Fitur", divider='green')
    
    firmness, hue, sat, bright, sound, weight, size = raw_inputs
    
    # Formulas
    density = weight / size if size != 0 else 0
    fw_ratio = firmness / weight if weight != 0 else 0
    fs_interaction = firmness * sound
    color_index = (hue + sat + bright) / 3
    
    derived_vals = [density, fw_ratio, fs_interaction, color_index]
    
    col1, col2 = st.columns(2)
    with col1:
        st.write("**Fitur Dasar:**")
        for i, name in enumerate(PRIMARY_FEATURES):
            st.write(f"- {name}: `{raw_inputs[i]}`")
    with col2:
        st.write("**Fitur Turunan (Engineered):**")
        st.write(f"- Density (Weight/Size): `{density:.4f}`")
        st.write(f"- FW_Ratio (Firmness/Weight): `{fw_ratio:.4f}`")
        st.write(f"- FS_Interaction (Firmness*Sound): `{fs_interaction:.4f}`")
        st.write(f"- ColorIndex (Avg Hue/Sat/Bri): `{color_index:.4f}`")

    # STEP 2: STANDARDIZATION (SCALING)
    st.subheader("2️⃣ Tahap Standardization (Z-Score)", divider='green')
    st.write("Menghitung nilai Z untuk 11 parameter:")
    
    z_calc_results = []
    
    # Process Primary
    for i, name in enumerate(PRIMARY_FEATURES):
        m = scaler.mean_[i]
        s = scaler.scale_[i]
        v = raw_inputs[i]
        z = (v - m) / s
        z_calc_results.append({"Fitur": f"Z_{name}", "Nilai": v, "Mean": m, "Std": s, "Z-Score": z})
        
    # Process Engineered
    for i, name in enumerate(ENGINEERED_FEATURES):
        m = ENGINEERED_STATS[name]["mean"]
        s = ENGINEERED_STATS[name]["std"]
        v = derived_vals[i]
        z = (v - m) / s
        z_calc_results.append({"Fitur": f"Z_{name}", "Nilai": v, "Mean": m, "Std": s, "Z-Score": z})
        
    df_z = pd.DataFrame(z_calc_results)
    st.table(df_z.style.format({"Nilai": "{:.2f}", "Mean": "{:.2f}", "Std": "{:.2f}", "Z-Score": "{:.4f}"}))
    
    # STEP 3: ONE-HOT ENCODING
    st.subheader("3️⃣ One-Hot Encoding (Color Category)", divider='green')
    df_cat = pd.DataFrame({'color_category': [color_cat]})
    ohe_matrix = ohe.transform(df_cat)
    if hasattr(ohe_matrix, "toarray"): ohe_matrix = ohe_matrix.toarray()
    
    cat_names = ohe.categories_[0].tolist()
    st.write(f"Kategori Terpilih: **{color_cat}**")
    st.write("Representasi Vektor:")
    ohe_df = pd.DataFrame(ohe_matrix, columns=cat_names)
    st.dataframe(ohe_df)
    
    ohe_used = ohe_matrix[0][1:] # Dropping first index as done in the model
    st.write(f"Vektor yang digunakan dalam model (Drop First): `{ohe_used.tolist()}`")

    # STEP 4: PROBABILITY & PREDICTION
    st.subheader("4️⃣ Perhitungan Probabilitas Model", divider='green')
    
    # Prepare model input (Model expects 10 features: 7 Z-scores + 3 OHE)
    z_scores_primary = [i['Z-Score'] for i in z_calc_results[:7]]
    X_model = np.concatenate([z_scores_primary, ohe_used]).reshape(1, -1)
    
    probs = model.predict_proba(X_model)[0]
    pred_idx = np.argmax(probs)
    pred_label = le.classes_[pred_idx]
    
    col_prob, col_math = st.columns([1.5, 1])
    
    with col_prob:
        fig = px.bar(x=le.classes_, y=probs, color=probs, title="Distribusi Probabilitas", 
                    labels={'x': 'Kelas', 'y': 'P(y|X)'}, color_continuous_scale='Greens')
        st.plotly_chart(fig, use_container_width=True)
    
    with col_math:
        st.write("**Detail Skor:**")
        prob_df = pd.DataFrame({"Kelas": le.classes_, "Probabilitas": [f"{p:.2%}" for p in probs]})
        st.table(prob_df)

    # FINAL RESULT
    st.success(f"### Hasil Prediksi: **{pred_label}** ({int(probs[pred_idx]*100)}% Confidence)")
    
    # Mapping ripeness condition
    matang_groups = {
        "HARD": "❌ Belum Matang",
        "PRE-CONDITIONED": "❌ Belum Matang",
        "BREAKING": "⚠️ Hampir Matang",
        "FIRM-RIPE": "✅ Matang (Ideal)",
        "RIPE": "✅ Matang Sempurna"
    }
    st.info(f"Kondisi: **{matang_groups.get(pred_label, 'Unknown')}**")

# ==========================================
# MAIN UI
# ==========================================
st.title("🥑 Sistem Analisis Kematangan Alpukat")
st.sidebar.title("Menu Aplikasi")
app_mode = st.sidebar.selectbox("Pilih Mode", ["Manual Input", "Image Upload Analysis"])

if app_mode == "Manual Input":
    st.subheader("Input Data Fisik Alpukat")
    with st.form("manual_form"):
        c1, c2 = st.columns(2)
        with c1:
            f_f = st.number_input("Firmness", value=50.0)
            f_h = st.number_input("Hue", value=100.0)
            f_s = st.number_input("Saturation", value=50.0)
            f_b = st.number_input("Brightness", value=40.0)
        with c2:
            f_sound = st.number_input("Sound (dB)", value=60.0)
            f_weight = st.number_input("Weight (g)", value=250.0)
            f_size = st.number_input("Size (cm³)", value=200.0)
            f_color = st.selectbox("Color Category", ohe.categories_[0].tolist())
        
        submitted = st.form_submit_button("Hitung Manual Lengkap")
        if submitted:
            calculate_ripeness([f_f, f_h, f_s, f_b, f_sound, f_weight, f_size], f_color)

else:
    st.subheader("Upload Gambar untuk Analisis Fitur Visual")
    up_file = st.file_uploader("Upload Foto Alpukat", type=['png', 'jpg', 'jpeg'])
    
    if up_file:
        img = Image.open(up_file).convert('RGB')
        st.image(img, width=400)
        
        # BASIC IMAGE EXTRACTION
        img_np = np.array(img)
        avg_hsv = np.mean(np.array(img.convert("HSV")), axis=(0,1))
        h, s, v = avg_hsv
        
        st.info(f"✅ Ekstraksi Berhasil: Hue={h:.2f}, Sat={s:.2f}, Brightness={v:.2f}")
        
        # FORM FOR REMAINING FEATURES
        st.write("---")
        st.write("Lengkapi Fitur Fisik untuk Lanjutkan Analisis Manual:")
        with st.form("img_form"):
            c1, c2 = st.columns(2)
            with c1:
                i_f = st.number_input("Firmness", value=50.0)
                i_sound = st.number_input("Sound (dB)", value=60.0)
            with c2:
                i_weight = st.number_input("Weight (g)", value=250.0)
                i_size = st.number_input("Size (cm³)", value=200.0)
                i_color = st.selectbox("Warna Terdeteksi", ohe.categories_[0].tolist())
            
            btn = st.form_submit_button("Jalankan Analisis Manual")
            if btn:
                calculate_ripeness([i_f, h, s, v, i_sound, i_weight, i_size], i_color)

st.divider()
st.caption("Aplikasi ini dirancang untuk transparansi perhitungan manual (Feature Engineering, Scaling, dan Probabilitas).")