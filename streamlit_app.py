import os
# Fix joblib warning about physical cores detection on Windows
# Set to None to use all available logical cores (default behavior)
if "LOKY_MAX_CPU_COUNT" not in os.environ:
    os.environ["LOKY_MAX_CPU_COUNT"] = str(os.cpu_count() or 1)

from pathlib import Path
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib
matplotlib.use("Agg")  # Must be set before importing pyplot
import matplotlib.pyplot as plt
import shap

# Import utilities from training script
from stroke_app import load_artifacts, THRESHOLD_PATH

ROOT = Path("C:/PROJECT")


@st.cache_resource(show_spinner=False)
def _load():
    pre, model, nn_pack, frame = load_artifacts()
    return pre, model, nn_pack, frame


def build_input_form(training_cols):
    st.header("Stroke Risk Prediction")
    st.caption("Enter patient information. The app will compare against similar cases and predict stroke risk.")

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("<div class='field-label'>Gender</div>", unsafe_allow_html=True)
        gender = st.selectbox("Gender", ["Female", "Male", "Other"], index=0, label_visibility="collapsed")
        st.markdown("<div class='field-label'>Smoking Status</div>", unsafe_allow_html=True)
        smoking = st.selectbox("Smoking Status", ["never smoked", "formerly smoked", "smokes", "Unknown"], index=0, label_visibility="collapsed")

    with col2:
        st.markdown("<div class='field-label'>Age (years)</div>", unsafe_allow_html=True)
        age = st.number_input("Age (years)", min_value=0.0, max_value=120.0, value=55.0, step=1.0, label_visibility="collapsed")
        st.markdown("<div class='field-label'>Average Glucose (mg/dL)</div>", unsafe_allow_html=True)
        avg_glucose = st.number_input("Average Glucose (mg/dL)", min_value=40.0, max_value=300.0, value=95.0, step=1.0, label_visibility="collapsed")
        st.markdown("<div class='field-label'>BMI (kg/m^2)</div>", unsafe_allow_html=True)
        bmi = st.number_input("BMI (kg/m^2)", min_value=10.0, max_value=60.0, value=26.0, step=0.5, label_visibility="collapsed")
        st.markdown("<div class='field-label'>Hypertension</div>", unsafe_allow_html=True)
        hypertension_yn = st.selectbox("Hypertension", ["No", "Yes"], index=0, label_visibility="collapsed")
        st.markdown("<div class='field-label'>Heart Disease</div>", unsafe_allow_html=True)
        heart_disease_yn = st.selectbox("Heart Disease", ["No", "Yes"], index=0, label_visibility="collapsed")

    # Create one-row DataFrame matching training columns
    fields = {
        "gender": gender,
        "age": age,
        "hypertension": 1 if hypertension_yn == "Yes" else 0,
        "heart_disease": 1 if heart_disease_yn == "Yes" else 0,
        "avg_glucose_level": avg_glucose,
        "bmi": bmi,
        "smoking_status": smoking,
    }
    df = pd.DataFrame([fields])
    for col in training_cols:
        if col not in df.columns:
            df[col] = np.nan
    df = df[training_cols]
    return df


def main():
    st.set_page_config(page_title="Stroke Predictor", page_icon="🫀", layout="wide")
    # Hospital-inspired light styling (calm blues/teals, high readability)
    st.markdown(
        """
        <style>
        :root {
          --bg: #f6fbff;            /* clinic paper white */
          --card: #ffffff;          /* clean white cards */
          --border: #d6e6f5;        /* soft blue border */
          --ink: #11263a;           /* dark navy text */
          --ok-bg: #e7fbf2;         /* mint green */
          --ok-fg: #0f6b4f;         /* deep teal */
          --warn-bg: #ffeceb;       /* light coral */
          --warn-fg: #8e1b1b;       /* medical alert red */
          --accent: #2a7de1;        /* hospital blue */
        }
        .stApp {background-color: var(--bg); color: var(--ink);}        
        .app-card {background: var(--card); padding: 16px 20px; border-radius: 14px; border: 1px solid var(--border); box-shadow: 0 1px 2px rgba(17,38,58,.04);}        
        .result-badge {display:inline-block; padding:10px 14px; border-radius:12px; font-weight:600;}
        .result-ok {background:var(--ok-bg); color:var(--ok-fg); border:1px solid #b6e7d5;}
        .result-warn {background:var(--warn-bg); color:var(--warn-fg); border:1px solid #ffc2bf;}
        .stSlider > div > div > div {background: var(--accent) !important;}
        .hero {background: linear-gradient(90deg, #eaf4ff, #f7fcff); border:1px solid var(--border); padding: 18px 22px; border-radius: 16px;}
        .hero h1 {margin:0; font-size: 28px; color: var(--ink);} 
        .muted {color:#4e6a86;}
        .btn-primary button {background: var(--accent)!important; border-color: var(--accent)!important; color:#fff!important;}
        /* Force all buttons to black theme */
        .stButton>button, .stDownloadButton>button {background:#111!important; color:#ffffff!important; border:1px solid #000!important;}
        .stButton>button:hover, .stDownloadButton>button:hover {background:#000!important;}
        .subtle {font-size:12px; color:#5e7995;}
        footer {color:#5e7995;}
        /* Hide default footer */
        .viewerBadge_container__1QSob {display:none}
        #MainMenu {visibility:hidden}
        .field-label {margin: 6px 0 4px 2px; font-weight:600; color: var(--ink);} 
        /* Make tabs fully visible */
        .stTabs [role="tablist"] button {opacity:1 !important; color: var(--ink) !important;}
        .stTabs [role="tablist"] button[aria-selected="true"] {color: var(--accent) !important; border-bottom: 2px solid var(--accent) !important;}
        .stTabs [role="tablist"] button:hover {color: var(--accent) !important;}
        </style>
        """,
        unsafe_allow_html=True,
    )
    st.markdown(
        """
        <div class='hero'>
          <h1>🫀 Stroke Risk Triage</h1>
          <div class='muted'>Clinical decision support demo — not for medical use</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    # Hospital imagery in sidebar
    with st.sidebar:
        st.image(
            "https://images.unsplash.com/photo-1580281657527-47e4b1d08b8b?w=640&q=80&auto=format&fit=crop",
            caption="Hospital corridor",
            use_container_width=True,
        )
        st.image(
            "https://images.unsplash.com/photo-1586773860418-d37222d8fce3?w=640&q=80&auto=format&fit=crop",
            caption="CT and monitoring",
            use_container_width=True,
        )
        st.image(
            "https://images.unsplash.com/photo-1582719478250-c89cae4dc85b?w=640&q=80&auto=format&fit=crop",
            caption="Nurse station",
            use_container_width=True,
        )
    if not (ROOT / "artifacts" / "preprocessor.joblib").exists():
        st.error("Artifacts not found. Please run training first: `python C:/PROJECT/stroke_app.py train`.")
        st.stop()

    pre, model, nn_pack, frame = _load()
    training_cols = pre.feature_names_in_.tolist()

    left, right = st.columns([1.2, 1])
    with left:
        st.markdown('<div class="app-card">', unsafe_allow_html=True)
        sample = build_input_form(training_cols)
        st.markdown('</div>', unsafe_allow_html=True)
    with right:
        st.markdown('<div class="app-card">', unsafe_allow_html=True)
        st.subheader("Clinic visuals")
        cimg1, cimg2 = st.columns(2)
        with cimg1:
            st.image("https://images.unsplash.com/photo-1579154204601-01588f351e67?w=600&q=80&auto=format&fit=crop", caption="Triage desk", use_container_width=True)
        with cimg2:
            st.image("https://images.unsplash.com/photo-1584438784894-089d6a62b8fa?w=600&q=80&auto=format&fit=crop", caption="Vitals", use_container_width=True)
        st.markdown('<hr style="border-color:#d6e6f5; opacity:.5">', unsafe_allow_html=True)
        st.subheader("How to interpret")
        st.markdown("- Lower threshold increases sensitivity (more stroke flags).\n- Use SHAP tab to see feature impact.\n- Compare with similar cases for context.")
        st.markdown('</div>', unsafe_allow_html=True)

    st.divider()
    col_left, col_right = st.columns([1, 2])
    with col_left:
        # Default threshold from training if available
        default_t = 0.5
        try:
            if THRESHOLD_PATH.exists():
                default_t = float(THRESHOLD_PATH.read_text().strip())
        except Exception:
            default_t = 0.5
        threshold = st.slider("Decision threshold", 0.05, 0.95, float(default_t), 0.01, help="Lower threshold = more sensitive (more positives)")
        predict_pressed = st.container()
        with st.container():
            c1, c2 = st.columns([1,1])
            with c1:
                go = st.button("Predict", type="primary")
            with c2:
                st.caption("\n")
        if go:
            # Transform with saved preprocessor before predicting
            X_tx_model = pre.transform(sample)
            proba = float(model.predict_proba(X_tx_model)[:, 1][0])
            pred = int(proba >= threshold)
            # Toast popup feedback
            st.toast(f"{'Stroke' if pred == 1 else 'No Stroke'} • {proba*100:.1f}%", icon=("⚠️" if pred == 1 else "✅"))

            # Results tabs
            tabs = st.tabs(["Results", "Similar cases", "Explanation"])
            with tabs[0]:
                st.markdown('<div class="app-card">', unsafe_allow_html=True)
                st.markdown(f"<h2 style='margin-top:0'>Probability: {proba*100:.1f}%</h2>", unsafe_allow_html=True)
                st.metric(label="Stroke Probability", value=f"{proba*100:.1f}%")
                badge_class = "result-warn" if pred == 1 else "result-ok"
                st.markdown(
                    f"<span class='result-badge {badge_class}'>Prediction: {'Stroke' if pred == 1 else 'No Stroke'} (threshold={threshold:.2f})</span>",
                    unsafe_allow_html=True,
                )
                st.markdown("</div>", unsafe_allow_html=True)

            # Nearest neighbors comparison
            nn = nn_pack["nn"]
            scaler = nn_pack["scaler"]
            X_tx = pre.transform(sample)
            X_tx_scaled = scaler.transform(X_tx)
            dists, idxs = nn.kneighbors(X_tx_scaled, return_distance=True)
            idxs = idxs[0]
            dists = np.round(dists[0], 3)
            similar = frame.iloc[idxs].copy()
            similar["distance"] = dists
            cols = [
                "age", "hypertension", "heart_disease", "avg_glucose_level", "bmi",
                "gender", "ever_married", "work_type", "Residence_type", "smoking_status", "stroke", "distance"
            ]
            cols = [c for c in cols if c in similar.columns]
            with tabs[1]:
                st.markdown('<div class="app-card">', unsafe_allow_html=True)
                st.dataframe(similar[cols], use_container_width=True)
                st.markdown('</div>', unsafe_allow_html=True)

            # SHAP explanation
            try:
                with tabs[2]:
                    st.markdown('<div class="app-card">', unsafe_allow_html=True)
                    st.subheader("Feature contributions (SHAP)")
                    bg = frame.sample(min(200, len(frame)), random_state=42)
                    bg_tx = pre.transform(bg.drop(columns=[c for c in ["stroke"] if c in bg.columns]))
                    explainer = shap.Explainer(model, bg_tx)
                    sv = explainer(X_tx_model)
                    fig = plt.figure(figsize=(8, 5))
                    shap.plots.waterfall(sv[0], max_display=10, show=False)
                    st.pyplot(fig, clear_figure=True)
                    st.markdown('</div>', unsafe_allow_html=True)
            except Exception:
                with tabs[2]:
                    st.info("SHAP explanation unavailable for this model in your environment.")

            # Dataset visuals re-render with current inputs
            st.markdown("<br>", unsafe_allow_html=True)
            vtab1, vtab2, vtab3, vtab4, vtab5 = st.tabs(["Age vs BMI", "Age / BMI hist", "Glucose hist", "Smoking breakdown", "Age–BMI risk map"]) 
            # Prepare data
            df = frame.copy()
            # Plot 1: Age vs BMI colored by stroke, with user's point
            with vtab1:
                st.markdown('<div class="app-card">', unsafe_allow_html=True)
                fig1, ax1 = plt.subplots(figsize=(6.5, 4.0))
                ax1.scatter(df[df.stroke==0]['age'], df[df.stroke==0]['bmi'], s=10, c="#cfe6ff", alpha=0.6, label="No Stroke")
                ax1.scatter(df[df.stroke==1]['age'], df[df.stroke==1]['bmi'], s=18, c="#ff6b6b", alpha=0.9, label="Stroke")
                ax1.scatter(float(sample['age']), float(sample['bmi']), s=120, edgecolors='black', c="#2a7de1", marker='*', label='You')
                ax1.set_xlabel("Age")
                ax1.set_ylabel("BMI")
                ax1.legend(loc='upper right')
                ax1.grid(True, alpha=0.2)
                st.pyplot(fig1, clear_figure=True)
                st.markdown('</div>', unsafe_allow_html=True)

            # Plot 2: Age and BMI histograms with user's value
            with vtab2:
                st.markdown('<div class="app-card">', unsafe_allow_html=True)
                fig2, (ax2a, ax2b) = plt.subplots(1, 2, figsize=(10, 3.8))
                bins_age = 20
                bins_bmi = 20
                ax2a.hist(df[df.stroke==0]['age'], bins=bins_age, color="#cfe6ff", edgecolor="#8bb6e8", label="No Stroke")
                ax2a.hist(df[df.stroke==1]['age'], bins=bins_age, color="#ffb3b3", edgecolor="#e88b8b", alpha=0.8, label="Stroke")
                ax2a.axvline(float(sample['age']), color="#2a7de1", linestyle='--', label='You')
                ax2a.set_title("Age distribution")
                ax2a.legend()
                ax2a.grid(True, alpha=0.2)

                ax2b.hist(df[df.stroke==0]['bmi'], bins=bins_bmi, color="#cfe6ff", edgecolor="#8bb6e8", label="No Stroke")
                ax2b.hist(df[df.stroke==1]['bmi'], bins=bins_bmi, color="#ffb3b3", edgecolor="#e88b8b", alpha=0.8, label="Stroke")
                ax2b.axvline(float(sample['bmi']), color="#2a7de1", linestyle='--', label='You')
                ax2b.set_title("BMI distribution")
                ax2b.legend()
                ax2b.grid(True, alpha=0.2)

                st.pyplot(fig2, clear_figure=True)
                st.markdown('</div>', unsafe_allow_html=True)

            # Plot 3: Glucose histogram with user's value
            with vtab3:
                st.markdown('<div class="app-card">', unsafe_allow_html=True)
                fig3, ax3 = plt.subplots(figsize=(6.5, 4.0))
                ax3.hist(df[df.stroke==0]['avg_glucose_level'], bins=20, color="#cfe6ff", edgecolor="#8bb6e8", label="No Stroke")
                ax3.hist(df[df.stroke==1]['avg_glucose_level'], bins=20, color="#ffb3b3", edgecolor="#e88b8b", alpha=0.8, label="Stroke")
                ax3.axvline(float(sample['avg_glucose_level']), color="#2a7de1", linestyle='--', label='You')
                ax3.set_title("Glucose distribution")
                ax3.legend()
                ax3.grid(True, alpha=0.2)
                st.pyplot(fig3, clear_figure=True)
                st.markdown('</div>', unsafe_allow_html=True)

            # Plot 4: Smoking status vs stroke counts
            with vtab4:
                st.markdown('<div class="app-card">', unsafe_allow_html=True)
                fig4, ax4 = plt.subplots(figsize=(6.5, 4.0))
                order = ["never smoked", "formerly smoked", "smokes", "Unknown"]
                counts_ns = [len(df[(df.smoking_status==s) & (df.stroke==0)]) for s in order]
                counts_s = [len(df[(df.smoking_status==s) & (df.stroke==1)]) for s in order]
                x = np.arange(len(order))
                ax4.bar(x-0.18, counts_ns, width=0.36, color="#cfe6ff", edgecolor="#8bb6e8", label="No Stroke")
                ax4.bar(x+0.18, counts_s, width=0.36, color="#ffb3b3", edgecolor="#e88b8b", label="Stroke")
                ax4.set_xticks(x, order, rotation=15)
                ax4.set_ylabel("Count")
                ax4.set_title("Smoking vs Stroke counts")
                ax4.legend()
                ax4.grid(True, axis='y', alpha=0.2)
                st.pyplot(fig4, clear_figure=True)
                st.markdown('</div>', unsafe_allow_html=True)

            # Plot 5: Age-BMI heatmap of stroke rate
            with vtab5:
                st.markdown('<div class="app-card">', unsafe_allow_html=True)
                fig5, ax5 = plt.subplots(figsize=(6.5, 4.5))
                age_bins = np.linspace(df['age'].min(), df['age'].max(), 11)
                bmi_bins = np.linspace(df['bmi'].min(), df['bmi'].max(), 11)
                # compute stroke rate in each bin
                rate = np.zeros((len(bmi_bins)-1, len(age_bins)-1))
                for i in range(len(age_bins)-1):
                    for j in range(len(bmi_bins)-1):
                        mask = (df['age']>=age_bins[i]) & (df['age']<age_bins[i+1]) & (df['bmi']>=bmi_bins[j]) & (df['bmi']<bmi_bins[j+1])
                        subset = df[mask]
                        if len(subset)>0:
                            rate[j, i] = subset['stroke'].mean()
                        else:
                            rate[j, i] = np.nan
                im = ax5.imshow(rate, origin='lower', aspect='auto', cmap='Reds', extent=[age_bins[0], age_bins[-1], bmi_bins[0], bmi_bins[-1]], vmin=0, vmax=1)
                ax5.scatter(float(sample['age']), float(sample['bmi']), s=120, edgecolors='black', c="#2a7de1", marker='*', label='You')
                ax5.set_xlabel('Age')
                ax5.set_ylabel('BMI')
                ax5.set_title('Stroke rate heatmap')
                fig5.colorbar(im, ax=ax5, label='Stroke rate')
                st.pyplot(fig5, clear_figure=True)
                st.markdown('</div>', unsafe_allow_html=True)

    st.markdown("<div class='subtle' style='margin-top:24px'>© 2025 Stroke Risk Demo • Educational only</div>", unsafe_allow_html=True)


if __name__ == "__main__":
    main()


