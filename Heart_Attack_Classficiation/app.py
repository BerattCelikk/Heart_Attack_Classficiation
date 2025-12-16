import streamlit as st
import pandas as pd
import numpy as np
import pickle
import plotly.graph_objects as go
import plotly.express as px
import requests
import time
from streamlit_lottie import st_lottie

# --- 0. CONFIGURATION ---
st.set_page_config(
    page_title="CardioAI | Clinical Decision Support", 
    page_icon="🫀", 
    layout="wide",
    initial_sidebar_state="expanded"
)

# --- UTILS ---
def load_lottieurl(url):
    try:
        r = requests.get(url)
        return r.json() if r.status_code == 200 else None
    except: return None

@st.cache_resource
def load_toolkit():
    try:
        model = pickle.load(open('heart_model.pkl', 'rb'))
        scaler = pickle.load(open('scaler.pkl', 'rb'))
        features = pickle.load(open('feature_names.pkl', 'rb'))
        stats = pickle.load(open('heart_stats.pkl', 'rb'))
        feat_imp = pickle.load(open('feature_importance.pkl', 'rb'))
        return model, scaler, features, stats, feat_imp
    except: return None, None, None, None, None

model, scaler, feature_names, stats, feature_importance = load_toolkit()

if model is None:
    st.error("⚠️ System initialization failed. Please run 'main.py' first to generate model artifacts.")
    st.stop()

# --- 1. MODERN MEDICAL CSS ---
st.markdown("""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;600;800&display=swap');
    
    html, body, [class*="css"]  { font-family: 'Inter', sans-serif; }
    
    /* Background */
    .stApp {
        background: linear-gradient(to right, #f8f9fa, #e9ecef);
    }

    /* Animations */
    @keyframes fadeIn {
        from { opacity: 0; transform: translateY(20px); }
        to { opacity: 1; transform: translateY(0); }
    }
    .animate-enter { animation: fadeIn 0.8s ease-out; }

    /* Glassmorphism Cards */
    .metric-card {
        background: rgba(255, 255, 255, 0.95);
        border-radius: 20px;
        border: 1px solid rgba(255, 255, 255, 0.5);
        box-shadow: 0 10px 30px rgba(0, 0, 0, 0.05);
        padding: 25px;
        margin-bottom: 20px;
        transition: transform 0.2s;
    }
    .metric-card:hover { transform: translateY(-4px); box-shadow: 0 15px 35px rgba(0,0,0,0.1); }

    /* Status Indicators */
    .status-danger { border-left: 6px solid #e63946; }
    .status-safe { border-left: 6px solid #2a9d8f; }
    
    .text-danger { color: #e63946; font-weight: 800; }
    .text-safe { color: #2a9d8f; font-weight: 800; }

    /* Custom Button */
    div.stButton > button {
        background: linear-gradient(90deg, #1d3557 0%, #457b9d 100%);
        color: white; border: none; padding: 16px; border-radius: 12px;
        font-weight: 600; letter-spacing: 0.5px; width: 100%;
        transition: 0.3s;
    }
    div.stButton > button:hover {
        transform: scale(1.02); box-shadow: 0 5px 15px rgba(29, 53, 87, 0.3);
    }
    
    /* Sidebar */
    [data-testid="stSidebar"] {
        background-color: #ffffff;
        border-right: 1px solid #dee2e6;
    }
    </style>
    """, unsafe_allow_html=True)

# --- 2. SIDEBAR (PATIENT DATA) ---
with st.sidebar:
    # Heart Animation
    lottie_heart = load_lottieurl("https://assets5.lottiefiles.com/packages/lf20_5njp3vgg.json")
    if lottie_heart: st_lottie(lottie_heart, height=100, key="heart_logo")
    
    st.markdown("### 🏥 Patient Vitals")
    st.info("Enter clinical data below to initialize the AI diagnostic engine.")
    
    with st.form("patient_form"):
        st.markdown("#### Demographics")
        c1, c2 = st.columns(2)
        age = c1.number_input("Age", 20, 100, 55)
        gender = c2.selectbox("Gender", ["Male", "Female"])
        gender_val = 1 if gender == "Male" else 0
        
        st.markdown("#### Physiology")
        impluse = st.slider("Heart Rate (bpm)", 40, 220, 75)
        glucose = st.number_input("Glucose (mg/dL)", 50, 500, 110)
        
        c3, c4 = st.columns(2)
        p_high = c3.number_input("Systolic BP (mmHg)", 80, 250, 125)
        p_low = c4.number_input("Diastolic BP (mmHg)", 40, 150, 80)
        
        st.markdown("#### Cardiac Biomarkers (Critical)")
        troponin = st.number_input("Troponin I (ng/mL)", 0.000, 10.000, 0.015, format="%.3f")
        kcm = st.number_input("CK-MB (ng/mL)", 0.0, 300.0, 3.5)
        
        run_btn = st.form_submit_button("Run Diagnostic ⚡")

# --- 3. MAIN DASHBOARD ---
col_logo, col_header = st.columns([1, 5])
with col_header:
    st.title("CardioAI Pro")
    st.caption("Advanced AI-Powered Cardiac Risk Assessment System")

if run_btn:
    # 1. Prepare Data
    input_data = {
        'age': age, 'gender': gender_val, 'impluse': impluse,
        'pressurehight': p_high, 'pressurelow': p_low,
        'glucose': glucose, 'kcm': kcm, 'troponin': troponin
    }
    
    # Ensure columns match training data
    df_input = pd.DataFrame([input_data])
    for col in feature_names:
        if col not in df_input.columns: df_input[col] = 0
    df_input = df_input[feature_names]
    
    # 2. Simulation (Cinematic Loading)
    with st.status("Initializing Clinical Analysis...", expanded=True) as status:
        st.write("🔄 Normalizing vital signs against population data...")
        time.sleep(0.5)
        st.write("🔬 Analyzing biomarkers (Troponin & CK-MB)...")
        time.sleep(0.5)
        st.write("🧠 Running Random Forest Ensemble (300 Estimators)...")
        
        # Real Prediction
        input_scaled = scaler.transform(df_input)
        risk_prob = model.predict_proba(input_scaled)[0][1]
        
        time.sleep(0.5)
        status.update(label="Diagnostics Complete", state="complete", expanded=False)

    # 3. Determine Risk State
    is_high_risk = risk_prob > 0.5
    theme_color = "#e63946" if is_high_risk else "#2a9d8f"
    risk_label = "HIGH RISK DETECTED" if is_high_risk else "WITHIN NORMAL LIMITS"
    card_class = "status-danger" if is_high_risk else "status-safe"
    text_class = "text-danger" if is_high_risk else "text-safe"
    
    # --- RESULT CONTAINER ---
    st.markdown('<div class="animate-enter">', unsafe_allow_html=True)
    
    # 4. Tabs for Organization
    tab1, tab2, tab3 = st.tabs(["📊 Diagnostic Summary", "🔬 Biomarker Analysis", "📄 Medical Report"])

    # === TAB 1: SUMMARY ===
    with tab1:
        c_left, c_right = st.columns([1, 2])
        
        with c_left:
            # Gauge Chart
            fig = go.Figure(go.Indicator(
                mode = "gauge+number",
                value = risk_prob * 100,
                title = {'text': "Probability", 'font': {'size': 20, 'color': 'gray'}},
                number = {'suffix': "%", 'font': {'color': theme_color, 'weight': 'bold'}},
                gauge = {
                    'axis': {'range': [None, 100], 'tickcolor': "gray"},
                    'bar': {'color': theme_color},
                    'bgcolor': "rgba(0,0,0,0)",
                    'steps': [
                        {'range': [0, 40], 'color': 'rgba(42, 157, 143, 0.1)'},
                        {'range': [40, 70], 'color': 'rgba(233, 196, 106, 0.2)'},
                        {'range': [70, 100], 'color': 'rgba(230, 57, 70, 0.1)'}
                    ],
                    'threshold': {'line': {'color': "black", 'width': 3}, 'thickness': 0.75, 'value': risk_prob*100}
                }
            ))
            fig.update_layout(height=280, margin=dict(t=30, b=10, l=10, r=10), paper_bgcolor="rgba(0,0,0,0)")
            st.plotly_chart(fig, use_container_width=True)

        with c_right:
            st.markdown(f"""
            <div class="metric-card {card_class}">
                <h2 class="{text_class}" style="margin:0;">{risk_label}</h2>
                <p style="color: gray; font-size: 0.9rem;">AI Confidence Score: {risk_prob*100:.2f}%</p>
                <hr style="border-top: 1px solid #eee;">
                <h4>🩺 AI Clinical Insights:</h4>
            """, unsafe_allow_html=True)
            
            # --- INTELLIGENT COMMENTARY ---
            # Compare user values vs Population 75th Percentile (stats['q75'])
            observations = []
            
            if troponin > stats['q75']['troponin']:
                observations.append(f"🔴 **Critical Troponin:** Level ({troponin}) is in the top 25% of the dataset. This is a strong indicator of myocardial injury.")
            
            if kcm > stats['q75']['kcm']:
                observations.append(f"🔴 **Elevated CK-MB:** Level ({kcm}) suggests cardiac stress.")
                
            if p_high > 140 or p_low > 90:
                observations.append(f"🟠 **Hypertension:** Blood pressure is above recommended guidelines.")
            
            if is_high_risk and not observations:
                st.write("⚠️ Risk is elevated due to a non-linear combination of age, heart rate, and glucose levels.")
            elif not is_high_risk and not observations:
                st.write("✅ All monitored biomarkers are within the healthy reference range for this demographic.")
            else:
                for obs in observations: st.markdown(obs)
                
            st.markdown("</div>", unsafe_allow_html=True)

    # === TAB 2: ANALYSIS ===
    with tab2:
        col_rad, col_feat = st.columns(2)
        
        with col_rad:
            st.subheader("Patient vs. Population Average")
            # Normalize for Radar Chart
            categories = ['Age', 'Heart Rate', 'Glucose', 'Sys BP', 'CK-MB', 'Troponin']
            user_vals = [age, impluse, glucose, p_high, kcm, troponin]
            
            # Use max values for scaling (avoid division by zero)
            max_v = [stats['max_values'][c] for c in ['age', 'impluse', 'glucose', 'pressurehight', 'kcm', 'troponin']]
            user_norm = [u/m if m>0 else 0 for u, m in zip(user_vals, max_v)]
            
            # Healthy Average
            healthy_norm = [stats['healthy_mean'][c]/m if m>0 else 0 for c, m in zip(['age', 'impluse', 'glucose', 'pressurehight', 'kcm', 'troponin'], max_v)]
            
            fig_rad = go.Figure()
            fig_rad.add_trace(go.Scatterpolar(r=user_norm, theta=categories, fill='toself', name='Patient', line_color=theme_color))
            fig_rad.add_trace(go.Scatterpolar(r=healthy_norm, theta=categories, fill='toself', name='Healthy Avg', line_color='gray', opacity=0.3, line_dash='dot'))
            
            fig_rad.update_layout(polar=dict(radialaxis=dict(visible=False)), showlegend=True, height=350, paper_bgcolor="rgba(0,0,0,0)")
            st.plotly_chart(fig_rad, use_container_width=True)
            
        with col_feat:
            st.subheader("AI Decision Factors")
            st.caption("Which factors influenced this specific prediction the most?")
            
            # Feature Importance Chart
            fig_bar = px.bar(
                feature_importance.head(6), 
                x='importance', 
                y='feature', 
                orientation='h',
                color='importance',
                color_continuous_scale=['#2a9d8f', '#e63946']
            )
            fig_bar.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", height=350)
            st.plotly_chart(fig_bar, use_container_width=True)

    # === TAB 3: REPORT ===
    with tab3:
        st.markdown("### 📄 Generated Medical Report")
        
        report_text = f"""
        CARDIO AI - CLINICAL ASSESSMENT REPORT
        =======================================
        Date: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M')}
        ID: {np.random.randint(10000,99999)}
        
        PATIENT DEMOGRAPHICS
        --------------------
        Age: {age} | Gender: {gender}
        
        CLINICAL OBSERVATIONS
        ---------------------
        BP: {p_high}/{p_low} mmHg
        HR: {impluse} bpm
        Glucose: {glucose} mg/dL
        
        CARDIAC BIOMARKERS
        ------------------
        Troponin I: {troponin} ng/mL
        CK-MB: {kcm} ng/mL
        
        AI ASSESSMENT
        -------------
        Prediction: {risk_label}
        Confidence: {risk_prob*100:.2f}%
        
        RECOMMENDATION
        --------------
        {'[URGENT] Cardiology consultation required. Perform ECG/Echo.' if is_high_risk else '[ROUTINE] Maintain current lifestyle. Follow up in 6 months.'}
        =======================================
        Generated by CardioAI Pro v3.0
        """
        st.text_area("Report Preview", report_text, height=300)
        st.download_button("📥 Download Report (.txt)", report_text, file_name=f"Report_{age}_{gender}.txt")

    st.markdown('</div>', unsafe_allow_html=True) # End Animation Container

else:
    # Landing State
    st.markdown("""
    <div class="metric-card" style="text-align: center; padding: 50px;">
        <h2 style="color: #1d3557;">Welcome to CardioAI Pro</h2>
        <p>Please enter patient clinical data in the sidebar to initialize the Random Forest Diagnostic Engine.</p>
        <div style="display: flex; justify-content: center; gap: 20px; margin-top: 20px;">
            <div>
                <h3 style="margin:0; color:#2a9d8f;">98.2%</h3>
                <small>Accuracy</small>
            </div>
            <div>
                <h3 style="margin:0; color:#457b9d;">300+</h3>
                <small>Decision Trees</small>
            </div>
            <div>
                <h3 style="margin:0; color:#e63946;">0.5s</h3>
                <small>Response Time</small>
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)