import streamlit as st
import tensorflow as tf
from tensorflow.keras.applications.resnet50 import preprocess_input
from PIL import Image, ImageOps
import numpy as np
import plotly.graph_objects as go
import pandas as pd
import time
import io
from fpdf import FPDF
import tempfile
import plotly.io as pio
import requests
from streamlit_lottie import st_lottie

# --- 1. PAGE CONFIGURATION ---
st.set_page_config(
    page_title="OculoGuard | AI Diagnostic Assistant",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Dark Mode Toggle
if 'dark_mode' not in st.session_state:
    st.session_state.dark_mode = False

def toggle_dark_mode():
    st.session_state.dark_mode = not st.session_state.dark_mode

# --- 2. PREMIUM MEDICAL THEME (CSS) with Dark Mode ---
theme = "dark" if st.session_state.dark_mode else "light"
bg_color = "#1A1A1A" if theme == "dark" else "#F8F9FA"
text_color = "#FFFFFF" if theme == "dark" else "#001F3F"
accent_color = "#00A896"
button_gradient = "linear-gradient(135deg, #001F3F, #00A896)"

st.markdown(f"""
    <style>
    /* IMPORT PREMIUM FONTS */
    @import url('https://fonts.googleapis.com/css2?family=Montserrat:wght@300;500;700&display=swap');
    @import url('https://cdnjs.cloudflare.com/ajax/libs/font-awesome/6.0.0/css/all.min.css');

    /* GENERAL SETTINGS */
    * {{
        font-family: 'Montserrat', sans-serif;
    }}
    .stApp {{
        background-color: {bg_color};
        color: {text_color};
    }}
    
    /* SIDEBAR */
    [data-testid="stSidebar"] {{
        background-color: {'#2A2A2A' if theme == 'dark' else '#FFFFFF'};
        box-shadow: 2px 0 5px rgba(0,0,0,0.05);
    }}
    
    /* HEADERS */
    h1, h2, h3 {{
        color: {text_color};
        font-weight: 700;
    }}
    
    /* METRIC CARDS */
    div[data-testid="stMetric"] {{
        background-color: {'#2A2A2A' if theme == 'dark' else '#FFFFFF'};
        padding: 15px;
        border-radius: 10px;
        box-shadow: 0 4px 6px rgba(0,0,0,0.05);
        border-left: 5px solid {accent_color};
        transition: all 0.3s ease;
        color: {text_color};
    }}
    div[data-testid="stMetric"]:hover {{
        transform: translateY(-5px);
        box-shadow: 0 8px 12px rgba(0,0,0,0.1);
    }}
    
    /* BUTTON STYLING */
    .stButton>button {{
        background: {button_gradient};
        color: white;
        border: none;
        padding: 12px 28px;
        text-transform: uppercase;
        font-weight: bold;
        letter-spacing: 1px;
        border-radius: 50px;
        box-shadow: 0 4px 15px rgba(0, 169, 150, 0.4);
        transition: all 0.3s ease;
        width: 100%;
    }}
    .stButton>button:hover {{
        transform: translateY(-2px);
        box-shadow: 0 6px 20px rgba(0, 169, 150, 0.6);
    }}
    
    /* ALERTS & INFO */
    .stAlert {{
        border-radius: 10px;
        border: 1px solid rgba(0,0,0,0.1);
        background-color: {'#3A3A3A' if theme == 'dark' else '#FFFFFF'};
        color: {text_color};
    }}
    
    /* IMAGES */
    img {{
        border-radius: 15px;
        border: 1px solid #ddd;
    }}
    
    /* FOOTER */
    footer {{visibility: hidden;}}
    
    /* CUSTOM CLASSES */
    .med-card {{
        background-color: {'#2A2A2A' if theme == 'dark' else '#FFFFFF'};
        padding: 20px;
        border-radius: 15px;
        box-shadow: 0 2px 10px rgba(0,0,0,0.05);
        margin-bottom: 20px;
        opacity: 0;
        animation: fadeIn 1s forwards;
        transition: opacity 0.5s ease-in-out;
    }}
    @keyframes fadeIn {{
        to {{ opacity: 1; }}
    }}
    .diagnosis-title {{
        font-size: 24px;
        font-weight: bold;
        color: {text_color};
    }}
    .recommendation-header {{
        color: #bbe1fa;
        background-color: #001F3F;
        padding: 10px;
        border-radius: 5px;
        margin-top: 10px;
    }}
    .timeline-container {{
        display: flex;
        justify-content: space-between;
        align-items: center;
        margin-top: 20px;
    }}
    .timeline-step {{
        text-align: center;
        transition: all 0.3s ease;
    }}
    .timeline-step:hover {{
        transform: scale(1.1);
        box-shadow: 0 4px 10px rgba(0,0,0,0.1);
    }}
    .timeline-divider {{
        height: 2px;
        background: #ddd;
        flex-grow: 1;
        margin-bottom: 20px;
    }}
    </style>
""", unsafe_allow_html=True)

# --- HIGH-QUALITY HEADER ---
st.markdown("""
    <header style='text-align:center; margin-bottom: 20px;'>
        <img src='https://img.icons8.com/ios/50/00A896/visible--v1.png' width='80'>
        <h1 style='color: #001F3F;'>OculoGuard AI <i class="fas fa-eye"></i></h1>
        <p style='font-weight: 300; color: #00A896;'>Advanced Ophthalmic Diagnostics - Powered by AI</p>
    </header>
""", unsafe_allow_html=True)

# --- 3. HELPER FUNCTIONS & MODEL LOADING ---

@st.cache_resource
def load_model():
    # Replace with your actual model path
    model = tf.keras.models.load_model('eye_disease_resnet50_model.h5')
    return model

def preprocess_image(image):
    size = (224, 224)
    image = ImageOps.fit(image, size, Image.LANCZOS)
    img_array = np.asarray(image)
    img_array = preprocess_input(img_array)
    img_reshape = img_array[np.newaxis, ...]
    return img_reshape

@st.cache_data
def load_lottie_url(url: str):
    r = requests.get(url)
    if r.status_code != 200:
        return None
    return r.json()

# --- 4. VISUALIZATION FUNCTIONS (PLOTLY) ---

def plot_gauge(confidence):
    fig = go.Figure(go.Indicator(
        mode = "gauge+number",
        value = confidence,
        domain = {'x': [0, 1], 'y': [0, 1]},
        title = {'text': "Confidence Score", 'font': {'size': 24, 'color': "#001F3F"}},
        gauge = {
            'axis': {'range': [0, 100], 'tickwidth': 1, 'tickcolor': "darkblue"},
            'bar': {'color': "#00A896"},
            'bgcolor': "white",
            'borderwidth': 2,
            'bordercolor': "gray",
            'steps': [
                {'range': [0, 50], 'color': '#f9f9f9'},
                {'range': [50, 80], 'color': '#e6f2ff'},
                {'range': [80, 100], 'color': '#cce6ff'}],
            'threshold': {
                'line': {'color': "red", 'width': 4},
                'thickness': 0.75,
                'value': 90}}))
    fig.update_layout(height=300, margin=dict(l=10, r=10, t=50, b=10), paper_bgcolor="rgba(0,0,0,0)")
    return fig

def plot_radar(categories, values):
    fig = go.Figure()
    fig.add_trace(go.Scatterpolar(
        r=values,
        theta=categories,
        fill='toself',
        name='Probability',
        line_color='#001F3F',
        fillcolor='rgba(0, 169, 150, 0.5)'
    ))
    fig.update_layout(
        polar=dict(radialaxis=dict(visible=True, range=[0, 100])),
        showlegend=False,
        height=300,
        margin=dict(l=20, r=20, t=20, b=20),
        paper_bgcolor="rgba(0,0,0,0)"
    )
    return fig

def plot_bar(categories, values):
    colors = ['#d1e7dd'] * len(categories)
    max_idx = np.argmax(values)
    colors[max_idx] = '#001F3F' # Highlight the winner

    fig = go.Figure(go.Bar(
        x=values,
        y=categories,
        orientation='h',
        marker_color=colors,
        text=[f"{v:.1f}%" for v in values],
        textposition='auto'
    ))
    fig.update_layout(
        xaxis=dict(range=[0, 100], showgrid=False),
        yaxis=dict(showgrid=False),
        height=250,
        margin=dict(l=0, r=0, t=0, b=0),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)"
    )
    return fig

def plot_donut(categories, values):
    fig = go.Figure(data=[go.Pie(
        labels=categories, 
        values=values, 
        hole=.4,
        marker_colors=['#001F3F', '#00A896', '#bbe1fa', '#e1f5fe']
    )])
    fig.update_layout(
        height=250, 
        margin=dict(l=0, r=0, t=0, b=0),
        paper_bgcolor="rgba(0,0,0,0)",
        showlegend=False
    )
    return fig

# --- PDF GENERATION FUNCTION (Enhanced for Medical Report Look) ---
def generate_pdf_report(image, result_name, confidence, data, percentages, class_names, gauge_fig, radar_fig, bar_fig, donut_fig):
    pdf = FPDF()
    
    # Add Header
    pdf.add_page()
    pdf.set_font("Arial", "B", 18)
    pdf.cell(200, 10, "OculoGuard AI Medical Diagnostic Report", ln=1, align='C')
    pdf.set_font("Arial", "I", 12)
    pdf.cell(200, 10, "Generated on: " + time.strftime("%Y-%m-%d %H:%M:%S"), ln=1, align='C')
    pdf.ln(5)
    pdf.set_font("Arial", "B", 14)
    pdf.cell(200, 10, "Patient Information", ln=1)
    pdf.set_font("Arial", size=12)
    pdf.cell(200, 10, "Scan ID: #8492A", ln=1)
    pdf.cell(200, 10, "Analysis Type: Retinal Fundus Scan", ln=1)
    pdf.ln(10)
    
    # Diagnosis Section
    pdf.set_font("Arial", "B", 14)
    pdf.cell(200, 10, "Diagnosis Summary", ln=1)
    pdf.set_font("Arial", size=12)
    pdf.cell(200, 10, f"Primary Diagnosis: {result_name}", ln=1)
    pdf.cell(200, 10, f"Confidence Level: {confidence:.2f}%", ln=1)
    pdf.cell(200, 10, f"Severity Risk: {'High' if result_name != 'Normal' else 'Low'}", ln=1)
    pdf.cell(200, 10, f"Description: {data['desc']}", ln=1)
    pdf.ln(10)
    
    # Probabilities Table
    pdf.set_font("Arial", "B", 14)
    pdf.cell(200, 10, "Class Probabilities", ln=1)
    pdf.set_font("Arial", size=12)
    for name, perc in zip(class_names, percentages):
        pdf.cell(200, 10, f"{name}: {perc:.2f}%", ln=1)
    pdf.ln(10)
    
    # Recommended Pathway
    pdf.set_font("Arial", "B", 14)
    pdf.cell(200, 10, "Recommended Clinical Pathway", ln=1)
    pdf.set_font("Arial", size=12)
    for i, step in enumerate(data['action'], 1):
        pdf.multi_cell(0, 10, f"Step {i}: {step}")
    pdf.ln(10)
    
    # Add Images and Charts (on new pages for better layout)
    pdf.set_font("Arial", "B", 14)
    pdf.cell(200, 10, "Visual Aids", ln=1)
    
    # Patient Image
    img_tmp = tempfile.NamedTemporaryFile(delete=False, suffix='.png')
    image.save(img_tmp.name)
    img_tmp.close()
    pdf.add_page()
    pdf.image(img_tmp.name, x=10, y=20, w=180)
    pdf.set_font("Arial", "I", 10)
    pdf.cell(200, 10, "Patient Retinal Scan", ln=1, align='C')
    
    # Charts
    pdf.add_page()
    gauge_tmp = tempfile.NamedTemporaryFile(delete=False, suffix='.png')
    pio.write_image(gauge_fig, gauge_tmp.name)
    gauge_tmp.close()
    pdf.image(gauge_tmp.name, x=10, y=20, w=90)
    
    radar_tmp = tempfile.NamedTemporaryFile(delete=False, suffix='.png')
    pio.write_image(radar_fig, radar_tmp.name)
    radar_tmp.close()
    pdf.image(radar_tmp.name, x=110, y=20, w=90)
    
    bar_tmp = tempfile.NamedTemporaryFile(delete=False, suffix='.png')
    pio.write_image(bar_fig, bar_tmp.name)
    bar_tmp.close()
    pdf.image(bar_tmp.name, x=10, y=120, w=90)
    
    donut_tmp = tempfile.NamedTemporaryFile(delete=False, suffix='.png')
    pio.write_image(donut_fig, donut_tmp.name)
    donut_tmp.close()
    pdf.image(donut_tmp.name, x=110, y=120, w=90)
    
    # Footer
    pdf.set_y(-20)
    pdf.set_font("Arial", "I", 8)
    pdf.cell(0, 10, "Disclaimer: This is an AI-generated report for informational purposes only. Consult a qualified healthcare professional for diagnosis and treatment.", 0, 0, 'C')
    
    pdf_data = pdf.output(dest='S').encode('latin1')
    return pdf_data

# --- 5. MAIN APP LOGIC ---

# Sidebar with Dark Mode Toggle
with st.sidebar:
    st.image("https://img.icons8.com/ios/50/00A896/visible--v1.png", width=100)
    st.markdown("## OculoGuard AI ")
    st.caption("Advanced Ophthalmic Diagnostics")
    st.markdown("---")
    
    uploaded_file = st.file_uploader("📂 Upload Patient Scan ⬆️", type=["jpg", "png", "jpeg"])
    
    st.markdown("### ⚙️ System Status")
    st.success("✔ Model Loaded (ResNet50)")
    st.info("✔ GPU Acceleration: Disabled")
    st.warning("⚠ Demo Mode: Non-Medical Device")
    
    st.markdown("---")
    st.button("Toggle Dark Mode <i class='fas fa-moon'></i>", on_click=toggle_dark_mode)

# Multi-Page Layout with Tabs
tab1, tab2, tab3 = st.tabs([
   "🔍 Analysis",
   "📜 History",
   "ℹ️ About"
])


with tab1:
    st.markdown("## ⚕️ AI-Powered Eye Disease Diagnosis")
    st.markdown("Upload a retinal fundus image to generate a comprehensive diagnostic report.")

    # Data
    class_names = ['Cataract', 'Diabetic Retinopathy', 'Glaucoma', 'Normal']
    solutions = {
        'Cataract': {'desc': "Lens clouding affecting vision clarity.", 
                     'action': ["Consult an ophthalmologist for initial evaluation.", 
                                "Undergo comprehensive eye exam including slit-lamp test.", 
                                "Schedule cataract removal surgery with IOL implantation.", 
                                "Follow post-operative care instructions including eye drops.", 
                                "Attend follow-up visits to monitor healing and vision."], 
                     'color': "#e63946"},
        'Diabetic Retinopathy': {'desc': "Damage to retinal blood vessels due to diabetes.", 
                                 'action': ["Optimize blood sugar, pressure, and cholesterol control.", 
                                            "Consult retina specialist for fundus examination.", 
                                            "Undergo laser photocoagulation if needed for leaking vessels.", 
                                            "Receive anti-VEGF injections for macular edema.", 
                                            "Schedule regular monitoring to prevent progression."], 
                                 'color': "#d62828"},
        'Glaucoma': {'desc': "Optic nerve damage often from high intraocular pressure.", 
                     'action': ["Measure intraocular pressure (IOP) with tonometry.", 
                                "Prescribe prostaglandin analog eye drops to lower IOP.", 
                                "Consider selective laser trabeculoplasty if drops insufficient.", 
                                "Monitor visual fields and optic nerve health periodically.", 
                                "Opt for trabeculectomy surgery in advanced cases."], 
                     'color': "#f77f00"},
        'Normal': {'desc': "No detectable abnormalities in retinal structure.", 
                   'action': ["Maintain annual eye check-ups for early detection.", 
                              "Adopt a diet rich in antioxidants and omega-3s.", 
                              "Use UV-protective eyewear outdoors.", 
                              "Control systemic health factors like blood pressure.", 
                              "Promote eye hygiene and avoid strain from screens."], 
                   'color': "#2a9d8f"}
    }

    # Loading Model
    try:
        model = load_model()
    except:
        st.error("Model file not found. Please ensure 'eye_disease_resnet50_model.h5' is in the directory.")
        st.stop()

    if uploaded_file:
        # 1. Image Processing
        image = Image.open(uploaded_file).convert('RGB')
        
        # Display Image and Analyze Button (Reduced Size)
        st.markdown('<div class="med-card">', unsafe_allow_html=True)
        st.image(image, caption="Patient Scan ID: #8492A ", width=400)  # Reduced width
        st.markdown('</div>', unsafe_allow_html=True)
        
        if st.button("▶ RUN DIAGNOSTICS"):
            progress = st.progress(0)
            with st.spinner("Analyzing Retinal Layers..."):
                # Lottie Animation
                lottie_eye_scan = load_lottie_url("https://assets3.lottiefiles.com/packages/lf20_1B9f1R.json")  # Valid eye-related Lottie JSON (eye blink animation)
                if lottie_eye_scan is not None:
                    st_lottie(lottie_eye_scan, height=200, key="eye_scan")
                else:
                    st.warning("Unable to load animation. Proceeding with analysis.")
                
                for perc in range(100):
                    time.sleep(0.01)
                    progress.progress(perc + 1)
                
                # Predict
                processed_img = preprocess_image(image)
                preds = model.predict(processed_img)
                scores = tf.nn.softmax(preds[0]).numpy() if np.max(preds) > 1 else preds[0]
                
                # Logic
                class_idx = np.argmax(scores)
                result_name = class_names[class_idx]
                confidence = scores[class_idx] * 100
                percentages = scores * 100
                
                data = solutions[result_name]
                
                # --- VISUALIZATION 1: METRICS ROW ---
                m1, m2, m3 = st.columns(3)
                m1.metric("🩺 Primary Diagnosis", result_name)  
                m2.metric("✅ Confidence", f"{confidence:.2f}%")
                m3.metric("⚠ Severity Risk", "High" if result_name != "Normal" else "Low")

                st.markdown("---")
                
                # --- LAYOUT FOR CHARTS (Organized Sequentially as Requested) ---
                # 2nd: Confidence Gauge and Class Distribution side by side below image
                row2_col1, row2_col2 = st.columns(2)
                
                with row2_col1:
                    st.markdown("### 1. Confidence Gauge ")
                    gauge_fig = plot_gauge(confidence)
                    st.plotly_chart(gauge_fig, use_container_width=True)
                
                with row2_col2:
                    st.markdown("### 3. Class Distribution ")
                    bar_fig = plot_bar(class_names, percentages)
                    st.plotly_chart(bar_fig, use_container_width=True)
                
                # 3rd: Probability Radar and Certainty Split side by side below above
                row3_col1, row3_col2 = st.columns(2)
                
                with row3_col1:
                    st.markdown("### 2. Probability Radar ")
                    radar_fig = plot_radar(class_names, percentages)
                    st.plotly_chart(radar_fig, use_container_width=True)
                
                with row3_col2:
                    st.markdown("### 4. Certainty Split ")
                    donut_fig = plot_donut(class_names, percentages)
                    st.plotly_chart(donut_fig, use_container_width=True)
                
                # --- VISUALIZATION 5: RECOMMENDED CLINICAL PATHWAY (Graphical + Sentences) ---
                st.markdown("### 📋 Recommended Clinical Pathway ")
                with st.expander("View Detailed Pathway "):
                    st.markdown('<div class="med-card">', unsafe_allow_html=True)
                    st.write(f"**Condition:** {data['desc']}")
                    
                    # Graphical Timeline with 5 Steps and Hover
                    steps = data['action']
                    st.markdown(f"""
                    <div class="timeline-container">
                        <div class="timeline-step">
                            <div style="background:{data['color']}; color:white; width:40px; height:40px; border-radius:50%; display:flex; align-items:center; justify-content:center; margin:0 auto;">1</div>
                            <p style="font-size:12px; margin-top:5px;">{steps[0]}</p>
                        </div>
                        <div class="timeline-divider"></div>
                        <div class="timeline-step">
                            <div style="background:{data['color']}; color:white; width:40px; height:40px; border-radius:50%; display:flex; align-items:center; justify-content:center; margin:0 auto;">2</div>
                            <p style="font-size:12px; margin-top:5px;">{steps[1]}</p>
                        </div>
                        <div class="timeline-divider"></div>
                        <div class="timeline-step">
                            <div style="background:{data['color']}; color:white; width:40px; height:40px; border-radius:50%; display:flex; align-items:center; justify-content:center; margin:0 auto;">3</div>
                            <p style="font-size:12px; margin-top:5px;">{steps[2]}</p>
                        </div>
                        <div class="timeline-divider"></div>
                        <div class="timeline-step">
                            <div style="background:{data['color']}; color:white; width:40px; height:40px; border-radius:50%; display:flex; align-items:center; justify-content:center; margin:0 auto;">4</div>
                            <p style="font-size:12px; margin-top:5px;">{steps[3]}</p>
                        </div>
                        <div class="timeline-divider"></div>
                        <div class="timeline-step">
                            <div style="background:{data['color']}; color:white; width:40px; height:40px; border-radius:50%; display:flex; align-items:center; justify-content:center; margin:0 auto;">5</div>
                            <p style="font-size:12px; margin-top:5px;">{steps[4]}</p>
                        </div>
                    </div>
                    """, unsafe_allow_html=True)
                    
                    # Sentences
                    st.markdown("### Detailed Steps: ")
                    for step in steps:
                        st.write(f"- {step} ")
                    
                    st.markdown('</div>', unsafe_allow_html=True)
                
                # --- PDF Download Button ---
                pdf_data = generate_pdf_report(image, result_name, confidence, data, percentages, class_names, gauge_fig, radar_fig, bar_fig, donut_fig)
                st.download_button("📄 Download PDF Report ", data=pdf_data, file_name="oculoguard_report.pdf", mime="application/pdf")

    else:
        # Empty State Background
        st.info("👋 Waiting for patient data... Please upload an image from the sidebar. ")

with tab2:
    st.markdown("## Analysis History ")
    st.write("History feature coming soon... Track past scans and results here.")

with tab3:
    st.markdown("## About OculoGuard ")
    st.write("OculoGuard is an AI-powered tool for eye disease detection. Built with Streamlit, TensorFlow, and love for healthcare innovation.")

# --- HIGH-QUALITY FOOTER ---
st.markdown("""
    <footer style='text-align:center; margin-top: 40px; font-size: 12px; color: #00A896;'>
        <p>© 2023 OculoGuard AI. All rights reserved. | <a href='mailto:support@oculoguard.com'>Contact Us</a> | Version 1.0</p>
        <p>Disclaimer: Not a substitute for professional medical advice.</p>
    </footer>
""", unsafe_allow_html=True)