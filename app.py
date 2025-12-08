import streamlit as st
import pandas as pd
import joblib
import matplotlib.pyplot as plt
import qrcode
from fpdf import FPDF
from io import BytesIO
import graphviz

# --- PAGE CONFIGURATION ---
st.set_page_config(
    page_title="EcoPyro Solutions | Simulator",
    page_icon="🔥",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --- BRANDING ---
LOGO_URL = "https://img.icons8.com/color/96/fire-element.png" 
APP_URL = "https://ecopyro-solutions-ubum5fbvskbrymdyst2q3c.streamlit.app/"

# --- LOAD MODEL ---
@st.cache_resource
def load_model():
    try:
        return joblib.load('pyrolysis_model.pkl')
    except:
        return None

model = load_model()

# --- ENERGY & QUALITY CALCULATIONS ---
def calculate_quality(data):
    """
    Calculates Quality Grade based on Energy Content (HHV).
    Returns: Grade (A/B/C), Description, Color
    """
    c, h, o = data['C'], data['H'], data['O']
    
    # Internal Calculation (Dulong's Formula)
    hhv = (0.3383 * c) + 1.422 * (h - (o / 8))
    if hhv < 0: hhv = 0
    
    # Assign Grade & Simple Meaning
    if hhv >= 25:
        grade = "Grade A (Premium)"
        desc = "High energy density. Excellent for industrial fuel or electricity generation."
        color = "#2ecc71" # Green
    elif hhv >= 15:
        grade = "Grade B (Standard)"
        desc = "Moderate energy density. Suitable for general heating applications."
        color = "#f1c40f" # Yellow
    else:
        grade = "Grade C (Low)"
        desc = "Low energy density. May require upgrading or mixing with other fuels."
        color = "#e74c3c" # Red
        
    return grade, desc, color

# --- STRICT VALIDATION LOGIC ---
def validate_inputs(data):
    errors = []
    
    # 1. No Negative Values
    for key, value in data.items():
        if value < 0:
            errors.append(f"⛔ Input '{key}' cannot be negative ({value}).")

    # 2. Percentage Limits (>100% check)
    percent_cols = ['C', 'H', 'O', 'N', 'M', 'Ash', 'VM', 'FC']
    for col in percent_cols:
        if data[col] > 100:
            errors.append(f"⛔ {col} cannot exceed 100% (You entered {data[col]}%).")

    # 3. Proximate Analysis Logic (Must sum to ~100%)
    prox_sum = data['M'] + data['Ash'] + data['VM'] + data['FC']
    if not (95 <= prox_sum <= 105):
        errors.append(f"⚠️ Proximate Analysis Invalid: Sums to {prox_sum:.2f}%. (M+Ash+VM+FC should be ~100%)")

    # 4. Ultimate Analysis Logic (Must sum to ~100%)
    ult_sum = data['C'] + data['H'] + data['O'] + data['N']
    if not (95 <= ult_sum <= 105):
         errors.append(f"⚠️ Ultimate Analysis Invalid: Sums to {ult_sum:.2f}%. (C+H+O+N should be ~100%)")

    # 5. Process Limits
    if not (200 <= data['FT'] <= 1200):
        errors.append(f"⚠️ Temperature {data['FT']}°C is out of range. (Allowed: 200 - 1200°C)")
    
    if not (1 <= data['HR'] <= 200):
        errors.append(f"⚠️ Heating Rate {data['HR']}°C/min is out of range. (Allowed: 1 - 200°C/min)")

    return errors

# --- PDF REPORT CLASS ---
class PDFReport(FPDF):
    def header(self):
        self.set_font('Arial', 'B', 15)
        self.cell(80) 
        self.cell(30, 10, 'EcoPyro Solutions', 0, 0, 'C')
        self.ln(20)
        self.set_draw_color(200, 200, 200)
        self.line(10, 25, 200, 25)
        self.ln(10)

    def footer(self):
        self.set_y(-15)
        self.set_font('Arial', 'I', 8)
        self.set_text_color(128)
        self.cell(0, 10, f'Page {self.page_no()}', 0, 0, 'C')

def create_pdf(inputs, results, grade, desc, chart_image):
    pdf = PDFReport()
    pdf.add_page()
    pdf.set_auto_page_break(auto=True, margin=15)
    
    # Title
    pdf.set_font("Arial", 'B', 16)
    pdf.cell(0, 10, "Pyrolysis Simulation Report", ln=True, align='L')
    pdf.ln(5)
    
    # 1. Inputs
    pdf.set_fill_color(240, 240, 240)
    pdf.set_font("Arial", 'B', 12)
    pdf.cell(0, 10, " 1. Simulation Parameters", ln=True, fill=True)
    pdf.ln(2)
    
    pdf.set_font("Arial", size=10)
    text_input = (
        f"Feedstock Composition:\n"
        f"   - Carbon: {inputs['C']:.2f}%  | Hydrogen: {inputs['H']:.2f}%\n"
        f"   - Oxygen: {inputs['O']:.2f}%  | Nitrogen: {inputs['N']:.2f}%\n"
        f"   - Moisture: {inputs['M']:.2f}% | Ash: {inputs['Ash']:.2f}%\n"
        f"   - Volatiles: {inputs['VM']:.2f}% | Fixed Carbon: {inputs['FC']:.2f}%\n\n"
        f"Operating Conditions:\n"
        f"   - Temperature: {inputs['FT']:.2f} C\n"
        f"   - Heating Rate: {inputs['HR']:.2f} C/min\n"
        f"   - Flow Rate: {inputs['FR']:.2f} ml/min\n"
        f"   - Particle Size: {inputs['PS']:.2f} mm"
    )
    pdf.multi_cell(0, 7, text_input)
    pdf.ln(5)
    
    # 2. Quality Analysis (NEW SIMPLE SECTION)
    pdf.set_font("Arial", 'B', 12)
    pdf.cell(0, 10, " 2. Quality Grade Assessment", ln=True, fill=True)
    pdf.ln(2)
    
    pdf.set_font("Arial", 'B', 11)
    pdf.cell(0, 8, f"Fuel Grade: {grade}", ln=True)
    
    pdf.set_font("Arial", 'I', 10)
    pdf.cell(0, 8, f"Assessment: {desc}", ln=True)
    pdf.ln(5)

    # 3. Results
    pdf.set_font("Arial", 'B', 12)
    pdf.cell(0, 10, " 3. Predicted Yields", ln=True, fill=True)
    pdf.ln(2)
    
    pdf.set_font("Arial", size=11)
    pdf.cell(60, 10, f"Product Phase", border=1, align='C')
    pdf.cell(40, 10, f"Yield (%)", border=1, align='C')
    pdf.ln()
    
    pdf.cell(60, 10, f"Bio-Oil (Liquid)", border=1)
    pdf.cell(40, 10, f"{results['Liquid']:.2f} %", border=1, align='C')
    pdf.ln()
    
    pdf.cell(60, 10, f"Bio-Char (Solid)", border=1)
    pdf.cell(40, 10, f"{results['Solid']:.2f} %", border=1, align='C')
    pdf.ln()
    
    pdf.cell(60, 10, f"Syngas (Gas)", border=1)
    pdf.cell(40, 10, f"{results['Gas']:.2f} %", border=1, align='C')
    pdf.ln(10)

    # 4. Chart
    pdf.set_font("Arial", 'B', 12)
    pdf.cell(0, 10, " 4. Distribution Chart", ln=True, fill=True)
    pdf.ln(5)
    
    if chart_image:
        import tempfile
        with tempfile.NamedTemporaryFile(delete=False, suffix=".png") as tmpfile:
            chart_image.savefig(tmpfile.name, bbox_inches='tight')
            pdf.image(tmpfile.name, x=15, w=120)

    return pdf.output(dest='S').encode('latin-1')

# --- MAIN NAVIGATION ---
st.sidebar.image(LOGO_URL, width=80)
st.sidebar.markdown("# EcoPyro Solutions")
page = st.sidebar.radio("Menu", ["Simulator", "About"])

# ==========================
# PAGE 1: SIMULATOR
# ==========================
if page == "Simulator":
    st.title("🔥 Pyrolysis Yield Simulator")
    st.caption("Advanced AI Prediction Tool by EcoPyro Solutions")
    
    if model is None:
        st.error("⚠️ Model file missing. Please run `train_model.py`.")
        st.stop()

    with st.form("sim_form"):
        st.markdown("### 1. Feedstock Properties")
        c1, c2, c3, c4 = st.columns(4)
        c = c1.number_input("Carbon (C) %", 0.0, 200.0, 48.0) 
        h = c2.number_input("Hydrogen (H) %", 0.0, 100.0, 6.0)
        o = c3.number_input("Oxygen (O) %", 0.0, 100.0, 44.0)
        n = c4.number_input("Nitrogen (N) %", 0.0, 100.0, 0.5)
        
        c5, c6, c7, c8 = st.columns(4)
        m = c5.number_input("Moisture %", 0.0, 100.0, 10.0)
        ash = c6.number_input("Ash %", 0.0, 100.0, 1.5)
        vm = c7.number_input("Volatiles %", 0.0, 100.0, 75.0)
        fc = c8.number_input("Fixed C %", 0.0, 100.0, 13.5)
        
        st.markdown("### 2. Operating Conditions")
        p1, p2, p3, p4 = st.columns(4)
        ft = p1.number_input("Temperature (°C)", 0, 2000, 500)
        hr = p2.number_input("Heating Rate (°C/min)", 0.0, 500.0, 20.0)
        fr = p3.number_input("Flow Rate (ml/min)", 0.0, 1000.0, 100.0)
        ps = p4.number_input("Particle Size (mm)", 0.01, 20.0, 0.5)
        
        submitted = st.form_submit_button("🚀 Run Simulation", type="primary")

    if submitted:
        # Gather Inputs
        input_dict = {
            'C': c, 'H': h, 'O': o, 'N': n,
            'M': m, 'Ash': ash, 'VM': vm, 'FC': fc,
            'FT': ft, 'HR': hr, 'FR': fr, 'PS': ps
        }
        
        # Validate Inputs
        validation_errors = validate_inputs(input_dict)
        
        if validation_errors:
            st.error("🚨 Simulation Failed: Invalid Inputs")
            for err in validation_errors:
                st.error(err)
            st.stop()
        
        # Run Prediction
        cols = ['C', 'H', 'O', 'N', 'Ash', 'M', 'VM', 'FC', 'PS', 'FT', 'HR', 'FR']
        input_df = pd.DataFrame([list(input_dict.values())], columns=list(input_dict.keys()))
        input_df = input_df[cols]
        
        raw_pred = model.predict(input_df)[0]
        total = sum(raw_pred)
        
        # Normalize Results
        res = {
            'Liquid': (raw_pred[0]/total)*100, 
            'Solid': (raw_pred[1]/total)*100, 
            'Gas': (raw_pred[2]/total)*100
        }
        
        # Calculate Quality (NEW)
        grade, desc, color = calculate_quality(input_dict)
        
        # --- RESULTS DISPLAY ---
        st.divider()
        st.subheader("✅ Simulation Results")
        
        # Row 1: Energy & Quality (SIMPLE VIEW)
        st.markdown("#### ⚡ Output Quality")
        st.markdown(f"""
        <div style="background-color: {color}; padding: 20px; border-radius: 10px; text-align: center; color: white;">
            <h2 style="margin:0;">{grade}</h2>
            <p style="margin:0; font-size: 1.1em;">{desc}</p>
        </div>
        """, unsafe_allow_html=True)
        
        st.divider()
        
        # Row 2: Yields
        st.markdown("#### 📦 Product Yields")
        k1, k2, k3 = st.columns(3)
        k1.metric("Bio-Oil", f"{res['Liquid']:.2f}%")
        k2.metric("Bio-Char", f"{res['Solid']:.2f}%")
        k3.metric("Syngas", f"{res['Gas']:.2f}%")
        
        # Row 3: Charts & Export
        c_chart, c_qr = st.columns([2, 1])
        with c_chart:
            fig, ax = plt.subplots(figsize=(5, 3))
            ax.pie(res.values(), labels=['Oil', 'Char', 'Gas'], autopct='%1.1f%%', colors=['#3498db', '#34495e', '#2ecc71'])
            st.pyplot(fig)
            
        with c_qr:
            st.markdown("#### 📄 Export")
            pdf_data = create_pdf(input_dict, res, grade, desc, fig)
            st.download_button("📥 Download Report (PDF)", pdf_data, "EcoPyro_Report.pdf", "application/pdf")
            
            st.markdown("#### 📱 Share App")
            qr_img = qrcode.make(APP_URL)
            buf = BytesIO()
            qr_img.save(buf)
            st.image(buf, width=150)
            st.caption(f"Scans to App")

# ==========================
# PAGE 2: ABOUT
# ==========================
elif page == "About":
    st.title("Welcome to EcoPyro Solutions")
    
    st.markdown("""
    ### ♻️ About This Tool
    Developed by chemical engineering students, this tool helps beginners in process engineering with calculations related to **Biomass Pyrolysis** product prediction and analysis.
    """)
    
    st.markdown("""
    ### 🔍 What is Pyrolysis?
    **Pyrolysis** is a thermochemical decomposition technology that converts various organic materials into valuable biofuels:
    * Biomass (Wood, Crops) 🌳
    * Agricultural Residue 🌾
    * Algae & Plastic Waste 🧴
    * Custom Feedstocks 🧪
    
    Through specific processing steps shown in our interactive block flow diagram, this feedstock is transformed into useful products.
    """)
    
    # --- FLOW DIAGRAM ---
    flow = graphviz.Digraph()
    flow.attr(rankdir='LR')
    flow.attr('node', shape='box', style='', fontname='Arial', color='black')
    
    flow.node('Feed', 'Feedstock\n(Biomass)', shape='plaintext')
    flow.node('Pre', 'Pre-Treatment')
    flow.node('Reactor', 'Pyrolysis\nReactor')
    flow.node('Sep', 'Cyclone\nSeparation')
    
    flow.node('Oil', 'Bio-Oil', shape='plaintext')
    flow.node('Char', 'Bio-Char', shape='plaintext')
    flow.node('Gas', 'Syngas', shape='plaintext')

    flow.edge('Feed', 'Pre')
    flow.edge('Pre', 'Reactor')
    flow.edge('Reactor', 'Sep')
    flow.edge('Sep', 'Oil')
    flow.edge('Sep', 'Char')
    flow.edge('Sep', 'Gas')
    
    st.graphviz_chart(flow)
    
    st.divider()
    
    st.markdown("""
    ### 📊 Report Contents
    Your generated report will include:
    * **⚡ Output Quality:** Fuel grading (A/B/C) and practical usage assessment.
    * **🔥 Yield Analysis:** Percentage breakdown of Liquid, Solid, and Gas phases.
    * **🌱 Process Summary:** Detailed list of operating conditions and feedstock composition.
    * **🏷️ Visual Analytics:** Distribution charts and data-driven insights.
    """)
    
    st.divider()
    
    st.markdown("""
    ### 🛠️ How to Use This Tool
    
    **1️⃣ Feedstock Properties**
    Input component percentages (Carbon, Hydrogen, Moisture, etc.)
    
    **2️⃣ Composition Analysis**
    Ensure Proximate and Ultimate analysis sum to ~100%
    
    **3️⃣ Process Customization**
    Set Temperature, Heating Rate, and Flow Rate
    
    **4️⃣ Validation Check**
    The app automatically checks for logical errors
    
    **5️⃣ Results & Quality**
    View yield prediction and simplified Fuel Grade (A - Premium, B - Standard, C - Low)
    
    **6️⃣ Report Generation**
    Download detailed PDF report
    """)
