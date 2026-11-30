
import streamlit as st
import sys 
from pathlib import Path 
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
from scripts.crop_predictor import (
    load_crop_model,
    load_class_names,
    predict_disease
)
from scripts.agrisaarthi_advisor import generate_advice
LOGO_PATH = PROJECT_ROOT / "assets" / "agrisaarthi_logo.svg"

# ================= LLAMA AI ADVISORY =================

import ollama

def generate_llama_advisory(disease, language="English"):
    language_map = {
        "English": "English",
        "Marathi": "Marathi",
        "Hindi": "Hindi",
        "मराठी": "Marathi",
        "हिंदी": "Hindi"
    }

    selected_language = language_map.get(language, "English")

    prompt = f"""
You are Agrisaarthi, an agricultural advisory assistant.

Detected crop disease: {disease}

Provide practical farming advice in {selected_language}.

Include:
1. Disease explanation
2. Main symptoms
3. Recommended control measures
4. Prevention methods
5. Farmer safety precautions

Rules:
- Use simple, farmer-friendly language.
- Avoid repeating information.
- Do not invent pesticide dosages.
- Recommend consulting local agricultural experts
  before applying chemical treatments.
- Keep the answer concise.
"""

    try:
        response = ollama.chat(
            model="llama3.2:3b",
            messages=[
                {
                    "role": "system",
                    "content": "You are a reliable agricultural assistant."
                },
                {
                    "role": "user",
                    "content": prompt
                }
            ],
            options={"temperature": 0.3}
        )

        return response["message"]["content"]

    except Exception as e:
        return f"AI advisory unavailable: {str(e)}"

# ================= END LLAMA AI ADVISORY =================

# ==========================================
# AGRISAARTHI - MAIN APPLICATION
# ==========================================

st.set_page_config(
    page_title="Agrisaarthi",
    page_icon="🌱",
    layout="centered",
    initial_sidebar_state="collapsed"
)

@st.cache_resource
def get_prediction_resources():
    model = load_crop_model()
    class_names = load_class_names()
    return model, class_names

# ==========================================
# OFFICIAL AGRISAARTHI COLOUR PALETTE
# ==========================================

COLORS = {
    "mauve": "#D4B5C2",
    "olive": "#75853E",
    "forest": "#131B11",
    "leaf": "#598923",
    "terracotta": "#AE7B6A",
    "sage_teal": "#4B6861",
    "deep_olive": "#576F1C",
    "green": "#447111",
    "woodland": "#334E3C",
    "light_sage": "#84AF57",
    "dark_olive": "#203015",
    "deep_green": "#2D5007",
    "background": "#F5F6F0",
    "card": "#EAF0E2",
    "white": "#FFFFFF"
}

# ==========================================
# LANGUAGE CONTENT
# ==========================================

TEXT = {

    "English": {
        "choose": "Choose Your Preferred Language",
        "tagline": "Smart Agriculture • Healthy Crops • Better Future",
        "welcome": "Welcome to Agrisaarthi!",
        "subtitle": "Your Smart Agricultural Assistant",
        "description": "Identify crop diseases and receive simple "
                       "agricultural guidance.",
        "diagnosis": "Crop Disease Diagnosis",
        "upload": "Upload or capture a crop photograph",
        "advisory": "Agricultural Advice",
        "advisory_desc": "Get simple guidance for crop care and disease management.",
        "history": "My Results",
        "history_desc": "View your previous crop diagnoses.",
        "start": "Start Crop Diagnosis",
        "change": "Change Language",
        "footer": "Healthy Crops, Prosperous Farmers"
    },

    "मराठी": {
        "choose": "तुमची आवडती भाषा निवडा",
        "tagline": "स्मार्ट शेती • निरोगी पिके • उज्ज्वल भविष्य",
        "welcome": "ॲग्रीसारथीमध्ये आपले स्वागत आहे!",
        "subtitle": "तुमचा स्मार्ट शेती सहाय्यक",
        "description": "पिकांचे रोग ओळखा आणि सोप्या भाषेत "
                       "शेतीविषयक मार्गदर्शन मिळवा.",
        "diagnosis": "पिकांच्या रोगांची तपासणी",
        "upload": "पिकाचा फोटो अपलोड करा किंवा काढा",
        "advisory": "शेतीविषयक सल्ला",
        "advisory_desc": "पिकांची काळजी आणि रोग व्यवस्थापनासाठी सोपा सल्ला मिळवा.",
        "history": "माझे निकाल",
        "history_desc": "तुमच्या मागील पीक तपासणीचे निकाल पाहा.",
        "start": "पीक तपासणी सुरू करा",
        "change": "भाषा बदला",
        "footer": "निरोगी पिके, समृद्ध शेतकरी"
    },

    "हिंदी": {
        "choose": "अपनी पसंदीदा भाषा चुनें",
        "tagline": "स्मार्ट कृषि • स्वस्थ फसलें • बेहतर भविष्य",
        "welcome": "अग्रीसारथी में आपका स्वागत है!",
        "subtitle": "आपका स्मार्ट कृषि सहायक",
        "description": "फसल के रोग पहचानें और आसान भाषा में "
                       "कृषि मार्गदर्शन प्राप्त करें।",
        "diagnosis": "फसल रोग की जाँच",
        "upload": "फसल की फोटो अपलोड करें या खींचें",
        "advisory": "कृषि सलाह",
        "advisory_desc": "फसल की देखभाल और रोग प्रबंधन के लिए आसान सलाह पाएँ।",
        "history": "मेरे परिणाम",
        "history_desc": "अपनी पिछली फसल जाँच के परिणाम देखें।",
        "start": "फसल की जाँच शुरू करें",
        "change": "भाषा बदलें",
        "footer": "स्वस्थ फसलें, समृद्ध किसान"
    }
}

# ==========================================
# DESIGN AND TYPOGRAPHY
# ==========================================

st.markdown("""
<style>

/* Main application background */
.stApp,
[data-testid="stAppViewContainer"],
[data-testid="stMain"] {
    background-color: #F5F6F0 !important;
}

/* Typography */
html, body, [class*="css"] {
    font-family: "Noto Sans Devanagari", "Noto Sans", sans-serif !important;
}

h1, h2, h3, h4, h5, h6 {
    color: #203015 !important;
    font-weight: 750 !important;
}

h1 { font-size: 36px !important; }
h2 { font-size: 28px !important; }
h3 { font-size: 23px !important; }

/* Normal text */
p, label, li,
[data-testid="stMarkdownContainer"] {
    color: #131B11;
}

p, label, li {
    font-size: 17px !important;
    line-height: 1.7 !important;
}

/* Branding */
.brand {
    color: #203015 !important;
    font-size: 38px;
    font-weight: 850;
    text-align: center;
    letter-spacing: 1px;
}

.tagline {
    color: #334E3C !important;
    font-size: 18px;
    text-align: center;
}

.welcome {
    color: #2D5007 !important;
    font-size: 29px;
    font-weight: 750;
    text-align: center;
}
.language-title {
    color: #203015 !important;
    font-size: 28px !important;
    font-weight: 750 !important;
    text-align: center;
    line-height: 1.4;
}


/* Buttons */
.stButton > button {
    background-color: #447111 !important;
    color: #FFFFFF !important;
    border: 2px solid #203015 !important;
    border-radius: 12px !important;
    min-height: 72px;
    font-size: 24px !important;
    font-weight: 800 !important;
    width: 100%;
}

.stButton > button *,
.stButton > button p {
    color: #FFFFFF !important;
}

.stButton > button:hover {
    background-color: #334E3C !important;
    border-color: #131B11 !important;
}

/* Information cards */
.app-card {
    background-color: #EAF0E2 !important;
    border: 1px solid #84AF57;
    border-radius: 15px;
    padding: 23px;
    min-height: 150px;
    margin-bottom: 12px;
}

.app-card h3 {
    color: #203015 !important;
    font-size: 21px;
}

.app-card p {
    color: #131B11 !important;
    font-size: 17px !important;
}

/* Streamlit success, warning, error and information messages */
[data-testid="stAlert"] {
    background-color: #334E3C !important;
    border: 1px solid #84AF57 !important;
    border-radius: 12px !important;
}

[data-testid="stAlert"] *,
[data-testid="stAlert"] p,
[data-testid="stAlert"] span {
    color: #FFFFFF !important;
}

/* Metrics */
[data-testid="stMetric"] {
    background-color: #EAF0E2 !important;
    border: 1px solid #84AF57;
    border-radius: 12px;
    padding: 15px;
}

[data-testid="stMetricLabel"],
[data-testid="stMetricLabel"] * {
    color: #334E3C !important;
}

[data-testid="stMetricValue"],
[data-testid="stMetricValue"] * {
    color: #203015 !important;
}

/* Input labels and upload area */
[data-testid="stFileUploader"],
[data-testid="stCameraInput"] {
    color: #131B11 !important;
}

[data-testid="stFileUploader"] *,
[data-testid="stCameraInput"] * {
    color: #131B11;
}

/* Footer */
.footer {
    color: #334E3C !important;
    font-size: 17px;
    font-weight: 700;
    text-align: center;
    padding: 25px;
}

/* Divider */
hr {
    border-color: #75853E !important;
}

/* Mobile responsiveness */
@media (max-width: 768px) {
    .brand { font-size: 29px; }
    .welcome { font-size: 23px; }
    h2 { font-size: 24px !important; }
    p { font-size: 16px !important; }
}


/* Camera and gallery upload controls */
[data-testid="stFileUploader"] section {
    background-color: #EAF0E2 !important;
    border: 2px solid #84AF57 !important;
    border-radius: 12px !important;
}

[data-testid="stFileUploader"] button,
[data-testid="stCameraInput"] button {
    background-color: #447111 !important;
    color: #FFFFFF !important;
    border: 2px solid #203015 !important;
}

[data-testid="stFileUploader"] button *,
[data-testid="stCameraInput"] button * {
    color: #FFFFFF !important;
}

[data-testid="stFileUploader"] small,
[data-testid="stFileUploader"] span,
[data-testid="stCameraInput"] label {
    color: #131B11 !important;
}

/* Bold language selection buttons */
div.st-key-marathi button,
div.st-key-hindi button,
div.st-key-english button {
    width: 100% !important;
    min-height: 72px !important;
}

div.st-key-marathi button p,
div.st-key-hindi button p,
div.st-key-english button p {
    font-size: 26px !important;
    font-weight: 900 !important;
    color: #FFFFFF !important;
}

</style>
""", unsafe_allow_html=True)


# ==========================================
# SESSION STATE
# ==========================================

if "language" not in st.session_state:
    st.session_state.language = None

if "page" not in st.session_state:
    st.session_state.page = "home"

# ==========================================
# SCREEN 1 - LANGUAGE SELECTION
# ==========================================

if st.session_state.language is None:

    st.markdown("<br><br>", unsafe_allow_html=True)

    # AGRISAARTHI LOGO
    if LOGO_PATH.exists():
        import base64

        logo_data = LOGO_PATH.read_text(encoding="utf-8")
        logo_base64 = base64.b64encode(
            logo_data.encode("utf-8")
        ).decode("utf-8")

        st.markdown(
            f'<div style="text-align:center;">'
            f'<img src="data:image/svg+xml;base64,{logo_base64}" '
            f'style="width:260px; max-width:85%; height:auto;">'
            f'</div>',
            unsafe_allow_html=True
        )

    else:
        st.markdown(
            '<div class="brand">🌱 AGRISAARTHI</div>',
            unsafe_allow_html=True
        )


    st.markdown(
        '<div class="tagline">'
        'Smart Agriculture • Healthy Crops • Better Future'
        '</div>',
        unsafe_allow_html=True
    )

    st.markdown("<br><br>", unsafe_allow_html=True)

    st.markdown(
        '<div class="language-title">'
        'Choose Your Preferred Language'
        '</div>',
        unsafe_allow_html=True
    )

    st.markdown("<br>", unsafe_allow_html=True)

    if st.button("मराठी", key="marathi", use_container_width=True):
        st.session_state.language = "मराठी"
        st.rerun()

    if st.button("हिंदी", key="hindi", use_container_width=True):
        st.session_state.language = "हिंदी"
        st.rerun()

    if st.button("English", key="english", use_container_width=True):
        st.session_state.language = "English"
        st.rerun()

    st.markdown("<br><br><br>", unsafe_allow_html=True)

    st.markdown(
        '<div class="footer">'
        '🌾 Healthy Crops, Prosperous Farmers 🌾'
        '</div>',
        unsafe_allow_html=True
    )


# ==========================================
# SCREEN 2 - HOME SCREEN
# ==========================================

elif st.session_state.page == "home":

    language = st.session_state.language
    t = TEXT[language]

    # Header

    header1, header2 = st.columns([3, 1])

    with header1:
        st.markdown(
            '<h1>🌱 AGRISAARTHI</h1>',
            unsafe_allow_html=True
        )

    with header2:
        if st.button(t["change"], key="change_language"):
            st.session_state.language = None
            st.session_state.page = "home"
            st.rerun()

    st.divider()

    # Welcome

    st.markdown(
        f'<div class="welcome">{t["welcome"]}</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        f'<div class="tagline">{t["subtitle"]}</div>',
        unsafe_allow_html=True
    )

    st.markdown("<br>", unsafe_allow_html=True)

    # Description card

    st.markdown(
        f"""
        <div class="app-card">
            <p>{t["description"]}</p>
        </div>
        """,
        unsafe_allow_html=True
    )

    # Services

    st.subheader(t["diagnosis"])

    col1, col2 = st.columns(2)

    with col1:

        st.markdown(
            f"""
            <div class="app-card">
                <h3>📸 {t["diagnosis"]}</h3>
                <p>{t["upload"]}</p>
            </div>
            """,
            unsafe_allow_html=True
        )

        if st.button(t["start"], key="start_diagnosis"):
            st.session_state.page = "diagnosis"
            st.rerun()

    with col2:

        st.markdown(
            f"""
            <div class="app-card">
                <h3>🌿 {t["advisory"]}</h3>
                <p>{t["advisory_desc"]}</p>
            </div>
            """,
            unsafe_allow_html=True
        )

        if st.button(
            t["advisory"],
            key="advisory_button"
        ):
            st.session_state.page = "direct_advisory"
            st.rerun()

    st.markdown("<br>", unsafe_allow_html=True)

    col3, col4 = st.columns(2)

    with col3:

        st.markdown(
            f"""
            <div class="app-card">
                <h3>📋 {t["history"]}</h3>
                <p>{t["history_desc"]}</p>
            </div>
            """,
            unsafe_allow_html=True
        )

        st.button(
            t["history"],
            key="history_button",
            disabled=True
        )

    with col4:

        st.markdown(
            f"""
            <div class="app-card">
                <h3>🌍 {t["change"]}</h3>
                <p>{t["choose"]}</p>
            </div>
            """,
            unsafe_allow_html=True
        )

        if st.button(t["change"], key="change_language_bottom"):
            st.session_state.language = None
            st.rerun()

    st.divider()

    st.markdown(
        f'<div class="footer">🌾 {t["footer"]} 🌾</div>',
        unsafe_allow_html=True
    )


# ==========================================
# SCREEN 3 - CROP DIAGNOSIS
# ==========================================

if (
    st.session_state.language is not None
    and st.session_state.page == "diagnosis"
):

    language = st.session_state.language
    t = TEXT[language]

    st.divider()
    st.subheader(t["diagnosis"])
    st.write(t["upload"])

    # Camera capture
    if language == "मराठी":
        camera_label = "फोटो काढा"
        gallery_label = "अपलोड करा"
    elif language == "हिंदी":
        camera_label = "फ़ोटो लें"
        gallery_label = "अपलोड करें"
    else:
        camera_label = "Take Photo"
        gallery_label = "Upload"

    camera_image = st.camera_input(
        camera_label,
        key="crop_camera"
    )

    # Gallery upload
    if language == "मराठी":
        st.markdown(
            "किंवा तुमच्या गॅलरीमधून पिकाचा फोटो निवडा  \n"
            "Or select a photograph of your crop from your gallery"
        )
    elif language == "हिंदी":
        st.markdown(
            "या अपनी गैलरी से अपनी फसल की तस्वीर चुनें  \n"
            "Or select a photograph of your crop from your gallery"
        )
    else:
        st.markdown("Or select a photograph of your crop from your gallery")

    uploaded_file = st.file_uploader(
        "Gallery photograph",
        type=["jpg", "jpeg", "png"],
        key="crop_image",
        label_visibility="collapsed"
    )

    # Prefer gallery image if selected, otherwise camera image
    image_file = uploaded_file if uploaded_file is not None else camera_image

    if image_file is not None:

        image = Image.open(image_file).convert("RGB")

        st.image(
            image,
            caption=t["upload"],
            use_container_width=True
       )
        
    if language == "मराठी":
        analyse_label = "🔍 पिकाचे विश्लेषण करा"
    elif language == "हिंदी":
        analyse_label = "🔍 फसल का विश्लेषण करें"
    else:
        analyse_label = "🔍 Analyse Crop"

    if st.button(analyse_label, key="analyse_crop"):

            with st.spinner("Analysing your crop..."):

                try:
                    model, class_names = get_prediction_resources()

                    result = predict_disease(
                        image,
                        model,
                        class_names
                    )

                    if result["success"]:

                        st.session_state.analysis_result = result
                        st.session_state.analysis_image = image.copy()
                        st.session_state.page = "results"

                        st.rerun()

                    else:
                        st.error(result["message"])

                except Exception as error:
                    if language == "मराठी":
                        st.error("प्रतिमेचे विश्लेषण करता आले नाही. कृपया पुन्हा प्रयत्न करा.")
                    elif language == "हिंदी":
                        st.error("तस्वीर का विश्लेषण नहीं हो सका। कृपया दोबारा प्रयास करें।")
                    else:
                        st.error(f"Unable to analyse image: {error}")
    if st.button("← " + t["welcome"], key="back_home"):
        st.session_state.page = "home"
        st.rerun()

# ==========================================
# SCREEN 4 - DISEASE RESULTS
# ==========================================
if (
    st.session_state.language is not None
    and st.session_state.page == "results"
):

    language = st.session_state.language
    result = st.session_state.analysis_result
    image = st.session_state.analysis_image

    # Translations
    if language == "मराठी":
        title = "🌱 पिकाच्या तपासणीचे निकाल"
        image_caption = "तपासणी केलेल्या पिकाचा फोटो"
        crop_label = "🌾 पीक"
        healthy_message = "✅ तुमचे पीक निरोगी दिसत आहे!"
        healthy_description = (
            "मॉडेलने कोणताही रोग ओळखलेला नाही. "
            "पिकाची नियमित तपासणी आणि काळजी घेत राहा."
        )
        disease_warning = "⚠️ पिकामध्ये संभाव्य रोग आढळला"
        detected_label = "🔍 ओळखलेली स्थिती"
        disease_description = (
            "या प्रतिमेमध्ये या रोगाशी संबंधित लक्षणे दिसत आहेत. "
            "कोणतीही कृती करण्यापूर्वी निदानाची खात्री करून घ्या."
        )
        confidence_label = "मॉडेलचा विश्वास गुण"
        uncertain_warning = (
            "रोगाचे निदान निश्चित नाही. कृपया आणखी एक स्पष्ट फोटो "
            "काढा किंवा कृषी तज्ज्ञांचा सल्ला घ्या."
        )
        ai_warning = (
            "हे AI आधारित प्रतिमा विश्लेषण आहे. "
            "हे शेतातील निश्चित निदान नाही."
        )
        advisory_button = "🌿 कृषी सल्ला पहा"
        diagnosis_button = "← पीक तपासणीकडे परत जा"
        home_button = "← मुख्य पृष्ठावर परत जा"

    elif language == "हिंदी":
        title = "🌱 फसल जाँच के परिणाम"
        image_caption = "विश्लेषण की गई फसल की तस्वीर"
        crop_label = "🌾 फसल"
        healthy_message = "✅ आपकी फसल स्वस्थ दिखाई दे रही है!"
        healthy_description = (
            "मॉडल ने किसी बीमारी का पता नहीं लगाया है। "
            "फसल की नियमित जाँच और देखभाल करते रहें।"
        )
        disease_warning = "⚠️ फसल में संभावित बीमारी का पता चला"
        detected_label = "🔍 पहचानी गई स्थिति"
        disease_description = (
            "इस तस्वीर में इस बीमारी से जुड़े लक्षण दिखाई दे रहे हैं। "
            "कोई कदम उठाने से पहले जाँच की पुष्टि करें।"
        )
        confidence_label = "मॉडल का विश्वास स्कोर"
        uncertain_warning = (
            "बीमारी की पहचान निश्चित नहीं है। कृपया एक और स्पष्ट तस्वीर लें "
            "या कृषि विशेषज्ञ से सलाह लें।"
        )
        ai_warning = (
            "यह AI आधारित तस्वीर का विश्लेषण है। "
            "यह खेत में की गई निश्चित जाँच नहीं है।"
        )
        advisory_button = "🌿 कृषि सलाह देखें"
        diagnosis_button = "← फसल जाँच पर वापस जाएँ"
        home_button = "← मुख्य पृष्ठ पर वापस जाएँ"

    else:
        title = "🌱 Crop Diagnosis Results"
        image_caption = "Analysed crop photograph"
        crop_label = "🌾 Crop"
        healthy_message = "✅ Your crop appears healthy!"
        healthy_description = (
            "No disease was detected by the model. "
            "Continue regular crop monitoring and care."
        )
        disease_warning = "⚠️ Possible crop disease detected"
        detected_label = "🔍 Detected condition"
        disease_description = (
            "The image shows features associated with this condition. "
            "Please verify the diagnosis before taking action."
        )
        confidence_label = "Model confidence score"
        uncertain_warning = (
            "The prediction is uncertain. Please capture another clear "
            "photograph or consult an agricultural expert."
        )
        ai_warning = (
            "This is an AI-based image assessment, not a "
            "confirmed field diagnosis."
        )
        advisory_button = "Continue to Agricultural Advisory 🌿"
        diagnosis_button = "← Back to Crop Diagnosis"
        home_button = "← Back to Home"

    st.divider()
    st.subheader(title)

    st.image(
        image,
        caption=image_caption,
        width=400
    )

    crop = result["crop"]
    disease = result["disease"]
    confidence = result["confidence"]

    # Farmer-friendly crop and disease names
    crop_names = {
        "Tomato": {"मराठी": "टोमॅटो", "हिंदी": "टमाटर"},
        "Potato": {"मराठी": "बटाटा", "हिंदी": "आलू"},
        "Rice": {"मराठी": "भात", "हिंदी": "धान"},
        "Cotton": {"मराठी": "कापूस", "हिंदी": "कपास"},
        "Soybean": {"मराठी": "सोयाबीन", "हिंदी": "सोयाबीन"}
    }

    disease_names = {
        "Late Blight": {
            "मराठी": "पानांवर व खोडावर पडणारा करपा",
            "हिंदी": "पत्तों और तने का झुलसा रोग"
        },
        "Early Blight": {
            "मराठी": "करपा रोग",
            "हिंदी": "अगेती झुलसा रोग"
        }
    }

    display_crop = crop_names.get(crop, {}).get(language, crop)
    disease_translation = {}
    for name, names in disease_names.items():
        if name.strip().lower() == disease.strip().lower():
            disease_translation = names
            break

    display_disease = disease_translation.get(language, disease)
    st.markdown(f"### {crop_label}: {display_crop}")

    if disease.lower() == "healthy":

        st.success(healthy_message)
        st.markdown(healthy_description)

    else:

        st.error(disease_warning)

        st.markdown(
            f"### {detected_label}: {display_disease}"
        )

        st.write(disease_description)

    st.metric(
        confidence_label,
        f"{confidence * 100:.2f}%"
    )

    if not result["is_confident"]:
        st.warning(uncertain_warning)

    st.info(ai_warning)

    if st.button(advisory_button):
        st.session_state.page = "advisory"
        st.rerun()

    if st.button(diagnosis_button):
        st.session_state.page = "diagnosis"
        st.rerun()

    if st.button(home_button):
        st.session_state.page = "home"
        st.rerun()

# ==========================================
# SCREEN 5 - AGRICULTURAL ADVISORY
# ==========================================

if (
    st.session_state.language is not None
    and st.session_state.page == "advisory"
):

    language = st.session_state.language
    result = st.session_state.analysis_result

    # Farmer-friendly translations
    crop_names = {
        "Tomato": {"मराठी": "टोमॅटो", "हिंदी": "टमाटर"},
        "Potato": {"मराठी": "बटाटा", "हिंदी": "आलू"},
        "Rice": {"मराठी": "भात", "हिंदी": "धान"},
        "Cotton": {"मराठी": "कापूस", "हिंदी": "कपास"},
        "Soybean": {"मराठी": "सोयाबीन", "हिंदी": "सोयाबीन"}
    }

    disease_names = {
        "Late Blight": {
            "मराठी": "पानांवर व खोडावर पडणारा करपा",
            "हिंदी": "पत्तों और तने का झुलसा रोग"
        },
        "Early Blight": {
            "मराठी": "करपा रोग",
            "हिंदी": "अगेती झुलसा रोग"
        }
    }

    crop = result["crop"]
    disease = result["disease"]

    display_crop = crop_names.get(crop, {}).get(language, crop)

    disease_translation = {}
    for name, names in disease_names.items():
        if name.strip().lower() == disease.strip().lower():
            disease_translation = names
            break

    display_disease = disease_translation.get(language, disease)

    if language == "मराठी":
        title = "🌿 शेतीविषयक सल्ला"
        crop_label = "🌾 पीक"
        disease_label = "🔍 संभाव्य रोग"
        info_text = (
            "हा सल्ला AI प्रतिमा तपासणी आणि उपलब्ध "
            "कृषी माहितीवर आधारित आहे."
        )
        warning_text = (
            "फोटोवरून रोगाची खात्री पटलेली नाही. "
            "कृपया कोणतीही कृती करण्यापूर्वी कृषी तज्ज्ञांचा सल्ला घ्या."
        )
        generate_button = "शेतीविषयक सल्ला मिळवा 🌱"
        spinner_text = "तुमच्यासाठी कृषी सल्ला तयार होत आहे..."
        success_text = "शेतीविषयक सल्ला तयार झाला!"
        error_text = "सल्ला तयार करता आला नाही."
        results_button = "← निकालांकडे परत जा"
        home_button = "← मुख्य पृष्ठावर परत जा"

    elif language == "हिंदी":
        title = "🌿 कृषि सलाह"
        crop_label = "🌾 फसल"
        disease_label = "🔍 संभावित बीमारी"
        info_text = (
            "यह सलाह AI तस्वीर की जाँच और उपलब्ध "
            "कृषि जानकारी पर आधारित है।"
        )
        warning_text = (
            "तस्वीर से बीमारी की पुष्टि नहीं हुई है। "
            "कोई कदम उठाने से पहले कृषि विशेषज्ञ से सलाह लें।"
        )
        generate_button = "कृषि सलाह प्राप्त करें 🌱"
        spinner_text = "आपके लिए कृषि सलाह तैयार की जा रही है..."
        success_text = "कृषि सलाह तैयार हो गई!"
        error_text = "सलाह तैयार नहीं हो सकी।"
        results_button = "← परिणामों पर वापस जाएँ"
        home_button = "← मुख्य पृष्ठ पर वापस जाएँ"

    else:
        title = "🌿 Agricultural Advisory"
        crop_label = "🌾 Crop"
        disease_label = "🔍 Possible condition"
        info_text = (
            "This advisory is based on the AI image assessment "
            "and the available agricultural knowledge base."
        )
        warning_text = (
            "The image prediction has low confidence. "
            "Please verify the condition with an agricultural expert "
            "before taking action."
        )
        generate_button = "Generate Agricultural Advisory 🌱"
        spinner_text = "Preparing your agricultural advisory..."
        success_text = "Agricultural advisory generated!"
        error_text = "Unable to generate advisory."
        results_button = "← Back to Results"
        home_button = "← Back to Home"

    st.divider()
    st.subheader(title)

    st.markdown(f"### {crop_label}: {display_crop}")
    st.markdown(f"### {disease_label}: {display_disease}")

    st.info(info_text)

    if not result["is_confident"]:
        st.warning(warning_text)

    if st.button(generate_button):

        with st.spinner(spinner_text):

            try:
                advice = generate_advice(
                    crop=result["crop"],
                    disease=result["disease"],
                    language=language
                )

                st.session_state.agricultural_advice = advice

            except Exception as error:
                st.error(f"{error_text} {error}")

    if st.session_state.get("agricultural_advice"):

        st.success(success_text)

        st.markdown(st.session_state.agricultural_advice)


        # =============== LLAMA AI ADVISORY ===============
        st.divider()
        st.subheader("🤖 Ask Agrisaarthi AI")

        if st.button("Generate AI-powered advice 🌱", key="llama_advisory"):
            with st.spinner("Llama is preparing your advice..."):
                try:
                    llama_advice = generate_llama_advisory(
                        disease=result["disease"],
                        language=language
                    )
                    st.session_state.llama_advice = llama_advice
                except Exception as error:
                    st.error(f"Llama error: {error}")

        if st.session_state.get("llama_advice"):
            st.markdown(st.session_state.llama_advice)

        # =============== END LLAMA AI ADVISORY ===============

    if st.button(results_button):
        st.session_state.page = "results"
        st.rerun()

    if st.button(home_button):
        st.session_state.page = "home"
        st.rerun()
# ==========================================
# SCREEN 6 - DIRECT AGRICULTURAL ADVISORY
# ==========================================

import json

if (
    st.session_state.language is not None
    and st.session_state.page == "direct_advisory"
):

    st.divider()
    st.subheader("🌿 Direct Agricultural Advisory")

    st.write(
        "Select your crop and its condition to receive "
        "agricultural guidance without uploading a photograph."
    )

    knowledge_path = PROJECT_ROOT / "advisory" / "knowledge_base"

    records = []

    for file_path in knowledge_path.glob("*.json"):
        with open(file_path, "r", encoding="utf-8") as file:
            records.append(json.load(file))

    crop_names = sorted(set(record["crop"] for record in records))

    selected_crop = st.selectbox(
        "🌾 Select your crop",
        crop_names,
        key="direct_crop"
    )

    crop_records = [
        record for record in records
        if record["crop"] == selected_crop
    ]

    disease_names = sorted(
        set(record.get("disease", "Healthy") for record in crop_records),
        key=lambda name: (name.lower() != "healthy", name.lower())
    )

    selected_disease = st.selectbox(
        "🔍 Select disease or condition",
        disease_names,
        key="direct_disease"
    )

    st.info(
        "Advice will be generated using the available "
        "Agricultural Knowledge Base."
    )

    if st.button("Get Agricultural Advice 🌱", key="direct_advice_button"):

        with st.spinner("Preparing agricultural advice..."):

            try:
                advice = generate_advice(
                    crop=selected_crop,
                    disease=selected_disease,
                    language=st.session_state.language
                )

                st.session_state.direct_agricultural_advice = advice

            except Exception as error:
                st.error(f"Unable to generate advice: {error}")

    if st.session_state.get("direct_agricultural_advice"):

        st.success("Agricultural advice generated!")

        st.markdown(
            st.session_state.direct_agricultural_advice
        )

    st.divider()

    if st.button("← Back to Home", key="direct_advisory_home"):
        st.session_state.page = "home"
        st.session_state.direct_agricultural_advice = None
        st.rerun()


