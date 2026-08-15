import os
import json
import time
import html

import numpy as np
import torch
import streamlit as st
import onnxruntime as ort

from PIL import Image
from dotenv import load_dotenv
from transformers import CLIPProcessor, CLIPModel
from google import genai


# ============================================================
# ENVIRONMENT
# ============================================================

load_dotenv()


# ============================================================
# CONFIGURATION
# ============================================================

# Model paths are read from environment variables so the app
# can be pointed at different locations without editing source
# code. If not set, they default to your local model folder.
CNN_MODEL_PATH = os.getenv(
    "CNN_MODEL_PATH",
    r"D:\sathish_work\cnn_underground\models\underwater_cnn.onnx",
)

CLASS_PATH = os.getenv(
    "CLASS_PATH",
    r"D:\sathish_work\cnn_underground\models\classes.json",
)

# Hugging Face CLIP
CLIP_MODEL_NAME = "openai/clip-vit-base-patch16"

# Gemini
# Stable Gemini model
GEMINI_MODEL = "gemini-2.5-flash"

# Image size expected by CNN
IMAGE_SIZE = 224

# CNN confidence threshold
CNN_THRESHOLD = 55.0


# ============================================================
# GEMINI API KEY
# ============================================================

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")

if not GEMINI_API_KEY:
    GEMINI_API_KEY = os.getenv("GOOGLE_API_KEY")


# ============================================================
# BRAND
# ============================================================

BRAND_EYEBROW = "EDGE AI · COMPUTER VISION PIPELINE"

BRAND_NAME = "Underwater Vision AI"

BRAND_TAGLINE = (
    "Three-stage identification: a fast ONNX CNN, "
    "a Hugging Face CLIP fallback, and Gemini AI "
    "for intelligent underwater-object insights."
)


# ============================================================
# PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title=BRAND_NAME,
    page_icon="🌊",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ============================================================
# CSS
# ============================================================

st.markdown(
    """
    <style>

    @import url(
        'https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@500;600;700'
        '&family=Inter:wght@400;500;600'
        '&family=IBM+Plex+Mono:wght@400;500;600'
        '&display=swap'
    );

    :root{
        --abyss:#061421;
        --deep:#0E2334;
        --panel:#123047;
        --teal:#22D3C5;
        --amber:#FFB454;
        --coral:#FF6B5B;
        --foam:#EAF6F5;
        --mist:#7FA3AE;
        --line:rgba(127,163,174,0.22);
        --glow:rgba(34,211,197,0.30);
    }

    .stApp{
        background:
            radial-gradient(
                1200px 480px at 50% -10%,
                rgba(34,211,197,0.10),
                transparent 60%
            ),
            linear-gradient(
                180deg,
                var(--abyss) 0%,
                #0A1D2B 55%,
                #071722 100%
            );

        color:var(--foam);
        font-family:'Inter',sans-serif;
    }

    section[data-testid="stSidebar"]{
        background:
            linear-gradient(
                180deg,
                var(--panel) 0%,
                var(--deep) 100%
            );

        border-right:1px solid var(--line);
    }

    section[data-testid="stSidebar"] *{
        color:var(--foam) !important;
    }

    h1,h2,h3{
        font-family:'Space Grotesk',sans-serif !important;
        color:var(--foam);
    }

    .uw-eyebrow{
        font-family:'IBM Plex Mono',monospace;
        font-size:12px;
        letter-spacing:3px;
        color:var(--teal);
        text-align:center;
        margin-bottom:10px;
    }

    .uw-title{
        font-family:'Space Grotesk',sans-serif;
        font-size:46px;
        font-weight:700;
        text-align:center;
        margin:0 0 8px 0;
    }

    .uw-tagline{
        text-align:center;
        font-size:16px;
        color:var(--mist);
        max-width:680px;
        margin:0 auto 28px auto;
        line-height:1.6;
    }

    .uw-stat-strip{
        display:flex;
        justify-content:center;
        gap:14px;
        flex-wrap:wrap;
        margin-bottom:34px;
    }

    .uw-stat{
        background:var(--deep);
        border:1px solid var(--line);
        border-radius:12px;
        padding:14px 26px;
        text-align:center;
        min-width:150px;
    }

    .uw-stat-value{
        font-family:'IBM Plex Mono',monospace;
        font-size:22px;
        font-weight:600;
        color:var(--teal);
    }

    .uw-stat-label{
        font-size:11px;
        letter-spacing:1.5px;
        color:var(--mist);
        margin-top:4px;
        text-transform:uppercase;
    }

    .uw-rail{
        display:flex;
        align-items:center;
        justify-content:center;
        margin:8px 0 30px 0;
        flex-wrap:wrap;
    }

    .uw-rail-node{
        display:flex;
        flex-direction:column;
        align-items:center;
        gap:6px;
        padding:0 18px;
    }

    .uw-rail-dot{
        width:14px;
        height:14px;
        border-radius:50%;
        background:var(--line);
        border:2px solid var(--mist);
    }

    .uw-rail-dot.done{
        background:var(--teal);
        border-color:var(--teal);
        box-shadow:0 0 12px var(--glow);
    }

    .uw-rail-dot.fallback{
        background:var(--amber);
        border-color:var(--amber);
        box-shadow:0 0 12px rgba(255,180,84,0.35);
    }

    .uw-rail-dot.error{
        background:var(--coral);
        border-color:var(--coral);
    }

    .uw-rail-label{
        font-family:'IBM Plex Mono',monospace;
        font-size:11px;
        color:var(--mist);
        text-transform:uppercase;
        letter-spacing:1px;
        text-align:center;
    }

    .uw-rail-label.done{
        color:var(--foam);
    }

    .uw-rail-connector{
        width:60px;
        height:2px;
        background:var(--line);
        margin-bottom:22px;
    }

    .uw-rail-connector.done{
        background:
            linear-gradient(
                90deg,
                var(--teal),
                var(--line)
            );
    }

    .uw-card{
        background:var(--deep);
        border:1px solid var(--line);
        border-radius:16px;
        padding:26px;
    }

    .uw-result-name{
        font-family:'Space Grotesk',sans-serif;
        font-size:30px;
        font-weight:700;
        text-align:center;
        margin-top:6px;
    }

    .uw-badge{
        display:inline-block;
        font-family:'IBM Plex Mono',monospace;
        font-size:11px;
        letter-spacing:1px;
        padding:5px 12px;
        border-radius:20px;
        text-transform:uppercase;
    }

    .uw-badge.cnn{
        background:rgba(34,211,197,0.15);
        color:var(--teal);
        border:1px solid var(--teal);
    }

    .uw-badge.clip{
        background:rgba(255,180,84,0.15);
        color:var(--amber);
        border:1px solid var(--amber);
    }

    .uw-badge-row{
        text-align:center;
        margin-top:12px;
    }

    .uw-gauge-wrap{
        display:flex;
        justify-content:center;
        margin:8px 0 4px 0;
    }

    .uw-gauge{
        --pct:0;
        --gcolor:var(--teal);

        width:148px;
        height:148px;
        border-radius:50%;

        background:
            conic-gradient(
                var(--gcolor)
                calc(var(--pct) * 1%),
                rgba(255,255,255,0.06) 0
            );

        display:flex;
        align-items:center;
        justify-content:center;
        position:relative;

        box-shadow:0 0 26px var(--glow);
    }

    .uw-gauge::before{
        content:"";
        position:absolute;
        width:116px;
        height:116px;
        border-radius:50%;
        background:var(--deep);
    }

    .uw-gauge-inner{
        position:relative;
        z-index:1;
        text-align:center;
    }

    .uw-gauge-value{
        font-family:'IBM Plex Mono',monospace;
        font-size:26px;
        font-weight:600;
        color:var(--foam);
        display:block;
    }

    .uw-gauge-caption{
        font-size:10px;
        color:var(--mist);
        letter-spacing:1px;
        text-transform:uppercase;
    }

    .uw-explain{
        background:var(--panel);
        border-left:3px solid var(--teal);
        border-radius:10px;
        padding:18px 20px;
        line-height:1.65;
        color:var(--foam);
        font-size:15px;
    }

    .uw-signal-row{
        display:flex;
        align-items:center;
        gap:14px;
        padding:8px 0;
        border-bottom:1px solid var(--line);
    }

    .uw-signal-rank{
        font-family:'IBM Plex Mono',monospace;
        color:var(--mist);
        width:26px;
        font-size:13px;
    }

    .uw-signal-name{
        flex:1;
        font-weight:500;
    }

    .uw-signal-pct{
        font-family:'IBM Plex Mono',monospace;
        color:var(--teal);
        font-size:13px;
        width:56px;
        text-align:right;
    }

    .uw-signal-track{
        flex:3;
        height:6px;
        background:rgba(255,255,255,0.06);
        border-radius:4px;
        overflow:hidden;
    }

    .uw-signal-fill{
        height:100%;
        background:
            linear-gradient(
                90deg,
                var(--teal),
                rgba(34,211,197,0.4)
            );
        border-radius:4px;
    }

    .uw-metric{
        background:var(--deep);
        border:1px solid var(--line);
        border-radius:12px;
        padding:16px 18px;
        text-align:center;
    }

    .uw-metric-label{
        font-size:11px;
        letter-spacing:1px;
        color:var(--mist);
        text-transform:uppercase;
        margin-bottom:6px;
    }

    .uw-metric-value{
        font-family:'IBM Plex Mono',monospace;
        font-size:18px;
        font-weight:600;
        color:var(--foam);
    }

    .uw-tag-wrap{
        display:flex;
        flex-wrap:wrap;
        gap:6px;
        margin-top:8px;
    }

    .uw-tag{
        font-family:'IBM Plex Mono',monospace;
        font-size:11px;
        background:var(--deep);
        border:1px solid var(--line);
        color:var(--foam) !important;
        padding:4px 9px;
        border-radius:8px;
    }

    .stButton > button{
        background:var(--teal) !important;
        color:var(--abyss) !important;
        border:none !important;
        font-weight:600 !important;
        border-radius:10px !important;
    }

    div[data-testid="stFileUploader"]{
        background:var(--deep);
        border:1px dashed var(--line);
        border-radius:12px;
        padding:10px;
    }

    hr{
        border-color:var(--line) !important;
    }

    .uw-footer{
        text-align:center;
        color:var(--mist);
        font-size:12px;
        margin-top:50px;
        padding-top:18px;
        border-top:1px solid var(--line);
        font-family:'IBM Plex Mono',monospace;
    }

    </style>
    """,
    unsafe_allow_html=True,
)


# ============================================================
# HELPER FUNCTIONS
# ============================================================

def render_hero(num_classes):

    st.markdown(
        f'<div class="uw-eyebrow">{html.escape(BRAND_EYEBROW)}</div>',
        unsafe_allow_html=True,
    )

    st.markdown(
        f'<div class="uw-title">🌊 {html.escape(BRAND_NAME)}</div>',
        unsafe_allow_html=True,
    )

    st.markdown(
        f'<div class="uw-tagline">{html.escape(BRAND_TAGLINE)}</div>',
        unsafe_allow_html=True,
    )

    st.markdown(
        f'<div class="uw-stat-strip">'
        f'<div class="uw-stat"><div class="uw-stat-value">{num_classes}</div>'
        f'<div class="uw-stat-label">Classes Tracked</div></div>'
        f'<div class="uw-stat"><div class="uw-stat-value">{CNN_THRESHOLD:.0f}%</div>'
        f'<div class="uw-stat-label">CNN Confidence Gate</div></div>'
        f'<div class="uw-stat"><div class="uw-stat-value">3</div>'
        f'<div class="uw-stat-label">Pipeline Stages</div></div>'
        f'<div class="uw-stat"><div class="uw-stat-value">224²</div>'
        f'<div class="uw-stat-label">CNN Input</div></div>'
        f'</div>',
        unsafe_allow_html=True,
    )


def render_pipeline_rail(
    cnn_state="idle",
    clip_state="idle",
    gemini_state="idle",
):

    def dot(state):
        return f'<div class="uw-rail-dot {state}"></div>'

    def label(text, state):
        active = state != "idle"
        cls = "done" if active else ""
        return f'<div class="uw-rail-label {cls}">{html.escape(text)}</div>'

    def connector(active):
        cls = "done" if active else ""
        return f'<div class="uw-rail-connector {cls}"></div>'

    rail_html = (
        f'<div class="uw-rail">'
        f'<div class="uw-rail-node">{dot(cnn_state)}{label("CNN Classifier", cnn_state)}</div>'
        f'{connector(cnn_state == "done" or clip_state != "idle")}'
        f'<div class="uw-rail-node">{dot(clip_state)}{label("CLIP Fallback", clip_state)}</div>'
        f'{connector(gemini_state != "idle")}'
        f'<div class="uw-rail-node">{dot(gemini_state)}{label("Gemini Insight", gemini_state)}</div>'
        f'</div>'
    )

    st.markdown(rail_html, unsafe_allow_html=True)


def render_gauge(
    pct,
    caption,
    color_var="var(--teal)",
):

    pct = float(pct)
    pct = max(0.0, min(100.0, pct))

    gauge_html = (
        f'<div class="uw-gauge-wrap">'
        f'<div class="uw-gauge" style="--pct:{pct};--gcolor:{color_var};">'
        f'<div class="uw-gauge-inner">'
        f'<span class="uw-gauge-value">{pct:.1f}%</span>'
        f'<span class="uw-gauge-caption">{html.escape(caption)}</span>'
        f'</div></div></div>'
    )

    st.markdown(gauge_html, unsafe_allow_html=True)


def render_signal_bar(
    rank,
    name,
    pct,
):

    pct = float(pct)
    pct = max(0.0, min(100.0, pct))

    safe_name = html.escape(str(name))

    row_html = (
        f'<div class="uw-signal-row">'
        f'<div class="uw-signal-rank">#{rank}</div>'
        f'<div class="uw-signal-name">{safe_name}</div>'
        f'<div class="uw-signal-track">'
        f'<div class="uw-signal-fill" style="width:{pct}%;"></div>'
        f'</div>'
        f'<div class="uw-signal-pct">{pct:.1f}%</div>'
        f'</div>'
    )

    st.markdown(row_html, unsafe_allow_html=True)


def render_metric_card(label, value):

    card_html = (
        f'<div class="uw-metric">'
        f'<div class="uw-metric-label">{html.escape(str(label))}</div>'
        f'<div class="uw-metric-value">{html.escape(str(value))}</div>'
        f'</div>'
    )

    st.markdown(card_html, unsafe_allow_html=True)


# ============================================================
# VALIDATE FILES
# ============================================================

def validate_files():

    if not os.path.isfile(CNN_MODEL_PATH):

        st.error(
            f"CNN ONNX model not found:\n\n"
            f"`{CNN_MODEL_PATH}`\n\n"
            f"Set the `CNN_MODEL_PATH` environment variable "
            f"(e.g. in `.env`) to point at your `.onnx` file."
        )

        st.stop()

    if not os.path.isfile(CLASS_PATH):

        st.error(
            f"Class file not found:\n\n"
            f"`{CLASS_PATH}`\n\n"
            f"Set the `CLASS_PATH` environment variable "
            f"(e.g. in `.env`) to point at your `classes.json` file."
        )

        st.stop()


validate_files()


# ============================================================
# LOAD CLASSES
# ============================================================

try:

    with open(
        CLASS_PATH,
        "r",
        encoding="utf-8",
    ) as file:

        class_names = json.load(file)

except Exception as e:

    st.error(
        f"Unable to load classes.json:\n\n{e}"
    )

    st.stop()


if not isinstance(class_names, list) or not class_names:

    st.error(
        "classes.json must contain a non-empty JSON list."
    )

    st.stop()


class_names = [
    str(name).strip()
    for name in class_names
    if str(name).strip()
]


render_hero(len(class_names))


# ============================================================
# GEMINI CLIENT
# ============================================================

@st.cache_resource
def get_gemini_client():

    api_key = (
        os.getenv("GEMINI_API_KEY")
        or os.getenv("GOOGLE_API_KEY")
    )

    if not api_key:
        return None

    return genai.Client(
        api_key=api_key
    )


gemini_client = get_gemini_client()


# ============================================================
# CNN MODEL
# ============================================================

@st.cache_resource
def load_cnn_model():

    session = ort.InferenceSession(
        CNN_MODEL_PATH,
        providers=["CPUExecutionProvider"],
    )

    return session


# ============================================================
# CLIP MODEL
# ============================================================

@st.cache_resource
def load_clip_model():

    try:

        model = CLIPModel.from_pretrained(
            CLIP_MODEL_NAME
        )

        processor = CLIPProcessor.from_pretrained(
            CLIP_MODEL_NAME
        )

    except Exception as e:

        raise RuntimeError(
            f"Could not load CLIP model "
            f"'{CLIP_MODEL_NAME}' from Hugging Face. "
            f"This usually means the model needs to "
            f"download on first run and there's no "
            f"network access, or the model name is wrong. "
            f"Original error: {e}"
        ) from e

    model.eval()

    return model, processor


# ============================================================
# CLIP FEATURE NORMALIZATION
# ============================================================

def unwrap_clip_features(output):

    if isinstance(output, torch.Tensor):

        return output

    if (
        hasattr(output, "pooler_output")
        and output.pooler_output is not None
    ):

        return output.pooler_output

    if hasattr(output, "last_hidden_state"):

        return output.last_hidden_state[:, 0, :]

    return output[0]


# ============================================================
# CLIP TEXT EMBEDDINGS
# ============================================================

@st.cache_resource
def get_clip_text_features(class_names_tuple):

    clip_model, clip_processor = (
        load_clip_model()
    )

    prompts = [
        f"a photo of an underwater {name}"
        for name in class_names_tuple
    ]

    inputs = clip_processor(
        text=prompts,
        return_tensors="pt",
        padding=True,
    )

    with torch.no_grad():

        features = (
            clip_model.get_text_features(
                **inputs
            )
        )

        features = unwrap_clip_features(
            features
        )

        features = (
            features /
            features.norm(
                dim=-1,
                keepdim=True,
            )
        )

    return features


# ============================================================
# LOAD CNN
# ============================================================

with st.spinner("Loading CNN ONNX model..."):

    cnn_session = load_cnn_model()


cnn_input = cnn_session.get_inputs()[0]

cnn_output = cnn_session.get_outputs()[0]

cnn_input_name = cnn_input.name
cnn_output_name = cnn_output.name


# ============================================================
# CHECK CNN OUTPUT
# ============================================================

try:

    cnn_output_shape = cnn_output.shape

    if (
        len(cnn_output_shape) >= 2
        and isinstance(cnn_output_shape[-1], int)
        and cnn_output_shape[-1] != len(class_names)
    ):

        st.warning(
            f"CNN output classes ({cnn_output_shape[-1]}) "
            f"do not match classes.json ({len(class_names)}). "
            f"Please verify your model and classes.json."
        )

except Exception:
    pass


# ============================================================
# SIDEBAR
# ============================================================

st.sidebar.markdown("### ⚙️ System Status")

st.sidebar.markdown(
    '<div class="uw-tag-wrap">'
    '<span class="uw-tag">CNN · ONNX Runtime</span>'
    '<span class="uw-tag">Fallback · CLIP ViT-B/16</span>'
    '<span class="uw-tag">Insight · Gemini</span>'
    '</div>',
    unsafe_allow_html=True,
)

st.sidebar.write("")

st.sidebar.write(
    f"**Classes:** {len(class_names)}"
)

st.sidebar.write(
    f"**CNN Threshold:** {CNN_THRESHOLD:.0f}%"
)

st.sidebar.write(
    f"**CNN Input:** {IMAGE_SIZE} × {IMAGE_SIZE}"
)

st.sidebar.write(
    f"**Gemini:** `{GEMINI_MODEL}`"
)


# ============================================================
# GEMINI STATUS
# ============================================================

st.sidebar.markdown("---")

st.sidebar.subheader("✨ Gemini AI")

enable_gemini = st.sidebar.checkbox(
    "Explain prediction with Gemini",
    value=True,
)


if gemini_client is None:

    st.sidebar.warning(
        "Gemini API key not detected."
    )

    st.sidebar.caption(
        "Set GEMINI_API_KEY in .env or "
        "your Windows environment."
    )

else:

    st.sidebar.success(
        "Gemini API key detected ✓"
    )


# ============================================================
# GEMINI TEST
# ============================================================

if gemini_client is not None:

    if st.sidebar.button("🔌 Test Gemini API"):

        try:

            with st.sidebar:

                with st.spinner(
                    "Testing Gemini..."
                ):

                    response = (
                        gemini_client.models.generate_content(
                            model=GEMINI_MODEL,
                            contents="Reply with exactly: Gemini OK",
                        )
                    )

            result = (
                response.text.strip()
                if response.text
                else ""
            )

            if result:

                st.sidebar.success(
                    f"Gemini response: {result}"
                )

            else:

                st.sidebar.warning(
                    "Gemini returned an empty response."
                )

        except Exception as e:

            st.sidebar.error(
                f"Gemini test failed:\n{e}"
            )


# ============================================================
# SUPPORTED OBJECTS
# ============================================================

st.sidebar.markdown("---")

st.sidebar.subheader("Supported Objects")

st.sidebar.markdown(
    '<div class="uw-tag-wrap">'
    +
    "".join(
        f'<span class="uw-tag">'
        f'{html.escape(name)}'
        f'</span>'
        for name in class_names
    )
    +
    "</div>",
    unsafe_allow_html=True,
)


# ============================================================
# IMAGE PREPROCESSING
# ============================================================

def preprocess_cnn_image(image):

    image = (
        image
        .convert("RGB")
        .resize(
            (
                IMAGE_SIZE,
                IMAGE_SIZE,
            )
        )
    )

    image_array = (
        np.asarray(
            image,
            dtype=np.float32,
        )
        / 255.0
    )

    mean = np.array(
        [
            0.485,
            0.456,
            0.406,
        ],
        dtype=np.float32,
    )

    std = np.array(
        [
            0.229,
            0.224,
            0.225,
        ],
        dtype=np.float32,
    )

    image_array = (
        image_array - mean
    ) / std

    image_array = np.transpose(
        image_array,
        (2, 0, 1),
    )

    image_array = np.expand_dims(
        image_array,
        axis=0,
    )

    return image_array.astype(
        np.float32
    )


# ============================================================
# SOFTMAX
# ============================================================

def softmax(logits):

    logits = np.asarray(
        logits,
        dtype=np.float32,
    )

    logits = (
        logits -
        np.max(logits)
    )

    exp_logits = np.exp(logits)

    return (
        exp_logits /
        np.sum(exp_logits)
    )


# ============================================================
# CNN PREDICTION
# ============================================================

def predict_cnn(image):

    start = time.perf_counter()

    tensor = preprocess_cnn_image(
        image
    )

    outputs = cnn_session.run(
        [cnn_output_name],
        {
            cnn_input_name: tensor
        },
    )

    logits = np.asarray(
        outputs[0]
    )

    # Handle [1, classes]
    if logits.ndim == 2:

        logits = logits[0]

    elif logits.ndim != 1:

        logits = logits.reshape(-1)

    if len(logits) != len(class_names):

        raise ValueError(
            f"CNN returned {len(logits)} outputs, "
            f"but classes.json contains "
            f"{len(class_names)} classes."
        )

    probabilities = softmax(
        logits
    )

    indices = np.argsort(
        probabilities
    )[::-1]

    elapsed = (
        time.perf_counter() -
        start
    )

    return (
        probabilities,
        indices,
        elapsed,
    )


# ============================================================
# CLIP PREDICTION
# ============================================================

def predict_clip(image):

    start = time.perf_counter()

    clip_model, clip_processor = (
        load_clip_model()
    )

    text_features = (
        get_clip_text_features(
            tuple(class_names)
        )
    )

    image_inputs = clip_processor(
        images=image,
        return_tensors="pt",
    )

    with torch.no_grad():

        image_features = (
            clip_model.get_image_features(
                **image_inputs
            )
        )

        image_features = (
            unwrap_clip_features(
                image_features
            )
        )

        image_features = (
            image_features /
            image_features.norm(
                dim=-1,
                keepdim=True,
            )
        )

        logit_scale = (
            clip_model
            .logit_scale
            .exp()
        )

        logits = (
            logit_scale *
            image_features @
            text_features.t()
        )

        probabilities = (
            torch.softmax(
                logits,
                dim=1,
            )[0]
            .cpu()
            .numpy()
        )

    indices = np.argsort(
        probabilities
    )[::-1]

    elapsed = (
        time.perf_counter() -
        start
    )

    return (
        probabilities,
        indices,
        elapsed,
    )


# ============================================================
# GEMINI EXPLANATION
# ============================================================

def generate_gemini_explanation(
    class_name,
    confidence,
    model_used,
):

    client = get_gemini_client()

    if client is None:

        raise RuntimeError(
            "GEMINI_API_KEY is not configured."
        )

    prompt = f"""
You are a marine biology expert providing a short, factual description of a
predicted underwater object or species.

Predicted object/species:
{class_name}

Classifier used:
{model_used}

Write exactly 3 short sentences.

Sentence 1:
Briefly identify and define what the predicted object/species is.

Sentence 2:
Describe 1–2 easily recognizable physical or visual characteristics,
such as shape, color, body structure, texture, or distinctive features.

Sentence 3:
Give one interesting, reliable biological or ecological fact about it,
such as habitat, behavior, diet, reproduction, or ecological role.

Rules:
- Output exactly 3 sentences and nothing else.
- Use simple, clear English.
- Be factual and scientifically reasonable.
- Do not mention AI, machine learning, CNN, CLIP, Gemini, or the classifier.
- Do not mention confidence or prediction accuracy.
- Do not say "the image shows".
- Do not invent highly specific measurements, locations, dates, or behaviors.
- If the species is uncertain or the class name is broad, keep the explanation
  general rather than guessing specific details.
- Avoid unnecessary scientific jargon.
- Do not use bullet points, headings, numbering, or quotation marks.
"""

    response = (
        client.models.generate_content(
            model=GEMINI_MODEL,
            contents=prompt,
        )
    )

    if not response.text:

        raise RuntimeError(
            "Gemini returned an empty response."
        )

    return response.text.strip()


# ============================================================
# CACHED GEMINI EXPLANATION
# ============================================================

@st.cache_data(
    show_spinner=False,
    ttl=3600,
)
def cached_gemini_explanation(
    class_name,
    model_used,
):

    # Confidence isn't used inside the prompt, so it's deliberately
    # left out of the cache key — otherwise two predictions of the
    # same class at slightly different confidences (e.g. 87.23% vs
    # 87.24%) would never hit the cache.
    return generate_gemini_explanation(
        class_name,
        None,
        model_used,
    )


# ============================================================
# RENDER GEMINI
# ============================================================

def render_gemini_explanation(
    class_name,
    confidence,
    model_used,
):

    st.markdown(
        f"#### ✨ Gemini Insight: "
        f"{html.escape(class_name)}"
    )

    if gemini_client is None:

        st.warning(
            "Gemini API key is not configured."
        )

        return

    try:

        start = time.perf_counter()

        with st.spinner(
            "Gemini is generating the explanation..."
        ):

            explanation = (
                cached_gemini_explanation(
                    class_name,
                    model_used,
                )
            )

        elapsed = (
            time.perf_counter() -
            start
        )

        safe_explanation = html.escape(
            explanation
        ).replace(
            "\n",
            "<br>"
        )

        st.markdown(
            f'<div class="uw-explain">{safe_explanation}</div>',
            unsafe_allow_html=True,
        )

        st.caption(
            f"Gemini response time: {elapsed:.2f} seconds"
        )

    except Exception as e:

        st.warning(
            f"Gemini explanation unavailable:\n\n{e}"
        )


# ============================================================
# INPUT
# ============================================================

st.markdown(
    "### 📁 Upload an Underwater Image"
)

image = None

uploaded_file = st.file_uploader(
    "Upload an underwater image",
    type=[
        "jpg",
        "jpeg",
        "png",
        "webp",
    ],
    label_visibility="collapsed",
)

if uploaded_file is not None:

    try:

        image = (
            Image.open(
                uploaded_file
            )
            .convert("RGB")
        )

    except Exception as e:

        st.error(
            f"Unable to read image: {e}"
        )


# ============================================================
# PREDICTION
# ============================================================

if image is not None:

    st.markdown("---")

    col1, col2 = st.columns(
        [1, 1]
    )


    # ========================================================
    # INPUT IMAGE
    # ========================================================

    with col1:

        st.subheader(
            "Input Image"
        )

        st.image(
            image,
            use_container_width=True,
        )


    # ========================================================
    # CNN
    # ========================================================

    try:

        with st.spinner(
            "Running CNN inference..."
        ):

            (
                cnn_probabilities,
                cnn_indices,
                cnn_time,
            ) = predict_cnn(image)

    except Exception as e:

        render_pipeline_rail(
            cnn_state="error",
            clip_state="idle",
            gemini_state="idle",
        )

        st.error(
            f"CNN inference failed:\n\n{e}"
        )

        st.stop()


    cnn_best_index = (
        cnn_indices[0]
    )

    cnn_best_class = (
        class_names[
            cnn_best_index
        ]
    )

    cnn_confidence = (
        cnn_probabilities[
            cnn_best_index
        ] * 100
    )


    # ========================================================
    # MODEL DECISION
    # ========================================================

    clip_ran = False
    clip_time = 0.0

    if cnn_confidence >= CNN_THRESHOLD:

        final_probabilities = (
            cnn_probabilities
        )

        final_indices = (
            cnn_indices
        )

        final_class = (
            cnn_best_class
        )

        final_confidence = (
            cnn_confidence
        )

        model_used = "CNN"

        gauge_color = (
            "var(--teal)"
        )


    else:

        st.warning(
            f"CNN confidence is "
            f"{cnn_confidence:.2f}%, below "
            f"the {CNN_THRESHOLD:.0f}% threshold. "
            f"Using CLIP fallback."
        )

        try:

            with st.spinner(
                "Loading/running Hugging Face CLIP..."
            ):

                (
                    clip_probabilities,
                    clip_indices,
                    clip_time,
                ) = predict_clip(
                    image
                )

                clip_ran = True

        except Exception as e:

            render_pipeline_rail(
                cnn_state="done",
                clip_state="error",
                gemini_state="idle",
            )

            st.error(
                f"CLIP fallback failed:\n\n{e}"
            )

            st.stop()


        clip_best_index = (
            clip_indices[0]
        )

        clip_best_class = (
            class_names[
                clip_best_index
            ]
        )

        clip_confidence = (
            clip_probabilities[
                clip_best_index
            ] * 100
        )


        final_probabilities = (
            clip_probabilities
        )

        final_indices = (
            clip_indices
        )

        final_class = (
            clip_best_class
        )

        final_confidence = (
            clip_confidence
        )

        model_used = (
            "Hugging Face CLIP"
        )

        gauge_color = (
            "var(--amber)"
        )


    # ========================================================
    # PIPELINE STATUS
    # ========================================================

    render_pipeline_rail(
        cnn_state="done",
        clip_state=(
            "fallback"
            if clip_ran
            else "idle"
        ),
        gemini_state=(
            "done"
            if enable_gemini and gemini_client
            else "idle"
        ),
    )


    # ========================================================
    # FINAL RESULT
    # ========================================================

    with col2:

        st.subheader(
            "🎯 AI Prediction"
        )

        st.markdown(
            '<div class="uw-card">',
            unsafe_allow_html=True,
        )

        render_gauge(
            final_confidence,
            "Confidence",
            gauge_color,
        )

        badge_class = (
            "cnn"
            if model_used == "CNN"
            else "clip"
        )

        st.markdown(
            f'<div class="uw-result-name">{html.escape(final_class)}</div>'
            f'<div class="uw-badge-row">'
            f'<span class="uw-badge {badge_class}">{html.escape(model_used)}</span>'
            f'</div>',
            unsafe_allow_html=True,
        )

        st.markdown(
            "</div>",
            unsafe_allow_html=True,
        )


    # ========================================================
    # GEMINI
    # ========================================================

    st.markdown("---")

    if enable_gemini:

        render_gemini_explanation(
            final_class,
            final_confidence,
            model_used,
        )

    else:

        st.info(
            "Gemini explanation disabled."
        )


    # ========================================================
    # DECISION SUMMARY
    # ========================================================

    st.markdown("---")

    st.subheader(
        "🔀 Model Decision"
    )

    c1, c2, c3, c4 = st.columns(4)

    with c1:

        render_metric_card(
            "CNN Prediction",
            cnn_best_class,
        )

    with c2:

        render_metric_card(
            "CNN Confidence",
            f"{cnn_confidence:.2f}%",
        )

    with c3:

        render_metric_card(
            "Decision",
            (
                "CNN Accepted ✓"
                if cnn_confidence >= CNN_THRESHOLD
                else "CLIP Fallback"
            ),
        )

    with c4:

        total_time = (
            cnn_time +
            clip_time
        )

        render_metric_card(
            "Vision Time",
            f"{total_time:.2f}s",
        )


    # ========================================================
    # TOP 5
    # ========================================================

    st.markdown("---")

    st.subheader(
        "📊 Top 5 Predictions"
    )

    for rank, index in enumerate(
        final_indices[:5],
        start=1,
    ):

        render_signal_bar(
            rank,
            class_names[index],
            final_probabilities[index] * 100,
        )


    # ========================================================
    # ALL PROBABILITIES
    # ========================================================

    st.markdown("---")

    st.subheader(
        "📈 All Class Probabilities"
    )

    import pandas as pd

    probability_df = pd.DataFrame(
        {
            "Class": class_names,
            "Confidence (%)": np.round(
                final_probabilities * 100,
                2,
            ),
        }
    ).sort_values(
        "Confidence (%)",
        ascending=False,
    ).reset_index(drop=True)

    probability_df.insert(
        0,
        "Rank",
        range(1, len(probability_df) + 1),
    )

    st.dataframe(
        probability_df,
        use_container_width=True,
        hide_index=True,
    )

    st.download_button(
        "⬇️ Download full results (CSV)",
        data=probability_df.to_csv(index=False),
        file_name="underwater_vision_prediction.csv",
        mime="text/csv",
    )


# ============================================================
# EMPTY STATE
# ============================================================

else:

    render_pipeline_rail(
        cnn_state="idle",
        clip_state="idle",
        gemini_state="idle",
    )

    st.info(
        "Upload an image to start AI prediction."
    )

    c1, c2, c3 = st.columns(3)

    with c1:

        render_metric_card(
            "Stage 1",
            "ONNX CNN",
        )

    with c2:

        render_metric_card(
            "Stage 2",
            "CLIP Fallback",
        )

    with c3:

        render_metric_card(
            "Stage 3",
            "Gemini Insight",
        )


# ============================================================
# FOOTER
# ============================================================

st.markdown(
    f'<div class="uw-footer">'
    f'{html.escape(BRAND_NAME)} · CNN (ONNX Runtime) → CLIP (Hugging Face) → Gemini AI'
    f'</div>',
    unsafe_allow_html=True,
)