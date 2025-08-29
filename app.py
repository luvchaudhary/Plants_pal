import io
import os
import numpy as np
from PIL import Image
import streamlit as st

# Try lightweight TFLite runtime first; fall back to TF.
Interpreter = None
try:
    from tflite_runtime.interpreter import Interpreter as _Interpreter  # type: ignore
    Interpreter = _Interpreter
except Exception:
    try:
        from tensorflow.lite.python.interpreter import Interpreter as _Interpreter  # type: ignore
        Interpreter = _Interpreter
    except Exception as e:
        Interpreter = None
        _IMPORT_ERROR = e
    else:
        _IMPORT_ERROR = None
else:
    _IMPORT_ERROR = None

APP_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_MODEL_PATH = os.path.join(APP_DIR, "model", "model_unquant.tflite")
DEFAULT_LABELS_PATH = os.path.join(APP_DIR, "model", "labels.txt")

# Specs sourced from user's "15 Anti-Pollutant Plants" document.
PLANT_INFO = {
    # Spider Plant
    "spider plant": {
        "Removes": "Formaldehyde, xylene, toluene",
        "Benefits": "Improves indoor air quality; produces oxygen while removing harmful chemicals; may reduce stress and boost concentration.",
        "Care Tips": "Bright, indirect light; well‑drained soil; water moderately and let soil dry slightly between waterings."
    },
    "chlorophytum comosum": {
        "Removes": "Formaldehyde, xylene, toluene",
        "Benefits": "Improves indoor air quality; produces oxygen while removing harmful chemicals; may reduce stress and boost concentration.",
        "Care Tips": "Bright, indirect light; well‑drained soil; water moderately and let soil dry slightly between waterings."
    },

    # Snake Plant (a.k.a. Dracaena trifasciata)
    "snake plant": {
        "Removes": "Formaldehyde, benzene, xylene, toluene, nitrogen oxides",
        "Benefits": "Excellent nighttime air filter; can help improve sleep quality; very low maintenance.",
        "Care Tips": "Tolerates low light and infrequent watering; avoid overwatering."
    },
    "sansevieria trifasciata": {
        "Removes": "Formaldehyde, benzene, xylene, toluene, nitrogen oxides",
        "Benefits": "Excellent nighttime air filter; can help improve sleep quality; very low maintenance.",
        "Care Tips": "Tolerates low light and infrequent watering; avoid overwatering."
    },
    "dracaena trifasciata": {
        "Removes": "Formaldehyde, benzene, xylene, toluene, nitrogen oxides",
        "Benefits": "Excellent nighttime air filter; can help improve sleep quality; very low maintenance.",
        "Care Tips": "Tolerates low light and infrequent watering; avoid overwatering."
    },

    # Peace Lily
    "peace lily": {
        "Removes": "Formaldehyde, benzene, trichloroethylene, xylene, ammonia",
        "Benefits": "Adds humidity; purifies indoor toxins; notable white blooms.",
        "Care Tips": "Shade to partial sunlight; keep soil moist but not soggy; avoid direct sun."
    },
    "spathiphyllum": {
        "Removes": "Formaldehyde, benzene, trichloroethylene, xylene, ammonia",
        "Benefits": "Adds humidity; purifies indoor toxins; notable white blooms.",
        "Care Tips": "Shade to partial sunlight; keep soil moist but not soggy; avoid direct sun."
    },

    # Aloe Vera
    "aloe vera": {
        "Removes": "Formaldehyde, benzene",
        "Benefits": "Known for soothing skin; improves air quality.",
        "Care Tips": "Bright sunlight; minimal watering; water deeply but infrequently."
    },
    "aloe barbadensis": {
        "Removes": "Formaldehyde, benzene",
        "Benefits": "Known for soothing skin; improves air quality.",
        "Care Tips": "Bright sunlight; minimal watering; water deeply but infrequently."
    },

    # Boston Fern
    "boston fern": {
        "Removes": "Formaldehyde, xylene",
        "Benefits": "Natural humidifier and air purifier; helps reduce airborne pollutants.",
        "Care Tips": "Cool, humid environment with indirect light; keep soil consistently moist."
    },
    "nephrolepis exaltata": {
        "Removes": "Formaldehyde, xylene",
        "Benefits": "Natural humidifier and air purifier; helps reduce airborne pollutants.",
        "Care Tips": "Cool, humid environment with indirect light; keep soil consistently moist."
    },

    # English Ivy
    "english ivy": {
        "Removes": "Formaldehyde, benzene, xylene, toluene",
        "Benefits": "May reduce airborne mold and fecal particles; helpful for allergy sufferers.",
        "Care Tips": "Great in hanging baskets; moderate sunlight; keep soil evenly moist."
    },
    "hedera helix": {
        "Removes": "Formaldehyde, benzene, xylene, toluene",
        "Benefits": "May reduce airborne mold and fecal particles; helpful for allergy sufferers.",
        "Care Tips": "Great in hanging baskets; moderate sunlight; keep soil evenly moist."
    },

    # Rubber Plant
    "rubber plant": {
        "Removes": "Formaldehyde",
        "Benefits": "Absorbs and breaks down airborne chemicals; large leaves trap dust.",
        "Care Tips": "Bright, filtered light; water when top inch of soil is dry."
    },
    "ficus elastica": {
        "Removes": "Formaldehyde",
        "Benefits": "Absorbs and breaks down airborne chemicals; large leaves trap dust.",
        "Care Tips": "Bright, filtered light; water when top inch of soil is dry."
    },

    # Golden Pothos / Devil's Ivy / Money Plant
    "golden pothos": {
        "Removes": "Formaldehyde, benzene, xylene, toluene",
        "Benefits": "Easy to propagate; trailing foliage; improves air quality.",
        "Care Tips": "Low‑light tolerant; water when soil feels dry."
    },
    "epipremnum aureum": {
        "Removes": "Formaldehyde, benzene, xylene, toluene",
        "Benefits": "Easy to propagate; trailing foliage; improves air quality.",
        "Care Tips": "Low‑light tolerant; water when soil feels dry."
    },
    "devil's ivy": {
        "Removes": "Formaldehyde, benzene, xylene, toluene",
        "Benefits": "Easy to propagate; trailing foliage; improves air quality.",
        "Care Tips": "Low‑light tolerant; water when soil feels dry."
    },
    "money plant": {
        "Removes": "Formaldehyde, benzene, xylene, toluene",
        "Benefits": "Easy to propagate; trailing foliage; improves air quality.",
        "Care Tips": "Low‑light tolerant; water when soil feels dry."
    },
    "pothos": {
        "Removes": "Formaldehyde, benzene, xylene, toluene",
        "Benefits": "Easy to propagate; trailing foliage; improves air quality.",
        "Care Tips": "Low‑light tolerant; water when soil feels dry."
    },

    # Bamboo Palm
    "bamboo palm": {
        "Removes": "Formaldehyde, benzene, trichloroethylene, xylene",
        "Benefits": "Humidifies air; attractive ornamental; strong air‑purifying capacity.",
        "Care Tips": "Indirect light; moist, well‑drained soil; avoid overwatering."
    },
    "chamaedorea seifrizii": {
        "Removes": "Formaldehyde, benzene, trichloroethylene, xylene",
        "Benefits": "Humidifies air; attractive ornamental; strong air‑purifying capacity.",
        "Care Tips": "Indirect light; moist, well‑drained soil; avoid overwatering."
    },

    # Dracaena (group)
    "dracaena": {
        "Removes": "Formaldehyde, benzene, trichloroethylene, xylene, toluene",
        "Benefits": "Effective at removing multiple toxins; adds vertical interest.",
        "Care Tips": "Bright, indirect sunlight; water when topsoil dries out."
    },
    "dracaena marginata": {
        "Removes": "Formaldehyde, benzene, trichloroethylene, xylene, toluene",
        "Benefits": "Effective at removing multiple toxins; adds vertical interest.",
        "Care Tips": "Bright, indirect sunlight; water when topsoil dries out."
    },
    "dracaena warneckei": {
        "Removes": "Formaldehyde, benzene, trichloroethylene, xylene, toluene",
        "Benefits": "Effective at removing multiple toxins; adds vertical interest.",
        "Care Tips": "Bright, indirect sunlight; water when topsoil dries out."
    },
    "corn cane": {
        "Removes": "Formaldehyde, benzene, trichloroethylene, xylene, toluene",
        "Benefits": "Effective at removing multiple toxins; adds vertical interest.",
        "Care Tips": "Bright, indirect sunlight; water when topsoil dries out."
    },

    # Areca Palm
    "areca palm": {
        "Removes": "Formaldehyde, xylene, toluene",
        "Benefits": "Natural humidifier; helps maintain indoor moisture levels.",
        "Care Tips": "Bright indoor light; keep soil lightly moist; mist leaves regularly."
    },
    "dypsis lutescens": {
        "Removes": "Formaldehyde, xylene, toluene",
        "Benefits": "Natural humidifier; helps maintain indoor moisture levels.",
        "Care Tips": "Bright indoor light; keep soil lightly moist; mist leaves regularly."
    },

    # Philodendron
    "philodendron": {
        "Removes": "Formaldehyde",
        "Benefits": "Hardy, air‑purifying plant that adds greenery with minimal care.",
        "Care Tips": "Low to bright indirect light; keep soil lightly moist."
    },
    "heartleaf philodendron": {
        "Removes": "Formaldehyde",
        "Benefits": "Hardy, air‑purifying plant that adds greenery with minimal care.",
        "Care Tips": "Low to bright indirect light; keep soil lightly moist."
    },

    # Weeping Fig
    "weeping fig": {
        "Removes": "Formaldehyde, xylene, toluene",
        "Benefits": "Improves indoor air quality; decorative tree with graceful canopy.",
        "Care Tips": "Bright, indirect light; keep soil moist but avoid overwatering."
    },
    "ficus benjamina": {
        "Removes": "Formaldehyde, xylene, toluene",
        "Benefits": "Improves indoor air quality; decorative tree with graceful canopy.",
        "Care Tips": "Bright, indirect light; keep soil moist but avoid overwatering."
    },

    # Chinese Evergreen
    "chinese evergreen": {
        "Removes": "Formaldehyde, benzene",
        "Benefits": "Great for low‑light areas; reduces air toxins; ornamental foliage.",
        "Care Tips": "Tolerates low light; water when soil dries; avoid cold drafts."
    },
    "aglaonema modestum": {
        "Removes": "Formaldehyde, benzene",
        "Benefits": "Great for low‑light areas; reduces air toxins; ornamental foliage.",
        "Care Tips": "Tolerates low light; water when soil dries; avoid cold drafts."
    },
}

def normalize_key(name: str) -> str:
    return "".join(ch.lower() for ch in name if ch.isalnum() or ch.isspace()).strip()

@st.cache_resource(show_spinner=False)
def load_labels(labels_path: str):
    with open(labels_path, "r", encoding="utf-8") as f:
        labels = [line.strip() for line in f if line.strip()]
    return labels

class TFLiteModel:
    def __init__(self, model_path: str):
        if Interpreter is None:
            raise RuntimeError(
                "No TFLite interpreter found. Install 'tflite-runtime' (preferred) or 'tensorflow'. "
                f"Original import error: {getattr(globals(), '_IMPORT_ERROR', None)!r}"
            )
        self.interpreter = Interpreter(model_path=model_path)
        self.interpreter.allocate_tensors()

        self.input_details = self.interpreter.get_input_details()
        self.output_details = self.interpreter.get_output_details()

        self.input_index = self.input_details[0]["index"]
        self.output_index = self.output_details[0]["index"]

        self.input_dtype = self.input_details[0]["dtype"]
        self.output_dtype = self.output_details[0]["dtype"]

        self.input_shape = self.input_details[0]["shape"]
        if len(self.input_shape) != 4:
            raise ValueError(f"Unexpected input shape: {self.input_shape} (expected [1,H,W,C])")
        self.height, self.width, self.channels = int(self.input_shape[1]), int(self.input_shape[2]), int(self.input_shape[3])

        self.in_q = self.input_details[0].get("quantization", (0.0, 0))
        self.out_q = self.output_details[0].get("quantization", (0.0, 0))

    def preprocess(self, pil_img: Image.Image) -> np.ndarray:
        img = pil_img.convert("RGB").resize((self.width, self.height))
        arr = np.asarray(img).reshape((1, self.height, self.width, 3))
        if self.input_dtype == np.uint8:
            return arr.astype(np.uint8)
        return (arr.astype(np.float32) / 255.0)

    def postprocess(self, raw_output: np.ndarray) -> np.ndarray:
        logits = np.squeeze(raw_output).astype(np.float32)
        if self.output_dtype == np.uint8:
            scale, zero = self.out_q if self.out_q else (1.0, 0)
            logits = scale * (logits - float(zero))
        # Softmax to probabilities
        e = np.exp(logits - np.max(logits))
        probs = e / np.sum(e)
        return probs

    def predict(self, pil_img: Image.Image) -> np.ndarray:
        inp = self.preprocess(pil_img)
        self.interpreter.set_tensor(self.input_index, inp)
        self.interpreter.invoke()
        out = self.interpreter.get_tensor(self.output_index)
        return self.postprocess(out)

def load_image_from_upload(upload):
    if upload is None:
        return None
    bytes_data = upload.read()
    return Image.open(io.BytesIO(bytes_data))

def main():
    st.set_page_config(page_title="Plant Recognition (TFLite)", page_icon="🌿", layout="centered")
    st.title("🌿 Plant Recognition — Top Match")

    with st.sidebar:
        st.header("Model")
        model_path = st.text_input("TFLite model path", value=DEFAULT_MODEL_PATH)
        labels_path = st.text_input("Labels path", value=DEFAULT_LABELS_PATH)

    # Initialize model + labels
    try:
        model = TFLiteModel(model_path)
        labels = load_labels(labels_path)
    except Exception as e:
        st.error(f"Failed to initialize model or labels: {e}")
        st.stop()

    st.caption(f"Input size: **{model.height}×{model.width}×{model.channels}**, dtype: **{model.input_dtype}**")

    mode = st.radio("Choose input method:", ["Upload an image", "Use camera"], horizontal=True)
    if mode == "Upload an image":
        up = st.file_uploader("Upload a JPG/PNG image", type=["jpg", "jpeg", "png"])
        image = load_image_from_upload(up) if up else None
    else:
        snap = st.camera_input("Take a picture")
        image = load_image_from_upload(snap) if snap else None

    if image is None:
        st.info("Waiting for an image…")
        st.stop()

    col1, col2 = st.columns([1, 1])
    with col1:
        st.image(image, caption="Input", use_column_width=True)

    with st.spinner("Identifying plant…"):
        probs = model.predict(image)

    # Top-1
    top_idx = int(np.argmax(probs))
    top_label = labels[top_idx] if top_idx < len(labels) else f"class_{top_idx}"
    top_prob = float(probs[top_idx])

    # Lookup specs
    key = normalize_key(top_label)
    info = PLANT_INFO.get(key)

    with col2:
        st.subheader("Top Prediction")
        st.markdown(f"### **{top_label}**")
        st.write(f"Confidence: **{top_prob*100:.2f}%**")

        if info is None:
            st.warning("No details found for this plant in the built‑in reference. You can add it to `PLANT_INFO` in `app.py`.")
        else:
            st.markdown("#### Specifications")
            st.markdown(f"**Removes:** {info['Removes']}")
            st.markdown(f"**Benefits:** {info['Benefits']}")
            st.markdown(f"**Care Tips:** {info['Care Tips']}")

    # Optional: reveal full probabilities (hidden behind expander)
    with st.expander("Show all class probabilities (optional)"):
        import pandas as pd
        table = pd.DataFrame({
            "label": [labels[i] if i < len(labels) else f"class_{i}" for i in range(len(probs))],
            "probability": probs
        }).sort_values("probability", ascending=False)
        st.dataframe(table, use_container_width=True)

    st.markdown("---")
    st.caption("Specs are sourced from your '15 Anti‑Pollutant Plants' document.")

if __name__ == "__main__":
    main()
