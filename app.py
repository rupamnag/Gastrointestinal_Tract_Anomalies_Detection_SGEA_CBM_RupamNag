import base64
import os
import tempfile
from collections import deque
from pathlib import Path

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import cv2
import gdown
import numpy as np
import pandas as pd
import streamlit as st
import tensorflow as tf
from PIL import Image
from tensorflow.keras import layers
from tensorflow.keras.applications import EfficientNetB0
from tensorflow.keras.applications.efficientnet import preprocess_input

# ==============================================================================
# CONFIGURATION & AUTHOR METADATA
# ==============================================================================
st.set_page_config(
    page_title="SGEA-CBM | Explainable GI Anomaly Detection — Rupam Nag",
    layout="wide",
)

AUTHOR_NAME = "Rupam Nag"
INTERN_ID = "IDEAS-TIH/INTERN/2026/2389"
AFFILIATION = "M.Tech. in Computer Science & Engineering, Aliah University"
HOST_INSTITUTION = "IDEAS — Technology Innovation Hub (TIH) at ISI Kolkata"
PROGRAM_NAME = "10-Week Autumn Internship Programme on Data Science (Sep–Nov 2026)"
LINKEDIN_URL = "https://www.linkedin.com/in/rupamnag"
GITHUB_PROFILE_URL = "https://github.com/rupamnag"
GITHUB_REPO_URL = (
    "https://github.com/rupamnag/"
    "Gastrointestinal_Tract_Anomalies_Detection_SGEA_CBM_RupamNag"
)

PAPER_TITLE = (
    "SGEA-CBM: Sobel-Guided Edge Attention Concept Bottleneck Models for "
    "Intervenable and Dual-Explainable Gastrointestinal Endoscopy Classification"
)

PROJECT_DIR = Path(__file__).resolve().parent
DEFAULT_WEIGHTS = PROJECT_DIR / "models" / "sgea_cbm" / "sgea_cbm_joint_best.h5"
GDRIVE_WEIGHTS_ID = "17C7aLUq7mYxM5L1G2Bzc5sgwxm_Vj22O"
SAMPLE_IMAGE_DIR = PROJECT_DIR / "test_images"
SAMPLE_VIDEO_DIRS = [PROJECT_DIR / "sample_videos", PROJECT_DIR / "videos"]

IMG_SIZE = (224, 224)

CLASS_NAMES = [
    "dyed-lifted-polyps",
    "dyed-resection-margins",
    "esophagitis",
    "normal-cecum",
    "normal-pylorus",
    "normal-z-line",
    "polyps",
    "ulcerative-colitis",
]

ANOMALY_CLASSES = {
    "dyed-lifted-polyps",
    "dyed-resection-margins",
    "esophagitis",
    "polyps",
    "ulcerative-colitis",
}

CONCEPT_NAMES = [
    "blue_dye_presence",
    "mucosal_erythema_redness",
    "mucosal_edge_irregularity",
    "polypoid_elevation",
    "ulceration_or_bleeding",
    "z_line_junction_anatomy",
    "normal_mucosa_appearance",
]

NUM_CLASSES = len(CLASS_NAMES)
NUM_CONCEPTS = len(CONCEPT_NAMES)


# ==============================================================================
# SAMPLE MEDIA DISCOVERY
# ==============================================================================
def get_sample_images():
    if not SAMPLE_IMAGE_DIR.exists():
        return []
    exts = {".jpg", ".jpeg", ".png"}
    return sorted(
        [
            p
            for p in SAMPLE_IMAGE_DIR.iterdir()
            if p.is_file() and p.suffix.lower() in exts
        ]
    )


def get_sample_videos():
    exts = {".mp4", ".avi", ".mov", ".mkv"}
    found = []
    seen = set()
    for d in SAMPLE_VIDEO_DIRS:
        if d.exists():
            for p in sorted(d.iterdir()):
                if p.is_file() and p.suffix.lower() in exts and p.name not in seen:
                    found.append(p)
                    seen.add(p.name)
    return found


# ==============================================================================
# MODEL ARCHITECTURE & DUAL-XAI HELPERS (EXACT MATCH TO NOTEBOOK)
# ==============================================================================
def make_augmentation(name="cbm_aug"):
    return tf.keras.Sequential(
        [
            layers.RandomFlip("horizontal"),
            layers.RandomRotation(0.1),
            layers.RandomZoom(0.1),
            layers.RandomContrast(0.1),
        ],
        name=name,
    )


class SobelGuidedEdgeAttention(layers.Layer):
    def __init__(self, residual=True, edge_strength=5.0, threshold=0.5, **kwargs):
        super().__init__(**kwargs)
        self.residual = residual
        self.edge_strength = edge_strength
        self.threshold = threshold

    def call(self, inputs):
        feature_maps, input_image = inputs
        input_image = tf.cast(input_image, tf.float32)
        sobel = tf.image.sobel_edges(input_image)
        gx, gy = sobel[..., 0], sobel[..., 1]
        edge = tf.sqrt(tf.square(gx) + tf.square(gy) + 1e-8)
        edge = tf.reduce_mean(edge, axis=-1, keepdims=True)
        edge = tf.image.resize(edge, tf.shape(feature_maps)[1:3], method="bilinear")
        edge = edge / (tf.reduce_max(edge, axis=(1, 2, 3), keepdims=True) + 1e-8)
        attention = tf.nn.sigmoid(self.edge_strength * (edge - self.threshold))
        return (
            feature_maps * (1.0 + attention)
            if self.residual
            else feature_maps * attention
        )

    def get_config(self):
        config = super().get_config()
        config.update(
            {
                "residual": self.residual,
                "edge_strength": self.edge_strength,
                "threshold": self.threshold,
            }
        )
        return config


class CBMGradCAM(tf.keras.Model):
    def __init__(self, trained_cbm):
        super().__init__()
        self.aug = trained_cbm.get_layer("cbm_aug")
        self.bb = trained_cbm.get_layer("efficientnetb0")
        self.sgea = trained_cbm.get_layer("cbm_sgea")
        self.gap = trained_cbm.get_layer("cbm_gap")
        self.d1 = trained_cbm.get_layer("cbm_drop1")
        self.cdense = trained_cbm.get_layer("concept_dense")
        self.d2 = trained_cbm.get_layer("cbm_drop2")
        self.cout = trained_cbm.get_layer("concept_out")
        self.thid = trained_cbm.get_layer("task_hidden")
        self.tout = trained_cbm.get_layer("task_out")

    def call(self, x, training=False):
        xa = self.aug(x, training=False)
        fmap = self.bb(xa, training=False)
        amap = self.sgea([fmap, xa])
        z = self.d1(self.gap(amap), training=False)
        z = self.d2(self.cdense(z), training=False)
        c_probs = self.cout(z)
        y_probs = self.tout(self.thid(c_probs))
        return fmap, y_probs, c_probs


@st.cache_resource
def load_sgea_cbm(weights_path_str):
    weights_path = Path(weights_path_str)
    if not weights_path.exists():
        weights_path.parent.mkdir(parents=True, exist_ok=True)
        with st.spinner("Downloading SGEA-CBM weights (first run only)..."):
            gdown.download(id=GDRIVE_WEIGHTS_ID, output=str(weights_path), quiet=False)
    if not weights_path.exists():
        raise FileNotFoundError(f"Checkpoint not found at: {weights_path}")

    inputs = layers.Input(shape=(224, 224, 3), name="cbm_input")
    x = make_augmentation("cbm_aug")(inputs)

    cbm_backbone = EfficientNetB0(
        weights="imagenet", include_top=False, input_shape=(224, 224, 3)
    )
    # Match exact Stage 2 trainable state so TF HDF5 weight order aligns
    cbm_backbone.trainable = True
    for layer in cbm_backbone.layers[:-30]:
        layer.trainable = False
    for layer in cbm_backbone.layers:
        if isinstance(layer, tf.keras.layers.BatchNormalization):
            layer.trainable = False

    feats = cbm_backbone(x, training=False)
    feats = SobelGuidedEdgeAttention(residual=True, name="cbm_sgea")([feats, x])
    pooled = layers.GlobalAveragePooling2D(name="cbm_gap")(feats)
    pooled = layers.Dropout(0.4, name="cbm_drop1")(pooled)

    c_hid = layers.Dense(
        256,
        activation="relu",
        kernel_regularizer=tf.keras.regularizers.l2(1e-4),
        name="concept_dense",
    )(pooled)
    c_hid = layers.Dropout(0.3, name="cbm_drop2")(c_hid)
    concept_probs = layers.Dense(
        NUM_CONCEPTS, activation="sigmoid", name="concept_out"
    )(c_hid)

    task_hid = layers.Dense(32, activation="relu", name="task_hidden")(concept_probs)
    task_probs = layers.Dense(NUM_CLASSES, activation="softmax", name="task_out")(
        task_hid
    )

    cbm_model = tf.keras.Model(
        inputs=inputs,
        outputs={"task_out": task_probs, "concept_out": concept_probs},
        name="SGEA_CBM_EfficientNetB0",
    )
    cbm_model(tf.zeros((1, 224, 224, 3)), training=False)
    cbm_model.load_weights(str(weights_path))

    # Standalone task head f(c_hat) for live TTI
    c_in = layers.Input(shape=(NUM_CONCEPTS,), name="intervened_c")
    h = cbm_model.get_layer("task_hidden")(c_in)
    y_out = cbm_model.get_layer("task_out")(h)
    task_head_only = tf.keras.Model(c_in, y_out, name="CBM_Task_Head")

    grad_cbm = CBMGradCAM(cbm_model)
    return cbm_model, task_head_only, grad_cbm


def preprocess_rgb_frame(rgb_img):
    resized = cv2.resize(rgb_img, IMG_SIZE, interpolation=cv2.INTER_AREA)
    arr = np.expand_dims(resized.astype(np.float32), axis=0)
    return preprocess_input(arr)


def compute_lfem(hm, kernel_size=9):
    hm = hm.astype(np.float32) / (hm.max() + 1e-8)
    ent_map = np.zeros_like(hm)
    pad = kernel_size // 2
    padded = np.pad(hm, pad, mode="reflect")
    for i in range(hm.shape[0]):
        for j in range(hm.shape[1]):
            patch = padded[i : i + kernel_size, j : j + kernel_size]
            hist, _ = np.histogram(patch, bins=32, range=(0, 1), density=True)
            hist = (hist + 1e-8) / (hist.sum() + 32e-8)
            ent_map[i, j] = -np.sum(hist * np.log2(hist))
    ent_map /= ent_map.max() + 1e-8
    thr = np.clip(np.mean(ent_map) + 0.5 * np.std(ent_map), 0.6, 0.95)
    return ent_map, (ent_map > thr).astype(np.float32)


def superimpose_xai_and_label(
    rgb_img,
    heatmap,
    pred_label,
    conf_pct,
    concepts,
    use_lfem=True,
    cam_thresh=0.50,
    draw_box=True,
):
    """Superimposes activation-weighted Grad-CAM++ (+LFEM) and labels the localized region."""
    if use_lfem:
        _, lfem_mask = compute_lfem(heatmap)
        final_hm = heatmap * lfem_mask
        final_hm = (
            heatmap if final_hm.max() < 1e-6 else final_hm / (final_hm.max() + 1e-8)
        )
    else:
        final_hm = heatmap

    h_img, w_img = rgb_img.shape[:2]
    hm_resized = cv2.resize(final_hm, (w_img, h_img), interpolation=cv2.INTER_CUBIC)
    hm_resized = np.clip(hm_resized, 0.0, 1.0)

    # Activation-weighted blending keeps non-activated mucosa crisp
    hm_color = cv2.cvtColor(
        cv2.applyColorMap(np.uint8(255 * hm_resized), cv2.COLORMAP_JET),
        cv2.COLOR_BGR2RGB,
    )
    alpha = np.where(hm_resized > 0.20, hm_resized * 0.58, 0.0)[..., None]
    annotated = np.clip(
        rgb_img.astype(np.float32) * (1.0 - alpha)
        + hm_color.astype(np.float32) * alpha,
        0,
        255,
    ).astype(np.uint8)

    is_anomaly = pred_label in ANOMALY_CLASSES
    box_color = (239, 68, 68) if is_anomaly else (34, 197, 94)

    if draw_box and hm_resized.max() > 0.25:
        mask = (hm_resized >= cam_thresh).astype(np.uint8) * 255
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            mask = (hm_resized >= 0.35).astype(np.uint8) * 255
            contours, _ = cv2.findContours(
                mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
            )

        if contours:
            largest = max(contours, key=cv2.contourArea)
            x, y, bw, bh = cv2.boundingRect(largest)
            cv2.rectangle(annotated, (x, y), (x + bw, y + bh), box_color, 2)

            label_text = f"{pred_label} ({conf_pct:.1f}%)"
            font = cv2.FONT_HERSHEY_SIMPLEX
            font_scale = max(0.50, min(0.75, w_img / 850.0))
            thickness = 2
            (tw, th), _ = cv2.getTextSize(label_text, font, font_scale, thickness)

            ly = max(y - 8, th + 10)
            lx = min(x, max(0, w_img - tw - 12))
            cv2.rectangle(
                annotated,
                (lx, ly - th - 8),
                (lx + tw + 10, ly + 4),
                box_color,
                -1,
            )
            cv2.putText(
                annotated,
                label_text,
                (lx + 5, ly - 3),
                font,
                font_scale,
                (255, 255, 255),
                thickness,
                cv2.LINE_AA,
            )

    # Bottom HUD bar showing top 2 active clinical concepts
    top2 = np.argsort(concepts)[::-1][:2]
    concept_str = " | ".join(
        f"{CONCEPT_NAMES[i].replace('_', ' ')}: {concepts[i]:.2f}" for i in top2
    )
    bar_h = 30
    bar_overlay = annotated.copy()
    cv2.rectangle(bar_overlay, (0, h_img - bar_h), (w_img, h_img), (15, 23, 42), -1)
    cv2.addWeighted(bar_overlay, 0.72, annotated, 0.28, 0, annotated)
    cv2.putText(
        annotated,
        f"Top Concepts: {concept_str}",
        (10, h_img - 9),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.48,
        (241, 245, 249),
        1,
        cv2.LINE_AA,
    )
    return annotated


def explain_single_frame(
    rgb_img,
    grad_cbm,
    use_lfem=True,
    cam_thresh=0.50,
    draw_box=True,
    probs_override=None,
):
    input_tensor = tf.convert_to_tensor(preprocess_rgb_frame(rgb_img), dtype=tf.float32)

    with tf.GradientTape() as tape:
        conv_out, y_probs, c_probs = grad_cbm(input_tensor, training=False)
        raw_probs = y_probs.numpy()[0]
        effective_probs = probs_override if probs_override is not None else raw_probs
        cls_idx = int(np.argmax(effective_probs))
        target_score = y_probs[:, cls_idx]

    grads = tape.gradient(target_score, conv_out)[0]
    conv_out = conv_out[0]

    g2, g3 = tf.square(grads), tf.pow(grads, 3)
    denom = 2.0 * g2 + g3 * tf.reduce_sum(conv_out, axis=(0, 1))
    denom = tf.where(denom != 0, denom, tf.ones_like(denom))
    weights = tf.reduce_sum((g2 / denom) * tf.nn.relu(grads), axis=(0, 1))
    heatmap = tf.nn.relu(tf.reduce_sum(weights * conv_out, axis=-1))
    heatmap = (heatmap / (tf.reduce_max(heatmap) + 1e-8)).numpy()

    concepts = c_probs.numpy()[0]
    pred_label = CLASS_NAMES[cls_idx]
    conf_pct = float(effective_probs[cls_idx]) * 100.0

    overlay = superimpose_xai_and_label(
        rgb_img,
        heatmap,
        pred_label,
        conf_pct,
        concepts,
        use_lfem=use_lfem,
        cam_thresh=cam_thresh,
        draw_box=draw_box,
    )

    return {
        "pred_idx": cls_idx,
        "pred_label": pred_label,
        "probs": raw_probs,
        "effective_probs": effective_probs,
        "concepts": concepts,
        "heatmap": heatmap,
        "overlay": overlay,
    }


def predict_from_concepts(task_head_only, concept_vec):
    arr = np.asarray(concept_vec, dtype=np.float32).reshape(1, NUM_CONCEPTS)
    probs = task_head_only(arr, training=False).numpy()[0]
    pred_idx = int(np.argmax(probs))
    return pred_idx, CLASS_NAMES[pred_idx], probs


def resolve_video_input(uploaded_vid, selected_sample_path):
    """Returns (video_path_str, display_name, should_delete_temp)."""
    if uploaded_vid is not None:
        suffix = Path(uploaded_vid.name).suffix
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp_in:
            tmp_in.write(uploaded_vid.read())
            return tmp_in.name, Path(uploaded_vid.name).stem, True
    if selected_sample_path is not None and Path(selected_sample_path).exists():
        p = Path(selected_sample_path)
        return str(p), p.stem, False
    return None, None, False


# ==============================================================================
# STREAMLIT CLOUD MEDIA & DOWNLOAD HELPERS (INLINE BASE64)
# ==============================================================================
def show_image(container, rgb_img, caption=""):
    """Renders an RGB frame as an inline base64 JPEG to prevent /media/ 404s on Streamlit Cloud."""
    bgr = cv2.cvtColor(np.asarray(rgb_img, dtype=np.uint8), cv2.COLOR_RGB2BGR)
    ok, buf = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
    if not ok:
        container.error("Failed to encode image frame.")
        return
    b64 = base64.b64encode(buf.tobytes()).decode("ascii")
    cap_html = (
        f"<div style='text-align:center;font-size:0.85rem;color:#64748b;margin-top:4px;'>{caption}</div>"
        if caption
        else ""
    )
    container.markdown(
        f"<img src='data:image/jpeg;base64,{b64}' style='width:100%;border-radius:6px;'/>{cap_html}",
        unsafe_allow_html=True,
    )


def render_direct_download(container, data_bytes, filename, mime_type, label):
    """Direct browser download link (avoids Streamlit rerun and /media/ 404s)."""
    b64 = base64.b64encode(data_bytes).decode("ascii")
    container.markdown(
        f"<a href='data:{mime_type};base64,{b64}' download='{filename}' "
        f"style='display:inline-block;padding:0.55rem 1rem;background:#ff4b4b;color:#ffffff;"
        f"text-decoration:none;border-radius:0.5rem;font-weight:600;text-align:center;width:100%;'>"
        f"{label}</a>",
        unsafe_allow_html=True,
    )


# ==============================================================================
# STREAMLIT UI
# ==============================================================================
st.title("SGEA-CBM: Explainable Gastrointestinal Anomaly Detection")
st.caption(
    f"{HOST_INSTITUTION} | Developed by **{AUTHOR_NAME}** (`{INTERN_ID}`) | "
    "EfficientNetB0 + Sobel-Guided Edge Attention + 7-Concept Bottleneck + Live TTI + Dual-XAI"
)

sample_images = get_sample_images()
sample_videos = get_sample_videos()

with st.sidebar:
    st.header("Author & Project Info")
    st.markdown(
        f"""
        **Developer:** {AUTHOR_NAME}  
        **Intern ID:** `{INTERN_ID}`  
        **Affiliation:** {AFFILIATION}  
        **Host:** {HOST_INSTITUTION}  
        **Links:** [LinkedIn]({LINKEDIN_URL}) • [GitHub Repo]({GITHUB_REPO_URL}) • [GitHub Profile]({GITHUB_PROFILE_URL})
        """
    )
    st.divider()

    st.header("Model & XAI Controls")
    st.success(f"Checkpoint: `{DEFAULT_WEIGHTS.name}`")
    use_lfem_ui = st.checkbox("Enable LFEM Entropy Masking", value=True)
    draw_box_ui = st.checkbox("Draw XAI Localization Box & Label", value=True)
    cam_thresh_ui = st.slider("XAI Localization Threshold", 0.30, 0.80, 0.50, 0.05)
    st.divider()
    st.caption(
        f"Built-in Samples Found: **{len(sample_images)}** image(s) in `test_images/`, "
        f"**{len(sample_videos)}** video(s) in `sample_videos/`."
    )
    st.info(
        "Research prototype trained on Kvasir-v2 (8 classes, 89.39% held-out test accuracy at k=0; "
        "100% esophagitis recall under k=3 TTI). Bounding boxes show weakly supervised XAI focus regions. "
        "Not for clinical diagnosis."
    )

try:
    cbm_model, task_head_only, grad_cbm = load_sgea_cbm(str(DEFAULT_WEIGHTS))
except Exception as exc:
    st.error(f"Could not load SGEA-CBM weights: {exc}")
    st.stop()

tab_img, tab_batch_vid, tab_live_vid, tab_about = st.tabs(
    [
        "Image Diagnosis + Live TTI",
        "Fast Batch Video Analysis",
        "Live Video Detection + Superimposed XAI",
        "About Project & Benchmarks",
    ]
)

# ------------------------------------------------------------------------------
# TAB 1: IMAGE DIAGNOSIS + DUAL-XAI + LIVE TTI
# ------------------------------------------------------------------------------
with tab_img:
    col_up, col_sample = st.columns([1.6, 1.4])
    with col_up:
        uploaded_img = st.file_uploader(
            "Upload an endoscopic image (JPG / PNG)", type=["jpg", "jpeg", "png"]
        )
    with col_sample:
        selected_sample_img = None
        if sample_images:
            img_labels = [p.name for p in sample_images]
            chosen_img_name = st.selectbox(
                "Or pick a built-in sample photo (`test_images/`)",
                img_labels,
                index=0,
            )
            selected_sample_img = SAMPLE_IMAGE_DIR / chosen_img_name
        else:
            st.warning("No sample photos found in `test_images/`.")

    rgb_img = None
    active_img_source = ""
    if uploaded_img is not None:
        rgb_img = np.array(Image.open(uploaded_img).convert("RGB"))
        active_img_source = uploaded_img.name
    elif selected_sample_img is not None and selected_sample_img.exists():
        rgb_img = np.array(Image.open(selected_sample_img).convert("RGB"))
        active_img_source = selected_sample_img.name

    if rgb_img is None:
        st.warning("Upload an endoscopic image or add sample photos to `test_images/`.")
    else:
        res = explain_single_frame(
            rgb_img,
            grad_cbm,
            use_lfem=use_lfem_ui,
            cam_thresh=cam_thresh_ui,
            draw_box=draw_box_ui,
        )

        st.subheader(
            f"1. Autonomous SGEA-CBM Prediction (k = 0) — `{active_img_source}`"
        )
        m1, m2, m3 = st.columns(3)
        m1.metric("Predicted GI Class", res["pred_label"])
        m2.metric("Confidence", f"{res['probs'][res['pred_idx']] * 100:.2f}%")
        top_c = int(np.argmax(res["concepts"]))
        m3.metric(
            "Dominant Concept",
            CONCEPT_NAMES[top_c].replace("_", " ").title(),
            f"{res['concepts'][top_c]:.2f}",
        )

        c1, c2, c3 = st.columns(3)
        show_image(c1, rgb_img, "Original Endoscopy Frame")
        show_image(
            c2, res["overlay"], "Superimposed Grad-CAM++ (+LFEM) & Localized Label"
        )
        prob_df = pd.DataFrame(
            {"Class": CLASS_NAMES, "Probability (%)": np.round(res["probs"] * 100, 2)}
        ).sort_values("Probability (%)", ascending=False)
        c3.dataframe(prob_df, hide_index=True, use_container_width=True)

        st.divider()
        st.subheader("2. Live Test-Time Concept Intervention (TTI)")
        st.write(
            "Adjust any clinical concept score below to simulate clinician intervention "
            "and watch the strict bottleneck head f(c_hat) update the diagnosis in real time."
        )

        left_tti, right_tti = st.columns([1.3, 1])
        edited_concepts = []
        with left_tti:
            for i, cname in enumerate(CONCEPT_NAMES):
                val = st.slider(
                    cname.replace("_", " ").title(),
                    0.0,
                    1.0,
                    float(res["concepts"][i]),
                    0.05,
                    key=f"tti_{active_img_source}_{i}",
                )
                edited_concepts.append(val)

        new_idx, new_label, new_probs = predict_from_concepts(
            task_head_only, edited_concepts
        )

        with right_tti:
            st.metric(
                "Intervened Diagnosis",
                new_label,
                delta="Changed" if new_label != res["pred_label"] else "Unchanged",
            )
            st.metric("Updated Confidence", f"{new_probs[new_idx] * 100:.2f}%")
            tti_df = pd.DataFrame(
                {
                    "Class": CLASS_NAMES,
                    "Autonomous (%)": np.round(res["probs"] * 100, 2),
                    "After TTI (%)": np.round(new_probs * 100, 2),
                }
            ).sort_values("After TTI (%)", ascending=False)
            st.dataframe(tti_df, hide_index=True, use_container_width=True)

# ------------------------------------------------------------------------------
# TAB 2: FAST BATCH VIDEO ANALYSIS (TIMELINE + PEAK ANOMALY KEYFRAME)
# ------------------------------------------------------------------------------
with tab_batch_vid:
    st.write(
        "Fast batch inference for **HyperKvasir** or **Kvasir-Capsule** clips. "
        "Samples frames, plots the smoothed probability timeline, and highlights the peak anomaly keyframe with Dual-XAI."
    )
    b_up, b_samp = st.columns([1.6, 1.4])
    with b_up:
        uploaded_vid_batch = st.file_uploader(
            "Upload endoscopy video",
            type=["mp4", "avi", "mov", "mkv"],
            key="batch_vid_up",
        )
    with b_samp:
        selected_sample_batch = None
        if sample_videos:
            vid_map = {p.name: p for p in sample_videos}
            chosen_batch_name = st.selectbox(
                "Or pick a built-in sample video (`sample_videos/`)",
                list(vid_map.keys()),
                key="batch_vid_sample",
            )
            selected_sample_batch = vid_map[chosen_batch_name]
        else:
            st.info(
                "Add short `.mp4` clips into `sample_videos/` to enable one-click video demos."
            )

    bv1, bv2, bv3 = st.columns(3)
    b_sample_fps = bv1.slider("Sampling Rate (fps)", 1, 4, 2, key="b_fps")
    b_smooth_win = bv2.slider(
        "Temporal Smoothing Window", 1, 9, 5, step=2, key="b_smooth"
    )
    b_max_frames = bv3.slider("Max Sampled Frames", 15, 120, 60, step=15, key="b_max")

    if st.button("Run Fast Batch Video Analysis", type="primary", key="btn_batch"):
        vid_path, vid_stem, cleanup_tmp = resolve_video_input(
            uploaded_vid_batch, selected_sample_batch
        )
        if vid_path is None:
            st.warning("Upload a video or select a built-in sample video first.")
        else:
            cap = cv2.VideoCapture(vid_path)
            native_fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
            frame_step = max(1, int(round(native_fps / b_sample_fps)))

            sampled_rgb, timestamps = [], []
            frame_idx = 0
            while cap.isOpened() and len(sampled_rgb) < b_max_frames:
                ret, bgr = cap.read()
                if not ret:
                    break
                if frame_idx % frame_step == 0:
                    sampled_rgb.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
                    timestamps.append(round(frame_idx / native_fps, 2))
                frame_idx += 1
            cap.release()
            if cleanup_tmp:
                os.unlink(vid_path)

            if not sampled_rgb:
                st.error("Could not decode frames from the video.")
            else:
                batch = np.concatenate(
                    [preprocess_rgb_frame(f) for f in sampled_rgb], axis=0
                )
                preds = cbm_model.predict(batch, batch_size=16, verbose=0)
                probs = preds["task_out"]
                concepts = preds["concept_out"]

                if b_smooth_win > 1 and len(probs) >= b_smooth_win:
                    kernel = np.ones(b_smooth_win) / b_smooth_win
                    probs_smooth = np.apply_along_axis(
                        lambda m: np.convolve(m, kernel, mode="same"), axis=0, arr=probs
                    )
                else:
                    probs_smooth = probs

                pred_ids = np.argmax(probs_smooth, axis=1)
                pred_labels = [CLASS_NAMES[i] for i in pred_ids]
                pred_confs = np.max(probs_smooth, axis=1) * 100.0

                video_df = pd.DataFrame(
                    {
                        "Time (s)": timestamps,
                        "Predicted Class": pred_labels,
                        "Confidence (%)": np.round(pred_confs, 2),
                    }
                )
                for j, cname in enumerate(CONCEPT_NAMES):
                    video_df[cname] = np.round(concepts[:, j], 3)

                st.success(
                    f"Analyzed {len(sampled_rgb)} sampled frames (~{timestamps[-1]}s) from `{vid_stem}`."
                )

                s1, s2 = st.columns([1, 2])
                with s1:
                    counts = video_df["Predicted Class"].value_counts().reset_index()
                    counts.columns = ["Class", "Sampled Frames"]
                    st.dataframe(counts, hide_index=True, use_container_width=True)
                with s2:
                    timeline_df = pd.DataFrame(
                        probs_smooth * 100.0, columns=CLASS_NAMES, index=timestamps
                    )
                    st.line_chart(timeline_df)

                anom_indices = [
                    i for i, lbl in enumerate(pred_labels) if lbl in ANOMALY_CLASSES
                ]
                if anom_indices:
                    best_i = max(anom_indices, key=lambda i: pred_confs[i])
                    st.markdown(
                        f"**Peak Detected Anomaly Keyframe:** `{pred_labels[best_i]}` "
                        f"({pred_confs[best_i]:.2f}%) at `t = {timestamps[best_i]}s`"
                    )
                    exp = explain_single_frame(
                        sampled_rgb[best_i],
                        grad_cbm,
                        use_lfem=use_lfem_ui,
                        cam_thresh=cam_thresh_ui,
                        draw_box=draw_box_ui,
                        probs_override=probs_smooth[best_i],
                    )
                    k1, k2 = st.columns(2)
                    show_image(k1, sampled_rgb[best_i], "Keyframe")
                    show_image(
                        k2,
                        exp["overlay"],
                        "Superimposed Grad-CAM++ (+LFEM) & Localized Label",
                    )

                render_direct_download(
                    st,
                    video_df.to_csv(index=False).encode("utf-8"),
                    f"{vid_stem}_sgea_cbm_batch_log.csv",
                    "text/csv",
                    "Download Frame-by-Frame CSV",
                )

# ------------------------------------------------------------------------------
# TAB 3: LIVE VIDEO STREAMING + SUPERIMPOSED XAI + ANNOTATED EXPORT
# ------------------------------------------------------------------------------
with tab_live_vid:
    st.write(
        "Runs **live frame-by-frame detection** with **superimposed Grad-CAM++ (+LFEM)**, "
        "**localized region bounding boxes + prediction labels**, live clinical concept bars, and `.mp4` / `.csv` export."
    )
    l_up, l_samp = st.columns([1.6, 1.4])
    with l_up:
        uploaded_vid_live = st.file_uploader(
            "Upload endoscopy video",
            type=["mp4", "avi", "mov", "mkv"],
            key="live_vid_up",
        )
    with l_samp:
        selected_sample_live = None
        if sample_videos:
            vid_map = {p.name: p for p in sample_videos}
            chosen_live_name = st.selectbox(
                "Or pick a built-in sample video (`sample_videos/`)",
                list(vid_map.keys()),
                key="live_vid_sample",
            )
            selected_sample_live = vid_map[chosen_live_name]
        else:
            st.info(
                "Add short `.mp4` clips into `sample_videos/` to enable one-click live demos."
            )

    lv1, lv2, lv3, lv4 = st.columns(4)
    l_sample_fps = lv1.slider("Live Analysis Rate (fps)", 1, 5, 2, key="l_fps")
    l_smooth_win = lv2.slider(
        "Temporal Smoothing Window", 1, 9, 5, step=2, key="l_smooth"
    )
    l_max_frames = lv3.slider("Max Analyzed Frames", 20, 200, 80, step=20, key="l_max")
    save_mp4 = lv4.checkbox("Export Annotated MP4", value=True, key="l_mp4")

    if st.button("Start Live Detection & XAI Stream", type="primary", key="btn_live"):
        vid_path, vid_stem, cleanup_tmp = resolve_video_input(
            uploaded_vid_live, selected_sample_live
        )
        if vid_path is None:
            st.warning("Upload a video or select a built-in sample video first.")
        else:
            cap = cv2.VideoCapture(vid_path)
            native_fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
            total_raw_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or (
                l_max_frames * 10
            )
            frame_step = max(1, int(round(native_fps / l_sample_fps)))
            width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

            tmp_out_path = None
            writer = None
            if save_mp4 and width > 0 and height > 0:
                tmp_out = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4")
                tmp_out_path = tmp_out.name
                tmp_out.close()
                writer = cv2.VideoWriter(
                    tmp_out_path,
                    cv2.VideoWriter_fourcc(*"mp4v"),
                    float(l_sample_fps),
                    (width, height),
                )
                if not writer.isOpened():
                    writer = None

            progress_bar = st.progress(
                0.0, text=f"Starting live SGEA-CBM + Dual-XAI stream on `{vid_stem}`..."
            )
            live_metrics = st.empty()
            col_live_vid, col_live_xai = st.columns([1.45, 1.0])
            live_video_slot = col_live_vid.empty()
            live_concepts_slot = col_live_xai.empty()

            prob_buffer = deque(maxlen=l_smooth_win)
            rows = []
            timeline_probs = []
            timestamps = []

            frame_idx = 0
            analyzed_count = 0

            while cap.isOpened() and analyzed_count < l_max_frames:
                ret, bgr = cap.read()
                if not ret:
                    break

                if frame_idx % frame_step == 0:
                    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                    t_sec = round(frame_idx / native_fps, 2)

                    inp = preprocess_rgb_frame(rgb)
                    quick_out = cbm_model(inp, training=False)
                    raw_probs = quick_out["task_out"].numpy()[0]
                    prob_buffer.append(raw_probs)
                    avg_probs = np.mean(prob_buffer, axis=0)

                    exp = explain_single_frame(
                        rgb,
                        grad_cbm,
                        use_lfem=use_lfem_ui,
                        cam_thresh=cam_thresh_ui,
                        draw_box=draw_box_ui,
                        probs_override=avg_probs,
                    )

                    pred_label = exp["pred_label"]
                    conf_pct = float(avg_probs[exp["pred_idx"]]) * 100.0
                    concepts = exp["concepts"]
                    annotated_rgb = exp["overlay"]

                    show_image(
                        live_video_slot,
                        annotated_rgb,
                        f"Live XAI Stream | t = {t_sec:.2f}s | {pred_label} ({conf_pct:.1f}%)",
                    )

                    with live_metrics.container():
                        k1, k2, k3, k4 = st.columns(4)
                        k1.metric("Timestamp", f"{t_sec:.2f} s")
                        k2.metric("Live Prediction", pred_label)
                        k3.metric("Smoothed Confidence", f"{conf_pct:.1f}%")
                        status = (
                            "ANOMALY" if pred_label in ANOMALY_CLASSES else "NORMAL"
                        )
                        k4.metric("Clinical Flag", status)

                    concept_live_df = pd.DataFrame(
                        {
                            "Concept": [
                                c.replace("_", " ").title() for c in CONCEPT_NAMES
                            ],
                            "Score": np.round(concepts, 3),
                        }
                    ).set_index("Concept")
                    live_concepts_slot.bar_chart(concept_live_df, horizontal=True)

                    if writer is not None:
                        writer.write(cv2.cvtColor(annotated_rgb, cv2.COLOR_RGB2BGR))

                    row = {
                        "frame": frame_idx,
                        "time_sec": t_sec,
                        "predicted_class": pred_label,
                        "confidence_pct": round(conf_pct, 2),
                    }
                    for j, cname in enumerate(CONCEPT_NAMES):
                        row[cname] = round(float(concepts[j]), 4)
                    rows.append(row)
                    timeline_probs.append(avg_probs * 100.0)
                    timestamps.append(t_sec)

                    analyzed_count += 1
                    pct_done = min(
                        1.0,
                        max(
                            analyzed_count / l_max_frames,
                            frame_idx / max(1, total_raw_frames),
                        ),
                    )
                    progress_bar.progress(
                        pct_done,
                        text=f"Live analyzing frame {analyzed_count}/{l_max_frames} (t = {t_sec:.2f}s)...",
                    )

                frame_idx += 1

            cap.release()
            if writer is not None:
                writer.release()
            if cleanup_tmp:
                os.unlink(vid_path)

            if not rows:
                st.error("Could not decode frames from the video.")
            else:
                progress_bar.progress(1.0, text="Live analysis complete.")
                video_df = pd.DataFrame(rows)
                st.success(
                    f"Completed live XAI detection on {len(rows)} sampled frames."
                )

                st.subheader("Session Summary & Probability Timeline")
                s1, s2 = st.columns([1, 2])
                with s1:
                    counts = video_df["predicted_class"].value_counts().reset_index()
                    counts.columns = ["Predicted Class", "Sampled Frames"]
                    st.dataframe(counts, hide_index=True, use_container_width=True)
                with s2:
                    timeline_df = pd.DataFrame(
                        np.vstack(timeline_probs), columns=CLASS_NAMES, index=timestamps
                    )
                    st.line_chart(timeline_df)

                d1, d2 = st.columns(2)
                render_direct_download(
                    d1,
                    video_df.to_csv(index=False).encode("utf-8"),
                    f"{vid_stem}_sgea_cbm_live_log.csv",
                    "text/csv",
                    "Download Frame-by-Frame Predictions CSV",
                )
                if tmp_out_path and Path(tmp_out_path).exists():
                    with open(tmp_out_path, "rb") as vf:
                        mp4_bytes = vf.read()
                    os.unlink(tmp_out_path)
                    if mp4_bytes:
                        render_direct_download(
                            d2,
                            mp4_bytes,
                            f"{vid_stem}_sgea_cbm_xai.mp4",
                            "video/mp4",
                            "Download Superimposed XAI Video (.mp4)",
                        )
                    else:
                        d2.warning(
                            "Video file was empty; try a lower frame count or different clip."
                        )

# ------------------------------------------------------------------------------
# TAB 4: ABOUT PROJECT, AUTHOR PROFILE & HELD-OUT BENCHMARKS
# ------------------------------------------------------------------------------
with tab_about:
    st.subheader(PAPER_TITLE)
    st.markdown(
        "This application demonstrates the **SGEA-CBM** (Sobel-Guided Edge Attention Concept "
        "Bottleneck Model) developed during the **10-Week Autumn Internship Programme on Data Science** "
        "at **IDEAS — Technology Innovation Hub (TIH), Indian Statistical Institute (ISI), Kolkata**."
    )

    col_p1, col_p2 = st.columns(2)
    with col_p1:
        st.markdown("### Internship & Author Profile")
        profile_df = pd.DataFrame(
            {
                "Field": [
                    "Author / Intern",
                    "Intern ID",
                    "Academic Affiliation",
                    "Host Institution",
                    "Programme",
                    "Dataset",
                    "Model Parameters",
                ],
                "Details": [
                    AUTHOR_NAME,
                    INTERN_ID,
                    AFFILIATION,
                    HOST_INSTITUTION,
                    PROGRAM_NAME,
                    "Kvasir-v2 (8 classes, 8,000 frames: 5,600 train / 1,184 val / 1,216 test)",
                    "4,379,826 (+263 parameters over black-box Baseline SGEA)",
                ],
            }
        )
        st.dataframe(profile_df, hide_index=True, use_container_width=True)

    with col_p2:
        st.markdown("### Core Technical Contributions")
        st.markdown(
            """
            1. **Strict Concept Bottleneck with Zero Accuracy Penalty:** Couples `EfficientNetB0` + parameter-free `SGEA` with a strict 7-concept bottleneck ($\\hat{y} = f(g(x))$), outperforming the black-box baseline autonomously (`89.39%` vs. `88.82%` held-out test accuracy).
            2. **Border-Masked Weak Concept Supervision:** Extracts tissue-masked visual cues (`max(R, G, B) > 0.12`) blended with clinical priors across 7 GI concepts (`0.1026` Val MAE; `0.0416` Test MAE on `z_line_junction_anatomy`).
            3. **Clinician-Editable Test-Time Intervention (TTI):** Eliminates `esophagitis -> normal-z-line` held-out test errors (`46 -> 0`) at `k = 3`, reaching **`100.00%` esophagitis recall** and **`98.79%` normal-z-line recall** without retraining.
            4. **Dual-Level Explainability:** Unites ante-hoc clinical concept scores with post-hoc `Grad-CAM++` + adaptive Shannon-entropy `LFEM` overlays.
            """
        )

    st.markdown("### Held-Out Test Benchmarks (Kvasir-v2, N = 1,216)")
    bench_df = pd.DataFrame(
        {
            "Model Variant": [
                "SGEA-EfficientNetB0 (Baseline)",
                "SGEA-EfficientNetB0 (Class-Weighted)",
                "SGEA-CBM (Proposed, k = 0 Autonomous)",
                "SGEA-CBM (Proposed + TTI k = 3)",
            ],
            "Test Accuracy (%)": [88.82, 89.39, 89.39, 88.90],
            "Test Macro-F1 (%)": [88.86, 89.47, 89.50, 88.01],
            "Esophagitis Recall (%)": [70.70, 78.34, 71.34, 100.00],
            "Normal Z-Line Recall (%)": [83.03, 79.39, 80.61, 98.79],
            "Esoph -> Z-Line Errors": [46, 34, 42, 0],
        }
    )
    st.dataframe(bench_df, hide_index=True, use_container_width=True)

    st.markdown("### Links & Repositories")
    st.markdown(
        f"- **LinkedIn:** [{LINKEDIN_URL}]({LINKEDIN_URL})\n"
        f"- **SGEA-CBM Project Repository:** [{GITHUB_REPO_URL}]({GITHUB_REPO_URL})\n"
        f"- **GitHub Profile:** [{GITHUB_PROFILE_URL}]({GITHUB_PROFILE_URL})"
    )

# ==============================================================================
# FOOTER
# ==============================================================================
st.divider()
st.markdown(
    f"<div style='text-align: center; font-size: 0.9rem; color: #64748b;'>"
    f"<strong>{AUTHOR_NAME}</strong> ({INTERN_ID}) • {AFFILIATION} • {HOST_INSTITUTION}<br>"
    f"<a href='{LINKEDIN_URL}' target='_blank'>LinkedIn</a> • "
    f"<a href='{GITHUB_REPO_URL}' target='_blank'>GitHub Repository</a> • "
    f"<a href='{GITHUB_PROFILE_URL}' target='_blank'>GitHub Profile</a>"
    f"</div>",
    unsafe_allow_html=True,
)
