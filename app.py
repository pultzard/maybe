import base64
import io
import json
import time
from typing import Dict, List, Optional, Tuple

import requests
import streamlit as st
from PIL import Image

# =========================
# App Config
# =========================

st.set_page_config(
    page_title="AI Image Generation Studio",
    page_icon="🎨",
    layout="wide",
)

DEFAULT_BASE_URL = "https://api.apiyi.com/v1"

MODEL_CONFIG = {
    "nano": {
        "model_id": "nano-banana-2",
        "secret_key": "APIYI_KEY_NANO",
    },
    "gemini": {
        "model_id": "gemini-3.1-flash-image-preview",
        "secret_key": "APIYI_KEY_GEMINI",
    },
    "gpt-image-2": {
        "model_id": "gpt-image-2",
        "secret_key": "APIYI_KEY_GPT_IMAGE_2",
    },
}

COMPARISON_MODELS = ["nano", "gemini", "gpt-image-2"]

IMAGE_SIZES = [
    "1024x1024",
    "1024x1536",
    "1536x1024",
    "768x768",
    "512x512",
]

QUALITY_OPTIONS = ["auto", "standard", "hd", "high", "medium", "low"]
STYLE_OPTIONS = ["auto", "natural", "vivid"]
OUTPUT_FORMATS = ["png", "jpeg", "webp"]

# =========================
# Secrets Helpers
# =========================

def get_base_url() -> str:
    return st.secrets.get("APIYI_BASE_URL", DEFAULT_BASE_URL).rstrip("/")

def get_api_key(model_alias: str) -> str:
    secret_name = MODEL_CONFIG[model_alias]["secret_key"]
    key = st.secrets.get(secret_name)

    if not key:
        st.error(
            f"Missing Streamlit secret: `{secret_name}`. "
            "Please add it in your Streamlit Secrets."
        )
        st.stop()

    return key

def get_model_id(model_alias: str) -> str:
    return MODEL_CONFIG[model_alias]["model_id"]

# =========================
# Image Utilities
# =========================

def uploaded_file_to_bytes(uploaded_file) -> Optional[bytes]:
    if uploaded_file is None:
        return None
    return uploaded_file.getvalue()

def show_uploaded_image(uploaded_file, caption: str = "Uploaded image") -> None:
    if uploaded_file is None:
        return

    try:
        image = Image.open(uploaded_file)
        st.image(image, caption=caption, use_container_width=True)
        uploaded_file.seek(0)
    except Exception:
        st.warning("Could not preview uploaded image, but it may still be usable.")

def image_bytes_to_download_button(
    image_bytes: bytes,
    file_name: str,
    label: str = "Download image",
) -> None:
    st.download_button(
        label=label,
        data=image_bytes,
        file_name=file_name,
        mime="image/png",
    )

def decode_base64_image(b64_string: str) -> bytes:
    if "," in b64_string and b64_string.strip().startswith("data:"):
        b64_string = b64_string.split(",", 1)[1]
    return base64.b64decode(b64_string)

def fetch_image_from_url(url: str) -> bytes:
    response = requests.get(url, timeout=120)
    response.raise_for_status()
    return response.content

def extract_images_from_response(data: Dict) -> List[bytes]:
    """
    Handles common OpenAI-compatible image response formats:

    {
      "data": [
        {"b64_json": "..."},
        {"url": "..."}
      ]
    }

    Also tries a few fallback shapes for API compatibility.
    """
    images: List[bytes] = []

    if isinstance(data, dict):
        items = data.get("data", [])

        if isinstance(items, list):
            for item in items:
                if not isinstance(item, dict):
                    continue

                if item.get("b64_json"):
                    images.append(decode_base64_image(item["b64_json"]))

                elif item.get("url"):
                    images.append(fetch_image_from_url(item["url"]))

                elif item.get("image"):
                    images.append(decode_base64_image(item["image"]))

        # Fallback for non-standard response shapes
        if not images:
            for key in ["b64_json", "image", "output_image"]:
                if data.get(key):
                    images.append(decode_base64_image(data[key]))

            if data.get("url"):
                images.append(fetch_image_from_url(data["url"]))

    return images

def display_generated_images(images: List[bytes], prefix: str = "generated") -> None:
    if not images:
        st.warning("No images were returned by the API.")
        return

    cols = st.columns(min(len(images), 3))

    for idx, image_bytes in enumerate(images):
        with cols[idx % len(cols)]:
            st.image(image_bytes, caption=f"Image {idx + 1}", use_container_width=True)
            image_bytes_to_download_button(
                image_bytes=image_bytes,
                file_name=f"{prefix}_{idx + 1}.png",
                label=f"Download image {idx + 1}",
            )

# =========================
# Prompt / Parameter Helpers
# =========================

def combine_prompt(positive_prompt: str, negative_prompt: str) -> str:
    positive_prompt = positive_prompt.strip()
    negative_prompt = negative_prompt.strip()

    if negative_prompt:
        return (
            f"{positive_prompt}\n\n"
            f"Negative prompt / avoid: {negative_prompt}"
        )

    return positive_prompt

def render_prompt_inputs(key_prefix: str) -> Tuple[str, str]:
    col1, col2 = st.columns(2)

    with col1:
        positive_prompt = st.text_area(
            "Positive prompt",
            placeholder="Describe what you want to generate...",
            height=140,
            key=f"{key_prefix}_positive_prompt",
        )

    with col2:
        negative_prompt = st.text_area(
            "Negative prompt",
            placeholder="Describe what to avoid...",
            height=140,
            key=f"{key_prefix}_negative_prompt",
        )

    return positive_prompt, negative_prompt

def render_parameter_controls(
    key_prefix: str,
    allow_batch_count: bool = False,
) -> Dict:
    with st.expander("Generation parameters", expanded=True):
        col1, col2, col3 = st.columns(3)

        with col1:
            size = st.selectbox(
                "Size / resolution",
                IMAGE_SIZES,
                index=0,
                key=f"{key_prefix}_size",
            )

            quality = st.selectbox(
                "Quality",
                QUALITY_OPTIONS,
                index=0,
                key=f"{key_prefix}_quality",
            )

        with col2:
            style = st.selectbox(
                "Style",
                STYLE_OPTIONS,
                index=0,
                key=f"{key_prefix}_style",
            )

            output_format = st.selectbox(
                "Output format",
                OUTPUT_FORMATS,
                index=0,
                key=f"{key_prefix}_output_format",
            )

        with col3:
            number_of_images = st.slider(
                "Images per prompt",
                min_value=1,
                max_value=4,
                value=1,
                step=1,
                key=f"{key_prefix}_n",
            )

            seed = st.number_input(
                "Seed, optional",
                min_value=0,
                max_value=2_147_483_647,
                value=0,
                step=1,
                help="Set to 0 to omit seed.",
                key=f"{key_prefix}_seed",
            )

        batch_count = 1
        if allow_batch_count:
            batch_count = st.slider(
                "Batch repeats",
                min_value=1,
                max_value=20,
                value=3,
                step=1,
                key=f"{key_prefix}_batch_count",
            )

    params = {
        "size": size,
        "quality": quality,
        "style": style,
        "output_format": output_format,
        "n": number_of_images,
        "seed": None if seed == 0 else int(seed),
        "batch_count": batch_count,
    }

    return params

def render_image_uploaders(
    key_prefix: str,
    include_mask: bool = False,
) -> Tuple[Optional[object], Optional[object]]:
    st.write("Image upload is supported on desktop and mobile devices.")

    image_file = st.file_uploader(
        "Upload input image",
        type=["png", "jpg", "jpeg", "webp"],
        accept_multiple_files=False,
        key=f"{key_prefix}_image_upload",
    )

    mask_file = None
    if include_mask:
        mask_file = st.file_uploader(
            "Upload mask image, optional",
            type=["png", "jpg", "jpeg", "webp"],
            accept_multiple_files=False,
            help=(
                "For inpainting, transparent or masked areas are usually edited, "
                "depending on the model/API behavior."
            ),
            key=f"{key_prefix}_mask_upload",
        )

    preview_cols = st.columns(2)

    with preview_cols[0]:
        if image_file is not None:
            show_uploaded_image(image_file, "Input image")

    with preview_cols[1]:
        if mask_file is not None:
            show_uploaded_image(mask_file, "Mask image")

    return image_file, mask_file

# =========================
# API Calls
# =========================

def api_headers(model_alias: str) -> Dict[str, str]:
    return {
        "Authorization": f"Bearer {get_api_key(model_alias)}",
    }

def generate_text_to_image(
    model_alias: str,
    positive_prompt: str,
    negative_prompt: str,
    params: Dict,
) -> List[bytes]:
    prompt = combine_prompt(positive_prompt, negative_prompt)

    if not prompt.strip():
        st.warning("Please enter a positive prompt.")
        return []

    url = f"{get_base_url()}/images/generations"

    payload = {
        "model": get_model_id(model_alias),
        "prompt": prompt,
        "n": params.get("n", 1),
        "size": params.get("size", "1024x1024"),
        "response_format": "b64_json",
    }

    # Add optional parameters only when not auto/empty.
    if params.get("quality") and params["quality"] != "auto":
        payload["quality"] = params["quality"]

    if params.get("style") and params["style"] != "auto":
        payload["style"] = params["style"]

    if params.get("output_format"):
        payload["output_format"] = params["output_format"]

    if params.get("seed") is not None:
        payload["seed"] = params["seed"]

    response = requests.post(
        url,
        headers={
            **api_headers(model_alias),
            "Content-Type": "application/json",
        },
        data=json.dumps(payload),
        timeout=300,
    )

    if response.status_code >= 400:
        raise RuntimeError(
            f"API error {response.status_code}: {response.text}"
        )

    data = response.json()
    return extract_images_from_response(data)

def generate_image_to_image(
    model_alias: str,
    positive_prompt: str,
    negative_prompt: str,
    params: Dict,
    image_file,
    mask_file=None,
) -> List[bytes]:
    if image_file is None:
        st.warning("Please upload an input image.")
        return []

    prompt = combine_prompt(positive_prompt, negative_prompt)

    if not prompt.strip():
        st.warning("Please enter a positive prompt or editing instruction.")
        return []

    url = f"{get_base_url()}/images/edits"

    data = {
        "model": get_model_id(model_alias),
        "prompt": prompt,
        "n": str(params.get("n", 1)),
        "size": params.get("size", "1024x1024"),
        "response_format": "b64_json",
    }

    if params.get("quality") and params["quality"] != "auto":
        data["quality"] = params["quality"]

    if params.get("output_format"):
        data["output_format"] = params["output_format"]

    if params.get("seed") is not None:
        data["seed"] = str(params["seed"])

    image_bytes = uploaded_file_to_bytes(image_file)

    files = {
        "image": (
            image_file.name or "input.png",
            image_bytes,
            image_file.type or "image/png",
        )
    }

    if mask_file is not None:
        mask_bytes = uploaded_file_to_bytes(mask_file)
        files["mask"] = (
            mask_file.name or "mask.png",
            mask_bytes,
            mask_file.type or "image/png",
        )

    response = requests.post(
        url,
        headers=api_headers(model_alias),
        data=data,
        files=files,
        timeout=300,
    )

    if response.status_code >= 400:
        raise RuntimeError(
            f"API error {response.status_code}: {response.text}"
        )

    api_data = response.json()
    return extract_images_from_response(api_data)

# =========================
# Rendering: Standard Generation
# =========================

def render_standard_generation_tab(
    tab_name: str,
    mode: str,
    key_prefix: str,
    model_dropdown: bool = True,
    fixed_model: Optional[str] = None,
    include_mask: bool = False,
) -> None:
    st.subheader(f"{tab_name} — {mode}")

    if model_dropdown:
        top_col1, top_col2 = st.columns([4, 1])
        with top_col1:
            st.caption("Enter your prompts below.")
        with top_col2:
            model_alias = st.selectbox(
                "Model",
                ["nano", "gemini", "gpt-image-2"],
                index=0,
                key=f"{key_prefix}_model",
            )
    else:
        model_alias = fixed_model or "gpt-image-2"
        st.info(f"Model: `{get_model_id(model_alias)}`")

    positive_prompt, negative_prompt = render_prompt_inputs(key_prefix)

    image_file = None
    mask_file = None

    if mode == "Image-to-Image":
        image_file, mask_file = render_image_uploaders(
            key_prefix=key_prefix,
            include_mask=include_mask,
        )

    params = render_parameter_controls(key_prefix)

    if st.button("Generate", type="primary", key=f"{key_prefix}_generate_btn"):
        try:
            with st.spinner("Generating image..."):
                if mode == "Text-to-Image":
                    images = generate_text_to_image(
                        model_alias=model_alias,
                        positive_prompt=positive_prompt,
                        negative_prompt=negative_prompt,
                        params=params,
                    )
                else:
                    images = generate_image_to_image(
                        model_alias=model_alias,
                        positive_prompt=positive_prompt,
                        negative_prompt=negative_prompt,
                        params=params,
                        image_file=image_file,
                        mask_file=mask_file,
                    )

            display_generated_images(images, prefix=key_prefix)

        except Exception as exc:
            st.error(str(exc))

# =========================
# Rendering: Batch Generation
# =========================

def render_batch_generation_tab(
    mode: str,
    key_prefix: str,
) -> None:
    st.subheader(f"Batch Generation — {mode}")

    top_col1, top_col2 = st.columns([4, 1])

    with top_col1:
        st.caption("Enter one prompt per line for batch generation.")

    with top_col2:
        model_alias = st.selectbox(
            "Model",
            ["nano", "gemini", "gpt-image-2"],
            index=0,
            key=f"{key_prefix}_model",
        )

    positive_prompt, negative_prompt = render_prompt_inputs(key_prefix)

    batch_prompts = st.text_area(
        "Batch prompt list, optional",
        placeholder=(
            "One prompt per line.\n"
            "If empty, the positive prompt above will be repeated using Batch repeats."
        ),
        height=160,
        key=f"{key_prefix}_batch_prompts",
    )

    image_file = None
    if mode == "Image-to-Image":
        image_file, _ = render_image_uploaders(
            key_prefix=key_prefix,
            include_mask=False,
        )

    params = render_parameter_controls(
        key_prefix=key_prefix,
        allow_batch_count=True,
    )

    if st.button("Run batch", type="primary", key=f"{key_prefix}_batch_btn"):
        try:
            prompt_lines = [
                line.strip()
                for line in batch_prompts.splitlines()
                if line.strip()
            ]

            if not prompt_lines:
                if not positive_prompt.strip():
                    st.warning("Please enter a positive prompt or batch prompt list.")
                    return
                prompt_lines = [positive_prompt.strip()] * params["batch_count"]

            all_results = []

            progress = st.progress(0)
            total = len(prompt_lines)

            for idx, prompt in enumerate(prompt_lines):
                with st.spinner(f"Generating batch item {idx + 1} of {total}..."):
                    if mode == "Text-to-Image":
                        images = generate_text_to_image(
                            model_alias=model_alias,
                            positive_prompt=prompt,
                            negative_prompt=negative_prompt,
                            params=params,
                        )
                    else:
                        images = generate_image_to_image(
                            model_alias=model_alias,
                            positive_prompt=prompt,
                            negative_prompt=negative_prompt,
                            params=params,
                            image_file=image_file,
                        )

                    all_results.append((prompt, images))
                    progress.progress((idx + 1) / total)

                    # Small delay to be gentle with rate limits.
                    time.sleep(0.2)

            for idx, (prompt, images) in enumerate(all_results):
                st.markdown(f"### Batch item {idx + 1}")
                st.caption(prompt)
                display_generated_images(images, prefix=f"{key_prefix}_batch_{idx + 1}")

        except Exception as exc:
            st.error(str(exc))

# =========================
# Rendering: Three-Model Comparison
# =========================

def render_three_model_comparison_tab(
    mode: str,
    key_prefix: str,
) -> None:
    st.subheader(f"Three-Model Comparison Generation — {mode}")

    st.info(
        "This compares `nano-banana-2`, "
        "`gemini-3.1-flash-image-preview`, and `gpt-image-2` side by side."
    )

    positive_prompt, negative_prompt = render_prompt_inputs(key_prefix)

    image_file = None
    if mode == "Image-to-Image":
        image_file, _ = render_image_uploaders(
            key_prefix=key_prefix,
            include_mask=False,
        )

    params = render_parameter_controls(key_prefix)

    if st.button("Compare three models", type="primary", key=f"{key_prefix}_compare_btn"):
        try:
            cols = st.columns(3)

            for col, model_alias in zip(cols, COMPARISON_MODELS):
                with col:
                    st.markdown(f"### {model_alias}")
                    st.caption(get_model_id(model_alias))

                    try:
                        with st.spinner(f"Generating with {model_alias}..."):
                            if mode == "Text-to-Image":
                                images = generate_text_to_image(
                                    model_alias=model_alias,
                                    positive_prompt=positive_prompt,
                                    negative_prompt=negative_prompt,
                                    params={**params, "n": 1},
                                )
                            else:
                                images = generate_image_to_image(
                                    model_alias=model_alias,
                                    positive_prompt=positive_prompt,
                                    negative_prompt=negative_prompt,
                                    params={**params, "n": 1},
                                    image_file=image_file,
                                )

                        display_generated_images(
                            images,
                            prefix=f"{key_prefix}_{model_alias}",
                        )

                    except Exception as model_exc:
                        st.error(f"{model_alias} failed: {model_exc}")

        except Exception as exc:
            st.error(str(exc))

# =========================
# Rendering: Inpainting / Editing
# =========================

def render_inpainting_editing_tab(
    mode: str,
    key_prefix: str,
) -> None:
    st.subheader(f"AI Inpainting / Editing — {mode}")
    st.info("This tab uses `gpt-image-2`.")

    positive_prompt, negative_prompt = render_prompt_inputs(key_prefix)

    image_file = None
    mask_file = None

    if mode == "Image-to-Image":
        image_file, mask_file = render_image_uploaders(
            key_prefix=key_prefix,
            include_mask=True,
        )
    else:
        st.caption(
            "Text-to-Image mode will generate a new image using gpt-image-2. "
            "Use Image-to-Image for actual inpainting/editing with uploads."
        )

    params = render_parameter_controls(key_prefix)

    if st.button("Generate / edit", type="primary", key=f"{key_prefix}_edit_btn"):
        try:
            with st.spinner("Processing with gpt-image-2..."):
                if mode == "Text-to-Image":
                    images = generate_text_to_image(
                        model_alias="gpt-image-2",
                        positive_prompt=positive_prompt,
                        negative_prompt=negative_prompt,
                        params=params,
                    )
                else:
                    images = generate_image_to_image(
                        model_alias="gpt-image-2",
                        positive_prompt=positive_prompt,
                        negative_prompt=negative_prompt,
                        params=params,
                        image_file=image_file,
                        mask_file=mask_file,
                    )

            display_generated_images(images, prefix=key_prefix)

        except Exception as exc:
            st.error(str(exc))

# =========================
# Rendering: Conversational Generation
# =========================

def init_chat_state(key_prefix: str) -> None:
    state_key = f"{key_prefix}_messages"
    if state_key not in st.session_state:
        st.session_state[state_key] = []

def render_chat_history(key_prefix: str) -> None:
    state_key = f"{key_prefix}_messages"

    for message in st.session_state[state_key]:
        with st.chat_message(message["role"]):
            st.write(message["content"])

def render_conversational_generation_tab(
    mode: str,
    key_prefix: str,
) -> None:
    st.subheader(f"Conversational Generation — {mode}")
    st.info("This tab uses `gpt-image-2` for conversational image generation.")

    init_chat_state(key_prefix)
    render_chat_history(key_prefix)

    positive_prompt, negative_prompt = render_prompt_inputs(key_prefix)

    image_file = None
    if mode == "Image-to-Image":
        image_file, _ = render_image_uploaders(
            key_prefix=key_prefix,
            include_mask=False,
        )

    params = render_parameter_controls(key_prefix)

    chat_instruction = st.chat_input(
        "Send a conversational instruction, for example: make it more cinematic."
    )

    col1, col2 = st.columns([1, 1])

    with col1:
        generate_clicked = st.button(
            "Generate from conversation",
            type="primary",
            key=f"{key_prefix}_conversation_generate_btn",
        )

    with col2:
        clear_clicked = st.button(
            "Clear conversation",
            key=f"{key_prefix}_clear_conversation_btn",
        )

    if clear_clicked:
        st.session_state[f"{key_prefix}_messages"] = []
        st.rerun()

    if chat_instruction:
        st.session_state[f"{key_prefix}_messages"].append(
            {
                "role": "user",
                "content": chat_instruction,
            }
        )
        st.rerun()

    if generate_clicked:
        try:
            conversation_text = "\n".join(
                [
                    f"{msg['role']}: {msg['content']}"
                    for msg in st.session_state[f"{key_prefix}_messages"]
                ]
            )

            full_positive_prompt = positive_prompt.strip()

            if conversation_text:
                full_positive_prompt = (
                    f"{full_positive_prompt}\n\n"
                    f"Conversation context:\n{conversation_text}"
                ).strip()

            if not full_positive_prompt:
                st.warning("Please enter a prompt or send a chat instruction.")
                return

            with st.spinner("Generating with gpt-image-2..."):
                if mode == "Text-to-Image":
                    images = generate_text_to_image(
                        model_alias="gpt-image-2",
                        positive_prompt=full_positive_prompt,
                        negative_prompt=negative_prompt,
                        params=params,
                    )
                else:
                    images = generate_image_to_image(
                        model_alias="gpt-image-2",
                        positive_prompt=full_positive_prompt,
                        negative_prompt=negative_prompt,
                        params=params,
                        image_file=image_file,
                    )

            st.session_state[f"{key_prefix}_messages"].append(
                {
                    "role": "assistant",
                    "content": "Generated image based on the current conversation.",
                }
            )

            display_generated_images(images, prefix=key_prefix)

        except Exception as exc:
            st.error(str(exc))

# =========================
# Main UI
# =========================

st.title("🎨 AI Image Generation Studio")

st.markdown(
    """
This Streamlit app supports:

1. AI Image Generation  
2. Batch Generation  
3. Three-Model Comparison Generation  
4. AI Inpainting / Editing  
5. Conversational Generation  

Each section contains **Text-to-Image** and **Image-to-Image** sub-tabs.
"""
)

with st.sidebar:
    st.header("API Settings")
    st.write(f"Base URL: `{get_base_url()}`")
    st.caption(
        "API keys are read from Streamlit Secrets. "
        "Do not commit real API keys to GitHub."
    )

    st.markdown("### Expected secrets")
    st.code(
        """
APIYI_BASE_URL = "https://api.apiyi.com/v1"
APIYI_KEY_NANO = "your-nano-banana-2-key"
APIYI_KEY_GEMINI = "your-gemini-image-key"
APIYI_KEY_GPT_IMAGE_2 = "your-gpt-image-2-key"
        """.strip(),
        language="toml",
    )

main_tabs = st.tabs(
    [
        "AI Image Generation",
        "Batch Generation",
        "Three-Model Comparison Generation",
        "AI Inpainting / Editing",
        "Conversational Generation",
    ]
)

# 1. AI Image Generation
with main_tabs[0]:
    sub_tabs = st.tabs(["Text-to-Image", "Image-to-Image"])

    with sub_tabs[0]:
        render_standard_generation_tab(
            tab_name="AI Image Generation",
            mode="Text-to-Image",
            key_prefix="ai_gen_t2i",
            model_dropdown=True,
        )

    with sub_tabs[1]:
        render_standard_generation_tab(
            tab_name="AI Image Generation",
            mode="Image-to-Image",
            key_prefix="ai_gen_i2i",
            model_dropdown=True,
        )

# 2. Batch Generation
with main_tabs[1]:
    sub_tabs = st.tabs(["Text-to-Image", "Image-to-Image"])

    with sub_tabs[0]:
        render_batch_generation_tab(
            mode="Text-to-Image",
            key_prefix="batch_t2i",
        )

    with sub_tabs[1]:
        render_batch_generation_tab(
            mode="Image-to-Image",
            key_prefix="batch_i2i",
        )

# 3. Three-Model Comparison Generation
with main_tabs[2]:
    sub_tabs = st.tabs(["Text-to-Image", "Image-to-Image"])

    with sub_tabs[0]:
        render_three_model_comparison_tab(
            mode="Text-to-Image",
            key_prefix="comparison_t2i",
        )

    with sub_tabs[1]:
        render_three_model_comparison_tab(
            mode="Image-to-Image",
            key_prefix="comparison_i2i",
        )

# 4. AI Inpainting / Editing
with main_tabs[3]:
    sub_tabs = st.tabs(["Text-to-Image", "Image-to-Image"])

    with sub_tabs[0]:
        render_inpainting_editing_tab(
            mode="Text-to-Image",
            key_prefix="inpaint_t2i",
        )

    with sub_tabs[1]:
        render_inpainting_editing_tab(
            mode="Image-to-Image",
            key_prefix="inpaint_i2i",
        )

# 5. Conversational Generation
with main_tabs[4]:
    sub_tabs = st.tabs(["Text-to-Image", "Image-to-Image"])

    with sub_tabs[0]:
        render_conversational_generation_tab(
            mode="Text-to-Image",
            key_prefix="conversation_t2i",
        )

    with sub_tabs[1]:
        render_conversational_generation_tab(
            mode="Image-to-Image",
            key_prefix="conversation_i2i",
        )