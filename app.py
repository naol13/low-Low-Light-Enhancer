import io
import base64
import time
from pathlib import Path

from flask import Flask, jsonify, request, send_from_directory
from PIL import Image, UnidentifiedImageError
import numpy as np
import tensorflow as tf

BASE_DIR = str(Path(__file__).resolve().parent)
MODEL_PATHS = {
    "original": str(Path(BASE_DIR) / "normalized_mirnet_original.h5"),
    "finetuned": str(Path(BASE_DIR) / "normalized_mirnet_finetuned.h5"),
}

app = Flask(__name__)
models = {}


def get_model(name):
    if name not in models:
        models[name] = tf.keras.models.load_model(MODEL_PATHS[name], compile=False)
    return models[name]


@app.route("/")
def index():
    return send_from_directory(BASE_DIR, "Low_Light_Enhancer.html")


@app.route("/enhance", methods=["POST"])
def enhance():
    if "image" not in request.files:
        return jsonify({"error": "No image uploaded"}), 400

    uploaded = request.files["image"]
    input_size_bytes = uploaded.stream.seek(0, io.SEEK_END)
    uploaded.stream.seek(0)
    try:
        source_image = Image.open(uploaded.stream)
        source_format = source_image.format or "Unknown"
        source_mode = source_image.mode
        source_width, source_height = source_image.size
        image = source_image.convert("RGB")
    except (UnidentifiedImageError, OSError):
        return jsonify({"error": "The uploaded file is not a readable image."}), 400

    try:
        max_side = int(request.form.get("max_side", "1024"))
    except ValueError:
        return jsonify({"error": "Invalid image size setting."}), 400
    max_side = max(128, min(max_side, 1600))

    scale = min(1.0, max_side / max(image.width, image.height))
    if scale < 1.0:
        image = image.resize(
            (max(1, round(image.width * scale)), max(1, round(image.height * scale))),
            Image.Resampling.LANCZOS,
        )

    image_array = np.asarray(image, dtype=np.float32) / 255.0
    height, width = image_array.shape[:2]
    padded_height = ((height + 7) // 8) * 8
    padded_width = ((width + 7) // 8) * 8
    image_array = np.pad(
        image_array,
        ((0, padded_height - height), (0, padded_width - width), (0, 0)),
        mode="reflect",
    )
    array = image_array[None, ...]
    results = {}
    output_details = {}

    for name in ("original", "finetuned"):
        started = time.perf_counter()
        try:
            prediction = get_model(name)(array, training=False).numpy()[0]
        except (tf.errors.OpError, ValueError) as error:
            app.logger.exception("MIRNet %s inference failed", name)
            return jsonify({"error": f"{name.title()} MIRNet inference failed: {error}"}), 500
        inference_ms = round((time.perf_counter() - started) * 1000, 1)
        prediction = prediction[:height, :width]
        prediction = np.clip(prediction * 255.0, 0, 255).round().astype(np.uint8)
        output = Image.fromarray(prediction)
        buffer = io.BytesIO()
        output.save(buffer, format="JPEG", quality=92)
        results[name] = "data:image/jpeg;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")
        output_details[name] = {
            "size_bytes": buffer.tell(),
            "inference_ms": inference_ms,
        }

    return jsonify({
        "original": results["original"],
        "finetuned": results["finetuned"],
        "width": image.width,
        "height": image.height,
        "before": {
            "filename": uploaded.filename or "Uploaded image",
            "format": source_format,
            "color_mode": source_mode,
            "width": source_width,
            "height": source_height,
            "size_bytes": input_size_bytes,
        },
        "after": {
            "format": "JPEG",
            "width": image.width,
            "height": image.height,
            "model_input_width": padded_width,
            "model_input_height": padded_height,
            "original": output_details["original"],
            "finetuned": output_details["finetuned"],
        },
    })


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=4173, debug=False)
