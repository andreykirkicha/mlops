import base64
import io
import json
import runpy
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import timm
import torch
from check_export import check_export
from huggingface_hub import hf_hub_download
from PIL import Image
from safetensors.torch import load_file
from thop import profile
from thop.vision.basic_hooks import zero_ops
from timm.data import create_transform, resolve_model_data_config

ROOT = Path(__file__).resolve().parent
MODEL = "timm/mobilenetv3_small_100.lamb_in1k"
REVISION = "76b303ec28c466e9df37f4745dfb7aef20ab87ae"


def main() -> None:
    """Export the pretrained encoder and check its numerical accuracy."""
    torch.manual_seed(42)
    torch.set_num_threads(1)
    weights = hf_hub_download(MODEL, "model.safetensors", revision=REVISION)
    model = timm.create_model("mobilenetv3_small_100.lamb_in1k", pretrained=False)
    model.load_state_dict(load_file(weights))
    model.reset_classifier(0)
    model.eval()
    print(f"Model: {MODEL}@{REVISION}; embedding: {model.head_hidden_size}")

    preprocess = runpy.run_path(str(ROOT / "model_repository/preprocess/1/preprocessing.py"))["preprocess"]
    encoded = json.loads((ROOT / "inputs.json").read_text())["data"][0]["IMAGE"][0]
    transform = create_transform(**resolve_model_data_config(model), is_training=False)
    with Image.open(io.BytesIO(base64.b64decode(encoded))) as image:
        reference = transform(image.convert("RGB")).numpy()
    np.testing.assert_array_equal(preprocess(encoded), reference)
    print("Preprocessing matches timm exactly")

    path = ROOT / "model_repository/encoder/1/model.onnx"
    path.parent.mkdir(parents=True, exist_ok=True)
    with torch.inference_mode():
        torch.onnx.export(
            model,
            (torch.randn(2, 3, 224, 224),),
            str(path),
            input_names=["PIXELS"],
            output_names=["EMBEDDING"],
            dynamo=True,
            dynamic_shapes=({0: torch.export.Dim("batch", min=1)},),
            opset_version=18,
            external_data=False,
        )
    onnx.checker.check_model(str(path))
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    session = ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])
    for batch in (1, 4):
        pixels = torch.randn(batch, 3, 224, 224)
        with torch.inference_mode():
            reference = model(pixels).numpy()
        error = check_export(session, {"PIXELS": pixels.numpy()}, reference)
        print(f"B={batch}: shape={reference.shape}, max_abs_error={error:.8e}")

    # Count only MAC in convolution/linear layers; other operations are discussed in the report.
    ignored = {
        type(layer): zero_ops
        for layer in model.modules()
        if not list(layer.children()) and not isinstance(layer, (torch.nn.Conv2d, torch.nn.Linear))
    }
    macs, _ = profile(model, inputs=(torch.zeros(1, 3, 224, 224),), custom_ops=ignored, verbose=False)
    print(f"THOP: {macs:,.0f} MAC; {2 * macs:,.0f} FLOP")


if __name__ == "__main__":
    main()
