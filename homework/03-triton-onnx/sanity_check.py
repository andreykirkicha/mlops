import argparse
import json
import runpy
from pathlib import Path
from urllib.request import Request, urlopen

import numpy as np
import onnxruntime as ort

ROOT = Path(__file__).resolve().parent


def main() -> None:
    """Compare Triton's ensemble with local preprocessing and ONNX Runtime."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://localhost:8000")
    args = parser.parse_args()
    url = args.url.rstrip("/")
    with urlopen(f"{url}/v2/models/ensemble/ready", timeout=10) as response:
        assert response.status == 200

    encoded = json.loads((ROOT / "inputs.json").read_text())["data"][0]["IMAGE"][0]
    preprocess = runpy.run_path(str(ROOT / "model_repository/preprocess/1/preprocessing.py"))["preprocess"]
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    session = ort.InferenceSession(
        str(ROOT / "model_repository/encoder/1/model.onnx"),
        options,
        providers=["CPUExecutionProvider"],
    )
    for batch in (1,):
        payload = {
            "inputs": [
                {
                    "name": "IMAGE",
                    "shape": [batch, 1],
                    "datatype": "BYTES",
                    "data": [encoded] * batch,
                }
            ],
            "outputs": [{"name": "EMBEDDING"}],
        }
        request = Request(
            f"{url}/v2/models/ensemble/infer",
            data=json.dumps(payload).encode(),
            headers={"Content-Type": "application/json"},
        )
        for _ in range(10 if batch == 1 else 1):
            with urlopen(request, timeout=30) as response:
                (output,) = json.load(response)["outputs"]
        assert output["name"] == "EMBEDDING"
        assert output["datatype"] == "FP32"
        assert output["shape"] == [batch, 1024], output["shape"]
        actual = np.asarray(output["data"], dtype=np.float32).reshape(output["shape"])
        pixels = np.stack([preprocess(encoded)] * batch)
        (reference,) = session.run(["EMBEDDING"], {"PIXELS": pixels})
        assert np.isfinite(actual).all() and np.isfinite(reference).all()
        np.testing.assert_allclose(actual, reference, rtol=1e-3, atol=1e-4)
        print(f"B={batch}: shape={actual.shape}, max_abs_error={np.max(np.abs(actual - reference)):.8e}")


if __name__ == "__main__":
    main()
