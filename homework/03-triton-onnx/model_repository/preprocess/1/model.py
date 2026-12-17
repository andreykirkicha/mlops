import numpy as np
import triton_python_backend_utils as pb_utils

from preprocessing import preprocess


class TritonPythonModel:
    def execute(self, requests: list) -> list:
        """Preprocess each request and return a corresponding response."""
        responses = []
        for request in requests:
            try:
                images = pb_utils.get_input_tensor_by_name(request, "IMAGE").as_numpy().copy()
                pixels = np.stack([preprocess(encoded) for encoded in images.reshape(-1)])
                response = pb_utils.InferenceResponse(output_tensors=[pb_utils.Tensor("PIXELS", pixels)])
            except Exception as error:
                response = pb_utils.InferenceResponse(error=pb_utils.TritonError(str(error)))
            responses.append(response)
        return responses
