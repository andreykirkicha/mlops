FROM nvcr.io/nvidia/tritonserver:25.08-py3
RUN pip install --no-cache-dir numpy==1.26.4 Pillow==11.3.0
CMD ["tritonserver", "--model-repository=/models", "--exit-on-error=true", "--backend-config=python,shm-default-byte-size=16777216"]
