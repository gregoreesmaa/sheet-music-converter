# Pinned oemer runner for the ours-vs-oemer comparison.
# oemer 0.1.8 (2022) cannot run on the host Python 3.12: its ONNX graph is
# rejected by every onnxruntime with cp312 wheels, and its .h5 weights do
# not load under Keras 3. This image freezes the era-correct stack.
FROM python:3.10-slim
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgomp1 libglib2.0-0 \
 && rm -rf /var/lib/apt/lists/*
RUN pip install --no-cache-dir \
    "numpy==1.24.4" \
    "onnxruntime==1.15.1" \
    "opencv-python-headless==4.8.1.78" \
    "pillow==10.2.0" \
    "scipy==1.11.4" \
    "scikit-learn==1.2.2" \
    "matplotlib==3.7.4" \
    "typing_extensions==4.7.1"
# oemer last and --no-deps: its onnxruntime-gpu requirement would
# otherwise drag in a modern onnxruntime that rejects its models.
RUN pip install --no-cache-dir --no-deps "oemer==0.1.8"
# NOTE: onnxruntime 1.12's .so demands an executable stack, which the
# container runtime refuses; 1.15 stays era-correct for oemer 0.1.8
# while loading under the default runtime. If this regresses, the
# fallback is a py3.10 venv on the host with onnxruntime 1.12.
WORKDIR /work
ENTRYPOINT ["oemer"]
