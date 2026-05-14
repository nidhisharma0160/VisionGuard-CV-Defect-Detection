FROM nvidia/cuda:11.8.0-cudnn8-runtime-ubuntu22.04

# Set non-interactive to avoid timezone prompts during apt-get
ENV DEBIAN_FRONTEND=noninteractive

# Install system dependencies
RUN apt-get update && apt-get install -y \
    python3-pip python3-dev \
    libgl1-mesa-glx \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

# Set working directory
WORKDIR /app

# Upgrade pip
RUN python3 -m pip install --upgrade pip

# Install TensorRT (depends on CUDA version, 11.8 is compatible with standard pip install)
RUN pip3 install tensorrt tensorrt-bindings tensorrt-libs

# Copy requirements and install
COPY requirements.txt .
RUN pip3 install -r requirements.txt

# Copy source code
COPY . .

# Expose Streamlit and FastAPI ports
EXPOSE 8501 8000
