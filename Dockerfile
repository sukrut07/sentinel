# Sentinel — Production Docker Image for Defense Satellite Analysis
# Compatible with x86_64 Cloud (AWS/Azure) and Edge (NVIDIA Jetson)

FROM pytorch/pytorch:2.0.1-cuda11.8-cudnn8-runtime

LABEL maintainer="Sentinel Defense Intelligence"
LABEL description="Satellite Image Analysis for Military Asset Detection (YOLOv8 + Siamese U-Net + DeepSORT)"

ENV DEBIAN_FRONTEND=noninteractive
ENV PYTHONUNBUFFERED=1

# Install system utilities and OpenCV dependencies
RUN apt-get update && apt-get install -y \
    python3-pip \
    libgl1-mesa-glx \
    libglib2.0-0 \
    libgdal-dev \
    gdal-bin \
    wget \
    curl \
    git \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Install Python requirements
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy application files
COPY . .

EXPOSE 8000

# Launch FastAPI server
CMD ["python", "app.py"]
