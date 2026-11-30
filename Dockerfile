FROM python:3.11-slim

# Python and TensorFlow configuration
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    TF_CPP_MIN_LOG_LEVEL=2 \
    CUDA_VISIBLE_DEVICES=-1 \
    NLTK_DATA=/opt/nltk_data \
    HF_HOME=/opt/huggingface \
    PYTHONPATH=/workspace

# Working directory
WORKDIR /workspace

# Install system dependencies
RUN apt-get update && apt-get install -y \
    libgomp1 \
    git \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Install Python dependencies
COPY requirements.txt .

RUN pip install --upgrade pip && \
    pip install -r requirements.txt && \
    pip check

# Download required NLTK resources
RUN python -m nltk.downloader -d /opt/nltk_data \
    punkt \
    punkt_tab \
    stopwords \
    wordnet \
    omw-1.4

# Copy project files
COPY . .

# Create project directories
RUN mkdir -p \
    data/raw \
    data/processed \
    models/saved_models \
    models/tokenizer \
    results/metrics \
    results/figures \
    notebooks \
    app

# JupyterLab and Streamlit ports
EXPOSE 8888 8501

# Default command for standalone deployment
CMD ["streamlit", "run", "app/main.py", \
     "--server.address=0.0.0.0", \
     "--server.port=8501"]