FROM tensorflow/tensorflow:2.13.0-gpu

# Set working directory
WORKDIR /app

# Install system dependencies
RUN apt-get update && apt-get install -y \
    python3-pip \
    git \
    && rm -rf /var/lib/apt/lists/*

# Copy requirements
COPY requirements.txt .

# Install Python dependencies
RUN pip install --no-cache-dir -r requirements.txt

# Copy all code
COPY . .

# Create results directory
RUN mkdir -p results/metrics results/explanations results/figures results/models

# Set environment variables
ENV PYTHONUNBUFFERED=1

# Default command
CMD ["python", "run_all.py"]