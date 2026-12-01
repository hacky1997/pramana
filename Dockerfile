# Use an official lightweight Python image
FROM python:3.11-slim

# Set environment variables for optimal Python behavior in Docker
ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1

# Set the working directory inside the container
WORKDIR /app

# Install system dependencies (required for some Python packages)
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# Copy the requirements file first to leverage Docker cache
COPY requirements.txt .

# Install Python dependencies
RUN pip install --no-cache-dir -r requirements.txt

# Pre-download NLTK tokenizers required for your chunking strategies
RUN python -c "import nltk; nltk.download('punkt', quiet=True); nltk.download('punkt_tab', quiet=True)"

# Copy the rest of the application code
COPY . .

# Bind to all interfaces in the container (default is 127.0.0.1 for local runs)
ENV HOST=0.0.0.0 PORT=8080 LOG_FILE=/app/logs/server.log

EXPOSE 8080

# Command to run the application
CMD ["python", "-m", "Interface.app"]