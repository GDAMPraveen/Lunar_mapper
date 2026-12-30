FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    MPLBACKEND=Agg

WORKDIR /app

# Minimal runtime libs for opencv-python-headless
RUN apt-get update && apt-get install -y --no-install-recommends \
    libglib2.0-0 \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .
RUN mkdir -p static/outputs uploads

EXPOSE 10000

# Single worker + 2 threads keeps RAM within Render Free tier (512 MB)
CMD ["sh", "-c", "gunicorn src.app:app --bind 0.0.0.0:${PORT:-10000} --workers 1 --threads 2 --timeout 180"]
