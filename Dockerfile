# 1. Base Image
FROM python:3.12-slim

# 2. Environment variables
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    UV_SYSTEM_PYTHON=1

# 3. OpenCV aur RapidOCR ke liye zaroori system dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgomp1 ffmpeg libsm6 libxext6 \
    && rm -rf /var/lib/apt/lists/*

# 4. Install Astral uv
COPY --from=ghcr.io/astral-sh/uv:latest /uv /bin/

WORKDIR /app

# 5. Dependency installation (uv sync wala direct tarika)
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-cache

# 6. Project files copy karein
COPY . .

# 7. Streamlit default port expose karein
EXPOSE 8000

# 8. Run Streamlit instead of Uvicorn
CMD ["uv", "run", "streamlit", "run", "app.py", "--server.address=0.0.0.0", "--server.port=8000"]