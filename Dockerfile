FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    STREAMLIT_BROWSER_GATHER_USAGE_STATS=false

WORKDIR /app

COPY requirements.txt .
RUN pip install --upgrade pip && pip install -r requirements.txt

COPY backend/ ./backend/
COPY frontend/ ./frontend/
COPY data/ ./data/
COPY outputs/ ./outputs/
COPY docs/ ./docs/

EXPOSE 8000 8501

# Default command runs FastAPI backend; docker-compose overrides for Streamlit frontend.
CMD ["uvicorn", "backend.main:app", "--host", "0.0.0.0", "--port", "8000"]
