FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY planner ./planner
COPY config ./config
COPY data ./data
COPY eval ./eval

# The page index is committed, but rebuild it if the documents changed.
RUN python -m planner ingest
# Bake the small ONNX embedding model into the image so query embedding works offline.
RUN python -c "from planner.embeddings import _model; _model()"

RUN useradd --create-home app && chown -R app /app
USER app
EXPOSE 8000
HEALTHCHECK --interval=15s --timeout=3s --start-period=10s CMD python -c "import urllib.request,sys; sys.exit(urllib.request.urlopen('http://127.0.0.1:8000/healthz').status != 200)"
CMD ["python", "-m", "planner", "serve", "--host", "0.0.0.0", "--port", "8000"]
