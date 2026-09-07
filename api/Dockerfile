# Beans API / worker image (Ch. 13 §13.2, §13.7). Slim base, locked
# dependencies, non-root user, health check. One image, two commands:
#   API:    (default CMD)
#   worker: docker run <image> python -m src.rag.ingest
# Pin the base image by DIGEST for a real release; a tag is not a pin.
FROM python:3.12-slim
WORKDIR /app
RUN useradd --create-home --uid 1000 beans
COPY api/requirements.lock /app/requirements.lock
RUN pip install --no-cache-dir -r /app/requirements.lock
COPY api /app
USER beans
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --retries=3 \
  CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8000/health').status==200 else 1)"
CMD ["python", "-m", "uvicorn", "src.main:app", "--host", "0.0.0.0", "--port", "8000"]
