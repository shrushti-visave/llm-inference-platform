FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1
WORKDIR /app
COPY gateway/requirements.txt /app/gateway/requirements.txt
RUN python -m pip install --no-cache-dir -r /app/gateway/requirements.txt
COPY gateway /app/gateway
EXPOSE 8081
CMD ["python", "-m", "uvicorn", "gateway.app:app", "--host", "0.0.0.0", "--port", "8081", "--timeout-graceful-shutdown", "30"]
