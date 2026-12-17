# ML service (Lab 4): TF-IDF champion loaded from the registry by alias, never baked in.
# The same image runs the drift CronJob (python -m tse_dzhynsa_bot.drift_job).
#   minikube image build -t dzhynsa-ml:$(git rev-parse --short HEAD) -f docker/ml.Dockerfile \
#       --build-opt=build-arg=GIT_SHA=$(git rev-parse --short HEAD) .
FROM python:3.12-slim
WORKDIR /app
COPY docker/ml.requirements.txt /tmp/requirements.txt
RUN pip install --no-cache-dir -r /tmp/requirements.txt
COPY configs/ad_marks.yaml configs/ad_marks.yaml
COPY src/ src/
ARG GIT_SHA=unknown
ENV PYTHONPATH=/app/src PYTHONUNBUFFERED=1 GIT_SHA=${GIT_SHA} MLFLOW_DISABLE_AGENT_HINT=1
LABEL org.opencontainers.image.revision=${GIT_SHA}
EXPOSE 8000
CMD ["uvicorn", "tse_dzhynsa_bot.ml_service:app", "--host", "0.0.0.0", "--port", "8000"]
