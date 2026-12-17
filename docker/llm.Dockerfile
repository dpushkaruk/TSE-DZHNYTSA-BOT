# LLM service (Lab 4): a thin container. The LLM is the API named in configs/rag.yaml;
# configs/rag.yaml and prompts/ are mounted from ConfigMaps in the cluster (the copies
# baked in here are only the defaults). The e5 embedding model is downloaded at build
# time, so a pod starts without internet access to Hugging Face.
FROM python:3.12-slim
WORKDIR /app
COPY docker/llm.requirements.txt /tmp/requirements.txt
RUN pip install --no-cache-dir -r /tmp/requirements.txt
ENV HF_HOME=/opt/hf
COPY configs/rag.yaml configs/rag.yaml
RUN python -c "import yaml; from huggingface_hub import hf_hub_download as d; \
e = yaml.safe_load(open('configs/rag.yaml'))['embedding']; \
[d(e['model'], f, revision=e.get('revision', 'main')) for f in ('tokenizer.json', e['onnx_file'])]"
COPY configs/ad_marks.yaml configs/ad_marks.yaml
COPY prompts/ prompts/
COPY src/ src/
ARG GIT_SHA=unknown
ENV PYTHONPATH=/app/src PYTHONUNBUFFERED=1 GIT_SHA=${GIT_SHA} HF_HUB_OFFLINE=1
LABEL org.opencontainers.image.revision=${GIT_SHA}
EXPOSE 8001
CMD ["uvicorn", "tse_dzhynsa_bot.llm_service:app", "--host", "0.0.0.0", "--port", "8001"]
