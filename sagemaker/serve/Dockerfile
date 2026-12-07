FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    SAGEMAKER_MODEL_DIR=/opt/ml/model

WORKDIR /opt/program
COPY sagemaker/serve/requirements.txt ./requirements.txt
RUN python -m pip install --no-cache-dir -r requirements.txt
COPY sagemaker/serve/serve.py ./serve.py

EXPOSE 8080
ENTRYPOINT ["python", "/opt/program/serve.py"]
