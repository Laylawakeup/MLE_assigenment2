# ==========================================================
# Dockerfile for Airflow ML Pipeline
# ==========================================================
FROM apache/airflow:2.9.2

USER root
# dependencies(git、nano、curl）
RUN apt-get update && apt-get install -y git nano curl && rm -rf /var/lib/apt/lists/*

USER airflow
# copy dependencies
COPY requirements.txt /requirements.txt
RUN pip install --no-cache-dir -r /requirements.txt
