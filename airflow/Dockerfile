FROM apache/airflow:3.4.0-python3.11

USER root

RUN apt-get update && \
    apt-get install -y --no-install-recommends \
    git \
    procps \
    openjdk-21-jre-headless && \
    apt-get clean && \
    rm -rf /var/lib/apt/lists/*

USER airflow

COPY requirements.txt /requirements.txt

RUN pip install --no-cache-dir \
    --constraint "https://raw.githubusercontent.com/apache/airflow/constraints-3.4.0/constraints-3.11.txt" \
    -r /requirements.txt