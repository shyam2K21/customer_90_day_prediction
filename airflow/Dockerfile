FROM apache/airflow:3.4.0-python3.11

USER root

RUN apt-get update && \
    apt-get install -y --no-install-recommends \
    git \
    procps \
    which \
    ca-certificates \
    ca-certificates-java \
    openjdk-21-jre-headless && \
    update-ca-certificates -f && \
    test -s /etc/ssl/certs/java/cacerts && \
    apt-get clean && \
    rm -rf /var/lib/apt/lists/*
    
USER airflow

COPY requirements.txt /requirements.txt

RUN pip install --no-cache-dir \
    --constraint "https://raw.githubusercontent.com/apache/airflow/constraints-3.4.0/constraints-3.11.txt" \
    -r /requirements.txt