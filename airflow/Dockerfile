
FROM eclipse-temurin:17-jre AS java

FROM apache/airflow:3.4.0-python3.11

USER root

# Copy Java 17 runtime into the Airflow image.
COPY --from=java /opt/java/openjdk /opt/java/openjdk

ENV JAVA_HOME=/opt/java/openjdk
ENV PATH="${JAVA_HOME}/bin:${PATH}"

# Install system dependencies.
RUN apt-get update && \
    apt-get install -y --no-install-recommends \
    git \
    procps \
    which \
    ca-certificates \
    ca-certificates-java && \
    update-ca-certificates -f && \
    apt-get clean && \
    rm -rf /var/lib/apt/lists/*

# Verify Java installation.
RUN java -version && test -x "${JAVA_HOME}/bin/java"

USER airflow

# Copy Python dependencies.
COPY --chown=airflow:root requirements.txt /requirements.txt

# Install Python dependencies using Airflow constraints.
RUN pip install --no-cache-dir \
    --constraint "https://raw.githubusercontent.com/apache/airflow/constraints-3.4.0/constraints-3.11.txt" \
    -r /requirements.txt

# Create directory for Java libraries.
RUN mkdir -p /opt/airflow/project/jars

# Download Snowflake JDBC driver.
RUN python -c "import urllib.request; urllib.request.urlretrieve('https://repo1.maven.org/maven2/net/snowflake/snowflake-jdbc/4.4.1/snowflake-jdbc-4.4.1.jar', '/opt/airflow/project/jars/snowflake-jdbc-4.4.1.jar')"

# Copy Airflow DAGs.
COPY --chown=airflow:root dags/ /opt/airflow/dags/

# Copy project Python modules.
COPY --chown=airflow:root *.py /opt/airflow/project/

# Copy batch inference shell script.
COPY --chown=airflow:root score.sh /opt/airflow/project/score.sh

# Make shell script executable.
RUN chmod +x /opt/airflow/project/score.sh

# Make project modules importable.
ENV PYTHONPATH="/opt/airflow/project"