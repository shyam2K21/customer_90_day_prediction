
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

# Copies our Python dependency list into the image.	
COPY --chown=airflow:root requirements.txt /requirements.txt

# Installs required Python libraries while respecting Airflow's version constraints.
RUN pip install --no-cache-dir \
    --constraint "https://raw.githubusercontent.com/apache/airflow/constraints-3.4.0/constraints-3.11.txt" \
    -r /requirements.txt


# Creates a directory to store Java libraries.
RUN mkdir -p /opt/airflow/project/jars

# Download Snowflake JDBC driver
RUN python -c "import urllib.request; urllib.request.urlretrieve('https://repo1.maven.org/maven2/net/snowflake/snowflake-jdbc/4.4.1/snowflake-jdbc-4.4.1.jar', '/opt/airflow/project/jars/snowflake-jdbc-4.4.1.jar')"

# Copying Airflow DAG
COPY --chown=airflow:root dags/ /opt/airflow/dags/

# Copying project Python modules
COPY --chown=airflow:root *.py /opt/airflow/project/

# Copy batch inference shell script
COPY --chown=airflow:root score.sh /opt/airflow/project/score.sh

# Make shell script executable
RUN chmod +x /opt/airflow/project/score.sh

# Make project modules importable
ENV PYTHONPATH="/opt/airflow/project"