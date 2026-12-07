# EC2 deployment setup (Airflow POC)

This is the practical "end-to-end" setup that matches this repo's structure:
- Airflow runs via `docker-compose.yaml`
- Custom image is built from `airflow/Dockerfile`
- DAG is in `dags/customer_90d_spend_forecast.py`
- The project is mounted into containers at `/opt/airflow/project` (see docker-compose volume)

## 1. One-time EC2 prep

1. Launch an EC2 instance (Ubuntu 22.04/24.04 recommended).
   - Size: at least `t3.large` (4 GB is tight for Airflow + Spark; `t3.xlarge` is safer).
   - Disk: 30+ GB.
2. Open inbound ports in the Security Group:
   - `22` (SSH) from your IP / GitHub runner IP strategy
   - `8080` (Airflow UI) from your IP (or VPN). Avoid opening to the world.
3. Install Docker + Compose on the EC2 host:
   ```bash
   sudo apt-get update
   sudo apt-get install -y ca-certificates curl git
   sudo install -m 0755 -d /etc/apt/keyrings
   curl -fsSL https://download.docker.com/linux/ubuntu/gpg | sudo tee /etc/apt/keyrings/docker.asc > /dev/null
   sudo chmod a+r /etc/apt/keyrings/docker.asc
   echo "deb [arch=$(dpkg --print-architecture) signed-by=/etc/apt/keyrings/docker.asc] https://download.docker.com/linux/ubuntu $(. /etc/os-release && echo $VERSION_CODENAME) stable" | sudo tee /etc/apt/sources.list.d/docker.list > /dev/null
   sudo apt-get update
   sudo apt-get install -y docker-ce docker-ce-cli containerd.io docker-buildx-plugin docker-compose-plugin
   sudo usermod -aG docker $USER
   newgrp docker
   ```
4. Clone the repo on EC2 (this is the deploy directory the workflow uses):
   ```bash
   sudo mkdir -p /opt/airflow-poc
   sudo chown $USER:$USER /opt/airflow-poc
   git clone <YOUR_GITHUB_REPO_URL> /opt/airflow-poc
   cd /opt/airflow-poc
   ```
5. Create the `.env` file on EC2 (do NOT commit it). Minimum values:
   ```env
   # Airflow
   AIRFLOW_UID=50000
   AIRFLOW_IMAGE_NAME=myairflow:latest
   _PIP_ADDITIONAL_REQUIREMENTS=

   # Generate with: python -c "from cryptography.fernet import Fernet; print(Fernet.generate_key().decode())"
   FERNET_KEY=<your_fernet_key>

   AIRFLOW__API_AUTH__JWT_SECRET=<random_long_secret>
   AIRFLOW__API_AUTH__JWT_ISSUER=airflow

   # Snowflake (used by the DAG/project code)
   SNOWFLAKE_USER=...
   SNOWFLAKE_PASSWORD=...
   SNOWFLAKE_ACCOUNT=...
   SNOWFLAKE_WAREHOUSE=...
   SNOWFLAKE_DATABASE=...
   SNOWFLAKE_SCHEMA=...
   SNOWFLAKE_ROLE=...
   ```
   Adjust names to match what `data_ingestion.py` / `airflow_data_extraction.py` actually read.
6. Make sure required runtime folders exist (compose already mounts them, but safe to create):
   ```bash
   mkdir -p dags logs plugins config artifacts data/raw
   ```
7. First boot:
   ```bash
   docker build --pull -f airflow/Dockerfile -t myairflow:latest .
   docker compose up -d
   docker compose ps
   ```
   Airflow UI: `http://<EC2_PUBLIC_IP>:8080` (default user/pass from compose: `airflow` / `airflow` unless overridden).

## 2. GitHub Actions secrets (repo -> Settings -> Secrets and variables -> Actions)

Add these secrets:

- `EC2_HOST` = EC2 public IP or DNS
- `EC2_USER` = `ubuntu` (or your AMI user)
- `EC2_SSH_KEY` = private key (PEM) contents for SSH
- `EC2_SSH_PORT` = `22` (optional)
- `EC2_APP_DIR` = `/opt/airflow-poc` (the clone path on EC2)

Recommended: also create a GitHub "production" environment and require approval for deploys.

## 3. How the pipeline works (end-to-end)

Workflow file: `.github/workflows/ci-cd.yml`

### CI job (runs on PRs and pushes)
1. Checks out the code.
2. Sets up Python 3.11 and installs `requirements.txt`.
3. Runs `python -m compileall` to catch syntax errors.
4. Runs a lightweight `ruff` check (non-blocking for this POC).
5. Parses `dags/*.py` (AST) to make sure the DAG file is valid Python.
6. Builds the Airflow Docker image from `airflow/Dockerfile` (does NOT push/deploy on PRs).

This catches broken code/DAGs before they reach EC2.

### CD job (runs only on push to `main`)
1. SSHs into EC2 using the secrets.
2. `git pull` the latest `main` in `/opt/airflow-poc`.
3. Builds the Docker image on EC2: `myairflow:latest`.
4. Runs `docker compose up -d` so containers pick up the new image + latest DAG/code.
5. Prints `docker compose ps` and prunes old images.

Because `docker-compose.yaml` mounts `./dags` and `./` (project) into the containers, DAG/code changes are visible after the pull/restart. The image rebuild ensures Python deps/JAR/system packages stay in sync.

## 4. Important notes / gaps to be aware of

- **Secrets:** Never commit `.env`. The workflow assumes `.env` already exists on EC2.
- **Snowflake creds in `context.txt`:** there are plaintext credentials in `context.txt` in this repo. Rotate them and remove the file from git history if this repo is shared.
- **Data/model artifacts:** `data/raw`, `artifacts/`, `jars/*.jar` are gitignored (good). Decide where "production" data lives on EC2.
- **Spark + Java:** Your Docker image installs Java and Python deps; the Snowflake JDBC jar (`snowflake-jdbc-3.24.0.jar`) is in the repo root but gitignored by pattern? (`jars/*.jar` is ignored; the root jar is currently present). Make sure the jar is available at the path your code expects on EC2.
- **No automated tests:** This POC has no pytest suite; CI does syntax/DAG/import checks + image build. Add tests when ready.
- **Single-instance deploy:** This is a simple SSH+docker-compose deploy (good for POC). For real prod, consider ECR + ECS/EKS, or at least a systemd-managed compose + image registry.
- **Airflow config:** `docker-compose.yaml` currently sets `AIRFLOW__CORE__LOAD_EXAMPLES: 'true'` and uses default admin creds. Turn examples off and change creds for any shared environment.

## 5. Triggering a deploy

- Push/merge to `main` => CI runs, then CD deploys to EC2.
- Manual run => use the "Run workflow" button (workflow_dispatch). Note: the deploy job is gated to pushes on `main` as written; remove that `if` if you want manual deploys too.
