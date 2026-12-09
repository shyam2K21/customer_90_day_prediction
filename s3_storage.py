
"""
S3 storage utilities for the Customer 90-day Spend Forecasting POC.

S3 is the persistent storage and task-handoff layer.
Local directories are used only as temporary processing locations.
AWS credentials are obtained through Boto3's credential provider chain.
"""

import os
import tempfile
from pathlib import Path
from urllib.parse import urlparse

import boto3
from botocore.exceptions import BotoCoreError, ClientError

# Retrieves the S3 bucket name from environment variables.
def get_bucket():
    """Return the configured S3 bucket."""
    bucket = os.getenv("S3_BUCKET", "").strip()

    if not bucket:
        raise ValueError("S3_BUCKET is not configured.")

    return bucket

# Retrieves the base folder/prefix for your project in S3.
def get_base_prefix():
    """Return the base project prefix."""
    return os.getenv(
        "S3_PREFIX",
        "customer-90d-spend-poc"
    ).strip("/")

# Creates a Boto3 S3 client using AWS credentials.
def get_s3_client():
    """Create an S3 client using the configured AWS credentials."""
    region = (
        os.getenv("AWS_REGION")
        or os.getenv("AWS_DEFAULT_REGION")
    )

    return boto3.client("s3", region_name=region)

# Constructs an S3 path such as s3://bucket-name/folder/file.csv
def build_s3_uri(key):
    """Build an S3 URI from an object key."""
    return f"s3://{get_bucket()}/{key.lstrip('/')}"

# # Extracts the bucket name and object key from an S3 URI.
def parse_s3_uri(uri):
    """Extract bucket and key from an S3 URI."""
    parsed = urlparse(uri)

    if parsed.scheme != "s3":
        raise ValueError(f"Invalid S3 URI: {uri}")

    bucket = parsed.netloc
    key = parsed.path.lstrip("/")

    if not bucket or not key:
        raise ValueError(f"Invalid S3 URI: {uri}")

    return bucket, key

# Uploads one local file to S3.
def upload_file(local_path, s3_key):
    """Upload one file to S3."""
    path = Path(local_path)

    if not path.is_file():
        raise FileNotFoundError(path)

    bucket = get_bucket()
    key = s3_key.lstrip("/")

    try:
        get_s3_client().upload_file(
            str(path),
            bucket,
            key
        )
    except (BotoCoreError, ClientError) as exc:
        raise RuntimeError(
            f"Upload failed: {path} -> s3://{bucket}/{key}"
        ) from exc

    uri = build_s3_uri(key)
    print(f"Uploaded: {uri}")

    return uri

# Uploads all files inside a local directory to S3.
def upload_directory(local_directory, s3_prefix):
    """Upload all files in a directory, preserving relative paths."""
    root = Path(local_directory)

    if not root.is_dir():
        raise NotADirectoryError(root)

    bucket = get_bucket()
    prefix = s3_prefix.strip("/")
    uploaded = []

    for path in sorted(root.rglob("*")):
        if not path.is_file():
            continue

        relative_path = path.relative_to(root).as_posix()
        key = f"{prefix}/{relative_path}"

        uploaded.append(upload_file(path, key))

    print(f"Uploaded {len(uploaded)} files to {build_s3_uri(prefix)}/")

    return uploaded


# Lists files stored under a particular S3 prefix.
def list_s3_objects(s3_prefix):
    bucket = get_bucket()
    prefix = s3_prefix.strip("/")

    if prefix:
        prefix = prefix + "/"

    client = get_s3_client()
    paginator = client.get_paginator("list_objects_v2")

    objects = []

    for page in paginator.paginate(
        Bucket=bucket,
        Prefix=prefix,
    ):
        objects.extend(page.get("Contents", []))

    return objects

# Downloads one S3 file to the local environment.
def download_file(s3_uri, local_path):
    """Download one S3 object to a local temporary or processing path."""
    bucket, key = parse_s3_uri(s3_uri)
    path = Path(local_path)

    path.parent.mkdir(parents=True, exist_ok=True)

    try:
        get_s3_client().download_file(
            bucket,
            key,
            str(path)
        )
    except (BotoCoreError, ClientError) as exc:
        raise RuntimeError(
            f"Download failed: {s3_uri}"
        ) from exc

    print(f"Downloaded: {s3_uri} -> {path}")

    return path

# Downloads all files under an S3 prefix to a local directory.
def download_directory(s3_prefix, local_directory):
    """
    Download all objects under an S3 prefix.

    The relative S3 key structure is preserved locally.
    """
    bucket = get_bucket()
    prefix = s3_prefix.strip("/")
    root = Path(local_directory)

    root.mkdir(parents=True, exist_ok=True)

    objects = list_s3_objects(prefix)

    if not objects:
        raise FileNotFoundError(
            f"No S3 objects found under s3://{bucket}/{prefix}/"
        )

    downloaded = []

    for obj in objects:
        key = obj["Key"]

        if key.endswith("/"):
            continue

        relative_key = key[len(prefix):].lstrip("/")
        local_path = root / relative_key

        download_file(
            f"s3://{bucket}/{key}",
            local_path
        )

        downloaded.append(local_path)

    print(
        f"Downloaded {len(downloaded)} files "
        f"from s3://{bucket}/{prefix}/"
    )

    return downloaded

# Creates a temporary local directory for task execution.
def temporary_directory():
    """Create a unique temporary directory for one task."""
    return tempfile.TemporaryDirectory(
        prefix="customer_spend_"
    )
