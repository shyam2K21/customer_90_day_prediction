"""
S3 storage utilities for the Customer 90-day Spend Forecasting POC.

S3 is the persistent storage and task-handoff layer. Local directories are
used only as temporary processing locations. AWS credentials are obtained
through Boto3's standard credential provider chain.
"""

import os
import tempfile
from pathlib import Path
from urllib.parse import urlparse

import boto3
from botocore.exceptions import BotoCoreError, ClientError


def get_bucket():
    """Return the configured S3 bucket name."""
    bucket = os.getenv("S3_BUCKET", "").strip()
    if not bucket:
        raise ValueError("S3_BUCKET is not configured.")
    if "/" in bucket or bucket.startswith("s3://"):
        raise ValueError("S3_BUCKET must contain only the bucket name.")
    return bucket


def get_base_prefix():
    """Return the configured project prefix without surrounding slashes."""
    return os.getenv("S3_PREFIX", "customer-90d-spend-poc").strip().strip("/")


def get_s3_client():
    """Create an S3 client using Boto3's credential provider chain."""
    region = os.getenv("AWS_REGION") or os.getenv("AWS_DEFAULT_REGION")
    return boto3.client("s3", region_name=region)


def _normalize_prefix(prefix):
    """Normalize an S3 prefix. An empty prefix is allowed."""
    if not isinstance(prefix, str):
        raise TypeError("S3 prefix must be a string.")
    prefix = prefix.strip().strip("/")
    if prefix and any(part in ("", ".", "..") for part in prefix.split("/")):
        raise ValueError(f"Invalid S3 prefix: {prefix}")
    return prefix


def _normalize_key(key):
    """Normalize an S3 object key and reject empty or unsafe path segments."""
    if not isinstance(key, str):
        raise TypeError("S3 key must be a string.")
    key = key.strip().lstrip("/")
    if not key or key.endswith("/"):
        raise ValueError("S3 object key must identify an object.")
    if any(part in ("", ".", "..") for part in key.split("/")):
        raise ValueError(f"Invalid S3 object key: {key}")
    return key


def build_s3_uri(key):
    """Build an S3 URI from an object key in the configured bucket."""
    return f"s3://{get_bucket()}/{_normalize_key(key)}"


def parse_s3_uri(uri):
    """Extract and validate the bucket and object key from an S3 URI."""
    if not isinstance(uri, str):
        raise TypeError("S3 URI must be a string.")

    parsed = urlparse(uri)
    if (
        parsed.scheme != "s3"
        or not parsed.netloc
        or parsed.query
        or parsed.fragment
        or parsed.params
        or "@" in parsed.netloc
        or ":" in parsed.netloc
    ):
        raise ValueError(f"Invalid S3 URI: {uri}")

    return parsed.netloc, _normalize_key(parsed.path.lstrip("/"))


def upload_file(local_path, s3_key):
    """Upload one local file to the configured bucket and return its S3 URI."""
    path = Path(local_path)
    if not path.is_file():
        raise FileNotFoundError(path)

    bucket = get_bucket()
    key = _normalize_key(s3_key)

    try:
        get_s3_client().upload_file(str(path), bucket, key)
    except (BotoCoreError, ClientError) as exc:
        raise RuntimeError(
            f"Upload failed: {path} -> s3://{bucket}/{key}"
        ) from exc

    uri = f"s3://{bucket}/{key}"
    print(f"Uploaded: {uri}")
    return uri


def upload_directory(local_directory, s3_prefix):
    """Upload all files recursively, preserving paths relative to the root."""
    root = Path(local_directory)
    if not root.is_dir():
        raise NotADirectoryError(root)

    bucket = get_bucket()
    prefix = _normalize_prefix(s3_prefix)
    uploaded = []

    for path in sorted(root.rglob("*")):
        if not path.is_file():
            continue
        relative_path = path.relative_to(root).as_posix()
        key = _normalize_key(
            f"{prefix}/{relative_path}" if prefix else relative_path
        )
        uploaded.append(upload_file(path, key))

    destination = f"s3://{bucket}/{prefix}/" if prefix else f"s3://{bucket}/"
    print(f"Uploaded {len(uploaded)} files to {destination}")
    return uploaded


def list_s3_objects(s3_prefix):
    """List all objects under an S3 prefix, handling pagination."""
    bucket = get_bucket()
    prefix = _normalize_prefix(s3_prefix)
    if prefix:
        prefix += "/"

    try:
        paginator = get_s3_client().get_paginator("list_objects_v2")
        objects = []
        for page in paginator.paginate(Bucket=bucket, Prefix=prefix):
            objects.extend(page.get("Contents", []))
        return objects
    except (BotoCoreError, ClientError) as exc:
        raise RuntimeError(
            f"Unable to list objects under s3://{bucket}/{prefix}"
        ) from exc


def download_file(s3_uri, local_path):
    """Download one S3 object to a local path and return that Path."""
    bucket, key = parse_s3_uri(s3_uri)
    path = Path(local_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    try:
        get_s3_client().download_file(bucket, key, str(path))
    except (BotoCoreError, ClientError) as exc:
        raise RuntimeError(f"Download failed: {s3_uri}") from exc

    print(f"Downloaded: {s3_uri} -> {path}")
    return path


def download_directory(s3_prefix, local_directory):
    """Download objects under a prefix without allowing local path traversal."""
    bucket = get_bucket()
    prefix = _normalize_prefix(s3_prefix)
    root = Path(local_directory).resolve()
    root.mkdir(parents=True, exist_ok=True)

    objects = list_s3_objects(prefix)
    prefix_with_slash = f"{prefix}/" if prefix else ""
    file_objects = [
        obj for obj in objects
        if obj.get("Key") and not obj["Key"].endswith("/")
    ]

    if not file_objects:
        raise FileNotFoundError(
            f"No S3 objects found under s3://{bucket}/{prefix_with_slash}"
        )

    downloaded = []
    for obj in file_objects:
        key = _normalize_key(obj["Key"])
        if prefix_with_slash and not key.startswith(prefix_with_slash):
            raise ValueError(f"Listed object is outside requested prefix: {key}")

        relative_key = key[len(prefix_with_slash):] if prefix_with_slash else key
        destination = (root / Path(*relative_key.split("/"))).resolve()

        if destination != root and root not in destination.parents:
            raise ValueError(f"Unsafe S3 object path: {key}")

        downloaded.append(download_file(f"s3://{bucket}/{key}", destination))

    print(
        f"Downloaded {len(downloaded)} files "
        f"from s3://{bucket}/{prefix_with_slash}"
    )
    return downloaded


def temporary_directory():
    """Create a unique temporary directory for one task."""
    return tempfile.TemporaryDirectory(prefix="customer_spend_")
