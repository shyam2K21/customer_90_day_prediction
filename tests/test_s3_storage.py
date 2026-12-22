import os
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
from botocore.exceptions import ClientError

import s3_storage


@pytest.fixture
def bucket_env(monkeypatch):
    monkeypatch.setenv("S3_BUCKET", "test-bucket")
    monkeypatch.setenv("S3_PREFIX", "customer-90d-spend-poc")


def test_get_bucket_requires_configuration(monkeypatch):
    monkeypatch.delenv("S3_BUCKET", raising=False)
    with pytest.raises(ValueError, match="S3_BUCKET"):
        s3_storage.get_bucket()


def test_get_bucket_strips_whitespace(monkeypatch):
    monkeypatch.setenv("S3_BUCKET", " test-bucket ")
    assert s3_storage.get_bucket() == "test-bucket"


def test_get_base_prefix_default(monkeypatch):
    monkeypatch.delenv("S3_PREFIX", raising=False)
    assert s3_storage.get_base_prefix() == "customer-90d-spend-poc"


def test_get_base_prefix_normalizes(monkeypatch):
    monkeypatch.setenv("S3_PREFIX", " /project/data/ ")
    assert s3_storage.get_base_prefix() == "project/data"


def test_build_and_parse_s3_uri(bucket_env):
    assert s3_storage.build_s3_uri("/folder/file.parquet") == (
        "s3://test-bucket/folder/file.parquet"
    )
    assert s3_storage.parse_s3_uri("s3://other-bucket/folder/file.parquet") == (
        "other-bucket", "folder/file.parquet"
    )


@pytest.mark.parametrize("uri", [
    "https://bucket/key",
    "s3:///key",
    "s3://bucket/",
    "s3://bucket/a/../secret",
    "s3://bucket/key?download=1",
])
def test_parse_s3_uri_rejects_invalid_values(uri):
    with pytest.raises((ValueError, TypeError)):
        s3_storage.parse_s3_uri(uri)


@pytest.mark.parametrize("key", ["", "/", "../secret", "a/../b", "a//b", "folder/"])
def test_build_s3_uri_rejects_invalid_keys(bucket_env, key):
    with pytest.raises(ValueError):
        s3_storage.build_s3_uri(key)


def test_get_s3_client_uses_region(monkeypatch):
    monkeypatch.setenv("AWS_REGION", "ap-south-1")
    with patch.object(s3_storage.boto3, "client", return_value="client") as client:
        assert s3_storage.get_s3_client() == "client"
        client.assert_called_once_with("s3", region_name="ap-south-1")


def test_upload_file_success(tmp_path, bucket_env):
    source = tmp_path / "model.joblib"
    source.write_bytes(b"model")
    client = MagicMock()
    with patch.object(s3_storage, "get_s3_client", return_value=client):
        result = s3_storage.upload_file(source, "models/model.joblib")
    assert result == "s3://test-bucket/models/model.joblib"
    client.upload_file.assert_called_once_with(
        str(source), "test-bucket", "models/model.joblib"
    )


def test_upload_file_missing_local_file(bucket_env, tmp_path):
    with pytest.raises(FileNotFoundError):
        s3_storage.upload_file(tmp_path / "missing.txt", "missing.txt")


def test_upload_file_wraps_aws_error(tmp_path, bucket_env):
    source = tmp_path / "file.txt"
    source.write_text("data")
    client = MagicMock()
    client.upload_file.side_effect = ClientError(
        {"Error": {"Code": "AccessDenied", "Message": "Denied"}}, "PutObject"
    )
    with patch.object(s3_storage, "get_s3_client", return_value=client):
        with pytest.raises(RuntimeError, match="Upload failed"):
            s3_storage.upload_file(source, "file.txt")


def test_upload_directory_preserves_relative_paths(tmp_path, bucket_env):
    (tmp_path / "nested").mkdir()
    (tmp_path / "a.txt").write_text("a")
    (tmp_path / "nested" / "b.txt").write_text("b")
    with patch.object(
        s3_storage, "upload_file",
        side_effect=lambda local, key: f"s3://test-bucket/{key}",
    ) as upload:
        result = s3_storage.upload_directory(tmp_path, "data")
    assert result == [
        "s3://test-bucket/data/a.txt",
        "s3://test-bucket/data/nested/b.txt",
    ]
    assert upload.call_count == 2


def test_upload_directory_requires_existing_directory(bucket_env, tmp_path):
    with pytest.raises(NotADirectoryError):
        s3_storage.upload_directory(tmp_path / "missing", "data")


def test_upload_directory_empty_returns_empty_list(tmp_path, bucket_env):
    with patch.object(s3_storage, "upload_file") as upload:
        assert s3_storage.upload_directory(tmp_path, "empty") == []
        upload.assert_not_called()


def test_list_s3_objects_paginates(bucket_env):
    paginator = MagicMock()
    paginator.paginate.return_value = [
        {"Contents": [{"Key": "data/a"}]},
        {"Contents": [{"Key": "data/b"}]},
    ]
    client = MagicMock()
    client.get_paginator.return_value = paginator
    with patch.object(s3_storage, "get_s3_client", return_value=client):
        result = s3_storage.list_s3_objects("data")
    assert [item["Key"] for item in result] == ["data/a", "data/b"]
    paginator.paginate.assert_called_once_with(
        Bucket="test-bucket", Prefix="data/"
    )


def test_list_s3_objects_empty_prefix(bucket_env):
    paginator = MagicMock()
    paginator.paginate.return_value = [{"Contents": []}]
    client = MagicMock()
    client.get_paginator.return_value = paginator
    with patch.object(s3_storage, "get_s3_client", return_value=client):
        assert s3_storage.list_s3_objects("") == []
    paginator.paginate.assert_called_once_with(Bucket="test-bucket", Prefix="")


def test_download_file_creates_parent_and_returns_path(bucket_env, tmp_path):
    client = MagicMock()
    destination = tmp_path / "nested" / "file.parquet"
    with patch.object(s3_storage, "get_s3_client", return_value=client):
        result = s3_storage.download_file(
            "s3://test-bucket/data/file.parquet", destination
        )
    assert result == destination
    assert destination.parent.is_dir()
    client.download_file.assert_called_once_with(
        "test-bucket", "data/file.parquet", str(destination)
    )


def test_download_directory_preserves_structure(bucket_env, tmp_path):
    objects = [
        {"Key": "data/a.parquet"},
        {"Key": "data/nested/b.parquet"},
        {"Key": "data/folder/"},
    ]
    destination = tmp_path / "download"
    with (
        patch.object(s3_storage, "list_s3_objects", return_value=objects),
        patch.object(
            s3_storage, "download_file",
            side_effect=lambda uri, path: Path(path),
        ) as download,
    ):
        result = s3_storage.download_directory("data", destination)

    root = destination.resolve()
    assert result == [root / "a.parquet", root / "nested" / "b.parquet"]
    assert download.call_count == 2


def test_download_directory_raises_when_no_objects(bucket_env, tmp_path):
    with patch.object(s3_storage, "list_s3_objects", return_value=[]):
        with pytest.raises(FileNotFoundError, match="No S3 objects"):
            s3_storage.download_directory("empty", tmp_path / "out")


def test_download_directory_rejects_object_outside_prefix(bucket_env, tmp_path):
    with patch.object(
        s3_storage, "list_s3_objects",
        return_value=[{"Key": "other/escape.txt"}],
    ):
        with pytest.raises(ValueError, match="outside requested prefix"):
            s3_storage.download_directory("data", tmp_path / "out")


def test_temporary_directory_has_expected_prefix():
    with s3_storage.temporary_directory() as directory:
        assert Path(directory).is_dir()
        assert Path(directory).name.startswith("customer_spend_")
