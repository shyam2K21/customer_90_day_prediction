import pytest

import s3_storage


def test_get_bucket_reads_environment(monkeypatch):
    monkeypatch.setenv("S3_BUCKET", "test-bucket")
    assert s3_storage.get_bucket() == "test-bucket"


def test_get_bucket_rejects_missing_or_blank_value(monkeypatch):
    monkeypatch.delenv("S3_BUCKET", raising=False)
    with pytest.raises(ValueError, match="S3_BUCKET"):
        s3_storage.get_bucket()

    monkeypatch.setenv("S3_BUCKET", "   ")
    with pytest.raises(ValueError, match="S3_BUCKET"):
        s3_storage.get_bucket()


def test_base_prefix_uses_default_and_strips_slashes(monkeypatch):
    monkeypatch.delenv("S3_PREFIX", raising=False)
    assert s3_storage.get_base_prefix() == "customer-90d-spend-poc"

    monkeypatch.setenv("S3_PREFIX", "/project/poc/")
    assert s3_storage.get_base_prefix() == "project/poc"


def test_build_and_parse_s3_uri_round_trip(monkeypatch):
    monkeypatch.setenv("S3_BUCKET", "test-bucket")
    uri = s3_storage.build_s3_uri("/run-1/output.csv")

    assert uri == "s3://test-bucket/run-1/output.csv"
    assert s3_storage.parse_s3_uri(uri) == ("test-bucket", "run-1/output.csv")


@pytest.mark.parametrize("uri", [
    "https://test-bucket/file.csv",
    "s3://test-bucket/",
    "s3:///file.csv",
    "file.csv",
])
def test_parse_s3_uri_rejects_invalid_values(uri):
    with pytest.raises(ValueError, match="Invalid S3 URI"):
        s3_storage.parse_s3_uri(uri)


def test_upload_file_rejects_missing_local_file(tmp_path, monkeypatch):
    monkeypatch.setenv("S3_BUCKET", "test-bucket")
    with pytest.raises(FileNotFoundError):
        s3_storage.upload_file(tmp_path / "missing.csv", "some/key.csv")


def test_upload_file_uses_s3_client_and_returns_uri(tmp_path, monkeypatch):
    source = tmp_path / "sample.csv"
    source.write_text("id,value\n1,10\n", encoding="utf-8")
    calls = []

    class FakeS3Client:
        def upload_file(self, filename, bucket, key):
            calls.append((filename, bucket, key))

    monkeypatch.setenv("S3_BUCKET", "test-bucket")
    monkeypatch.setattr(s3_storage, "get_s3_client", lambda: FakeS3Client())

    result = s3_storage.upload_file(source, "/folder/sample.csv")

    assert result == "s3://test-bucket/folder/sample.csv"
    assert calls == [(str(source), "test-bucket", "folder/sample.csv")]
