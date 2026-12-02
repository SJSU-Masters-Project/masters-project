"""Reading resume files where the careers API stored them: under a local root or in S3, by the same keys
(`resumes/{user_id}/{resume_id}.{ext}`) and the same `storage {backend, key}` field on the resume document."""
import os
from pathlib import Path

KEY_PREFIX = "resumes/"
LOCAL_DEFAULT = Path(__file__).resolve().parents[3] / "backend" / "var"  # the API's own default


def read(storage):
    """Bytes of the file a resume document's `storage` field points to."""
    backend, key = storage["backend"], storage["key"]
    if not key.startswith(KEY_PREFIX):
        raise ValueError(f"unexpected storage key {key!r}")
    if backend == "s3":
        import boto3

        bucket, region = os.environ["RESUME_S3_BUCKET"], os.environ.get("RESUME_S3_REGION")
        return boto3.client("s3", region_name=region).get_object(Bucket=bucket, Key=key)["Body"].read()
    root = Path(os.environ.get("RESUME_LOCAL_ROOT", LOCAL_DEFAULT)).resolve()
    target = (root / key).resolve()
    if root not in target.parents:
        raise ValueError(f"key escapes the storage root: {key!r}")
    return target.read_bytes()
