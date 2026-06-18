"""
Optional AWS S3 backup helper.

S3 is a nice-to-have, not required to run the app. The boto3 client is created
lazily and only when credentials are present, so importing this module (and
starting the API) never fails just because AWS isn't configured.
"""

import os
from dotenv import load_dotenv

load_dotenv()

AWS_ACCESS_KEY_ID = os.getenv("AWS_ACCESS_KEY_ID")
AWS_SECRET_ACCESS_KEY = os.getenv("AWS_SECRET_ACCESS_KEY")
AWS_REGION = os.getenv("AWS_REGION")
AWS_BUCKET_NAME = os.getenv("AWS_BUCKET_NAME")

_s3 = None


def _get_client():
    global _s3
    if _s3 is None:
        if not (AWS_ACCESS_KEY_ID and AWS_SECRET_ACCESS_KEY and AWS_BUCKET_NAME):
            return None
        import boto3  # imported lazily so the app runs without boto3 installed
        _s3 = boto3.client(
            "s3",
            aws_access_key_id=AWS_ACCESS_KEY_ID,
            aws_secret_access_key=AWS_SECRET_ACCESS_KEY,
            region_name=AWS_REGION,
        )
    return _s3


def upload_file_to_s3(local_file_path: str, s3_key: str):
    client = _get_client()
    if client is None:
        return {
            "status": "skipped",
            "message": "AWS credentials not configured; set them in .env to enable S3 backup.",
        }
    try:
        client.upload_file(local_file_path, AWS_BUCKET_NAME, s3_key)
        return {
            "status": "success",
            "message": f"Uploaded {local_file_path} to s3://{AWS_BUCKET_NAME}/{s3_key}",
        }
    except Exception as e:
        return {"status": "error", "message": str(e)}
