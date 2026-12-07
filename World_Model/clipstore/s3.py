"""S3 access for the clip store (boto3)."""

from __future__ import annotations

import json

import boto3
from botocore.config import Config as BotoConfig


class Bucket:

  def __init__(self, config, workers=16):
    self.name = config.bucket
    self._make_client = lambda region: boto3.client(
        "s3",
        region_name=region,
        aws_access_key_id=config.aws_access_key_id,
        aws_secret_access_key=config.aws_secret_access_key,
        # Presigned URLs default to SigV2 on some setups; S3 requires SigV4.
        config=BotoConfig(signature_version="s3v4",
                          retries={"max_attempts": 10, "mode": "adaptive"},
                          max_pool_connections=max(10, workers)))
    self.client = self._make_client(config.region)
    # Presigned URLs must be signed for the bucket's own region, which may differ
    # from AWS_REGION (S3 redirects uploads, so those work either way).
    self.region = self._bucket_region() or config.region
    if self.region != config.region:
      self.client = self._make_client(self.region)

  def _bucket_region(self):
    try:
      response = self.client.head_bucket(Bucket=self.name)
      headers = response["ResponseMetadata"]["HTTPHeaders"]
    except self.client.exceptions.ClientError as error:
      headers = error.response.get("ResponseMetadata", {}).get("HTTPHeaders", {})
    return headers.get("x-amz-bucket-region")

  def uri(self, key):
    return f"s3://{self.name}/{key}"

  def put(self, key, body: bytes, content_type, metadata=None):
    self.client.put_object(Bucket=self.name, Key=key, Body=body,
                           ContentType=content_type, Metadata=metadata or {})

  def put_json(self, key, obj, metadata=None):
    self.put(key, json.dumps(obj, indent=1).encode(), "application/json", metadata)

  def size(self, key):
    """Object size in bytes, or None if it doesn't exist."""
    try:
      return self.client.head_object(Bucket=self.name, Key=key)["ContentLength"]
    except self.client.exceptions.ClientError as error:
      if error.response["Error"]["Code"] in ("404", "NoSuchKey", "NotFound"):
        return None
      raise

  def presign(self, key, seconds):
    return self.client.generate_presigned_url(
        "get_object", Params={"Bucket": self.name, "Key": key}, ExpiresIn=seconds)

  def download(self, key, path):
    self.client.download_file(self.name, key, str(path))
