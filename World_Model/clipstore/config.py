"""Credentials and settings for the clip store, from the environment or a .env file.

Values are never printed. Real environment variables win over the file, so a
job can override one setting without editing the file.
"""

from __future__ import annotations

import dataclasses
import os
import pathlib
import re

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
DEFAULT_ENV_FILE = REPO_ROOT / ".env"
_SCHEMA_NAME = re.compile(r"^[a-z_][a-z0-9_]*$")


def read_env_file(path) -> dict:
  """Parse KEY=VALUE lines. Values may contain '&', '=' and '#', and may be quoted."""
  values = {}
  for line in pathlib.Path(path).read_text().splitlines():
    line = line.strip()
    if not line or line.startswith("#") or "=" not in line:
      continue
    key, value = line.split("=", 1)
    key = key.removeprefix("export ").strip()
    value = value.strip()
    if len(value) >= 2 and value[0] == value[-1] and value[0] in "'\"":
      value = value[1:-1]
    values[key] = value
  return values


@dataclasses.dataclass(frozen=True)
class Config:
  database_url: str = dataclasses.field(repr=False)
  bucket: str
  region: str | None
  aws_access_key_id: str | None = dataclasses.field(default=None, repr=False)
  aws_secret_access_key: str | None = dataclasses.field(default=None, repr=False)
  schema: str = "public"


def load(env_file=None, schema=None) -> Config:
  """Read settings from the environment, falling back to env_file (default: repo .env)."""
  path = pathlib.Path(env_file) if env_file else DEFAULT_ENV_FILE
  if env_file and not path.exists():
    raise FileNotFoundError(f"env file not found: {path}")
  values = {**(read_env_file(path) if path.exists() else {}), **os.environ}
  missing = [k for k in ("DATABASE_URL", "S3_BUCKET") if not values.get(k)]
  if missing:
    raise RuntimeError(f"missing settings: {', '.join(missing)} (set them or use --env-file)")
  schema = schema or values.get("CLIPSTORE_SCHEMA") or "public"
  if not _SCHEMA_NAME.match(schema):
    raise ValueError(f"invalid schema name: {schema!r}")
  return Config(
      database_url=values["DATABASE_URL"],
      bucket=values["S3_BUCKET"],
      region=values.get("AWS_REGION") or values.get("AWS_DEFAULT_REGION"),
      aws_access_key_id=values.get("AWS_ACCESS_KEY_ID"),
      aws_secret_access_key=values.get("AWS_SECRET_ACCESS_KEY"),
      schema=schema,
  )
