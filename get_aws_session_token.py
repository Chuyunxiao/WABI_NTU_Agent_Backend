#!/usr/bin/env python3
"""
Simple helper script to fetch a temporary AWS session token (STS) using the
long-lived credentials stored in a local `.env` file.

Prerequisites
-------------
1. `boto3`            → pip install boto3
2. `python-dotenv`    → pip install python-dotenv

The `.env` file must contain:
    AWS_ACCESS_KEY_ID=<your-access-key-id>
    AWS_SECRET_ACCESS_KEY=<your-secret-access-key>
    AWS_DEFAULT_REGION=<aws-region>

Usage
-----
$ python get_aws_session_token.py

The script prints shell `export` statements plus a formatted JSON block
containing the temporary credentials.
"""

from __future__ import annotations

import json
import os
import sys
from datetime import datetime, timezone

try:
    from dotenv import load_dotenv
except ImportError:
    sys.stderr.write("python-dotenv is required:  pip install python-dotenv\n")
    sys.exit(1)

try:
    import boto3
    from botocore.exceptions import BotoCoreError, ClientError
except ImportError:
    sys.stderr.write("boto3 is required:         pip install boto3\n")
    sys.exit(1)


def _load_env() -> None:
    """
    Load environment variables from a `.env` file in the current directory.
    If the file is missing, this function is a no-op (falling back to the
    process environment).
    """
    load_dotenv()  # quietly ignored if .env is not present


def _create_sts_client():
    """
    Create an STS client using long-lived credentials from env vars.
    """
    access_key = os.getenv("AWS_ACCESS_KEY_ID")
    secret_key = os.getenv("AWS_SECRET_ACCESS_KEY")
    region = os.getenv("AWS_DEFAULT_REGION", "us-east-1")

    if not access_key or not secret_key:
        sys.stderr.write(
            "AWS_ACCESS_KEY_ID and AWS_SECRET_ACCESS_KEY must be set "
            "in environment variables or .env file.\n"
        )
        sys.exit(1)

    session = boto3.Session(
        aws_access_key_id=access_key,
        aws_secret_access_key=secret_key,
        region_name=region,
    )
    return session.client("sts")


def get_session_token(duration_seconds: int = 3600) -> dict:
    """
    Fetch a temporary session token from STS.

    Parameters
    ----------
    duration_seconds : int, optional
        Lifetime of the temporary credentials in seconds (max 129,600).
    """
    client = _create_sts_client()
    try:
        response = client.get_session_token(DurationSeconds=duration_seconds)
        return response["Credentials"]
    except (BotoCoreError, ClientError) as err:
        sys.stderr.write(f"Failed to obtain session token: {err}\n")
        sys.exit(1)


def _format_credentials(creds: dict) -> dict:
    formatted = dict(creds)
    expiry = formatted.get("Expiration")
    if isinstance(expiry, datetime):
        formatted["Expiration"] = expiry.astimezone(timezone.utc).isoformat()
    return formatted


def main() -> None:
    _load_env()
    creds = get_session_token()

    # Print shell-exportable environment variables
    print("# Temporary AWS session credentials")
    print(f"export AWS_ACCESS_KEY_ID={creds['AccessKeyId']}")
    print(f"export AWS_SECRET_ACCESS_KEY={creds['SecretAccessKey']}")
    print(f"export AWS_SESSION_TOKEN={creds['SessionToken']}")
    print(f"# Expires at {creds['Expiration']}")

    # Pretty-print JSON for convenience
    print("\nJSON representation:")
    print(json.dumps(_format_credentials(creds), indent=2))


if __name__ == "__main__":
    main()