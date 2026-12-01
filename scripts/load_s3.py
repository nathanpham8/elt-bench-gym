"""Reload the S3 source files into LocalStack.

LocalStack keeps its objects only while its process runs, so a restart empties
every bucket. The list of files comes from ELT-Bench's own setup/sources/*/data.sh.
Safe to rerun: objects already present with the right size are skipped.
Exits 1 if any expected file or object is missing at the end.

Usage: python load_s3.py [--list]   (--list prints the needed files and stops)
"""

import os
import re
import sys
from pathlib import Path

SETUP = Path(os.environ.get("ELT_BENCH_DIR", Path.home() / "work/ELT-Bench")) / "setup"
ENDPOINT = os.environ.get("ELT_S3_ENDPOINT", "http://localhost:4566")
COPY = re.compile(r"s3 cp \$1/(data/\S+) s3://([^\s/]+)")
NAME = re.compile(r'^DB_NAME="?([^"\s]+)', re.M)


def expected():
    """{(bucket, key): local path} for every file the stock loader uploads."""
    wanted = {}
    for script in sorted(SETUP.glob("sources/*/data.sh")):
        text = script.read_text()
        name = NAME.search(text)
        for source, bucket in COPY.findall(text):
            if name:
                source = source.replace("$DB_NAME", name[1])
                bucket = bucket.replace("$DB_NAME", name[1])
            path = SETUP / source
            wanted[bucket, path.name] = path
    if not wanted:
        sys.exit(f"No S3 uploads found under {SETUP}/sources")
    return wanted


def existing_sizes(s3, bucket):
    pages = s3.get_paginator("list_objects_v2").paginate(Bucket=bucket)
    return {o["Key"]: o["Size"] for page in pages for o in page.get("Contents", [])}


def main():
    wanted = expected()
    if "--list" in sys.argv[1:]:
        print("\n".join(sorted(str(p.relative_to(SETUP)) for p in set(wanted.values()))))
        return

    import boto3

    s3 = boto3.client(
        "s3",
        endpoint_url=ENDPOINT,
        aws_access_key_id="test",
        aws_secret_access_key="test",
        region_name="us-west-2",
    )
    absent = sorted({str(p) for p in wanted.values() if not p.is_file()})
    if absent:
        sys.exit("Source files missing on disk:\n  " + "\n  ".join(absent))

    buckets = {b["Name"] for b in s3.list_buckets()["Buckets"]}
    print(f"Before: {len(buckets)} buckets")
    for bucket in sorted({b for b, _ in wanted} - buckets):
        s3.create_bucket(
            Bucket=bucket, CreateBucketConfiguration={"LocationConstraint": "us-west-2"}
        )
    uploaded = 0
    for bucket in sorted({b for b, _ in wanted}):
        have = existing_sizes(s3, bucket)
        for (b, key), path in wanted.items():
            if b == bucket and have.get(key) != path.stat().st_size:
                s3.upload_file(str(path), bucket, key)
                uploaded += 1

    bad = []
    for bucket in sorted({b for b, _ in wanted}):
        have = existing_sizes(s3, bucket)
        for (b, key), path in wanted.items():
            if b == bucket and have.get(key) != path.stat().st_size:
                bad.append(f"{bucket}/{key}")
    if bad:
        sys.exit("Missing or wrong size after reload:\n  " + "\n  ".join(bad))
    print(f"Uploaded {uploaded}. Verified {len(wanted)} objects in "
          f"{len({b for b, _ in wanted})} buckets.")


if __name__ == "__main__":
    main()
