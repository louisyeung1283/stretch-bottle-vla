#!/usr/bin/env python3
from __future__ import annotations

import argparse
import os
from pathlib import Path
from huggingface_hub import HfApi


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--file", type=Path, required=True)
    p.add_argument("--repo", type=str, required=True)
    args = p.parse_args()

    token = os.environ.get("HF_TOKEN")
    api = HfApi(token=token)
    api.create_repo(repo_id=args.repo, repo_type="dataset", private=True, exist_ok=True)
    api.upload_file(
        path_or_fileobj=str(args.file),
        path_in_repo=args.file.name,
        repo_id=args.repo,
        repo_type="dataset",
    )
    ok = api.file_exists(repo_id=args.repo, filename=args.file.name, repo_type="dataset")
    print(f"HF_UPLOAD_VERIFIED: repo={args.repo} file={args.file.name} exists={ok} size_mb={args.file.stat().st_size/1048576:.2f}", flush=True)
    assert ok


if __name__ == "__main__":
    main()
