#!/usr/bin/env python3
"""
Bulk mirror verified Wikimedia Commons SVGs from `diagrams_taxonomy.json`
to Cloudflare R2 (`qimages/diagrams/<domain>/<slug>.svg`).

Features:
- Idempotent & resumable: loads existing `qimages/diagrams_manifest.json` from R2
  and skips already-mirrored slugs unless `--force` is set.
- Polite downloading with HTTP 429/503 exponential backoff and SVG validation.
- Periodic checkpoints: updates both `qimages/diagrams_manifest.json` (full
  attribution + metadata) and `qimages/diagrams_index.json` (compact AI search
  index for `[[DIAGRAM: ...]]` lookup during course generation).
- Safe `--dry-run`, `--domain`, and `--limit` flags.
"""

import argparse
import hashlib
import json
import os
import time
from pathlib import Path

import requests

from attach_diagrams import HEADERS, build_index_entries, get_s3


def download_asset(url: str, expected_mime: str, max_retries: int = 3) -> bytes | None:
    for attempt in range(max_retries):
        try:
            r = requests.get(url, headers=HEADERS, timeout=25)
            if r.status_code == 200:
                body = r.content
                if len(body) < 500 or len(body) > 5_000_000:
                    return None
                if expected_mime == "image/svg+xml":
                    head = body[:1024].decode("utf-8", errors="ignore").lower()
                    if "<svg" not in head and "<?xml" not in head:
                        return None
                return body
            if r.status_code in (429, 503):
                wait = 2.0 * (attempt + 1)
                time.sleep(wait)
                continue
            return None
        except Exception:
            time.sleep(1.5 * (attempt + 1))
    return None


def flush_indexes(s3, bucket: str, manifest: dict):
    s3.put_object(
        Bucket=bucket,
        Key="qimages/diagrams_manifest.json",
        Body=json.dumps(manifest, ensure_ascii=False, indent=2).encode("utf-8"),
        ContentType="application/json",
    )
    index_entries = build_index_entries(manifest)
    s3.put_object(
        Bucket=bucket,
        Key="qimages/diagrams_index.json",
        Body=json.dumps(index_entries, ensure_ascii=False, separators=(",", ":")).encode("utf-8"),
        ContentType="application/json",
    )


def main():
    parser = argparse.ArgumentParser(description="Bulk mirror diagrams_taxonomy.json SVGs to Cloudflare R2")
    parser.add_argument("--taxonomy", default="diagrams_taxonomy.json", help="Path to taxonomy JSON")
    parser.add_argument("--domain", default="", help="Optional single domain filter (e.g. biology)")
    parser.add_argument("--limit", type=int, default=0, help="Optional max diagrams to upload (0 = all)")
    parser.add_argument("--delay", type=float, default=0.35, help="Seconds between Wikimedia downloads")
    parser.add_argument("--checkpoint-every", type=int, default=50, help="Flush manifest/index to R2 every N uploads")
    parser.add_argument("--force", action="store_true", help="Re-upload slugs already in R2 manifest")
    parser.add_argument("--dry-run", action="store_true", help="Plan uploads without calling R2 or downloading")
    args = parser.parse_args()

    tax_path = Path(args.taxonomy)
    if not tax_path.exists():
        raise SystemExit(f"Taxonomy not found: {tax_path}")
    taxonomy: dict[str, dict] = json.loads(tax_path.read_text(encoding="utf-8"))

    targets = [
        (slug, meta)
        for slug, meta in sorted(taxonomy.items())
        if not args.domain or meta.get("domain") == args.domain
    ]
    print(f"Loaded {len(targets)} taxonomy entries (domain={args.domain or 'all'})", flush=True)

    if args.dry_run:
        sample = targets[: args.limit] if args.limit else targets
        for slug, meta in sample[:15]:
            ext = ".svg" if meta.get("mime", "image/svg+xml") == "image/svg+xml" else ".png"
            print(f"[DRY] qimages/diagrams/{meta.get('domain', 'general')}/{slug}{ext} <- {meta.get('title')}")
        print(f"Dry run complete: {len(sample)} diagrams would be processed.")
        return

    bucket = os.environ.get("R2_BUCKET", "renance")
    s3 = get_s3()
    try:
        manifest = json.loads(s3.get_object(Bucket=bucket, Key="qimages/diagrams_manifest.json")["Body"].read())
        print(f"Loaded existing R2 manifest: {len(manifest)} diagrams", flush=True)
    except Exception:
        manifest = {}
        print("Starting fresh R2 manifest", flush=True)

    uploaded = 0
    skipped = 0
    failed = 0
    pending_flush = 0
    seen_hashes = {v.get("sha256") for v in manifest.values() if v.get("sha256")}

    for slug, meta in targets:
        if args.limit and uploaded >= args.limit:
            break
        if not args.force and slug in manifest:
            skipped += 1
            continue

        mime = meta.get("mime", "image/svg+xml")
        ext = ".svg" if mime == "image/svg+xml" else (".png" if mime == "image/png" else ".jpg")
        domain = meta.get("domain", "general")
        url = meta.get("url", "")
        if not url:
            failed += 1
            continue

        data = download_asset(url, mime)
        if not data:
            failed += 1
            print(f"[FAIL] {slug} ({url})", flush=True)
            time.sleep(max(args.delay, 0.1))
            continue

        digest = hashlib.sha256(data).hexdigest()[:16]
        if not args.force and digest in seen_hashes:
            skipped += 1
            continue

        r2_key = f"qimages/diagrams/{domain}/{slug}{ext}"
        s3.put_object(
            Bucket=bucket,
            Key=r2_key,
            Body=data,
            ContentType=mime,
            CacheControl="public, max-age=31536000, immutable",
        )
        entry = {
            "path": f"/{r2_key}",
            "domain": domain,
            "subjects": meta.get("subjects", []),
            "keywords": meta.get("keywords", []),
            "title": meta.get("title", ""),
            "license": meta.get("license", "CC"),
            "artist": meta.get("artist", "Wikimedia Commons"),
            "source_page": meta.get("source_page", ""),
            "mime": mime,
            "bytes": len(data),
            "sha256": digest,
        }
        if meta.get("is_numbered"):
            entry["is_numbered"] = True
        if meta.get("legend"):
            entry["legend"] = meta["legend"]

        manifest[slug] = entry
        seen_hashes.add(digest)
        uploaded += 1
        pending_flush += 1

        if uploaded % 25 == 0:
            print(f"[PROG] uploaded={uploaded} skipped={skipped} failed={failed} total_manifest={len(manifest)}", flush=True)
        if pending_flush >= args.checkpoint_every:
            flush_indexes(s3, bucket, manifest)
            pending_flush = 0
            print(f"[SAVE] Flushed manifest & index ({len(manifest)} entries)", flush=True)

        time.sleep(max(args.delay, 0.1))

    if pending_flush > 0:
        flush_indexes(s3, bucket, manifest)
        print(f"[SAVE] Final flush ({len(manifest)} entries)", flush=True)

    print(f"Done: uploaded={uploaded}, skipped={skipped}, failed={failed}, total_manifest={len(manifest)}", flush=True)


if __name__ == "__main__":
    main()
