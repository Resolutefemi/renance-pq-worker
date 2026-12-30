#!/usr/bin/env python3
"""
Batch-generate crisp pure black-and-white vector SVG diagrams for all tertiary
past questions that contain bracketed [Fig. ...] / [Figure ...] descriptions.

- Reads past-questions/All_tertiary_Q.tar.gz from R2.
- Uses a key-rotated Inferdex + NVIDIA pool (supports reasoning_content fallback).
- Uploads each SVG to R2 at qimages/svg_<hash>.svg (ContentType: image/svg+xml).
- Updates q["image"] to "/qimages/svg_<hash>.svg" (preserving prior scan in q["source_scan"]).
- Checkpoints updated All_tertiary_Q.tar.gz back to R2 every SAVE_EVERY SVGs.
"""
import concurrent.futures
import hashlib
import io
import itertools
import json
import os
import re
import tarfile
import threading
import time
import boto3
import requests

R2_BUCKET = os.environ.get("R2_BUCKET", "renance-content")
PACK_KEY = os.environ.get("PACK_KEY", "past-questions/All_tertiary_Q.tar.gz")
INFERDEX_BASE_URL = os.environ.get("INFERDEX_BASE_URL", "https://inferdex.dev/v1").rstrip("/")
INFERDEX_PRIMARY_MODEL = os.environ.get("INFERDEX_PRIMARY_MODEL", "inferdex/muse-ember-1.1:free")
INFERDEX_FALLBACK_MODEL = os.environ.get("INFERDEX_FALLBACK_MODEL", "inferdex/muse-ember-1.1")
INFERDEX_KEYS = [k.strip() for k in os.environ.get("INFERDEX_API_KEYS", "").split(",") if k.strip()]

NVIDIA_BASE_URL = os.environ.get("NVIDIA_BASE_URL", "https://integrate.api.nvidia.com/v1").rstrip("/")
NVIDIA_PRIMARY_MODEL = os.environ.get("NVIDIA_PRIMARY_MODEL", "nvidia/nemotron-3.5-lightning-30b-a3b")
NVIDIA_FALLBACK_MODEL = os.environ.get("NVIDIA_FALLBACK_MODEL", "qwen/qwen4-35b-a3b")
NVIDIA_KEYS = [k.strip() for k in os.environ.get("NVIDIA_API_KEYS", "").split(",") if k.strip()]

WORKERS = int(os.environ.get("WORKERS", "6"))
MAX_DIAGRAMS = int(os.environ.get("MAX_DIAGRAMS", "0"))
SAVE_EVERY = int(os.environ.get("SAVE_EVERY", "50"))

FIG_PAT = re.compile(r"\[((?:Fig(?:ure)?\.?\s*[^]]{15,}))\]", re.I)

KEY_POOL = []
for i_k, n_k in itertools.zip_longest(INFERDEX_KEYS, NVIDIA_KEYS):
    if i_k:
        KEY_POOL.append(("inferdex", i_k))
    if n_k:
        KEY_POOL.append(("nvidia", n_k))

_rr_idx = 0
_rr_lock = threading.Lock()


def next_key():
    global _rr_idx
    with _rr_lock:
        item = KEY_POOL[_rr_idx % len(KEY_POOL)]
        _rr_idx += 1
        return item


def get_s3():
    acct = os.environ["R2_ACCOUNT_ID"]
    return boto3.client(
        "s3",
        endpoint_url=f"https://{acct}.r2.cloudflarestorage.com",
        aws_access_key_id=os.environ["R2_ACCESS_KEY_ID"],
        aws_secret_access_key=os.environ["R2_SECRET_ACCESS_KEY"],
        region_name="auto",
    )


def call_llm_svg(desc: str, stem: str) -> str:
    prompt = (
        "You are an expert technical textbook illustrator. "
        "Output ONLY a clean, crisp, pure black-and-white vector SVG diagram "
        "(white background, #000 strokes, no colors, no markdown fences, no commentary). "
        'Use viewBox="0 0 360 220" width="360" height="220" '
        'font-family="Times New Roman, serif" font-size="11". '
        "Draw standard engineering/science exam symbols clearly with non-overlapping labels.\n\n"
        f"Diagram description: {desc}\n"
        f"Question context: {stem[:360]}"
    )
    last_err = None
    for attempt in range(8):
        provider, key = next_key()
        if provider == "inferdex":
            url = f"{INFERDEX_BASE_URL}/chat/completions"
            model = INFERDEX_PRIMARY_MODEL if attempt < 4 else INFERDEX_FALLBACK_MODEL
        else:
            url = f"{NVIDIA_BASE_URL}/chat/completions"
            model = NVIDIA_PRIMARY_MODEL if attempt < 4 else NVIDIA_FALLBACK_MODEL
        try:
            resp = requests.post(
                url,
                headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
                json={
                    "model": model,
                    "messages": [{"role": "user", "content": prompt}],
                    "temperature": 0.2,
                    "max_tokens": 4000,
                },
                timeout=90,
            )
            if resp.status_code == 429:
                time.sleep(1.5 + attempt * 0.8)
                continue
            if resp.status_code >= 400:
                last_err = f"{provider} HTTP {resp.status_code}"
                continue
            msg = resp.json()["choices"][0]["message"]
            txt = (msg.get("content") or msg.get("reasoning_content") or "").strip()
            m = re.search(r"<svg[\s\S]*?</svg>", txt, re.I)
            if m:
                return m.group(0)
            last_err = f"{provider} returned no <svg>"
        except Exception as e:
            last_err = f"{provider} {e}"
            time.sleep(1.0)
    raise RuntimeError(f"SVG generation failed: {last_err}")


def save_tar_to_r2(s3, files: dict[str, dict]):
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tf:
        for name, data in files.items():
            raw = json.dumps(data, ensure_ascii=False).encode("utf-8")
            ti = tarfile.TarInfo(name=name)
            ti.size = len(raw)
            tf.addfile(ti, io.BytesIO(raw))
    buf.seek(0)
    s3.put_object(Bucket=R2_BUCKET, Key=PACK_KEY, Body=buf.getvalue(), ContentType="application/gzip")
    print(f"Checkpoint saved to R2: {PACK_KEY} ({len(buf.getvalue()) / 1e6:.2f} MB)", flush=True)


def main():
    if not KEY_POOL:
        raise SystemExit("No INFERDEX_API_KEYS or NVIDIA_API_KEYS set.")
    print(f"Key pool size: {len(KEY_POOL)} (inferdex={len(INFERDEX_KEYS)}, nvidia={len(NVIDIA_KEYS)})", flush=True)

    s3 = get_s3()
    print(f"Downloading {PACK_KEY} from {R2_BUCKET}...", flush=True)
    raw_tar = s3.get_object(Bucket=R2_BUCKET, Key=PACK_KEY)["Body"].read()

    files: dict[str, dict] = {}
    tasks = []
    with tarfile.open(fileobj=io.BytesIO(raw_tar), mode="r:gz") as tf:
        for m in tf.getmembers():
            if not (m.isfile() and m.name.endswith(".json")):
                continue
            data = json.load(tf.extractfile(m))
            files[m.name] = data
            qs = data if isinstance(data, list) else data.get("questions", [])
            if not isinstance(qs, list):
                continue
            for qi, q in enumerate(qs):
                if not isinstance(q, dict):
                    continue
                img = str(q.get("image") or "")
                if img.startswith("/qimages/svg_"):
                    continue  # already generated
                stem = str(q.get("question") or q.get("stem") or "")
                match = FIG_PAT.search(stem)
                if not match:
                    continue
                desc = match.group(1).strip()
                if "not printed" in desc.lower() or "missing" in desc.lower():
                    continue
                tasks.append((m.name, qi, desc, stem))

    if MAX_DIAGRAMS > 0:
        tasks = tasks[:MAX_DIAGRAMS]
    print(f"Found {len(tasks)} questions needing generated B&W SVG diagrams.", flush=True)
    if not tasks:
        return

    done = 0
    failed = 0
    save_lock = threading.Lock()

    def work(item):
        fname, qi, desc, stem = item
        svg = call_llm_svg(desc, stem)
        digest = hashlib.sha1(f"{fname}:{qi}:{desc}".encode("utf-8")).hexdigest()[:12]
        r2_key = f"qimages/svg_{digest}.svg"
        s3.put_object(
            Bucket=R2_BUCKET,
            Key=r2_key,
            Body=svg.encode("utf-8"),
            ContentType="image/svg+xml",
            CacheControl="public, max-age=31536000, immutable",
        )
        return fname, qi, f"/{r2_key}"

    with concurrent.futures.ThreadPoolExecutor(max_workers=WORKERS) as ex:
        futs = [ex.submit(work, t) for t in tasks]
        for fut in concurrent.futures.as_completed(futs):
            try:
                fname, qi, img_url = fut.result()
                qs = files[fname] if isinstance(files[fname], list) else files[fname]["questions"]
                q = qs[qi]
                if q.get("image") and not str(q["image"]).startswith("/qimages/svg_"):
                    q["source_scan"] = q["image"]
                q["image"] = img_url
                done += 1
                if done % 10 == 0 or done == len(tasks):
                    print(f"Progress: {done}/{len(tasks)} generated (failed={failed})", flush=True)
                if done % SAVE_EVERY == 0:
                    with save_lock:
                        save_tar_to_r2(s3, files)
            except Exception as e:
                failed += 1
                print(f"WARN failed item: {e}", flush=True)

    save_tar_to_r2(s3, files)
    print(f"DONE: {done} SVGs generated, {failed} failed.", flush=True)


if __name__ == "__main__":
    main()
