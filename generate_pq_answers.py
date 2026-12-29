import itertools
import json
import os
import re
import tarfile
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import boto3
import requests

INFERDEX_BASE_URL = os.environ.get("INFERDEX_BASE_URL", "https://inferdex.dev/v1").rstrip("/")
INFERDEX_PRIMARY_MODEL = os.environ.get("INFERDEX_PRIMARY_MODEL", "inferdex/muse-ember-1.1:free")
INFERDEX_FALLBACK_MODEL = os.environ.get("INFERDEX_FALLBACK_MODEL", "inferdex/muse-ember-1.1")
INFERDEX_KEYS = [k.strip() for k in os.environ.get("INFERDEX_API_KEYS", "").split(",") if k.strip()]

NVIDIA_BASE_URL = os.environ.get("NVIDIA_BASE_URL", "https://integrate.api.nvidia.com/v1").rstrip("/")
NVIDIA_PRIMARY_MODEL = os.environ.get("NVIDIA_PRIMARY_MODEL", "nvidia/nemotron-3.5-lightning-30b-a3b")
NVIDIA_FALLBACK_MODEL = os.environ.get("NVIDIA_FALLBACK_MODEL", "qwen/qwen4-35b-a3b")
NVIDIA_KEYS = [k.strip() for k in os.environ.get("NVIDIA_API_KEYS", "").split(",") if k.strip()]


def _build_key_pool() -> list[tuple[str, str]]:
    pool: list[tuple[str, str]] = []
    for i_k, n_k in itertools.zip_longest(INFERDEX_KEYS, NVIDIA_KEYS):
        if i_k:
            pool.append(("inferdex", i_k))
        if n_k:
            pool.append(("nvidia", n_k))
    return pool


KEY_POOL = _build_key_pool()
MIN_KEY_INTERVAL = float(os.environ.get("MIN_KEY_INTERVAL", "2.2") or "2.2")
MAX_QUESTIONS = int(os.environ.get("MAX_QUESTIONS", "0") or "0")
WORKERS = int(os.environ.get("WORKERS", "6") or "6")
SAVE_EVERY = int(os.environ.get("SAVE_EVERY", "200") or "200")
MODE = os.environ.get("MODE", "all").strip().lower()  # theory | objective | all

R2_ENDPOINT = f"https://{os.environ['R2_ACCOUNT_ID']}.r2.cloudflarestorage.com"
R2_AK = os.environ["R2_ACCESS_KEY_ID"]
R2_SK = os.environ["R2_SECRET_ACCESS_KEY"]
BUCKET = os.environ.get("R2_BUCKET", "renance")
ARCHIVE_KEY = "past-questions/All_tertiary_Q.tar.gz"

_KEY_IDX = itertools.count()
_KEY_IDX_LOCK = threading.Lock()
_KEY_LOCKS: dict[tuple[str, str], threading.Lock] = {}
_KEY_LAST: dict[tuple[str, str], float] = {}
_TLS = threading.local()


def _session() -> requests.Session:
    s = getattr(_TLS, "session", None)
    if s is None:
        s = requests.Session()
        _TLS.session = s
    return s


def _next_key() -> tuple[str, str]:
    with _KEY_IDX_LOCK:
        idx = next(_KEY_IDX)
    return KEY_POOL[idx % len(KEY_POOL)]


def _pace(entry: tuple[str, str]):
    lock = _KEY_LOCKS.setdefault(entry, threading.Lock())
    with lock:
        now = time.monotonic()
        wait = MIN_KEY_INTERVAL - (now - _KEY_LAST.get(entry, 0.0))
        if wait > 0:
            time.sleep(wait)
        _KEY_LAST[entry] = time.monotonic()


def _call_llm(prompt: str, max_tokens: int = 700) -> str:
    last_err = None
    for attempt in range(8):
        provider, key = _next_key()
        _pace((provider, key))
        if provider == "inferdex":
            url = f"{INFERDEX_BASE_URL}/chat/completions"
            models = [INFERDEX_PRIMARY_MODEL, INFERDEX_FALLBACK_MODEL]
        else:
            url = f"{NVIDIA_BASE_URL}/chat/completions"
            models = [NVIDIA_PRIMARY_MODEL, NVIDIA_FALLBACK_MODEL]
        model = models[0] if attempt < 4 else models[1]
        try:
            r = _session().post(
                url,
                headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
                json={
                    "model": model,
                    "messages": [
                        {"role": "system", "content": "You are a concise university examiner. Return ONLY valid JSON with no markdown fences."},
                        {"role": "user", "content": prompt},
                    ],
                    "temperature": 0.2,
                    "max_tokens": max_tokens,
                },
                timeout=90,
            )
            if r.status_code == 429:
                time.sleep(min(60, 3 * (attempt + 1)))
                continue
            r.raise_for_status()
            data = r.json()
            text = (data["choices"][0]["message"]["content"] or "").strip()
            if text:
                return text
        except Exception as e:
            last_err = e
            time.sleep(min(30, 2 * (attempt + 1)))
    raise RuntimeError(f"LLM failed after retries: {last_err}")


def _extract_json(text: str) -> dict | None:
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text.strip(), flags=re.I)
    m = re.search(r"\{.*\}", text, flags=re.S)
    if not m:
        return None
    raw = m.group(0)
    try:
        return json.loads(raw)
    except Exception:
        # Attempt simple trailing-comma / control-char cleanup
        raw = re.sub(r",\s*([}\]])", r"\1", raw)
        try:
            return json.loads(raw)
        except Exception:
            return None


def _process_question(item: tuple[str, int, dict]) -> tuple[str, int, dict | None]:
    fname, idx, q = item
    is_obj = bool(q.get("options"))
    stem = str(q.get("stem") or "").strip()
    if not stem:
        return fname, idx, None

    if is_obj:
        opts = q.get("options") or {}
        ans = str(q.get("answer") or q.get("correct_answer") or q.get("correct") or "").strip().upper()
        need_ans = ans not in opts
        opts_str = "\n".join(f"{k}: {v}" for k, v in opts.items())
        if need_ans:
            prompt = (
                f"Course file: {fname}\nQuestion:\n{stem}\n\nOptions:\n{opts_str}\n\n"
                'Return JSON: {"answer": "A", "explanation": "Clear 2-3 sentence explanation."}'
            )
        else:
            prompt = (
                f"Course file: {fname}\nQuestion:\n{stem}\n\nOptions:\n{opts_str}\nCorrect option: {ans}\n\n"
                'Return JSON: {"explanation": "Clear 2-3 sentence explanation of why this option is correct."}'
            )
        res = _extract_json(_call_llm(prompt, max_tokens=350))
        if not res:
            return fname, idx, None
        patch = {}
        if need_ans:
            cand = str(res.get("answer") or "").strip().upper()[:1]
            if cand in opts:
                patch["answer"] = cand
        exp = str(res.get("explanation") or "").strip()
        if exp:
            patch["explanation"] = exp
        return fname, idx, (patch or None)
    else:
        prompt = (
            f"Course file: {fname}\nTheory Exam Question:\n{stem}\n\n"
            'Write a concise, accurate university-level model answer and marking guide.\n'
            'Return JSON: {"answer": "Structured model answer.", "explanation": "Key points examiners award marks for."}'
        )
        res = _extract_json(_call_llm(prompt, max_tokens=650))
        if not res:
            return fname, idx, None
        ans = str(res.get("answer") or "").strip()
        exp = str(res.get("explanation") or "").strip()
        patch = {}
        if ans:
            patch["answer"] = ans
        if exp:
            patch["explanation"] = exp
        return fname, idx, (patch or None)


def _upload_archive(s3, extract_dir: str, out_tar: str):
    with tarfile.open(out_tar, "w:gz") as tf:
        tf.add(os.path.join(extract_dir, "All_tertiary_Q"), arcname="All_tertiary_Q")
    s3.upload_file(out_tar, BUCKET, ARCHIVE_KEY)
    size_mb = os.path.getsize(out_tar) / (1024 * 1024)
    print(f"Uploaded {ARCHIVE_KEY} ({size_mb:.2f} MB)", flush=True)


def main():
    if not KEY_POOL:
        raise SystemExit("No INFERDEX_API_KEYS or NVIDIA_API_KEYS set.")
    print(f"Key pool size: {len(KEY_POOL)} (inferdex={len(INFERDEX_KEYS)}, nvidia={len(NVIDIA_KEYS)})", flush=True)
    s3 = boto3.client(
        "s3",
        endpoint_url=R2_ENDPOINT,
        aws_access_key_id=R2_AK,
        aws_secret_access_key=R2_SK,
        region_name="auto",
    )

    with tempfile.TemporaryDirectory() as tmp:
        in_tar = os.path.join(tmp, "in.tar.gz")
        out_tar = os.path.join(tmp, "out.tar.gz")
        extract_dir = os.path.join(tmp, "extracted")
        os.makedirs(extract_dir, exist_ok=True)
        print(f"Downloading {ARCHIVE_KEY}...", flush=True)
        s3.download_file(BUCKET, ARCHIVE_KEY, in_tar)
        with tarfile.open(in_tar, "r:gz") as tf:
            tf.extractall(extract_dir)

        root = os.path.join(extract_dir, "All_tertiary_Q")
        file_data: dict[str, dict] = {}
        tasks: list[tuple[str, int, dict]] = []

        for dirpath, _, filenames in os.walk(root):
            for fn in sorted(filenames):
                if not fn.endswith(".json") or fn == "_sources.json":
                    continue
                full = os.path.join(dirpath, fn)
                rel = os.path.relpath(full, root)
                with open(full, "r", encoding="utf-8") as f:
                    data = json.load(f)
                qs = data.get("questions", []) if isinstance(data, dict) else (data if isinstance(data, list) else [])
                file_data[rel] = data
                for i, q in enumerate(qs):
                    if not isinstance(q, dict):
                        continue
                    is_obj = bool(q.get("options"))
                    if MODE == "theory" and is_obj:
                        continue
                    if MODE == "objective" and not is_obj:
                        continue
                    ans = q.get("answer") or q.get("correct_answer") or q.get("correct")
                    exp = q.get("explanation") or q.get("solution") or q.get("marking_guide")
                    if ans in (None, "", []) or exp in (None, "", []):
                        tasks.append((rel, i, q))

        # Prioritize theory questions first
        tasks.sort(key=lambda t: (1 if t[2].get("options") else 0, t[0], t[1]))
        if MAX_QUESTIONS > 0:
            tasks = tasks[:MAX_QUESTIONS]
        print(f"Found {len(tasks)} questions to fill (mode={MODE})", flush=True)
        if not tasks:
            return

        updated = 0
        failed = 0
        dirty_files: set[str] = set()

        def flush_dirty():
            for rel in list(dirty_files):
                full = os.path.join(root, rel)
                with open(full, "w", encoding="utf-8") as f:
                    json.dump(file_data[rel], f, ensure_ascii=False, indent=2)
                dirty_files.discard(rel)

        with ThreadPoolExecutor(max_workers=WORKERS) as ex:
            futs = [ex.submit(_process_question, t) for t in tasks]
            for n, fut in enumerate(as_completed(futs), 1):
                try:
                    rel, idx, patch = fut.result()
                    if patch:
                        data = file_data[rel]
                        qs = data.get("questions", []) if isinstance(data, dict) else data
                        qs[idx].update(patch)
                        dirty_files.add(rel)
                        updated += 1
                    else:
                        failed += 1
                except Exception as e:
                    failed += 1
                    print(f"Error [{n}/{len(tasks)}]: {e}", flush=True)
                if n % 25 == 0 or n == len(tasks):
                    print(f"Progress {n}/{len(tasks)}: updated={updated}, failed={failed}", flush=True)
                if SAVE_EVERY > 0 and updated > 0 and updated % SAVE_EVERY == 0 and dirty_files:
                    flush_dirty()
                    _upload_archive(s3, extract_dir, out_tar)

        if dirty_files:
            flush_dirty()
            _upload_archive(s3, extract_dir, out_tar)
        print(f"DONE: updated={updated}, failed={failed}, total={len(tasks)}", flush=True)


if __name__ == "__main__":
    main()
