import json
import os
import random
import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import boto3
import psycopg2
import requests

import itertools
import threading

INFERDEX_BASE_URL = os.environ.get("INFERDEX_BASE_URL", "https://inferdex.dev/v1").rstrip("/")
INFERDEX_PRIMARY_MODEL = os.environ.get("INFERDEX_PRIMARY_MODEL", "inferdex/muse-ember-1.1:free")
INFERDEX_FALLBACK_MODEL = os.environ.get("INFERDEX_FALLBACK_MODEL", "inferdex/muse-ember-1.1")
INFERDEX_KEYS = [k.strip() for k in os.environ.get("INFERDEX_API_KEYS", "").split(",") if k.strip()]

NVIDIA_BASE_URL = os.environ.get("NVIDIA_BASE_URL", "https://integrate.api.nvidia.com/v1").rstrip("/")
NVIDIA_PRIMARY_MODEL = os.environ.get("NVIDIA_PRIMARY_MODEL", "nvidia/nemotron-3.5-lightning-30b-a3b")
NVIDIA_FALLBACK_MODEL = os.environ.get("NVIDIA_FALLBACK_MODEL", "qwen/qwen4-35b-a3b")
NVIDIA_KEYS = [k.strip() for k in os.environ.get("NVIDIA_API_KEYS", "").split(",") if k.strip()]

META_BASE_URL = "https://api.meta.ai/v1"
META_MODEL = "muse-ember-1.1"
META_KEYS = [k.strip() for k in os.environ.get("META_API_KEYS", "").split(",") if k.strip()]

def _build_key_pool() -> list[tuple[str, str]]:
    """Combine Inferdex and NVIDIA keys (interleaved) into one pool; fall back to Meta only if both are empty."""
    pool: list[tuple[str, str]] = []
    if INFERDEX_KEYS or NVIDIA_KEYS:
        for i_k, n_k in itertools.zip_longest(INFERDEX_KEYS, NVIDIA_KEYS):
            if i_k:
                pool.append(("inferdex", i_k))
            if n_k:
                pool.append(("nvidia", n_k))
        return pool
    return [("meta", k) for k in META_KEYS]


# Combined pool: Inferdex (muse-ember-1.1) + NVIDIA NIM interleaved; Meta only if both are empty.
KEY_POOL: list[tuple[str, str]] = _build_key_pool()
MIN_KEY_INTERVAL = float(os.environ.get("MIN_KEY_INTERVAL", "1.5") or "1.5")  # ~40 RPM/key
WORKERS_PER_KEY = max(1, int(os.environ.get("WORKERS_PER_KEY", "2") or "2"))
_DEAD_KEYS: set[tuple[str, str]] = set()
_DEAD_LOCK = threading.Lock()
_KEY_RATE_LOCKS: dict[tuple[str, str], threading.Lock] = {}
_KEY_LAST_CALL: dict[tuple[str, str], float] = {}
_TLS = threading.local()

R2_ENDPOINT = f"https://{os.environ['R2_ACCOUNT_ID']}.r2.cloudflarestorage.com"
R2_AK = os.environ["R2_ACCESS_KEY_ID"]
R2_SK = os.environ["R2_SECRET_ACCESS_KEY"]
BUCKET = "renance"
DB_URL = os.environ["SUPABASE_DATABASE_URL"]
COURSE_FILTER = os.environ.get("COURSE_FILTER", "").strip().lower()
DRY_RUN = os.environ.get("DRY_RUN", "false").strip().lower() in ("1", "true", "yes")
LIMIT = int(os.environ.get("COURSE_LIMIT", "0") or "0")


def _get_session() -> requests.Session:
    sess = getattr(_TLS, "session", None)
    if sess is None:
        sess = requests.Session()
        adapter = requests.adapters.HTTPAdapter(pool_connections=16, pool_maxsize=16)
        sess.mount("https://", adapter)
        sess.mount("http://", adapter)
        _TLS.session = sess
    return sess


def _pace_key(entry: tuple[str, str]):
    lock = _KEY_RATE_LOCKS.setdefault(entry, threading.Lock())
    with lock:
        now = time.monotonic()
        last = _KEY_LAST_CALL.get(entry, 0.0)
        wait = MIN_KEY_INTERVAL - (now - last)
        if wait > 0:
            time.sleep(wait)
        _KEY_LAST_CALL[entry] = time.monotonic()


def get_s3():
    return boto3.client(
        "s3",
        endpoint_url=R2_ENDPOINT,
        aws_access_key_id=R2_AK,
        aws_secret_access_key=R2_SK,
        region_name="auto",
    )


def course_quiz_spec(code: str) -> tuple[int, int, int]:
    """Returns (mcq_count, fill_count, theory_count) for a university course."""
    c = re.sub(r"\s+", "", (code or "")).upper()
    if c.startswith("GST") or c.startswith("GNS"):
        return (15, 5, 0)
    m = re.search(r"(\d{3})\s*$", c)
    if m and int(m.group(1)[0]) >= 2:
        return (15, 0, 5)
    return (20, 0, 0)


def balance_mcq_options(mcqs: list[dict]) -> list[dict]:
    """Scatter correct answers evenly across A/B/C/D so they never cluster on one letter."""
    letters = ["A", "B", "C", "D"]
    targets = [letters[i % 4] for i in range(len(mcqs))]
    random.shuffle(targets)
    out = []
    for idx, q in enumerate(mcqs):
        opts = q.get("options")
        ans = str(q.get("answer") or "").strip().upper()
        if not isinstance(opts, dict) or len(opts) < 2 or ans not in opts:
            out.append(q)
            continue
        target_letter = targets[idx]
        if target_letter in opts and target_letter != ans:
            new_opts = dict(opts)
            new_opts[target_letter], new_opts[ans] = new_opts[ans], new_opts[target_letter]
            q = dict(q)
            q["options"] = {k: new_opts[k] for k in letters if k in new_opts}
            q["answer"] = target_letter
        out.append(q)
    return out


def _repair_json(s: str) -> str:
    s = re.sub(r'\\(?!["\\/bfnrtu])', r'\\\\', s)
    s = re.sub(r'\\u(?![0-9a-fA-F]{4})', r'\\\\u', s)
    s = re.sub(r",\s*([}\]])", r"\1", s)
    return s


def extract_json(text: str):
    text = text.strip()
    dec = json.JSONDecoder(strict=False)
    candidates = [text]
    m = re.search(r"```(?:json)?\s*([\s\S]*?)```", text)
    if m:
        candidates.insert(0, m.group(1).strip())
    first = text.find("{")
    if first != -1:
        candidates.append(text[first:])
    last_err = None
    for cand in candidates:
        for variant in (cand, _repair_json(cand)):
            try:
                obj, _ = dec.raw_decode(variant)
                return obj
            except Exception as e:
                last_err = e
    raise last_err or ValueError("No JSON found")


def generate_unit_quiz(api_entry: tuple[str, str], course: dict, uid: str, lesson: dict, spec: tuple[int, int, int]) -> tuple[str, dict]:
    mcq_n, fill_n, theory_n = spec
    summary = lesson.get("summary") or ""
    title = lesson.get("title") or uid
    notes_preview = "\n".join(
        f"- {n.get('heading', '')}: {str(n.get('body', ''))[:300]}"
        for n in (lesson.get("notes") or [])[:4]
        if isinstance(n, dict)
    )

    parts = [f"- {mcq_n} multiple-choice (`mcq`) questions with 4 options A, B, C, D"]
    if fill_n > 0:
        parts.append(f"- {fill_n} fill-in-the-gap (`fill`) questions with `_____` in the stem and concise exact `answer`")
    if theory_n > 0:
        parts.append(f"- {theory_n} essay/structured `theory` questions with a complete model `answer` / marking guide")
    spec_text = "\n".join(parts)

    prompt = f"""You are a Nigerian university examiner writing unit practice questions for:
Course: {course['code']} - {course['title']}
Unit: {title}
Summary: {summary}
Key Content:
{notes_preview}

Generate EXACTLY:
{spec_text}

STRICT RULES:
1. Scatter the correct `answer` letters evenly across A, B, C, and D (do NOT put most answers on A or B).
2. Every `mcq` must have `"type": "mcq"`, `"stem"`, `"options": {{"A": "...", "B": "...", "C": "...", "D": "..."}}`, `"answer": "A"|"B"|"C"|"D"`, `"explanation"`.
3. Every `fill` (if requested) must have `"type": "fill"`, `"stem"` (with `_____`), `"answer"`, `"explanation"`.
4. Every `theory` (if requested) must have `"type": "theory"`, `"stem"`, `"answer"` (model solution), `"explanation"`.
5. NEVER use em-dashes or en-dashes in prose; use commas, colons, or periods instead (keep math minus signs inside formulas untouched).

Output ONLY valid JSON:
{{
  "quiz": [ ... ],
  "theory": [ ... ]
}}"""

    last_err = None
    sess = _get_session()
    start_idx = KEY_POOL.index(api_entry) if api_entry in KEY_POOL else 0
    attempts = min(10, max(6, len(KEY_POOL)))
    for attempt in range(attempts):
        with _DEAD_LOCK:
            live = [e for e in KEY_POOL if e not in _DEAD_KEYS]
        if not live:
            raise RuntimeError("All API keys exhausted (401/402 circuit-breaker tripped)")
        entry = live[(start_idx + attempt) % len(live)]
        provider, key = entry
        _pace_key(entry)
        if provider == "inferdex":
            url = f"{INFERDEX_BASE_URL}/chat/completions"
            model = INFERDEX_PRIMARY_MODEL if attempt < 2 else INFERDEX_FALLBACK_MODEL
            payload = {
                "model": model,
                "messages": [{"role": "user", "content": prompt}],
                "max_tokens": 16384,
                "temperature": 0.4,
                "reasoning_effort": "low",
            }
        elif provider == "nvidia":
            url = f"{NVIDIA_BASE_URL}/chat/completions"
            model = NVIDIA_PRIMARY_MODEL if attempt < 2 else NVIDIA_FALLBACK_MODEL
            payload = {
                "model": model,
                "messages": [{"role": "user", "content": prompt}],
                "max_tokens": 16384,
                "temperature": 0.4,
                "chat_template_kwargs": {"enable_thinking": False},
            }
        else:
            url = f"{META_BASE_URL}/chat/completions"
            payload = {
                "model": META_MODEL,
                "messages": [{"role": "user", "content": prompt}],
                "max_tokens": 16384,
                "temperature": 0.4,
                "reasoning_effort": "low",
            }
        try:
            resp = sess.post(
                url,
                headers={"Authorization": f"Bearer {key}"},
                json=payload,
                timeout=120,
            )
            if resp.status_code in (401, 402):
                with _DEAD_LOCK:
                    _DEAD_KEYS.add(entry)
                last_err = RuntimeError(f"{provider} HTTP {resp.status_code} key disabled")
                continue
            if resp.status_code == 429:
                retry_after = resp.headers.get("Retry-After")
                wait = float(retry_after) if retry_after and retry_after.replace(".", "", 1).isdigit() else min(60.0, 3.0 * (1.5 ** attempt))
                time.sleep(min(wait, 60.0))
                last_err = RuntimeError(f"{provider} HTTP 429 rate limited")
                continue
            resp.raise_for_status()
            content = resp.json()["choices"][0]["message"].get("content") or ""
            parsed = extract_json(content)
            raw_quiz = parsed.get("quiz") or []
            raw_theory = parsed.get("theory") or []

            mcqs = [q for q in raw_quiz if isinstance(q, dict) and q.get("type", "mcq") != "fill"]
            fills = [q for q in raw_quiz if isinstance(q, dict) and q.get("type") == "fill"]
            mcqs = balance_mcq_options(mcqs)
            combined_quiz = mcqs + fills

            if len(combined_quiz) >= max(5, (mcq_n + fill_n) // 2):
                return uid, {"quiz": combined_quiz, "theory": raw_theory}
            raise RuntimeError(f"Insufficient quiz items ({len(combined_quiz)})")
        except Exception as e:
            last_err = e
            time.sleep(1.5 * (attempt + 1))
    raise RuntimeError(f"Failed quiz {uid}: {last_err}")


def load_ready_university_packs():
    offset = int(os.environ.get("COURSE_OFFSET", "0") or "0")
    only_zero = os.environ.get("ONLY_ZERO_MCQS", "true").strip().lower() not in ("0", "false", "no")
    with psycopg2.connect(DB_URL) as conn:
        with conn.cursor() as cur:
            sql = """
                SELECT cp.course_id, cp.code, cp.title, cp.r2_key
                FROM learn.course_packs cp
                WHERE cp.course_id NOT LIKE 'SEC-%'
                  AND cp.status = 'ready'
                  AND cp.r2_key <> ''
            """
            if only_zero:
                sql += " AND COALESCE(cp.mcqs, 0) = 0"
            sql += " ORDER BY cp.updated_at DESC, cp.code ASC;"
            cur.execute(sql)
            rows = cur.fetchall()
    out = []
    seen_keys = set()
    for cid, code, title, r2_key in rows:
        if r2_key in seen_keys:
            continue
        if COURSE_FILTER and COURSE_FILTER not in (code or "").lower() and COURSE_FILTER not in (title or "").lower():
            continue
        seen_keys.add(r2_key)
        out.append({"course_id": cid, "code": code, "title": title, "r2_key": r2_key})
    if offset > 0:
        out = out[offset:]
    if LIMIT > 0:
        out = out[:LIMIT]
    return out


def sync_pack_quiz_counts(r2_key: str, lessons: dict):
    total_mcqs = sum(len(rec.get("quiz") or rec.get("mcqs") or []) for rec in lessons.values() if isinstance(rec, dict))
    total_theory = sum(
        len(rec.get("theory_questions") or rec.get("theory") or [])
        for rec in lessons.values()
        if isinstance(rec, dict)
    )
    with psycopg2.connect(DB_URL) as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                UPDATE learn.course_packs
                SET mcqs = %s, theory = %s, updated_at = NOW()
                WHERE r2_key = %s;
                """,
                (total_mcqs, total_theory, r2_key),
            )
            conn.commit()


def main():
    s3 = get_s3()
    packs = load_ready_university_packs()
    inf_n = sum(1 for p, _ in KEY_POOL if p == "inferdex")
    nv_n = sum(1 for p, _ in KEY_POOL if p == "nvidia")
    meta_n = sum(1 for p, _ in KEY_POOL if p == "meta")
    print(
        f"Checking {len(packs)} ready university packs "
        f"(DRY_RUN={DRY_RUN}, LIMIT={LIMIT}, KEYS={len(KEY_POOL)} [inferdex={inf_n}, nvidia={nv_n}, meta={meta_n}])...",
        flush=True,
    )

    processed = 0
    for c_idx, meta in enumerate(packs, 1):
        try:
            raw = s3.get_object(Bucket=BUCKET, Key=meta["r2_key"])["Body"].read()
            pack = json.loads(raw)
        except Exception:
            continue
        lessons = pack.get("lessons") or {}
        if not isinstance(lessons, dict) or not lessons:
            continue

        spec = course_quiz_spec(meta["code"])
        _, _, want_theory = spec

        pending_units = []
        for uid, rec in lessons.items():
            if not isinstance(rec, dict):
                continue
            has_q = bool(rec.get("quiz") or rec.get("mcqs"))
            has_t = bool(rec.get("theory_questions") or rec.get("theory"))
            if not has_q or (want_theory > 0 and not has_t):
                pending_units.append((uid, rec))

        if not pending_units:
            # Pack already has quizzes in R2 — backfill DB counts so future runs skip it instantly.
            if not DRY_RUN:
                try:
                    sync_pack_quiz_counts(meta["r2_key"], lessons)
                except Exception:
                    pass
            continue

        processed += 1
        print(f"[{processed}/{len(packs)}] {meta['code']} ({meta['title']}): {len(pending_units)}/{len(lessons)} units need quiz (spec mcq={spec[0]}, fill={spec[1]}, theory={spec[2]})", flush=True)
        if DRY_RUN or not KEY_POOL:
            continue

        t0 = time.time()
        failed = []
        workers = max(1, len(KEY_POOL) * WORKERS_PER_KEY)
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futs = {
                pool.submit(generate_unit_quiz, KEY_POOL[i % len(KEY_POOL)], meta, uid, rec, spec): uid
                for i, (uid, rec) in enumerate(pending_units)
            }
            done_u = 0
            for fut in as_completed(futs):
                uid = futs[fut]
                try:
                    u_id, qres = fut.result()
                    lessons[u_id]["quiz"] = qres["quiz"]
                    if qres["theory"]:
                        lessons[u_id]["theory_questions"] = qres["theory"]
                        lessons[u_id]["theory"] = qres["theory"]
                    done_u += 1
                    if done_u % 15 == 0:
                        print(f"    ... {meta['code']}: {done_u}/{len(pending_units)} units done ({time.time()-t0:.0f}s)", flush=True)
                except Exception as e:
                    failed.append((uid, str(e)))

        # Second pass: retry any failed unit in parallel so we never silently skip missing quiz units
        if failed:
            retry_ids = [uid for uid, _ in failed]
            print(f"  Retrying {len(retry_ids)} failed quiz units for {meta['code']} in parallel (pass 2)...", flush=True)
            time.sleep(2.0)
            failed = []
            with ThreadPoolExecutor(max_workers=min(workers, len(retry_ids))) as pool:
                futs2 = {
                    pool.submit(generate_unit_quiz, KEY_POOL[(i + 3) % len(KEY_POOL)], meta, uid, lessons[uid], spec): uid
                    for i, uid in enumerate(retry_ids)
                }
                for fut in as_completed(futs2):
                    uid = futs2[fut]
                    try:
                        u_id, qres = fut.result()
                        lessons[u_id]["quiz"] = qres["quiz"]
                        if qres["theory"]:
                            lessons[u_id]["theory_questions"] = qres["theory"]
                            lessons[u_id]["theory"] = qres["theory"]
                    except Exception as e:
                        failed.append((uid, str(e)))

        # Third pass: final safety retry with cooldown so no unit is ever skipped
        if failed:
            retry_ids = [uid for uid, _ in failed]
            print(f"  Retrying {len(retry_ids)} remaining units for {meta['code']} (pass 3 final)...", flush=True)
            time.sleep(4.0)
            failed = []
            for i, uid in enumerate(retry_ids):
                try:
                    u_id, qres = generate_unit_quiz(KEY_POOL[(i + 7) % len(KEY_POOL)], meta, uid, lessons[uid], spec)
                    lessons[u_id]["quiz"] = qres["quiz"]
                    if qres["theory"]:
                        lessons[u_id]["theory_questions"] = qres["theory"]
                        lessons[u_id]["theory"] = qres["theory"]
                except Exception as e:
                    failed.append((uid, str(e)))

        if failed:
            print(f"  WARN {len(failed)} failed units for {meta['code']}: {failed[:3]}", flush=True)

        body = json.dumps(pack, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        s3.put_object(Bucket=BUCKET, Key=meta["r2_key"], Body=body, ContentType="application/json")
        sync_pack_quiz_counts(meta["r2_key"], lessons)
        print(f"  -> Updated {meta['r2_key']} + DB counts in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
