import itertools
import json
import os
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import boto3
import psycopg2
import requests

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
MIN_KEY_INTERVAL = float(os.environ.get("MIN_KEY_INTERVAL", "2.2") or "2.2")  # ~27 RPM/key

R2_ENDPOINT = f"https://{os.environ['R2_ACCOUNT_ID']}.r2.cloudflarestorage.com"
R2_AK = os.environ["R2_ACCESS_KEY_ID"]
R2_SK = os.environ["R2_SECRET_ACCESS_KEY"]
BUCKET = "renance"
DB_URL = os.environ["SUPABASE_DATABASE_URL"]
COURSE_FILTER = os.environ.get("COURSE_FILTER", "").strip().lower()
DRY_RUN = os.environ.get("DRY_RUN", "false").strip().lower() in ("1", "true", "yes")
GAP_FILL_ONLY = os.environ.get("GAP_FILL_ONLY", "false").strip().lower() in ("1", "true", "yes")
LIMIT = int(os.environ.get("COURSE_LIMIT", "0") or "0")
OFFSET = int(os.environ.get("COURSE_OFFSET", "0") or "0")
SEMESTER = os.environ.get("SEMESTER", "1st").strip().lower() or "1st"


def get_s3():
    return boto3.client(
        "s3",
        endpoint_url=R2_ENDPOINT,
        aws_access_key_id=R2_AK,
        aws_secret_access_key=R2_SK,
        region_name="auto",
    )


def norm_title_key(title: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", (title or "").lower())


def load_existing_r2_course_keys(s3) -> dict[str, str]:
    """Map normalized course title -> existing R2 key to prevent case/hyphen duplicates."""
    existing = {}
    paginator = s3.get_paginator("list_objects_v2")
    for page in paginator.paginate(Bucket=BUCKET, Prefix="courses/"):
        for obj in page.get("Contents", []):
            key = obj["Key"]
            if not key.endswith(".json"):
                continue
            name = key[len("courses/"):-len(".json")]
            nk = norm_title_key(name)
            if nk and nk not in existing:
                existing[nk] = key
    return existing


JUNK_TITLE_RE = re.compile(
    r"^(?:this\s+is|this\s+must|was\s+failed|is\s+given|and\s+is|indicate\s+that|he/she|students\s+must|it\s+will\s+not|same\s+description|prerequisite|note:|see\s+above)",
    re.IGNORECASE,
)


def is_clean_title(title: str) -> bool:
    t = (title or "").strip()
    if len(t) < 4 or len(t) > 120:
        return False
    # Reject lowercase sentence fragments scraped from PDF handbooks
    if t[0].islower():
        return False
    if JUNK_TITLE_RE.search(t):
        return False
    if "he/she" in t.lower() or "core courses," in t.lower() or "elective course" in t.lower():
        return False
    if "same description as" in t.lower() or "intended to be taught" in t.lower():
        return False
    return True


ALLOWED_LEVELS = {"100 level", "200 level", "300 level", "400 level", "500 level"}


def is_allowed_level(level: str, code: str) -> bool:
    """Strictly allow 100L-500L undergraduate courses; never 600L/700L+ postgraduate."""
    lvl = (level or "").strip().lower()
    if lvl not in ALLOWED_LEVELS:
        return False
    m = re.search(r"(\d{3})\s*$", (code or "").strip())
    if m and int(m.group(1)) >= 600:
        return False
    return True


def is_first_semester_code(code: str) -> bool:
    """Nigerian university convention: odd trailing digit in course code = 1st semester (e.g. MTH 101, PHY 103)."""
    m = re.search(r"(\d{3})\s*$", (code or "").strip())
    if not m:
        return False
    return int(m.group(1)[-1]) % 2 == 1


def matches_semester(code: str) -> bool:
    if SEMESTER in ("all", "both", "*"):
        return True
    if SEMESTER in ("2", "2nd", "second"):
        m = re.search(r"(\d{3})\s*$", (code or "").strip())
        return bool(m) and int(m.group(1)[-1]) % 2 == 0
    return is_first_semester_code(code)


def load_pending_first_semester_courses():
    with psycopg2.connect(DB_URL) as conn:
        with conn.cursor() as cur:
            cur.execute("""
                SELECT c.course_id, c.code, c.title, c.level, COALESCE(c.dept_id, '')
                FROM learn.courses c
                WHERE c.course_id NOT LIKE 'SEC-%'
                  AND c.level IN ('100 Level', '200 Level', '300 Level', '400 Level', '500 Level')
                  AND NOT EXISTS (
                      SELECT 1 FROM learn.course_packs cp
                      WHERE cp.course_id = c.course_id AND cp.status = 'ready'
                  )
                ORDER BY c.level ASC, c.code ASC, c.course_id ASC;
            """)
            rows = cur.fetchall()

            candidates = []
            seen_codes = set()
            for cid, code, title, level, dept_id in rows:
                if not is_allowed_level(level, code):
                    continue
                if not matches_semester(code):
                    continue
                if not is_clean_title(title):
                    continue
                if COURSE_FILTER and COURSE_FILTER not in (code or "").lower() and COURSE_FILTER not in (title or "").lower():
                    continue
                norm_code = re.sub(r"\s+", "", (code or "")).upper()
                if norm_code and norm_code in seen_codes:
                    continue
                if norm_code:
                    seen_codes.add(norm_code)
                candidates.append((cid, code, title, level, dept_id))

            cids = [c[0] for c in candidates]
            sec_by_course: dict[str, dict] = {}
            units_by_course: dict[str, list] = {}
            if cids:
                cur.execute(
                    "SELECT course_id, section, title FROM learn.course_sections WHERE course_id = ANY(%s) ORDER BY course_id, section;",
                    (cids,),
                )
                for cid, sec, stitle in cur.fetchall():
                    sec_by_course.setdefault(cid, {})[sec] = stitle

                cur.execute(
                    "SELECT course_id, unit_id, section, title FROM learn.units WHERE course_id = ANY(%s) ORDER BY course_id, section, seq;",
                    (cids,),
                )
                for cid, uid, sec, utitle in cur.fetchall():
                    sec_map = sec_by_course.get(cid, {})
                    units_by_course.setdefault(cid, []).append({
                        "unit_id": uid,
                        "section": sec,
                        "section_title": sec_map.get(sec, f"Section {sec}"),
                        "title": utitle,
                    })

            courses = []
            for cid, code, title, level, dept_id in candidates:
                units = units_by_course.get(cid)
                if units:
                    courses.append({
                        "course_id": cid,
                        "code": code,
                        "title": title,
                        "level": level,
                        "dept_id": dept_id,
                        "units": units,
                    })
    if OFFSET > 0:
        courses = courses[OFFSET:]
    if LIMIT > 0:
        courses = courses[:LIMIT]
    return courses


def load_partial_courses_for_gap_fill():
    """Load ready non-SEC courses where DB units < learn.units count so we can fill ONLY missing units."""
    with psycopg2.connect(DB_URL) as conn:
        with conn.cursor() as cur:
            cur.execute("""
                WITH unit_counts AS (
                    SELECT course_id, COUNT(*) AS db_units
                    FROM learn.units
                    GROUP BY course_id
                )
                SELECT cp.course_id, cp.code, cp.title, COALESCE(c.level, ''), COALESCE(c.dept_id, ''), cp.r2_key,
                       COALESCE(cp.units, 0), uc.db_units
                FROM learn.course_packs cp
                JOIN unit_counts uc ON uc.course_id = cp.course_id
                LEFT JOIN learn.courses c ON c.course_id = cp.course_id
                WHERE cp.course_id NOT LIKE 'SEC-%'
                  AND cp.status = 'ready'
                  AND cp.r2_key <> ''
                  AND COALESCE(cp.units, 0) < uc.db_units
                ORDER BY (CASE WHEN COALESCE(cp.units, 0) > 0 THEN 0 ELSE 1 END) ASC,
                         (uc.db_units - COALESCE(cp.units, 0)) DESC,
                         cp.code ASC;
            """)
            rows = cur.fetchall()

            candidates = []
            for cid, code, title, level, dept_id, r2_key, cp_units, db_units in rows:
                if COURSE_FILTER and COURSE_FILTER not in (code or "").lower() and COURSE_FILTER not in (title or "").lower():
                    continue
                candidates.append((cid, code, title, level, dept_id, r2_key, cp_units, db_units))

            cids = [c[0] for c in candidates]
            sec_by_course: dict[str, dict] = {}
            units_by_course: dict[str, list] = {}
            if cids:
                cur.execute(
                    "SELECT course_id, section, title FROM learn.course_sections WHERE course_id = ANY(%s) ORDER BY course_id, section;",
                    (cids,),
                )
                for cid, sec, stitle in cur.fetchall():
                    sec_by_course.setdefault(cid, {})[sec] = stitle

                cur.execute(
                    "SELECT course_id, unit_id, section, title FROM learn.units WHERE course_id = ANY(%s) ORDER BY course_id, section, seq;",
                    (cids,),
                )
                for cid, uid, sec, utitle in cur.fetchall():
                    sec_map = sec_by_course.get(cid, {})
                    units_by_course.setdefault(cid, []).append({
                        "unit_id": uid,
                        "section": sec,
                        "section_title": sec_map.get(sec, f"Section {sec}"),
                        "title": utitle,
                    })

            courses = []
            for cid, code, title, level, dept_id, r2_key, cp_units, db_units in candidates:
                units = units_by_course.get(cid)
                if units:
                    courses.append({
                        "course_id": cid,
                        "code": code,
                        "title": title,
                        "level": level,
                        "dept_id": dept_id,
                        "r2_key": r2_key,
                        "units": units,
                    })
    if OFFSET > 0:
        courses = courses[OFFSET:]
    if LIMIT > 0:
        courses = courses[:LIMIT]
    return courses


def _repair_json(s: str) -> str:
    # Escape stray backslashes (e.g. LaTeX \frac, \alpha, \text) not forming valid JSON escapes.
    s = re.sub(r'\\(?!["\\/bfnrtu])', r'\\\\', s)
    # Escape invalid \u escapes not followed by 4 hex digits (e.g. \unit, \ups).
    s = re.sub(r'\\u(?![0-9a-fA-F]{4})', r'\\\\u', s)
    # Remove trailing commas before closing } or ].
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


_KEY_COUNTER = itertools.count()
_NORM_LOCK = threading.Lock()
_DB_LOCK = threading.Lock()
_DB_CONN = None
_TLS = threading.local()

COURSE_CONCURRENCY = max(1, int(os.environ.get("COURSE_CONCURRENCY", "1") or "1"))
PER_KEY_CONCURRENCY = max(1, int(os.environ.get("PER_KEY_CONCURRENCY", "1") or "1"))
UNIT_BATCH_SIZE = max(1, int(os.environ.get("UNIT_BATCH_SIZE", "3") or "3"))
_KEY_SEMS: dict[tuple[str, str], threading.Semaphore] = {}


_DEAD_KEYS: set[tuple[str, str]] = set()
_DEAD_LOCK = threading.Lock()
_KEY_RATE_LOCKS: dict[tuple[str, str], threading.Lock] = {}
_KEY_LAST_CALL: dict[tuple[str, str], float] = {}


def _init_key_sems():
    if not _KEY_SEMS:
        for entry in KEY_POOL:
            _KEY_SEMS[entry] = threading.Semaphore(PER_KEY_CONCURRENCY)
            _KEY_RATE_LOCKS[entry] = threading.Lock()


def _pace_key(entry: tuple[str, str]):
    lock = _KEY_RATE_LOCKS.setdefault(entry, threading.Lock())
    with lock:
        now = time.monotonic()
        last = _KEY_LAST_CALL.get(entry, 0.0)
        wait = MIN_KEY_INTERVAL - (now - last)
        if wait > 0:
            time.sleep(wait)
        _KEY_LAST_CALL[entry] = time.monotonic()


def _get_session() -> requests.Session:
    sess = getattr(_TLS, "session", None)
    if sess is None:
        sess = requests.Session()
        adapter = requests.adapters.HTTPAdapter(pool_connections=16, pool_maxsize=16)
        sess.mount("https://", adapter)
        sess.mount("http://", adapter)
        _TLS.session = sess
    return sess


def _get_db_conn():
    global _DB_CONN
    if _DB_CONN is None or _DB_CONN.closed != 0:
        _DB_CONN = psycopg2.connect(DB_URL)
        _DB_CONN.autocommit = True
    return _DB_CONN


def _meta_chat(start_entry: tuple[str, str], prompt: str, max_tokens: int, timeout: int = 120) -> str:
    _init_key_sems()
    if not KEY_POOL:
        raise RuntimeError("No API keys configured")
    sess = _get_session()
    start_idx = KEY_POOL.index(start_entry) if start_entry in KEY_POOL else 0
    last_err = None
    attempts = min(10, max(6, len(KEY_POOL)))
    for attempt in range(attempts):
        with _DEAD_LOCK:
            live = [e for e in KEY_POOL if e not in _DEAD_KEYS]
        if not live:
            raise RuntimeError("All API keys exhausted (401/402 circuit-breaker tripped)")
        entry = live[(start_idx + attempt) % len(live)]
        provider, key = entry
        sem = _KEY_SEMS[entry]
        with sem:
            _pace_key(entry)
            if provider == "inferdex":
                url = f"{INFERDEX_BASE_URL}/chat/completions"
                model = INFERDEX_PRIMARY_MODEL if attempt < 2 else INFERDEX_FALLBACK_MODEL
                payload = {
                    "model": model,
                    "messages": [{"role": "user", "content": prompt}],
                    "max_tokens": max_tokens,
                    "temperature": 0.4,
                    "reasoning_effort": "low",
                }
            elif provider == "nvidia":
                url = f"{NVIDIA_BASE_URL}/chat/completions"
                model = NVIDIA_PRIMARY_MODEL if attempt < 2 else NVIDIA_FALLBACK_MODEL
                payload = {
                    "model": model,
                    "messages": [{"role": "user", "content": prompt}],
                    "max_tokens": max_tokens,
                    "temperature": 0.4,
                    "chat_template_kwargs": {"enable_thinking": False},
                }
            else:
                url = f"{META_BASE_URL}/chat/completions"
                payload = {
                    "model": META_MODEL,
                    "messages": [{"role": "user", "content": prompt}],
                    "max_tokens": max_tokens,
                    "temperature": 0.4,
                    "reasoning_effort": "low",
                }
            try:
                resp = sess.post(
                    url,
                    headers={"Authorization": f"Bearer {key}"},
                    json=payload,
                    timeout=timeout,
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
                return resp.json()["choices"][0]["message"].get("content") or ""
            except Exception as e:
                last_err = e
                time.sleep(min(15.0, 1.5 * (attempt + 1)))
    raise RuntimeError(f"Combined API pool failed: {last_err}")


def generate_unit_note(api_entry: tuple[str, str], course: dict, unit: dict) -> tuple[str, dict]:
    prompt = f"""You are a Nigerian university textbook author writing a clear, rigorous, student-friendly lecture note for undergraduates on:
Course: {course['code']} - {course['title']}
Section: {unit['section_title']}
Topic: {unit['title']}

STRICT RULES:
1. Write at **university undergraduate level**, clear, structured, defining every technical term, symbol, and theorem immediately.
2. Jump straight into teaching (NO meta-filler like "This unit develops..." or "In this lesson...").
3. **Bold all key terms and definitions**, use generous spacing (`\\n\\n`), and use **Note:** inline for important reminders.
4. For quantitative/calculation topics: include **2-3 fully worked examples** with step-by-step derivations and units.
5. For conceptual topics: include real-world Nigerian/global applications and **Markdown comparison tables** where helpful (NO inline `<svg>`; if a labeled diagram genuinely clarifies a concept, insert `[[DIAGRAM: short keywords]]`).
6. NEVER use em-dashes or en-dashes in prose; use commas, colons, or periods instead (keep math minus signs inside formulas untouched).

Output ONLY valid JSON:
{{
  "topic_id": "{unit['unit_id']}",
  "title": "Natural lecture title",
  "summary": "2-3 sentence clear overview",
  "notes": [
    {{"heading": "Natural section heading", "body": "..."}}
  ],
  "key_points": ["...", "...", "...", "...", "..."],
  "source": "study_pack"
}}"""

    content = _meta_chat(api_entry, prompt, max_tokens=6144, timeout=120)
    parsed = extract_json(content)
    if parsed.get("notes") and len(parsed["notes"]) >= 3:
        parsed["topic_id"] = unit["unit_id"]
        parsed["source"] = "study_pack"
        return unit["unit_id"], parsed
    raise RuntimeError(f"Failed unit {unit['unit_id']}: insufficient notes")


def generate_unit_batch(api_entry: tuple[str, str], course: dict, units: list[dict]) -> tuple[dict[str, dict], list[tuple[str, str]]]:
    if len(units) == 1:
        try:
            uid, rec = generate_unit_note(api_entry, course, units[0])
            return {uid: rec}, []
        except Exception as e:
            return {}, [(units[0]["unit_id"], str(e))]

    topics_block = "\n".join(
        f"- topic_id: `{u['unit_id']}` | Section: {u['section_title']} | Topic: {u['title']}"
        for u in units
    )
    prompt = f"""You are a Nigerian university textbook author writing clear, rigorous, student-friendly undergraduate lecture notes for:
Course: {course['code']} - {course['title']}

Generate complete lecture notes for ALL {len(units)} topics below in one JSON object:
{topics_block}

STRICT RULES for EACH topic:
1. Write at **university undergraduate level**, defining every technical term, symbol, and theorem immediately.
2. Jump straight into teaching (NO meta-filler).
3. **Bold all key terms and definitions**, use generous spacing (`\\n\\n`), and use **Note:** inline for reminders.
4. Quantitative topics: **2-3 fully worked examples** with step-by-step derivations and units.
5. Conceptual topics: real-world Nigerian/global applications and **Markdown comparison tables** where helpful (NO inline `<svg>`; use `[[DIAGRAM: short keywords]]` only if needed).
6. Each topic must have **at least 3 sections** in `notes` and **5 items** in `key_points`.
7. NEVER use em-dashes or en-dashes in prose; use commas, colons, or periods instead (keep math minus signs inside formulas untouched).

Output ONLY valid JSON:
{{
  "units": [
    {{
      "topic_id": "<exact topic_id from above>",
      "title": "Natural lecture title",
      "summary": "2-3 sentence clear overview",
      "notes": [{{"heading": "Natural section heading", "body": "..."}}],
      "key_points": ["...", "...", "...", "...", "..."],
      "source": "study_pack"
    }}
  ]
}}"""

    results: dict[str, dict] = {}
    failed: list[tuple[str, str]] = []
    expected_ids = {u["unit_id"] for u in units}
    try:
        content = _meta_chat(api_entry, prompt, max_tokens=12288, timeout=150)
        parsed = extract_json(content)
        items = parsed.get("units") if isinstance(parsed, dict) else None
        if isinstance(items, list):
            for rec in items:
                if not isinstance(rec, dict):
                    continue
                tid = str(rec.get("topic_id") or "").strip()
                if tid in expected_ids and rec.get("notes") and len(rec["notes"]) >= 3:
                    rec["topic_id"] = tid
                    rec["source"] = "study_pack"
                    results[tid] = rec
    except Exception:
        pass

    # Fallback: individually retry any unit missing from the batch response
    for u in units:
        if u["unit_id"] in results:
            continue
        try:
            uid, rec = generate_unit_note(KEY_POOL[next(_KEY_COUNTER) % len(KEY_POOL)], course, u)
            results[uid] = rec
        except Exception as e:
            failed.append((u["unit_id"], str(e)))
    return results, failed


def upload_and_sync(s3, course: dict, lessons_map: dict, existing_norm: dict[str, str], existing_pack: dict | None = None):
    global _DB_CONN
    cid = course["course_id"]
    title = course["title"]
    clean_code = re.sub(r"\s+", "", course["code"]).upper()
    nk = norm_title_key(title)
    if course.get("r2_key"):
        r2_key = course["r2_key"]
    else:
        with _NORM_LOCK:
            r2_key = existing_norm.get(nk) or f"courses/{title}.json"
            if nk and nk not in existing_norm:
                existing_norm[nk] = r2_key
    pack = dict(existing_pack) if isinstance(existing_pack, dict) else {}
    pack.setdefault("v", 1)
    pack["course_id"] = cid
    pack["title"] = title
    pack["code"] = clean_code
    pack["lessons"] = lessons_map
    body = json.dumps(pack, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    s3.put_object(Bucket=BUCKET, Key=r2_key, Body=body, ContentType="application/json")
    words = 0
    for l in lessons_map.values():
        if not isinstance(l, dict):
            continue
        for n in (l.get("notes") or []):
            if isinstance(n, dict):
                b = n.get("body", "")
                if isinstance(b, list):
                    b = " ".join(str(x) for x in b)
                words += len(str(b).split())
            elif isinstance(n, str):
                words += len(n.split())
    sql = """
        INSERT INTO learn.course_packs (course_id, code, title, r2_key, status, units, words, mcqs, theory, note, generated_at, updated_at)
        VALUES (%s, %s, %s, %s, 'ready', %s, %s, 0, 0, 'combined inferdex+nvidia university notes', NOW(), NOW())
        ON CONFLICT (course_id) DO UPDATE SET
            r2_key = EXCLUDED.r2_key,
            status = 'ready',
            units = EXCLUDED.units,
            words = EXCLUDED.words,
            note = EXCLUDED.note,
            updated_at = NOW();
    """
    params = (cid, course["code"], title, r2_key, len(lessons_map), words)
    with _DB_LOCK:
        for attempt in range(2):
            try:
                conn = _get_db_conn()
                with conn.cursor() as cur:
                    cur.execute(sql, params)
                break
            except psycopg2.Error:
                _DB_CONN = None
                if attempt == 1:
                    raise


def _has_note_content(rec) -> bool:
    if not isinstance(rec, dict):
        return False
    notes = rec.get("notes")
    if isinstance(notes, list) and len(notes) > 0:
        return True
    summary = str(rec.get("summary") or "").strip()
    return len(summary) > 20


def process_course(c_idx: int, total: int, course: dict, existing_norm: dict[str, str]):
    s3 = get_s3()
    t0 = time.time()
    existing_pack: dict | None = None
    lessons_map: dict[str, dict] = {}
    if course.get("r2_key"):
        try:
            raw = s3.get_object(Bucket=BUCKET, Key=course["r2_key"])["Body"].read()
            loaded = json.loads(raw)
            if isinstance(loaded, dict):
                existing_pack = loaded
                if isinstance(loaded.get("lessons"), dict):
                    lessons_map = dict(loaded["lessons"])
        except Exception as e:
            print(f"[{c_idx}/{total}] {course['code']} WARN could not read {course['r2_key']}: {e}", flush=True)

    missing_units = [u for u in course["units"] if not _has_note_content(lessons_map.get(u["unit_id"]))]
    if not missing_units:
        # All units already exist in R2 — just sync DB counts without calling AI.
        upload_and_sync(s3, course, lessons_map, existing_norm, existing_pack=existing_pack)
        print(
            f"[{c_idx}/{total}] {course['code']} ({course['title']}) -> already complete ({len(lessons_map)}/{len(course['units'])}), synced DB",
            flush=True,
        )
        return

    failed: list[tuple[str, str]] = []
    # Group ONLY missing units by section into batches of UNIT_BATCH_SIZE (3 by default)
    by_sec: dict[object, list[dict]] = {}
    for u in missing_units:
        by_sec.setdefault(u["section"], []).append(u)
    batches: list[list[dict]] = []
    for sec_units in by_sec.values():
        for i in range(0, len(sec_units), UNIT_BATCH_SIZE):
            batches.append(sec_units[i : i + UNIT_BATCH_SIZE])

    batch_workers = max(1, min(len(batches), max(1, len(KEY_POOL))))
    with ThreadPoolExecutor(max_workers=batch_workers) as pool:
        futs = [
            pool.submit(
                generate_unit_batch,
                KEY_POOL[next(_KEY_COUNTER) % len(KEY_POOL)],
                course,
                batch,
            )
            for batch in batches
        ]
        for fut in as_completed(futs):
            try:
                res, errs = fut.result()
                lessons_map.update(res)
                failed.extend(errs)
            except Exception as e:
                failed.append(("batch", str(e)))

    # Second pass: retry any still-missing unit individually so we never skip missing units
    still_missing = [u for u in missing_units if not _has_note_content(lessons_map.get(u["unit_id"]))]
    if still_missing:
        print(f"[{c_idx}/{total}] {course['code']} retrying {len(still_missing)} missing units (pass 2)...", flush=True)
        failed = []
        time.sleep(3.0)
        for u in still_missing:
            try:
                uid, rec = generate_unit_note(KEY_POOL[next(_KEY_COUNTER) % len(KEY_POOL)], course, u)
                lessons_map[uid] = rec
            except Exception as e:
                failed.append((u["unit_id"], str(e)))

    if failed:
        print(f"[{c_idx}/{total}] {course['code']} WARN {len(failed)} failed units: {failed[:3]}", flush=True)
    # Keep course units ordered first, plus any extra keys already in R2 so nothing is ever lost.
    ordered = {u["unit_id"]: lessons_map[u["unit_id"]] for u in course["units"] if u["unit_id"] in lessons_map}
    for k, v in lessons_map.items():
        if k not in ordered:
            ordered[k] = v
    if ordered:
        upload_and_sync(s3, course, ordered, existing_norm, existing_pack=existing_pack)
        print(
            f"[{c_idx}/{total}] {course['code']} ({course['title']}) -> R2 ready ({len(ordered)}/{len(course['units'])}, filled {len(missing_units) - len(failed)}/{len(missing_units)}) in {time.time()-t0:.1f}s",
            flush=True,
        )


def main():
    courses = load_partial_courses_for_gap_fill() if GAP_FILL_ONLY else load_pending_first_semester_courses()
    inf_n = sum(1 for p, _ in KEY_POOL if p == "inferdex")
    nv_n = sum(1 for p, _ in KEY_POOL if p == "nvidia")
    meta_n = sum(1 for p, _ in KEY_POOL if p == "meta")
    mode = "GAP_FILL_MISSING_UNITS" if GAP_FILL_ONLY else f"UNGENERATED_{SEMESTER.upper()}_SEMESTER"
    print(
        f"[{mode}] Found {len(courses)} university courses "
        f"(DRY_RUN={DRY_RUN}, OFFSET={OFFSET}, LIMIT={LIMIT}, CONCURRENCY={COURSE_CONCURRENCY}, "
        f"PER_KEY={PER_KEY_CONCURRENCY}, INTERVAL={MIN_KEY_INTERVAL}s, "
        f"KEYS={len(KEY_POOL)} [inferdex={inf_n}, nvidia={nv_n}, meta={meta_n}]).",
        flush=True,
    )
    for i, c in enumerate(courses[:50], 1):
        print(f"  [{i}] {c['code']} - {c['title']} ({len(c['units'])} units)", flush=True)
    if DRY_RUN or not courses or not KEY_POOL:
        return

    s3 = get_s3()
    existing_norm = load_existing_r2_course_keys(s3)
    with ThreadPoolExecutor(max_workers=COURSE_CONCURRENCY) as course_pool:
        futs = [
            course_pool.submit(process_course, c_idx, len(courses), course, existing_norm)
            for c_idx, course in enumerate(courses, 1)
        ]
        for fut in as_completed(futs):
            try:
                fut.result()
            except Exception as e:
                print(f"ERROR course worker: {e}", flush=True)


if __name__ == "__main__":
    main()
