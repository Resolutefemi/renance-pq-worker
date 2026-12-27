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

META_BASE_URL = "https://api.meta.ai/v1"
META_MODEL = "muse-ember-1.1"
META_KEYS = [k.strip() for k in os.environ.get("META_API_KEYS", "").split(",") if k.strip()]

R2_ENDPOINT = f"https://{os.environ['R2_ACCOUNT_ID']}.r2.cloudflarestorage.com"
R2_AK = os.environ["R2_ACCESS_KEY_ID"]
R2_SK = os.environ["R2_SECRET_ACCESS_KEY"]
BUCKET = "renance"
DB_URL = os.environ["SUPABASE_DATABASE_URL"]
COURSE_FILTER = os.environ.get("COURSE_FILTER", "").strip().lower()
DRY_RUN = os.environ.get("DRY_RUN", "false").strip().lower() in ("1", "true", "yes")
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


def extract_json(text: str):
    text = text.strip()
    dec = json.JSONDecoder(strict=False)
    try:
        obj, _ = dec.raw_decode(text)
        return obj
    except Exception:
        pass
    m = re.search(r"```(?:json)?\s*([\s\S]*?)```", text)
    if m:
        try:
            obj, _ = dec.raw_decode(m.group(1).strip())
            return obj
        except Exception:
            pass
    first = text.find("{")
    if first != -1:
        obj, _ = dec.raw_decode(text[first:])
        return obj
    raise ValueError("No JSON found")


def generate_unit_note(api_key: str, course: dict, unit: dict) -> tuple[str, dict]:
    prompt = f"""You are a Nigerian university textbook author writing a clear, rigorous, student-friendly lecture note for undergraduates on:
Course: {course['code']} - {course['title']}
Section: {unit['section_title']}
Topic: {unit['title']}

STRICT RULES:
1. Write at **university undergraduate level** — clear, structured, defining every technical term, symbol, and theorem immediately.
2. Jump straight into teaching (NO meta-filler like "This unit develops..." or "In this lesson...").
3. **Bold all key terms and definitions**, use generous spacing (`\\n\\n`), and use **Note:** inline for important reminders.
4. For quantitative/calculation topics: include **2–3 fully worked examples** with step-by-step derivations and units.
5. For conceptual topics: include real-world Nigerian/global applications and **Markdown comparison tables** where helpful (NO inline `<svg>`; if a labeled diagram genuinely clarifies a concept, insert `[[DIAGRAM: short keywords]]`).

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

    last_err = None
    for attempt in range(3):
        key = META_KEYS[(META_KEYS.index(api_key) + attempt) % len(META_KEYS)]
        try:
            resp = requests.post(
                f"{META_BASE_URL}/chat/completions",
                headers={"Authorization": f"Bearer {key}"},
                json={
                    "model": META_MODEL,
                    "messages": [{"role": "user", "content": prompt}],
                    "max_tokens": 16384,
                    "temperature": 0.4,
                    "reasoning_effort": "low",
                },
                timeout=120,
            )
            resp.raise_for_status()
            content = resp.json()["choices"][0]["message"].get("content") or ""
            parsed = extract_json(content)
            if parsed.get("notes") and len(parsed["notes"]) >= 3:
                parsed["topic_id"] = unit["unit_id"]
                parsed["source"] = "study_pack"
                return unit["unit_id"], parsed
            raise RuntimeError("Insufficient notes")
        except Exception as e:
            last_err = e
            time.sleep(1.5 * (attempt + 1))
    raise RuntimeError(f"Failed unit {unit['unit_id']}: {last_err}")


_KEY_COUNTER = itertools.count()
_NORM_LOCK = threading.Lock()
COURSE_CONCURRENCY = max(1, int(os.environ.get("COURSE_CONCURRENCY", "3") or "3"))


def upload_and_sync(s3, course: dict, lessons_map: dict, existing_norm: dict[str, str]):
    cid = course["course_id"]
    title = course["title"]
    clean_code = re.sub(r"\s+", "", course["code"]).upper()
    nk = norm_title_key(title)
    with _NORM_LOCK:
        r2_key = existing_norm.get(nk) or f"courses/{title}.json"
        if nk and nk not in existing_norm:
            existing_norm[nk] = r2_key
    pack = {
        "v": 1,
        "course_id": cid,
        "title": title,
        "code": clean_code,
        "lessons": lessons_map,
    }
    body = json.dumps(pack, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    s3.put_object(Bucket=BUCKET, Key=r2_key, Body=body, ContentType="application/json")
    words = sum(len(n.get("body", "").split()) for l in lessons_map.values() for n in (l.get("notes") or []))
    with psycopg2.connect(DB_URL) as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO learn.course_packs (course_id, code, title, r2_key, status, units, words, mcqs, theory, note, generated_at, updated_at)
                VALUES (%s, %s, %s, %s, 'ready', %s, %s, 0, 0, 'muse-ember-1.1 university notes', NOW(), NOW())
                ON CONFLICT (course_id) DO UPDATE SET
                    r2_key = EXCLUDED.r2_key,
                    status = 'ready',
                    units = EXCLUDED.units,
                    words = EXCLUDED.words,
                    note = EXCLUDED.note,
                    updated_at = NOW();
                """,
                (cid, course["code"], title, r2_key, len(lessons_map), words),
            )
            conn.commit()


def process_course(c_idx: int, total: int, course: dict, existing_norm: dict[str, str]):
    s3 = get_s3()
    t0 = time.time()
    lessons_map = {}
    failed = []
    unit_workers = max(4, min(len(course["units"]), max(4, len(META_KEYS) * 2)))
    with ThreadPoolExecutor(max_workers=unit_workers) as pool:
        futs = {
            pool.submit(
                generate_unit_note,
                META_KEYS[next(_KEY_COUNTER) % len(META_KEYS)],
                course,
                u,
            ): u["unit_id"]
            for u in course["units"]
        }
        for fut in as_completed(futs):
            uid = futs[fut]
            try:
                u_id, rec = fut.result()
                lessons_map[u_id] = rec
            except Exception as e:
                failed.append((uid, str(e)))
    if failed:
        print(f"[{c_idx}/{total}] {course['code']} WARN {len(failed)} failed units: {failed[:3]}", flush=True)
    ordered = {u["unit_id"]: lessons_map[u["unit_id"]] for u in course["units"] if u["unit_id"] in lessons_map}
    if ordered:
        upload_and_sync(s3, course, ordered, existing_norm)
        print(
            f"[{c_idx}/{total}] {course['code']} ({course['title']}) -> R2 ready ({len(ordered)}/{len(course['units'])}) in {time.time()-t0:.1f}s",
            flush=True,
        )


def main():
    courses = load_pending_first_semester_courses()
    print(
        f"Found {len(courses)} ungenerated {SEMESTER}-semester university courses (DRY_RUN={DRY_RUN}, OFFSET={OFFSET}, LIMIT={LIMIT}, CONCURRENCY={COURSE_CONCURRENCY}).",
        flush=True,
    )
    for i, c in enumerate(courses[:50], 1):
        print(f"  [{i}] {c['code']} - {c['title']} ({len(c['units'])} units)", flush=True)
    if DRY_RUN or not courses or not META_KEYS:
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
