import io
import json
import os
import re
import tarfile
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed

import boto3
import psycopg2
import requests

META_BASE_URL = "https://api.meta.ai/v1"
META_MODEL = "muse-ember-1.1"
META_KEYS = [k.strip() for k in os.environ["META_API_KEYS"].split(",") if k.strip()]

R2_ENDPOINT = f"https://{os.environ['R2_ACCOUNT_ID']}.r2.cloudflarestorage.com"
R2_AK = os.environ["R2_ACCESS_KEY_ID"]
R2_SK = os.environ["R2_SECRET_ACCESS_KEY"]
BUCKET = "renance"
DB_URL = os.environ["SUPABASE_DATABASE_URL"]
SUBJECT_FILTER = os.environ.get("SUBJECT_FILTER", "").strip().lower()


def get_s3():
    return boto3.client(
        "s3",
        endpoint_url=R2_ENDPOINT,
        aws_access_key_id=R2_AK,
        aws_secret_access_key=R2_SK,
        region_name="auto",
    )


def load_deduped_secondary_courses():
    """Load SEC-* courses from Supabase, deduplicating shared subjects across JAMB, WAEC, NECO."""
    with psycopg2.connect(DB_URL) as conn:
        with conn.cursor() as cur:
            cur.execute("""
                SELECT c.course_id, c.code, c.title, c.level, UPPER(COALESCE(c.body, '')) AS body
                FROM learn.courses c
                WHERE c.course_id LIKE 'SEC-%'
                  AND NOT EXISTS (
                      SELECT 1 FROM learn.course_packs cp
                      WHERE cp.course_id = c.course_id AND cp.status = 'ready'
                  )
                ORDER BY CASE UPPER(COALESCE(c.body, ''))
                    WHEN 'JAMB' THEN 1
                    WHEN 'WAEC' THEN 2
                    WHEN 'NECO' THEN 3
                    ELSE 4
                END, c.course_id;
            """)
            rows = cur.fetchall()

            seen_subjects = set()
            courses = []
            for cid, code, title, level, body in rows:
                norm_subj = re.sub(r"\s*\((?:jamb|waec|neco|utme|ssce)\)\s*$", "", title.lower()).strip(); norm_subj = re.sub(r"[^a-z0-9]+", " ", norm_subj).strip()
                if SUBJECT_FILTER and SUBJECT_FILTER not in norm_subj:
                    continue
                if norm_subj in seen_subjects:
                    continue
                seen_subjects.add(norm_subj)

                cur.execute(
                    "SELECT section, title FROM learn.course_sections WHERE course_id = %s ORDER BY section;",
                    (cid,),
                )
                sec_map = {s: t for s, t in cur.fetchall()}

                cur.execute(
                    "SELECT unit_id, section, title FROM learn.units WHERE course_id = %s ORDER BY section, seq;",
                    (cid,),
                )
                units = [
                    {
                        "unit_id": uid,
                        "section": sec,
                        "section_title": sec_map.get(sec, f"Section {sec}"),
                        "title": utitle,
                    }
                    for uid, sec, utitle in cur.fetchall()
                ]
                if units:
                    courses.append({
                        "course_id": cid,
                        "code": code,
                        "title": title,
                        "level": level,
                        "body": body,
                        "units": units,
                    })
    return courses


def load_pq_index(s3):
    """Index classified past questions by unit_id across JAMB, WAEC, NECO."""
    by_unit = defaultdict(list)
    for exam in ("JAMB", "WAEC", "NECO"):
        key = f"past-questions/{exam}.tar.gz"
        try:
            raw = s3.get_object(Bucket=BUCKET, Key=key)["Body"].read()
        except Exception as e:
            print(f"[WARN] Could not load {key}: {e}", flush=True)
            continue
        with tarfile.open(fileobj=io.BytesIO(raw), mode="r:gz") as tf:
            for m in tf.getmembers():
                if not m.isfile() or not m.name.endswith(".json"):
                    continue
                f = tf.extractfile(m)
                if f is None:
                    continue
                try:
                    data = json.load(f)
                except Exception:
                    continue
                qs = data if isinstance(data, list) else data.get("questions", [])
                for q in qs:
                    uid = q.get("unit_id")
                    if uid:
                        q_copy = dict(q)
                        q_copy.setdefault("exam", exam)
                        by_unit[uid].append(q_copy)
    print(f"Indexed past questions for {len(by_unit)} units.", flush=True)
    return by_unit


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
        try:
            obj, _ = dec.raw_decode(text[first:])
            return obj
        except Exception:
            pass
    raise ValueError("No JSON found")


def generate_unit_note(api_key: str, course: dict, unit: dict, ref_qs: list[dict]) -> tuple[str, dict]:
    subj = course["title"]
    utitle = unit["title"]
    sec_title = unit["section_title"]

    ref_lines = []
    for idx, q in enumerate(ref_qs[:10], 1):
        exam = q.get("exam", "JAMB")
        yr = q.get("year", "")
        qnum = q.get("question_number") or q.get("number") or idx
        qtype = q.get("type", "mcq")
        qt = q.get("question") or q.get("stem") or ""
        opts = q.get("options", "")
        ans = q.get("answer") if "answer" in q else q.get("answerIndex", "")
        ref_lines.append(f"- [{exam} {subj}, {yr}, Q{qnum}, {qtype}] {qt} | Options: {opts} | Ans: {ans}")
    ref_block = "\n".join(ref_lines) if ref_lines else "(No classified past questions yet; use standard SS1-SS3 examples.)"

    prompt = f"""You are a Nigerian secondary school (SS1-SS3) textbook author writing a clear, interactive, student-friendly lesson note on:
Subject: {subj}
Section: {sec_title}
Topic: {utitle}

Reference Past Questions from this topic (use these as your worked examples):
{ref_block}

STRICT RULES:
1. Write at **SS1-SS3 secondary school level**—clear, approachable, and explain every technical term immediately when introduced.
2. NEVER mention "JAMB", "WAEC", "NECO", "examination syllabus", or "candidates" inside the general teaching prose. ONLY include the exam body, year, and question number as a tag on worked examples: e.g. **Worked Example 1 (JAMB {subj}, 2022, Question 14):** or **Worked Example 2 (WAEC {subj}, 2019, Theory Question 2):**
3. NEVER use meta-filler like "This unit develops...", "This unit explains...", "In this lesson...". Jump straight into teaching.
4. **Bold all key terms and definitions**, use generous spacing (`\\n\\n`), and use **Note:** inline for important reminders (no "Traps" sections).
5. Adapt naturally to the topic:
   - If calculation-heavy: include **Normal Method** (full step-by-step working with units) AND **CBT Fast Method** (quick mental/shortcut trick), plus **at least 2 theory worked examples** where available.
   - If conceptual/non-calculation: do NOT force math—teach deeply with clear explanations and conceptual past-question examples.
6. Include **Markdown tables** where useful (Accounting, Commerce, Economics, comparisons). Do NOT generate inline `<svg>` diagrams.

Output ONLY valid JSON:
{{
  "topic_id": "{unit['unit_id']}",
  "title": "Natural textbook title",
  "summary": "2-3 sentence clear SS1-SS3 overview",
  "notes": [
    {{"heading": "Natural textbook heading", "body": "..."}}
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
            if not content.strip():
                raise ValueError("Empty response content")
            parsed = extract_json(content)
            if parsed.get("notes") and len(parsed["notes"]) >= 3:
                parsed["topic_id"] = unit["unit_id"]
                parsed["source"] = "study_pack"
                return unit["unit_id"], parsed
            raise RuntimeError(f"Failed unit {unit['unit_id']} (insufficient notes)")
        except Exception as e:
            last_err = e
            time.sleep(1.5 * (attempt + 1))
    raise RuntimeError(f"Failed unit {unit['unit_id']} after 3 attempts: {last_err}")


def upload_and_sync(s3, course: dict, lessons_map: dict):
    cid = course["course_id"]
    title = course["title"]
    clean_code = re.sub(r"\s+", "", course["code"]).upper()
    pack = {
        "v": 1,
        "course_id": cid,
        "title": title,
        "code": clean_code,
        "lessons": lessons_map,
    }
    r2_key = f"courses/{title}.json"
    body = json.dumps(pack, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    s3.put_object(Bucket=BUCKET, Key=r2_key, Body=body, ContentType="application/json")
    words = sum(len(n["body"].split()) for l in lessons_map.values() for n in l["notes"])
    with psycopg2.connect(DB_URL) as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO learn.course_packs (course_id, code, title, r2_key, status, units, words, mcqs, theory, note, generated_at, updated_at)
                VALUES (%s, %s, %s, %s, 'ready', %s, %s, 0, 0, 'muse-ember-1.1 secondary notes (dynamic R2 quiz)', NOW(), NOW())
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


def main():
    backfill = os.environ.get("BACKFILL_MISSING", "").strip().lower() in ("1", "true", "yes")
    s3 = get_s3()
    courses = load_deduped_secondary_courses()
    print(f"Loaded {len(courses)} deduplicated {'ready/backfill' if backfill else 'pending'} secondary courses.", flush=True)
    if not courses:
        return
    pq_index = load_pq_index(s3)

    for c_idx, course in enumerate(courses, 1):
        t0 = time.time()
        lessons_map = {}
        units_to_gen = course["units"]

        if backfill:
            r2_key = f"courses/{course['title']}.json"
            try:
                raw = s3.get_object(Bucket=BUCKET, Key=r2_key)["Body"].read()
                existing_pack = json.loads(raw)
                lessons_map = existing_pack.get("lessons", {}) or {}
            except Exception:
                lessons_map = {}
            units_to_gen = [u for u in course["units"] if u["unit_id"] not in lessons_map]
            if not units_to_gen:
                continue
            print(f"[{c_idx}/{len(courses)}] Backfilling {len(units_to_gen)} missing units for {course['code']} ({course['title']})", flush=True)

        failed = []
        with ThreadPoolExecutor(max_workers=max(6, len(META_KEYS) * 4)) as pool:
            futs = {
                pool.submit(
                    generate_unit_note,
                    META_KEYS[i % len(META_KEYS)],
                    course,
                    u,
                    pq_index.get(u["unit_id"], []),
                ): u["unit_id"]
                for i, u in enumerate(units_to_gen)
            }
            for fut in as_completed(futs):
                uid = futs[fut]
                try:
                    u_id, rec = fut.result()
                    lessons_map[u_id] = rec
                except Exception as e:
                    failed.append((uid, str(e)))
        if failed:
            print(f"[{c_idx}/{len(courses)}] {course['course_id']} ({course['title']}) WARN {len(failed)} failed units (uploading {len(lessons_map)}/{len(course['units'])}): {failed[:3]}", flush=True)
        ordered = {u["unit_id"]: lessons_map[u["unit_id"]] for u in course["units"] if u["unit_id"] in lessons_map}
        if not ordered:
            continue
        upload_and_sync(s3, course, ordered)
        print(f"[{c_idx}/{len(courses)}] {course['course_id']} ({course['title']}) -> R2 ready ({len(ordered)}/{len(course['units'])} units) in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
