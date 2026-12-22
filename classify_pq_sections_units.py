import io
import json
import os
import re
import tarfile
import time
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

EXAM_FILTER = os.environ.get("EXAM_FILTER", "ALL").upper()
BATCH_SIZE = 25


def get_s3():
    return boto3.client(
        "s3",
        endpoint_url=R2_ENDPOINT,
        aws_access_key_id=R2_AK,
        aws_secret_access_key=R2_SK,
        region_name="auto",
    )


def load_courses_and_units():
    """Load all JAMB/WAEC courses with their 30 sections and 300 units from Supabase."""
    with psycopg2.connect(DB_URL) as conn:
        with conn.cursor() as cur:
            cur.execute("""
                SELECT course_id, title, body
                FROM learn.courses
                WHERE LOWER(COALESCE(body, '')) IN ('jamb', 'waec')
                ORDER BY course_id;
            """)
            courses = cur.fetchall()

            data = {}
            for cid, title, body in courses:
                cur.execute(
                    "SELECT section, title FROM learn.course_sections WHERE course_id = %s ORDER BY section;",
                    (cid,),
                )
                sec_map = {s: t for s, t in cur.fetchall()}

                cur.execute(
                    "SELECT unit_id, section, title FROM learn.units WHERE course_id = %s ORDER BY seq;",
                    (cid,),
                )
                units = []
                unit_lookup = {}
                for uid, sec_num, utitle in cur.fetchall():
                    sec_title = sec_map.get(sec_num, f"Section {sec_num}")
                    units.append((uid, sec_num, sec_title, utitle))
                    unit_lookup[uid] = (sec_num, sec_title, utitle)

                data[cid] = {
                    "title": title,
                    "body": body.upper(),
                    "units": units,
                    "unit_lookup": unit_lookup,
                }
    return data


def match_filename_to_course(filename: str, exam: str, courses: dict) -> str | None:
    base = os.path.basename(filename).replace(".json", "").lower()
    base = re.sub(r"[^a-z0-9]+", " ", base).strip()
    exam_prefix = f"SEC-{exam.upper()}-"

    candidates = [cid for cid in courses if cid.startswith(exam_prefix)]
    # Direct keyword matching
    for cid in candidates:
        slug = cid[len(exam_prefix):].replace("-", " ").lower()
        if slug in base or base in slug:
            return cid
    # Fuzzy word overlap
    base_words = set(base.split())
    best_cid, best_score = None, 0
    for cid in candidates:
        slug_words = set(cid[len(exam_prefix):].replace("-", " ").lower().split())
        score = len(base_words & slug_words)
        if score > best_score:
            best_score = score
            best_cid = cid
    return best_cid if best_score > 0 else None


def call_muse(api_key: str, system_prompt: str, user_prompt: str) -> str:
    url = f"{META_BASE_URL}/chat/completions"
    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
    payload = {
        "model": META_MODEL,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "max_tokens": 4096,
        "temperature": 0.1,
        "reasoning_effort": "low",
    }
    for attempt in range(4):
        try:
            r = requests.post(url, headers=headers, json=payload, timeout=90)
            if r.status_code == 200:
                content = r.json()["choices"][0]["message"]["content"]
                if content and content.strip():
                    return content.strip()
            elif r.status_code in (429, 500, 502, 503, 504):
                time.sleep(2 ** attempt)
                continue
        except requests.RequestException:
            if attempt == 3:
                raise
            time.sleep(2 ** attempt)
    raise RuntimeError("Muse API failed after 4 attempts")


def extract_json_obj(raw: str) -> dict:
    raw = raw.strip()
    if raw.startswith("```"):
        raw = re.sub(r"^```(?:json)?\s*", "", raw)
        raw = re.sub(r"\s*```$", "", raw)
    s, e = raw.find("{"), raw.rfind("}")
    if s != -1 and e != -1:
        raw = raw[s : e + 1]
    return json.loads(raw)


def classify_batch(api_key: str, course_info: dict, batch: list[tuple[int, dict]]) -> dict[int, str]:
    unit_lines = "\n".join(
        f"{uid} | S{sec}: {sec_t} | {u_t}"
        for uid, sec, sec_t, u_t in course_info["units"]
    )
    q_lines = "\n".join(
        f'{idx}: {str(q.get("stem", ""))[:220].replace(chr(10), " ")}'
        for idx, q in batch
    )
    system_prompt = (
        "You classify exam past questions into the exact matching syllabus unit_id. "
        "Return ONLY valid JSON mapping each question index (string) to its best unit_id."
    )
    user_prompt = (
        f"Subject: {course_info['title']} ({course_info['body']})\n\n"
        f"Available Units (unit_id | Section | Unit Title):\n{unit_lines}\n\n"
        f"Questions:\n{q_lines}\n\n"
        f'Return strict JSON: {{"0": "SEC-...-U001", ...}}'
    )
    for _ in range(2):
        try:
            raw = call_muse(api_key, system_prompt, user_prompt)
            parsed = extract_json_obj(raw)
            return {int(k): str(v).strip() for k, v in parsed.items() if str(k).isdigit()}
        except Exception:
            time.sleep(1)
    return {}


def process_exam(exam: str, courses: dict):
    s3 = get_s3()
    key = f"past-questions/{exam}.tar.gz"
    bak_key = f"past-questions/{exam}.tar.gz.pre_sections.bak"
    print(f"Downloading {key}...", flush=True)
    raw_bytes = s3.get_object(Bucket=BUCKET, Key=key)["Body"].read()

    # Save backup if not already present
    try:
        s3.head_object(Bucket=BUCKET, Key=bak_key)
    except Exception:
        print(f"Creating backup {bak_key}...", flush=True)
        s3.put_object(Bucket=BUCKET, Key=bak_key, Body=raw_bytes)

    out_buf = io.BytesIO()
    with tarfile.open(fileobj=io.BytesIO(raw_bytes), mode="r:gz") as tar_in, \
         tarfile.open(fileobj=out_buf, mode="w:gz") as tar_out:

        members = tar_in.getmembers()
        for m in members:
            f = tar_in.extractfile(m)
            if not m.isfile() or not m.name.endswith(".json") or f is None:
                if f is not None:
                    tar_out.addfile(m, f)
                continue

            content = json.load(f)
            is_list = isinstance(content, list)
            questions = content if is_list else content.get("questions", [])
            cid = match_filename_to_course(m.name, exam, courses)

            if cid and questions:
                cinfo = courses[cid]
                batches = [
                    [(i, questions[i]) for i in range(start, min(start + BATCH_SIZE, len(questions)))]
                    for start in range(0, len(questions), BATCH_SIZE)
                ]
                print(f"[{exam}] {m.name} -> {cid} ({len(questions)} qs, {len(batches)} batches)", flush=True)

                with ThreadPoolExecutor(max_workers=len(META_KEYS)) as pool:
                    futs = {
                        pool.submit(classify_batch, META_KEYS[b_idx % len(META_KEYS)], cinfo, b): b
                        for b_idx, b in enumerate(batches)
                    }
                    for fut in as_completed(futs):
                        mapping = fut.result()
                        for q_idx, uid in mapping.items():
                            if 0 <= q_idx < len(questions) and uid in cinfo["unit_lookup"]:
                                sec_num, sec_title, u_title = cinfo["unit_lookup"][uid]
                                questions[q_idx]["course_id"] = cid
                                questions[q_idx]["section"] = sec_num
                                questions[q_idx]["section_title"] = sec_title
                                questions[q_idx]["unit_id"] = uid
                                questions[q_idx]["topic"] = u_title
            else:
                print(f"[{exam}] {m.name} -> NO COURSE MATCH (skipping classification)", flush=True)

            encoded = json.dumps(content, ensure_ascii=False).encode("utf-8")
            info = tarfile.TarInfo(name=m.name)
            info.size = len(encoded)
            tar_out.addfile(info, io.BytesIO(encoded))

    out_buf.seek(0)
    print(f"Uploading updated {key} to R2...", flush=True)
    s3.put_object(Bucket=BUCKET, Key=key, Body=out_buf.getvalue())
    print(f"Finished {exam}!", flush=True)


def main():
    courses = load_courses_and_units()
    print(f"Loaded {len(courses)} JAMB/WAEC courses from Supabase.", flush=True)
    exams = ["JAMB", "WAEC"] if EXAM_FILTER == "ALL" else [EXAM_FILTER]
    for exam in exams:
        process_exam(exam, courses)


if __name__ == "__main__":
    main()
