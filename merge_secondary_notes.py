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
META_KEYS = [k.strip() for k in os.environ.get("META_API_KEYS", "").split(",") if k.strip()]

R2_ENDPOINT = f"https://{os.environ['R2_ACCOUNT_ID']}.r2.cloudflarestorage.com"
R2_AK = os.environ["R2_ACCESS_KEY_ID"]
R2_SK = os.environ["R2_SECRET_ACCESS_KEY"]
BUCKET = "renance"
DB_URL = os.environ["SUPABASE_DATABASE_URL"]
SUBJECT_FILTER = os.environ.get("SUBJECT_FILTER", "").strip().lower()
DRY_RUN = os.environ.get("DRY_RUN", "false").strip().lower() in ("1", "true", "yes")
DELETE_OLD_PACKS = os.environ.get("DELETE_OLD_PACKS", "true").strip().lower() in ("1", "true", "yes")
GENERATE_MISSING = os.environ.get("GENERATE_MISSING", "true").strip().lower() in ("1", "true", "yes")

EXAM_SUFFIX_RE = re.compile(r"\s*\((?:JAMB|WAEC|NECO|WASSCE|UTME|SSCE)\)\s*$", re.IGNORECASE)
STOP_WORDS = {
    "the", "and", "for", "with", "from", "that", "this", "into", "over", "under",
    "unit", "section", "part", "topic", "introduction", "basics", "overview",
    "of", "in", "to", "a", "an", "on", "by", "as", "at", "or", "is", "are",
}


BASE_ALIASES = {
    "literature-in-english": "Literature in English",
    "islamic religious studies": "Islamic Studies",
    "general mathematics": "Mathematics",
    "principles of accounts": "Financial Accounting",
}


def base_subject_title(title: str) -> str:
    cleaned = EXAM_SUFFIX_RE.sub("", title.strip()).strip()
    return BASE_ALIASES.get(cleaned.lower(), cleaned)


def norm_key(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", (text or "").lower()).strip()


def keywords(text: str) -> set[str]:
    return {w for w in norm_key(text).split() if len(w) >= 3 and w not in STOP_WORDS}


def unit_suffix(unit_id: str) -> str:
    idx = unit_id.rfind("-U")
    return unit_id[idx:] if idx >= 0 else unit_id


def get_s3():
    return boto3.client(
        "s3",
        endpoint_url=R2_ENDPOINT,
        aws_access_key_id=R2_AK,
        aws_secret_access_key=R2_SK,
        region_name="auto",
    )


def score_lesson(rec: dict) -> float:
    """Compare duplicate unit notes across JAMB/WAEC/NECO and pick the strongest one."""
    if not isinstance(rec, dict):
        return -1.0
    notes = rec.get("notes") or []
    if not isinstance(notes, list) or not notes:
        return -1.0
    text_all = "\n\n".join(str(n.get("body", "")) for n in notes if isinstance(n, dict))
    words = len(text_all.split())
    low = text_all.lower()
    score = 0.0
    score += min(len(notes), 10) * 10.0
    score += min(words, 2000) * 0.08
    score += len(rec.get("key_points") or []) * 4.0
    # Reward worked examples and exam diversity
    worked = len(re.findall(r"worked\s+example", low))
    score += min(worked, 8) * 12.0
    for tag in ("jamb", "waec", "neco", "theory"):
        if tag in low:
            score += 8.0
    if "normal method" in low and "cbt fast method" in low:
        score += 18.0
    if "|" in text_all and "---" in text_all:
        score += 8.0
    # Penalize meta-filler / unwanted traps sections
    for bad in ("this unit develops", "this unit explains", "in this lesson", "common traps"):
        if bad in low:
            score -= 10.0
    return score


def load_grouped_secondary_courses():
    """Group SEC-* courses by canonical base subject title (stripping (JAMB)/(WAEC)/(NECO))."""
    with psycopg2.connect(DB_URL) as conn:
        with conn.cursor() as cur:
            cur.execute("""
                SELECT c.course_id, c.code, c.title, c.level, UPPER(COALESCE(c.body, '')) AS body,
                       COALESCE(cp.r2_key, ''), COALESCE(cp.status, '')
                FROM learn.courses c
                LEFT JOIN learn.course_packs cp ON cp.course_id = c.course_id
                WHERE c.course_id LIKE 'SEC-%'
                ORDER BY CASE UPPER(COALESCE(c.body, ''))
                    WHEN 'JAMB' THEN 1
                    WHEN 'WAEC' THEN 2
                    WHEN 'NECO' THEN 3
                    ELSE 4
                END, c.course_id;
            """)
            rows = cur.fetchall()

            groups = defaultdict(list)
            for cid, code, title, level, body, r2_key, status in rows:
                base_title = base_subject_title(title)
                norm = norm_key(base_title)
                if SUBJECT_FILTER and SUBJECT_FILTER not in norm:
                    continue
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
                        "suffix": unit_suffix(uid),
                        "section": sec,
                        "section_title": sec_map.get(sec, f"Section {sec}"),
                        "title": utitle,
                    }
                    for uid, sec, utitle in cur.fetchall()
                ]
                groups[base_title].append({
                    "course_id": cid,
                    "code": code,
                    "title": title,
                    "base_title": base_title,
                    "level": level,
                    "body": body,
                    "r2_key": r2_key,
                    "status": status,
                    "units": units,
                })
    return dict(sorted(groups.items(), key=lambda kv: kv[0].lower()))


def load_merged_pq_index(s3):
    """Index past questions across JAMB, WAEC, NECO by base subject -> unit / section / all."""
    by_subj_unit = defaultdict(lambda: defaultdict(list))
    by_subj_section = defaultdict(lambda: defaultdict(list))
    by_subj_all = defaultdict(list)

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
                # Derive base subject name from filename or payload title
                raw_name = os.path.splitext(os.path.basename(m.name))[0]
                raw_name = re.sub(r"^(?:jamb|waec|neco)[-_]", "", raw_name, flags=re.IGNORECASE)
                raw_name = re.sub(r"[-_](?:bank|enrich|pq|questions)$", "", raw_name, flags=re.IGNORECASE)
                subj_norm = norm_key(raw_name.replace("-", " ").replace("_", " "))
                for q in qs:
                    q_copy = dict(q)
                    q_copy.setdefault("exam", exam)
                    uid = q_copy.get("unit_id") or ""
                    sec_t = norm_key(q_copy.get("section_title") or "")
                    if uid:
                        by_subj_unit[subj_norm][unit_suffix(uid)].append(q_copy)
                    if sec_t:
                        by_subj_section[subj_norm][sec_t].append(q_copy)
                    by_subj_all[subj_norm].append(q_copy)

    print(f"Indexed merged past questions for {len(by_subj_all)} subjects.", flush=True)
    return by_subj_unit, by_subj_section, by_subj_all


def round_robin_mix(candidates: list[dict], target: int = 8) -> list[dict]:
    """Mix JAMB MCQ, WAEC MCQ, NECO MCQ, WAEC Theory, NECO Theory evenly."""
    buckets = {
        "JAMB_mcq": [],
        "WAEC_mcq": [],
        "NECO_mcq": [],
        "WAEC_theory": [],
        "NECO_theory": [],
        "other": [],
    }
    seen_stems = set()
    # Sort newest first
    ordered = sorted(candidates, key=lambda q: int(q.get("year") or 0) if str(q.get("year") or "").isdigit() else 0, reverse=True)
    for q in ordered:
        stem = norm_key((q.get("question") or q.get("stem") or "")[:120])
        if not stem or stem in seen_stems:
            continue
        seen_stems.add(stem)
        exam = str(q.get("exam") or "JAMB").upper()
        qtype = "theory" if str(q.get("type") or "").lower() == "theory" else "mcq"
        bkey = f"{exam}_{qtype}"
        buckets.get(bkey, buckets["other"]).append(q)

    order = ["JAMB_mcq", "WAEC_mcq", "NECO_mcq", "WAEC_theory", "NECO_theory", "other"]
    picked = []
    idx = {k: 0 for k in order}
    while len(picked) < target:
        added = False
        for k in order:
            if len(picked) >= target:
                break
            lst = buckets[k]
            if idx[k] < len(lst):
                picked.append(lst[idx[k]])
                idx[k] += 1
                added = True
        if not added:
            break
    return picked


def select_mixed_refs(base_title: str, unit: dict, pq_unit, pq_sec, pq_all, min_refs: int = 5, target: int = 8) -> list[dict]:
    """4-tier fallback ladder for unit past questions."""
    subj_norm = norm_key(base_title)
    # Find best matching subject key in PQ index
    subj_key = subj_norm
    if subj_key not in pq_all:
        uk = keywords(base_title)
        best, best_overlap = None, 0
        for cand in pq_all:
            ov = len(uk & keywords(cand))
            if ov > best_overlap:
                best, best_overlap = cand, ov
        if best:
            subj_key = best

    # Tier 1: exact unit suffix match across JAMB + WAEC + NECO
    refs = round_robin_mix(pq_unit.get(subj_key, {}).get(unit["suffix"], []), target=target)
    if len(refs) >= min_refs:
        return refs

    used = {norm_key((q.get("question") or q.get("stem") or "")[:120]) for q in refs}
    uk = keywords(unit["title"])

    # Tier 2: same section title match
    sec_norm = norm_key(unit["section_title"])
    sec_pool = [
        q for q in pq_sec.get(subj_key, {}).get(sec_norm, [])
        if norm_key((q.get("question") or q.get("stem") or "")[:120]) not in used
    ]
    if sec_pool:
        sec_pool.sort(key=lambda q: len(uk & keywords(q.get("topic") or q.get("question") or q.get("stem") or "")), reverse=True)
        for q in round_robin_mix(sec_pool, target=target - len(refs)):
            st = norm_key((q.get("question") or q.get("stem") or "")[:120])
            if st not in used:
                refs.append(q)
                used.add(st)
    if len(refs) >= min_refs:
        return refs

    # Tier 3: broad subject keyword match
    all_pool = [
        q for q in pq_all.get(subj_key, [])
        if norm_key((q.get("question") or q.get("stem") or "")[:120]) not in used
        and len(uk & keywords((q.get("topic") or "") + " " + (q.get("question") or q.get("stem") or ""))) > 0
    ]
    all_pool.sort(key=lambda q: len(uk & keywords((q.get("topic") or "") + " " + (q.get("question") or q.get("stem") or ""))), reverse=True)
    for q in round_robin_mix(all_pool[:80], target=target - len(refs)):
        st = norm_key((q.get("question") or q.get("stem") or "")[:120])
        if st not in used:
            refs.append(q)
            used.add(st)
    return refs


def extract_json(text: str):
    text = text.strip()
    dec = json.JSONDecoder(strict=False)
    for candidate in (text,):
        try:
            obj, _ = dec.raw_decode(candidate)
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


def generate_unit_note(api_key: str, base_title: str, unit: dict, ref_qs: list[dict]) -> tuple[str, dict]:
    ref_lines = []
    for idx, q in enumerate(ref_qs[:8], 1):
        exam = q.get("exam", "JAMB")
        yr = q.get("year", "")
        qnum = q.get("question_number") or q.get("number") or idx
        qtype = q.get("type", "mcq")
        qt = q.get("question") or q.get("stem") or ""
        opts = q.get("options", "")
        ans = q.get("answer") if "answer" in q else q.get("answerIndex", "")
        ref_lines.append(f"- [{exam} {base_title}, {yr}, Q{qnum}, {qtype}] {qt} | Options: {opts} | Ans: {ans}")
    if len(ref_qs) < 5:
        extra = 5 - len(ref_qs)
        ref_lines.append(
            f"(Only {len(ref_qs)} real past questions matched this unit. Add {extra} clearly labeled "
            f"**Practice Example** items — do NOT invent fake JAMB/WAEC/NECO years or question numbers.)"
        )
    ref_block = "\n".join(ref_lines)

    prompt = f"""You are a Nigerian secondary school (SS1-SS3) textbook author writing a unified, student-friendly lesson note on:
Subject: {base_title}
Section: {unit['section_title']}
Topic: {unit['title']}

Mixed Reference Past Questions (JAMB / WAEC / NECO MCQ + Theory):
{ref_block}

STRICT RULES:
1. Write at **SS1-SS3 level**—clear, approachable, defining every technical term immediately.
2. NEVER mention "JAMB", "WAEC", "NECO", "examination syllabus", or "candidates" in general prose. ONLY tag real worked examples: e.g. **Worked Example 1 (JAMB {base_title}, 2022, Question 14):** or **Worked Example 2 (WAEC {base_title}, 2019, Theory Question 2):**
3. NEVER use meta-filler ("This unit develops...", "In this lesson...").
4. **Bold key terms and definitions**, generous spacing (`\\n\\n`), inline **Note:** reminders (no "Traps" sections).
5. Adapt naturally:
   - Calculation topics: include **Normal Method** (step-by-step with units) AND **CBT Fast Method** (shortcut), plus at least 2 Theory worked examples when available.
   - Non-calculation topics: teach deeply with clear conceptual examples and Markdown comparison tables (no forced math, no inline `<svg>`).

Output ONLY valid JSON:
{{
  "topic_id": "{unit['unit_id']}",
  "title": "Natural textbook title",
  "summary": "2-3 sentence clear SS1-SS3 overview",
  "notes": [{{"heading": "Natural textbook heading", "body": "..."}}],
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


def fetch_pack(s3, r2_key: str) -> dict | None:
    try:
        raw = s3.get_object(Bucket=BUCKET, Key=r2_key)["Body"].read()
        return json.loads(raw)
    except Exception:
        return None


def main():
    s3 = get_s3()
    groups = load_grouped_secondary_courses()
    print(f"Loaded {len(groups)} canonical secondary subjects (DRY_RUN={DRY_RUN}, DELETE_OLD={DELETE_OLD_PACKS}, GEN_MISSING={GENERATE_MISSING}).", flush=True)

    pq_unit, pq_sec, pq_all = load_merged_pq_index(s3) if GENERATE_MISSING and META_KEYS else ({}, {}, {})

    for idx, (base_title, members) in enumerate(groups.items(), 1):
        canonical_key = f"courses/{base_title}.json"
        # Pick primary course record (prefer JAMB -> WAEC -> NECO)
        primary = members[0]
        candidate_keys = []
        old_exam_keys = set()

        for m in members:
            for k in (m["r2_key"], f"courses/{m['title']}.json"):
                if k and k != canonical_key:
                    old_exam_keys.add(k)
                    if k not in candidate_keys:
                        candidate_keys.append(k)
        # Load canonical first if it already exists, then all exam-body packs
        best_by_suffix: dict[str, tuple[float, str, dict]] = {}
        sources_found = []

        for k in [canonical_key] + candidate_keys:
            pack = fetch_pack(s3, k)
            if not pack:
                continue
            lessons = pack.get("lessons") or {}
            if not lessons:
                continue
            sources_found.append(f"{k}({len(lessons)})")
            for uid, rec in lessons.items():
                suf = unit_suffix(uid)
                sc = score_lesson(rec)
                prev = best_by_suffix.get(suf)
                if prev is None or sc > prev[0]:
                    best_by_suffix[suf] = (sc, k, rec)

        merged_lessons = {}
        missing_units = []
        wins = defaultdict(int)
        for u in primary["units"]:
            suf = u["suffix"]
            if suf in best_by_suffix:
                _, winner_key, rec = best_by_suffix[suf]
                rec_copy = dict(rec)
                rec_copy["topic_id"] = u["unit_id"]
                merged_lessons[u["unit_id"]] = rec_copy
                wins[os.path.basename(winner_key)] += 1
            else:
                missing_units.append(u)

        print(
            f"[{idx}/{len(groups)}] {base_title}: sources={sources_found} | merged={len(merged_lessons)}/{len(primary['units'])} "
            f"| missing={len(missing_units)} | wins={dict(wins)}",
            flush=True,
        )

        # Generate only truly missing units with mixed JAMB/WAEC/NECO references
        if missing_units and GENERATE_MISSING and META_KEYS and not DRY_RUN:
            failed = []
            with ThreadPoolExecutor(max_workers=max(6, len(META_KEYS) * 4)) as pool:
                futs = {
                    pool.submit(
                        generate_unit_note,
                        META_KEYS[i % len(META_KEYS)],
                        base_title,
                        u,
                        select_mixed_refs(base_title, u, pq_unit, pq_sec, pq_all),
                    ): u["unit_id"]
                    for i, u in enumerate(missing_units)
                }
                for fut in as_completed(futs):
                    uid = futs[fut]
                    try:
                        u_id, rec = fut.result()
                        merged_lessons[u_id] = rec
                    except Exception as e:
                        failed.append((uid, str(e)))
            if failed:
                print(f"  WARN {len(failed)} failed units for {base_title}: {failed[:3]}", flush=True)

        if not merged_lessons or DRY_RUN:
            continue

        # Upload ONE canonical pack per subject
        ordered = {u["unit_id"]: merged_lessons[u["unit_id"]] for u in primary["units"] if u["unit_id"] in merged_lessons}
        pack_out = {
            "v": 1,
            "course_id": primary["course_id"],
            "title": base_title,
            "code": re.sub(r"\s+", "", primary["code"]).upper(),
            "lessons": ordered,
        }
        body = json.dumps(pack_out, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        s3.put_object(Bucket=BUCKET, Key=canonical_key, Body=body, ContentType="application/json")
        words = sum(len(n.get("body", "").split()) for l in ordered.values() for n in (l.get("notes") or []))

        # Point ALL exam bodies (JAMB/WAEC/NECO) in learn.course_packs to the single canonical r2_key
        with psycopg2.connect(DB_URL) as conn:
            with conn.cursor() as cur:
                for m in members:
                    cur.execute(
                        """
                        INSERT INTO learn.course_packs (course_id, code, title, r2_key, status, units, words, mcqs, theory, note, generated_at, updated_at)
                        VALUES (%s, %s, %s, %s, 'ready', %s, %s, 0, 0, 'merged canonical secondary notes (JAMB/WAEC/NECO)', NOW(), NOW())
                        ON CONFLICT (course_id) DO UPDATE SET
                            r2_key = EXCLUDED.r2_key,
                            status = 'ready',
                            units = EXCLUDED.units,
                            words = EXCLUDED.words,
                            note = EXCLUDED.note,
                            updated_at = NOW();
                        """,
                        (m["course_id"], m["code"], base_title, canonical_key, len(ordered), words),
                    )
                conn.commit()

        # Only AFTER canonical upload + DB pointer update succeed, delete old per-exam-body R2 packs
        if DELETE_OLD_PACKS and old_exam_keys:
            deleted = []
            for ok in sorted(old_exam_keys):
                if ok.startswith("courses/") and ok != canonical_key:
                    try:
                        s3.head_object(Bucket=BUCKET, Key=ok)
                        s3.delete_object(Bucket=BUCKET, Key=ok)
                        deleted.append(ok)
                    except Exception:
                        pass
            if deleted:
                print(f"  -> Deleted old duplicate R2 packs for {base_title}: {deleted}", flush=True)


if __name__ == "__main__":
    main()
