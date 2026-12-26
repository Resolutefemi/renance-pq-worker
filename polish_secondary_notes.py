import json
import os
import re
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

SUBJECT_FILTER = os.environ.get("SUBJECT_FILTER", "").strip().lower()
SUBJECT_LIMIT = int(os.environ.get("SUBJECT_LIMIT", "0") or "0")
FORCE_REPOLISH = os.environ.get("FORCE_REPOLISH", "false").strip().lower() in ("1", "true", "yes")
DRY_RUN = os.environ.get("DRY_RUN", "false").strip().lower() in ("1", "true", "yes")
BATCH_SIZE = max(1, int(os.environ.get("BATCH_SIZE", "5") or "5"))

BANNED_HEADING_RE = re.compile(
    r"(?:^part\s*\d+\b|deeper\s+mechanism|edge\s+cases|and\s+comparisons|exam\s+traps?"
    r"|common\s+traps?|common\s+pitfalls?|applications,\s*worked\s+examples"
    r"|core\s+concepts\s+and\s+definitions|foundations\s+and\s+key\s+principles)",
    re.IGNORECASE,
)

BODY_NEEDS_REWRITE_RE = re.compile(
    r"(?:exam\s+traps?|common\s+traps?|\b(?:students|candidates)\s+(?:often|frequently|commonly|usually|assume|confuse|forget|fail|must|should|need|can|will)\b"
    r"|\bwhere\s+(?:students|candidates)\b|\ba\s+student\s+(?:must|should|who)\b)",
    re.IGNORECASE,
)


def get_s3():
    return boto3.client(
        "s3",
        endpoint_url=R2_ENDPOINT,
        aws_access_key_id=R2_AK,
        aws_secret_access_key=R2_SK,
        region_name="auto",
    )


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
    raise ValueError("No JSON object found in response")


def normalize_single_example(text: str) -> str:
    if re.search(r"\b(?:worked\s+)?example\s+2\b", text, re.IGNORECASE):
        return text
    text = re.sub(r"\bWorked\s+Example\s+1\s*:", "Worked Example:", text, flags=re.IGNORECASE)
    text = re.sub(r"\bExample\s+1\s*:", "Example:", text, flags=re.IGNORECASE)
    return text


def deterministic_body_cleanup(body: str, unit_has_example_2: bool) -> str:
    out = body
    if not unit_has_example_2:
        out = normalize_single_example(out)
    # Replace Common Exam Traps / Exam Traps with NOTE:
    out = re.sub(
        r"(^|\n)\s*\*{0,2}(?:common\s+)?\*{0,2}exam\s+traps?\*{0,2}\s+(?:often|frequently|commonly|usually)\s+(?:involve|include|stem\s+from|arise\s+from)\s+",
        r"\1**NOTE:** Watch out for ",
        out,
        flags=re.IGNORECASE,
    )
    out = re.sub(
        r"(^|\n)\s*\*{0,2}(?:common\s+)?\*{0,2}exam\s+traps?\*{0,2}\s+(?:involve|include|are)\s+",
        r"\1**NOTE:** Watch out for ",
        out,
        flags=re.IGNORECASE,
    )
    out = re.sub(
        r"(^|\n)\s*\*{0,2}(?:common\s+)?\*{0,2}(?:exam\s+traps?|common\s+pitfalls?)\*{0,2}\s*:\s*",
        r"\1**NOTE:** ",
        out,
        flags=re.IGNORECASE,
    )
    out = re.sub(r"\b(?:a|one)\s+common\s+exam\s+trap\s+is\b", "**NOTE:** Watch out for", out, flags=re.IGNORECASE)
    out = re.sub(r"\banother\s+common\s+exam\s+trap\s+is\b", "Another important point to note is", out, flags=re.IGNORECASE)
    out = re.sub(r"\*{0,2}common\s+\*{0,2}exam\s+traps?\*{0,2}", "**NOTE:**", out, flags=re.IGNORECASE)
    out = re.sub(r"\*{0,2}exam\s+traps?\*{0,2}", "**NOTE**", out, flags=re.IGNORECASE)

    # Convert third-person students/candidates phrasing into direct second-person "you"
    out = re.sub(
        r"\b(?:many\s+|most\s+)?(?:students|candidates)\s+(?:frequently|often|commonly|usually)\s+fail\s+because\s+they\b",
        "It is easy to lose marks if you",
        out,
        flags=re.IGNORECASE,
    )
    out = re.sub(
        r"\b(?:many\s+|most\s+)?(?:students|candidates)\s+(?:frequently|often|commonly|usually)\s+lose\s+marks\s+(?:when|because)\s+they\b",
        "It is easy to lose marks if you",
        out,
        flags=re.IGNORECASE,
    )
    out = re.sub(
        r"\b(?:many\s+|most\s+)?(?:students|candidates)\s+(?:frequently|often|commonly|usually)\s+(confuse|forget|mistake|misunderstand|overlook|assume|think|mix\s+up|ignore|miss|skip|fail\s+to|neglect\s+to)\b",
        r"Be careful not to \1",
        out,
        flags=re.IGNORECASE,
    )
    out = re.sub(
        r"\bwhere\s+(?:many\s+|most\s+)?(?:students|candidates)\s+(?:frequently\s+|often\s+|commonly\s+)?(assume|think|confuse|forget|mistake|believe|fail|choose|pick|write|use|get)\b",
        r"where you might \1",
        out,
        flags=re.IGNORECASE,
    )
    out = re.sub(
        r"\b(?:a\s+student|students|candidates)\s+(?:must|should|need\s+to|needs\s+to|have\s+to|has\s+to)\b",
        "you should",
        out,
        flags=re.IGNORECASE,
    )
    out = re.sub(
        r"\b(?:a\s+student|students|candidates)\s+(can|will|may|might)\b",
        r"you \1",
        out,
        flags=re.IGNORECASE,
    )
    out = re.sub(
        r"\b(?:students|candidates)\s+are\s+(expected|required|advised|encouraged)\s+to\b",
        r"you are \1 to",
        out,
        flags=re.IGNORECASE,
    )
    out = re.sub(r"\bhelps?\s+(?:a\s+student|students|candidates)\s+(to\s+)?", r"helps you \1", out, flags=re.IGNORECASE)
    out = re.sub(r"\ballows?\s+(?:a\s+student|students|candidates)\s+to\b", "lets you", out, flags=re.IGNORECASE)
    out = re.sub(r"\bfor\s+(?:a\s+student|students|candidates)\s+to\b", "for you to", out, flags=re.IGNORECASE)
    return out


def clean_heading_text(h: str) -> str:
    h = re.sub(r"^Part\s*\d+\s*[:\-.\u2013\u2014]\s*", "", (h or "").strip(), flags=re.IGNORECASE).strip()
    h = re.sub(r"^\d+\.\s*", "", h).strip()
    h = normalize_single_example(h)
    return h


def polish_unit_batch(api_key: str, subject: str, batch: list[tuple[str, dict]]) -> dict[str, dict]:
    """
    Rewrites generic template headings into real textbook-grade topic-specific headings
    and polishes any note sections that use 'Common Exam Traps' or third-person 'students'.
    Returns {unit_id: {"headings": [...], "bodies": {"idx": "rewritten_body"}}}.
    """
    payload_units = []
    for uid, rec in batch:
        notes = rec.get("notes") or []
        unit_title = rec.get("title") or uid
        items = []
        for idx, n in enumerate(notes):
            if not isinstance(n, dict):
                continue
            heading = str(n.get("heading") or "")
            body = str(n.get("body") or "")
            needs_body = bool(BODY_NEEDS_REWRITE_RE.search(body))
            item = {
                "i": idx,
                "old_heading": heading,
                "needs_body_polish": needs_body,
                "body": body if needs_body else body[:520],
            }
            items.append(item)
        payload_units.append({
            "unit_id": uid,
            "unit_title": unit_title,
            "sections": items,
        })

    prompt = f"""You are a senior Nigerian textbook editor polishing {subject} secondary-school lesson notes (JAMB/WAEC/NECO).

For EACH unit below, do two things:
1. **headings**: Write a fresh, specific, textbook-grade section title for EVERY section `i` (same count and order as `sections`).
   - Titles MUST be specific to the actual concepts taught in that section's body (e.g., "The Seven Characteristics of Living Things (MR NIGER D)", "Movement vs. Locomotion in Plants and Animals", "Completing the Square and the Quadratic Formula", "Worked Example: Balancing Redox Equations").
   - STRICTLY FORBIDDEN words/patterns in headings: "Part 1", "Part 2", "Part 3", "Part 4", "Deeper Mechanism", "Edge Cases", "Comparisons", "Applications, Worked Examples, and Exam Traps", "Exam Traps", "Common Traps", "Core Concepts and Definitions", "Foundations and Key Principles".
   - If a section is purely a caveat/warning section, title it `"NOTE: <specific concept>"` (e.g., `"NOTE: Movement vs. Locomotion & Living Criteria"`).
   - Keep each heading concise (3 to 9 words).

2. **bodies**: ONLY for sections where `"needs_body_polish": true`, return a smoothly polished replacement in `"bodies"` keyed by string index (e.g. `"3": "..."`).
   - Replace every `"Common Exam Traps"` / `"Exam Traps"` mention with **`**NOTE:**`** phrasing.
   - Speak DIRECTLY to the reader in second person (`"you"` / `"your"`). Do NOT talk about `"students"` or `"candidates"` in the third person (since the student is the one reading it).
   - If there is only ONE example, write **`**Example:**`** (or **`**Worked Example:**`**), NOT `"Example 1:"`.
   - PRESERVE 100% of the factual content, length, formulas (`$...$`), worked steps, Nigerian examples, and markdown tables. Do NOT shorten or drop details.
   - For sections where `"needs_body_polish": false`, OMIT them from `"bodies"`.

Input units JSON:
{json.dumps(payload_units, ensure_ascii=False)}

Output STRICT JSON ONLY (no markdown fences):
{{
  "units": {{
    "<unit_id>": {{
      "headings": ["Heading 0", "Heading 1", ...],
      "bodies": {{"3": "polished body text if needs_body_polish was true"}}
    }}
  }}
}}"""

    last_err = None
    start_idx = META_KEYS.index(api_key) if api_key in META_KEYS else 0
    for attempt in range(4):
        key = META_KEYS[(start_idx + attempt) % len(META_KEYS)]
        try:
            resp = requests.post(
                f"{META_BASE_URL}/chat/completions",
                headers={"Authorization": f"Bearer {key}"},
                json={
                    "model": META_MODEL,
                    "messages": [{"role": "user", "content": prompt}],
                    "max_tokens": 16384,
                    "temperature": 0.35,
                    "reasoning_effort": "low",
                },
                timeout=150,
            )
            resp.raise_for_status()
            content = resp.json()["choices"][0]["message"].get("content") or ""
            parsed = extract_json(content)
            units_out = parsed.get("units")
            if isinstance(units_out, dict) and units_out:
                return units_out
            raise RuntimeError("Missing 'units' map in JSON response")
        except Exception as e:
            last_err = e
            time.sleep(2.0 * (attempt + 1))
    raise RuntimeError(f"Batch polish failed after 4 attempts: {last_err}")


def load_canonical_secondary_packs():
    with psycopg2.connect(DB_URL) as conn:
        with conn.cursor() as cur:
            cur.execute("""
                SELECT DISTINCT ON (cp.r2_key)
                       cp.r2_key, cp.title, cp.course_id
                FROM learn.course_packs cp
                WHERE cp.course_id LIKE 'SEC-%'
                  AND cp.status = 'ready'
                  AND cp.r2_key <> ''
                ORDER BY cp.r2_key ASC, cp.updated_at DESC;
            """)
            rows = cur.fetchall()
    packs = []
    for r2_key, title, cid in rows:
        if SUBJECT_FILTER and SUBJECT_FILTER not in (title or "").lower() and SUBJECT_FILTER not in (r2_key or "").lower():
            continue
        packs.append({"r2_key": r2_key, "title": title, "course_id": cid})
    packs.sort(key=lambda x: x["title"].lower())
    if SUBJECT_LIMIT > 0:
        packs = packs[:SUBJECT_LIMIT]
    return packs


def clear_cached_topic_blobs_for_subject(s3, topic_ids: set[str]) -> int:
    """Remove any stale per-topic lessons/<topic_id>.json blobs that exist in R2
    so live reads immediately pick up the polished canonical pack."""
    if not topic_ids:
        return 0
    # List lessons/SEC- prefixes once per subject code prefix to avoid blind DELETEs
    prefixes = set()
    for tid in topic_ids:
        parts = tid.split("-U")
        if parts:
            prefixes.add(f"lessons/{parts[0]}-U")
    deleted = 0
    for pref in sorted(prefixes):
        token = None
        while True:
            kwargs = {"Bucket": BUCKET, "Prefix": pref, "MaxKeys": 1000}
            if token:
                kwargs["ContinuationToken"] = token
            resp = s3.list_objects_v2(**kwargs)
            objs = [{"Key": o["Key"]} for o in resp.get("Contents", [])]
            if objs:
                for i in range(0, len(objs), 1000):
                    s3.delete_objects(Bucket=BUCKET, Delete={"Objects": objs[i : i + 1000]})
                    deleted += len(objs[i : i + 1000])
            if not resp.get("IsTruncated"):
                break
            token = resp.get("NextContinuationToken")
    return deleted


def main():
    if not META_KEYS and not DRY_RUN:
        raise SystemExit("META_API_KEYS secret is empty")

    s3 = get_s3()
    packs = load_canonical_secondary_packs()
    print(
        f"Secondary Notes Polish: {len(packs)} canonical packs | keys={len(META_KEYS)} | batch={BATCH_SIZE} | force={FORCE_REPOLISH} | dry_run={DRY_RUN}",
        flush=True,
    )

    for p_idx, pack_info in enumerate(packs, 1):
        r2_key = pack_info["r2_key"]
        subject = pack_info["title"]
        t0 = time.time()
        try:
            raw = s3.get_object(Bucket=BUCKET, Key=r2_key)["Body"].read()
            pack = json.loads(raw.decode("utf-8"))
        except Exception as e:
            print(f"[{p_idx}/{len(packs)}] ERROR reading {r2_key}: {e}", flush=True)
            continue

        lessons = pack.get("lessons") or {}
        if not isinstance(lessons, dict) or not lessons:
            print(f"[{p_idx}/{len(packs)}] SKIP {subject}: no lessons", flush=True)
            continue

        to_polish = []
        for uid, rec in lessons.items():
            if not isinstance(rec, dict):
                continue
            notes = rec.get("notes") or []
            if not notes:
                continue
            if not FORCE_REPOLISH and rec.get("polished_v") == 1:
                continue
            to_polish.append((uid, rec))

        if DRY_RUN:
            bad_h = sum(
                1
                for _, r in to_polish
                for n in (r.get("notes") or [])
                if isinstance(n, dict) and BANNED_HEADING_RE.search(str(n.get("heading") or ""))
            )
            bad_b = sum(
                1
                for _, r in to_polish
                for n in (r.get("notes") or [])
                if isinstance(n, dict) and BODY_NEEDS_REWRITE_RE.search(str(n.get("body") or ""))
            )
            print(
                f"[{p_idx}/{len(packs)}] DRY-RUN {subject} ({r2_key}): units={len(to_polish)}/{len(lessons)} | generic_headings={bad_h} | third_person_or_trap_bodies={bad_b}",
                flush=True,
            )
            continue

        if not to_polish:
            print(f"[{p_idx}/{len(packs)}] SKIP {subject}: already polished ({len(lessons)} units)", flush=True)
            continue

        batches = [to_polish[i : i + BATCH_SIZE] for i in range(0, len(to_polish), BATCH_SIZE)]
        polished_units = 0
        body_rewrites = 0
        failed_batches = 0
        sample_headings = []

        max_workers = max(6, len(META_KEYS) * 4)
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            futs = {
                pool.submit(
                    polish_unit_batch,
                    META_KEYS[bi % len(META_KEYS)],
                    subject,
                    b,
                ): b
                for bi, b in enumerate(batches)
            }
            for fut in as_completed(futs):
                batch_items = futs[fut]
                try:
                    result_map = fut.result()
                except Exception as e:
                    failed_batches += 1
                    print(f"  WARN {subject} batch failed: {e}", flush=True)
                    result_map = {}

                for uid, rec in batch_items:
                    notes = rec.get("notes") or []
                    all_text = "\n".join(str(n.get("body") or "") for n in notes if isinstance(n, dict))
                    has_ex2 = bool(re.search(r"\b(?:worked\s+)?example\s+2\b", all_text, re.IGNORECASE))

                    ai_u = result_map.get(uid) if isinstance(result_map, dict) else None
                    ai_headings = ai_u.get("headings") if isinstance(ai_u, dict) else None
                    ai_bodies = ai_u.get("bodies") if isinstance(ai_u, dict) else None

                    headings_valid = (
                        isinstance(ai_headings, list)
                        and len(ai_headings) == len(notes)
                        and all(
                            isinstance(h, str)
                            and len(h.strip()) >= 3
                            and not BANNED_HEADING_RE.search(h.strip())
                            for h in ai_headings
                        )
                    )

                    new_notes = []
                    for ni, n in enumerate(notes):
                        if not isinstance(n, dict):
                            continue
                        ncopy = dict(n)
                        if headings_valid:
                            ncopy["heading"] = clean_heading_text(ai_headings[ni])
                        else:
                            ncopy["heading"] = clean_heading_text(str(ncopy.get("heading") or ""))

                        orig_body = str(ncopy.get("body") or "")
                        cand_body = None
                        if isinstance(ai_bodies, dict):
                            cand_body = ai_bodies.get(str(ni))
                        if (
                            isinstance(cand_body, str)
                            and len(cand_body.split()) >= max(30, int(len(orig_body.split()) * 0.72))
                        ):
                            ncopy["body"] = deterministic_body_cleanup(cand_body.strip(), has_ex2)
                            body_rewrites += 1
                        else:
                            ncopy["body"] = deterministic_body_cleanup(orig_body, has_ex2)
                        new_notes.append(ncopy)

                    rec["notes"] = new_notes
                    if headings_valid:
                        rec["polished_v"] = 1
                        polished_units += 1
                        if len(sample_headings) < 2 and new_notes:
                            sample_headings.append(
                                f"{rec.get('title', uid)}: {[x['heading'] for x in new_notes[:4]]}"
                            )

        body_bytes = json.dumps(pack, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        s3.put_object(Bucket=BUCKET, Key=r2_key, Body=body_bytes, ContentType="application/json")
        cleared = clear_cached_topic_blobs_for_subject(s3, set(lessons.keys()))

        elapsed = time.time() - t0
        print(
            f"[{p_idx}/{len(packs)}] {subject} ({r2_key}) -> polished {polished_units}/{len(to_polish)} units "
            f"(body_rewrites={body_rewrites}, failed_batches={failed_batches}, cleared_topic_blobs={cleared}) in {elapsed:.1f}s",
            flush=True,
        )
        for sh in sample_headings:
            print(f"    sample -> {sh}", flush=True)


if __name__ == "__main__":
    main()
