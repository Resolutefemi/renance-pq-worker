import io
import json
import os
import random
import re
import tarfile
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import boto3
import requests

META_BASE_URL = "https://api.meta.ai/v1"
META_MODEL = "muse-ember-1.1"
META_KEYS = [k.strip() for k in os.environ.get("META_API_KEYS", "").split(",") if k.strip()]

R2_ENDPOINT = f"https://{os.environ['R2_ACCOUNT_ID']}.r2.cloudflarestorage.com"
R2_AK = os.environ["R2_ACCESS_KEY_ID"]
R2_SK = os.environ["R2_SECRET_ACCESS_KEY"]
BUCKET = os.environ.get("R2_BUCKET", "renance")

CHAPTER_TITLES = {
    1: "Reality Check",
    2: "Fragility",
    3: "The Tides",
    4: "Scars and Shadows",
    5: "Through the Milestone",
    6: "The Gateman",
    7: "The Verdict",
    8: "The Written Words",
    9: "The Orange and the Apple",
    10: "The Cost of Freedom",
    11: "Collision",
}

UNIT_TOPICS = [
    ("SEC-JAMB-ENGLISH-U091", "Identifying the Author, Title and Publication Context of the Prescribed Novel"),
    ("SEC-JAMB-ENGLISH-U092", "Summarising the Plot Structure and Major Episodes of the Prescribed Novel"),
    ("SEC-JAMB-ENGLISH-U093", "Analysing the Setting and Historical Context of the Prescribed Novel"),
    ("SEC-JAMB-ENGLISH-U094", "Characterising Major and Minor Characters in the Prescribed Novel"),
    ("SEC-JAMB-ENGLISH-U095", "Analysing Character Relationships and Conflicts in the Prescribed Novel"),
    ("SEC-JAMB-ENGLISH-U096", "Identifying Central Themes and Sub-Themes in the Prescribed Novel"),
    ("SEC-JAMB-ENGLISH-U097", "Interpreting Symbols, Imagery and Figurative Language in the Prescribed Novel"),
    ("SEC-JAMB-ENGLISH-U098", "Analysing Narrative Point of View and Authorial Voice in the Prescribed Novel"),
    ("SEC-JAMB-ENGLISH-U099", "Identifying Literary Devices and Stylistic Features in the Prescribed Novel"),
    ("SEC-JAMB-ENGLISH-U100", "Answering JAMB Objective Questions on the Prescribed Novel"),
]


def get_s3():
    return boto3.client(
        "s3",
        endpoint_url=R2_ENDPOINT,
        aws_access_key_id=R2_AK,
        aws_secret_access_key=R2_SK,
        region_name="auto",
    )


def call_muse(key_idx: int, system_prompt: str, user_prompt: str, max_tokens: int = 8192) -> str:
    last_err = None
    prompt = f"{system_prompt}\n\n{user_prompt}"
    for attempt in range(6):
        api_key = META_KEYS[(key_idx + attempt) % len(META_KEYS)]
        try:
            resp = requests.post(
                f"{META_BASE_URL}/chat/completions",
                headers={
                    "Authorization": f"Bearer {api_key}",
                    "Content-Type": "application/json",
                },
                json={
                    "model": META_MODEL,
                    "messages": [{"role": "user", "content": prompt}],
                    "temperature": 0.45,
                    "max_tokens": max_tokens,
                },
                timeout=120,
            )
            if resp.status_code in (429, 500, 502, 503, 504):
                time.sleep(2 * (attempt + 1))
                continue
            resp.raise_for_status()
            data = resp.json()
            msg = data["choices"][0]["message"]
            content = (msg.get("content") or msg.get("reasoning_content") or "").strip()
            if not content:
                time.sleep(2 * (attempt + 1))
                continue
            return content
        except Exception as exc:
            last_err = exc
            time.sleep(2 * (attempt + 1))
    raise RuntimeError(f"Muse API failed after retries: {last_err}")


def extract_json_array(raw: str) -> list[dict]:
    s = raw.strip()
    dec = json.JSONDecoder(strict=False)
    m = re.search(r"```(?:json)?\s*([\s\S]*?)```", s)
    if m:
        s = m.group(1).strip()
    start = s.find("[")
    if start != -1:
        try:
            obj, _ = dec.raw_decode(s[start:])
            if isinstance(obj, list):
                return obj
        except Exception:
            pass
    # Fallback: salvage complete {...} objects from truncated array
    objs = []
    pos = max(0, start)
    while pos < len(s):
        idx = s.find("{", pos)
        if idx == -1:
            break
        try:
            obj, end = dec.raw_decode(s, idx)
            if isinstance(obj, dict):
                objs.append(obj)
            pos = end
        except Exception:
            pos = idx + 1
    if objs:
        return objs
    raise ValueError(f"No JSON array/objects found in response: {s[:200]}")


def classify_unit(stem: str) -> tuple[str, str]:
    t = stem.lower()
    if any(k in t for k in ["metaphor", "simile", "personification", "irony", "foreshadow", "flashback", "hyperbole", "alliteration", "imagery", "figure of speech", "literary device", "technique", "symbol"]):
        return UNIT_TOPICS[8] if "device" in t or "figure" in t or "metaphor" in t or "simile" in t or "personification" in t else UNIT_TOPICS[6]
    if any(k in t for k in ["theme", "lesson", "message", "moral", "central idea"]):
        return UNIT_TOPICS[5]
    if any(k in t for k in ["who ", "character", "profession", "personality", "describe", "introduced"]):
        return UNIT_TOPICS[3]
    if any(k in t for k in ["relationship", "conflict", "reaction", "react", "argue", "forgive", "reconcil"]):
        return UNIT_TOPICS[4]
    if any(k in t for k in ["where ", "setting", "when ", "what day", "what time", "hospital", "prison", "court", "hotel"]):
        return UNIT_TOPICS[2]
    if any(k in t for k in ["narrat", "point of view", "tone", "mood", "voice"]):
        return UNIT_TOPICS[7]
    if any(k in t for k in ["quote", "quotation", "author", "edition"]):
        return UNIT_TOPICS[0]
    return UNIT_TOPICS[1] if "happened" in t or "event" in t else UNIT_TOPICS[9]


def balance_mcq_options(mcqs: list[dict]) -> list[dict]:
    letters = ["A", "B", "C", "D"]
    targets = [letters[i % 4] for i in range(len(mcqs))]
    random.Random(2027).shuffle(targets)
    out = []
    for idx, q in enumerate(mcqs):
        opts = q.get("options")
        ans = str(q.get("answer") or "").strip().upper()
        if not isinstance(opts, dict) or len(opts) != 4 or ans not in opts:
            out.append(q)
            continue
        target_letter = targets[idx]
        if target_letter != ans:
            new_opts = dict(opts)
            new_opts[target_letter], new_opts[ans] = new_opts[ans], new_opts[target_letter]
            q = dict(q)
            q["options"] = {k: new_opts[k] for k in letters}
            q["answer"] = target_letter
        out.append(q)
    return out


def solve_assignments(assignments: list[dict], summaries_blob: str, existing_assign_map: dict[str, dict] | None = None) -> list[dict]:
    existing_assign_map = existing_assign_map or {}
    pending = []
    out = []
    for q in assignments:
        ns = re.sub(r"[^a-z0-9]+", " ", q["stem"].lower()).strip()
        if ns in existing_assign_map:
            out.append({**q, "answer": existing_assign_map[ns]["answer"], "explanation": existing_assign_map[ns].get("explanation", "")})
        else:
            pending.append(q)

    if not pending:
        return out

    sys_p = (
        "You are an expert Nigerian UTME English literature tutor. "
        "Given the chapter summaries of the JAMB novel 'Wounds to Wings' and a batch of MCQs, "
        "return ONLY a JSON array of objects: [{\"num\": <int>, \"answer\": \"A\"|\"B\"|\"C\"|\"D\", \"explanation\": \"<1-2 concise sentences>\"}]."
    )
    solved = {}
    for batch_idx in range(0, len(pending), 10):
        batch = pending[batch_idx : batch_idx + 10]
        user_p = f"CHAPTER SUMMARIES:\n{summaries_blob}\n\nQUESTIONS:\n{json.dumps(batch, ensure_ascii=False)}"
        try:
            raw = call_muse(batch_idx, sys_p, user_p, max_tokens=4096)
            arr = extract_json_array(raw)
            for item in arr:
                num = int(item["num"])
                ans = str(item["answer"]).strip().upper()
                if ans in ("A", "B", "C", "D"):
                    solved[num] = (ans, str(item.get("explanation") or "").strip())
            print(f"[assign batch {batch_idx // 10 + 1}] solved {len([q for q in batch if q['num'] in solved])}/{len(batch)}")
        except Exception as exc:
            print(f"[assign batch {batch_idx // 10 + 1} ERROR] {exc}")
    for q in pending:
        if q["num"] in solved:
            ans, exp = solved[q["num"]]
            out.append({**q, "answer": ans, "explanation": exp})
    return out


def generate_chapter_batch(ch_num: int, ch_title: str, summary: str, existing_qs: list[dict], batch_no: int, count: int = 25) -> list[dict]:
    sys_p = (
        "You are a senior JAMB/UTME Use of English item writer creating novel comprehension & literature questions "
        "for 'Wounds to Wings' (2027 JAMB recommended novel).\n"
        "Return ONLY a valid JSON array (no markdown fences) of EXACTLY "
        f"{count} unique multiple-choice questions.\n"
        "Each object MUST have:\n"
        "- \"stem\": clear, unambiguous UTME question grounded strictly in the chapter summary & facts\n"
        "- \"options\": {\"A\": \"...\", \"B\": \"...\", \"C\": \"...\", \"D\": \"...\"}\n"
        "- \"answer\": \"A\" | \"B\" | \"C\" | \"D\"\n"
        "- \"explanation\": concise 1-2 sentence explanation citing the chapter event or literary point\n"
        "Mix question types: plot details, character motivation, moral/thematic inference, quotes/allusions, vocabulary in context, and literary devices (metaphor, simile, irony, foreshadowing, flashback, personification, symbolism). "
        "Do NOT repeat any of the existing stems listed."
    )
    focus = (
        "Focus on plot sequence, character actions, specific facts, quotes, and cause-and-effect."
        if batch_no == 1
        else "Focus on themes, character traits/motivations, symbolism, literary devices, tone, and vocabulary/idiomatic meaning in context."
    )
    existing_stems = "\n".join(f"- {q['stem']}" for q in existing_qs[:35])
    user_p = (
        f"Chapter {ch_num}: {ch_title}\n"
        f"Instruction: {focus}\n\n"
        f"CHAPTER SUMMARY:\n{summary}\n\n"
        f"EXISTING STEMS TO AVOID REPEATING:\n{existing_stems}"
    )
    raw = call_muse(ch_num * 2 + batch_no, sys_p, user_p, max_tokens=8192)
    arr = extract_json_array(raw)
    valid = []
    for item in arr:
        stem = str(item.get("stem") or "").strip()
        opts = item.get("options")
        ans = str(item.get("answer") or "").strip().upper()
        exp = str(item.get("explanation") or "").strip()
        if not stem or not isinstance(opts, dict) or set(opts.keys()) != {"A", "B", "C", "D"} or ans not in opts:
            continue
        valid.append({
            "stem": stem,
            "options": {k: str(opts[k]).strip() for k in ["A", "B", "C", "D"]},
            "answer": ans,
            "explanation": exp,
            "chapter": ch_num,
            "source": "generated",
        })
    return valid


TARGET_MIN_QUESTIONS = 1050


def main():
    with open("wounds_seed.json", "r", encoding="utf-8") as f:
        seed = json.load(f)

    chapters = seed["chapters"]
    assignments = seed["assignments"]
    summaries_blob = "\n\n".join(
        f"Chapter {c['chapter']} ({CHAPTER_TITLES.get(c['chapter'], '')}): {c['summary']}"
        for c in chapters
    )

    def norm_stem(s: str) -> str:
        return re.sub(r"[^a-z0-9]+", " ", s.lower()).strip()

    s3 = get_s3()
    existing_questions = []
    existing_assign_map = {}
    try:
        obj = s3.get_object(Bucket=BUCKET, Key="wings/wounds-to-wings.json")
        existing_doc = json.loads(obj["Body"].read().decode("utf-8"))
        existing_questions = existing_doc.get("questions", [])
        for q in existing_questions:
            if q.get("source") == "assignment" and q.get("answer") in ("A", "B", "C", "D"):
                existing_assign_map[norm_stem(q["stem"])] = q
        print(f"Loaded existing R2 pool: {len(existing_questions)} questions ({len(existing_assign_map)} assignments).")
    except Exception as exc:
        print(f"No existing R2 pool found (starting fresh): {exc}")

    print(f"Seed: {len(chapters)} chapters ({sum(len(c['questions']) for c in chapters)} PDF Qs) + {len(assignments)} assignments.")
    print(f"Using {len(META_KEYS)} Meta Muse keys.")

    seen_stems = set()
    all_questions = []
    chapters_clean = []

    def add_q(raw_q: dict, chapter_num: int, source: str) -> bool:
        ns = norm_stem(raw_q["stem"])
        if not ns or ns in seen_stems:
            return False
        opts = raw_q.get("options") or {}
        ans = str(raw_q.get("answer") or "").strip().upper()
        if set(opts.keys()) != {"A", "B", "C", "D"} or ans not in opts:
            return False
        seen_stems.add(ns)
        unit_id, topic = classify_unit(raw_q["stem"])
        all_questions.append({
            "id": "",  # assigned after balancing
            "type": "mcq",
            "stem": raw_q["stem"].strip(),
            "options": {k: str(opts[k]).strip() for k in ["A", "B", "C", "D"]},
            "marks": 1,
            "group": "novel",
            "answer": ans,
            "explanation": str(raw_q.get("explanation") or "").strip(),
            "course_id": "SEC-JAMB-ENGLISH",
            "section": 10,
            "section_title": "Prescribed Literature Component: The JAMB Recommended Novel",
            "unit_id": unit_id,
            "topic": topic,
            "chapter": chapter_num,
            "source": source,
        })
        return True

    # 1. Keep all existing questions from R2 first (preserves the 886 already generated)
    for q in existing_questions:
        add_q(q, int(q.get("chapter") or 0), str(q.get("source") or "generated"))

    # 2. Ensure all PDF seed questions are included
    for c in chapters:
        ch_num = c["chapter"]
        for q in c["questions"]:
            add_q(q, ch_num, "pdf")
        chapters_clean.append({
            "chapter": ch_num,
            "title": CHAPTER_TITLES.get(ch_num, f"Chapter {ch_num}"),
            "summary": c["summary"],
        })

    # 3. Solve missing assignment MCQs in batches of 10
    solved_assignments = solve_assignments(assignments, summaries_blob, existing_assign_map)
    assign_added = 0
    for q in solved_assignments:
        if add_q(q, 0, "assignment"):
            assign_added += 1
    print(f"[assign] total solved={len(solved_assignments)}, newly_added={assign_added}, pool={len(all_questions)}")

    # 4. Top up chapters with fewest questions first until total >= TARGET_MIN_QUESTIONS (1,050+)
    ch_map = {c["chapter"]: c for c in chapters}
    max_rounds = 5
    for rnd in range(1, max_rounds + 1):
        if len(all_questions) >= TARGET_MIN_QUESTIONS:
            break
        needed = TARGET_MIN_QUESTIONS - len(all_questions)
        ch_counts = {c["chapter"]: sum(1 for q in all_questions if q["chapter"] == c["chapter"]) for c in chapters}
        ordered_chs = sorted(ch_counts.keys(), key=lambda cn: ch_counts[cn])
        # Schedule enough 15-Q batches (with buffer for dedup) to finish cleanly in minimal rounds
        num_batches = min(max((needed + 11) // 12, 4), 16)
        tasks = []
        for i in range(num_batches):
            cn = ordered_chs[i % len(ordered_chs)]
            batch_no = 1 if (i % 2 == 0) else 2
            tasks.append((cn, batch_no))
        print(f"[round {rnd}] pool={len(all_questions)}/{TARGET_MIN_QUESTIONS}, launching {len(tasks)} batches of 15 Qs...")

        round_added = 0
        with ThreadPoolExecutor(max_workers=6) as pool:
            futs = {}
            for idx, (ch_num, batch_no) in enumerate(tasks):
                c = ch_map[ch_num]
                ch_title = CHAPTER_TITLES.get(ch_num, f"Chapter {ch_num}")
                existing_for_ch = [q for q in all_questions if q["chapter"] == ch_num]
                futs[pool.submit(generate_chapter_batch, ch_num, ch_title, c["summary"], existing_for_ch, batch_no, 15)] = (ch_num, batch_no, idx)

            for fut in as_completed(futs):
                ch_num, batch_no, idx = futs[fut]
                try:
                    res = fut.result()
                    added = sum(1 for q in res if add_q(q, ch_num, "generated"))
                    round_added += added
                    print(f"[round {rnd} ch {ch_num} b{batch_no}] got={len(res)} added={added} pool={len(all_questions)}")
                except Exception as exc:
                    print(f"[round {rnd} ERROR] ch={ch_num} b={batch_no}: {exc}")
        if round_added == 0:
            print(f"[round {rnd}] No new unique questions added, stopping early.")
            break

    # Balance A/B/C/D options and assign sequential IDs
    all_questions = balance_mcq_options(all_questions)
    for idx, q in enumerate(all_questions, start=1):
        q["id"] = f"jamb-english-wings-{idx:04d}"

    counts = {k: sum(1 for q in all_questions if q["answer"] == k) for k in ["A", "B", "C", "D"]}
    print(f"Total unique Wounds to Wings questions: {len(all_questions)} | Answer distribution: {counts}")

    wings_doc = {
        "title": "Wounds to Wings",
        "edition": "2027 Edition",
        "totalChapters": len(chapters_clean),
        "totalQuestions": len(all_questions),
        "chapters": chapters_clean,
        "questions": all_questions,
    }
    with open("wounds-to-wings.json", "w", encoding="utf-8") as f:
        json.dump(wings_doc, f, ensure_ascii=False, indent=2)

    # 5. Upload wings/wounds-to-wings.json to R2
    s3.put_object(
        Bucket=BUCKET,
        Key="wings/wounds-to-wings.json",
        Body=json.dumps(wings_doc, ensure_ascii=False).encode("utf-8"),
        ContentType="application/json",
    )
    print("Uploaded wings/wounds-to-wings.json to R2.")

    # 4. Patch past-questions/JAMB.tar.gz on R2 (replace Lekki Headmaster with Wounds to Wings)
    with tempfile.TemporaryDirectory() as tmp:
        tar_path = os.path.join(tmp, "JAMB.tar.gz")
        s3.download_file(BUCKET, "past-questions/JAMB.tar.gz", tar_path)
        extract_dir = os.path.join(tmp, "extract")
        os.makedirs(extract_dir, exist_ok=True)
        with tarfile.open(tar_path, "r:gz") as tf:
            tf.extractall(extract_dir)

        eng_path = os.path.join(extract_dir, "JAMB", "english.json")
        if not os.path.exists(eng_path):
            eng_path = os.path.join(extract_dir, "english.json")
        with open(eng_path, "r", encoding="utf-8") as f:
            eng_data = json.load(f)
        eng_qs = eng_data if isinstance(eng_data, list) else eng_data.get("questions", [])
        kept = []
        removed = 0
        for q in eng_qs:
            s = json.dumps(q).lower()
            is_old_novel = (
                q.get("group") == "novel"
                or str(q.get("id") or "").startswith("jamb-english-wings-")
                or (q.get("year") == 2025 and q.get("section") in (10, 20) and "novel" in str(q.get("section_title", "")).lower())
                or any(t in s for t in ["lekki", "adebepo", "bepo", "stardom", "ibidun gloss", "fafore", "ayesoro"])
            )
            if is_old_novel:
                removed += 1
            else:
                kept.append(q)

        # Append clean CBT-schema questions (strip chapter/source or keep if fine; keep clean)
        cbt_wings = [
            {k: v for k, v in q.items() if k not in ("chapter", "source")}
            for q in all_questions
        ]
        merged = kept + cbt_wings
        if isinstance(eng_data, list):
            eng_data = merged
        else:
            eng_data["questions"] = merged
        with open(eng_path, "w", encoding="utf-8") as f:
            json.dump(eng_data, f, ensure_ascii=False, indent=2)
        print(f"JAMB/english.json updated: removed={removed}, added={len(cbt_wings)}, total={len(merged)}")

        out_tar = os.path.join(tmp, "JAMB_new.tar.gz")
        with tarfile.open(out_tar, "w:gz") as tf:
            for root, _, files in os.walk(extract_dir):
                for fn in files:
                    full = os.path.join(root, fn)
                    rel = os.path.relpath(full, extract_dir)
                    tf.add(full, arcname=rel)
        s3.upload_file(out_tar, BUCKET, "past-questions/JAMB.tar.gz")
        print("Uploaded updated past-questions/JAMB.tar.gz to R2.")


if __name__ == "__main__":
    main()
