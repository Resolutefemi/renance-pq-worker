import json
import os
import boto3

R2_ENDPOINT = f"https://{os.environ['R2_ACCOUNT_ID']}.r2.cloudflarestorage.com"
s3 = boto3.client(
    "s3",
    endpoint_url=R2_ENDPOINT,
    aws_access_key_id=os.environ["R2_ACCESS_KEY_ID"],
    aws_secret_access_key=os.environ["R2_SECRET_ACCESS_KEY"],
    region_name="auto",
)
BUCKET = "renance"

def main():
    paginator = s3.get_paginator("list_objects_v2")
    keys = []
    for page in paginator.paginate(Bucket=BUCKET, Prefix="courses/"):
        for obj in page.get("Contents", []):
            if obj["Key"].endswith(".json"):
                keys.append((obj["Key"], obj["Size"]))
    keys.sort()
    print(f"TOTAL R2 packs under courses/: {len(keys)}", flush=True)

    total_units = 0
    with_quiz = 0
    with_theory = 0
    bad_packs = []
    thin_packs = []
    sample_printed = False

    for key, size in keys:
        try:
            raw = s3.get_object(Bucket=BUCKET, Key=key)["Body"].read()
            pack = json.loads(raw)
            lessons = pack.get("lessons") or {}
            if not lessons:
                bad_packs.append((key, "empty lessons"))
                continue
            total_units += len(lessons)
            words = 0
            q_units = 0
            t_units = 0
            for rec in lessons.values():
                notes = rec.get("notes") or []
                for n in notes:
                    words += len(str(n.get("body", "")).split())
                if rec.get("quiz") or rec.get("mcqs"):
                    q_units += 1
                if rec.get("theory"):
                    t_units += 1
            if q_units > 0:
                with_quiz += 1
            if t_units > 0:
                with_theory += 1
            avg_w = words / max(len(lessons), 1)
            if avg_w < 120:
                thin_packs.append((key, len(lessons), round(avg_w, 1)))

            if not sample_printed and ("Sets and Number" in key or "Basic Arabic" in key or "BIO 101" in str(pack.get("code", ""))):
                first_uid = next(iter(lessons))
                sample = {
                    "v": pack.get("v"),
                    "course_id": pack.get("course_id"),
                    "code": pack.get("code"),
                    "title": pack.get("title"),
                    "total_lessons": len(lessons),
                    "sample_unit_id": first_uid,
                    "sample_lesson": lessons[first_uid],
                }
                print("=== SAMPLE COURSE JSON ===", flush=True)
                print(json.dumps(sample, indent=2, ensure_ascii=False)[:6000], flush=True)
                print("=== END SAMPLE ===", flush=True)
                sample_printed = True
        except Exception as e:
            bad_packs.append((key, str(e)))

    print(f"SUMMARY: packs={len(keys)} total_units={total_units} packs_with_quiz={with_quiz} packs_with_theory={with_theory}", flush=True)
    print(f"BAD/CORRUPT packs: {len(bad_packs)} -> {bad_packs[:10]}", flush=True)
    print(f"THIN packs (<120 avg words/unit): {len(thin_packs)} -> {thin_packs[:10]}", flush=True)

if __name__ == "__main__":
    main()
