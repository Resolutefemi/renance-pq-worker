import json
import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import boto3
import requests

import os

R2_ENDPOINT = f"https://{os.environ['R2_ACCOUNT_ID']}.r2.cloudflarestorage.com"
R2_AK = os.environ["R2_ACCESS_KEY_ID"]
R2_SK = os.environ["R2_SECRET_ACCESS_KEY"]
BUCKET = os.environ.get("R2_BUCKET", "renance")

WIKI_API = "https://commons.wikimedia.org/w/api.php"
HEADERS = {"User-Agent": "RenanceEduBot/1.0 (https://renance.app; contact@renance.app)"}

VISUAL_KEYWORDS = (
    "cell", "heart", "skull", "skeleton", "flower", "leaf", "root", "stem",
    "kidney", "nephron", "eye", "ear", "brain", "nervous", "neuron", "digestive",
    "respiratory", "lungs", "mitosis", "meiosis", "dna", "chromosome", "amoeba",
    "paramecium", "euglena", "spirogyra", "moss", "fern", "tooth", "teeth",
    "skin", "liver", "reproductive", "placenta", "germination", "photosynthesis",
    "food web", "food chain", "carbon cycle", "nitrogen cycle", "water cycle",
    "osmosis", "diffusion", "synapse", "reflex", "bone", "joint", "muscle",
    "blood", "circulatory", "excretory", "endocrine", "pollination", "seed",
)


def needs_diagram(title: str) -> bool:
    tl = title.lower()
    return any(k in tl for k in VISUAL_KEYWORDS)


def search_wikimedia_diagram(query: str) -> tuple[str, bytes, str] | None:
    params = {
        "action": "query",
        "list": "search",
        "srnamespace": 6,
        "srsearch": f"{query} diagram filetype:bitmap|drawing",
        "srlimit": 5,
        "format": "json",
    }
    r = requests.get(WIKI_API, params=params, headers=HEADERS, timeout=15)
    if r.status_code != 200:
        return None
    hits = r.json().get("query", {}).get("search", [])
    if not hits:
        return None
    titles = "|".join(h["title"] for h in hits)
    r2 = requests.get(
        WIKI_API,
        params={
            "action": "query",
            "titles": titles,
            "prop": "imageinfo",
            "iiprop": "url|mime|size",
            "format": "json",
        },
        headers=HEADERS,
        timeout=15,
    )
    if r2.status_code != 200:
        return None
    pages = r2.json().get("query", {}).get("pages", {}).values()
    for p in pages:
        for info in p.get("imageinfo", []):
            mime = info.get("mime", "")
            url = info.get("url", "")
            if mime in ("image/svg+xml", "image/png", "image/jpeg") and url:
                ext = ".svg" if mime == "image/svg+xml" else (".png" if mime == "image/png" else ".jpg")
                img_resp = requests.get(url, headers=HEADERS, timeout=20)
                if img_resp.status_code == 200 and len(img_resp.content) > 1000:
                    return ext, img_resp.content, mime
    return None


def main():
    s3 = boto3.client("s3", endpoint_url=R2_ENDPOINT, aws_access_key_id=R2_AK, aws_secret_access_key=R2_SK, region_name="auto")
    r2_key = "courses/Biology.json"
    pack = json.loads(s3.get_object(Bucket=BUCKET, Key=r2_key)["Body"].read())
    lessons = pack["lessons"]

    targets = [(uid, u["title"]) for uid, u in lessons.items() if needs_diagram(u["title"])]
    print(f"Biology visual units to enrich: {len(targets)}/{len(lessons)}", flush=True)

    attached = 0
    for uid, title in targets:
        # Clean query: take first clause before colon/parenthesis
        q = re.split(r"[:(]", title)[0].strip()
        try:
            res = search_wikimedia_diagram(q)
            if not res:
                continue
            ext, data, mime = res
            img_name = f"wiki_{uid.lower().replace('-', '_')}{ext}"
            s3.put_object(Bucket=BUCKET, Key=f"qimages/{img_name}", Body=data, ContentType=mime)
            notes = lessons[uid].get("notes", [])
            if notes:
                img_md = f"\n\n![{q}](/qimages/{img_name})"
                if img_md not in notes[0]["body"]:
                    notes[0]["body"] = notes[0]["body"].rstrip() + img_md
                    attached += 1
                    if attached % 10 == 0:
                        print(f"  Attached {attached} Wikimedia diagrams...", flush=True)
        except Exception:
            pass
        time.sleep(0.2)

    body = json.dumps(pack, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    s3.put_object(Bucket=BUCKET, Key=r2_key, Body=body, ContentType="application/json")
    print(f"Done! Attached {attached} Wikimedia diagrams to {r2_key}", flush=True)


if __name__ == "__main__":
    main()
