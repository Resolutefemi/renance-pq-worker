#!/usr/bin/env python3
"""
Upgraded Wikimedia Commons diagram enrichment pipeline for Renance courses.

Features:
- Reads R2 credentials strictly from environment variables (no hardcoded secrets).
- Supports both secondary (JAMB/WAEC/NECO) and university course packs on R2.
- Deduplicated shared diagram cache (`qimages/diagrams/<slug>.<ext>`) + attribution
  index (`qimages/diagrams_manifest.json`) so Biology and BIO 101 share assets.
- Two-pass Wikimedia Commons API search & scoring:
    * Prioritizes English, labeled SVG/PNG educational diagrams
    * Filters out tiny icons, huge scans, flags, coats of arms, and foreign-only labels
- Inline section placement: inserts markdown image directly into the best-matching
  note section (never dumped at the bottom of the whole lesson).
- Safe `--dry-run` / `--preview-html` pilot mode to inspect diagrams before writing R2.
"""

import argparse
import html
import json
import os
import re
import time
from pathlib import Path

import requests

WIKI_API = "https://commons.wikimedia.org/w/api.php"
HEADERS = {"User-Agent": "RenanceEduBot/1.0 (https://renance.app; contact@renance.app)"}

# Canonical visual concepts: (canonical_slug, search_query, regex_triggers)
VISUAL_CONCEPTS = [
    # Biology & Anatomy
    ("plant_cell", "plant cell diagram labeled en", r"\bplant\s+cell\b"),
    ("animal_cell", "animal cell structure diagram labeled", r"\banimal\s+cell\b"),
    ("cell_membrane", "cell membrane plasma membrane diagram labeled", r"\b(?:cell|plasma)\s+membrane\b|\bphospholipid\b"),
    ("prokaryotic_cell", "prokaryotic cell bacterium diagram labeled", r"\bprokaryot|\bbacteri(?:al|um)\s+cell\b"),
    ("mitosis", "mitosis phases diagram labeled", r"\bmitosis\b"),
    ("meiosis", "meiosis phases diagram labeled", r"\bmeiosis\b"),
    ("dna_structure", "DNA double helix structure diagram labeled", r"\bdna\b|\bdouble\s+helix\b"),
    ("hibiscus_flower", "flower anatomy diagram labeled", r"\b(?:flower|floral)\s+(?:structure|parts|anatomy)\b|\bhibiscus\b|\bpetals?\b.*\bstamen\b"),
    ("leaf_cross_section", "leaf tissue structure cross section diagram", r"\bleaf\s+(?:structure|cross|anatomy)\b|\bmesophyll\b|\bstomata\b"),
    ("root_cross_section", "plant root anatomy cross section diagram", r"\broot\s+(?:structure|cross|anatomy|tip)\b|\bxylem\b.*\bphloem\b"),
    ("stem_cross_section", "dicot monocot stem cross section diagram", r"\bstem\s+(?:structure|cross|anatomy)\b|\bvascular\s+bundle\b"),
    ("human_heart", "human heart anatomy diagram labeled", r"\bhuman\s+heart\b|\bheart\s+(?:structure|chambers|anatomy)\b|\bcardiac\s+cycle\b"),
    ("circulatory_system", "human circulatory system diagram labeled", r"\bcirculatory\s+system\b|\bdouble\s+circulation\b"),
    ("human_kidney", "kidney anatomy cross section diagram labeled", r"\bkidney\b|\bexcretory\s+system\b"),
    ("nephron", "nephron structure diagram labeled", r"\bnephron\b"),
    ("human_eye", "human eye anatomy diagram labeled", r"\b(?:human|mammalian)\s+eye\b|\bretina\b.*\blens\b"),
    ("human_ear", "human ear anatomy diagram labeled", r"\b(?:human|mammalian)\s+ear\b|\bcochlea\b"),
    ("human_brain", "human brain anatomy lobes diagram labeled", r"\b(?:human|mammalian)\s+brain\b|\bcerebr(?:um|ellum)\b"),
    ("neuron", "neuron structure diagram labeled", r"\bneuron\b|\bneurone\b|\bnerve\s+cell\b"),
    ("reflex_arc", "reflex arc diagram labeled", r"\breflex\s+arc\b|\breflex\s+action\b"),
    ("synapse", "synapse structure diagram labeled", r"\bsynapse\b|\bneurotransmitter\b"),
    ("human_skeleton", "human skeleton front labeled diagram", r"\b(?:human\s+)?skeleton\b|\baxial\s+skeleton\b|\bappendicular\b"),
    ("human_skull", "human skull anatomy diagram labeled", r"\b(?:human\s+)?skull\b|\bcranium\b"),
    ("synovial_joint", "synovial joint structure diagram labeled", r"\bsynovial\s+joint\b|\bball\s+and\s+socket\b"),
    ("digestive_system", "human digestive system diagram labeled", r"\bdigestive\s+system\b|\balimentary\s+canal\b"),
    ("respiratory_system", "human respiratory system diagram labeled", r"\brespiratory\s+system\b|\balveol(?:i|us)\b|\bgaseous\s+exchange\b"),
    ("human_tooth", "human tooth anatomy diagram labeled", r"\btooth\s+(?:structure|anatomy)\b|\bdentition\b|\benamel\b.*\bdentine\b"),
    ("human_skin", "human skin anatomy cross section diagram", r"\b(?:human|mammalian)\s+skin\b|\bepidermis\b.*\bdermis\b"),
    ("male_reproductive", "male reproductive system diagram labeled", r"\bmale\s+reproductive\b"),
    ("female_reproductive", "female reproductive system diagram labeled", r"\bfemale\s+reproductive\b|\bmenstrual\s+cycle\b"),
    ("amoeba", "amoeba structure diagram labeled", r"\bamoeba\b"),
    ("paramecium", "paramecium structure diagram labeled", r"\bparamecium\b"),
    ("euglena", "euglena structure diagram labeled", r"\beuglena\b"),
    ("spirogyra", "spirogyra cell structure diagram", r"\bspirogyra\b"),
    ("seed_germination", "seed germination epigeal hypogeal diagram", r"\bgermination\b|\bepigeal\b|\bhypogeal\b"),
    ("photosynthesis", "photosynthesis diagram chloroplasts light", r"\bphotosynthesis\b"),
    ("food_web", "food web ecosystem diagram", r"\bfood\s+web\b|\bfood\s+chain\b|\btrophic\s+level\b"),
    ("carbon_cycle", "carbon cycle diagram en", r"\bcarbon\s+cycle\b"),
    ("nitrogen_cycle", "nitrogen cycle diagram en", r"\bnitrogen\s+cycle\b"),
    ("water_cycle", "water cycle diagram en", r"\bwater\s+cycle\b|\bhydrological\s+cycle\b"),
    ("osmosis", "osmosis diagram semipermeable membrane", r"\bosmosis\b"),
    ("diffusion", "diffusion diagram concentration gradient", r"\bdiffusion\b"),
    ("endocrine_system", "endocrine system glands diagram labeled", r"\bendocrine\s+system\b|\bpituitary\b|\bthyroid\b"),
    # Chemistry
    ("atom_structure", "atom structure diagram proton neutron electron", r"\batomic\s+structure\b|\bbohr\s+model\b"),
    ("periodic_table", "periodic table of elements diagram", r"\bperiodic\s+table\b"),
    ("titration", "acid base titration setup diagram", r"\btitration\b|\bburette\b"),
    ("distillation", "fractional distillation apparatus diagram", r"\bdistillation\b"),
    ("electrolysis", "electrolysis cell diagram anode cathode", r"\belectrolysis\b|\belectrolytic\s+cell\b"),
    ("benzene_ring", "benzene structure resonance diagram", r"\bbenzene\b|\baromatic\s+hydrocarbon\b"),
    # Physics & Engineering
    ("wave_properties", "transverse wave diagram wavelength amplitude", r"\btransverse\s+wave\b|\bwavelength\b.*\bamplitude\b"),
    ("longitudinal_wave", "longitudinal wave compression rarefaction diagram", r"\blongitudinal\s+wave\b|\bcompression\b.*\brarefaction\b"),
    ("electromagnetic_spectrum", "electromagnetic spectrum diagram", r"\belectromagnetic\s+spectrum\b"),
    ("simple_pendulum", "simple pendulum diagram forces", r"\bsimple\s+pendulum\b"),
    ("vernier_caliper", "vernier caliper diagram labeled", r"\bvernier\s+caliper\b"),
    ("micrometer", "micrometer screw gauge diagram labeled", r"\bmicrometer\s+screw\b"),
    ("ohms_law_circuit", "simple electric circuit diagram battery resistor", r"\bohm'?s\s+law\b|\bseries\s+and\s+parallel\b"),
    ("pulley_system", "pulley system mechanical advantage diagram", r"\bpulley\b"),
    ("lens_ray_diagram", "convex lens ray diagram labeled", r"\bconvex\s+lens\b|\bconcave\s+mirror\b|\bray\s+diagram\b"),
    ("prism_dispersion", "prism light dispersion spectrum diagram", r"\bdispersion\s+of\s+light\b|\btriangular\s+prism\b"),
    ("transformer", "electrical transformer diagram primary secondary", r"\btransformer\b"),
    # Geography & Economics
    ("rock_cycle", "rock cycle diagram en", r"\brock\s+cycle\b"),
    ("earth_layers", "earth internal structure layers diagram", r"\blayers\s+of\s+the\s+earth\b|\bcrust\b.*\bmantle\b.*\bcore\b"),
    ("supply_demand", "supply and demand equilibrium graph diagram", r"\bsupply\s+and\s+demand\b|\bequilibrium\s+price\b"),
    ("circular_flow", "circular flow of income diagram", r"\bcircular\s+flow\s+of\s+income\b"),
]

COMPILED_CONCEPTS = [
    (slug, query, re.compile(pattern, re.IGNORECASE))
    for slug, query, pattern in VISUAL_CONCEPTS
]

REJECT_TITLE_WORDS = (
    "flag", "coat of arms", "logo", "icon", "stamp", "coin", "seal",
    "statue", "sculpture", "painting", "portrait", "map of", "locator",
    "-de.", "_de.", "-fr.", "_fr.", "-ru.", "_ru.", "-es.", "_es.",
    "-pt.", "_pt.", "-it.", "_it.", "-ja.", "_ja.", "-zh.", "_zh.",
    "-ar.", "_ar.", "-nl.", "_nl.", "-pl.", "_pl.", "unlabeled", "unlabelled",
    "blank", "tamil", "hindi", "bengali", "arabic", "french", "german",
    "spanish", "russian", "chinese", "japanese", "catalan", "esperanto",
    "polish", "dutch", "portuguese", "italian", "korean", "turkish", "urdu",
    "telugu", "malayalam", "greek", "persian", "hebrew", "swedish",
)

# Match numbered-only / key-only diagram titles (e.g. "Anatomy of the Human Ear-Number.svg")
REJECT_NUMBERED_RE = re.compile(
    r"(?:[-_ (](?:number|numbered|num|unlabelled|unlabeled|blank|key)[-_ ).]|"
    r"(?:number|numbered|unlabelled|unlabeled|blank)\.(?:svg|png|jpe?g)$)",
    re.IGNORECASE,
)

# Match non-English two-letter language tags before file extension (e.g. -bn.svg, -eo.svg, -ca.svg)
NON_EN_SUFFIX_RE = re.compile(r"[-_ ]([a-z]{2})\.(?:svg|png|jpe?g)$", re.IGNORECASE)

PREFER_TITLE_WORDS = (
    "diagram", "labeled", "labelled", "structure", "anatomy", "cross section",
    "cycle", "en.svg", "_en.", "-en.", "simple", "parts",
)


def strip_html(raw: str) -> str:
    if not raw:
        return ""
    return html.unescape(re.sub(r"<[^>]+>", " ", raw)).strip()


def extract_numbered_legend(raw_desc: str, max_items: int = 16) -> str:
    """Extract '1 = ... 2 = ...' or '1. ... 2. ...' legend captions from Wikimedia ImageDescription."""
    text = strip_html(raw_desc)
    if not text:
        return ""
    text = re.sub(r"\s+", " ", text)
    # Pattern: 1 = Foo, 2 = Bar or 1: Foo 2: Bar or 1. Foo 2. Bar
    matches = re.findall(
        r"\b(\d{1,2})\s*[=:\.]\s*([^;,\n]{2,45}?)(?=[,;]\s*\d{1,2}\s*[=:\.]|\s+\d{1,2}\s*[=:\.]|[;\n]|$)",
        text,
    )
    cleaned = []
    seen = set()
    for num, label in matches:
        lbl = label.strip(" .,-:;")
        if not lbl or len(lbl) < 2 or num in seen:
            continue
        if lbl.lower() in ("the", "and", "see", "file", "http", "https"):
            continue
        seen.add(num)
        cleaned.append(f"{num}: {lbl}")
        if len(cleaned) >= max_items:
            break
    # Require at least 3 numbered entries so normal prose like "Fig. 1" doesn't trigger
    return "; ".join(cleaned) if len(cleaned) >= 3 else ""


def score_candidate(title: str, info: dict, query: str, allow_numbered: bool = False) -> float:
    mime = info.get("mime", "")
    if mime not in ("image/svg+xml", "image/png", "image/jpeg"):
        return -999.0

    size = int(info.get("size", 0) or 0)
    width = int(info.get("width", 0) or 0)
    height = int(info.get("height", 0) or 0)
    if size < 2000 or size > 5_000_000:
        return -999.0
    if width < 220 or height < 180:
        return -999.0

    tl = title.lower()
    if any(bad in tl for bad in REJECT_TITLE_WORDS):
        return -999.0
    if REJECT_NUMBERED_RE.search(tl):
        if not allow_numbered:
            return -999.0
    lang_m = NON_EN_SUFFIX_RE.search(tl)
    if lang_m and lang_m.group(1) != "en":
        return -999.0

    score = 0.0
    # Prefer crisp SVGs and PNGs over JPEGs (which are often photos)
    if mime == "image/svg+xml":
        score += 35.0
    elif mime == "image/png":
        score += 22.0
    else:
        score += 5.0

    # Strongly prefer explicitly English-labeled diagrams
    if re.search(r"[-_ (]en[-_ ).]", tl):
        score += 20.0

    # Prefer reasonable landscape/square educational aspect ratios
    ratio = width / max(height, 1)
    if 0.65 <= ratio <= 2.1:
        score += 12.0
    else:
        score -= 10.0

    for kw in PREFER_TITLE_WORDS:
        if kw in tl:
            score += 6.0

    extmeta = info.get("extmetadata", {}) or {}
    raw_desc = (extmeta.get("ImageDescription") or {}).get("value", "")
    desc = strip_html(raw_desc).lower()
    if "english" in desc or "diagram" in desc or "labeled" in desc:
        score += 6.0

    # Penalize numbered-only fallbacks so text-labeled diagrams always win when available
    if REJECT_NUMBERED_RE.search(tl):
        score -= 22.0
        if extract_numbered_legend(raw_desc):
            score += 8.0

    # Require at least one core concept keyword in the file title so we never
    # match unrelated diagrams like insect wing veins for a flower query.
    ignore = {"diagram", "labeled", "labelled", "structure", "anatomy", "cross", "section", "phases", "parts", "front", "the", "and", "with"}
    q_words = [w for w in re.findall(r"[a-z]{3,}", query.lower()) if w not in ignore]
    title_hits = sum(1 for w in q_words if w in tl)
    if q_words and title_hits == 0:
        return -999.0

    for w in q_words:
        if w in tl:
            score += 12.0
        elif w in desc:
            score += 3.0

    return score


def _wiki_get(params: dict) -> dict | None:
    for attempt in range(3):
        try:
            r = requests.get(WIKI_API, params=params, headers=HEADERS, timeout=15)
            if r.status_code == 200:
                return r.json()
            if r.status_code in (429, 503):
                time.sleep(1.5 * (attempt + 1))
                continue
            return None
        except Exception:
            time.sleep(1.0 * (attempt + 1))
    return None


def search_wikimedia_best(query: str) -> dict | None:
    # Try concise clean queries (dropping overly strict "labeled" on retry).
    clean_q = re.sub(r"\b(?:labeled|labelled|en)\b", "", query, flags=re.IGNORECASE)
    clean_q = re.sub(r"\s+", " ", clean_q).strip()
    queries = [clean_q]
    if clean_q != query:
        queries.append(query)
    short_q = " ".join([w for w in clean_q.split() if w.lower() not in ("diagram", "anatomy", "structure", "phases", "cross", "section", "front")][:2])
    if short_q and short_q not in queries:
        queries.append(short_q + " diagram")

    best = None
    best_score = -1.0
    fallback = None
    fallback_score = -1.0
    seen_titles = set()

    def _build_entry(title: str, info: dict, sc: float, is_numbered: bool) -> dict:
        extmeta = info.get("extmetadata", {}) or {}
        mime = info.get("mime", "")
        ext = ".svg" if mime == "image/svg+xml" else (".png" if mime == "image/png" else ".jpg")
        dl_url = info.get("url", "")
        if mime != "image/svg+xml" and info.get("thumburl") and int(info.get("width", 0) or 0) > 1200:
            dl_url = info["thumburl"]
        raw_desc = (extmeta.get("ImageDescription") or {}).get("value", "")
        legend = extract_numbered_legend(raw_desc) if is_numbered else ""
        return {
            "title": title,
            "url": dl_url,
            "source_page": info.get("descriptionurl", ""),
            "mime": mime,
            "ext": ext,
            "width": info.get("width", 0),
            "height": info.get("height", 0),
            "size": info.get("size", 0),
            "license": strip_html((extmeta.get("LicenseShortName") or {}).get("value", "CC")),
            "artist": strip_html((extmeta.get("Artist") or {}).get("value", "Wikimedia Commons")),
            "score": round(sc, 1),
            "is_numbered": is_numbered,
            "legend": legend,
        }

    for q in queries:
        data1 = _wiki_get({
            "action": "query",
            "list": "search",
            "srnamespace": 6,
            "srsearch": f"{q} filetype:drawing|bitmap",
            "srlimit": 12,
            "format": "json",
        })
        if not data1:
            continue
        hits = [h["title"] for h in data1.get("query", {}).get("search", []) if h["title"] not in seen_titles]
        if not hits:
            continue
        seen_titles.update(hits)

        data2 = _wiki_get({
            "action": "query",
            "titles": "|".join(hits[:12]),
            "prop": "imageinfo",
            "iiprop": "url|mime|size|dimensions|extmetadata",
            "iiurlwidth": 960,
            "format": "json",
        })
        if not data2:
            continue

        for page in data2.get("query", {}).get("pages", {}).values():
            title = page.get("title", "")
            infos = page.get("imageinfo", [])
            if not infos:
                continue
            info = infos[0]
            is_num = bool(REJECT_NUMBERED_RE.search(title))
            if not is_num:
                sc = score_candidate(title, info, clean_q, allow_numbered=False)
                if sc > best_score:
                    best_score = sc
                    best = _build_entry(title, info, sc, is_numbered=False)
            else:
                sc = score_candidate(title, info, clean_q, allow_numbered=True)
                if sc > fallback_score:
                    fallback_score = sc
                    fallback = _build_entry(title, info, sc, is_numbered=True)
        if best_score >= 55.0:
            break

    if best and best_score >= 25.0:
        return best
    if fallback and fallback_score >= 20.0:
        return fallback
    return None


def resolve_diagram_placeholder(query: str, index_entries: list[dict], domain: str | None = None, min_score: float = 0.5) -> dict | None:
    """Match an AI-emitted `[[DIAGRAM: keywords]]` placeholder against diagrams_index.json entries."""
    q_tokens = {t for t in re.findall(r"[a-z0-9]{3,}", query.lower()) if t not in {"diagram", "labeled", "labelled", "image", "chart", "figure", "the", "and", "for", "with"}}
    if not q_tokens:
        return None
    best = None
    best_score = 0.0
    for entry in index_entries:
        if domain and entry.get("domain") and entry["domain"] != domain:
            continue
        kw_tokens = set()
        for kw in entry.get("kw", []):
            kw_tokens.update(re.findall(r"[a-z0-9]{3,}", str(kw).lower()))
        kw_tokens.update(re.findall(r"[a-z0-9]{3,}", str(entry.get("id", "")).replace("_", " ").lower()))
        if not kw_tokens:
            continue
        overlap = len(q_tokens & kw_tokens)
        if overlap == 0:
            continue
        sc = overlap / len(q_tokens)
        if sc > best_score:
            best_score = sc
            best = entry
    return best if best_score >= min_score else None


def build_index_entries(manifest: dict) -> list[dict]:
    """Build compact AI-searchable index entries from the full R2 manifest."""
    entries = []
    for slug, meta in sorted(manifest.items()):
        kw = list(meta.get("keywords") or [])
        if not kw:
            kw = [w for w in slug.replace("_", " ").split() if len(w) >= 3]
        item = {
            "id": slug,
            "url": meta.get("path", ""),
            "kw": kw[:10],
            "domain": meta.get("domain", "general"),
        }
        if meta.get("legend"):
            item["legend"] = meta["legend"]
        entries.append(item)
    return entries


def find_best_concepts_for_lesson(lesson: dict, max_per_unit: int = 2) -> list[tuple[int, str, str]]:
    """Return list of (note_index, concept_slug, query) matched directly in the note sections."""
    notes = lesson.get("notes", []) or []
    found = []
    used_slugs = set()

    for idx, note in enumerate(notes):
        heading = note.get("heading", "")
        body = note.get("body", "")
        text = f"{heading}\n{body}"
        for slug, query, rx in COMPILED_CONCEPTS:
            if slug in used_slugs:
                continue
            if rx.search(heading) or (idx == 0 and rx.search(lesson.get("title", ""))) or rx.search(body):
                found.append((idx, slug, query))
                used_slugs.add(slug)
                if len(found) >= max_per_unit:
                    return found
    return found


def render_preview_html(results: list[dict], out_path: Path):
    cards = []
    for r in results:
        meta = r["diagram"]
        cards.append(f"""
        <div class="card">
          <div class="meta">
            <span class="badge">{html.escape(r['slug'])}</span>
            <span class="unit">{html.escape(r['mime'].replace('image/', '').upper())} • {meta['width']}×{meta['height']} • score {meta['score']}</span>
          </div>
          <h3>{html.escape(meta['title'].replace('File:', ''))}</h3>
          <div class="img-wrap">
            <img src="{html.escape(meta['url'])}" alt="{html.escape(r['slug'])}" loading="lazy"/>
          </div>
          <p class="credit">License: {html.escape(meta['license'])} • <a href="{html.escape(meta['source_page'])}" target="_blank">Wikimedia source</a></p>
        </div>""")
    doc = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<title>Renance Diagram Pilot Preview (Wikimedia Commons)</title>
<style>
  body {{ font-family: system-ui, -apple-system, sans-serif; background: #0f172a; color: #f8fafc; margin: 0; padding: 24px; }}
  h1 {{ margin: 0 0 6px; font-size: 22px; }}
  .sub {{ color: #94a3b8; margin: 0 0 20px; font-size: 14px; }}
  .grid {{ display: grid; grid-template-columns: repeat(auto-fill, minmax(320px, 1fr)); gap: 16px; }}
  .card {{ background: #1e293b; border: 1px solid #334155; border-radius: 14px; padding: 14px; display: flex; flex-direction: column; gap: 8px; }}
  .meta {{ display: flex; justify-content: space-between; align-items: center; gap: 8px; font-size: 11px; }}
  .badge {{ background: #0f766e; color: #fff; padding: 3px 8px; border-radius: 999px; font-weight: 700; text-transform: uppercase; }}
  .unit {{ color: #94a3b8; }}
  h3 {{ margin: 0; font-size: 13px; color: #e2e8f0; word-break: break-word; }}
  .img-wrap {{ background: #ffffff; border-radius: 10px; padding: 10px; display: flex; align-items: center; justify-content: center; min-height: 200px; max-height: 280px; overflow: hidden; }}
  img {{ max-width: 100%; max-height: 250px; object-fit: contain; }}
  .credit {{ margin: 0; font-size: 11px; color: #94a3b8; }}
  a {{ color: #38bdf8; text-decoration: none; }}
</style>
</head>
<body>
  <h1>Renance Diagram Pilot Preview — Biology (Wikimedia Commons)</h1>
  <p class="sub">{len(results)} verified open-license diagrams ranked by English labels, SVG/PNG clarity, and concept match.</p>
  <div class="grid">{''.join(cards)}</div>
</body>
</html>"""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(doc, encoding="utf-8")


def get_s3():
    import boto3
    return boto3.client(
        "s3",
        endpoint_url=f"https://{os.environ['R2_ACCOUNT_ID']}.r2.cloudflarestorage.com",
        aws_access_key_id=os.environ["R2_ACCESS_KEY_ID"],
        aws_secret_access_key=os.environ["R2_SECRET_ACCESS_KEY"],
        region_name="auto",
    )


def main():
    parser = argparse.ArgumentParser(description="Enrich Renance R2 course packs with verified Wikimedia diagrams")
    parser.add_argument("--subject", default="Biology", help="Course title on R2 (e.g. Biology, Chemistry, Physics)")
    parser.add_argument("--dry-run", action="store_true", help="Search and score diagrams without modifying R2")
    parser.add_argument("--pilot-slugs", default="", help="Comma-separated concept slugs for quick dry-run pilot")
    parser.add_argument("--preview-html", default="", help="Path to write HTML preview report")
    parser.add_argument("--limit", type=int, default=0, help="Optional max units to enrich")
    args = parser.parse_args()

    if args.dry_run and args.pilot_slugs:
        slugs = {s.strip() for s in args.pilot_slugs.split(",") if s.strip()}
        targets = [(slug, q) for slug, q, _ in VISUAL_CONCEPTS if slug in slugs]
        results = []
        for slug, query in targets:
            found = search_wikimedia_best(query)
            if found:
                print(f"[OK] {slug:20s} -> {found['title']} ({found['mime']}, score={found['score']})")
                results.append({"slug": slug, "mime": found["mime"], "diagram": found})
            else:
                print(f"[MISS] {slug}")
            time.sleep(0.2)
        if args.preview_html:
            render_preview_html(results, Path(args.preview_html))
            print(f"Wrote preview HTML: {args.preview_html}")
        return

    bucket = os.environ.get("R2_BUCKET", "renance")
    s3 = get_s3()
    manifest_key = "qimages/diagrams_manifest.json"
    try:
        manifest = json.loads(s3.get_object(Bucket=bucket, Key=manifest_key)["Body"].read())
    except Exception:
        manifest = {}

    r2_key = f"courses/{args.subject}.json"
    pack = json.loads(s3.get_object(Bucket=bucket, Key=r2_key)["Body"].read())
    lessons = pack.get("lessons", {})

    attached = 0
    processed = 0
    for uid, lesson in lessons.items():
        if args.limit and processed >= args.limit:
            break
        matches = find_best_concepts_for_lesson(lesson, max_per_unit=2)
        if not matches:
            continue
        processed += 1

        for note_idx, slug, query in matches:
            entry = manifest.get(slug)
            if not entry:
                found = search_wikimedia_best(query)
                if not found:
                    continue
                if args.dry_run:
                    print(f"[DRY] {uid} -> notes[{note_idx}] <- {slug} ({found['title']}, score={found['score']})")
                    continue
                img_resp = requests.get(found["url"], headers=HEADERS, timeout=25)
                if img_resp.status_code != 200 or len(img_resp.content) < 1000:
                    continue
                filename = f"{slug}{found['ext']}"
                s3.put_object(
                    Bucket=bucket,
                    Key=f"qimages/diagrams/{filename}",
                    Body=img_resp.content,
                    ContentType=found["mime"],
                )
                entry = {
                    "path": f"/qimages/diagrams/{filename}",
                    "title": found["title"],
                    "license": found["license"],
                    "artist": found["artist"],
                    "source_page": found["source_page"],
                    "mime": found["mime"],
                    "domain": args.subject.lower().replace(" ", "_"),
                }
                if found.get("is_numbered"):
                    entry["is_numbered"] = True
                if found.get("legend"):
                    entry["legend"] = found["legend"]
                manifest[slug] = entry
                time.sleep(0.2)

            notes = lesson.get("notes", [])
            if note_idx < len(notes):
                img_md = f"\n\n![{slug.replace('_', ' ').title()} Diagram]({entry['path']})"
                if entry.get("legend"):
                    img_md += f"\n\n*Key: {entry['legend']}*"
                if entry["path"] not in notes[note_idx].get("body", ""):
                    notes[note_idx]["body"] = notes[note_idx].get("body", "").rstrip() + img_md
                    attached += 1

    if not args.dry_run and attached > 0:
        s3.put_object(
            Bucket=bucket,
            Key=manifest_key,
            Body=json.dumps(manifest, ensure_ascii=False, indent=2).encode("utf-8"),
            ContentType="application/json",
        )
        index_entries = build_index_entries(manifest)
        s3.put_object(
            Bucket=bucket,
            Key="qimages/diagrams_index.json",
            Body=json.dumps(index_entries, ensure_ascii=False, separators=(",", ":")).encode("utf-8"),
            ContentType="application/json",
        )
        s3.put_object(
            Bucket=bucket,
            Key=r2_key,
            Body=json.dumps(pack, ensure_ascii=False, separators=(",", ":")).encode("utf-8"),
            ContentType="application/json",
        )
    print(f"Done ({args.subject}): attached={attached}, manifest_diagrams={len(manifest)}, dry_run={args.dry_run}")


if __name__ == "__main__":
    main()
