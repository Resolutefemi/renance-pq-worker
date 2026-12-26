#!/usr/bin/env python3
"""
Build a 1,500-2,000+ clean English-labeled SVG diagram taxonomy from
Wikimedia Commons using targeted educational search queries + curated categories.

Outputs:
- `diagrams_taxonomy.json`: Full metadata (slug, domain, subjects, title,
  Wikimedia URL, license, artist, keywords, optional legend)
- `diagrams_index_seed.json`: Compact AI-searchable index (`id`, `domain`,
  `subjects`, `kw`, `url`) for R2 upload and `[[DIAGRAM: ...]]` matching.

Usage:
  python3 build_diagrams_taxonomy.py --target 1800 --out-dir .
"""

import argparse
import json
import re
import time
from pathlib import Path

from attach_diagrams import (
    NON_EN_SUFFIX_RE,
    REJECT_NUMBERED_RE,
    REJECT_TITLE_WORDS,
    _wiki_get,
    extract_numbered_legend,
    strip_html,
)

# Domain -> (subjects, [concise 2-3 word Wikimedia SVG search queries])
# Wikimedia srsearch ANDs all terms together, so keep each query focused on ONE concept.
DOMAIN_QUERIES: dict[str, tuple[list[str], list[str]]] = {
    "biology": (
        ["BIO", "AGR", "MED", "NUR", "ZOO", "BOT"],
        [
            "human anatomy", "human heart", "human eye", "human ear",
            "human brain", "digestive system", "respiratory system",
            "circulatory system", "nervous system", "human skeleton",
            "human skull", "synovial joint", "human kidney", "nephron",
            "plant cell", "animal cell", "cell membrane", "mitosis",
            "meiosis", "dna helix", "flower diagram", "leaf anatomy",
            "photosynthesis", "cellular respiration", "carbon cycle",
            "nitrogen cycle", "food web", "neuron", "reflex arc",
            "synapse", "human tooth", "human skin", "amoeba",
            "paramecium", "endocrine system", "reproductive system",
            "antibody", "blood vessel", "prokaryotic cell", "chloroplast",
        ],
    ),
    "chemistry": (
        ["CHM", "BCH", "CHE"],
        [
            "chemistry diagram", "atomic orbital", "periodic table",
            "bohr model", "covalent bond", "ionic bond", "titration",
            "distillation", "electrolysis", "phase diagram",
            "activation energy", "benzene ring", "amino acid",
            "crystal lattice", "chromatography", "galvanic cell",
            "hydrogen bond", "lewis structure", "molecular geometry",
            "electron configuration", "laboratory glassware", "acid base",
            "buffer curve", "reaction coordinate", "polymer structure",
        ],
    ),
    "physics": (
        ["PHY", "EEE", "MEE"],
        [
            "physics diagram", "transverse wave", "longitudinal wave",
            "convex lens", "concave mirror", "light refraction",
            "prism dispersion", "electromagnetic spectrum", "magnetic field",
            "solenoid", "electromagnetic induction", "inclined plane",
            "free body diagram", "simple pendulum", "harmonic motion",
            "carnot cycle", "nuclear fission", "nuclear fusion",
            "photoelectric effect", "solar system", "solar eclipse",
            "pulley system", "lever", "doppler effect", "standing wave",
            "wave interference", "capacitor", "diffraction",
        ],
    ),
    "mathematics": (
        ["MTH", "STA", "CSC"],
        [
            "geometry triangle", "unit circle", "pythagorean theorem",
            "sine cosine", "derivative graph", "integral area",
            "normal distribution", "venn diagram", "probability tree",
            "graph theory", "binary tree", "parabola", "ellipse",
            "hyperbola", "vector addition", "coordinate plane",
            "box plot", "histogram", "matrix", "polyhedron",
            "circle theorem", "conic section", "linear function",
        ],
    ),
    "computer_science": (
        ["CSC", "SEN", "IFS", "CYB", "EEE"],
        [
            "network topology", "osi model", "logic gate", "truth table",
            "cpu architecture", "pipeline", "linked list", "hash table",
            "stack queue", "sorting algorithm", "state machine",
            "er diagram", "relational database", "public key",
            "encryption", "tcp handshake", "client server", "flowchart",
            "virtual memory", "deadlock", "compiler", "neural network",
        ],
    ),
    "engineering": (
        ["EEE", "MEE", "CVE", "CHE", "PHY"],
        [
            "circuit diagram", "electronic circuit", "op amp", "transistor",
            "mosfet", "diode", "transformer", "electric motor",
            "bending moment", "shear stress", "four stroke engine",
            "steam turbine", "truss bridge", "pid controller",
            "feedback loop", "heat exchanger", "pn junction", "solar cell",
            "wheatstone bridge", "rectifier", "flip flop", "multiplexer",
        ],
    ),
    "geography_earth": (
        ["GEO", "GLG", "AGR", "ENV"],
        [
            "earth layers", "plate tectonics", "subduction zone", "volcano",
            "rock cycle", "water cycle", "river delta", "aquifer",
            "atmosphere layers", "greenhouse effect", "weather front",
            "cyclone", "soil profile", "ocean current", "moon phases",
            "earthquake fault", "glacier", "erosion", "karst", "tsunami",
        ],
    ),
    "economics_business": (
        ["ECN", "ACC", "BUS", "FIN", "COM"],
        [
            "supply demand", "circular flow", "marginal cost",
            "monopoly", "indifference curve", "budget line",
            "business cycle", "aggregate demand", "phillips curve",
            "production possibility", "lorenz curve", "price elasticity",
            "deadweight loss", "is lm", "laffer curve", "pareto",
            "break even", "market equilibrium", "tax incidence",
        ],
    ),
}

STOPWORDS = {
    "file", "svg", "png", "jpg", "jpeg", "diagram", "diagrams", "labeled",
    "labelled", "english", "en", "simple", "vector", "image", "chart",
    "figure", "fig", "the", "and", "for", "with", "from", "into", "over",
    "that", "this", "are", "was", "has", "have", "its", "of", "in", "on",
    "to", "by", "at", "an", "as", "or", "is", "commons", "wikimedia",
    "wikipedia", "version", "modified", "clean", "alt", "xml",
}

# Reject 3-letter non-English Wikimedia language suffixes (e.g. -nan.svg, -syc.svg, -yue.svg)
# and common non-English / off-topic terms spotted in sampling.
BAD_LANG3_RE = re.compile(
    r"[-_ ](?:nan|syc|yue|wuu|hak|cdo|gan|lzh|arz|ckb|bcl|ceb|ilo|war|pam|vec|scn|nap|pms|lmo|fur|nds|bar|als|ksh|frr|stq|hsb|dsb|rue|szl|csb|ast|ext|mwl|glk|mzn|azb|bcc|pnb|skr|hif|mai|bho|new|gom|sat|bpy|as|bn|ta|te|ml|kn|mr|gu|pa|or)\.(?:svg|png|jpe?g)$",
    re.IGNORECASE,
)
BAD_EXTRA_RE = re.compile(
    r"\b(?:chemie|der|die|das|und|fuer|über|longitud|canal|esquema|diagrama|schéma|carte|karte|court|courts|appeals|circuit\s+map|quiz\d+)\b",
    re.IGNORECASE,
)


def slugify(title: str) -> str:
    name = re.sub(r"^File:", "", title, flags=re.IGNORECASE)
    name = re.sub(r"\.(?:svg|png|jpe?g)$", "", name, flags=re.IGNORECASE)
    name = re.sub(r"[-_ (]en[-_ ).]*$", "", name, flags=re.IGNORECASE)
    name = re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")
    return name[:72] or "diagram"


def extract_keywords(title: str, desc: str, domain: str, max_kw: int = 12) -> list[str]:
    clean_title = re.sub(r"^File:", "", title, flags=re.IGNORECASE)
    clean_title = re.sub(r"\.(?:svg|png|jpe?g)$", "", clean_title, flags=re.IGNORECASE)
    tokens_title = re.findall(r"[a-zA-Z]{3,}", clean_title.replace("_", " ").replace("-", " "))
    tokens_desc = re.findall(r"[a-zA-Z]{4,}", strip_html(desc)[:240])
    kws: list[str] = []
    seen: set[str] = set()
    for t in tokens_title + tokens_desc:
        tl = t.lower()
        if tl in STOPWORDS or tl in seen:
            continue
        seen.add(tl)
        kws.append(tl)
        if len(kws) >= max_kw:
            break
    if domain not in seen:
        kws.append(domain)
    return kws


def is_clean_english_svg(title: str, info: dict, allow_png: bool = False) -> tuple[bool, bool, str]:
    """Return (accepted, is_numbered, legend)."""
    mime = info.get("mime", "")
    allowed = ("image/svg+xml", "image/png") if allow_png else ("image/svg+xml",)
    if mime not in allowed:
        return False, False, ""

    size = int(info.get("size", 0) or 0)
    width = int(info.get("width", 0) or 0)
    height = int(info.get("height", 0) or 0)
    if size < 2000 or size > 4_000_000:
        return False, False, ""
    if width < 220 or height < 160:
        return False, False, ""
    ratio = width / max(height, 1)
    if ratio < 0.45 or ratio > 2.8:
        return False, False, ""

    tl = title.lower()
    if any(bad in tl for bad in REJECT_TITLE_WORDS):
        return False, False, ""
    lang_m = NON_EN_SUFFIX_RE.search(tl)
    if lang_m and lang_m.group(1) != "en":
        return False, False, ""
    if BAD_LANG3_RE.search(tl) or BAD_EXTRA_RE.search(tl):
        return False, False, ""

    extmeta = info.get("extmetadata", {}) or {}
    raw_desc = (extmeta.get("ImageDescription") or {}).get("value", "")
    is_num = bool(REJECT_NUMBERED_RE.search(tl))
    if is_num:
        legend = extract_numbered_legend(raw_desc)
        if not legend:
            return False, True, ""
        return True, True, legend
    return True, False, ""


def search_query_svgs(
    query: str,
    domain: str,
    subjects: list[str],
    max_items: int,
    allow_png: bool,
    seen_slugs: set[str],
) -> list[dict]:
    items: list[dict] = []
    # 1. Search file titles matching the query (SVG drawing filetype)
    data1 = _wiki_get({
        "action": "query",
        "list": "search",
        "srnamespace": 6,
        "srsearch": f"{query} filetype:drawing",
        "srlimit": 50,
        "format": "json",
    })
    if not data1:
        return items
    titles = [h["title"] for h in data1.get("query", {}).get("search", [])]
    if not titles:
        return items

    # 2. Fetch imageinfo in batches of 50
    for i in range(0, len(titles), 50):
        batch = titles[i : i + 50]
        data2 = _wiki_get({
            "action": "query",
            "titles": "|".join(batch),
            "prop": "imageinfo",
            "iiprop": "url|mime|size|dimensions|extmetadata",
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
            ok, is_num, legend = is_clean_english_svg(title, info, allow_png=allow_png)
            if not ok:
                continue
            slug = slugify(title)
            if slug in seen_slugs or len(slug) < 4:
                continue
            extmeta = info.get("extmetadata", {}) or {}
            raw_desc = (extmeta.get("ImageDescription") or {}).get("value", "")
            keywords = extract_keywords(title, raw_desc, domain)
            if not keywords:
                continue
            seen_slugs.add(slug)
            entry = {
                "slug": slug,
                "domain": domain,
                "subjects": subjects,
                "title": title,
                "url": info.get("url", ""),
                "source_page": info.get("descriptionurl", ""),
                "mime": info.get("mime", "image/svg+xml"),
                "width": info.get("width", 0),
                "height": info.get("height", 0),
                "size": info.get("size", 0),
                "license": strip_html((extmeta.get("LicenseShortName") or {}).get("value", "CC")),
                "artist": strip_html((extmeta.get("Artist") or {}).get("value", "Wikimedia Commons"))[:120],
                "keywords": keywords,
                "query": query,
            }
            if is_num:
                entry["is_numbered"] = True
            if legend:
                entry["legend"] = legend
            items.append(entry)
            if len(items) >= max_items:
                return items
    return items


def main():
    parser = argparse.ArgumentParser(description="Build 1,500-2,000+ Wikimedia SVG diagram taxonomy")
    parser.add_argument("--target", type=int, default=2200, help="Target total unique diagrams")
    parser.add_argument("--max-per-query", type=int, default=25, help="Max diagrams per search query")
    parser.add_argument("--delay", type=float, default=0.75, help="Seconds to sleep between Wikimedia queries")
    parser.add_argument("--resume", action="store_true", help="Load existing diagrams_taxonomy.json and append new unique SVGs")
    parser.add_argument("--skip-existing-queries", action="store_true", help="When resuming, skip queries that already yielded entries")
    parser.add_argument("--include-png", action="store_true", help="Also accept PNG diagrams")
    parser.add_argument("--domains", default="", help="Optional comma-separated domains to crawl")
    parser.add_argument("--out-dir", default=".", help="Output directory for JSON files")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    tax_path = out_dir / "diagrams_taxonomy.json"
    selected = {d.strip() for d in args.domains.split(",") if d.strip()} if args.domains else None
    seen_slugs: set[str] = set()
    existing_queries: set[str] = set()
    taxonomy: dict[str, dict] = {}
    domain_counts: dict[str, int] = {}

    if args.resume and tax_path.exists():
        taxonomy = json.loads(tax_path.read_text(encoding="utf-8"))
        seen_slugs.update(taxonomy.keys())
        for item in taxonomy.values():
            d = item.get("domain", "general")
            domain_counts[d] = domain_counts.get(d, 0) + 1
            if item.get("query"):
                existing_queries.add(item["query"])
        print(f"Resumed {len(taxonomy)} existing entries across {len(existing_queries)} completed queries", flush=True)

    for domain, (subjects, queries) in DOMAIN_QUERIES.items():
        if selected and domain not in selected:
            continue
        domain_counts.setdefault(domain, 0)
        for q in queries:
            if len(taxonomy) >= args.target:
                break
            if args.resume and args.skip_existing_queries and q in existing_queries:
                continue
            remaining = args.target - len(taxonomy)
            limit = min(args.max_per_query, remaining)
            found = search_query_svgs(q, domain, subjects, limit, args.include_png, seen_slugs)
            for item in found:
                taxonomy[item["slug"]] = item
                domain_counts[domain] += 1
            print(f"[{domain:18s}] {q:46s} -> +{len(found):2d} (total={len(taxonomy)})", flush=True)
            time.sleep(max(args.delay, 0.1))

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tax_path = out_dir / "diagrams_taxonomy.json"
    idx_path = out_dir / "diagrams_index_seed.json"

    tax_path.write_text(json.dumps(taxonomy, ensure_ascii=False, indent=2), encoding="utf-8")

    index_seed = []
    for slug, meta in sorted(taxonomy.items()):
        rec = {
            "id": slug,
            "domain": meta["domain"],
            "subjects": meta["subjects"],
            "kw": meta["keywords"],
            "url": meta["url"],
        }
        if meta.get("legend"):
            rec["legend"] = meta["legend"]
        index_seed.append(rec)
    idx_path.write_text(json.dumps(index_seed, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")

    print("\nSummary by domain:")
    for d, c in domain_counts.items():
        print(f"  {d:20s}: {c}")
    print(f"Total unique clean diagrams: {len(taxonomy)}")
    print(f"Wrote: {tax_path} ({tax_path.stat().st_size // 1024} KB)")
    print(f"Wrote: {idx_path} ({idx_path.stat().st_size // 1024} KB)")


if __name__ == "__main__":
    main()
