"""Check every sentence (6+ words) of each constitution file appears on its built site page. Run after `just site`. -- PI/Claude"""
import glob, html, os, re, unicodedata

def norm(t):
    t = unicodedata.normalize("NFKC", html.unescape(t)).replace("’", "'").replace("‘", "'").replace("“", '"').replace("”", '"')
    return re.sub(r"[^a-z0-9]+", " ", t.lower()).strip()

for d in sorted(glob.glob("constitutions/*/")) + sorted(glob.glob("reference/*/")):
    slug = os.path.basename(d.rstrip("/"))
    src = [f for f in (d + "constitution.md.j2", d + "constitution.md") if os.path.exists(f)]
    page = next((p for p in (f"site/c/{slug}/full/index.html", f"site/c/{slug}/index.html") if os.path.exists(p)), None)
    if not src or not page:
        print(f"{slug:26s} no text file or no page (src={bool(src)}, page={bool(page)})"); continue
    md = re.sub(r"(?s)<!--.*?-->|\{#.*?#\}|~~~.*?~~~|```.*?```", "", open(src[0]).read())
    md = re.sub(r"\{#[^}]*\}", "", md)
    text = norm(re.sub(r"<[^>]+>", " ", re.search(r"(?s)<article[^>]*>(.*?)</article>", open(page).read()).group(1)))
    sents = [norm(re.sub(r"\[([^\]]*)\]\([^)]*\)", r"\1", re.sub(r"(?m)^\s*(>\s*)*(\d+\.|[-*+]|#+)?\s*", "", s)))
             for s in re.split(r"(?<=[.!?:])\s+|\n", md)]
    sents = [s for s in sents if len(s.split()) >= 6]
    miss = [s for s in sents if s not in text]
    print(f"{slug:26s} sentences {len(sents):5d} missing on page {len(miss):3d}", [m[:80] for m in miss[:3]])
