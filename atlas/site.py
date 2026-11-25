"""Static site generator (Python + Jinja2) — separate from the content pipeline.

Why not Astro: the corpus lives in SQLite and is streamed article by article;
a Python generator never loads the whole corpus into memory, rebuilds only
changed pages (content hashes), and needs no second toolchain for 40k+ pages.
Search is Pagefind (static, chunked index loaded on demand), so no page ever
embeds the corpus. Only articles whose EN *and* ES versions passed the gates
are published.

    python -m atlas.site build [--full]
"""
from __future__ import annotations

import hashlib
import html
import json
import re
import shutil
import subprocess
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

from jinja2 import Environment, FileSystemLoader, select_autoescape
from markdown_it import MarkdownIt
from mdit_py_plugins.dollarmath import dollarmath_plugin

from . import config, db
from .i18n import UI, REL_LABELS, KIND_LABELS, FACT_LABELS
from html import unescape as html_unescape
from .linker import Linker

SITE = config.ROOT / "site"
OUT = config.DIST
LANGS = ("es", "en")

try:
    from pygments import highlight
    from pygments.formatters import HtmlFormatter
    from pygments.lexers import get_lexer_by_name
    from pygments.util import ClassNotFound
except ImportError:  # highlighting is optional
    highlight = None


def _fence(md_self, tokens, idx, options, env):
    tok = tokens[idx]
    info = (tok.info or "").strip().split()[0] if tok.info else ""
    code = tok.content
    if info == "mermaid":
        return f'<figure class="diagram"><pre class="mermaid">{html.escape(code)}</pre></figure>\n'
    if highlight and info:
        try:
            lexer = get_lexer_by_name(info)
            body = highlight(code, lexer, HtmlFormatter(nowrap=True))
            return f'<pre class="code" data-lang="{html.escape(info)}"><code>{body}</code></pre>\n'
        except ClassNotFound:
            pass
    return f'<pre class="code"><code>{html.escape(code)}</code></pre>\n'


def make_md():
    md = MarkdownIt("commonmark", {"html": False, "linkify": False, "typographer": True}).enable("table")
    md.use(dollarmath_plugin, allow_space=True, double_inline=True)
    md.add_render_rule("fence", _fence)
    md.add_render_rule("math_inline", lambda s, t, i, o, e: f'<span class="math">\\({html.escape(t[i].content)}\\)</span>')
    md.add_render_rule("math_block", lambda s, t, i, o, e: f'<div class="math">\\[{html.escape(t[i].content)}\\]</div>\n')
    return md


MD = make_md()


def slug_heading(text: str) -> str:
    s = re.sub(r"<[^>]+>", "", text)
    s = re.sub(r"[^\w\s-]", "", s.lower(), flags=re.U)
    return re.sub(r"\s+", "-", s).strip("-")[:60]


def postprocess(body_html: str, cite_map: dict[int, int]) -> tuple[str, list[tuple[int, str, str]]]:
    """Add heading ids, build TOC, convert [S1] markers into numbered reference links."""
    toc = []
    seen = set()

    def head(m):
        lvl, inner = int(m.group(1)), m.group(2)
        hid = slug_heading(inner) or f"s{len(toc)}"
        while hid in seen:
            hid += "-x"
        seen.add(hid)
        toc.append((lvl, hid, re.sub(r"<[^>]+>", "", inner)))
        return f'<h{lvl} id="{hid}">{inner}</h{lvl}>'

    body_html = re.sub(r"<h1>(.*?)</h1>", r"<h2>\1</h2>", body_html)  # the page title is the only h1
    body_html = re.sub(r"<h([23])>(.*?)</h\1>", head, body_html)

    def cite(m):
        nums = [int(n) for n in re.findall(r"S(\d+)", m.group(0))]
        links = [f'<a href="#ref-{cite_map[n]}" class="cite">{cite_map[n]}</a>' for n in nums if n in cite_map]
        return f'<sup class="cites">{",".join(links)}</sup>' if links else ""

    body_html = re.sub(r"(?:\[S\d+\])+", cite, body_html)
    body_html = body_html.replace("<table>", '<div class="table"><table>').replace("</table>", "</table></div>")
    return body_html, toc


def fold_sections(body_html: str, lang: str) -> str:
    """Keep the article introduction open; each top-level section becomes a collapsible block with its own title."""
    parts = re.split(r'(?=<h2 id=")', body_html)
    lead, sections = parts[0], parts[1:]
    if not sections:
        return body_html
    out = [lead]
    for sec in sections:
        m = re.match(r'<h2 id="([^"]+)">(.*?)</h2>(.*)', sec, re.S)
        if not m:
            out.append(sec)
            continue
        hid, title, content = m.groups()
        words = len(re.sub(r"<[^>]+>", " ", content).split())
        mins = max(1, round(words / 220))
        out.append(f'<details class="sec" id="{hid}"><summary><h2>{title}</h2>'
                   f'<span class="rt">{mins} min</span></summary><div class="sec-body">{content}</div></details>')
    return "".join(out)


class Build:
    def __init__(self, full=False, preview=False):
        self.con = db.connect()
        self.full = full
        self.preview = preview  # local design preview: also renders articles still in review (never for release)
        self.env = Environment(loader=FileSystemLoader(SITE / "templates"), autoescape=select_autoescape(["html"]),
                               trim_blocks=True, lstrip_blocks=True)
        self.env.globals.update(UI=UI, REL=REL_LABELS, KIND=KIND_LABELS, year=datetime.now().year)
        self.env.globals["asset_v"] = hashlib.sha1(b"".join(
            (SITE / "static" / f).read_bytes() for f in ("atlas.css", "atlas.js"))).hexdigest()[:10]
        self.env.filters["isodate"] = lambda ts: datetime.fromtimestamp(ts or 0, timezone.utc).strftime("%Y-%m-%d")
        self.hashes_path = config.DATA / "site_hashes.json"
        self.hashes = {} if full or not self.hashes_path.exists() else json.loads(self.hashes_path.read_text())
        self.written = 0

    # ---------------------------------------------------------------- data
    def load(self):
        con = self.con
        self.disc = {r["id"]: dict(r) for r in con.execute("SELECT * FROM disciplines ORDER BY sort")}
        ok = "('passed','review','compiled')" if self.preview else "('passed','compiled')"
        self.published = {r[0] for r in con.execute(
            f"""SELECT a.concept_id FROM articles a JOIN articles b ON b.concept_id=a.concept_id AND b.lang='es'
               JOIN concepts c ON c.id=a.concept_id
               WHERE a.lang='en' AND a.status IN {ok} AND b.status IN {ok} AND c.status='accepted'""")}
        self.concepts = {r["id"]: dict(r) for r in con.execute(
            "SELECT id,title_en,title_es,def_en,def_es,discipline_id,subdiscipline_id,kind,tier,qid FROM concepts "
            "WHERE status='accepted'")}
        aliases = defaultdict(lambda: defaultdict(list))
        for r in con.execute("SELECT concept_id, lang, alias, kind FROM aliases"):
            if r["concept_id"] in self.published:
                aliases[r["lang"]][r["concept_id"]].append((r["alias"], r["kind"]))
        for cid in self.published:
            c = self.concepts[cid]
            aliases["en"][cid].append((c["title_en"], "title"))
            if c["title_es"]:
                aliases["es"][cid].append((c["title_es"], "title"))
        # English names are commonly used in Spanish technical prose too
        for cid, als in aliases["en"].items():
            aliases["es"][cid] += [a for a in als if a[1] in ("title", "label")]
        area_of = {cid: (self.disc.get(c["discipline_id"]) or {}).get("parent_id") for cid, c in self.concepts.items()}
        self.linkers = {lang: Linker(aliases[lang], lang, area_of) for lang in LANGS}
        con.execute("CREATE TABLE IF NOT EXISTS figure_credits (file TEXT PRIMARY KEY, license TEXT, artist TEXT, page TEXT)")
        self.fig_credits = {r["file"]: dict(r) for r in con.execute("SELECT * FROM figure_credits")}
        self.facts_map = {r[0]: json.loads(r[1]) for r in con.execute(
            "SELECT id, json_extract(notes,'$.facts') FROM concepts WHERE json_extract(notes,'$.facts') IS NOT NULL")}
        self.rel = defaultdict(list)
        for r in con.execute("SELECT src,dst,type,origin FROM relations"):
            if r["src"] in self.published and r["dst"] in self.published:
                self.rel[r["src"]].append((r["type"], r["dst"]))
                self.rel[r["dst"]].append((f"rev:{r['type']}", r["src"]))

    # ------------------------------------------------------------- helpers
    def credit_figures(self, html: str, lang: str) -> str:
        """Append author and licence (from Commons) to every article figure."""
        def add(m):
            fig = m.group(0)
            f = re.search(r'data-file="([^"]+)"', fig)
            info = self.fig_credits.get(html_unescape(f.group(1))) if f else None
            if not info:
                return fig
            credit = (f'<span class="credit">{html.escape(info["artist"] or "")}'
                      f'{" · " if info["artist"] else ""}<a href="{info["page"]}" rel="noopener">{info["license"]}</a></span>')
            return fig.replace("</figcaption>", credit + "</figcaption>")
        return re.sub(r'<figure class="wfig".*?</figure>', add, html, flags=re.S)

    def facts(self, cid, lang):
        f = self.facts_map.get(cid)
        if not f:
            return []
        out = []
        for prop, vals in f.items():
            label = FACT_LABELS.get(prop, {}).get(lang)
            if not label:
                continue
            items = []
            for v in vals[:4]:
                txt = v.get(lang) or v.get("en") or v.get("v")
                if v.get("c") and v["c"] in self.published:
                    items.append((txt, self.href(lang, v["c"])))
                else:
                    items.append((txt, None))
            out.append((label, items))
        return out

    def title(self, cid, lang):
        c = self.concepts[cid]
        return (c["title_es"] or c["title_en"]) if lang == "es" else c["title_en"]

    def href(self, lang, cid):
        return f"/{lang}/c/{cid}/"

    def write(self, path: Path, content: str, key: str | None = None):
        h = hashlib.sha1(content.encode()).hexdigest()
        if key and not self.full and self.hashes.get(key) == h and path.exists():
            return
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
        if key:
            self.hashes[key] = h
        self.written += 1

    def crumbs(self, cid, lang):
        c = self.concepts[cid]
        sub = self.disc.get(c["subdiscipline_id"])
        d = self.disc.get(c["discipline_id"])
        area = self.disc.get(d["parent_id"]) if d else None
        name = "name_es" if lang == "es" else "name_en"
        out = []
        if area:
            out.append((area[name], f"/{lang}/#{area['id']}"))
        if d:
            out.append((d[name], f"/{lang}/d/{d['id']}/"))
        if sub:
            out.append((sub[name], f"/{lang}/d/{d['id']}/#{sub['id']}"))
        return out

    # --------------------------------------------------------------- pages
    def article(self, cid, lang):
        con = self.con
        a = con.execute("SELECT * FROM articles WHERE concept_id=? AND lang=?", (cid, lang)).fetchone()
        c = self.concepts[cid]
        notes = json.loads(con.execute("SELECT notes FROM concepts WHERE id=?", (cid,)).fetchone()[0] or "{}")
        gen = notes.get("gen", {})
        cited_pairs = gen.get("cited", [])
        compiled = a["status"] == "compiled"
        prov = json.loads(a["audit"] or "{}") if compiled else {}
        src_rows = {r["id"]: dict(r) for r in con.execute("SELECT * FROM sources WHERE concept_id=?", (cid,))}
        # number references in order of first citation
        order = []
        for n in re.findall(r"\[S(\d+)\]", a["body_md"]):
            n = int(n)
            if n not in order:
                order.append(n)
        smap = {n: sid for n, sid in cited_pairs}
        refs, cite_map = [], {}
        for n in order:
            sid = smap.get(n)
            if sid in src_rows:
                cite_map[n] = len(refs) + 1
                refs.append(src_rows[sid])
        consulted = [s for sid, s in src_rows.items() if s not in refs]
        if compiled:
            # Wikipedia-based entry: the source article is the reference; everything else is "consulted".
            src_url = prov.get("src")
            refs = [s for s in src_rows.values() if s["url"] == src_url][:1]
            consulted = [s for s in src_rows.values() if s not in refs and s["role"] != "facts"]
        neighbours = {d for _, d in self.rel.get(cid, [])}
        if prov.get("format") == "html":
            raw = a["body_md"]
            linked = set(re.findall(r'href="/%s/c/([^/"]+)/"' % lang, raw))
            if "+mt" in (prov.get("kind") or ""):  # translated text lost its inline links: re-link by names
                raw, extra = self.linkers[lang].link_html(raw, cid, neighbours, lambda t: self.href(lang, t), linked)
                linked |= extra
            # drop links to concepts that are not published
            raw = re.sub(r'<a href="/%s/c/([^/"]+)/">(.*?)</a>' % lang,
                         lambda m: m.group(0) if m.group(1) in self.published else m.group(2), raw)
            raw = self.credit_figures(raw, lang)
            used = {x for x in linked if x in self.published}
            body_html, toc = postprocess(raw, {})
            body_html = fold_sections(body_html, lang)
        else:
            md_linked, used = self.linkers[lang].link_markdown(a["body_md"], cid, neighbours,
                                                              lambda t: self.href(lang, t))
            body_html, toc = postprocess(MD.render(md_linked), cite_map)
        groups = defaultdict(list)
        for typ, other in self.rel.get(cid, []):
            groups[typ].append(other)
        for t in used:
            if t not in neighbours:
                groups["mentions"].append(t)
        rel_groups = []
        for key in ["prerequisite", "parent", "rev:subtype", "subtype", "rev:parent", "component", "rev:component",
                    "implementation", "dependency", "alternative", "confused_with", "predecessor", "successor",
                    "application", "related", "rev:prerequisite", "rev:related", "mentions"]:
            ids = list(dict.fromkeys(groups.get(key, [])))
            if ids:
                rel_groups.append((key, sorted(ids, key=lambda i: self.title(i, lang).lower())[:24]))
        media = [dict(r) for r in con.execute("SELECT * FROM media WHERE concept_id=? ORDER BY role='logo', id", (cid,))]
        page = self.env.get_template("article.html").render(
            lang=lang, cid=cid, c=c, title=self.title(cid, lang), summary=a["summary"],
            body=body_html, toc=[t for t in toc if t[0] == 2], refs=refs, consulted=consulted,
            uncertainties=[] if compiled else ((gen.get("uncertainties_es") if lang == "es" else gen.get("uncertainties")) or []),
            rel_groups=rel_groups, media=media, compiled=compiled, prov=prov,
            src_title=prov.get("src_title") or (refs[0]["title"].split(" — ")[0] if compiled and refs else None),
            src_url=prov.get("src") or (refs[0]["url"] if compiled and refs else None),
            hist_url=((prov.get("src") or "").split("#")[0] + "?action=history") if prov.get("src") else None,
            facts=self.facts(cid, lang),
            crumbs=self.crumbs(cid, lang), title_of=lambda i: self.title(i, lang), href=lambda i: self.href(lang, i),
            other_lang="en" if lang == "es" else "es", words=a["words"], updated=datetime.fromtimestamp(
                a["created_at"], timezone.utc).strftime("%Y-%m-%d"),
            kind=(KIND_LABELS.get(c["kind"] or "", {}) or {}).get(lang),
            has_math='class="math"' in body_html, has_mermaid='class="mermaid"' in body_html)
        self.write(OUT / lang / "c" / cid / "index.html", page, key=f"{lang}/{cid}")

    def index_data(self, lang):
        """Compact list for the continuous A–Z view and filters (no article text)."""
        name = "name_es" if lang == "es" else "name_en"
        discs = [d for d in self.disc.values() if d["id"].startswith("d-") and d["parent_id"] != "x-retired"]
        didx = {d["id"]: i for i, d in enumerate(discs)}
        rows = []
        for cid in self.published:
            c = self.concepts[cid]
            d = (c["def_es"] if lang == "es" else c["def_en"]) or ""
            rows.append([cid, self.title(cid, lang), didx.get(c["discipline_id"], -1), c["tier"] or 3,
                         d if len(d) <= 120 else d[:117].rsplit(" ", 1)[0] + "…"])
        coll = (lambda s: re.sub(r"^[^\w]+", "", s).lower())
        rows.sort(key=lambda r: coll(r[1]))
        data = {"disciplines": [[d["id"], d[name], d["parent_id"]] for d in discs],
                "areas": [[a["id"], a[name]] for a in self.disc.values() if a["id"].startswith("a-")
                          and a["parent_id"] != "x-retired"],
                "items": rows}
        self.write(OUT / "data" / f"index-{lang}.json", json.dumps(data, ensure_ascii=False, separators=(",", ":")))

    def home(self, lang):
        name = "name_es" if lang == "es" else "name_en"
        counts = defaultdict(int)
        for cid in self.published:
            counts[self.concepts[cid]["discipline_id"]] += 1
        areas = []
        for a in sorted([d for d in self.disc.values() if d["id"].startswith("a-") and d["parent_id"] != "x-retired"],
                        key=lambda d: d["sort"]):
            ds = [(d, counts[d["id"]]) for d in self.disc.values() if d["parent_id"] == a["id"]]
            areas.append((a, sorted(ds, key=lambda x: x[0][name])))
        page = self.env.get_template("home.html").render(lang=lang, areas=areas, name=name, total=len(self.published),
                                                         other_lang="en" if lang == "es" else "es")
        self.write(OUT / lang / "index.html", page)

    def discipline(self, did, lang):
        name = "name_es" if lang == "es" else "name_en"
        d = self.disc[did]
        subs = [s for s in self.disc.values() if s["parent_id"] == did]
        by_sub = defaultdict(list)
        for cid in self.published:
            c = self.concepts[cid]
            if c["discipline_id"] == did:
                by_sub[c["subdiscipline_id"]].append(cid)
        groups = [(s, sorted(by_sub[s["id"]], key=lambda i: self.title(i, lang).lower())) for s in subs]
        page = self.env.get_template("discipline.html").render(
            lang=lang, d=d, name=name, groups=groups, area=self.disc.get(d["parent_id"]),
            title_of=lambda i: self.title(i, lang), href=lambda i: self.href(lang, i),
            defn=lambda i: (self.concepts[i]["def_es"] if lang == "es" else self.concepts[i]["def_en"]) or "",
            other_lang="en" if lang == "es" else "es")
        self.write(OUT / lang / "d" / did / "index.html", page, key=f"{lang}/d/{did}")

    def simple(self, tpl, lang, path):
        page = self.env.get_template(tpl).render(lang=lang, other_lang="en" if lang == "es" else "es",
                                                 total=len(self.published))
        self.write(OUT / lang / path / "index.html", page)

    def static(self):
        dst = OUT / "static"
        if dst.exists():
            shutil.rmtree(dst)
        shutil.copytree(SITE / "static", dst)
        vendor = config.ROOT / "node_modules"
        for src, rel in (("katex/dist", "vendor/katex"), ("mermaid/dist/mermaid.min.js", "vendor/mermaid.min.js")):
            p = vendor / src
            if p.is_dir():
                shutil.copytree(p, dst / rel, dirs_exist_ok=True)
            elif p.exists():
                (dst / rel).parent.mkdir(parents=True, exist_ok=True)
                shutil.copy(p, dst / rel)
        (OUT / "index.html").write_text(self.env.get_template("root.html").render(), encoding="utf-8")

    def run(self):
        self.load()
        print(f"publishing {len(self.published)} concepts × {len(LANGS)} languages")
        self.static()
        for lang in LANGS:
            for i, cid in enumerate(sorted(self.published), 1):
                self.article(cid, lang)
            self.index_data(lang)
            self.home(lang)
            for did in [d for d, v in self.disc.items() if d.startswith("d-") and v["parent_id"] != "x-retired"]:
                self.discipline(did, lang)
            for tpl, path in (("az.html", "a-z"), ("me.html", "me"), ("about.html", "about"),
                              ("search.html", "search")):
                self.simple(tpl, lang, path)
        self.hashes_path.write_text(json.dumps(self.hashes))
        print(f"wrote {self.written} files")
        self.pagefind()

    def pagefind(self):
        cmd = ["npx", "--no-install", "pagefind", "--site", str(OUT), "--glob", "*/c/**/*.html"]
        try:
            subprocess.run(cmd, check=True, cwd=config.ROOT)
        except (FileNotFoundError, subprocess.CalledProcessError) as e:
            print("pagefind failed (run `npm install` first):", e, file=sys.stderr)


if __name__ == "__main__":
    Build(full="--full" in sys.argv, preview="--preview" in sys.argv).run()
