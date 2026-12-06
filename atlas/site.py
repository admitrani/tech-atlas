"""Static site generator (Python + Jinja2) — separate from the content pipeline.

Why not Astro: the corpus lives in SQLite and is streamed article by article;
a Python generator never loads the whole corpus into memory and needs no second
toolchain for 150k+ pages. Builds are incremental: an article page is rendered
again only when what it is made from changed (see `inputs`), so a batch of new
short definitions republishes in seconds, not minutes.
Search is light and always current: titles, other names and short definitions
from data/titles-*.json and data/index-*.json, ranked in the browser (no
full-text index to rebuild). Only articles whose EN *and* ES versions passed
the gates are published.

    python -m atlas.site build [--full]
"""
from __future__ import annotations

import hashlib
import html
import json
import os
import re
import shutil
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import unquote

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


# Unicode "tag" characters (U+E0000-E007F) are invisible. Their only legitimate use is inside flag emoji (a black flag
# U+1F3F4 followed by tag letters, e.g. England 🏴󠁧󠁢󠁥󠁮󠁧󠁿); anywhere else they hide text from readers (found 2026-11-30: a
# hidden message aimed at AI tools in the Wikipedia article "Interstitial webpage"). Removed from every page.
HIDDEN_TAGS = re.compile("(?<![\U0001F3F4\U000E0000-\U000E007F])[\U000E0000-\U000E007F]+")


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
    body_html = body_html.replace('src="//', 'src="https://')
    body_html = re.sub(r"<h([23])>(.*?)</h\1>", head, body_html)

    def cite(m):
        nums = [int(n) for n in re.findall(r"S(\d+)", m.group(0))]
        links = [f'<a href="#ref-{cite_map[n]}" class="cite">{cite_map[n]}</a>' for n in nums if n in cite_map]
        return f'<sup class="cites">{",".join(links)}</sup>' if links else ""

    body_html = re.sub(r"(?:\[S\d+\])+", cite, body_html)
    body_html = body_html.replace("<table>", '<div class="table"><table>').replace("</table>", "</table></div>")
    body_html = re.sub(r"<img\b[^>]*>", _img_alt, body_html)
    return body_html, toc


def _img_alt(m) -> str:
    """Images outside figures (lists, tables, galleries) often come from Wikipedia with no alt text at all: give them
    one from the file name ("2-3-4 tree insertion stage 1"); an explicit alt, even empty (decorative), is kept."""
    tag = m.group(0)
    if re.search(r"\balt=", tag):
        return tag
    src = re.search(r'\bsrc="([^"]*)"', tag)
    name = unquote((src.group(1) if src else "").split("?")[0].rsplit("/", 1)[-1])
    name = re.sub(r"^\d+px-", "", name)
    name = re.sub(r"(\.(svg|png|jpe?g|gif|tiff?|webp))+$", "", name, flags=re.I)
    name = name.replace("_", " ")
    if " " not in name:
        name = name.replace("-", " ")
    return tag[:4] + f' alt="{html.escape(name.strip(), quote=True)}"' + tag[4:]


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
        out.append(f'<details class="sec" id="{hid}"><summary><h2>{title}</h2></summary>'
                   f'<div class="sec-body">{content}</div></details>')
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
            "SELECT id,title_en,title_es,def_en,def_es,discipline_id,subdiscipline_id,kind,tier,qid,importance FROM concepts "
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
        self.synonym_of = {r[0]: r[1] for r in con.execute(
            "SELECT id, json_extract(notes,'$.synonym_of') FROM concepts WHERE json_extract(notes,'$.synonym_of') IS NOT NULL")}
        # entries without a Wikipedia article whose short definition was written from a checked primary source
        self.def_src = {r[0]: r[1] for r in con.execute(
            "SELECT id, json_extract(notes,'$.def_source.url') FROM concepts WHERE json_extract(notes,'$.def_source.url') IS NOT NULL")}
        self.simple_titles = {r[0]: r[1] for r in con.execute(
            "SELECT id, json_extract(notes,'$.simple') FROM concepts WHERE json_extract(notes,'$.simple') IS NOT NULL")}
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

    INFORMATIVE = {"P571", "P577", "P61", "P170", "P178", "P176", "P287", "P277", "P3966", "P275", "P348",
                   "P306", "P856", "P1813", "P495"}  # structural statements (subclass of, part of...) only if linked

    def plate(self, cid):
        r = self.con.execute("SELECT * FROM media WHERE concept_id=? ORDER BY role='logo', id LIMIT 1", (cid,)).fetchone()
        return dict(r) if r else None

    def facts(self, cid, lang):
        f = self.facts_map.get(cid)
        if not f:
            return []
        out = []
        for prop, vals in f.items():
            if prop == "P856":  # official website: shown small at the bottom, next to the source
                continue
            label = FACT_LABELS.get(prop, {}).get(lang)
            if not label:
                continue
            items = []
            for v in vals[:4]:
                txt = v.get(lang) or v.get("en") or v.get("v")
                if v.get("c") and v["c"] in self.published and v["c"] != cid:
                    items.append((txt, self.href(lang, v["c"])))
                elif prop in self.INFORMATIVE:
                    items.append((txt, None))
            if items:
                out.append((label, items))
        return out

    def website(self, cid):
        for v in (self.facts_map.get(cid) or {}).get("P856", [])[:1]:
            url = v.get("v") or v.get("en") or ""
            if url.startswith("http"):
                return url
        return None

    def title(self, cid, lang):
        c = self.concepts[cid]
        return (c["title_es"] or c["title_en"]) if lang == "es" else c["title_en"]

    def href(self, lang, cid):
        return f"/{lang}/c/{cid}/"

    def write(self, path: Path, content: str, key: str | None = None):
        content = HIDDEN_TAGS.sub("", content)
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
            out.append((d[name], f"/{lang}/#{d['id']}"))
        if sub and d:
            out.append((sub[name], f"/{lang}/s/{sub['id']}/"))
        return out

    def tree(self, lang):
        """Areas → disciplines → subdisciplines with published counts; empty groups are left out."""
        if lang in getattr(self, "_tree", {}):
            return self._tree[lang]
        n_sub = defaultdict(int)
        for cid in self.published:
            n_sub[self.concepts[cid]["subdiscipline_id"]] += 1
        kids = defaultdict(list)
        for d in self.disc.values():
            kids[d["parent_id"]].append(d)
        for k in kids.values():
            k.sort(key=lambda d: d["sort"])
        out = []
        for a in kids[None]:
            if not a["id"].startswith("a-"):
                continue
            ds = []
            for d in kids[a["id"]]:
                subs = [(s_, n_sub[s_["id"]]) for s_ in kids[d["id"]] if n_sub[s_["id"]]]
                if subs:
                    ds.append((d, sum(n for _, n in subs), subs))
            if ds:
                out.append((a, ds))
        self._tree = {**getattr(self, "_tree", {}), lang: out}
        return out

    # --------------------------------------------------------------- pages
    REL_GROUPS = [  # (label es, label en, relation keys)
        ("Más general", "Broader", ("parent", "rev:subtype")),
        ("Más específico", "Narrower", ("subtype", "rev:parent")),
        ("Componentes", "Components", ("component",)),
        ("Forma parte de", "Part of", ("rev:component",)),
        ("Alternativas y conceptos afines", "Alternatives and similar", ("alternative", "confused_with")),
        ("Antecedentes", "Predecessors", ("predecessor", "rev:successor")),
        ("Sucesores", "Successors", ("successor", "rev:predecessor")),
        ("Relacionados", "Related", ("related", "rev:related", "dependency", "implementation", "application",
                                     "rev:dependency", "rev:implementation", "rev:application", "rev:prerequisite")),
    ]

    def prerequisites(self, cid, body_html, lang):
        """Concepts the introduction relies on: linked from the lead, more fundamental (cited by more languages)."""
        lead = body_html.split('<details class="sec"', 1)[0]
        ids = list(dict.fromkeys(re.findall(r'href="/%s/c/([^/"]+)/"' % lang, lead)))
        explicit = [d for t, d in self.rel.get(cid, []) if t == "prerequisite"]
        me = self.concepts[cid]["importance"] or 0
        cand = [i for i in explicit + ids if i in self.published and i != cid and
                (self.concepts[i]["importance"] or 0) > me]
        return list(dict.fromkeys(cand))[:5]

    def article(self, cid, lang):
        con = self.con
        a = con.execute("SELECT * FROM articles WHERE concept_id=? AND lang=?", (cid, lang)).fetchone()
        c = self.concepts[cid]
        prov = json.loads(a["audit"] or "{}")
        neighbours = {d for _, d in self.rel.get(cid, [])}
        raw = a["body_md"]
        # the Wikipedia page is only a redirect to another article: say where it is explained instead of a lone link
        redirect = re.fullmatch(r'\s*<a href="/%s/c/([^/"]+)/">[^<]*</a>\s*' % lang, raw or "")
        if redirect or (raw and len(raw) < 120 and not re.search(r"<(p|li|table|h\d)\b", raw)):
            target = redirect.group(1) if redirect else None
            raw = (f'<p class="see-in">{UI[lang]["explained_in"]}: <a href="{self.href(lang, target)}">'
                   f'{self.title(target, lang)}</a></p>') if target in self.published else ""
            prov = {**prov, "src": None}
        if prov.get("format") == "html":
            raw = re.sub(r'<a href="/%s/c/([^/"]+)/">(.*?)</a>' % lang,
                         lambda m: m.group(0) if m.group(1) in self.published else m.group(2), raw, flags=re.S)
            raw = self.credit_figures(raw, lang)
            body_html, toc = postprocess(raw, {})
            body_html = fold_sections(body_html, lang)
        else:
            md_linked, _ = self.linkers[lang].link_markdown(raw, cid, neighbours, lambda t: self.href(lang, t))
            body_html, toc = postprocess(MD.render(md_linked), {})
        prereqs = self.prerequisites(cid, body_html, lang)
        summary = (c["def_es"] if lang == "es" else c["def_en"]) or a["summary"]
        first_p = re.sub(r"\s+", " ", re.sub(r"<[^>]+>", "", (re.search(r"<p>(.*?)</p>", body_html, re.S) or [None, ""])[1]))
        if summary and first_p and re.sub(r"\W", "", summary.lower())[:60] in re.sub(r"\W", "", first_p.lower()):
            summary = None  # the definition is the article's own first sentence: show it once, in the text
        groups = defaultdict(list)
        for typ, other in self.rel.get(cid, []):
            if other not in prereqs and other != cid:
                groups[typ].append(other)
        rel_groups = []
        for les, len_, keys in self.REL_GROUPS:
            ids = list(dict.fromkeys(i for k in keys for i in groups.get(k, [])))
            if ids:
                rel_groups.append((les if lang == "es" else len_,
                                   sorted(ids, key=lambda i: -(self.concepts[i]["importance"] or 0))[:12]))
        other = "en" if lang == "es" else "es"
        alt = self.title(cid, other)
        src = prov.get("src")
        page = self.env.get_template("article.html").render(
            lang=lang, cid=cid, c=c, title=self.title(cid, lang),
            alt_title=alt if alt and alt.lower() != self.title(cid, lang).lower() else None,
            summary=summary,
            body=body_html, toc=[t for t in toc if t[0] == 2], prereqs=prereqs, rel_groups=rel_groups,
            facts=self.facts(cid, lang), crumbs=self.crumbs(cid, lang), website=self.website(cid),
            synonym_of=self.synonym_of.get(cid) if self.synonym_of.get(cid) in self.published else None,
            def_src=self.def_src.get(cid), written=(prov.get("sources") if prov.get("kind") == "written" else None),
            src_url=src, src_title=prov.get("src_title"), src_lang=prov.get("src_lang") or lang,
            hist_url=(src.split("#")[0] + "?action=history") if src and "wikipedia.org" in src else None,
            fallback_lang=bool(prov.get("fallback")), mt=prov.get("mt"),
            plate=self.plate(cid),
            simple_url=("https://simple.wikipedia.org/wiki/" + self.simple_titles[cid].replace(" ", "_")) if cid in self.simple_titles else None,
            title_of=lambda i: self.title(i, lang), href=lambda i: self.href(lang, i), other_lang=other,
            has_math='class="math"' in body_html)
        self.write(OUT / lang / "c" / cid / "index.html", page, key=f"{lang}/{cid}")

    @staticmethod
    def fold(t: str) -> str:
        import unicodedata
        t = unicodedata.normalize("NFKD", t).encode("ascii", "ignore").decode().lower()
        return re.sub(r"^[^a-z0-9]+", "", t)

    def index_data(self, lang):
        """Compact list for the full list (continuous scroll, cascading filters) and a titles index for search."""
        name = "name_es" if lang == "es" else "name_en"
        live = lambda d: d["parent_id"] != "x-retired"
        areas = sorted([d for d in self.disc.values() if d["id"].startswith("a-") and live(d)], key=lambda d: d["sort"])
        aidx = {d["id"]: i for i, d in enumerate(areas)}
        discs = [d for d in self.disc.values() if d["id"].startswith("d-") and live(d) and d["parent_id"] in aidx]
        discs.sort(key=lambda d: (aidx[d["parent_id"]], d[name]))
        didx = {d["id"]: i for i, d in enumerate(discs)}
        subs = [d for d in self.disc.values() if d["id"].startswith("s-") and d["parent_id"] in didx]
        subs.sort(key=lambda d: (didx[d["parent_id"]], d[name]))
        sidx = {d["id"]: i for i, d in enumerate(subs)}
        rows, titles = [], []
        names = defaultdict(set)
        for r in self.con.execute("SELECT concept_id, alias FROM aliases WHERE lang=? OR kind IN ('title','label')", (lang,)):
            names[r[0]].add(r[1])
        for cid in self.published:
            c = self.concepts[cid]
            d = (c["def_es"] if lang == "es" else c["def_en"]) or ""
            rows.append([cid, self.title(cid, lang), sidx.get(c["subdiscipline_id"], -1),
                         d if len(d) <= 300 else d[:297].rsplit(" ", 1)[0] + "…", int(c["tier"] or 3)])
            other = self.title(cid, "en" if lang == "es" else "es")
            own = {self.title(cid, lang).lower(), (other or "").lower()}
            seen = {a.lower(): a for a in sorted(names.get(cid, ()), reverse=True) if a.lower() not in own and len(a) <= 80}
            alias = sorted(seen.values())[:8]
            titles.append([cid, self.title(cid, lang), other if other != self.title(cid, lang) else "",
                           int(c["importance"] or 0), "|".join(alias)])
        # checked synonyms ("see" names) get their own line pointing to the entry, so both names are in the list
        taken = {self.title(cid, lang).lower() for cid in self.published}
        for cid, al in self.con.execute("SELECT concept_id, alias FROM aliases WHERE kind='see' AND lang=? "
                                        "ORDER BY 1, 2", (lang,)):
            if cid in self.published and al.lower() not in taken:
                taken.add(al.lower())
                c = self.concepts[cid]
                rows.append([cid, al, sidx.get(c["subdiscipline_id"], -1), self.title(cid, lang), int(c["tier"] or 3), 1])
        rows.sort(key=lambda r: self.fold(r[1]))
        data = {"areas": [[a["id"], a[name]] for a in areas],
                "disciplines": [[d["id"], d[name], aidx[d["parent_id"]]] for d in discs],
                "subs": [[s_["id"], s_[name], didx[s_["parent_id"]]] for s_ in subs],
                "items": rows}
        self.write(OUT / "data" / f"index-{lang}.json", json.dumps(data, ensure_ascii=False, separators=(",", ":")))
        self.write(OUT / "data" / f"titles-{lang}.json", json.dumps(titles, ensure_ascii=False, separators=(",", ":")))

    def home(self, lang):
        name = "name_es" if lang == "es" else "name_en"
        page = self.env.get_template("home.html").render(lang=lang, tree=self.tree(lang), name=name,
                                                         total=len(self.published),
                                                         other_lang="en" if lang == "es" else "es")
        self.write(OUT / lang / "index.html", page)

    def subdiscipline(self, sid, lang, members):
        name = "name_es" if lang == "es" else "name_en"
        s_ = self.disc[sid]
        d = self.disc[s_["parent_id"]]
        ids = sorted(members, key=lambda i: self.fold(self.title(i, lang)))
        page = self.env.get_template("sub.html").render(
            lang=lang, s=s_, d=d, area=self.disc.get(d["parent_id"]), name=name, ids=ids, tree=self.tree(lang),
            title_of=lambda i: self.title(i, lang), href=lambda i: self.href(lang, i),
            level=lambda i: int(self.concepts[i]["tier"] or 3),
            n1=sum(int(self.concepts[i]["tier"] or 3) <= 1 for i in ids),
            n2=sum(int(self.concepts[i]["tier"] or 3) <= 2 for i in ids),
            defn=lambda i: (self.concepts[i]["def_es"] if lang == "es" else self.concepts[i]["def_en"]) or "",
            other_lang="en" if lang == "es" else "es")
        self.write(OUT / lang / "s" / sid / "index.html", page, key=f"{lang}/s/{sid}")

    def simple(self, tpl, lang, path, **kw):
        page = self.env.get_template(tpl).render(lang=lang, other_lang="en" if lang == "es" else "es",
                                                 total=len(self.published), **kw)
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
        for lang in LANGS:  # pages from earlier designs
            for old in ("a-z", "me", "about"):
                shutil.rmtree(OUT / lang / old, ignore_errors=True)

    def inputs(self):
        """What the article pages are made from, as hashes. `shared` covers what any page may show of other
        concepts (names, importance, places in the tree, aliases used for links, relations, figures) plus the code,
        templates and styles; `own` covers one concept: its row (with notes: short definition, facts...) and its
        two articles. A page is rendered again only when its own hash or the shared one changed."""
        con = self.con
        g = hashlib.sha1(repr((self.preview, sorted(self.published))).encode())
        here = Path(__file__)
        for f in sorted((SITE / "templates").glob("*.html")) + [here, here.with_name("i18n.py"), here.with_name("linker.py"),
                                                              SITE / "static" / "atlas.css", SITE / "static" / "atlas.js"]:
            g.update(f.read_bytes())
        for sql in ("SELECT id,title_en,title_es,importance,discipline_id,subdiscipline_id FROM concepts "
                    "WHERE status='accepted' ORDER BY id",
                    "SELECT * FROM disciplines ORDER BY id",
                    "SELECT concept_id,lang,alias,kind FROM aliases ORDER BY 1,2,3,4",
                    "SELECT src,dst,type FROM relations ORDER BY 1,2,3",
                    "SELECT * FROM figure_credits ORDER BY file",
                    "SELECT * FROM media ORDER BY id"):
            for r in con.execute(sql):
                g.update(repr(tuple(r)).encode())
        own = {}
        for r in con.execute("SELECT * FROM concepts WHERE status='accepted'"):
            if r["id"] in self.published:
                own[r["id"]] = hashlib.sha1(repr(tuple(r)).encode())
        for r in con.execute("SELECT concept_id, lang, body_md, summary, status, audit FROM articles ORDER BY lang"):
            h = own.get(r[0])
            if h:
                h.update(repr(tuple(r)).encode())
        return g.hexdigest(), {k: h.hexdigest() for k, h in own.items()}

    def run(self, workers: int = 0):
        self.load()
        print(f"publishing {len(self.published)} concepts × {len(LANGS)} languages")
        self.static()
        state_path = config.DATA / "site_inputs.json"
        prev = {} if self.full or not state_path.exists() else json.loads(state_path.read_text())
        shared, own = self.inputs()
        same = prev.get("shared") == shared
        todo = [cid for cid in sorted(self.published) if not same or prev.get("own", {}).get(cid) != own[cid]
                or not all((OUT / lang / "c" / cid / "index.html").exists() for lang in LANGS)]
        print(f"article pages to render: {len(todo)} concepts" + ("" if same else " (shared inputs changed: all)"))
        jobs = [(cid, lang) for lang in LANGS for cid in todo]
        workers = workers or max(1, (os.cpu_count() or 4) - 1)
        if workers > 1 and len(jobs) > 2000:
            from concurrent.futures import ProcessPoolExecutor
            chunks = [jobs[i::workers] for i in range(workers)]
            with ProcessPoolExecutor(workers) as ex:
                for hashes, written in ex.map(_render_chunk, [(self.full, self.preview, c) for c in chunks]):
                    self.hashes.update(hashes)
                    self.written += written
        else:
            for cid, lang in jobs:
                self.article(cid, lang)
        for lang in LANGS:
            self.index_data(lang)
            self.home(lang)
            by_sub = defaultdict(list)
            for cid in self.published:
                by_sub[self.concepts[cid]["subdiscipline_id"]].append(cid)
            for _, ds in self.tree(lang):
                for _, _, subs in ds:
                    for s_, _ in subs:
                        self.subdiscipline(s_["id"], lang, by_sub[s_["id"]])
            self.simple("az.html", lang, "list")
            self.simple("search.html", lang, "search")
            for kind in ("favorites", "saved", "history"):
                self.simple("me.html", lang, kind, kind=kind)
        self.merged_redirects()
        self.prune()
        shutil.rmtree(OUT / "pagefind", ignore_errors=True)  # full-text index of the previous design
        self.hashes_path.write_text(json.dumps(self.hashes))
        state_path.write_text(json.dumps({"shared": shared, "own": own}))
        print(f"wrote {self.written} files")

    def merged_redirects(self):
        """Old addresses of entries merged into another one (duplicates, 2026-11-30) keep working: a tiny page that
        sends the reader to the entry that absorbed them (followed through chains of merges)."""
        into = dict(self.con.execute("SELECT id, merged_into FROM concepts WHERE status='merged' AND merged_into IS NOT NULL"))
        self.moved = {}
        for old in into:
            new, seen = into[old], {old}
            while new in into and new not in seen:
                seen.add(new)
                new = into[new]
            if new in self.published and old not in self.published:
                self.moved[old] = new
        for old, new in self.moved.items():
            for lang in LANGS:
                url = self.href(lang, new)
                title = html.escape(self.title(new, lang))
                page = (f'<!doctype html><html lang="{lang}"><head><meta charset="utf-8">'
                        f'<meta http-equiv="refresh" content="0;url={url}"><link rel="canonical" href="{url}">'
                        f'<meta name="robots" content="noindex"><title>{title}</title></head>'
                        f'<body><p><a href="{url}">{title}</a></p></body></html>')
                self.write(OUT / lang / "c" / old / "index.html", page, key=f"{lang}/{old}")
        print(f"{len(self.moved)} merged entries redirect to the entry that absorbed them")

    def prune(self):
        """Remove pages of concepts or disciplines that are no longer published."""
        live_s = {s_["id"] for _, ds in self.tree("en") for _, _, subs in ds for s_, _ in subs}
        n = 0
        for lang in LANGS:
            shutil.rmtree(OUT / lang / "d", ignore_errors=True)  # discipline pages of the previous design
            for sub, keep in (("c", self.published | set(getattr(self, "moved", {}))), ("s", live_s)):
                base = OUT / lang / sub
                if base.exists():
                    for p in base.iterdir():
                        if p.is_dir() and p.name not in keep:
                            shutil.rmtree(p, ignore_errors=True)
                            self.hashes.pop(f"{lang}/{p.name}" if sub == "c" else f"{lang}/s/{p.name}", None)
                            n += 1
        print(f"pruned {n} stale pages")


def _render_chunk(args):
    """Worker process: render a share of the article pages (each worker loads the data once)."""
    full, preview, jobs = args
    b = Build(full=full, preview=preview)
    b.load()
    before = dict(b.hashes)
    for cid, lang in jobs:
        b.article(cid, lang)
    return {k: v for k, v in b.hashes.items() if before.get(k) != v}, b.written


if __name__ == "__main__":
    w = int(sys.argv[sys.argv.index("--workers") + 1]) if "--workers" in sys.argv else 0
    Build(full="--full" in sys.argv, preview="--preview" in sys.argv).run(workers=w)
