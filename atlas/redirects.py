"""Entries whose Wikipedia page is only a redirect.

  * Redirect to a SECTION of another article (Fetch API → Ajax § Fetch example): the entry's text is that section,
    followed by a link to the full article; its short definition is then written from that text.
  * Redirect to a WHOLE article (Yaw axis → Yaw): a synonym. The entry keeps its own name (it appears in the full
    list and in search), its text is the main article's, and the page says "Synonym of <main entry>".

The redirect targets come from the Wikipedia API (data/redirects.json, written by the check in this module).

    python -m atlas.redirects
"""
from __future__ import annotations

import json
import re

import lxml.html

from . import config, db, http, wiki, wikihtml, zim
from .compose import store, words_of


def targets(con) -> dict:
    """title → (target, fragment) for every published entry whose English page is only a link."""
    rows = con.execute("""SELECT c.enwiki FROM articles a JOIN concepts c ON c.id=a.concept_id
                          WHERE c.status='accepted' AND a.lang='en' AND json_extract(a.audit,'$.kind')='wikipedia'
                          AND length(a.body_md) < 200 AND c.enwiki IS NOT NULL""").fetchall()
    titles, out = [r[0] for r in rows], {}
    for i in range(0, len(titles), 50):
        r = http.get(wiki.wp_api("en"), {"action": "query", "titles": "|".join(titles[i:i + 50]), "redirects": 1,
                                         "format": "json"})
        for x in r.get("query", {}).get("redirects", []):
            out[x["from"]] = (x["to"], x.get("tofragment"))
    return out


def heading_for(html: str, fragment: str) -> str | None:
    """Text of the heading a fragment points at (the fragment can be the heading text or an anchor id)."""
    doc = lxml.html.fromstring(html)
    for st in doc.xpath("//style|//script"):
        st.drop_tree()
    want = {fragment, fragment.replace(" ", "_")}
    for h in doc.xpath("//h2|//h3|//h4"):
        text = re.sub(r"\s+", " ", h.text_content()).strip()
        if text.replace(" ", "_") in want or text in want or h.get("id") in want:
            return text
    el = next((e for e in doc.xpath("//*[@id]") if e.get("id") in want), None)
    while el is not None:  # an anchor inside a section: walk back to the heading before it
        prev = el.getprevious()
        while prev is not None:
            hs = prev.xpath("descendant-or-self::h2|descendant-or-self::h3")
            if hs:
                return re.sub(r"\s+", " ", hs[-1].text_content()).strip()
            prev = prev.getprevious()
        el = el.getparent()
    return None


def section_html(html: str, heading: str, lang: str, link_map: dict, self_id: str) -> str | None:
    body, _, _, _ = wikihtml.convert(html, lang, link_map, self_id)
    m = re.search(r"<(h[234])[^>]*>\s*" + re.escape(heading) + r"\s*</\1>", body)
    if not m:
        return None
    rest = body[m.end():]
    level = int(m.group(1)[1])
    stop = re.search("|".join(f"<h{k}[ >]" for k in range(2, level + 1)), rest)
    return (rest[: stop.start()] if stop else rest).strip()


def paragraph_with(html: str, term: str, lang: str, link_map: dict, self_id: str) -> str | None:
    """The paragraph or list item of the article that names the term (anchors inside running text or lists)."""
    body, _, _, _ = wikihtml.convert(html, lang, link_map, self_id)
    words = [w for w in re.findall(r"\w+", term.lower()) if len(w) > 2]
    for m in re.finditer(r"<(p|li)>(.*?)</\1>", body, re.S):
        text = re.sub(r"<[^>]+>", "", m.group(2)).lower()
        if words and all(w in text for w in words) and len(text.split()) >= 12:
            return f"<p>{m.group(2).strip()}</p>"
    return None


def run():
    con = db.connect()
    path = config.DATA / "redirects.json"
    red = targets(con)
    path.write_text(json.dumps(red, ensure_ascii=False))
    rows = {r["enwiki"]: dict(r) for r in con.execute("SELECT * FROM concepts WHERE status='accepted'")}
    by_title = {r["enwiki"]: r["id"] for r in rows.values() if r["enwiki"]}
    link_en, link_es = by_title, {r["eswiki"]: r["id"] for r in rows.values() if r["eswiki"]}
    n_sec = n_syn = n_miss = 0
    with db.tx(con):
        for title, (to, frag) in red.items():
            c = rows.get(title)
            if not c:
                continue
            target_id = by_title.get(to)
            got = zim.get_html("en", to)
            if not got:
                n_miss += 1
                continue
            canon, html = got
            url = f"https://en.wikipedia.org/wiki/{canon.replace(' ', '_')}"
            if frag:
                heading = heading_for(html, frag)
                parts = {lang: section_html(html, heading, lang, lm, c["id"]) if heading else None
                         for lang, lm in (("en", link_en), ("es", link_es))}
                if not parts["en"] or words_of(parts["en"]) < 15:  # anchor inside text: the paragraph naming it
                    for term in (frag.replace("_", " "), title):
                        parts = {lang: paragraph_with(html, term, lang, lm, c["id"])
                                 for lang, lm in (("en", link_en), ("es", link_es))}
                        if parts["en"]:
                            heading = term
                            break
                if not parts["en"]:
                    n_miss += 1
                    continue
                for lang in ("en", "es"):
                    full = (f'/{lang}/c/{target_id}/' if target_id else url)
                    label = {"en": "Full article", "es": "Artículo completo"}[lang]
                    body = parts[lang] + f'\n<p class="see-in">{label}: <a href="{full}">{canon}</a></p>'
                    prov = {"kind": "wikipedia-section", "src": f"{url}#{frag.replace(' ', '_')}",
                            "src_title": f"{canon} § {heading}", "src_lang": "en", "fallback": lang == "es"}
                    store(con, c["id"], lang, body, None, prov, words_of(body))
                n_sec += 1
            elif target_id:
                for lang in ("en", "es"):
                    a = con.execute("SELECT body_md, audit FROM articles WHERE concept_id=? AND lang=?",
                                    (target_id, lang)).fetchone()
                    if a:
                        prov = {**json.loads(a[1] or "{}"), "synonym_of": target_id}
                        store(con, c["id"], lang, a[0], None, prov, words_of(a[0]))
                con.execute("UPDATE concepts SET notes=json_set(COALESCE(notes,'{}'),'$.synonym_of',?) WHERE id=?",
                            (target_id, c["id"]))
                n_syn += 1
            # the short definition is rewritten from the new text
            con.execute("UPDATE concepts SET notes=json_remove(COALESCE(notes,'{}'),'$.short') WHERE id=?", (c["id"],))
    print(f"redirects: {len(red)} · section text {n_sec} · synonyms {n_syn} · not resolved {n_miss}")


if __name__ == "__main__":
    run()
