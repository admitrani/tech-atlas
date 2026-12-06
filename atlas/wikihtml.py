"""Wikipedia Parsoid HTML → clean, attributed article HTML for Tech Atlas.

Keeps: sections and headings, paragraphs, lists, definition lists, quotes, code, wikitables, formulas (LaTeX
from data-mw, rendered by KaTeX) and figures (thumbnail, caption, Commons file name for licence lookup).
Removes: references and citation markers, navboxes, infoboxes (replaced by a Wikidata fact box), maintenance
banners, hatnotes, edit links, coordinates, "See also/External links/References" sections.
Internal links: Wikipedia links whose target is an atlas concept become links to that concept (first occurrence
only); all other links are reduced to plain text.
"""
from __future__ import annotations

import json
import re
from urllib.parse import unquote

import lxml.html
from lxml import etree

DROP_SECTION = re.compile(
    r"^(see also|references|notes|external links|further reading|bibliography|sources|citations|footnotes|"
    r"notes and references|works cited|véase también|referencias|notas|enlaces externos|bibliografía|"
    r"lecturas adicionales|lectura adicional|fuentes|obras citadas|otras lecturas)$", re.I)
DROP_CLASS = re.compile(
    r"\b(navbox|navbox-styles|vertical-navbox|infobox|hatnote|metadata|ambox|mbox-small|sistersitebox|noprint|"
    r"mw-editsection|shortdescription|portalbox|side-box|reflist|references|mw-references-wrap|refbegin|"
    r"mw-empty-elt|sidebar|thumbcaption-magnify|toc|mw-authority-control|authority-control|plainlinks|"
    r"geo-default|coordinates|catlinks|stub|dmbox|tmbox|ombox|cmbox|fmbox|box-|mw-kartographer|haudio|"
    r"listaref|reflist-columns|commons|wikidata|noviewer|printfooter)\b")
KEEP_TAGS = {"section", "h2", "h3", "h4", "p", "ul", "ol", "li", "dl", "dt", "dd", "blockquote", "pre", "code",
             "table", "thead", "tbody", "tr", "th", "td", "caption", "b", "strong", "i", "em", "sub", "sup",
             "figure", "img", "figcaption", "span", "div", "a", "br", "small", "abbr", "var", "kbd", "samp", "s", "u"}
UNWRAP_TAGS = {"div", "span", "small", "abbr", "u", "s"}


def _txt(el) -> str:
    return "".join(el.itertext())


CITATION = re.compile(r"\bdoi\b|ISBN|incorporates|incorpora texto|[Ll]icenciado|derived in whole|licen[cs]ed|\baccessed\b|University Press|Retrieved|\(\d{4}\w?\)\.|\bpp?\. ?\d|\bet al\.", re.I)


def _is_reference_heading(title: str, first_para: str) -> bool:
    """A reference-type heading. "Sources"/"Fuentes" can also be content (sources of current, of gamma rays…):
    kept when what follows is a paragraph of prose rather than citations."""
    title = title.strip()
    if not DROP_SECTION.match(title):
        return False
    if title.lower() in ("sources", "fuentes"):
        return not (len(first_para.split()) >= 20 and not CITATION.search(first_para))
    return True


def _text_words(el) -> int:
    return len(_txt(el).split())


def convert(html: str, lang: str, link_map: dict[str, str], self_id: str, max_words: int | None = None):
    """Returns (article_html, figures[{file, src, w, h, caption}], words, outlinks[titles])."""
    doc = lxml.html.fromstring(html)
    body = doc.find(".//body") if doc.find(".//body") is not None else doc
    zim = 'id="mwoffliner' in html or "_assets_" in html or not body.xpath(".//*[@data-mw-section-id]")
    if zim and not body.xpath(".//section[@data-mw-section-id]"):
        # flat Kiwix page: keep the article container only — the first paragraph that is not inside an infobox,
        # sidebar or other table (those also contain <p>, and taking them as the article loses the text)
        first = body.xpath(".//p[normalize-space()][not(ancestor::table)][not(ancestor::*[contains(@class,'sidebar') "
                           "or contains(@class,'infobox') or contains(@class,'navbox') or contains(@role,'navigation')])]")
        if first:  # the article container itself when there is one: the first paragraph can sit in a formula gallery
            cont = first[0].xpath("ancestor::div[contains(@class,'mw-parser-output')][1]")
            body = cont[0] if cont else first[0].getparent()
    for h in body.xpath(".//div[contains(@class,'mw-heading')]"):
        h.drop_tag()
    for img in body.xpath(".//img"):  # no-picture archives keep placeholders: remove them
        src = img.get("src") or ""
        if src.startswith("data:") or "_assets_" in src or "mwe-math-fallback" in (img.get("class") or ""):
            img.drop_tree()
    for el in body.xpath(".//style|.//link|.//meta|.//script|.//noscript|.//sup[contains(@class,'reference')]"
                         "|.//sup[contains(@class,'mw-ref')]|.//*[@typeof='mw:Extension/references']"
                         "|.//*[@role='navigation']|.//*[@role='note']"):
        el.drop_tree()
    for el in body.xpath(".//*[@class]"):
        if DROP_CLASS.search(el.get("class", "")) and el.getparent() is not None:
            el.drop_tree()
    # drop reference-type sections
    for sec in body.xpath(".//section"):
        hs = sec.xpath("./h2|./h3|./*/h2|./*/h3")
        ps = sec.xpath(".//p[normalize-space()]")
        if hs and _is_reference_heading(_txt(hs[0]), _txt(ps[0]) if ps else ""):
            sec.drop_tree()
    if not body.xpath(".//section"):  # flat layout: drop from a reference-type heading up to the next heading of the same level
        kids = list(body)
        drop_level = None
        for el in kids:
            if el.tag in ("h2", "h3"):
                lvl = int(el.tag[1])
                if drop_level and lvl <= drop_level:
                    drop_level = None
                nxt = el.getnext()
                while nxt is not None and nxt.tag not in ("p", "h2", "h3"):
                    nxt = nxt.getnext()
                if _is_reference_heading(_txt(el), _txt(nxt) if nxt is not None and nxt.tag == "p" else ""):
                    drop_level = lvl
            if drop_level:
                el.drop_tree()
    # formulas → KaTeX delimiters (MWoffliner: <math alttext="{\\displaystyle ...}"> inside span.mwe-math-element)
    for span in body.xpath(".//span[contains(@class,'mwe-math-element')]"):
        m = span.find(".//math")
        alt = (m.get("alttext") if m is not None else "") or ""
        tex = re.sub(r"^\{\\displaystyle\s*(.*)\}$", r"\1", alt.strip(), flags=re.S)
        block = "block" in (span.get("class") or "") or (m is not None and m.get("display") == "block")
        new = etree.Element("div" if block else "span")
        new.set("class", "math")
        new.text = (r"\[" + tex + r"\]") if block else (r"\(" + tex + r"\)")
        new.tail = span.tail
        span.getparent().replace(span, new)
    for m in body.xpath(".//*[@typeof='mw:Extension/math']"):
        try:
            tex = json.loads(m.get("data-mw", "{}"))["body"]["extsrc"].strip()
        except (ValueError, KeyError):
            tex = ""
        block = "block" in (m.get("class") or "")
        new = etree.Element("div" if block else "span")
        new.set("class", "math")
        new.text = (r"\[" + tex + r"\]") if block else (r"\(" + tex + r"\)")
        new.tail = m.tail
        m.getparent().replace(m, new)
    # figures
    figures = []
    for fig in body.xpath(".//figure|.//figure-inline"):
        img = fig.find(".//img")
        res = (img.get("resource") if img is not None else "") or ""
        fname = unquote(res.split("File:", 1)[-1]).replace("_", " ") if "File:" in res or "Archivo:" in res else ""
        if not fname and img is not None:
            fname = unquote(res.rsplit(":", 1)[-1]).replace("_", " ")
        w = int(img.get("width") or 0) if img is not None else 0
        if img is None or w < 80 or fig.tag == "figure-inline" or not (img.get("src") or "").strip():
            fig.drop_tree()
            continue
        cap = fig.find(".//figcaption")
        caption = re.sub(r"\s+", " ", _txt(cap)).strip() if cap is not None else ""
        src = img.get("src", "")
        src = "https:" + src if src.startswith("//") else src
        figures.append({"file": fname, "src": src, "w": w, "h": int(img.get("height") or 0), "caption": caption})
        new = etree.Element("figure")
        new.set("class", "wfig")
        new.set("data-file", fname)
        i = etree.SubElement(new, "img", src=src, width=str(w), height=str(img.get("height") or ""),
                             alt=caption[:180] or fname, loading="lazy", decoding="async")
        fc = etree.SubElement(new, "figcaption")
        fc.text = caption
        new.tail = fig.tail
        fig.getparent().replace(fig, new)
    # links
    used, outlinks = set(), []
    for a in body.xpath(".//a"):
        href = a.get("href") or ""
        target = None
        internal = a.get("rel") == "mw:WikiLink" or href.startswith("./") or (
            zim and href and not href.startswith(("#", "http:", "https:", "//", "mailto:")) and ":" not in href.split("/")[0])
        if internal:
            t = unquote((href[2:] if href.startswith("./") else href).split("#")[0]).replace("_", " ")
            outlinks.append(t)
            target = link_map.get(t) or link_map.get(t[:1].upper() + t[1:])
        if target and target != self_id and target not in used:
            used.add(target)
            for k in list(a.attrib):
                del a.attrib[k]
            a.set("href", f"/{lang}/c/{target}/")
        else:
            a.drop_tag()
    # tables: keep data tables only
    for t in body.xpath(".//table"):
        if "wikitable" not in (t.get("class") or ""):
            t.drop_tree()
    # whitelist tags/attributes
    for el in list(body.iter()):
        if not isinstance(el.tag, str):
            continue
        if el is body:
            continue
        if el.tag not in KEEP_TAGS:
            el.drop_tree() if el.tag in ("iframe", "object", "video", "audio", "form", "input", "button",
                                         "map", "svg", "math") else el.drop_tag()
            continue
        keep = {"a": ("href",), "img": ("src", "width", "height", "alt", "loading", "decoding"),
                "td": ("colspan", "rowspan"), "th": ("colspan", "rowspan", "scope"),
                "figure": ("class", "data-file"), "span": ("class",), "div": ("class",),
                "table": (), "section": ()}.get(el.tag, ())
        for k in list(el.attrib):
            if k not in keep:
                del el.attrib[k]
        if el.tag in ("span", "div") and el.get("class") != "math":
            el.drop_tag()
    for sec in body.xpath(".//section"):
        sec.drop_tag()
    # remove empty paragraphs/headings with no following content
    for p in body.xpath(".//p|.//li"):
        if not _txt(p).strip() and not len(p):
            p.drop_tree()
    out = []
    words = 0
    for el in body:
        if not isinstance(el.tag, str):
            continue
        frag = lxml.html.tostring(el, encoding="unicode")
        out.append(frag)
        words += _text_words(el)
        if max_words and words >= max_words and el.tag not in ("h2", "h3"):
            break
    html_out = "\n".join(out)
    html_out = re.sub(r"(<h[234]>[^<]*</h[234]>\s*)+(?=<h2>|$)", "", html_out)  # headings left without content
    html_out = re.sub(r"\[\s*\d*\s*\]|\[(?:cita requerida|citation needed|nota \d+)\]", "", html_out)
    return html_out.strip(), figures, words, outlinks
