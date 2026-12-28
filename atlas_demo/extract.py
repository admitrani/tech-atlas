"""Article lead and section extraction, retained from Tech Atlas atlas/wikiclass.py."""
import re
import lxml.html
from lxml.etree import ParserError

def lead_of(html: str, n=400) -> str:
    """First real paragraph of the article (no infobox, hatnote or coordinates)."""
    try:
        doc = lxml.html.fromstring(html)
    except ParserError:
        return ""
    for el in doc.xpath('//*[contains(@class,"infobox") or contains(@class,"hatnote") or contains(@class,"navbox") '
                       'or contains(@class,"sidebar") or contains(@class,"metadata")]|//table|//style|//sup'):
        el.drop_tree()
    for p in doc.xpath("//p"):
        t = " ".join(p.text_content().split())
        if len(t) > 60:
            return t[:n]
    return ""

HEAD_SKIP = {"references", "see also", "external links", "notes", "further reading", "bibliography", "sources",
             "citations", "footnotes", "notes and references", "references and notes", "works cited", "gallery"}

def heads_of(html: str, n=300) -> str:
    """Titles of the article's sections (what the article talks about), boilerplate sections left out."""
    try:
        doc = lxml.html.fromstring(html)
    except ParserError:
        return ""
    out = []
    for h in doc.xpath("//h2|//h3"):
        for edit in h.xpath('.//*[contains(@class, "mw-editsection")]'):
            edit.drop_tree()
        t = " ".join(h.text_content().split())
        t = re.sub(r"\s*\[edit\]\s*$", "", t, flags=re.I).strip()
        if t and t.lower() not in HEAD_SKIP and t not in out:
            out.append(t)
    return " · ".join(out)[:n]
