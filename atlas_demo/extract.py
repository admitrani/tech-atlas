"""Article lead and section extraction, retained from Tech Atlas atlas/wikiclass.py."""
import re
import lxml.html

def lead_of(html: str, n=400) -> str:
    """First real paragraph of the article (no infobox, hatnote or coordinates)."""
    doc = lxml.html.fromstring(html)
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
    out = []
    for h in re.findall(r"<h[23][^>]*>(.*?)</h[23]>", html, flags=re.S):
        t = re.sub(r"<[^>]+>", "", h).strip()
        if t and t.lower() not in HEAD_SKIP and t not in out:
            out.append(t)
    return " · ".join(out)[:n]
