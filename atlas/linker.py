"""Contextual internal links.

Builds an alias index for every published concept and links the first
occurrence of each referenced concept in an article, skipping code, math,
headings and existing links. Ambiguity rules:
  * an alias shared by several concepts links only if exactly one of them is a
    graph neighbour of the current article; otherwise it is left unlinked;
  * single common words ("class", "proxy", "model") link only to neighbours;
  * acronyms must match case-sensitively;
  * never self-links; at most one link per target and ~1 link / 45 words.
"""
from __future__ import annotations

import re
import unicodedata
from collections import defaultdict

COMMON = set("""data system systems network model models process class function object state service server client
time type types value values file files code language memory record table field event events key keys page pages
image images signal signals power energy control design method methods structure test tests unit units order
interface application applications program programs device devices machine machines tool tools agent agents
pattern patterns stream streams token tokens graph graphs tree trees node nodes layer layers frame frames block
blocks source sources target set sets map maps list lists array arrays string strings number numbers address
port ports message messages channel channels thread threads task tasks job jobs session sessions proxy cache
filter filters index matrix vector bit byte word words module modules package packages library libraries
datos sistema sistemas red redes modelo modelos proceso clase función objeto estado servicio servidor cliente
tiempo tipo valor archivo código lenguaje memoria registro tabla campo evento clave página imagen señal
energía control diseño método estructura prueba unidad orden interfaz aplicación programa dispositivo máquina
herramienta agente patrón flujo nodo capa marco bloque fuente objetivo conjunto mapa lista cadena número
dirección puerto mensaje canal hilo tarea sesión filtro índice matriz vector palabra módulo paquete biblioteca""".split())


def norm(s: str) -> str:
    s = unicodedata.normalize("NFKC", s).lower()
    return re.sub(r"\s+", " ", s).strip()


class Linker:
    def __init__(self, aliases: dict[str, list[tuple[str, str]]], lang: str, area_of: dict[str, str] | None = None):
        """aliases: concept_id -> [(alias, kind)]; area_of: concept_id -> area id (for ambiguous short names)"""
        self.lang = lang
        self.area_of = area_of or {}
        self.index: dict[str, set[str]] = defaultdict(set)
        self.case_sensitive: dict[str, str] = {}
        self.orig: dict[str, set[str]] = defaultdict(set)
        self.maxlen = 1
        for cid, als in aliases.items():
            for a, _kind in als:
                a = a.strip()
                if len(a) < 2 or len(a) > 80 or re.fullmatch(r"[\d\W]+", a):
                    continue
                n = norm(a)
                self.index[n].add(cid)
                self.orig[n].add(a)
                if re.fullmatch(r"[A-Z0-9][A-Z0-9.+\-/]{1,9}", a):  # acronym
                    self.case_sensitive[n] = a
                self.maxlen = max(self.maxlen, len(n.split()))
        self.maxlen = min(self.maxlen, 7)

    def _resolve(self, n: str, surface: str, cid: str, neighbours: set[str]) -> str | None:
        ids = self.index.get(n)
        if not ids:
            return None
        if n in self.case_sensitive and surface != self.case_sensitive[n]:
            return None
        ids = ids - {cid}
        if not ids:
            return None
        single = " " not in n
        single_common = single and (n in COMMON or len(n) <= 3 and n not in self.case_sensitive)
        if single and n not in self.case_sensitive:
            capitalised = [o for o in self.orig[n] if o != o.lower()]
            if capitalised:
                # proper names ("Linux", "Llama") must match exactly as written; "llama" (verb) does not link
                if surface not in capitalised:
                    single_common = True
            else:
                single_common = True  # lower-case common noun: only link when it is a related concept
        if len(ids) == 1:
            t = next(iter(ids))
            if single_common and t not in neighbours:
                return None
            if single and t not in neighbours and self.area_of and self.area_of.get(t) != self.area_of.get(cid):
                return None  # one-word names and acronyms are ambiguous across fields (PV, NSS, Black, Maxwell)
            return t
        near = ids & neighbours
        return next(iter(near)) if len(near) == 1 else None

    WORD = re.compile(r"[\w][\w+#.\-/']*[\w+#]|[\w]", re.U)

    def link_text(self, text: str, cid: str, neighbours: set[str], used: set[str], budget: list[int],
                  href, fmt=None) -> str:
        toks = [(m.start(), m.end(), m.group(0)) for m in self.WORD.finditer(text)]
        out, pos, i = [], 0, 0
        while i < len(toks) and budget[0] > 0:
            hit = None
            for L in range(min(self.maxlen, len(toks) - i), 0, -1):
                s, e = toks[i][0], toks[i + L - 1][1]
                surface = text[s:e]
                t = self._resolve(norm(surface), surface, cid, neighbours)
                if t and t not in used:
                    hit = (s, e, t, L)
                    break
            if hit:
                s, e, t, L = hit
                out.append(text[pos:s])
                out.append(fmt(text[s:e], href(t)) if fmt else f"[{text[s:e]}]({href(t)})")
                pos = e
                used.add(t)
                budget[0] -= 1
                i += L
            else:
                i += 1
        out.append(text[pos:])
        return "".join(out)

    SKIP = re.compile(r"(```[\s\S]*?```|\$\$[\s\S]*?\$\$|\$[^$\n]+\$|`[^`\n]+`|\[[^\]]*\]\([^)]*\)|\[S\d+\]|<[^>]+>)")

    def link_markdown(self, md: str, cid: str, neighbours: set[str], href) -> tuple[str, set[str]]:
        used: set[str] = set()
        n_words = len(re.findall(r"\w+", md))
        budget = [max(4, n_words // 45)]
        out, in_fence, in_math = [], False, False
        for line in md.split("\n"):
            st = line.strip()
            if st.startswith("```"):
                in_fence = not in_fence
                out.append(line)
                continue
            if st == "$$" or (st.startswith("$$") and not st.endswith("$$", 2)):
                in_math = not in_math
                out.append(line)
                continue
            if in_fence or in_math or line.startswith("#") or line.startswith("|---") or not st:
                out.append(line)
                continue
            parts = self.SKIP.split(line)
            for k, p in enumerate(parts):
                if k % 2 == 0 and p:
                    parts[k] = self.link_text(p, cid, neighbours, used, budget, href)
            out.append("".join(parts))
        return "\n".join(out), used


    def link_html(self, html: str, cid: str, neighbours: set[str], href, already: set[str]) -> tuple[str, set[str]]:
        """Add links inside text nodes of an HTML fragment (skips existing links, code, formulas, headings)."""
        import lxml.html
        root = lxml.html.fragment_fromstring(html, create_parent="div")
        used = set(already)
        n_words = len(" ".join(root.itertext()).split())
        budget = [max(4, n_words // 45)]
        A, B, C = "\ue000", "\ue001", "\ue002"
        fmt = lambda txt, h: f"{A}{h}{B}{txt}{C}"
        skip = {"a", "code", "pre", "h2", "h3", "h4", "figcaption", "th", "caption", "kbd", "samp", "var"}
        for el in root.iter("p", "li", "dd", "td"):
            if any(x.tag in skip for x in el.iterancestors()):
                continue
            if el.text and budget[0] > 0:
                el.text = self.link_text(el.text, cid, neighbours, used, budget, href, fmt)
            for ch in el:
                if ch.tail and budget[0] > 0:
                    ch.tail = self.link_text(ch.tail, cid, neighbours, used, budget, href, fmt)
        out = "".join(lxml.html.tostring(c, encoding="unicode") for c in root)
        out = re.sub(A + "([^" + B + "]*)" + B + "(.*?)" + C, lambda m: f'<a href="{m.group(1)}">{m.group(2)}</a>', out)
        return out, used - set(already)
