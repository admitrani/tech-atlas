"""Second look at the machine-translated Spanish pages (2026-12-08): errors the translation model repeats.

1. Section headings it renders with the wrong word: «Histórico» for "History" (10,326 pages), «Sinopsis» for
   "Overview", «Ejecución» for "Implementations", «Prestaciones» for "Benefits"… Each Spanish heading was checked
   against the English headings of the same pages; fixed by a fixed table.
2. Technical words it takes in their everyday sense: «autobús» for a computer bus, «lúpulo» for a network hop,
   «hachís» for hash, «cáscara» for shell, «velocidad del hocico» for muzzle velocity… Found as the words far more
   frequent in these pages than in pages written in Spanish. Each page that has one goes to the local LLM with the
   entry's English title and definition and the sentences that use the word; it returns exact replacements (or none,
   when the everyday sense is right). Replacements go into both the published page and the stored translation.
   Only words whose everyday sense is almost never the right one here: «interruptor», «apoyar», «bandera»,
   «enchufe», «montón»… were tried and left out (the LLM changed right uses too).

    python -m atlas.mt_polish headings     # the heading table (no LLM)
    python -m atlas.mt_polish det          # replacements that need no LLM («eventualmente» -> «finalmente»…)
    python -m atlas.mt_polish det2         # replacements by field («autobús» -> «bus» on computing pages…)
    python -m atlas.mt_polish words        # propose (resumable) -> review/traduccion/palabras.jsonl
    python -m atlas.mt_polish apply_words  # put the accepted replacements in
"""
from __future__ import annotations

import json
import re
import sqlite3
import sys

from . import config, db, llm

OUT = config.ROOT / "review" / "traduccion" / "palabras.jsonl"
TDB = config.ROOT / "data" / "translations.db"
MODEL = "qwen3.5:9b"

HEADINGS = {
    "Histórico": "Historia", "Sinopsis": "Descripción general", "Sinopsis técnica": "Descripción técnica",
    "Ejecución": "Implementaciones", "Prestaciones": "Ventajas", "Exámenes": "Reseñas", "Ventanas": "Windows",
    "Apoyo": "Compatibilidad", "Zona": "Ubicación", "Más tarde": "Últimos años", "Cuestiones": "Problemas",
    "Liberación": "Lanzamiento", "Liberaciones": "Versiones", "Historial de liberaciones": "Historial de versiones",
    "Complexidad": "Complejidad", "Nueva Zelandia": "Nueva Zelanda", "Pseudocode": "Pseudocódigo",
    "La controversia": "Controversia", "Básicos": "Conceptos básicos", "Calendario": "Cronología",
    "Sumario": "Resumen", "Acerca de": "Descripción general", "Necesidades": "Requisitos",
    "Carrera temprana": "Primeros años de carrera", "La primera infancia y la educación": "Infancia y educación",
    "Principio de trabajo": "Principio de funcionamiento", "Teoría de la operación": "Principio de funcionamiento",
    "Diseño de página de código": "Distribución de la página de códigos",
    "Plataformas soportadas": "Plataformas compatibles",
}
DECADE = re.compile(r"(\d{3}0)s")
HEAD = re.compile(r"(<h([2-4])\b[^>]*>)\s*([^<]{1,80}?)\s*(</h\2>)")

# Spanish word (regex) -> the English word the model mistranslated, and the right renderings by field
WORDS = {
    r"chanclas?": ("flip-flop", "electronics: «biestable», «flip-flop»"),
    r"autob[uú]s(?:es)?": ("bus", "computing/electronics: «bus» (pl. «buses»); a road vehicle stays «autobús»"),
    r"azulejos?": ("tile", "graphics/maps/computing: «tesela», «mosaico»; building: «azulejo»"),
    r"vasos?": ("vessel", "ship: «buque», «embarcación»; pressure/reactor vessel: «recipiente», «vasija»"),
    r"hocico": ("muzzle / nose", "firearm: «boca» («velocidad de boca»); aircraft/rocket: «morro», «ojiva»"),
    r"bozal": ("muzzle", "firearm: «boca» («freno de boca»)"),
    r"lúpulos?": ("hop", "networking: «salto»"),
    r"hach[ií]s": ("hash", "computing: «hash», «función hash», «resumen»"),
    r"enredos?": ("entanglement", "quantum: «entrelazamiento»"),
    r"tenedor(?:es)?": ("fork", "software: «bifurcación»; Unix process: «fork»; bicycle: «horquilla»; "
                                    "tuning fork: «diapasón»"),
    r"arbustos?": ("bush / bushing", "mechanics: «casquillo»; plants: «arbusto»"),
    r"apretón de manos|apretones de manos": ("handshake", "protocols: «negociación», «handshake», «saludo»"),
    r"cáscaras?": ("shell", "computing: «shell», «intérprete de comandos»; engineering: «carcasa», «armazón»; "
                             "physics/chemistry: «capa»"),
    r"alfiler(?:es)?": ("pin", "electronics: «pin», «patilla»; mechanics: «pasador», «clavija»"),
    r"rebanadas?": ("slice", "computing/imaging: «porción», «corte», «segmento»"),
    r"teleobservación": ("remote sensing", "«teledetección»"),
    r"liberaci[oó]n(?:es)?": ("release", "software/products: «versión», «lanzamiento»; chemistry: «liberación»"),
    r"cepas?": ("strain", "materials: «deformación»; biology: «cepa»"),
    r"estrés": ("stress", "materials/mechanics: «tensión», «esfuerzo»; psychology: «estrés»"),
    r"eventualmente": ("eventually", "«finalmente», «con el tiempo», «al final» (not «quizá»)"),
    r"transportistas?": ("carrier", "telecom: «operador», «operadora»; logistics: «transportista»"),
    r"pienso": ("feed", "material input: «alimentación», «carga»; antenna: «alimentador»"),
    r"cheques?": ("check", "computing: «comprobación», «verificación» («checksum»: «suma de verificación»)"),
    r"pedazos?": ("chunk", "computing: «fragmento», «bloque»"),
    r"removid[oa]s?": ("removed", "«eliminado», «retirado», «quitado»"),
    r"chaquetas?": ("jacket", "engine: «camisa» («camisa de agua»); cable: «cubierta», «funda»"),
    r"cuernos?": ("horn", "acoustics/antennas: «bocina», «antena de bocina»"),
    r"volquetes?": ("dump", "computing: «volcado» («volcado de memoria»); trucks: «volquete»"),
    r"escote": ("cleavage", "crystals, fracture, minerals: «clivaje»; chemistry/biology: «escisión»"),
    r"camas? (?:empaquetad[oa]s?|fluidizad[oa]s?|fij[oa]s?|de relleno|de catalizador|de pruebas?)": (
        "bed", "process engineering: «lecho» («lecho empaquetado», «lecho fluidizado»); test bed: «banco de pruebas»"),
    r"guión|guiones": ("script", "writing system: «escritura»; programming: «script», «guion»; film: «guion»"),
}
# what the LLM still looks at, once the fixed and by-field replacements are in (the other words of WORDS were
# either settled there or are too often right: «guión» as a dash, «vasos» of glass, a «chaqueta» you wear…)
LLM_WORDS = r"cáscaras?|cuernos?|azulejos?|cheques?|pienso|escote|chanclas?|hocico"
WORD_RE = re.compile(r"(?<![\wáéíóúñü])(" + "|".join(WORDS) + r")(?![\wáéíóúñü])", re.I)
TAG = re.compile(r"<[^>]+>")

PROMPT = """You correct Spanish pages of a technology encyclopedia that a machine translated from English. The \
machine sometimes takes a technical word in its everyday sense. For each page: the entry, the suspicious word(s) with \
the English word they probably come from and the right renderings, and the sentences that use them.
{pages}
For each wrong use give an exact replacement: "from" is the shortest piece of one sentence, copied character by \
character, that contains the wrong word and the words that must agree with it («el autobús» → «el bus», «la \
chaqueta de agua» → «la camisa de agua», «el estrés residual» → «la tensión residual»); "to" is the corrected piece. \
Change only the mistranslated word and what must agree with it. Give nothing when the everyday sense is right (a \
road bus, a glass vessel for drinking, psychological stress).
Answer JSON: {{"pages": [{{"page": 1, "edits": [{{"from": "...", "to": "..."}}]}}, ...]}} with one entry per page, \
in order ({n} pages)."""


def tcon():
    return sqlite3.connect(TDB, timeout=60)


def pages(con):
    return con.execute("""SELECT a.concept_id, a.body_md, c.title_en, c.def_en FROM articles a
                          JOIN concepts c ON c.id=a.concept_id
                          WHERE a.lang='es' AND json_extract(a.audit,'$.mt') IS NOT NULL""").fetchall()


def fix_headings(body):
    def sub(m):
        t = m.group(3)
        new = HEADINGS.get(t) or (DECADE.sub(r"Década de \1", t) if DECADE.fullmatch(t) else None)
        return f"{m.group(1)}{new}{m.group(4)}" if new else m.group(0)
    return HEAD.sub(sub, body)


def headings():
    con = db.connect()
    t = tcon()
    n = 0
    with db.tx(con), t:
        for cid, body, _, _ in pages(con):
            new = fix_headings(body)
            if new != body:
                con.execute("UPDATE articles SET body_md=? WHERE concept_id=? AND lang='es'", (new, cid))
                r = t.execute("SELECT body FROM tr WHERE concept_id=?", (cid,)).fetchone()
                if r:
                    t.execute("UPDATE tr SET body=? WHERE concept_id=?", (fix_headings(r[0]), cid))
                n += 1
    print(f"{n} pages with headings fixed")


# words that are wrong in these pages whatever the context: replaced without the LLM (same gender, so the rest of
# the sentence still agrees). «liberación» only for a product release (RELEASE); it becomes «publicación».
FIXED = [
    (re.compile(r"\b([Mm])esa(s?) de hach[ií]s\b"), lambda m: ("T" if m.group(1) == "M" else "t") + "abla" + m.group(2) + " hash"),
    (re.compile(r"\b(?:de |del )?hach[ií]s\b"), lambda m: "hash"),
    (re.compile(r"\bHach[ií]s\b"), lambda m: "Hash"),
    (re.compile(r"\b([Ll])úpulo(s?)\b"), lambda m: ("S" if m.group(1) == "L" else "s") + "alto" + m.group(2)),
    (re.compile(r"\b([Tt])eleobservación\b"), lambda m: m.group(1) + "eledetección"),
    (re.compile(r"\b([Ee])ventualmente\b"), lambda m: ("F" if m.group(1) == "E" else "f") + "inalmente"),
    (re.compile(r"\bremovid([oa]s?)\b"), lambda m: "eliminad" + m.group(1)),
    (re.compile(r"\bRemovid([oa]s?)\b"), lambda m: "Eliminad" + m.group(1)),
]
DET = re.compile(r"(?i)eventualmente|removid[oa]s?|hach[ií]s|lúpulos?|teleobservación|liberaci[oó]n(?:es)?")


def _release(text):
    def sub(m):
        w = m.group(0)
        return ("P" if w[0] == "L" else "p") + "ublicaci" + w[len("liberaci"):]
    return re.sub(r"[Ll]iberaci[oó]n(?:es)?(?=(?: (?:de|del) (?:[A-Z0-9](?![a-z]?\d*[+-])|[a-z]+[A-Z0-9]|la versión|su )"
                  r"| (?:estable|inicial|final|pública|candidat)))", sub, text)


def fixed(html):
    """The fixed replacements in the text of a page (not inside tags or code)."""
    parts = re.split(r"(<code\b.*?</code>|<pre\b.*?</pre>|<[^>]+>)", html, flags=re.S)
    for i in range(0, len(parts), 2):
        t = parts[i]
        for rx, f in FIXED:
            t = rx.sub(f, t)
        parts[i] = _release(t)
    return "".join(parts)


def det():
    con = db.connect()
    t = tcon()
    n = 0
    with db.tx(con), t:
        for cid, body, _, _ in pages(con):
            new = fixed(body)
            if new != body:
                con.execute("UPDATE articles SET body_md=? WHERE concept_id=? AND lang='es'", (new, cid))
                r = t.execute("SELECT body FROM tr WHERE concept_id=?", (cid,)).fetchone()
                if r:
                    t.execute("UPDATE tr SET body=? WHERE concept_id=?", (fixed(r[0]), cid))
                n += 1
    print(f"{n} pages with fixed replacements")


# words wrong only in some fields: replaced without the LLM when the page is plainly in that field (CONTEXT) and not in
# the everyday one (NOT); the replacement keeps the gender, so the sentence still agrees
COMPUTING = r"\b(?:datos|procesador|memoria|PCI|E/S|CPU|placa|ordenador|computadora|chip|periféric|software|kernel|núcleo|" \
            r"sistema operativo|programa|código|Linux|Unix|protocolo|red(?:es)? de|servidor|bits?|bytes?)\b"
CONTEXT = [
    # (word, field, everyday field, replacement)
    (r"\b([Aa])utob[uú]s\b", COMPUTING, r"\b(?:escolar|parada|pasajeros|conductor(?:es)?|carretera|tránsito|transporte público|"
     r"urbano|interurbano|trolebús|diésel|chasis)\b", lambda m: ("B" if m.group(1) == "A" else "b") + "us"),
    (r"\b([Aa])utobuses\b", COMPUTING, r"\b(?:escolar(?:es)?|parada|pasajeros|conductor(?:es)?|carretera|tránsito|"
     r"transporte público|urbanos|interurbanos|trolebús|diésel|chasis)\b", lambda m: ("B" if m.group(1) == "A" else "b") + "uses"),
    (r"\b([Tt])enedor de ajuste\b", r".", r"$^", lambda m: ("D" if m.group(1) == "T" else "d") + "iapasón"),
    (r"\b([Tt])enedor(es)?\b", r"\b(?:software|código|proyecto|versión|desarrollador|kernel|Linux|GitHub|libre|bifurca)\b",
     r"\b(?:ajuste|cubiertos|comida|bicicleta|horquilla)\b", lambda m: m.group(1).translate({84: 70, 116: 102})[:1] + "ork" + ("s" if m.group(2) else "")),
    (r"\b([Ee])nredo(s)?\b", r"cuántic", r"$^", lambda m: m.group(1).replace("E", "E") + "ntrelazamiento" + (m.group(2) or "")),
    (r"\b([Aa])pretón de manos\b", r".", r"\b(?:saludo|reunión|presidente|acuerdo)\b", lambda m: ("H" if m.group(1) == "A" else "h") + "andshake"),
    (r"\b([Aa])pretones de manos\b", r".", r"\b(?:saludo|reunión|presidente|acuerdo)\b", lambda m: ("H" if m.group(1) == "A" else "h") + "andshakes"),
    (r"\b([Aa])lfiler(es)?\b", r"\b(?:conector|chip|circuito|placa|señal|zócalo|pines|patillas?|microcontrolador|E/S|GPIO|voltaje|tierra)\b",
     r"\b(?:costura|tela|ropa|mapa)\b", lambda m: ("P" if m.group(1) == "A" else "p") + "in" + ("es" if m.group(2) else "")),
    (r"\b([Ee])strés\b", r"\b(?:tracción|deformación|materiales?|carga|fatiga|corrosión|mecánic[oa]s?|MPa|resistencia|elástic|"
     r"plástic|grieta|fractura|viga|acero|soldadura)\b", r"\b(?:psicológic|salud|paciente|ansiedad|emocional|trabajadores|"
     r"mental|laboral|fisiológic|estrés oxidativo)", lambda m: ("E" if m.group(1) == "E" else "e") + "sfuerzo"),
    (r"\b([Cc])epa(s)?\b", r"\b(?:tracción|deformación|esfuerzo|estrés|elástic|MPa|tensión|material(?:es)?|galga)\b",
     r"\b(?:bacteria|virus|levadura|microorganismo|biológic|cultivo|genétic)", lambda m: ("D" if m.group(1) == "C" else "d") + ("eformaciones" if m.group(2) else "eformación")),
    (r"\b([Pp])edazo(s)?\b", r".", r"$^", lambda m: ("F" if m.group(1) == "P" else "f") + "ragmento" + (m.group(2) or "")),
    (r"\b([Rr])ebanada(s)?\b", COMPUTING, r"\b(?:pan|comida|alimento)\b", lambda m: ("P" if m.group(1) == "R" else "p") + ("orciones" if m.group(2) else "orción")),
    (r"\b([Hh])ocico\b", r"\b(?:bala|arma|cañón|disparo|proyectil|rifle|fusil|pistola|munición|calibre)\b", r"$^", None),
    (r"\b([Bb])ozal\b", r"\b(?:bala|arma|cañón|disparo|proyectil|rifle|fusil|pistola|munición|calibre)\b", r"\b(?:perro|animal)\b", None),
    (r"\b([Vv])aso(s)?\b", r"\b(?:barco|buque|naval|casco|marina|eslora|timón|puerto|navegación|embarcaci|tripulación)\b",
     r"\b(?:vidrio|bebida|agua potable|cristal|laboratorio|sanguíne)", lambda m: ("B" if m.group(1) == "V" else "b") + "uque" + (m.group(2) or "")),
    (r"\b([Tt])ransportista(s)?\b", r"\b(?:móvil(?:es)?|telefon|SIM|LTE|GSM|4G|5G|inalámbric|telecomunicaci)", r"\b(?:carga|camión|mercancías|logístic|flete|semiconductor|portador)",
     lambda m: ("O" if m.group(1) == "T" else "o") + "perador" + ("es" if m.group(2) else "")),
    (r"\b([Cc])haqueta de agua\b", r".", r"$^", lambda m: ("C" if m.group(1) == "C" else "c") + "amisa de agua"),
    (r"\b([Vv])olquete(s)?\b", r"\b(?:memoria|Java|JVM|núcleo|depuración|archivo|proceso|base de datos|SQL|pila)\b", r"\b(?:camión|carga|tierra|minería)\b",
     lambda m: ("V" if m.group(1) == "V" else "v") + "olcado" + (m.group(2) or "")),
    (r"\b([Aa])rbusto(s)?\b", r"\b(?:caucho|eje|cojinete|perno|acoplamiento|rodamiento|suspensión|biela|pasador)\b", r"\b(?:planta|jardín|vegetación|hoja)",
     lambda m: ("C" if m.group(1) == "A" else "c") + "asquillo" + (m.group(2) or "")),
    (r"\b(?:(?:[Ll]as|[Uu]nas?|[Ll]a) )?[Cc]amas? (?:empaquetad|fluidizad|fij)as?\b", r".", r"$^", lambda m: _bed(m.group(0))),
]
MUZZLE = [(r"\bvelocidad (?:del|de) (?:hocico|bozal)\b", "velocidad de boca"), (r"\bfreno de (?:hocico|bozal)\b", "freno de boca"),
          (r"\b(?:del|de) (?:hocico|bozal)\b", "de la boca"), (r"\b[Ee]l (?:hocico|bozal)\b", "la boca")]


def _bed(t):
    """«las camas empaquetadas» -> «los lechos empaquetados» (bed in process engineering)."""
    art = {"las": "los", "una": "un", "unas": "unos", "la": "el"}
    ws = t.split()
    out = []
    for w in ws:
        lw = w.lower()
        if lw in art:
            r = art[lw]
        elif lw in ("cama", "camas"):
            r = "lecho" + ("s" if lw == "camas" else "")
        else:
            r = re.sub(r"a(s?)$", r"o\1", w)
        out.append(r[:1].upper() + r[1:] if w[:1].isupper() else r)
    return " ".join(out)


def by_field(html):
    text = TAG.sub(" ", html)
    parts = re.split(r"(<code\b.*?</code>|<pre\b.*?</pre>|<[^>]+>)", html, flags=re.S)
    for word, field, everyday, f in CONTEXT:
        if not re.search(word, text) or not re.search(field, text) or re.search(everyday, text, re.I):
            continue
        for i in range(0, len(parts), 2):
            if f is None:
                for a, b in MUZZLE:
                    parts[i] = re.sub(a, b, parts[i])
            else:
                parts[i] = re.sub(word, f, parts[i])
    return "".join(parts)


def det2():
    con = db.connect()
    t = tcon()
    n = 0
    with db.tx(con), t:
        for cid, body, _, _ in pages(con):
            new = by_field(body)
            if new != body:
                con.execute("UPDATE articles SET body_md=? WHERE concept_id=? AND lang='es'", (new, cid))
                r = t.execute("SELECT body FROM tr WHERE concept_id=?", (cid,)).fetchone()
                if r:
                    t.execute("UPDATE tr SET body=? WHERE concept_id=?", (by_field(r[0]), cid))
                n += 1
    print(f"{n} pages with replacements by field")


def sentences_with(text, words_found):
    out = []
    for s in re.split(r"(?<=[.!?])\s+|\n+", text):
        if WORD_RE.search(s) and len(s) < 600:
            out.append(s.strip())
    return out


def done():
    have = {}
    if OUT.exists():
        for line in OUT.read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            have[r["id"]] = r
    return have


def words():
    con = db.connect()
    have = done()
    todo = []
    for cid, body, ten, den in pages(con):
        if cid in have:
            continue
        text = TAG.sub("", body)
        found = {m.group(1).lower() for m in WORD_RE.finditer(text)}
        found = {w for w in found if re.fullmatch(LLM_WORDS, w, re.I)}
        if found:
            todo.append((cid, text, ten, den, found))
    print(f"{len(todo)} pages with a suspicious word", flush=True)
    keys = list(WORDS)
    f = OUT.open("a", encoding="utf-8")
    n = e = 0
    for i in range(0, len(todo), 4):
        group = todo[i:i + 4]
        blocks, sents_of = [], []
        for k, (cid, text, ten, den, found) in enumerate(group, 1):
            hints = "\n".join(f"  - «{w}» ← \"{WORDS[key][0]}\": {WORDS[key][1]}"
                              for key in keys for w in sorted(found) if re.fullmatch(key, w, re.I))
            sents = [x for x in sentences_with(text, found) if any(re.search(r"(?i)(?<!\w)" + re.escape(w), x)
                                                                   for w in found)][:4]
            sents_of.append(sents)
            blocks.append(f"PAGE {k}. Entry: «{ten}» — {(den or '')[:200]}\n{hints}\n"
                          + "\n".join(f"  * {x[:400]}" for x in sents))
        try:
            j = llm.chat_json(PROMPT.format(pages="\n\n".join(blocks), n=len(group)), model=MODEL,
                              stage="mt_polish", max_tokens=1200, num_ctx=8192, temperature=0)
            out = {int(x.get("page", 0)): x.get("edits", []) for x in j.get("pages", []) if isinstance(x, dict)}
        except Exception:  # noqa: BLE001
            continue
        for k, ((cid, text, ten, den, found), sents) in enumerate(zip(group, sents_of), 1):
            edits = [x for x in out.get(k, []) or [] if isinstance(x, dict) and isinstance(x.get("from"), str)
                     and isinstance(x.get("to"), str) and x["from"].strip() and x["from"] != x["to"]
                     and any(x["from"] in s_ for s_ in sents) and WORD_RE.search(x["from"])]
            f.write(json.dumps({"id": cid, "found": sorted(found), "edits": edits}, ensure_ascii=False) + "\n")
            e += len(edits)
        f.flush()
        n += len(group)
        if (i // 4) % 50 == 0:
            print(f"  {n}/{len(todo)} pages · {e} replacements", flush=True)
    print(f"done · {n} pages · {e} replacements", flush=True)


def _replace(html, a, b):
    """a -> b in the page's text, also where a link or emphasis sits inside a (tags kept in place)."""
    if a in html:
        return html.replace(a, b)
    return html


RELEASE = re.compile(r"(?:^|\b(?:[Pp]rimera|[Úú]ltima|nueva|próxima|inminente|su|la) )liberaci[oó]n(?:es)?\b"
                     r"(?=$| (?:de|del) (?:[A-Z0-9]|[a-z]+[A-Z0-9]|la versión|su )| (?:estable|inicial|final|pública|candidat))"
                     r"|^Liberaci[oó]n")


def _rx(*words):
    return re.compile(r"\b(?:" + "|".join(words) + ")", re.I)


FINANCE = re.compile(_rx(r"banc[oa]s?\b", "bancari", r"pagos?\b", "dinero", "nómina", "depósito", "efectivo",
                         "beneficiario", "reembolso", "factura", "crédito", "tarjetas? de", "cobro", "firmad",
                         "chequera").pattern + r"|\$", re.I)
LOGIC = _rx("cláusula", "satisfacib", "lógica proposicional", "programación lógica", "Horn-SAT", "Prolog")
MATERIALS = _rx("tracción", "deformaci", "esfuerzo", "tensión", "dúctil", "probeta")
CHEMISTRY = _rx("enlace", "molécul", "radical", "reacci", "químic", "enzim", "proteín")
ACOUSTIC = _rx("antena", "acústic", "sonido", "altavo", "claxon", "automóvil", "coche", "vehículo", "sirena",
               "micrófon", "audio", "guía de onda", "frecuencia", "megáfono", "bocina")
GRAPHICS = _rx("píxel", "GPU", "videojuego", "textura", "render", "mapas? de bits", "teselad", "Windows", "interfaz",
               "gestor(?:es)? de ventanas", "procesador", "chip", "núcleos", "multiplicación de matri", "AutoCAD")
CRYSTAL = _rx("cristal", "fractura", "mineral", "grafeno", "exfoli", "planos? de", "frágil", "tracción", "dúctil",
              "metal")
FIREARM = _rx("cañón", "armas?\\b", "bala", "disparo", "pólvora", "fusil", "rifle", "escopeta", "pistola", "mira")
FIXES = [(r"\b[Uu]n (pequeño |gran |)bocina", r"una \1bocina"), (r"\b[Ee]l bocina", "la bocina"),
         (r"\bdel bocina", "de la bocina"), (r"\bal bocina", "a la bocina"), (r"\bpequeño bocina", "pequeña bocina")]
BUILDING = _rx("pared", "suelo", "techo", "tejad", "cerámic", "baldosa", "mármol", "cubiert", "ladrillo", "piedra",
               "cocina", "baño", "mortero", "fachada")
TILE_FIXES = [(r"\b([Ee])l tesela", r"\1a tesela"), (r"\b([Uu])n tesela", r"\1na tesela"), (r"\bdel tesela", "de la tesela"),
              (r"\bal tesela", "a la tesela"), (r"\b([Ll])os teselas", r"\1as teselas"),
              (r"\b([Dd])ichos teselas", r"\1ichas teselas")]
FOUNDRY_FOOD = _rx("fundici", "molde", "colada", "cera perdida", "arroz", "fruto", "fruta", "huevo", "nuez", "nueces",
                   "semilla", "cacahuete", "cereal", "almendra", "coco")
FARM = _rx("ganad", "animal", "aves", "cerdo", "vacas?\\b", "pollo", "forraje", "piensos compuestos")
LOGIC_CIRCUIT = _rx("lógic", "circuitos? (?:digital|integrad|secuencial|combinacional)", "biestable", "transistor",
                     "sincrón", "FPGA", "contador")


def keep_edit(x, text=""):
    """Filters on the LLM's replacements, by what the page is about. «liberación» is right for energy, chemicals…:
    only product releases change. «cheques» on banking pages are cheques. «escote» on materials and crystal
    pages is «clivaje» (cleavage), «escisión» in chemistry; on other pages it stays (a neckline is a neckline).
    «hocico» on firearm pages is «boca». In logic, «cuerno» is Alfred Horn («cláusula de Cuerno» -> «cláusula de
    Horn»); elsewhere it becomes «bocina» only where the page is about sound or antennas. «azulejo» becomes
    «tesela» only in computing and graphics (marble tiles stay tiles). Foundry and food shells stay «cáscara»
    (Spanish foundry says «moldeo en cáscara»). «pienso» is chemical feed, except on farm pages. «chanclas» are
    flip-flops only in digital circuits."""
    f, to = x["from"], x["to"]
    if re.search(r"(?i)liberaci[oó]n", f):
        return bool(RELEASE.search(f))
    if re.search(r"(?i)cheques?", f):
        return not FINANCE.search(text)
    if re.search(r"(?i)escote", f):
        if CHEMISTRY.search(text) and (not CRYSTAL.search(text) or re.search(r"(?i)enlace|hebra|unión|enzim", f)):
            x["to"] = re.sub(r"(?i)\b(el|un|del|al) escote", lambda m: {"el": "la", "un": "una", "del": "de la",
                             "al": "a la"}[m.group(1).lower()] + " escisión", f)
            x["to"] = re.sub("escote", "escisión", re.sub("Escote", "Escisión", x["to"]))
            x["to"] = re.sub(r"\b([Ee])l primer escisión", r"\1la primera escisión", x["to"])
            return True
        if CRYSTAL.search(text) or MATERIALS.search(text):
            x["to"] = re.sub("escote", "clivaje", re.sub("Escote", "Clivaje", f))
            return True
        return False
    if re.search(r"(?i)cuernos?", f):
        if LOGIC.search(text):
            x["to"] = re.sub(r"\b(?:del|de la|de los) [Cc]uernos?\b|\b[Cc]uernos?\b",
                             lambda m: "de Horn" if m.group(0).startswith("de") else "Horn", f)
            return True
        if not (re.search(r"(?i)bocina", to) and ACOUSTIC.search(text)):
            return False
        for a, b in FIXES:
            x["to"] = re.sub(a, b, x["to"])
        return True
    if re.search(r"(?i)azulejos?", f):
        if not (re.search(r"(?i)tesel|mosaic", to) and GRAPHICS.search(text)) or BUILDING.search(f):
            return False
        for a, b in TILE_FIXES:
            x["to"] = re.sub(a, b, x["to"])
        return True
    if re.search(r"(?i)hocico", f):
        if FIREARM.search(text) and not re.search(r"(?i)\bpez\b|peces|animal", text):
            x["to"] = re.sub(r"(?i)\b(el|un|del|al) hocico", lambda m: {"el": "la", "un": "una", "del": "de la",
                                                                         "al": "a la"}[
                m.group(1).lower()] + " boca", f).replace("hocico", "boca")
            return True
        return "morro" not in to
    if re.search(r"(?i)cáscaras?", f):
        return not FOUNDRY_FOOD.search(text)
    if re.search(r"(?i)pienso", f):
        return not FARM.search(text) and not re.search(r"(?i)\bpienso (?:que|lo)\b", f)
    if re.search(r"(?i)chanclas?", f):
        return bool(re.search(r"(?i)biestable|flip-flop", to) and LOGIC_CIRCUIT.search(text))
    return True


def apply_words():
    con = db.connect()
    t = tcon()
    n = k = 0
    with db.tx(con), t:
        for r in done().values():
            if not r["edits"] or r.get("applied"):
                continue
            row = con.execute("SELECT body_md FROM articles WHERE concept_id=? AND lang='es'", (r["id"],)).fetchone()
            tr = t.execute("SELECT body FROM tr WHERE concept_id=?", (r["id"],)).fetchone()
            if not row:
                continue
            page, trb = row[0], tr[0] if tr else None
            for x in r["edits"]:
                if not keep_edit(x, TAG.sub(" ", row[0])):
                    continue
                if x["from"] in page:
                    page = _replace(page, x["from"], x["to"])
                    trb = _replace(trb, x["from"], x["to"]) if trb else trb
                    k += 1
            con.execute("UPDATE articles SET body_md=? WHERE concept_id=? AND lang='es'", (page, r["id"]))
            if trb is not None:
                t.execute("UPDATE tr SET body=? WHERE concept_id=?", (trb, r["id"]))
            n += 1
    print(f"{k} replacements in {n} pages")

# ---- Phase 2: the rejected title wording inside the page text -----------------------------------------------------
# The machine translation of a page often names its subject with the same wrong wording the title had
# («Sub-lazo desagregado»). Once the title is final (by Codex, or English kept), that wording becomes the title.
# An article before it («el», «una», «del»…) follows the new title's gender and number; the local model gives the
# gender of each title, once.

CODEX_DIR = config.ROOT / "review" / "titulos_es" / "codex"
GENDERS = config.ROOT / "review" / "traduccion" / "generos.json"
ARTICLES = {"el": ("def", ""), "la": ("def", ""), "los": ("def", ""), "las": ("def", ""), "un": ("ind", ""),
            "una": ("ind", ""), "unos": ("ind", ""), "unas": ("ind", ""), "del": ("def", "de"), "al": ("def", "a")}
FORMS = {("def", "m", "s"): "el", ("def", "f", "s"): "la", ("def", "m", "p"): "los", ("def", "f", "p"): "las",
         ("ind", "m", "s"): "un", ("ind", "f", "s"): "una", ("ind", "m", "p"): "unos", ("ind", "f", "p"): "unas"}
GENDER_PROMPT = """For each Spanish noun phrase, give the grammatical gender (m or f) and number (s or p) of its head \
noun, the one an article before the phrase must agree with («Par de bloqueo» → m s; «Pruebas de equipos» → f p; \
«Sistema operativo» → m s; «Heap feng shui» (English) → m s).
{items}
Answer JSON: {{"items": [{{"n": 1, "g": "m", "num": "s"}}, ...]}}"""


def _phase2_items(con):
    for f in sorted((CODEX_DIR / "tandas").glob("t*.tsv")):
        for line in f.read_text(encoding="utf-8").splitlines()[1:]:
            w = line.split("\t")
            rej = w[6].strip() if len(w) > 6 else ""
            if rej in ("", "-"):
                continue
            row = con.execute("SELECT title_es, title_en FROM concepts WHERE id=?", (w[1],)).fetchone()
            new = row[0] or row[1]
            new = re.sub(r"\s*\([^)]*\)$", "", new).strip()
            if new and new.lower() != rej.lower() and not new.lower().startswith(rej.lower() + " "):
                yield w[1], row[1], rej, new


def _gender_by_ending(phrase):
    """Gender and number from the first word's ending, where the ending decides it («-ción» f, «-miento» m…)."""
    w = re.split(r"[ \-]", phrase.strip())[0]
    if not w or not w[0].isalpha() or re.search(r"[A-Z]", w[1:]):
        return None
    w = w.lower()
    if re.search(r"(ciones|siones|dades|tudes|umbres)$", w):
        return ["f", "p"]
    if re.search(r"(mientos|ores|ajes|os)$", w):
        return ["m", "p"]
    if w.endswith("as") and not re.search(r"(mas|pas)$", w):
        return ["f", "p"]
    if re.search(r"(ción|sión|dad|tud|umbre|ncia|ica|ura|ería|ina|osa|ada|ida)$", w):
        return ["f", "s"]
    if re.search(r"(miento|or|aje|ado|ido|o|ón|ismo|ente)$", w) and w not in ("mano", "foto", "radio", "moto"):
        return ["m", "s"]
    return None


def _genders(phrases):
    have = json.loads(GENDERS.read_text(encoding="utf-8")) if GENDERS.exists() else {}
    for p in phrases:
        if p not in have and _gender_by_ending(p):
            have[p] = _gender_by_ending(p)
    todo = sorted({p for p in phrases if p not in have})
    print(f"{len(todo)} titles go to the model for their gender", flush=True)
    for i in range(0, len(todo), 40):
        group = todo[i:i + 40]
        try:
            j = llm.chat_json(GENDER_PROMPT.format(items="\n".join(f"{k}. {x}" for k, x in enumerate(group, 1))),
                              model=MODEL, stage="mt_polish", max_tokens=2000, num_ctx=8192, temperature=0)
        except Exception:  # noqa: BLE001
            continue
        for x in j.get("items", []):
            try:
                k = int(x["n"]) - 1
                if 0 <= k < len(group) and x["g"] in "mf" and x["num"] in "sp":
                    have[group[k]] = [x["g"], x["num"]]
            except (KeyError, TypeError, ValueError):
                pass
        GENDERS.write_text(json.dumps(have, ensure_ascii=False, indent=0), encoding="utf-8")
    return have


def _proper(word, title_en, text):
    """A first word with capitals inside, a later word of the English title (Ordenadores Philco), or a word the page
    writes with a capital mid-sentence (Coq) is a name."""
    return (bool(re.search(r"[A-Z0-9]", word[1:])) or word in title_en.split()[1:]
            or bool(re.search(r"[a-záéíóúñ,] " + re.escape(word) + r"\b", text)))


def _retitle(html, rej, new, title_en, genders):
    """rej -> new in the page text (not inside tags), with case and the article before it adjusted."""
    gn = genders.get(new)
    pat = re.compile(r"(?i)(?:\b(el|la|los|las|un|una|unos|unas|del|al|de la|de los|de las|a la|a los|a las)(\s+)"
                     r"((?:<[^>]+>\s*)*))?\b(" + re.escape(rej) + r")\b(?![^<]*>)")
    k = 0

    def sub(m):
        nonlocal k
        art, sp, tags, found = m.group(1), m.group(2) or "", m.group(3) or "", m.group(4)
        before = html[:m.start()].rstrip()
        first = new.split()[0]
        if _proper(first, title_en, html) or new.isupper():
            t = new
        elif found[0].isupper() and not art and (not before or before[-1] in ".:;!?>\n" or before.endswith("<b>")):
            t = new[0].upper() + new[1:]
        else:
            t = new[0].lower() + new[1:]
        k += 1
        if not art:
            return t
        a = art.lower()
        prep = {"del": "de", "al": "a"}.get(a, a.split()[0] if " " in a else "")
        base = a.split()[-1] if " " in a else a
        kind = ARTICLES.get(base, ("def", ""))[0] if base not in ("del", "al") else "def"
        if gn:
            form = FORMS[(kind, gn[0], gn[1])]
            if prep == "de" and form == "el":
                out = "del"
            elif prep == "a" and form == "el":
                out = "al"
            else:
                out = f"{prep} {form}".strip()
        else:
            out = a
        if art[0].isupper():
            out = out[0].upper() + out[1:]
        return f"{out}{sp}{tags}{t}"

    return pat.sub(sub, html), k


def titles():
    """Phase 2: the rejected title wording in each page's machine-translated text becomes the final title."""
    con = db.connect()
    t = tcon()
    items = [(cid, ten, rej, new) for cid, ten, rej, new in _phase2_items(con)
             if con.execute("SELECT 1 FROM articles WHERE concept_id=? AND lang='es' AND json_extract(audit,'$.mt') "
                            "IS NOT NULL AND body_md LIKE ?", (cid, f"%{rej}%")).fetchone()]
    print(f"{len(items)} pages repeat their rejected title", flush=True)
    genders = _genders([new for cid, _, rej, new in items if re.search(
        r"(?i)\b(?:el|la|los|las|un|una|unos|unas|del|al)\s+(?:<[^>]+>\s*)*" + re.escape(rej) + r"\b",
        con.execute("SELECT body_md FROM articles WHERE concept_id=? AND lang='es'", (cid,)).fetchone()[0])])
    n = k = 0
    with db.tx(con), t:
        for cid, ten, rej, new in items:
            body = con.execute("SELECT body_md FROM articles WHERE concept_id=? AND lang='es'", (cid,)).fetchone()[0]
            nb, c = _retitle(body, rej, new, ten, genders)
            if not c:
                continue
            con.execute("UPDATE articles SET body_md=? WHERE concept_id=? AND lang='es'", (nb, cid))
            tr = t.execute("SELECT body FROM tr WHERE concept_id=?", (cid,)).fetchone()
            if tr:
                t.execute("UPDATE tr SET body=? WHERE concept_id=?", (_retitle(tr[0], rej, new, ten, genders)[0], cid))
            n += 1
            k += c
    print(f"{k} mentions in {n} pages now use the final title ({len(genders)} genders known)")



if __name__ == "__main__":
    {"headings": headings, "det": det, "det2": det2, "words": words, "apply_words": apply_words, "titles": titles}[sys.argv[1]]()
