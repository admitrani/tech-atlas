"""Classify the whole local English Wikipedia (Kiwix ZIM) with the pilot's best model — real lists, not estimates.

Stages (each resumable, results in data/wikifull.db):
  filter   train the cheap first filter (words of the title and first paragraph only) on the pilot labels and pick
           the score that keeps ~20% of random Wikipedia (on the pilot it kept 53/53 technical concepts).
  extract  read every article of the ZIM in parallel, score it with the first filter; store title and score for all,
           first paragraph only for those that pass (candidates).
  features for the candidates: meaning fingerprint (local Ollama), Wikidata types and number of Wikipedias,
           links (how many, how many to technology articles).
  score      pass 1: fast model on the policy-v2 labels (p_lin).
  score_bert small model (DeBERTa) on every candidate (p_bert) — optional, slow.
  inlinks    core = pass-1 accepted; count links from the core to every title (extra signal, never a condition).
  rescore    pass 2: fast model + links-from-core (p_lin2); p = mean with p_bert; thresholds chosen on eval3.
  export     accepted / reserve / discarded lists (logs/wikifull_*.tsv) and counts.

    python -m atlas.wikifull filter | extract | features | score | score_bert | inlinks | rescore | export
"""
from __future__ import annotations

import math
import pickle
import re
import sqlite3
import sys
import time
from multiprocessing import Pool
from urllib.parse import unquote

import numpy as np

from . import config

DB = config.DATA / "wikifull.db"
EMB = config.DATA / "wikifull_emb.npy"
FILTER = config.DATA / "wikifull_filter.pkl"
KEEP_SHARE = 0.20
CHUNK = 20_000


def connect():
    con = sqlite3.connect(DB, timeout=60)
    con.execute("""CREATE TABLE IF NOT EXISTS page (id INTEGER PRIMARY KEY, title TEXT, p1 REAL, cand INTEGER,
                   lead TEXT, row INTEGER, qid TEXT, wd TEXT, n_sl INTEGER, n_links INTEGER, n_ref INTEGER,
                   p_lin REAL, p_bert REAL, p REAL)""")
    if "heads" not in [r[1] for r in con.execute("PRAGMA table_info(page)")]:
        con.execute("ALTER TABLE page ADD COLUMN heads TEXT")
    con.execute("CREATE TABLE IF NOT EXISTS done (start INTEGER PRIMARY KEY)")
    return con


# ------------------------------------------------------------------ 1. first filter
def filter_model():
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    pc = sqlite3.connect(config.DATA / "wikiclass.db")
    tr = pc.execute("SELECT title, lead, dec FROM art WHERE split IN ('train','train2','test','test2') "
                    "AND dec IN ('si','menor','duda','no')").fetchall()
    tf = TfidfVectorizer(sublinear_tf=True, ngram_range=(1, 2), min_df=2, max_features=200_000)
    m = LogisticRegression(C=2, max_iter=4000, class_weight="balanced").fit(
        tf.fit_transform([f"{t} {l}" for t, l, _ in tr]), [d != "no" for _, _, d in tr])
    rnd = pc.execute("SELECT title, lead FROM art WHERE source='random'").fetchall()
    p = m.predict_proba(tf.transform([f"{t} {l}" for t, l in rnd]))[:, 1]
    th = float(np.quantile(p, 1 - KEEP_SHARE))
    FILTER.write_bytes(pickle.dumps({"tf": tf, "m": m, "th": th}))
    fin = pc.execute("SELECT title, lead, dec, fam FROM art WHERE split='final' AND dec != 'fuera'").fetchall()
    pf = m.predict_proba(tf.transform([f"{t} {l}" for t, l, _, _ in fin]))[:, 1]
    kept = [(d, f) for (_, _, d, f), v in zip(fin, pf) if v >= th]
    print(f"threshold {th:.3f} keeps {np.mean(p >= th):.1%} of {len(rnd)} random pilot articles; on the reserved "
          f"final sample it keeps {sum(d == 'si' for d, _ in kept)}/{sum(r[2] == 'si' for r in fin)} 'sí'")


# ------------------------------------------------------------------ 2. read everything
_F = None
_A = None


def _init():
    global _F, _A
    from .catalog import zim
    _F = pickle.loads(FILTER.read_bytes())
    _A = zim()


def _chunk(start):
    from .wikiclass import lead_of
    rows = []
    for i in range(start, min(start + CHUNK, _A.all_entry_count)):
        e = _A._get_entry_by_id(i)
        if e.is_redirect:
            continue
        it = e.get_item()
        if not it.mimetype.startswith("text/html") or e.title.startswith(("Portal:", "Wikipedia:", "Template:")):
            continue
        lead = lead_of(bytes(it.content).decode("utf-8", "replace"))
        if lead:
            rows.append((i, e.title, lead))
    if not rows:
        return start, []
    p = _F["m"].predict_proba(_F["tf"].transform([f"{t} {l}" for _, t, l in rows]))[:, 1]
    return start, [(i, t, float(v), int(v >= _F["th"]), l if v >= _F["th"] else None)
                   for (i, t, l), v in zip(rows, p)]


def extract(workers=6):
    from .catalog import zim
    con = connect()
    total = zim().all_entry_count
    done = {r[0] for r in con.execute("SELECT start FROM done")}
    todo = [s for s in range(0, total, CHUNK) if s not in done]
    t0, n = time.time(), 0
    with Pool(workers, initializer=_init) as pool:
        for start, rows in pool.imap_unordered(_chunk, todo):
            con.executemany("INSERT OR REPLACE INTO page (id, title, p1, cand, lead) VALUES (?,?,?,?,?)", rows)
            con.execute("INSERT INTO done VALUES (?)", (start,))
            con.commit()
            n += 1
            if n % 20 == 0:
                el = time.time() - t0
                print(f"  {n}/{len(todo)} blocks · {el / 60:.0f} min · ~{el / n * (len(todo) - n) / 3600:.1f} h left",
                      flush=True)
    print("extract done", con.execute("SELECT COUNT(*), SUM(cand) FROM page").fetchone())


# ------------------------------------------------------------------ 3. expensive data for the candidates
def _embed(con):
    import requests
    rows = con.execute("SELECT id, title, lead FROM page WHERE cand=1 ORDER BY id").fetchall()
    con.executemany("UPDATE page SET row=? WHERE id=?", [(k, r[0]) for k, r in enumerate(rows)])
    con.commit()
    out = np.lib.format.open_memmap(EMB, mode="r+" if EMB.exists() else "w+", dtype=np.float16,
                                    shape=(len(rows), 768))
    t0 = time.time()
    for k in range(0, len(rows), 64):
        if np.abs(out[k + min(63, len(rows) - k - 1)]).sum() > 0:
            continue
        chunk = rows[k:k + 64]
        for _ in range(5):
            try:
                r = requests.post("http://localhost:11434/api/embed", timeout=120, json={
                    "model": "nomic-embed-text", "keep_alive": "30m",
                    "input": [f"classification: {t}. {l[:300]}" for _, t, l in chunk]})
                r.raise_for_status()
                break
            except requests.RequestException as e:
                print("  retry:", e, flush=True)
                time.sleep(5)
        else:
            raise SystemExit("embedding server not answering")
        out[k:k + len(chunk)] = np.array(r.json()["embeddings"], dtype=np.float16)
        if (k // 64) % 500 == 0:
            out.flush()
            print(f"  embed {k}/{len(rows)} · {(time.time() - t0) / 60:.0f} min", flush=True)
    out.flush()


def _wikidata(con):
    from . import http, wiki
    from .wikiclass import WD_PROPS
    todo = [r[0] for r in con.execute("SELECT title FROM page WHERE cand=1 AND qid IS NULL")]
    t0 = time.time()
    for k in range(0, len(todo), 500):
        part = todo[k:k + 500]
        got = wiki.titles_to_qids("en", part)
        con.executemany("UPDATE page SET qid=? WHERE title=? AND cand=1",
                        [(got[t][1] if t in got else "-", t) for t in part])
        con.commit()
        if k % 50_000 == 0:
            print(f"  ids {k}/{len(todo)} · {(time.time() - t0) / 60:.0f} min", flush=True)
    rows = con.execute("SELECT id, qid FROM page WHERE cand=1 AND wd IS NULL AND qid LIKE 'Q%'").fetchall()

    def fetch(chunk):
        """Types and number of Wikipedias for up to 50 items; a batch with huge items is split, one by one at worst."""
        try:
            r = http.get(wiki.WD_API, {"action": "wbgetentities", "ids": "|".join(q for _, q in chunk),
                                       "props": "claims|sitelinks", "format": "json"}, cache=False,
                         max_bytes=40_000_000)
        except http.FetchError:
            if len(chunk) == 1:
                return [("-", 0, chunk[0][0])]
            return [u for j in range(0, len(chunk), 5) for u in fetch(chunk[j:j + 5])]
        ents = r.get("entities", {})
        upd = []
        for cid, q in chunk:
            e = ents.get(q, {})
            toks = [f"{p}_{v}" for p in WD_PROPS for v in wiki.claim_ids(e, p)] if e else []
            upd.append((" ".join(toks) or "-", len(e.get("sitelinks", {})), cid))
        return upd

    from concurrent.futures import ThreadPoolExecutor
    chunks = [rows[k:k + 50] for k in range(0, len(rows), 50)]
    # downloads overlap; the shared Wikimedia throttle in atlas.http still spaces the requests
    with ThreadPoolExecutor(3) as ex:
        for n, upd in enumerate(ex.map(fetch, chunks), 1):
            con.executemany("UPDATE page SET wd=?, n_sl=? WHERE id=?", upd)
            if n % 200 == 0:
                con.commit()
                print(f"  types {n * 50}/{len(rows)} · {(time.time() - t0) / 60:.0f} min", flush=True)
    con.commit()


def _links(con):
    from .catalog import zim
    from .wikiclass import heads_of
    from .wikiclass_night import reference_titles
    ref = reference_titles()
    a = zim()
    cache: dict[str, str | None] = {}

    def resolve(path):
        if path not in cache:
            t = None
            if a.has_entry_by_path(path):
                e, h = a.get_entry_by_path(path), 0
                while e.is_redirect and h < 5:
                    e, h = e.get_redirect_entry(), h + 1
                t = e.title
            if len(cache) < 4_000_000:
                cache[path] = t
            return t
        return cache[path]

    rows = con.execute("SELECT id, title FROM page WHERE cand=1 AND n_links IS NULL").fetchall()
    t0, out = time.time(), []
    for k, (cid, title) in enumerate(rows, 1):
        html = bytes(a._get_entry_by_id(cid).get_item().content).decode("utf-8", "replace")
        seen, n, r = set(), 0, 0
        for href in re.findall(r'<a [^>]*href="([^"#?:]+)"', html.split('class="zim-footer"')[0]):
            path = unquote(href).lstrip("./")
            if not path or path in seen or path.startswith("http"):
                continue
            seen.add(path)
            t = resolve(path)
            if t and t != title:
                n += 1
                r += t in ref
        out.append((n, r, heads_of(html), cid))
        if k % 5000 == 0:
            con.executemany("UPDATE page SET n_links=?, n_ref=?, heads=? WHERE id=?", out)
            con.commit()
            out = []
            if k % 50_000 == 0:
                print(f"  links {k}/{len(rows)} · {(time.time() - t0) / 60:.0f} min", flush=True)
    con.executemany("UPDATE page SET n_links=?, n_ref=?, heads=? WHERE id=?", out)
    con.commit()


def features(which="embed,wikidata,links"):
    con = connect()
    for step in which.split(","):
        print(f"== {step}", flush=True)
        {"embed": _embed, "wikidata": _wikidata, "links": _links}[step](con)
    print("features done")


# ------------------------------------------------------------------ 4. score
TRAIN = "('train','train2','test','test2','train3')"
INLINKS = config.DATA / "wikifull_inlinks.pkl"
THRESH = config.DATA / "wikifull_thresholds.json"


def _pilot(where):
    pc = sqlite3.connect(config.DATA / "wikiclass.db")
    return pc.execute("SELECT id, title, lead, COALESCE(wd,''), COALESCE(n_links,0), COALESCE(n_ref,0), "
                      f"COALESCE(n_sl,0), dec, p_bert2 FROM art WHERE {where}").fetchall()


def _fast_model(inl=None):
    """Fast model on every policy-v2 label except the held-out samples (eval3, final). With `inl` (title -> number of
    core articles linking to it) it also uses that count. Returns predict(rows, emb_matrix)."""
    from scipy.sparse import csr_matrix, hstack
    from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from .wikiclass import EMB as PILOT_EMB
    tr = _pilot(f"split IN {TRAIN} AND dec IN ('si','menor','no')")
    pemb = np.load(PILOT_EMB).astype(np.float32)
    tf = TfidfVectorizer(sublinear_tf=True, ngram_range=(1, 2), min_df=2, max_features=200_000)
    cv = CountVectorizer(binary=True, token_pattern=r"P\d+_Q\d+", lowercase=False, min_df=2)

    def num(rs):
        f = [[math.log1p(r[4]), math.log1p(r[5]), r[5] / max(1, r[4]), math.log1p(r[6])]
             + ([math.log1p(inl.get(r[1], 0))] if inl is not None else []) for r in rs]
        return csr_matrix(np.array(f) * 3)

    A = hstack([tf.fit_transform([f"{r[1]} {r[2]}" for r in tr]), csr_matrix(pemb[[r[0] for r in tr]]),
                cv.fit_transform([r[3] for r in tr]), num(tr)]).tocsr()
    m = LogisticRegression(C=2, max_iter=4000, class_weight="balanced").fit(A, [r[7] == "si" for r in tr])

    def predict(rs, E):
        X = hstack([tf.transform([f"{r[1]} {r[2]}" for r in rs]), csr_matrix(np.asarray(E, dtype=np.float32)),
                    cv.transform([r[3] for r in rs]), num(rs)]).tocsr()
        return m.predict_proba(X)[:, 1]

    predict.pilot_emb = pemb
    return predict


def _cand_rows(con, where="cand=1"):
    return con.execute("SELECT id, title, lead, COALESCE(wd,''), COALESCE(n_links,0), COALESCE(n_ref,0), "
                       f"COALESCE(n_sl,0), row FROM page WHERE {where} ORDER BY id").fetchall()


def _apply_fast(con, predict, col):
    emb = np.load(EMB, mmap_mode="r")
    rows = _cand_rows(con)
    t0 = time.time()
    for k in range(0, len(rows), 20_000):
        ch = rows[k:k + 20_000]
        con.executemany(f"UPDATE page SET {col}=? WHERE id=?",
                        [(float(p), r[0]) for p, r in zip(predict(ch, emb[[r[7] for r in ch]]), ch)])
        con.commit()
        print(f"  {col} {k}/{len(rows)} · {(time.time() - t0) / 60:.0f} min", flush=True)


def score_bert():
    """Small model (DeBERTa, retrained on all policy-v2 labels) on every candidate -> p_bert. The slow part."""
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    con = connect()
    dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    tok = AutoTokenizer.from_pretrained(config.DATA / "wikiclass_bert2")
    bm = AutoModelForSequenceClassification.from_pretrained(config.DATA / "wikiclass_bert2").float().to(dev).eval()
    rows = con.execute("SELECT id, title, lead FROM page WHERE cand=1 AND p_bert IS NULL ORDER BY id").fetchall()
    t0 = time.time()
    for k in range(0, len(rows), 2048):
        ch, pb = rows[k:k + 2048], []
        with torch.no_grad():
            for j in range(0, len(ch), 64):
                sub = ch[j:j + 64]
                enc = tok([f"{r[1]}. {r[2][:600]}" for r in sub], truncation=True, max_length=160,
                          padding="max_length", return_tensors="pt").to(dev)
                pb += torch.softmax(bm(**enc).logits, -1)[:, 1].float().cpu().tolist()
        con.executemany("UPDATE page SET p_bert=? WHERE id=?", [(float(b), r[0]) for b, r in zip(pb, ch)])
        con.commit()
        if (k // 2048) % 25 == 0:
            torch.mps.empty_cache() if dev.type == "mps" else None
            print(f"  bert {k}/{len(rows)} · {(time.time() - t0) / 60:.0f} min", flush=True)
    print("bert done")


def _calibrate(pred, use_bert):
    """Thresholds on the held-out eval3 sample (1,200 random articles of the scored band, judged blind): the lowest
    score with precision >= 95/90/80%, and a reserve floor that keeps 97% of the judged-yes above it."""
    import json
    ev = _pilot("split='eval3' AND dec IN ('si','menor','no')")  # duda = not judged
    pl = pred(ev, pred.pilot_emb[[r[0] for r in ev]])
    p = (pl + np.array([r[8] or 0 for r in ev])) / 2 if use_bert else pl
    y = np.array([r[7] == "si" for r in ev])
    order = np.argsort(-p)
    tp = np.cumsum(y[order])
    prec = tp / np.arange(1, len(p) + 1)
    out = {"bert": use_bert, "n_eval": len(ev), "n_si": int(y.sum())}
    for name, target in (("hi95", 0.95), ("hi90", 0.90), ("hi80", 0.80)):
        ok = np.where(prec >= target)[0]
        k = ok.max() if len(ok) else 0
        out[name] = float(p[order[k]])
        out[name + "_recall"] = round(float(tp[k] / y.sum()), 3)
    out["lo"] = float(p[order[min(np.searchsorted(tp, 0.97 * y.sum()), len(p) - 1)]])
    THRESH.write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1), flush=True)
    return out


def _use_bert(con):
    return con.execute("SELECT COUNT(*) FROM page WHERE cand=1 AND p_bert IS NULL").fetchone()[0] == 0


def score():
    """Pass 1: fast model without links-from-core -> p_lin; thresholds of pass 1 (the core for pass 2)."""
    con = connect()
    pred = _fast_model()
    _apply_fast(con, pred, "p_lin")
    _calibrate(pred, _use_bert(con))
    print("score done")


def inlinks(core=None):
    """Pass 2a: core = candidates accepted by pass 1 (precision >= 90% on eval3); count, for every title in
    Wikipedia, how many core articles link to it. Links are only an extra signal for the model, never a condition."""
    import json
    from collections import Counter
    from .catalog import zim
    con = connect()
    core = float(core if core is not None else json.loads(THRESH.read_text())["hi90"])
    expr = "(p_lin + p_bert) / 2" if _use_bert(con) else "p_lin"
    ids = [r[0] for r in con.execute(f"SELECT id FROM page WHERE cand=1 AND {expr} >= ?", (core,))]
    print(f"core: {len(ids)} articles ({expr} >= {core})", flush=True)
    a = zim()
    cache: dict[str, str | None] = {}
    cnt: Counter = Counter()
    t0 = time.time()
    for k, cid in enumerate(ids, 1):
        e = a._get_entry_by_id(cid)
        html = bytes(e.get_item().content).decode("utf-8", "replace").split('class="zim-footer"')[0]
        seen = set()
        for href in re.findall(r'<a [^>]*href="([^"#?:]+)"', html):
            path = unquote(href).lstrip("./")
            if not path or path.startswith("http"):
                continue
            if path in cache:
                t = cache[path]
            else:
                t = None
                if a.has_entry_by_path(path):
                    x, h = a.get_entry_by_path(path), 0
                    while x.is_redirect and h < 5:
                        x, h = x.get_redirect_entry(), h + 1
                    t = x.title
                if len(cache) < 4_000_000:
                    cache[path] = t
            if t and t != e.title:
                seen.add(t)
        cnt.update(seen)
        if k % 20_000 == 0:
            print(f"  {k}/{len(ids)} · {(time.time() - t0) / 60:.0f} min", flush=True)
    INLINKS.write_bytes(pickle.dumps(dict(cnt)))
    print(f"inlinks done: {len(cnt)} titles linked from the core")


def rescore():
    """Pass 2b: fast model with the links-from-core count -> p_lin2; final p = mean with p_bert when it exists.
    Then pick the thresholds on the held-out eval3 sample (random articles of the scored band, judged blind)."""
    inl = pickle.loads(INLINKS.read_bytes())
    pred = _fast_model(inl)
    con = connect()
    if "p_lin2" not in [r[1] for r in con.execute("PRAGMA table_info(page)")]:
        con.execute("ALTER TABLE page ADD COLUMN p_lin2 REAL")
    _apply_fast(con, pred, "p_lin2")
    use_bert = _use_bert(con)
    con.execute("UPDATE page SET p = " + ("(p_lin2 + p_bert) / 2" if use_bert else "p_lin2") + " WHERE cand=1")
    con.commit()
    _calibrate(pred, use_bert)
    print("rescore done")


# ------------------------------------------------------------------ 5. export
def export(hi=None, lo=None):
    """Accepted (precision >= 90% on the held-out sample) / reserve / discarded, with the chosen thresholds."""
    import json
    t = json.loads(THRESH.read_text()) if THRESH.exists() else {}
    hi = float(hi if hi is not None else t.get("hi90", 0.7))
    lo = float(lo if lo is not None else t.get("lo", 0.1))
    con = connect()
    out = config.ROOT / "logs"
    acc = con.execute("SELECT title, p FROM page WHERE p >= ? ORDER BY p DESC", (hi,)).fetchall()
    res = con.execute("SELECT title, p FROM page WHERE p >= ? AND p < ? ORDER BY p DESC", (lo, hi)).fetchall()
    # lists, glossaries, outlines… are sources of concepts, not concepts: they go to the reserve
    is_list = re.compile(r"^(Lists?|Glossary|Index|Outline|Timeline|Comparison) of ").match
    res = sorted([r for r in acc if is_list(r[0])] + res, key=lambda r: -r[1])
    acc = [r for r in acc if not is_list(r[0])]
    # targeted fixes per problem group (atlas/groups.py, audit 2026-11-27): moves to the reserve, logged
    from . import groups
    moved = groups.fixes(groups.load(hi))
    res = sorted([r for r in acc if r[0] in moved] + res, key=lambda r: -r[1])
    acc = [r for r in acc if r[0] not in moved]
    # essential topics from the per-discipline checklists judged "si" (review/checklist_recover.txt): accepted even
    # when the classifier left them in the reserve, below it, or the first filter rejected them
    rec_file = config.ROOT / "review" / "checklist_recover.txt"
    rec = {t.strip() for line in rec_file.read_text().splitlines() if not line.startswith("#")
           for t in line.split(";") if t.strip()} if rec_file.exists() else set()
    have = {r[0] for r in acc}
    extra = [r for r in res if r[0] in rec]
    res = [r for r in res if r[0] not in rec]
    known = have | {r[0] for r in extra}
    extra += [(t, p if p is not None else 0.0) for t in sorted(rec - known)
              for (p,) in con.execute("SELECT p FROM page WHERE title=?", (t,)).fetchall()[:1] or [(None,)]]
    acc = sorted(acc + extra, key=lambda r: -r[1])
    print(f"checklist: {len(extra)} essential topics promoted ({len(rec)} listed)")
    # one-by-one review (atlas/review_full.py): C/E -> accepted, M/D/N/X -> reserve
    from . import review_full
    dec = review_full.decisions()
    ok = {t for t, l in dec.items() if l in "CE"}
    up = [r for r in res if r[0] in ok]
    down = [r for r in acc if r[0] in dec and r[0] not in ok]
    acc = sorted([r for r in acc if r not in down] + up, key=lambda r: -r[1])
    res = sorted([r for r in res if r[0] not in ok] + down, key=lambda r: -r[1])
    print(f"review: {len(dec)} judged one by one · {len(up)} recovered · {len(down)} sent to the reserve")
    (out / "wikifull_groupfix.tsv").write_text("\n".join(f"{t}\t{why}" for t, why in sorted(moved.items())))
    (out / "wikifull_accepted.tsv").write_text("\n".join(f"{t}\t{p:.3f}" for t, p in acc))
    (out / "wikifull_reserve.tsv").write_text("\n".join(f"{t}\t{p:.3f}" for t, p in res))
    tot, cand = con.execute("SELECT COUNT(*), SUM(cand) FROM page").fetchone()
    print(f"{tot} articles read · {cand} passed the first filter · {len(acc)} accepted (>= {hi:.3f}) · "
          f"{len(res)} reserve (>= {lo:.3f}) · {tot - len(acc) - len(res)} discarded")


if __name__ == "__main__":
    cmd, args = sys.argv[1], sys.argv[2:]
    {"filter": filter_model, "extract": extract, "features": features, "score": score,
     "score_bert": score_bert, "inlinks": inlinks, "rescore": rescore, "export": export}[cmd](*args)
