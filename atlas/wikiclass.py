"""Pilot: classify Wikipedia articles as in or out of Tech Atlas with a trained classifier (no LLM per article).

Teachers (Claude, Codex) label a few thousand articles with the editorial policy (atlas/policy.py); a light model
learns from those labels and decides the rest. Data in data/wikiclass.db (+ data/wikiclass_emb.npy).

    python -m atlas.wikiclass sample [N]   # N random articles + hard cases from the expert lists, with their lead
    python -m atlas.wikiclass embed        # nomic-embed-text fingerprints (local Ollama)
    python -m atlas.wikiclass label FILE   # store labels: lines "id<TAB>label" (label 1 = in, 0 = out)
    python -m atlas.wikiclass evaluate     # compare classifiers on the held-out test set
"""
from __future__ import annotations

import random
import re
import sqlite3
import sys
import time

import lxml.html

from . import config
from .catalog import zim

DB = config.DATA / "wikiclass.db"
EMB = config.DATA / "wikiclass_emb.npy"
EMBED_URL = "http://localhost:11434/api/embed"


def connect():
    con = sqlite3.connect(DB)
    con.executescript("""
    CREATE TABLE IF NOT EXISTS art (id INTEGER PRIMARY KEY, title TEXT UNIQUE, lead TEXT, source TEXT,
                                    split TEXT, label INTEGER, labeler TEXT);
    """)
    return con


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


def heads(where="label IS NOT NULL OR split IN ('final','audit')"):
    con = connect()
    if "heads" not in [r[1] for r in con.execute("PRAGMA table_info(art)")]:
        con.execute("ALTER TABLE art ADD COLUMN heads TEXT")
    rows = con.execute(f"SELECT id, title FROM art WHERE heads IS NULL AND ({where})").fetchall()
    upd = []
    for cid, t in rows:
        e = article(t)
        upd.append((heads_of(bytes(e.get_item().content).decode("utf-8", "replace")) if e else "", cid))
    con.executemany("UPDATE art SET heads=? WHERE id=?", upd)
    con.commit()
    print(f"section titles for {len(upd)} articles")


def article(title: str):
    a = zim()
    p = title.replace(" ", "_")
    if not a.has_entry_by_path(p):
        return None
    e = a.get_entry_by_path(p)
    while e.is_redirect:
        e = e.get_redirect_entry()
    return e


def sample(n=100_000):
    con = connect()
    a, rnd = zim(), random.Random(26)
    have = {r[0] for r in con.execute("SELECT title FROM art")}
    rows, t0 = [], time.time()
    # 1. random articles: the real distribution of Wikipedia
    while len(rows) < n:
        e = a.get_random_entry()
        if e.is_redirect or e.title in have or not e.get_item().mimetype.startswith("text/html"):
            continue
        lead = lead_of(bytes(e.get_item().content).decode("utf-8", "replace"))
        if lead:
            have.add(e.title)
            rows.append((e.title, lead, "random"))
        if len(rows) % 10000 == 0 and rows:
            print(f"  random {len(rows)} · {time.time() - t0:.0f}s", flush=True)
    # 2. hard and positive-rich cases: entries of the kept expert lists, and of discarded lists (look technical)
    cat = sqlite3.connect(config.DATA / "catalog.db")
    for src, keep, k in (("lists", 1, 3000), ("droplists", 0, 1500)):
        names = [r[0] for r in cat.execute(
            f"SELECT DISTINCT article FROM entries WHERE article IS NOT NULL AND list IN (SELECT title FROM lists WHERE keep={keep})")]
        rnd.shuffle(names)
        got = 0
        for t in names:
            if got >= k or t in have:
                continue
            e = article(t)
            if e is None:
                continue
            lead = lead_of(bytes(e.get_item().content).decode("utf-8", "replace"))
            if lead:
                have.add(t)
                rows.append((t, lead, src))
                got += 1
    con.executemany("INSERT OR IGNORE INTO art (title, lead, source) VALUES (?,?,?)", rows)
    con.commit()
    print(f"{len(rows)} articles sampled in {time.time() - t0:.0f}s")


def embed(batch=64, where="1=1"):
    """Fingerprints for the articles matching `where` that have none yet; saved every few batches (resumable)."""
    import numpy as np
    import requests
    con = connect()
    n = con.execute("SELECT MAX(id) FROM art").fetchone()[0] + 1
    out = np.load(EMB) if EMB.exists() else np.zeros((n, 768), dtype=np.float16)
    if len(out) < n:
        out = np.vstack([out, np.zeros((n - len(out), 768), dtype=np.float16)])
    done = np.abs(out).sum(1) > 0
    rows = [r for r in con.execute(f"SELECT id, title, lead FROM art WHERE {where} ORDER BY id") if not done[r[0]]]
    t0 = time.time()
    for i in range(0, len(rows), batch):
        chunk = rows[i:i + batch]
        texts = [f"classification: {t}. {l[:300]}" for _, t, l in chunk]
        for attempt in range(5):
            try:
                r = requests.post(EMBED_URL, json={"model": "nomic-embed-text", "input": texts, "keep_alive": "30m"},
                                  timeout=120)
                r.raise_for_status()
                break
            except requests.RequestException as e:
                print("  retry:", e, flush=True)
                time.sleep(5)
        else:
            raise SystemExit("embedding server not answering")
        for (cid, _, _), v in zip(chunk, r.json()["embeddings"]):
            out[cid] = v
        if (i // batch) % 50 == 0 or i + batch >= len(rows):
            np.save(EMB, out)
            print(f"  {i + len(chunk)}/{len(rows)} · {(i + len(chunk)) / (time.time() - t0):.0f}/s", flush=True)
    np.save(EMB, out)
    print(f"embedded {len(rows)} in {time.time() - t0:.0f}s")


def label(path: str, labeler="claude"):
    con = connect()
    n = 0
    for line in open(path):
        parts = line.strip().split("\t")
        if len(parts) >= 2 and parts[1] in ("0", "1"):
            con.execute("UPDATE art SET label=?, labeler=? WHERE id=?", (int(parts[1]), labeler, int(parts[0])))
            n += 1
    con.commit()
    print(f"{n} labels stored")




def evaluate(accept=0.9, reject=0.1):
    """Train on the train split, measure on the test split; random articles weighted to the real distribution."""
    import numpy as np
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.calibration import CalibratedClassifierCV
    from sklearn.svm import LinearSVC
    from scipy.sparse import hstack, csr_matrix
    con = connect()
    has_wd = "wd" in [r[1] for r in con.execute("PRAGMA table_info(art)")]
    wdcol = "COALESCE(wd, '')" if has_wd else "''"
    rows = con.execute(f"SELECT id, title, lead, source, split, label, {wdcol} FROM art WHERE label IS NOT NULL").fetchall()
    tr = [r for r in rows if r[4] in ("train", "train2")]
    te = [r for r in rows if r[4] in ("test", "test2")]
    emb = np.load(EMB).astype(np.float32) if EMB.exists() else None
    text = lambda rs: [f"{r[1]} {r[2]}" for r in rs]
    ytr, yte = np.array([r[5] for r in tr]), np.array([r[5] for r in te])
    tf = TfidfVectorizer(sublinear_tf=True, ngram_range=(1, 2), min_df=2, max_features=200_000)
    Xtr_t, Xte_t = tf.fit_transform(text(tr)), tf.transform(text(te))
    models = {
        "tfidf+logreg": (LogisticRegression(C=4, max_iter=2000, class_weight="balanced"), Xtr_t, Xte_t),
        "tfidf+svm": (CalibratedClassifierCV(LinearSVC(C=0.5, class_weight="balanced"), cv=3), Xtr_t, Xte_t),
    }
    if emb is not None:
        Etr, Ete = emb[[r[0] for r in tr]], emb[[r[0] for r in te]]
        models["emb+logreg"] = (LogisticRegression(C=2, max_iter=3000, class_weight="balanced"), Etr, Ete)
        models["hybrid"] = (LogisticRegression(C=2, max_iter=3000, class_weight="balanced"),
                            hstack([Xtr_t, csr_matrix(Etr)]).tocsr(), hstack([Xte_t, csr_matrix(Ete)]).tocsr())
    if has_wd and any(r[6] not in ("", "-") for r in tr):
        from sklearn.feature_extraction.text import CountVectorizer
        cv = CountVectorizer(binary=True, token_pattern=r"P\d+_Q\d+", lowercase=False, min_df=2)
        Wtr, Wte = cv.fit_transform([r[6] for r in tr]), cv.transform([r[6] for r in te])
        models["hybrid+types"] = (LogisticRegression(C=2, max_iter=4000, class_weight="balanced"),
                                  hstack([Xtr_t, csr_matrix(Etr), Wtr]).tocsr(), hstack([Xte_t, csr_matrix(Ete), Wte]).tocsr())
    # the random part of the test set stands for the whole of Wikipedia
    rand = np.array([r[3] == "random" for r in te])
    fresh = np.array([r[4] == "test2" for r in te])
    print(f"train {len(tr)} ({ytr.sum()} in) · test {len(te)} ({yte.sum()} in; random {rand.sum()} with {yte[rand].sum()} in)")
    results = {}
    for name, (m, Xa, Xb) in models.items():
        m.fit(Xa, ytr)
        p = m.predict_proba(Xb)[:, 1]
        results[name] = p
        for label, mask in (("all test", np.ones(len(te), bool)), ("random only", rand), ("fresh random", fresh)):
            y, q = yte[mask], p[mask]
            pred = q >= 0.5
            tp, fp, fn = (pred & (y == 1)).sum(), (pred & (y == 0)).sum(), (~pred & (y == 1)).sum()
            unsure = ((q > reject) & (q < accept)).mean()
            lost_sure = ((q <= reject) & (y == 1)).sum()
            junk_sure = ((q >= accept) & (y == 0)).sum()
            print(f"{name:13s} {label:11s} precision {tp / max(1, tp + fp):.2f} recall {tp / max(1, tp + fn):.2f} "
                  f"· unsure {unsure:.0%} · sure-but-wrong: lost {lost_sure}, junk {junk_sure}")
    return te, results

WD_PROPS = ("P31", "P279", "P106", "P101", "P452")  # instance of, subclass of, occupation, field of work, industry


def types(workers=1):
    """Wikidata ids and types of every pilot article, stored as tokens such as "P31_Q5 P106_Q82594"."""
    from . import http, wiki
    con = connect()
    cols = [r[1] for r in con.execute("PRAGMA table_info(art)")]
    for c in ("qid", "wd"):
        if c not in cols:
            con.execute(f"ALTER TABLE art ADD COLUMN {c} TEXT")
    todo = [r[0] for r in con.execute("SELECT title FROM art WHERE qid IS NULL")]
    t0 = time.time()
    for k in range(0, len(todo), 500):
        part = todo[k:k + 500]
        got = wiki.titles_to_qids("en", part)
        con.executemany("UPDATE art SET qid=? WHERE title=?", [(got[t][1] if t in got else "-", t) for t in part])
        con.commit()
        print(f"  ids {k + len(part)}/{len(todo)} · {time.time() - t0:.0f}s", flush=True)
    rows = con.execute("SELECT id, qid FROM art WHERE wd IS NULL AND qid LIKE 'Q%'").fetchall()
    for k in range(0, len(rows), 50):
        chunk = rows[k:k + 50]
        r = http.get(wiki.WD_API, {"action": "wbgetentities", "ids": "|".join(q for _, q in chunk), "props": "claims",
                                   "format": "json", "maxlag": 5}, cache=False)
        ents = r.get("entities", {})
        upd = []
        for cid, q in chunk:
            e = ents.get(q, {})
            toks = [f"{p}_{v}" for p in WD_PROPS for v in wiki.claim_ids(e, p)] if e else []
            upd.append((" ".join(toks) or "-", cid))
        con.executemany("UPDATE art SET wd=? WHERE id=?", upd)
        if (k // 50) % 40 == 0:
            con.commit()
            print(f"  types {k + len(chunk)}/{len(rows)} · {time.time() - t0:.0f}s", flush=True)
    con.commit()
    print("done", time.time() - t0)


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "sample":
        sample(int(sys.argv[2]) if len(sys.argv) > 2 else 100_000)
    elif cmd == "embed":
        embed(where=sys.argv[2] if len(sys.argv) > 2 else "1=1")
    elif cmd == "heads":
        heads()
    elif cmd == "label":
        label(sys.argv[2])
    elif cmd == "types":
        types()
    elif cmd == "evaluate":
        evaluate()
